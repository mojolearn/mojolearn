# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DEVICE COLUMN of the nonlinear mixed-effects family (lane nlme-1).

The records, subjects, covariates and spec are uploaded once per fit; the
etas, per-subject outputs, per-record scratch and diagnostics stay on the
device for the whole fit. Each pass over the subjects is ONE launch of one
thread per subject running the shared body (nlme/subject.mojo,
nlme/diagnostics.mojo); each subject sum is the fixed tree of
nlme/reduce.mojo, one launch per pass of one thread per (chunk, column). Per
outer evaluation the host uploads phi (at most 30 words) and reads the
reduced sums (32 words): the driver loop's one read. Nothing else crosses.

Kernel sizes are Int32 (Int is not DevicePassable); the seed crosses as two
32-bit words. Launch shape: NLME_TPB threads per block over the subjects; it
changes no bit (each thread's work and every sum's order depend only on the
data). Two eta buffers alternate: an evaluation reads the accepted etas and
writes the trial etas, `accept` swaps them.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from nlme.layout import (
    MK, MQ, nlme_ws_stride, OUT_STRIDE, OUT_LO, DG_STRIDE, RF_STRIDE, RI_STRIDE, ST_STRIDE, SP_METHOD, SP_MODEL, METHOD_LAPLACE,
    NLME_OBJ_BOTH, NLME_OBJ_PLAIN, NLME_OBJ_LAPLACE,
)
from nlme.reduce import red_chunks, red_pass_cell, cross_row
from nlme.records import NlmeRecords
from nlme.spec import Spec, spec_read, NF, NI
from nlme.subject import (
    nlme_subject_objective, nlme_subject_objective_part, OBJ_PART_HEAD, OBJ_PART_TRACE, OBJ_PART_OUT, NLME_CARRY,
)
from nlme.diagnostics import nlme_subject_diagnostics, nlme_subject_stats, nlme_subject_simulate, nlme_subject_ebv
from nlme.driver import NlmeBackend
from nlme.jet import NlmeArena
from nlme.pk import NlmeArenaLayout, PKC_ALL, PKC_THREE, PKC_RATE3, PKC_COUNT, pk_model_class
from core.accelerator_target import TARGET_HAS_APPLE_GPU

comptime NLME_TPB = 64
comptime NLME_RED_TPB = 256
#: The family's one process-lifetime DeviceContext slot (its own name: no
#: other binding launches on it).
comptime _NLME_CTX_SLOT = "MojolearnNlmeContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnNlmeContextFastV1"


struct NlmeLocalWords[K: Int]:
    """Where a device kernel's workspace lives: `LOCAL` (Apple) in the kernel's own frame, `N` words; else in the
    backend's device arena, `ARENA` words per thread. Exactly one of the two holds the whole layout and the other
    is one word (the size a buffer or an Array cannot go below), so a column has one workspace, never two."""
    comptime LOCAL = TARGET_HAS_APPLE_GPU
    comptime N = NlmeArenaLayout[Self.K].WORDS if Self.LOCAL else 1
    #: the device arena's words per thread: the whole layout on NVIDIA and AMD, one word on Apple (its kernels never
    #: read the arena: `nlme_thread_arena`; lane nlme-apple-follow-1 removed the full-size buffer there)
    comptime ARENA = 1 if Self.LOCAL else NlmeArenaLayout[Self.K].WORDS
    #: lane nlme-fable-1: where the workspace is local (Apple) the Laplace objective is launched as three kernels
    #: (nlme/subject.mojo `nlme_subject_objective_part`: one kernel holding the whole objective never finished the
    #: driver's first-use compile) and the fit's `d_arena` holds each subject's carry words between them instead
    #: (`nlme_thread_carry`); FIT_ARENA is that buffer's words per subject
    comptime SPLIT = Self.LOCAL
    comptime FIT_ARENA = NLME_CARRY if Self.SPLIT else Self.ARENA


@always_inline
def nlme_thread_arena[K: Int](arena: NF, cap: Int, t: Int, local: NF) -> NlmeArena:
    """(Lane nlme-audit-2) THE ONE PLACE a device kernel turns `arena` into a workspace: every NLME kernel
    (nlme/device_backend.mojo, nlme/saem_device.mojo, the native checks) passes its `arena` argument here and
    nowhere else. The form is keyed on the buffer's own size constant (`NlmeLocalWords.ARENA`, which sizes every
    `d_arena` / per-call workspace buffer), not on a second predicate, and each branch asserts at compile time that
    the words it addresses exist: the device arena is addressed only when it holds the whole layout per thread, the
    local words only when the kernel's Array holds it. On Apple the one-word arena cannot be reached.
    Thread t's workspace in a device arena built for `cap` threads (lane nlme-gpu-frame-1; nlme/pk.mojo
    `NlmeArenaLayout[K]`, cap x WORDS words): its E engine words at t E; its J jet words after every thread's
    engine words, at cap E + t J (contiguous: a jet moves as whole-vector loads and stores, nlme/jet.mojo).
    APPLE (2026-11-30, measured on the laptop GPU, metal 32023.883): over the device arena every NLME kernel
    returned zeros or a non-finite objective on Metal (simulate sum 0.0 against the host's 143.233414; the unit of
    21f295b211, before the arena, matched the host), so on Apple the workspace is `local`: the kernel's own words in
    its frame, the host tasks' form (nlme/host_backend.mojo `host_task_arena`). The device arena exists for the
    NVIDIA kernel frame. Same bodies, same words, same bits."""
    comptime E = NlmeArenaLayout[K].E
    comptime J = NlmeArenaLayout[K].J
    comptime W = NlmeArenaLayout[K].WORDS
    comptime assert NlmeLocalWords[K].N + NlmeLocalWords[K].ARENA == W + 1, "one workspace per column"
    comptime if NlmeLocalWords[K].ARENA == W:
        return NlmeArena(arena + t * E, arena + cap * E + t * J)
    else:
        comptime assert NlmeLocalWords[K].N == W, "the kernel's local words must hold the whole layout"
        return NlmeArena(local, local + E)


@always_inline
def nlme_thread_carry[K: Int](arena: NF, t: Int) -> NF:
    """Subject t's carry words between the two kernels of the Laplace objective (lane nlme-fable-1): the fit's
    `d_arena`, FIT_ARENA = NLME_CARRY words per subject, on the column whose workspace is local. A plain buffer
    argument written and read by the kernels themselves, like `y_out` and `scratch`."""
    comptime assert NlmeLocalWords[K].SPLIT and NlmeLocalWords[K].FIT_ARENA == NLME_CARRY, "no carry words on this column"
    return arena + t * NLME_CARRY


def nlme_objective_kernel[K: Int](
    sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, scratch: NF,
    eta_in: NF, eta_out: NF, y_out: NF, n_sub: Int32, want_grad: Int32, arena: NF, cap: Int32,
):
    """Every kernel of this column is instantiated at the model's derivative width K (lane pmx-gaps-1; the backend
    picks the width once per public call). `arena`, `cap`: the backend's workspace buffer and its thread count
    (lane nlme-gpu-frame-1: on NVIDIA and AMD the subject's heavy state lives there, not in the thread's frame; on
    Apple it lives in the kernel's own local words and the arena is one word per entry: `nlme_thread_arena`)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    var s = spec_read[K](sp, fs)
    var lw = Array[Float32, NlmeLocalWords[K].N](uninitialized=True)
    var lw_p: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    nlme_subject_objective(s, phi, rf, ri, Int(off[t]), Int(off[t + 1]), cov + t * Int(ncov), scratch,
                           eta_in + t * MQ, eta_out + t * MQ, y_out + t * OUT_STRIDE, want_grad != Int32(0),
                           nlme_thread_arena[K](arena, Int(cap), t, lw_p))
    # the local words were used through lw_p: named here, after the body (AGENTS.md part 6)
    _ = lw^


def nlme_objective_laplace_kernel[K: Int](
    sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, scratch: NF,
    eta_in: NF, eta_out: NF, y_out: NF, n_sub: Int32, want_grad: Int32, arena: NF, cap: Int32,
):
    """Lane nlme-2: the Laplace variant of the objective, its own kernel, so the
    FO / FOCE / FOCEI kernel above holds none of its code or registers."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    var s = spec_read[K](sp, fs)
    var lw = Array[Float32, NlmeLocalWords[K].N](uninitialized=True)
    var lw_p: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    comptime if NlmeLocalWords[K].SPLIT:
        # the value part; `nlme_objective_laplace_part_kernel` follows on the same stream when a gradient is wanted
        nlme_subject_objective_part[K, True, OBJ_PART_HEAD](
            s, phi, rf, ri, Int(off[t]), Int(off[t + 1]), cov + t * Int(ncov), scratch, eta_in + t * MQ,
            eta_out + t * MQ, y_out + t * OUT_STRIDE, want_grad != Int32(0),
            nlme_thread_arena[K](arena, Int(cap), t, lw_p), nlme_thread_carry[K](arena, t))
    else:
        nlme_subject_objective[True](s, phi, rf, ri, Int(off[t]), Int(off[t + 1]), cov + t * Int(ncov), scratch,
                                     eta_in + t * MQ, eta_out + t * MQ, y_out + t * OUT_STRIDE,
                                     want_grad != Int32(0), nlme_thread_arena[K](arena, Int(cap), t, lw_p))
    # the local words were used through lw_p: named here, after the body (AGENTS.md part 6)
    _ = lw^


def nlme_objective_laplace_part_kernel[K: Int, PART: Int, C: Int](
    sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, scratch: NF,
    eta_in: NF, eta_out: NF, y_out: NF, n_sub: Int32, want_grad: Int32, arena: NF, cap: Int32,
):
    """Lane nlme-fable-1: a later part of the Laplace objective (OBJ_PART_TRACE: the third-order trace pass;
    OBJ_PART_OUT: the gradient words), launched in that order after `nlme_objective_laplace_kernel` on the column
    that splits it (`NlmeLocalWords.SPLIT`): it reads eta-hat from `eta_out`, the scratch and the subject's carry
    words the earlier parts left. `C`: the model class whose closed forms the trace part compiles (nlme/pk.mojo
    PKC_*; the backend launches the instantiation of the fit's model, so the driver compiles one class's third-order
    catalogue, not all of them: the width-MK3 trace kernel with the whole catalogue, 16.4 MB of library, killed
    Apple's compiler service after 232 s); PKC_ALL for the gradient words, which run no dosing."""
    comptime assert NlmeLocalWords[K].SPLIT, "the Laplace objective is one kernel on this column"
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    var s = spec_read[K](sp, fs)
    var lw = Array[Float32, NlmeLocalWords[K].N](uninitialized=True)
    var lw_p: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    nlme_subject_objective_part[K, True, PART, C](
        s, phi, rf, ri, Int(off[t]), Int(off[t + 1]), cov + t * Int(ncov), scratch, eta_in + t * MQ,
        eta_out + t * MQ, y_out + t * OUT_STRIDE, want_grad != Int32(0),
        nlme_thread_arena[K](arena, Int(cap), t, lw_p), nlme_thread_carry[K](arena, t))
    # the local words were used through lw_p: named here, after the body (AGENTS.md part 6)
    _ = lw^


def nlme_reduce_kernel(src: NF, stride: Int32, n: Int32, cols: Int32, dst: NF, cells: Int32, lo_col: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(cells):
        return
    red_pass_cell(src, Int(stride), Int(n), Int(cols), dst, t, Int(lo_col))


def nlme_cross_kernel(words: NF, n_sub: Int32, p: Int32, dst: NF):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    cross_row(words, t, Int(p), OUT_STRIDE, dst)


def nlme_diagnostics_kernel[K: Int](
    sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, scratch: NF,
    eta: NF, posthoc: Int32, residuals: Int32, dg: NF, n_sub: Int32, arena: NF, cap: Int32,
):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    var s = spec_read[K](sp, fs)
    var lw = Array[Float32, NlmeLocalWords[K].N](uninitialized=True)
    var lw_p: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    nlme_subject_diagnostics(s, phi, rf, ri, Int(off[t]), Int(off[t + 1]), cov + t * Int(ncov), scratch,
                             eta + t * MQ, posthoc != Int32(0), residuals != Int32(0), dg,
                             nlme_thread_arena[K](arena, Int(cap), t, lw_p))
    # the local words were used through lw_p: named here, after the body (AGENTS.md part 6)
    _ = lw^


def nlme_ebv_kernel[K: Int](
    sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, scratch: NF, eta: NF, dst: NF,
    n_sub: Int32, arena: NF, cap: Int32,
):
    """Lane pmx-gaps-2, once per fit: each subject's conditional eta variances (nlme/diagnostics.mojo
    `nlme_subject_ebv`) into its stats row."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    var s = spec_read[K](sp, fs)
    var lw = Array[Float32, NlmeLocalWords[K].N](uninitialized=True)
    var lw_p: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    nlme_subject_ebv(s, phi, rf, ri, Int(off[t]), Int(off[t + 1]), cov + t * Int(ncov), scratch, eta + t * MQ,
                     dst + t * ST_STRIDE, nlme_thread_arena[K](arena, Int(cap), t, lw_p))
    # the local words were used through lw_p: named here, after the body (AGENTS.md part 6)
    _ = lw^


def nlme_stats_kernel(ri: NI, off: NI, dg: NF, eta: NF, q: Int32, dst: NF, n_sub: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    nlme_subject_stats(ri, dg, Int(off[t]), Int(off[t + 1]), eta + t * MQ, Int(q), dst + t * ST_STRIDE)


def nlme_simulate_kernel[K: Int](
    sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, seed_lo: UInt32, seed_hi: UInt32,
    eta: NF, sim: NF, n_sub: Int32, n_rep: Int32, n_rec: Int32, eta_more: NF, arena: NF, cap: Int32,
):
    """One (replicate, subject) per thread (lane nlme-sim-1: every replicate in this one launch). Replicate 0's
    etas go to the accepted table, the others' to `eta_more`; replicate r's DV to sim[r n_rec ..]. Thread u's
    workspace is entry u of `arena` (cap >= n_rep n_sub) on NVIDIA and AMD, its own local words on Apple."""
    var u = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var ns = Int(n_sub)
    if u >= ns * Int(n_rep):
        return
    var r = u // ns
    var t = u % ns
    var s = spec_read[K](sp, fs)
    var seed = (UInt64(seed_hi) << 32) | UInt64(seed_lo)
    var ep = eta + t * MQ if r == 0 else eta_more + (u - ns) * MQ
    var lw = Array[Float32, NlmeLocalWords[K].N](uninitialized=True)
    var lw_p: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    nlme_subject_simulate(s, phi, rf, ri, Int(off[t]), Int(off[t + 1]), cov + t * Int(ncov), seed, t, r, ns,
                          ep, sim + r * Int(n_rec), nlme_thread_arena[K](arena, Int(cap), u, lw_p))
    # the local words were used through lw_p: named here, after the body (AGENTS.md part 6)
    _ = lw^


@always_inline
def _blocks(n: Int, tpb: Int) -> Int:
    return max(1, (n + tpb - 1) // tpb)


struct NlmeDevice[K: Int = MK, L: Int = NLME_OBJ_BOTH](NlmeBackend):
    """The device backend at derivative width K (lane pmx-gaps-1: the column instantiates it once per public call
    at the model's width; every subject kernel it launches is that width's instantiation).

    `L` (lane nlme-light-1; nlme/layout.mojo NLME_OBJ_*): which objective kernel this instantiation compiles,
    both (the spec's method picks one per evaluation, as before), the FO / FOCE / FOCEI kernel only or the Laplace
    kernel only (the binary units of nlme/unit_*.mojo)."""
    var ctx: DeviceContext
    var n_sub: Int
    var n_rec: Int
    var ncov: Int
    var q: Int
    var p: Int
    var d_spec: DeviceBuffer[DType.int32]
    var d_fs: DeviceBuffer[DType.float32]
    var d_phi: DeviceBuffer[DType.float32]
    var d_rf: DeviceBuffer[DType.float32]
    var d_ri: DeviceBuffer[DType.int32]
    var d_off: DeviceBuffer[DType.int32]
    var d_cov: DeviceBuffer[DType.float32]
    var d_scratch: DeviceBuffer[DType.float32]
    var d_eta_a: DeviceBuffer[DType.float32]
    var d_eta_b: DeviceBuffer[DType.float32]
    var acc_is_a: Bool
    var d_out: DeviceBuffer[DType.float32]
    var d_dg: DeviceBuffer[DType.float32]
    var d_st: DeviceBuffer[DType.float32]
    var d_red_a: DeviceBuffer[DType.float32]
    var d_red_b: DeviceBuffer[DType.float32]
    var d_cross: DeviceBuffer[DType.float32]
    #: lane nlme-gpu-frame-1: every subject kernel's per-thread workspace (nlme/pk.mojo `NlmeArenaLayout[K]`), one
    #: entry per subject, allocated here once per fit and reused by every launch (`arena_cap` entries); one word per
    #: entry on Apple, whose kernels use their own local words (`NlmeLocalWords`)
    var d_arena: DeviceBuffer[DType.float32]
    var arena_cap: Int
    var h_phi: List[Float32]
    var laplace: Bool            # lane nlme-2: the Laplace kernel, read once at construction
    var pk_class: Int            # lane nlme-fable-1: the model's catalogue class (nlme/pk.mojo PKC_*), read once

    def __init__(out self, var spec: List[Int32], var fs: List[Float32], var rec: NlmeRecords, q: Int, p: Int) raises:
        var ctx = process_ctx[_NLME_CTX_SLOT]()
        self.n_sub = rec.n_sub
        self.n_rec = rec.n_rec
        self.ncov = rec.ncov
        self.q = q
        self.p = p
        var n_sub = rec.n_sub
        var n_rec = rec.n_rec
        self.laplace = Int(spec[SP_METHOD]) == METHOD_LAPLACE
        self.pk_class = pk_model_class(Int(spec[SP_MODEL]))
        var d_spec = ctx.enqueue_create_buffer[DType.int32](len(spec))
        var d_fs = ctx.enqueue_create_buffer[DType.float32](len(fs))
        var d_rf = ctx.enqueue_create_buffer[DType.float32](n_rec * RF_STRIDE)
        var d_ri = ctx.enqueue_create_buffer[DType.int32](n_rec * RI_STRIDE)
        var d_off = ctx.enqueue_create_buffer[DType.int32](n_sub + 1)
        var d_cov = ctx.enqueue_create_buffer[DType.float32](len(rec.sub_cov))
        var d_eta_a = ctx.enqueue_create_buffer[DType.float32](n_sub * MQ)
        var d_eta_b = ctx.enqueue_create_buffer[DType.float32](n_sub * MQ)
        var zeros = List[Float32](length=n_sub * MQ, fill=Float32(0.0))
        ctx.enqueue_copy(dst_buf=d_spec, src_ptr=spec.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_fs, src_ptr=fs.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_rf, src_ptr=rec.rf.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_ri, src_ptr=rec.ri.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_off, src_ptr=rec.sub_off.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_cov, src_ptr=rec.sub_cov.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_eta_a, src_ptr=zeros.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_eta_b, src_ptr=zeros.unsafe_ptr())
        ctx.synchronize()
        # keep the host words alive past the copies they feed
        _ = zeros^
        _ = spec^
        _ = fs^
        _ = rec^
        var red = max(1, red_chunks(n_sub)) * max(OUT_STRIDE, p * p)
        self.d_phi = ctx.enqueue_create_buffer[DType.float32](OUT_STRIDE)
        self.d_scratch = ctx.enqueue_create_buffer[DType.float32](n_rec * nlme_ws_stride(Self.K))
        self.d_out = ctx.enqueue_create_buffer[DType.float32](n_sub * OUT_STRIDE)
        self.d_dg = ctx.enqueue_create_buffer[DType.float32](n_rec * DG_STRIDE)
        self.d_st = ctx.enqueue_create_buffer[DType.float32](n_sub * ST_STRIDE)
        self.d_red_a = ctx.enqueue_create_buffer[DType.float32](red)
        self.d_red_b = ctx.enqueue_create_buffer[DType.float32](red)
        self.d_cross = ctx.enqueue_create_buffer[DType.float32](max(1, n_sub * p * p))
        # every word is written before it is read (the engine's own words, the dose modifiers and rates set per run,
        # the modal jets zeroed per run, the op slots per op, the Indiv tables and the trace scratch zeroed per use;
        # lane nlme-audit-2 read each region against its first read): no upload and no zero fill, here or per fit
        var cap = max(1, n_sub)
        self.d_arena = ctx.enqueue_create_buffer[DType.float32](cap * NlmeLocalWords[Self.K].FIT_ARENA)
        self.arena_cap = cap
        self.h_phi = List[Float32](length=OUT_STRIDE, fill=Float32(0.0))
        self.d_spec = d_spec^
        self.d_fs = d_fs^
        self.d_rf = d_rf^
        self.d_ri = d_ri^
        self.d_off = d_off^
        self.d_cov = d_cov^
        self.d_eta_a = d_eta_a^
        self.d_eta_b = d_eta_b^
        self.acc_is_a = True
        self.ctx = ctx^

    def __deinit__(deinit self):
        # the buffers before the context they were created on, then the drain of their frees
        _ = self.d_arena^
        _ = self.d_cross^
        _ = self.d_red_b^
        _ = self.d_red_a^
        _ = self.d_st^
        _ = self.d_dg^
        _ = self.d_out^
        _ = self.d_eta_b^
        _ = self.d_eta_a^
        _ = self.d_scratch^
        _ = self.d_cov^
        _ = self.d_off^
        _ = self.d_ri^
        _ = self.d_rf^
        _ = self.d_phi^
        _ = self.d_fs^
        _ = self.d_spec^
        try:
            self.ctx.synchronize()
        except:
            pass
        _ = self.ctx^

    def _upload_phi(mut self, phi: List[Float32]) raises:
        # The owner's own host words (h_phi), so the copy needs no synchronize of its
        # own: the launch after it is ordered on the same stream, and every pass ends
        # in a read that synchronizes before h_phi is written again.
        for i in range(len(phi)):  # driver-loop: over the outer parameters
            self.h_phi[i] = phi[i]
        var src = self.h_phi.unsafe_ptr()
        self.ctx.enqueue_copy(dst_buf=self.d_phi, src_ptr=src)

    def _acc(mut self) -> NF:
        # the select merges both origins: cast once to the any-origin NF (core/segmented_sort.mojo r8 ping-pong form)
        var p = self.d_eta_a.unsafe_ptr() if self.acc_is_a else self.d_eta_b.unsafe_ptr()
        return p.unsafe_origin_cast[MutAnyOrigin]()

    def _trial(mut self) -> NF:
        var p = self.d_eta_b.unsafe_ptr() if self.acc_is_a else self.d_eta_a.unsafe_ptr()
        return p.unsafe_origin_cast[MutAnyOrigin]()

    def _column_sums(mut self, src: NF, rows: Int, stride: Int, cols: Int, lo_col: Int) raises -> List[Float32]:
        """The fixed tree on the device; one read of the final row (`lo_col`:
        the OFV's low word, -1 for none)."""
        return nlme_device_sums(self.ctx, self.d_red_a, self.d_red_b, src, rows, stride, cols, lo_col)

    def evaluate(mut self, phi: List[Float32], want_grad: Bool) raises -> List[Float32]:
        self._upload_phi(phi)
        var ein = self._acc()
        var eout = self._trial()
        # one Bool per evaluation picks the kernel (lane nlme-2); lane nlme-light-1: a unit's instantiation
        # (L >= 0) compiles only its own kernel
        if self.laplace:
            comptime if Self.L != NLME_OBJ_PLAIN:
                self.ctx.enqueue_function[nlme_objective_laplace_kernel[Self.K]](
                self.d_spec.unsafe_ptr(), self.d_fs.unsafe_ptr(), self.d_phi.unsafe_ptr(), self.d_rf.unsafe_ptr(),
                self.d_ri.unsafe_ptr(), self.d_off.unsafe_ptr(), self.d_cov.unsafe_ptr(), Int32(self.ncov),
                self.d_scratch.unsafe_ptr(), ein, eout, self.d_out.unsafe_ptr(), Int32(self.n_sub),
                Int32(1) if want_grad else Int32(0), self.d_arena.unsafe_ptr(), Int32(self.arena_cap),
                grid_dim=(_blocks(self.n_sub, NLME_TPB), 1, 1), block_dim=(NLME_TPB, 1, 1),
                )
                comptime if NlmeLocalWords[Self.K].SPLIT:
                    # lane nlme-fable-1: the trace part and the gradient words as their own kernels, after the
                    # value part on the same stream (no read between them); nothing more is launched when no
                    # gradient is wanted
                    if want_grad:
                        # the trace part of the model's class (one run-time compare per evaluation picks the
                        # instantiation), then the gradient words
                        comptime for c in range(1, PKC_COUNT):
                            comptime if (c != PKC_THREE and c != PKC_RATE3) or Self.K >= 7:
                                if self.pk_class == c:
                                    self.ctx.enqueue_function[nlme_objective_laplace_part_kernel[Self.K, OBJ_PART_TRACE, c]](
                                    self.d_spec.unsafe_ptr(), self.d_fs.unsafe_ptr(), self.d_phi.unsafe_ptr(),
                                    self.d_rf.unsafe_ptr(), self.d_ri.unsafe_ptr(), self.d_off.unsafe_ptr(),
                                    self.d_cov.unsafe_ptr(), Int32(self.ncov), self.d_scratch.unsafe_ptr(), ein, eout,
                                    self.d_out.unsafe_ptr(), Int32(self.n_sub), Int32(1), self.d_arena.unsafe_ptr(),
                                    Int32(self.arena_cap),
                                    grid_dim=(_blocks(self.n_sub, NLME_TPB), 1, 1), block_dim=(NLME_TPB, 1, 1),
                                    )
                        self.ctx.enqueue_function[nlme_objective_laplace_part_kernel[Self.K, OBJ_PART_OUT, PKC_ALL]](
                        self.d_spec.unsafe_ptr(), self.d_fs.unsafe_ptr(), self.d_phi.unsafe_ptr(),
                        self.d_rf.unsafe_ptr(), self.d_ri.unsafe_ptr(), self.d_off.unsafe_ptr(),
                        self.d_cov.unsafe_ptr(), Int32(self.ncov), self.d_scratch.unsafe_ptr(), ein, eout,
                        self.d_out.unsafe_ptr(), Int32(self.n_sub), Int32(1), self.d_arena.unsafe_ptr(),
                        Int32(self.arena_cap),
                        grid_dim=(_blocks(self.n_sub, NLME_TPB), 1, 1), block_dim=(NLME_TPB, 1, 1),
                        )
            else:
                raise Error("RuntimeError: nlme: a Laplace evaluation reached the FO/FOCE/FOCEI unit")
        else:
            comptime if Self.L != NLME_OBJ_LAPLACE:
                self.ctx.enqueue_function[nlme_objective_kernel[Self.K]](
                self.d_spec.unsafe_ptr(), self.d_fs.unsafe_ptr(), self.d_phi.unsafe_ptr(), self.d_rf.unsafe_ptr(),
                self.d_ri.unsafe_ptr(), self.d_off.unsafe_ptr(), self.d_cov.unsafe_ptr(), Int32(self.ncov),
                self.d_scratch.unsafe_ptr(), ein, eout, self.d_out.unsafe_ptr(), Int32(self.n_sub),
                Int32(1) if want_grad else Int32(0), self.d_arena.unsafe_ptr(), Int32(self.arena_cap),
                grid_dim=(_blocks(self.n_sub, NLME_TPB), 1, 1), block_dim=(NLME_TPB, 1, 1),
                )
            else:
                raise Error("RuntimeError: nlme: an FO/FOCE/FOCEI evaluation reached the Laplace unit")
        var src: NF = self.d_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        return self._column_sums(src, self.n_sub, OUT_STRIDE, OUT_STRIDE, OUT_LO)

    def accept(mut self) raises:
        self.acc_is_a = not self.acc_is_a

    def cross_products(mut self, p: Int) raises -> List[Float32]:
        self.ctx.enqueue_function[nlme_cross_kernel](
            self.d_out.unsafe_ptr(), Int32(self.n_sub), Int32(p), self.d_cross.unsafe_ptr(),
            grid_dim=(_blocks(self.n_sub, NLME_TPB), 1, 1), block_dim=(NLME_TPB, 1, 1),
        )
        var src: NF = self.d_cross.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        return self._column_sums(src, self.n_sub, p * p, p * p, -1)

    def diagnostics(mut self, phi: List[Float32], posthoc: Bool, residuals: Bool) raises -> List[Float32]:
        self._upload_phi(phi)
        var eta = self._acc()
        self.ctx.enqueue_function[nlme_diagnostics_kernel[Self.K]](
            self.d_spec.unsafe_ptr(), self.d_fs.unsafe_ptr(), self.d_phi.unsafe_ptr(), self.d_rf.unsafe_ptr(),
            self.d_ri.unsafe_ptr(), self.d_off.unsafe_ptr(), self.d_cov.unsafe_ptr(), Int32(self.ncov),
            self.d_scratch.unsafe_ptr(), eta, Int32(1) if posthoc else Int32(0),
            Int32(1) if residuals else Int32(0), self.d_dg.unsafe_ptr(), Int32(self.n_sub),
            self.d_arena.unsafe_ptr(), Int32(self.arena_cap),
            grid_dim=(_blocks(self.n_sub, NLME_TPB), 1, 1), block_dim=(NLME_TPB, 1, 1),
        )
        var dg = List[Float32](length=self.n_rec * DG_STRIDE, fill=Float32(0.0))
        self.ctx.enqueue_copy(dst_ptr=dg.unsafe_ptr(), src_buf=self.d_dg)
        self.ctx.synchronize()
        return dg^

    def stats(mut self, q: Int) raises -> List[Float32]:
        var eta = self._acc()
        self.ctx.enqueue_function[nlme_stats_kernel](
            self.d_ri.unsafe_ptr(), self.d_off.unsafe_ptr(), self.d_dg.unsafe_ptr(), eta, Int32(q),
            self.d_st.unsafe_ptr(), Int32(self.n_sub),
            grid_dim=(_blocks(self.n_sub, NLME_TPB), 1, 1), block_dim=(NLME_TPB, 1, 1),
        )
        var src: NF = self.d_st.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        return self._column_sums(src, self.n_sub, ST_STRIDE, 3 + 2 * q, -1)

    def ebv(mut self, phi: List[Float32], q: Int) raises -> List[Float32]:
        """Lane pmx-gaps-2: one launch of `nlme_ebv_kernel` into the stats buffer (read by `stats` before), then
        its fixed-tree sums on the device (one read)."""
        self._upload_phi(phi)
        var eta = self._acc()
        self.ctx.enqueue_function[nlme_ebv_kernel[Self.K]](
            self.d_spec.unsafe_ptr(), self.d_fs.unsafe_ptr(), self.d_phi.unsafe_ptr(), self.d_rf.unsafe_ptr(),
            self.d_ri.unsafe_ptr(), self.d_off.unsafe_ptr(), self.d_cov.unsafe_ptr(), Int32(self.ncov),
            self.d_scratch.unsafe_ptr(), eta, self.d_st.unsafe_ptr(), Int32(self.n_sub),
            self.d_arena.unsafe_ptr(), Int32(self.arena_cap),
            grid_dim=(_blocks(self.n_sub, NLME_TPB), 1, 1), block_dim=(NLME_TPB, 1, 1),
        )
        var src: NF = self.d_st.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        return self._column_sums(src, self.n_sub, ST_STRIDE, q, -1)

    def etas(mut self) raises -> List[Float32]:
        var eta = List[Float32](length=self.n_sub * MQ, fill=Float32(0.0))
        if self.acc_is_a:
            self.ctx.enqueue_copy(dst_ptr=eta.unsafe_ptr(), src_buf=self.d_eta_a)
        else:
            self.ctx.enqueue_copy(dst_ptr=eta.unsafe_ptr(), src_buf=self.d_eta_b)
        self.ctx.synchronize()
        return eta^

    def set_etas(mut self, eta: List[Float32]) raises:
        if self.acc_is_a:
            self.ctx.enqueue_copy(dst_buf=self.d_eta_a, src_ptr=eta.unsafe_ptr())
        else:
            self.ctx.enqueue_copy(dst_buf=self.d_eta_b, src_ptr=eta.unsafe_ptr())
        self.ctx.synchronize()

    def simulate(mut self, phi: List[Float32], seed: UInt64, n_rep: Int) raises -> List[Float32]:
        self._upload_phi(phi)
        var sim = self.ctx.enqueue_create_buffer[DType.float32](n_rep * self.n_rec)
        var eta = self._acc()
        # replicates 1 .. n_rep - 1 keep their etas here (one word when there are none)
        var more = self.ctx.enqueue_create_buffer[DType.float32](max(1, (n_rep - 1) * self.n_sub * MQ))
        # lane nlme-gpu-frame-1: one replicate runs on the fit's workspace; more replicates (one thread each, every
        # replicate in the one launch) get a workspace of their own for this call, allocated with `sim` and `more`
        var units = n_rep * self.n_sub
        var own = n_rep > 1
        var sar = self.ctx.enqueue_create_buffer[DType.float32](
            units * NlmeLocalWords[Self.K].ARENA if own else 1)
        var cap = units if own else self.arena_cap
        # the select merges both origins: cast once to the any-origin NF (core/segmented_sort.mojo r8 ping-pong form)
        var ap: NF = (sar.unsafe_ptr() if own else self.d_arena.unsafe_ptr()).unsafe_origin_cast[MutAnyOrigin]()
        self.ctx.enqueue_function[nlme_simulate_kernel[Self.K]](
            self.d_spec.unsafe_ptr(), self.d_fs.unsafe_ptr(), self.d_phi.unsafe_ptr(), self.d_rf.unsafe_ptr(),
            self.d_ri.unsafe_ptr(), self.d_off.unsafe_ptr(), self.d_cov.unsafe_ptr(), Int32(self.ncov),
            UInt32(seed & UInt64(0xFFFFFFFF)), UInt32(seed >> 32), eta, sim.unsafe_ptr(), Int32(self.n_sub),
            Int32(n_rep), Int32(self.n_rec), more.unsafe_ptr(), ap, Int32(cap),
            grid_dim=(_blocks(n_rep * self.n_sub, NLME_TPB), 1, 1), block_dim=(NLME_TPB, 1, 1),
        )
        var out = List[Float32](length=n_rep * self.n_rec, fill=Float32(0.0))
        self.ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=sim)
        self.ctx.synchronize()
        _ = sar^
        _ = more^
        _ = sim^
        return out^


def nlme_device_sums(ctx: DeviceContext, mut red_a: DeviceBuffer[DType.float32],
                     mut red_b: DeviceBuffer[DType.float32], src: NF, rows: Int, stride: Int,
                     cols: Int, lo_col: Int) raises -> List[Float32]:
    """The fixed tree of nlme/reduce.mojo on the device over `rows` rows of
    `cols` columns (row stride `stride`), alternating between the two
    reduction buffers; one read of the final row (`lo_col`: the OFV's low
    word, -1 for none; lane nlme-2). Moved here from NlmeDevice._column_sums
    (lane saem-1) so SAEM's device column (nlme/saem_device.mojo) runs the
    same tree; merge-wave-5 carried nlme-2's `lo_col` into it."""
    var res = List[Float32](length=cols, fill=Float32(0.0))
    if rows <= 0:
        return res^
    # at least one pass, so the result always lands in a reduction buffer
    # (a pass over one row returns that row's words: the host's shortcut
    # for one row has the same bits)
    var cur = src
    var cstride = stride
    var n = rows
    var in_a = False
    while True:  # driver-loop: over the passes of the tree (log64 of the rows)
        var m = red_chunks(n)
        # the select merges both origins; `cur` is the any-origin NF, so `dst` is cast to it
        var dst: NF = (red_b.unsafe_ptr() if in_a else red_a.unsafe_ptr()).unsafe_origin_cast[MutAnyOrigin]()
        var cells = m * cols
        ctx.enqueue_function[nlme_reduce_kernel](
            cur, Int32(cstride), Int32(n), Int32(cols), dst, Int32(cells), Int32(lo_col),
            grid_dim=(_blocks(cells, NLME_RED_TPB), 1, 1), block_dim=(NLME_RED_TPB, 1, 1),
        )
        cur = dst
        cstride = cols
        n = m
        in_a = not in_a
        if n <= 1:
            break
    # the view is held in a var and named after the synchronize (core/transfer.mojo's pattern, AGENTS.md part 6)
    if in_a:
        var view = red_a.create_sub_buffer[DType.float32](0, cols)
        ctx.enqueue_copy(dst_ptr=res.unsafe_ptr(), src_buf=view)
        ctx.synchronize()
        _ = view^
    else:
        var view = red_b.create_sub_buffer[DType.float32](0, cols)
        ctx.enqueue_copy(dst_ptr=res.unsafe_ptr(), src_buf=view)
        ctx.synchronize()
        _ = view^
    return res^
