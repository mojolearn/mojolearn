# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SAEM'S DEVICE COLUMN (lane saem-1, 2026-11-29).

The records, subjects, covariates, spec and SAEM words are uploaded once per
fit; the chain states, etas, statistics rows, scores, conditional moments
and Louis terms stay on the device for the whole fit. Each pass is ONE
launch of one thread per unit (chain, subject), per subject, or per
(subject, block of importance samples), running the shared bodies of
nlme/saem.mojo; each sum is the fixed tree of nlme/reduce.mojo on the device
(nlme/device_backend.mojo nlme_device_sums). Per SAEM iteration the host
uploads the parameter words (phi and the random-walk scales, SPAR_WORDS) and
reads the reduced statistics (SA_COLS words): the driver loop's one read.

Kernel sizes are Int32; the seeds cross as two 32-bit words. Launch shape:
NLME_TPB threads per block; it changes no bit.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from nlme.layout import MK, MQ, OUT_STRIDE, OUT_LO, RF_STRIDE, RI_STRIDE, SP_Q
from nlme.reduce import red_chunks
from nlme.records import NlmeRecords
from nlme.arith import is_over32
from nlme.driver import saem_queue_refusal
from nlme.saem import SA_RADD
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant
from nlme.spec import spec_read, NF, NI
from nlme.device_backend import _NLME_CTX_SLOT, NLME_TPB, nlme_cross_kernel, nlme_device_sums
from nlme.passes_columns import pas_thread_arena, PasLocalWords
from nlme.saem import (
    saem_spec_read, saem_subject_init, saem_subject_design, saem_subject_mcmc, saem_subject_derivs,
    saem_subject_combine, saem_subject_is, saem_subject_is_combine, SA_STRIDE, SA_COLS, DS_STRIDE, DS_COLS,
    SPAR_WORDS, SW_WORDS, IS_BLOCK, IS_STRIDE,
)
from nlme.saem_driver import SaemBackend, saem_objective_words


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _seed(lo: UInt32, hi: UInt32) -> UInt64:
    return (UInt64(hi) << 32) | UInt64(lo)


def saem_design_kernel[K: Int](sp: NI, fs: NF, sw: NI, spar: NF, cov: NF, ncov: Int32, dst: NF, n_sub: Int32):
    var t = _tid()
    if t >= Int(n_sub):
        return
    saem_subject_design(spec_read[K](sp, fs), saem_spec_read(sw), spar, cov.unsafe_offset(t * Int(ncov)), dst.unsafe_offset(t * DS_STRIDE))


def saem_init_kernel[K: Int](sp: NI, fs: NF, sw: NI, spar: NF, cov: NF, ncov: Int32, z: NF, n_sub: Int32, n_units: Int32):
    var u = _tid()
    if u >= Int(n_units):
        return
    saem_subject_init(spec_read[K](sp, fs), saem_spec_read(sw), spar, cov.unsafe_offset((u % Int(n_sub)) * Int(ncov)), z.unsafe_offset(u * MQ))


def saem_mcmc_kernel[K: Int, X: Bool](
    sp: NI, fs: NF, sw: NI, spar: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, seed_lo: UInt32,
    seed_hi: UInt32, it: Int32, z: NF, ue: NF, st: NF, n_sub: Int32, n_units: Int32, arena: NF, cap: Int32,
):
    """One unit (chain, subject) per thread: every chain of every subject in this one launch. `arena`, `cap`: the
    backend's device arena and its entry count (lane nlme-gpu-frame-1; unit u's entry u). On Apple the unit's
    workspace is the kernel's own local words instead (nlme/passes_columns.mojo `pas_thread_arena`)."""
    var u = _tid()
    if u >= Int(n_units):
        return
    var sidx = u % Int(n_sub)
    var lw = Array[Float32, PasLocalWords[X].N](uninitialized=True)
    var lw_p: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    saem_subject_mcmc[X](spec_read[K, X](sp, fs), saem_spec_read(sw), spar, rf, ri, Int(off[unsafe_offset=sidx]), Int(off[unsafe_offset=sidx + 1]),
                      cov.unsafe_offset(sidx * Int(ncov)), _seed(seed_lo, seed_hi), Int(it), u, z.unsafe_offset(u * MQ), ue.unsafe_offset(u * MQ),
                      st.unsafe_offset(u * SA_STRIDE), pas_thread_arena[X](arena, u, lw_p))
    # the local words were used through lw_p: named here, after the body (AGENTS.md part 6)
    _ = lw^


def saem_derivs_kernel[K: Int, H: Bool, X: Bool](
    sp: NI, fs: NF, sw: NI, spar: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, z: NF, rows: NF, hess: NF,
    n_sub: Int32, n_units: Int32, p: Int32, arena: NF, cap: Int32,
):
    var u = _tid()
    if u >= Int(n_units):
        return
    var sidx = u % Int(n_sub)
    var pp = Int(p) * Int(p)
    var lw = Array[Float32, PasLocalWords[X].N](uninitialized=True)
    var lw_p: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    saem_subject_derivs[H, X](spec_read[K, X](sp, fs), saem_spec_read(sw), spar, rf, ri, Int(off[unsafe_offset=sidx]), Int(off[unsafe_offset=sidx + 1]),
                           cov.unsafe_offset(sidx * Int(ncov)), z.unsafe_offset(u * MQ), rows.unsafe_offset(u * OUT_STRIDE), hess.unsafe_offset(u * pp), Int(p),
                           pas_thread_arena[X](arena, u, lw_p))
    # the local words were used through lw_p: named here, after the body (AGENTS.md part 6)
    _ = lw^


def saem_combine_kernel(
    n_sub: Int32, n_chain: Int32, q: Int32, p: Int32, gamma: Float32, fim: Int32, rows: NF, hess: NF, ue: NF,
    delta: NF, cm: NF, cm2: NF, cv: NF, gsub: NF,
):
    var t = _tid()
    if t >= Int(n_sub):
        return
    saem_subject_combine(t, Int(n_sub), Int(n_chain), Int(q), Int(p), gamma, fim != Int32(0), rows, hess, ue, delta,
                         cm, cm2, cv, gsub)


def saem_is_kernel[K: Int, X: Bool](
    sp: NI, fs: NF, spar: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int32, cm: NF, cv: NF, seed_lo: UInt32,
    seed_hi: UInt32, n_sub: Int32, n_blocks: Int32, n_is: Int32, nu: Int32, ct: Float32, blocks: NF, arena: NF,
    cap: Int32,
):
    """One (subject, block of IS_BLOCK samples) per thread (its workspace: entry u of `arena`, cap >= the
    threads, on NVIDIA and AMD; the kernel's own local words on Apple)."""
    var u = _tid()
    if u >= Int(n_sub) * Int(n_blocks):
        return
    var sidx = u // Int(n_blocks)
    var b = u % Int(n_blocks)
    var lw = Array[Float32, PasLocalWords[X].N](uninitialized=True)
    var lw_p: NF = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    saem_subject_is[X](spec_read[K, X](sp, fs), spar, rf, ri, Int(off[unsafe_offset=sidx]), Int(off[unsafe_offset=sidx + 1]), cov.unsafe_offset(sidx * Int(ncov)),
                    cm.unsafe_offset(sidx * MQ), cv.unsafe_offset(sidx * MQ), _seed(seed_lo, seed_hi), sidx, b, Int(n_is), Int(nu), ct,
                    blocks.unsafe_offset(u * IS_STRIDE), pas_thread_arena[X](arena, u, lw_p))
    # the local words were used through lw_p: named here, after the body (AGENTS.md part 6)
    _ = lw^


def saem_is_combine_kernel(n_sub: Int32, n_blocks: Int32, blocks: NF, dst: NF):
    var t = _tid()
    if t >= Int(n_sub):
        return
    saem_subject_is_combine(t, Int(n_blocks), blocks, dst)


@always_inline
def _blocks(n: Int) -> Int:
    return max(1, (n + NLME_TPB - 1) // NLME_TPB)


struct SaemDevice[K: Int = MK, X: Bool = False](SaemBackend):
    """SAEM's device backend at the model's derivative width K (lane pmx-gaps-1; chosen once per fit) and the pass
    variant X (lane w802; nlme/pk.mojo `HdWords`: picked once per fit from the admitted records; the three kernels
    that run the dosing state are that variant's instantiation, X False the kernels they were before the lane)."""
    var ctx: DeviceContext
    var n_sub: Int
    var n_chain: Int
    var n_units: Int
    var ncov: Int
    var q: Int
    var p: Int
    var seed_m: UInt64
    var seed_is: UInt64
    var bmask: List[Float32]
    var h_spar: List[Float32]
    var d_spec: DeviceBuffer[DType.int32]
    var d_fs: DeviceBuffer[DType.float32]
    var d_sw: DeviceBuffer[DType.int32]
    var d_spar: DeviceBuffer[DType.float32]
    var d_rf: DeviceBuffer[DType.float32]
    var d_ri: DeviceBuffer[DType.int32]
    var d_off: DeviceBuffer[DType.int32]
    var d_cov: DeviceBuffer[DType.float32]
    var d_z: DeviceBuffer[DType.float32]
    var d_ue: DeviceBuffer[DType.float32]
    var d_st: DeviceBuffer[DType.float32]
    var d_rows: DeviceBuffer[DType.float32]
    var d_hess: DeviceBuffer[DType.float32]
    var hess_words: Int
    var d_delta: DeviceBuffer[DType.float32]
    var d_cm: DeviceBuffer[DType.float32]
    var d_cm2: DeviceBuffer[DType.float32]
    var d_cv: DeviceBuffer[DType.float32]
    var d_gsub: DeviceBuffer[DType.float32]
    var d_red_a: DeviceBuffer[DType.float32]
    var d_red_b: DeviceBuffer[DType.float32]
    #: lane nlme-gpu-frame-1: the units' per-thread workspace (nlme/pk.mojo `HdLayout`), one entry per
    #: (chain, subject), allocated once per fit; one word per entry on Apple, whose kernels use their own local words
    #: (nlme/passes_columns.mojo `PasLocalWords`)
    var d_arena: DeviceBuffer[DType.float32]
    var arena_cap: Int
    var h_ids: List[Float32]   # lane w802, the X variant: the subjects' IDs, for `mcmc`'s refusal (else empty)

    def __init__(out self, var spec: List[Int32], var fs: List[Float32], var sw: List[Int32], n_sub: Int, ncov: Int,
                 p: Int, var bmask: List[Float32], n_chain: Int, seed_m: UInt64, seed_is: UInt64,
                 var d_rf: DeviceBuffer[DType.float32], var d_ri: DeviceBuffer[DType.int32],
                 var d_off: DeviceBuffer[DType.int32], var d_cov: DeviceBuffer[DType.float32],
                 var ids: List[Float32]) raises:
        """`d_rf` .. `d_cov`: handles onto the records the fit's FOCEI device backend uploaded (lane devices-gaps-b:
        the records were uploaded twice per SAEM fit, once per backend); both backends run on the one nlme
        context, so its queue orders that upload before every launch here."""
        var ctx = process_ctx[_NLME_CTX_SLOT]()
        self.q = Int(spec[SP_Q])
        self.h_ids = ids^
        self.n_sub = n_sub
        self.n_chain = n_chain
        self.n_units = n_chain * n_sub
        self.ncov = ncov
        self.p = p
        self.seed_m = seed_m
        self.seed_is = seed_is
        self.bmask = bmask^
        self.h_spar = List[Float32](length=SPAR_WORDS, fill=Float32(0.0))
        var n_units = self.n_units
        var d_spec = ctx.enqueue_create_buffer[DType.int32](len(spec))
        var d_fs = ctx.enqueue_create_buffer[DType.float32](len(fs))
        var d_sw = ctx.enqueue_create_buffer[DType.int32](SW_WORDS)
        var d_spar = ctx.enqueue_create_buffer[DType.float32](SPAR_WORDS)
        var d_delta = ctx.enqueue_create_buffer[DType.float32](max(1, n_sub * OUT_STRIDE))
        var d_cm = ctx.enqueue_create_buffer[DType.float32](max(1, n_sub * MQ))
        var d_cm2 = ctx.enqueue_create_buffer[DType.float32](max(1, n_sub * MQ))
        var d_cv = ctx.enqueue_create_buffer[DType.float32](max(1, n_sub * MQ))
        # the conditional moments and scores start at zero (the first post-estimation step has gamma = 1)
        var zeros = List[Float32](length=max(1, n_sub * OUT_STRIDE), fill=Float32(0.0))
        var spar0 = List[Float32](length=SPAR_WORDS, fill=Float32(0.0))
        ctx.enqueue_copy(dst_buf=d_spec, src_ptr=spec.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_fs, src_ptr=fs.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_sw, src_ptr=sw.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_spar, src_ptr=spar0.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_delta, src_ptr=zeros.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_cm, src_ptr=zeros.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_cm2, src_ptr=zeros.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_cv, src_ptr=zeros.unsafe_ptr())
        ctx.synchronize()
        # keep the host words alive past the copies they feed
        _ = zeros^
        _ = spar0^
        _ = spec^
        _ = fs^
        _ = sw^
        var red_cols = max(SA_COLS, max(OUT_STRIDE, max(DS_COLS, p * p)))
        var red = max(1, red_chunks(n_units)) * red_cols
        self.d_z = ctx.enqueue_create_buffer[DType.float32](max(1, n_units * MQ))
        self.d_ue = ctx.enqueue_create_buffer[DType.float32](max(1, n_units * MQ))
        self.d_st = ctx.enqueue_create_buffer[DType.float32](max(1, n_units * SA_STRIDE))
        self.d_rows = ctx.enqueue_create_buffer[DType.float32](max(1, n_units * OUT_STRIDE))
        # the Louis terms are allocated at the first post-estimation step that needs them
        self.d_hess = ctx.enqueue_create_buffer[DType.float32](1)
        self.d_gsub = ctx.enqueue_create_buffer[DType.float32](1)
        self.hess_words = 0
        self.d_red_a = ctx.enqueue_create_buffer[DType.float32](red)
        self.d_red_b = ctx.enqueue_create_buffer[DType.float32](red)
        # every word is written before it is read (nlme/device_backend.mojo NlmeDevice: no upload)
        var cap = max(1, n_units)
        self.d_arena = ctx.enqueue_create_buffer[DType.float32](cap * PasLocalWords[Self.X].ARENA)
        self.arena_cap = cap
        self.d_spec = d_spec^
        self.d_fs = d_fs^
        self.d_sw = d_sw^
        self.d_spar = d_spar^
        self.d_rf = d_rf^
        self.d_ri = d_ri^
        self.d_off = d_off^
        self.d_cov = d_cov^
        self.d_delta = d_delta^
        self.d_cm = d_cm^
        self.d_cm2 = d_cm2^
        self.d_cv = d_cv^
        self.ctx = ctx^

    def __deinit__(deinit self):
        # the buffers before the context they were created on, then the drain of their frees
        _ = self.d_arena^
        _ = self.d_red_b^
        _ = self.d_red_a^
        _ = self.d_gsub^
        _ = self.d_cv^
        _ = self.d_cm2^
        _ = self.d_cm^
        _ = self.d_delta^
        _ = self.d_hess^
        _ = self.d_rows^
        _ = self.d_st^
        _ = self.d_ue^
        _ = self.d_z^
        _ = self.d_cov^
        _ = self.d_off^
        _ = self.d_ri^
        _ = self.d_rf^
        _ = self.d_spar^
        _ = self.d_sw^
        _ = self.d_fs^
        _ = self.d_spec^
        try:
            self.ctx.synchronize()
        except:
            pass
        _ = self.ctx^

    def _upload(mut self, words: List[Float32]) raises:
        # The owner's own host words (h_spar): the launch after the copy is ordered on the same
        # stream, and every pass ends in a read or a synchronize before h_spar is written again.
        for i in range(len(words)):  # driver-loop: over the parameter words (at most SPAR_WORDS)
            self.h_spar[i] = words[i]
        var src = self.h_spar.unsafe_ptr()
        self.ctx.enqueue_copy(dst_buf=self.d_spar, src_ptr=src)

    def _sums(mut self, src: NF, rows: Int, stride: Int, cols: Int, lo_col: Int) raises -> List[Float32]:
        return nlme_device_sums(self.ctx, self.d_red_a, self.d_red_b, src, rows, stride, cols, lo_col)

    def design(mut self) raises -> List[Float32]:
        var dsr = self.ctx.enqueue_create_buffer[DType.float32](max(1, self.n_sub * DS_STRIDE))
        self.ctx.enqueue_function[saem_design_kernel[Self.K]](
            self.d_spec.unsafe_ptr(), self.d_fs.unsafe_ptr(), self.d_sw.unsafe_ptr(), self.d_spar.unsafe_ptr(),
            self.d_cov.unsafe_ptr(), Int32(self.ncov), dsr.unsafe_ptr(), Int32(self.n_sub),
            grid_dim=(_blocks(self.n_sub), 1, 1), block_dim=(NLME_TPB, 1, 1),
        )
        var src: NF = dsr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var sums = self._sums(src, self.n_sub, DS_STRIDE, DS_COLS, -1)
        _ = dsr^
        return sums^

    def init_chains(mut self, spar: List[Float32]) raises:
        self._upload(spar)
        self.ctx.enqueue_function[saem_init_kernel[Self.K]](
            self.d_spec.unsafe_ptr(), self.d_fs.unsafe_ptr(), self.d_sw.unsafe_ptr(), self.d_spar.unsafe_ptr(),
            self.d_cov.unsafe_ptr(), Int32(self.ncov), self.d_z.unsafe_ptr(), Int32(self.n_sub), Int32(self.n_units),
            grid_dim=(_blocks(self.n_units), 1, 1), block_dim=(NLME_TPB, 1, 1),
        )
        self.ctx.synchronize()

    def mcmc(mut self, spar: List[Float32], it: Int) raises -> List[Float32]:
        self._upload(spar)
        self.ctx.enqueue_function[saem_mcmc_kernel[Self.K, Self.X]](
            self.d_spec.unsafe_ptr(), self.d_fs.unsafe_ptr(), self.d_sw.unsafe_ptr(), self.d_spar.unsafe_ptr(),
            self.d_rf.unsafe_ptr(), self.d_ri.unsafe_ptr(), self.d_off.unsafe_ptr(), self.d_cov.unsafe_ptr(),
            Int32(self.ncov), UInt32(self.seed_m & UInt64(0xFFFFFFFF)), UInt32(self.seed_m >> 32), Int32(it),
            self.d_z.unsafe_ptr(), self.d_ue.unsafe_ptr(), self.d_st.unsafe_ptr(), Int32(self.n_sub),
            Int32(self.n_units), self.d_arena.unsafe_ptr(), Int32(self.arena_cap),
            grid_dim=(_blocks(self.n_units), 1, 1), block_dim=(NLME_TPB, 1, 1),
        )
        var src: NF = self.d_st.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var sums = self._sums(src, self.n_units, SA_STRIDE, SA_COLS, -1)
        comptime if Self.X:
            # lane w802, THE OVERFLOW WORD (nlme/arith.mojo `over32`; the X variant alone; nlme/saem_host.mojo
            # `mcmc` has the note): one compare of a sum this step read anyway; the units' words are downloaded
            # only to name the subject in the refusal
            if is_over32(sums[SA_RADD]):
                var rows = List[Float32](length=max(1, self.n_units * SA_STRIDE), fill=Float32(0.0))
                self.ctx.enqueue_copy(dst_ptr=rows.unsafe_ptr(), src_buf=self.d_st)
                self.ctx.synchronize()
                var who = nan_f64()
                for u in range(self.n_units):  # driver-loop: over the units' words (the refusal's path, once)
                    if is_over32(rows[u * SA_STRIDE + SA_RADD]):
                        if u % self.n_sub < len(self.h_ids):
                            who = Float64(self.h_ids[u % self.n_sub])
                        break
                raise Error(saem_queue_refusal(it, who))
        return sums^

    def evaluate(mut self, phi: List[Float32], want_grad: Bool) raises -> List[Float32]:
        self._upload(phi)
        # `hess` is not read without H: the rows' one any-origin pointer stands in for it (one buffer is never
        # passed twice as a mutable launch argument; the form of x_neighbors/ocsvm_dev.mojo `op_ocsvm_x`)
        var prows: NF = self.d_rows.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        self.ctx.enqueue_function[saem_derivs_kernel[Self.K, False, Self.X]](
            self.d_spec.unsafe_ptr(), self.d_fs.unsafe_ptr(), self.d_sw.unsafe_ptr(), self.d_spar.unsafe_ptr(),
            self.d_rf.unsafe_ptr(), self.d_ri.unsafe_ptr(), self.d_off.unsafe_ptr(), self.d_cov.unsafe_ptr(),
            Int32(self.ncov), self.d_z.unsafe_ptr(), prows, prows,
            Int32(self.n_sub), Int32(self.n_units), Int32(self.p), self.d_arena.unsafe_ptr(), Int32(self.arena_cap),
            grid_dim=(_blocks(self.n_units), 1, 1), block_dim=(NLME_TPB, 1, 1),
        )
        var src: NF = self.d_rows.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var sums = self._sums(src, self.n_units, OUT_STRIDE, OUT_STRIDE, OUT_LO)
        return saem_objective_words(sums, self.bmask, self.n_chain, want_grad)

    def accept(mut self) raises:
        pass

    def fim_step(mut self, spar: List[Float32], gamma: Float32, fim: Bool) raises -> List[Float32]:
        self._upload(spar)
        var pp = self.p * self.p
        if fim and self.hess_words < self.n_units * pp:
            self.d_hess = self.ctx.enqueue_create_buffer[DType.float32](max(1, self.n_units * pp))
            self.d_gsub = self.ctx.enqueue_create_buffer[DType.float32](max(1, self.n_sub * pp))
            self.hess_words = self.n_units * pp
        if fim:
            self.ctx.enqueue_function[saem_derivs_kernel[Self.K, True, Self.X]](
                self.d_spec.unsafe_ptr(), self.d_fs.unsafe_ptr(), self.d_sw.unsafe_ptr(), self.d_spar.unsafe_ptr(),
                self.d_rf.unsafe_ptr(), self.d_ri.unsafe_ptr(), self.d_off.unsafe_ptr(), self.d_cov.unsafe_ptr(),
                Int32(self.ncov), self.d_z.unsafe_ptr(), self.d_rows.unsafe_ptr(), self.d_hess.unsafe_ptr(),
                Int32(self.n_sub), Int32(self.n_units), Int32(self.p), self.d_arena.unsafe_ptr(),
                Int32(self.arena_cap),
                grid_dim=(_blocks(self.n_units), 1, 1), block_dim=(NLME_TPB, 1, 1),
            )
        self.ctx.enqueue_function[saem_combine_kernel](
            Int32(self.n_sub), Int32(self.n_chain), Int32(self.q), Int32(self.p), gamma, Int32(1) if fim else Int32(0),
            self.d_rows.unsafe_ptr(), self.d_hess.unsafe_ptr(), self.d_ue.unsafe_ptr(), self.d_delta.unsafe_ptr(),
            self.d_cm.unsafe_ptr(), self.d_cm2.unsafe_ptr(), self.d_cv.unsafe_ptr(), self.d_gsub.unsafe_ptr(),
            grid_dim=(_blocks(self.n_sub), 1, 1), block_dim=(NLME_TPB, 1, 1),
        )
        if not fim:
            self.ctx.synchronize()
            return List[Float32]()
        var src: NF = self.d_gsub.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        return self._sums(src, self.n_sub, pp, pp, -1)

    def fim_cross(mut self) raises -> List[Float32]:
        var pp = self.p * self.p
        var prod = self.ctx.enqueue_create_buffer[DType.float32](max(1, self.n_sub * pp))
        self.ctx.enqueue_function[nlme_cross_kernel](
            self.d_delta.unsafe_ptr(), Int32(self.n_sub), Int32(self.p), prod.unsafe_ptr(),
            grid_dim=(_blocks(self.n_sub), 1, 1), block_dim=(NLME_TPB, 1, 1),
        )
        var src: NF = prod.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var sums = self._sums(src, self.n_sub, pp, pp, -1)
        _ = prod^
        return sums^

    def cond_mean(mut self) raises -> List[Float32]:
        var h = List[Float32](length=self.n_sub * MQ, fill=Float32(0.0))
        self.ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=self.d_cm)
        self.ctx.synchronize()
        return h^

    def cond_var(mut self) raises -> List[Float32]:
        var h = List[Float32](length=self.n_sub * MQ, fill=Float32(0.0))
        self.ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=self.d_cv)
        self.ctx.synchronize()
        return h^

    def is_ll(mut self, phi: List[Float32], n_is: Int, nu: Int, ct: Float32) raises -> List[Float32]:
        self._upload(phi)
        var n_blocks = (n_is + IS_BLOCK - 1) // IS_BLOCK
        var units = self.n_sub * n_blocks
        var blocks = self.ctx.enqueue_create_buffer[DType.float32](max(1, units * IS_STRIDE))
        var ll = self.ctx.enqueue_create_buffer[DType.float32](max(1, self.n_sub))
        # lane nlme-gpu-frame-1: the fit's workspace when it has an entry per (subject, block), else one for this
        # call's units, allocated with `blocks` and `ll`
        var own = units > self.arena_cap
        var sar = self.ctx.enqueue_create_buffer[DType.float32](units * PasLocalWords[Self.X].ARENA if own else 1)
        var cap = units if own else self.arena_cap
        # the select merges both origins: cast once to the any-origin NF (core/segmented_sort.mojo r8 ping-pong form)
        var ap: NF = (sar.unsafe_ptr() if own else self.d_arena.unsafe_ptr()).unsafe_origin_cast[MutAnyOrigin]()
        self.ctx.enqueue_function[saem_is_kernel[Self.K, Self.X]](
            self.d_spec.unsafe_ptr(), self.d_fs.unsafe_ptr(), self.d_spar.unsafe_ptr(), self.d_rf.unsafe_ptr(),
            self.d_ri.unsafe_ptr(), self.d_off.unsafe_ptr(), self.d_cov.unsafe_ptr(), Int32(self.ncov),
            self.d_cm.unsafe_ptr(), self.d_cv.unsafe_ptr(), UInt32(self.seed_is & UInt64(0xFFFFFFFF)),
            UInt32(self.seed_is >> 32), Int32(self.n_sub), Int32(n_blocks), Int32(n_is), Int32(nu), ct,
            blocks.unsafe_ptr(), ap, Int32(cap),
            grid_dim=(_blocks(units), 1, 1), block_dim=(NLME_TPB, 1, 1),
        )
        self.ctx.enqueue_function[saem_is_combine_kernel](
            Int32(self.n_sub), Int32(n_blocks), blocks.unsafe_ptr(), ll.unsafe_ptr(),
            grid_dim=(_blocks(self.n_sub), 1, 1), block_dim=(NLME_TPB, 1, 1),
        )
        var src: NF = ll.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var sums = self._sums(src, self.n_sub, 1, 1, -1)
        _ = sar^
        _ = blocks^
        _ = ll^
        return sums^
