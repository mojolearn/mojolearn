# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
from core.fold_x_device import fold_x_store_into
from core.neural_context import process_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from nlme.layout import nlme_removed_defines
from nlme.layout import (
    MK, MQ, OUT_STRIDE, OUT_LO, DG_STRIDE, ST_STRIDE, SP_METHOD, METHOD_LAPLACE,
    NLME_OBJ_BOTH,
)
from nlme.reduce import red_chunks, red_pass_cell, cross_row
from nlme.records import NlmeRecords
from nlme.records_device import (
    NlmeDeviceRecords, nlme_fitted_eta_kernel, nlme_input_order_kernel, nlme_input_rows_kernel, nlme_records_upload,
)
from nlme.spec import Spec, spec_read, NF, NI
from nlme.diagnostics import nlme_subject_stats
from nlme.driver import NlmeBackend, nlme_first_over
from nlme.arith import is_over32
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant
from nlme.layout import SP_K, SP_NSIG
from nlme.hd import HW
from nlme.laplace_hd import CW, lap_np2, lap_np3
from nlme.laplace_hd_columns import lap_device_evaluate
from nlme.passes import PCW, PW, PRS, pas_np, TASK_DIAG, TASK_EBV
from nlme.passes_columns import pas_device_evaluate, pas_device_subject, pas_device_simulate, pas_ws_words
from nlme.passes_columns import pas_device_data, pas_device_fo_tangent  # lane w1120c: the data stages
from nlme.laplace_hd_columns import lap_device_data

comptime NLME_TPB = 64
comptime NLME_RED_TPB = 256
#: The family's one process-lifetime DeviceContext slot (its own name: no
#: other binding launches on it).
comptime _NLME_CTX_SLOT = "MojolearnNlmeContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnNlmeContextFastV1"


# TOMBSTONE: MOJOLEARN_NLME_JETS (replaced on size by Andrew's direction, 2026-12-01) deleted 2026-12-01 by lane
# nlme-passes-1: `NlmeLocalWords`, `nlme_thread_arena`, `nlme_objective_kernel[K]`, `nlme_objective_laplace_kernel[K]`,
# `nlme_diagnostics_kernel[K]`, `nlme_ebv_kernel[K]`, `nlme_simulate_kernel[K]` and the per-width arena buffer (the
# second-order jet kernels, one set a width); code recoverable at a2ac2eb1da.
# Restore: ~/mojolearn-evidence/experiments-removed/MOJOLEARN_NLME_JETS.patch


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


def nlme_stats_kernel(ri: NI, off: NI, dg: NF, eta: NF, q: Int32, dst: NF, n_sub: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_sub):
        return
    nlme_subject_stats(ri, dg, Int(off[unsafe_offset=t]), Int(off[unsafe_offset=t + 1]), eta.unsafe_offset(t * MQ), Int(q), dst.unsafe_offset(t * ST_STRIDE))


@always_inline
def _blocks(n: Int, tpb: Int) -> Int:
    return max(1, (n + tpb - 1) // tpb)


struct NlmeDevice[K: Int = MK, L: Int = NLME_OBJ_BOTH, X: Bool = False](NlmeBackend):
    """The device backend at derivative width K (lane pmx-gaps-1: the column instantiates it once per public call
    at the model's width; every subject kernel it launches is that width's instantiation).

    `L` (lane nlme-light-1; nlme/layout.mojo NLME_OBJ_*): which objective kernel this instantiation compiles,
    both (the spec's method picks one per evaluation, as before), the FO / FOCE / FOCEI kernel only or the Laplace
    kernel only (the binary units of nlme/unit_*.mojo).

    `X` (lane w802; nlme/pk.mojo `HdWords`): the pass variant every kernel this backend launches is instantiated
    at, picked once per public call by the column from the admitted records; the device workspace is that
    variant's words. X False is the backend as it was before the lane (its two new fields, `h_ids` and `over_sub`,
    are set once at construction, empty and -1, and never read)."""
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
    var h_phi: List[Float32]
    var laplace: Bool            # lane nlme-2: the Laplace kernel, read once at construction
    # lane laplace-scratch-1 (Laplace by directional passes; one word each and zero counts for the other methods):
    # the pass results, the carry words, the pass kernels' workspace (NVIDIA and AMD) and the fit's pass
    # counts (nlme/laplace_hd.mojo), allocated once per fit
    var d_lap_r2: DeviceBuffer[DType.float32]
    var d_lap_r3: DeviceBuffer[DType.float32]
    var d_lap_carry: DeviceBuffer[DType.float32]
    var d_lap_ws: DeviceBuffer[DType.float32]
    var lap_np2: Int
    var lap_np3: Int
    # lane nlme-passes-1 (one word each and a zero count for Laplace): the pass
    # results and the carry words of FO / FOCE / FOCEI by directional passes (nlme/passes.mojo), once per fit
    var d_pas_rp: DeviceBuffer[DType.float32]
    var d_pas_carry: DeviceBuffer[DType.float32]
    var pas_np: Int
    var h_ids: List[Float32]     # lane w802: the subjects' IDs (ID order), for `overflow_id`
    var over_sub: Int            # its subject, -1 for none
    # audit w1120d: the host's records the upload was made of (without the subjects' IDs in the X variant: `h_ids`),
    # which the fit's state keeps by ownership; never read here, empty over records built on the device
    var h_rec: NlmeRecords
    # lane w1180c: a fit over records built on the device answers its per-record words in input order (`placed_by`)
    var placed: Bool
    var d_order: DeviceBuffer[DType.uint32]  # the input record of each sorted place; one word otherwise

    def __init__(out self, var spec: List[Int32], var fs: List[Float32], var rec: NlmeRecords, q: Int, p: Int) raises:
        """Over the host's records, uploaded here."""
        var held = nlme_records_upload(process_ctx[_NLME_CTX_SLOT](), rec)
        # lane w802, the X variant: the subjects' IDs stay on the host (moved out of the records, not copied):
        # `overflow_id`
        comptime if Self.X:
            swap(held.ids, rec.sub_id)
        self = Self(spec^, fs^, held^, q, p)  # its wait ends the copies out of `rec`
        swap(self.h_rec, rec)  # moved, not copied: a fit hands them on (nlme/device_ops.mojo `nlme_device_fit`)
        _ = rec^

    def __init__(out self, var spec: List[Int32], var fs: List[Float32], var rec: NlmeDeviceRecords, q: Int,
                 p: Int) raises:
        """Over records that are on the device (nlme/records_device.mojo)."""
        nlme_removed_defines()
        var ctx = process_ctx[_NLME_CTX_SLOT]()
        self.n_sub = rec.n_sub
        self.n_rec = rec.n_rec
        self.ncov = rec.ncov
        self.q = q
        self.p = p
        var n_sub = rec.n_sub
        var n_rec = rec.n_rec
        self.laplace = Int(spec[SP_METHOD]) == METHOD_LAPLACE
        var np2 = 0
        var np3 = 0
        if Int(spec[SP_METHOD]) == METHOD_LAPLACE:
            np2 = lap_np2(q)
            np3 = lap_np3(q, Int(spec[SP_K]), Int(spec[SP_NSIG]))
        self.lap_np2 = np2
        self.lap_np3 = np3
        var npp = 0
        if Int(spec[SP_METHOD]) != METHOD_LAPLACE:
            npp = pas_np(Int(spec[SP_METHOD]), q, Int(spec[SP_K]))
        self.pas_np = npp
        var d_spec = ctx.enqueue_create_buffer[DType.int32](len(spec))
        var d_fs = ctx.enqueue_create_buffer[DType.float32](len(fs))
        var d_eta_a = ctx.enqueue_create_buffer[DType.float32](n_sub * MQ)
        var d_eta_b = ctx.enqueue_create_buffer[DType.float32](n_sub * MQ)
        var zeros = List[Float32](length=n_sub * MQ, fill=Float32(0.0))
        ctx.enqueue_copy(dst_buf=d_spec, src_ptr=spec.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_fs, src_ptr=fs.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_eta_a, src_ptr=zeros.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_eta_b, src_ptr=zeros.unsafe_ptr())
        ctx.synchronize()
        # keep the host words alive past the copies they feed
        _ = zeros^
        _ = spec^
        _ = fs^
        self.h_ids = List[Float32]()
        swap(self.h_ids, rec.ids)  # the X variant's (empty otherwise)
        self.h_rec = NlmeRecords()
        self.over_sub = -1
        self.placed = False
        self.d_order = ctx.enqueue_create_buffer[DType.uint32](1)
        self.d_rf = rec.rf.copy()
        self.d_ri = rec.ri.copy()
        self.d_off = rec.off.copy()
        self.d_cov = rec.cov.copy()
        _ = rec^
        var red = max(1, red_chunks(n_sub)) * max(OUT_STRIDE, p * p)
        self.d_phi = ctx.enqueue_create_buffer[DType.float32](OUT_STRIDE)
        self.d_scratch = ctx.enqueue_create_buffer[DType.float32](n_rec * PRS)
        self.d_out = ctx.enqueue_create_buffer[DType.float32](n_sub * OUT_STRIDE)
        self.d_dg = ctx.enqueue_create_buffer[DType.float32](n_rec * DG_STRIDE)
        self.d_st = ctx.enqueue_create_buffer[DType.float32](n_sub * ST_STRIDE)
        self.d_red_a = ctx.enqueue_create_buffer[DType.float32](red)
        self.d_red_b = ctx.enqueue_create_buffer[DType.float32](red)
        self.d_cross = ctx.enqueue_create_buffer[DType.float32](max(1, n_sub * p * p))
        self.d_lap_r2 = ctx.enqueue_create_buffer[DType.float32](max(1, n_sub * np2 * HW))
        self.d_lap_r3 = ctx.enqueue_create_buffer[DType.float32](max(1, n_sub * np3 * HW))
        self.d_lap_carry = ctx.enqueue_create_buffer[DType.float32](max(1, n_sub * CW) if np2 > 0 else 1)
        # every pass kernel's workspace (NVIDIA and AMD), sized by the fit's largest launch
        self.d_lap_ws = ctx.enqueue_create_buffer[DType.float32](
            pas_ws_words[Self.X](n_sub * max(max(np2, np3), max(npp, 1))))
        self.d_pas_rp = ctx.enqueue_create_buffer[DType.float32](max(1, n_sub * npp * PW))
        self.d_pas_carry = ctx.enqueue_create_buffer[DType.float32](max(1, n_sub * PCW))
        self.h_phi = List[Float32](length=OUT_STRIDE, fill=Float32(0.0))
        self.d_spec = d_spec^
        self.d_fs = d_fs^
        self.d_eta_a = d_eta_a^
        self.d_eta_b = d_eta_b^
        self.acc_is_a = True
        self.ctx = ctx^

    def __deinit__(deinit self):
        # the buffers before the context they were created on, then the drain of their frees
        _ = self.d_order^
        _ = self.d_pas_carry^
        _ = self.d_pas_rp^
        _ = self.d_lap_ws^
        _ = self.d_lap_carry^
        _ = self.d_lap_r3^
        _ = self.d_lap_r2^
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
        """One objective evaluation by directional passes (nlme/passes.mojo; Laplace: nlme/laplace_hd.mojo), the same
        kernels at every width: the stages launched in order, then the fixed-tree sums (the one read)."""
        self._upload_phi(phi)
        var ein = self._acc()
        var eout = self._trial()
        var sp: NI = self.d_spec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var fsp: NF = self.d_fs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var php: NF = self.d_phi.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var rfp: NF = self.d_rf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var rip: NI = self.d_ri.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var offp: NI = self.d_off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var covp: NF = self.d_cov.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var scp: NF = self.d_scratch.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var dgp: NF = self.d_dg.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var stp: NF = self.d_st.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var wsp: NF = self.d_lap_ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var outp: NF = self.d_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        if self.laplace:
            var r2p: NF = self.d_lap_r2.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var r3p: NF = self.d_lap_r3.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var cwp: NF = self.d_lap_carry.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            lap_device_evaluate[Self.X](self.ctx, sp, fsp, php, rfp, rip, offp, covp, self.ncov, ein, eout, r2p, r3p,
                                cwp, wsp, outp, self.n_sub, self.lap_np2, self.lap_np3, want_grad, scp, dgp, stp)
        else:
            var cwp: NF = self.d_pas_carry.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var rpp: NF = self.d_pas_rp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            pas_device_evaluate[Self.X](self.ctx, sp, fsp, php, rfp, rip, offp, covp, self.ncov, ein, eout, scp, cwp,
                                rpp, dgp, stp, wsp, outp, self.n_sub, self.pas_np, want_grad)
        var src: NF = self.d_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var sums = self._column_sums(src, self.n_sub, OUT_STRIDE, OUT_STRIDE, OUT_LO)
        comptime if Self.X:
            # lane w802, THE OVERFLOW WORD (nlme/arith.mojo `over32`; the X variant alone): one compare of the sum
            # this evaluation read anyway (no wait is added to an evaluation). The first time it is the overflow
            # word, once per fit, the subjects' rows are read to find the subject
            if is_over32(sums[0]) and self.over_sub < 0:
                var rows = List[Float32](length=self.n_sub * OUT_STRIDE, fill=Float32(0.0))
                self.ctx.enqueue_copy(dst_ptr=rows.unsafe_ptr(), src_buf=self.d_out)
                self.ctx.synchronize()
                self.over_sub = nlme_first_over(rows, self.n_sub)
        return sums^

    def overflow_id(self) -> Float64:
        if self.over_sub < 0:
            return nan_f64()
        return Float64(self.h_ids[self.over_sub])

    def _pas_subject(mut self, task: Int, posthoc: Bool, residuals: Bool) raises:
        """The arm's subject stage for the diagnostics or the EBV variances at the accepted etas (phi uploaded by
        the caller): one launch."""
        var sp: NI = self.d_spec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var fsp: NF = self.d_fs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var php: NF = self.d_phi.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var rfp: NF = self.d_rf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var rip: NI = self.d_ri.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var offp: NI = self.d_off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var covp: NF = self.d_cov.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var scp: NF = self.d_scratch.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var cwp: NF = self.d_pas_carry.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var dgp: NF = self.d_dg.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var stp: NF = self.d_st.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var wsp: NF = self.d_lap_ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var outp: NF = self.d_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var ein = self._acc()
        var eout = self._trial()
        pas_device_subject[Self.X](self.ctx, task, sp, fsp, php, rfp, rip, offp, covp, self.ncov, ein, eout, scp, cwp, outp,
                           dgp, stp, posthoc, residuals, wsp, self.n_sub)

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
        self._pas_subject(TASK_DIAG, posthoc, residuals)
        return self.data_words()  # (the same words, home by the one read)

    def placed_by(mut self, order: DeviceBuffer[DType.uint32]):
        """The records were built on the device in the order `order` (nlme/records_device.mojo): the per-record words that
        `diagnostics` and `data_words` answer are put back in the caller's order there, before they come home."""
        self.d_order = order.copy()
        self.placed = True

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
        self._pas_subject(TASK_EBV, False, False)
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

    def look_etas(mut self, mut sub_id: DeviceBuffer[DType.float32], ids: List[Float32], etas: List[Float32],
                  q: Int) raises:
        """`set_etas` at the fitted etas of each subject's ID (`etas`: len(ids) rows of q), looked up on the device
        for subjects whose IDs are there (lane w839): two uploads, one launch, the one wait `set_etas` makes."""
        var d_ids = self.ctx.enqueue_create_buffer[DType.float32](max(1, len(ids)))
        var d_etas = self.ctx.enqueue_create_buffer[DType.float32](max(1, len(etas)))
        if len(ids) > 0 and len(etas) > 0:
            self.ctx.enqueue_copy(dst_buf=d_ids, src_ptr=ids.unsafe_ptr())
            self.ctx.enqueue_copy(dst_buf=d_etas, src_ptr=etas.unsafe_ptr())
        var eta = self._acc()
        self.ctx.enqueue_function[nlme_fitted_eta_kernel](
            sub_id.unsafe_ptr(), d_ids.unsafe_ptr(), d_etas.unsafe_ptr(), Int32(len(ids)), Int32(q), eta,
            Int32(self.n_sub), grid_dim=(_blocks(self.n_sub, NLME_TPB), 1, 1), block_dim=(NLME_TPB, 1, 1),
        )
        self.ctx.synchronize()
        _ = d_ids^
        _ = d_etas^

    def predicted(mut self, phi: List[Float32], mut order: DeviceBuffer[DType.uint32],
                  word: Int, into: Int = 0) raises -> List[Float32]:
        """The diagnostics pass without residuals and its word `word` (DG_PRED, DG_IPRED) in input order, put back on
        the device (lane w839): one value a record comes home, or, for a negative `into`, stays there in the slot it
        names (audit w1041a: no value in the list answered)."""
        self._upload_phi(phi)
        self._pas_subject(TASK_DIAG, False, False)
        var column = self.ctx.enqueue_create_buffer[DType.float32](self.n_rec)
        self.ctx.enqueue_function[nlme_input_order_kernel](
            self.d_dg.unsafe_ptr(), Int32(word), order.unsafe_ptr(), column.unsafe_ptr(), Int32(self.n_rec),
            grid_dim=(_blocks(self.n_rec, NLME_TPB), 1, 1), block_dim=(NLME_TPB, 1, 1),
        )
        if into < 0:
            fold_x_store_into(self.ctx, into, column, self.n_rec)  # (waits)
            _ = column^
            return List[Float32]()
        var res = List[Float32](length=self.n_rec, fill=Float32(0.0))
        self.ctx.enqueue_copy(dst_ptr=res.unsafe_ptr(), src_buf=column)
        self.ctx.synchronize()
        _ = column^
        return res^

    def simulate(mut self, phi: List[Float32], seed: UInt64, n_rep: Int) raises -> List[Float32]:
        self._upload_phi(phi)
        var sim = self.ctx.enqueue_create_buffer[DType.float32](n_rep * self.n_rec)
        var eta = self._acc()
        # replicates 1 .. n_rep - 1 keep their etas here (one word when there are none)
        var more = self.ctx.enqueue_create_buffer[DType.float32](max(1, (n_rep - 1) * self.n_sub * MQ))
        # one replicate runs on the fit's workspace; more replicates (one thread each, every replicate in the one
        # launch) get a workspace of their own for this call (NVIDIA and AMD), allocated with `sim` and `more`
        var units = n_rep * self.n_sub
        var own = n_rep > 1
        var sws = self.ctx.enqueue_create_buffer[DType.float32](pas_ws_words[Self.X](units) if own else 1)
        var wsp: NF = (sws.unsafe_ptr() if own else self.d_lap_ws.unsafe_ptr()).unsafe_origin_cast[MutAnyOrigin]()
        var sp: NI = self.d_spec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var fsp: NF = self.d_fs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var php: NF = self.d_phi.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var rfp: NF = self.d_rf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var rip: NI = self.d_ri.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var offp: NI = self.d_off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var covp: NF = self.d_cov.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var morep: NF = more.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var simp: NF = sim.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        pas_device_simulate[Self.X](self.ctx, sp, fsp, php, rfp, rip, offp, covp, self.ncov, seed, eta, morep, simp,
                            self.n_sub, n_rep, self.n_rec, wsp)
        var res = List[Float32](length=n_rep * self.n_rec, fill=Float32(0.0))
        self.ctx.enqueue_copy(dst_ptr=res.unsafe_ptr(), src_buf=sim)
        self.ctx.synchronize()
        _ = sws^
        _ = more^
        _ = sim^
        return res^

    def data_stage(mut self, word: Int, minus: Bool, scale: Float32) raises:
        """Lane w1120c: one launch of the method's data stage over the state the last evaluation with the gradient left
        on the device (its etas are the trial ones: no `accept` came between; its phi is the one uploaded). Nothing is
        read: the launch is ordered on the one stream before the next evaluation's. The data run alone calls it."""
        var eta = self._trial()
        var sp: NI = self.d_spec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var fsp: NF = self.d_fs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var php: NF = self.d_phi.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var rfp: NF = self.d_rf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var rip: NI = self.d_ri.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var offp: NI = self.d_off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var covp: NF = self.d_cov.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var dgp: NF = self.d_dg.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var wsp: NF = self.d_lap_ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        if self.laplace:
            var r3p: NF = self.d_lap_r3.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var cwp: NF = self.d_lap_carry.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            lap_device_data[Self.X](self.ctx, sp, fsp, php, rfp, rip, offp, covp, self.ncov, eta, cwp, r3p, dgp, word,
                                    minus, scale, wsp, self.n_sub)
        else:
            var scp: NF = self.d_scratch.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var cwp: NF = self.d_pas_carry.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var rpp: NF = self.d_pas_rp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            pas_device_data[Self.X](self.ctx, sp, fsp, php, rfp, rip, offp, covp, self.ncov, eta, scp, cwp, rpp, dgp,
                                    word, minus, scale, wsp, self.n_sub)

    def fo_tangent(mut self, word: Int, along: List[Float32]) raises -> List[Float32]:
        """Audit w1120d: one launch of the first-order method's closed-form mixed derivative along `along` (phi's words)
        over the state the last evaluation left on the device, then the records' words: one upload of p words and the
        one read of `data_words`, whose wait ends the copy and the launch. The data run alone calls it."""
        var d_along = self.ctx.enqueue_create_buffer[DType.float32](max(1, len(along)))
        self.ctx.enqueue_copy(dst_buf=d_along, src_ptr=along.unsafe_ptr())
        var sp: NI = self.d_spec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var fsp: NF = self.d_fs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var php: NF = self.d_phi.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var rfp: NF = self.d_rf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var rip: NI = self.d_ri.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var offp: NI = self.d_off.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var covp: NF = self.d_cov.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var scp: NF = self.d_scratch.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var cwp: NF = self.d_pas_carry.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var alp: NF = d_along.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var dgp: NF = self.d_dg.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var wsp: NF = self.d_lap_ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        pas_device_fo_tangent[Self.X](self.ctx, sp, fsp, php, rfp, rip, offp, covp, self.ncov, scp, cwp, alp, dgp, word,
                                      wsp, self.n_sub)
        var words = self.data_words()
        _ = d_along^  # read by the launch, which the read above waited for
        _ = len(along)
        return words^

    def data_words(mut self) raises -> List[Float32]:
        """The records' diagnostics words as the data stages or `diagnostics` left them: one read (its wait ends the stages
        before it), of the sorted records, or (`placed_by`) of a copy in input order that one launch makes."""
        var dg = List[Float32](length=self.n_rec * DG_STRIDE, fill=Float32(0.0))
        if self.placed:
            var rows = self.ctx.enqueue_create_buffer[DType.float32](self.n_rec * DG_STRIDE)
            self.ctx.enqueue_function[nlme_input_rows_kernel](
                self.d_dg.unsafe_ptr(), self.d_order.unsafe_ptr(), rows.unsafe_ptr(), Int32(self.n_rec),
                grid_dim=(_blocks(self.n_rec, NLME_TPB), 1, 1), block_dim=(NLME_TPB, 1, 1),
            )
            self.ctx.enqueue_copy(dst_ptr=dg.unsafe_ptr(), src_buf=rows)
            self.ctx.synchronize()
            _ = rows^
            return dg^
        self.ctx.enqueue_copy(dst_ptr=dg.unsafe_ptr(), src_buf=self.d_dg)
        self.ctx.synchronize()
        return dg^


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
