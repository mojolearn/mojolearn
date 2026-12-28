# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The survx family on the device (lane cov-nf-b, GPU-gap round, 2026-12-01): the reads of survx/reads.mojo and the
accelerated failure time fit's steps (survx/aft_body.mojo). The reads: the bodies of survx/reads.mojo, one row
(or one read time) per thread, over binary64 words (core/d64_words.mojo: the soft binary64 of core/soft_f64.mojo in
every kernel, so the Apple, NVIDIA and AMD columns write the host column's words).

ONE UPLOAD PER INPUT, ONE LAUNCH (two for the Fine-Gray read: the baseline row of each evaluation time once, then
the rows), ONE DOWNLOAD of the result, one synchronize. No host step between them. The cause-specific read keeps
each row's K relative hazards in its own span of a device workspace the launch sizes (m x K words), never in a
per-thread frame (AGENTS.md: CUDA reserves a kernel's frame for every device thread).

THE AFT FIT (`aft_fit_device_run`): `DeviceAftFit.prepare` is survx/aft.mojo `aft_prepare` on the device (the
moments by the survival family's kernels and fixed-order sums, the standardized rows, the log times and the start's
two passes by survx/aft_body.mojo's bodies, the timeline by a device sort), the rows staying on the device;
`aft_newton_device` runs survx/aft_newton.mojo's Newton bodies as one-thread kernels over a device state, the rows
one per thread (`aft_row_body`) and their fixed-order sums (`dev_colsum`) between them: no host step inside an
iteration, one two-word flag read per evaluation, and the final state downloaded once for the P x P finish
(`aft_finish`, the same host finish as the host column).

Module state: the binding's DeviceContext slot (`_SURVX_DEVCTX_SLOT`, one per tier), nothing else.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from std.memory import bitcast
from survival.common import F64P, mul
from survival.w64 import WP64, IP32, wp
from survival.scan import chunk_count
from survival.cox import cox_predict_at_body
from survival.survival_device import (
    Scratch, Sorter, dev_colsum, dev_seg_scan, _unique_segments, _segments_of_i8, k_cox_moment, k_cox_square,
    k_take_times, k_first_flag,
)
from core.fast_radix_sort import frs_exclusive_scan
from core.device_sort64 import device_sort_ids64
from core.stable_radix_sort import stable_radix_bsum_len
from survival.common import normal_quantile, scan_chunks
from survx.aj import (
    RUN_AJ_FIT, AJW_LEN, AJW_N, AJW_HAS_ENTRY, AJW_DUR, AJW_CODES, AJW_WT, AJW_ENTRY, AJW_CAUSE, AJW_TIMELINE, AJW_NT,
    AJW_ALPHA, AJW_TIMES, AJW_REMOVED, AJW_OBSERVED, AJW_OBSERVED_K, AJW_CENSORED, AJW_ENTRANCE, AJW_AT_RISK,
    AJW_OTIME, AJW_OCIF, AJW_OVAR, AJW_OLOWER, AJW_OUPPER, AJW_OSCALARS, AJ_VAR_COLUMNS, AJ_MIN_CHUNK, aj_keys_body,
    aj_min_chunk_body, aj_base_body, aj_rows_body, aj_removed_part_body, aj_base_entrance_body, aj_entrance_part_body,
    aj_offsets_body, aj_risk_body, aj_km_terms_body, aj_km_offsets_body, aj_km_scan_body, aj_increment_body,
    aj_var_terms_body, aj_out_body,
)
from core.d64_words import D64_ONE, D64_ZERO, dgt, deq, dneg
from survival.w64 import BP8
from survx.finegray import (
    RUN_FG_ROWS, FGW_LEN, FGW_N, FGW_P, FGW_DUR, FGW_CODES, FGW_WT, FGW_X, FGW_CAUSE, FGW_CAP, FGW_OX, FGW_OSTART,
    FGW_OSTOP, FGW_OSTATUS, FGW_OWEIGHT, FGW_OSUBJECT, FGW_OSCALARS, fg_table_body, fg_shift_body, fg_total_body,
    fg_terms_body, fg_curve_body, fg_flag_body, fg_qmax_body, fg_count_body, fg_rows_body,
)
from survx.aft_body import (
    aft_row_body, aft_standardize_body, aft_log_body, aft_start_first_body, aft_start_mid_body, aft_start_second_body,
    aft_start_finish_body, aft_uncentred_body, aft_layout, AftLayout,
)
from survx.aft_newton import (
    NS_FLAG, AFT_RUNNING, AFT_CONVERGED, ns_b, ns_cb, ns_sums, ns_len, aft_start_body, aft_direction_body,
    aft_candidate_body, aft_accept_body, aft_state_errors,
)
from survx.aft import (
    AftFit, AftPrepared, aft_state_init, aft_finish, aft_width, aft_who, aft_publish, aft_constant_column, RUN_AFT_FIT,
    FW_LEN, FW_KIND, FW_N, FW_P, FW_X, FW_T, FW_D, FW_WT, FW_PEN, FW_PREC, FW_RPREC, FW_MAXSTEPS, FW_INIT, FW_XA,
    FW_Q, FW_IC,
)
from survx.reads import (
    READ_AFT, READ_CSH, READ_FG, READ_AJ, R_LEN, R_OP, R_M, R_P, R_NT, R_KIND, R_READ, R_K, R_WHICH, R_NB, R_EPS,
    R_LOGS, R_X, R_PARAMS, R_MEAN, R_TIMES, R_BASE, R_CURVE, R_DST, R_NPARAMS, R_NDST, R_OWN, R_XA, R_IC, R_Q, R_SC, request_ptr, word_at,
    aft_read_body, csh_read_row, fg_read_body, aj_read_body, AJ_INTERPOLATE,
)
from core.fold_x_wide import fold_x_wide_fill

comptime SURVX_TPB = 128
comptime _SURVX_DEVCTX_SLOT = (
    "MojolearnXSurvxContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnXSurvxContextFastV1"
)


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def _grid(total: Int) -> Int:
    return (max(total, 1) + SURVX_TPB - 1) // SURVX_TPB


# ================================================================ kernels (each the body of survx/reads.mojo)


def k_survx_aft(kind: Int32, read_kind: Int32, eps: UInt64, x: WP64, p: Int32, params: WP64, log_scale: UInt64,
                times: WP64, nt: Int32, dst: WP64, m: Int32):
    var i = _tid()
    if i >= Int(m):
        return
    aft_read_body[True](i, Int(kind), Int(read_kind), eps, x, Int(p), params, log_scale, times, Int(nt), dst, Int(m), x, 1, 0, 1)


def k_survx_aft_covariates(kind: Int32, read_kind: Int32, eps: UInt64, x: WP64, p: Int32, params: WP64, times: WP64,
                           nt: Int32, dst: WP64, m: Int32, xa: WP64, ic: Int32, q: Int32, sc: Int32):
    """`k_survx_aft` for a fit with ancillary covariates or without an intercept."""
    var i = _tid()
    if i >= Int(m):
        return
    aft_read_body[False](i, Int(kind), Int(read_kind), eps, x, Int(p), params, D64_ZERO, times, Int(nt), dst, Int(m), xa,
                         Int(ic), Int(q), Int(sc))


def k_survx_csh(x: WP64, p: Int32, mean: WP64, params: WP64, k_count: Int32, which: Int32, base_t: WP64,
                u_count: Int32, hazard: WP64, times: WP64, nt: Int32, work: WP64, dst: WP64, m: Int32):
    var i = _tid()
    if i >= Int(m):
        return
    csh_read_row(i, x, Int(p), mean, params, Int(k_count), Int(which), base_t, Int(u_count), hazard, times,
                 Int(nt), work.unsafe_offset(i * Int(k_count)), dst, Int(m))


def k_survx_fg_at(times: WP64, nt: Int32, base_t: WP64, nb: Int32, at_idx: IP32):
    var c = _tid()
    if c >= Int(nt):
        return
    cox_predict_at_body(c, times, base_t, Int(nb), at_idx)


def k_survx_fg(x: WP64, params: WP64, mean: WP64, times: WP64, nt: Int32, at_idx: IP32, base_t: WP64, nb: Int32,
               strata: IP32, cum: WP64, dst: WP64, m: Int32, p: Int32):
    var i = _tid()
    if i >= Int(m):
        return
    fg_read_body(i, x, params, mean, times, Int(nt), at_idx, base_t, Int(nb), strata, cum, dst, Int(m), Int(p))


def k_survx_aj[INTERPOLATE: Bool](times: WP64, cif: WP64, count: Int32, xs: WP64, dst: WP64, n: Int32):
    var j = _tid()
    if j >= Int(n):
        return
    aj_read_body[INTERPOLATE](j, times, cif, Int(count), xs, dst)


def k_survx_zero_i32(dst: IP32, n: Int32):
    var i = _tid()
    if i >= Int(n):
        return
    dst[unsafe_offset=i] = Int32(0)


# ================================================================ transfers


def _up(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.uint64]:
    """`n` host words at `addr` (a float64 buffer the door keeps alive for the call) in a new device buffer."""
    return transfer_upload_ptr[DType.uint64](
        ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr), n, max(n, 1),
    )


def _down(ctx: DeviceContext, buf: DeviceBuffer[DType.uint64], n: Int, addr: Int) raises:
    """The first `n` words of `buf` into the host buffer at `addr`; waits."""
    if n <= 0:
        ctx.synchronize()
        return
    var view = buf.create_sub_buffer[DType.uint64](0, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    ctx.synchronize()
    _ = view^


# ================================================================ RUN


def survx_reads_device(address: Int, count: Int) raises:
    """RUN of one read request (survx/reads.mojo) on this image's device."""
    if count != R_LEN:
        raise Error("RuntimeError: survx read request of " + String(count) + " words")
    var r = request_ptr(address)
    var op = r[unsafe_offset=R_OP]
    var m = r[unsafe_offset=R_M]
    var p = r[unsafe_offset=R_P]
    var nt = r[unsafe_offset=R_NT]
    var nb = r[unsafe_offset=R_NB]
    var n_dst = r[unsafe_offset=R_NDST]
    var ctx = process_ctx[_SURVX_DEVCTX_SLOT]()
    var dst = ctx.enqueue_create_buffer[DType.uint64](max(n_dst, 1))
    if op == READ_AFT:
        var x = _up(ctx, r[unsafe_offset=R_X], m * p)
        var params = _up(ctx, r[unsafe_offset=R_PARAMS], r[unsafe_offset=R_NPARAMS])
        var times = _up(ctx, r[unsafe_offset=R_TIMES], nt)
        var q = r[unsafe_offset=R_Q]
        var xa = _up(ctx, r[unsafe_offset=R_XA], m * q)
        if r[unsafe_offset=R_OWN] == 0:
            ctx.enqueue_function[k_survx_aft](
                Int32(r[unsafe_offset=R_KIND]), Int32(r[unsafe_offset=R_READ]), word_at(r, R_EPS), x.unsafe_ptr(), Int32(p),
                params.unsafe_ptr(), word_at(r, R_LOGS), times.unsafe_ptr(), Int32(nt), dst.unsafe_ptr(), Int32(m),
                grid_dim=(_grid(m), 1, 1), block_dim=(SURVX_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[k_survx_aft_covariates](
                Int32(r[unsafe_offset=R_KIND]), Int32(r[unsafe_offset=R_READ]), word_at(r, R_EPS), x.unsafe_ptr(), Int32(p),
                params.unsafe_ptr(), times.unsafe_ptr(), Int32(nt), dst.unsafe_ptr(), Int32(m), xa.unsafe_ptr(),
                Int32(r[unsafe_offset=R_IC]), Int32(q), Int32(r[unsafe_offset=R_SC]),
                grid_dim=(_grid(m), 1, 1), block_dim=(SURVX_TPB, 1, 1),
            )
        _down(ctx, dst, n_dst, r[unsafe_offset=R_DST])
        _ = xa^
        _ = x^
        _ = params^
        _ = times^
    elif op == READ_CSH:
        var k_count = r[unsafe_offset=R_K]
        var x = _up(ctx, r[unsafe_offset=R_X], m * p)
        var mean = _up(ctx, r[unsafe_offset=R_MEAN], p)
        var params = _up(ctx, r[unsafe_offset=R_PARAMS], r[unsafe_offset=R_NPARAMS])
        var base_t = _up(ctx, r[unsafe_offset=R_BASE], nb)
        var hazard = _up(ctx, r[unsafe_offset=R_CURVE], k_count * nb)
        var times = _up(ctx, r[unsafe_offset=R_TIMES], nt)
        var work = ctx.enqueue_create_buffer[DType.uint64](max(m * k_count, 1))
        ctx.enqueue_function[k_survx_csh](
            x.unsafe_ptr(), Int32(p), mean.unsafe_ptr(), params.unsafe_ptr(), Int32(k_count), Int32(r[unsafe_offset=R_WHICH]),
            base_t.unsafe_ptr(), Int32(nb), hazard.unsafe_ptr(), times.unsafe_ptr(), Int32(nt), work.unsafe_ptr(),
            dst.unsafe_ptr(), Int32(m), grid_dim=(_grid(m), 1, 1), block_dim=(SURVX_TPB, 1, 1),
        )
        _down(ctx, dst, n_dst, r[unsafe_offset=R_DST])
        _ = x^
        _ = mean^
        _ = params^
        _ = base_t^
        _ = hazard^
        _ = times^
        _ = work^
    elif op == READ_FG:
        var x = _up(ctx, r[unsafe_offset=R_X], m * p)
        var params = _up(ctx, r[unsafe_offset=R_PARAMS], r[unsafe_offset=R_NPARAMS])
        var mean = _up(ctx, r[unsafe_offset=R_MEAN], p)
        var times = _up(ctx, r[unsafe_offset=R_TIMES], nt)
        var base_t = _up(ctx, r[unsafe_offset=R_BASE], nb)
        var cum = _up(ctx, r[unsafe_offset=R_CURVE], nb)
        var at_idx = ctx.enqueue_create_buffer[DType.int32](max(nt, 1))
        var strata = ctx.enqueue_create_buffer[DType.int32](max(m, 1))
        ctx.enqueue_function[k_survx_zero_i32](
            strata.unsafe_ptr(), Int32(m), grid_dim=(_grid(m), 1, 1), block_dim=(SURVX_TPB, 1, 1),
        )
        if nt > 0:
            ctx.enqueue_function[k_survx_fg_at](
                times.unsafe_ptr(), Int32(nt), base_t.unsafe_ptr(), Int32(nb), at_idx.unsafe_ptr(),
                grid_dim=(_grid(nt), 1, 1), block_dim=(SURVX_TPB, 1, 1),
            )
        ctx.enqueue_function[k_survx_fg](
            x.unsafe_ptr(), params.unsafe_ptr(), mean.unsafe_ptr(), times.unsafe_ptr(), Int32(nt),
            at_idx.unsafe_ptr(), base_t.unsafe_ptr(), Int32(nb), strata.unsafe_ptr(), cum.unsafe_ptr(),
            dst.unsafe_ptr(), Int32(m), Int32(p), grid_dim=(_grid(m), 1, 1), block_dim=(SURVX_TPB, 1, 1),
        )
        _down(ctx, dst, n_dst, r[unsafe_offset=R_DST])
        _ = x^
        _ = params^
        _ = mean^
        _ = times^
        _ = base_t^
        _ = cum^
        _ = at_idx^
        _ = strata^
    elif op == READ_AJ:
        var base_t = _up(ctx, r[unsafe_offset=R_BASE], nb)
        var cif = _up(ctx, r[unsafe_offset=R_CURVE], nb)
        # the read times: host float64 words, or a slot's float32 column widened there (lane w839: core/fold_x_wide.mojo)
        var xs = _up(ctx, r[unsafe_offset=R_TIMES], m if r[unsafe_offset=R_TIMES] > 0 else 0)
        var narrow = List[DeviceBuffer[DType.float32]]()
        if r[unsafe_offset=R_TIMES] < 0:
            xs = ctx.enqueue_create_buffer[DType.uint64](max(m, 1))
            narrow.append(fold_x_wide_fill(ctx, xs, r[unsafe_offset=R_TIMES], m))
        if r[unsafe_offset=R_KIND] == AJ_INTERPOLATE:
            ctx.enqueue_function[k_survx_aj[True]](
                base_t.unsafe_ptr(), cif.unsafe_ptr(), Int32(nb), xs.unsafe_ptr(), dst.unsafe_ptr(), Int32(m),
                grid_dim=(_grid(m), 1, 1), block_dim=(SURVX_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[k_survx_aj[False]](
                base_t.unsafe_ptr(), cif.unsafe_ptr(), Int32(nb), xs.unsafe_ptr(), dst.unsafe_ptr(), Int32(m),
                grid_dim=(_grid(m), 1, 1), block_dim=(SURVX_TPB, 1, 1),
            )
        _down(ctx, dst, n_dst, r[unsafe_offset=R_DST])
        _ = base_t^
        _ = cif^
        _ = narrow^
        _ = xs^
    else:
        raise Error("RuntimeError: unknown survx read " + String(op))
    _ = dst^


# ================================================================ the AFT fit


def k_survx_aft_rows(kind: Int32, z: WP64, p: Int32, y: WP64, d: WP64, wt: WP64, b: WP64, big_p: Int32,
                     width: Int32, dst: WP64, n: Int32):
    var i = _tid()
    if i >= Int(n):
        return
    aft_row_body[True](i, Int(kind), z, Int(p), y, d, wt, b, Int(big_p), Int(width), dst, z, 1, 0, 1)


def k_survx_aft_rows_covariates(kind: Int32, z: WP64, p: Int32, y: WP64, d: WP64, wt: WP64, b: WP64, big_p: Int32,
                                width: Int32, dst: WP64, n: Int32, za: WP64, ic: Int32, q: Int32, sc: Int32):
    """`k_survx_aft_rows` for a fit with ancillary covariates or without an intercept."""
    var i = _tid()
    if i >= Int(n):
        return
    aft_row_body[False](i, Int(kind), z, Int(p), y, d, wt, b, Int(big_p), Int(width), dst, za, Int(ic), Int(q), Int(sc))


def k_survx_aft_uncentred(mean: WP64, std: WP64, p: Int32):
    var j = _tid()
    if j < Int(p):
        aft_uncentred_body(j, mean, std)


def k_survx_aft_standardize(x: WP64, mean: WP64, std: WP64, z: WP64, p: Int32, n: Int32):
    var i = _tid()
    if i >= Int(n):
        return
    aft_standardize_body(i, x, mean, std, z, Int(p))


def k_survx_aft_log(t: WP64, y: WP64, n: Int32):
    var i = _tid()
    if i >= Int(n):
        return
    aft_log_body(i, t, y)


def k_survx_aft_start_first(y: WP64, wt: WP64, wk: WP64, n: Int32):
    var i = _tid()
    if i >= Int(n):
        return
    aft_start_first_body(i, y, wt, wk)


def k_survx_aft_start_mid(sums: WP64, st: WP64, intercept: Int32):
    if _tid() == 0:
        aft_start_mid_body(sums, st, intercept != Int32(0))


def k_survx_aft_start_second(y: WP64, wt: WP64, st: WP64, wk: WP64, n: Int32):
    var i = _tid()
    if i >= Int(n):
        return
    aft_start_second_body(i, y, wt, st, wk)


def k_survx_aft_start_finish(spread: WP64, st: WP64):
    if _tid() == 0:
        aft_start_finish_body(spread, st)


def k_survx_aft_newton_start(ns: WP64, p: Int32, big_p: Int32):
    if _tid() == 0:
        aft_start_body(ns, Int(p), Int(big_p))


def k_survx_aft_direction(ns: WP64, big_p: Int32):
    if _tid() == 0:
        aft_direction_body(ns, Int(big_p))


def k_survx_aft_candidate(ns: WP64, big_p: Int32):
    if _tid() == 0:
        aft_candidate_body(ns, Int(big_p))


def k_survx_aft_accept(ns: WP64, p: Int32, big_p: Int32):
    if _tid() == 0:
        aft_accept_body(ns, Int(p), Int(big_p))


def _dptr(buf: DeviceBuffer[DType.uint64], offset: Int) -> WP64:
    """A word pointer `offset` words into a device buffer."""
    return wp(Int(buf.unsafe_ptr()) + 8 * offset)


struct DeviceAftFit(Movable):
    """One AFT fit on the device: the prepared rows (z, y, events, weights), the work rows, the Newton state and the
    sums' scratch, created once per fit (survx/aft.mojo `AftSteps` and `aft_prepare` on the device column)."""
    var ctx: DeviceContext
    var kind: Int
    var n: Int
    var p: Int
    var big_p: Int
    var width: Int
    var lay: AftLayout
    var z: DeviceBuffer[DType.uint64]
    var za: DeviceBuffer[DType.uint64]
    var y: DeviceBuffer[DType.uint64]
    var d: DeviceBuffer[DType.uint64]
    var wt: DeviceBuffer[DType.uint64]
    var rows: DeviceBuffer[DType.uint64]
    var ns: DeviceBuffer[DType.uint64]
    var scratch: Scratch

    def __init__(out self, ctx: DeviceContext, kind: Int, n: Int, lay: AftLayout, d: F64P, wt: F64P) raises:
        var p = lay.p
        self.ctx = ctx
        self.kind = kind
        self.n = n
        self.p = p
        self.big_p = lay.total
        self.width = aft_width(self.big_p)
        self.lay = lay
        self.za = ctx.enqueue_create_buffer[DType.uint64](max(n * lay.q, 1))
        self.z = ctx.enqueue_create_buffer[DType.uint64](max(n * p, 1))
        self.y = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
        self.d = _up(ctx, Int(d), n)
        self.wt = _up(ctx, Int(wt), n)
        self.rows = ctx.enqueue_create_buffer[DType.uint64](max(n, 1) * self.width)
        self.ns = ctx.enqueue_create_buffer[DType.uint64](ns_len(self.big_p, self.width))
        self.scratch = Scratch(ctx, chunk_count(n) * max(self.width, max(p, 2)), chunk_count(n))

    def design(mut self, x: F64P, ancillary: Bool, who: String, mut mean: List[Float64],
               mut std: List[Float64]) raises:
        """One parameter's covariates standardized on the device (survx/aft.mojo `_aft_design`): the location's rows
        into `z`, the ancillary parameter's into `za`, their moments into `mean` and `std`."""
        var ctx = self.ctx
        var n = self.n
        var p = self.lay.q if ancillary else self.lay.p
        var centred = (self.lay.sc if ancillary else self.lay.ic) == 1
        if p > 0:
            var xb = _up(ctx, Int(x), n * p)
            var mb = ctx.enqueue_create_buffer[DType.uint64](p)
            var sb = ctx.enqueue_create_buffer[DType.uint64](p)
            dev_colsum(ctx, xb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, p,
                       mb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), self.scratch)
            ctx.enqueue_function[k_cox_moment](
                mb.unsafe_ptr(), Int32(p), Int32(n), Int32(0), grid_dim=(_grid(p), 1, 1), block_dim=(SURVX_TPB, 1, 1),
            )
            var dev = ctx.enqueue_create_buffer[DType.uint64](n * p)
            ctx.enqueue_function[k_cox_square](
                xb.unsafe_ptr(), mb.unsafe_ptr(), dev.unsafe_ptr(), Int32(n), Int32(p),
                grid_dim=(_grid(n), 1, 1), block_dim=(SURVX_TPB, 1, 1),
            )
            dev_colsum(ctx, dev.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, p,
                       sb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), self.scratch)
            ctx.enqueue_function[k_cox_moment](
                sb.unsafe_ptr(), Int32(p), Int32(n), Int32(1), grid_dim=(_grid(p), 1, 1), block_dim=(SURVX_TPB, 1, 1),
            )
            if not centred:
                ctx.enqueue_function[k_survx_aft_uncentred](
                    mb.unsafe_ptr(), sb.unsafe_ptr(), Int32(p), grid_dim=(_grid(p), 1, 1), block_dim=(SURVX_TPB, 1, 1),
                )
            var rows = self.z.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            if ancillary:
                rows = self.za.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            ctx.enqueue_function[k_survx_aft_standardize](
                xb.unsafe_ptr(), mb.unsafe_ptr(), sb.unsafe_ptr(), rows, Int32(p), Int32(n),
                grid_dim=(_grid(n), 1, 1), block_dim=(SURVX_TPB, 1, 1),
            )
            _down(ctx, mb, p, Int(mean.unsafe_ptr()))
            _down(ctx, sb, p, Int(std.unsafe_ptr()))
            _ = xb^
            _ = mb^
            _ = sb^
            _ = dev^
            if centred:
                aft_constant_column(std, p, who, String("ancillary") if ancillary else String("X"))

    def prepare(mut self, x: F64P, xa: F64P, t: F64P, who: String) raises -> AftPrepared:
        """survx/aft.mojo `aft_prepare` on the device: the moments (the survival family's kernels and fixed-order
        sums), the standardized rows and log times (kept here), the start's two passes, and the timeline (a device
        sort and its unique values). Downloads: the moments (the constant-column check, as the survival Cox fit),
        the three start words, the unique-value count (one word) and the timeline."""
        var ctx = self.ctx
        var n = self.n
        var p = self.p
        var lay = self.lay
        var mean = List[Float64](length=max(p, 1), fill=0.0)
        var std = List[Float64](length=max(p, 1), fill=1.0)
        self.design(x, False, who, mean, std)
        var amean = List[Float64](length=max(lay.q, 1), fill=0.0)
        var astd = List[Float64](length=max(lay.q, 1), fill=1.0)
        self.design(xa, True, who, amean, astd)
        var tb = _up(ctx, Int(t), n)
        ctx.enqueue_function[k_survx_aft_log](
            tb.unsafe_ptr(), self.y.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURVX_TPB, 1, 1),
        )
        # the start: (w y, w) rows and their sums, ybar, then w (y - ybar)^2 and its sum, then s0 (all on the device)
        var wk = ctx.enqueue_create_buffer[DType.uint64](max(n, 1) * 2)
        var sums = ctx.enqueue_create_buffer[DType.uint64](2)
        var st = ctx.enqueue_create_buffer[DType.uint64](3)
        ctx.enqueue_function[k_survx_aft_start_first](
            self.y.unsafe_ptr(), self.wt.unsafe_ptr(), wk.unsafe_ptr(), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURVX_TPB, 1, 1),
        )
        dev_colsum(ctx, wk.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, 2,
                   sums.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), self.scratch)
        ctx.enqueue_function[k_survx_aft_start_mid](
            sums.unsafe_ptr(), st.unsafe_ptr(), Int32(lay.ic), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
        )
        ctx.enqueue_function[k_survx_aft_start_second](
            self.y.unsafe_ptr(), self.wt.unsafe_ptr(), st.unsafe_ptr(), wk.unsafe_ptr(), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURVX_TPB, 1, 1),
        )
        dev_colsum(ctx, wk.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, 1,
                   sums.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), self.scratch)
        ctx.enqueue_function[k_survx_aft_start_finish](
            sums.unsafe_ptr(), st.unsafe_ptr(), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
        )
        var start = List[Float64](length=3, fill=0.0)
        _down(ctx, st, 3, Int(start.unsafe_ptr()))
        # the timeline: the durations' order by (value, index) and their unique values
        var sorter = Sorter(ctx, n)
        sorter.by_words(ctx, tb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
        var bounds = ctx.enqueue_create_buffer[DType.int32](n + 1)
        var dummy = ctx.enqueue_create_buffer[DType.int32](1)
        var count = _unique_segments(ctx, sorter.vals.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                     tb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, sorter.bsum,
                                     bounds.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                     dummy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
        var times = ctx.enqueue_create_buffer[DType.uint64](max(count, 1))
        if count > 0:
            ctx.enqueue_function[k_take_times](
                sorter.vals.unsafe_ptr(), bounds.unsafe_ptr(), tb.unsafe_ptr(), times.unsafe_ptr(), Int32(count),
                grid_dim=(_grid(count), 1, 1), block_dim=(SURVX_TPB, 1, 1),
            )
        var timeline = List[Float64](length=count, fill=0.0)
        _down(ctx, times, count, Int(timeline.unsafe_ptr()))
        _ = tb^
        _ = wk^
        _ = sums^
        _ = st^
        _ = sorter^
        _ = bounds^
        _ = dummy^
        _ = times^
        return AftPrepared(mean^, std^, List[Float64](), List[Float64](), start[0], start[1], start[2], timeline^,
                           lay, amean^, astd^, List[Float64]())

    def sums(mut self, at_b: Int) raises:
        """The rows at the state's parameters ns[at_b ..] and their fixed-order sums into the state's sums."""
        var ctx = self.ctx
        if self.lay.plain(self.kind):
            ctx.enqueue_function[k_survx_aft_rows](
                Int32(self.kind), self.z.unsafe_ptr(), Int32(self.p), self.y.unsafe_ptr(), self.d.unsafe_ptr(),
                self.wt.unsafe_ptr(), _dptr(self.ns, at_b), Int32(self.big_p), Int32(self.width),
                self.rows.unsafe_ptr(), Int32(self.n), grid_dim=(_grid(self.n), 1, 1), block_dim=(SURVX_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[k_survx_aft_rows_covariates](
                Int32(self.kind), self.z.unsafe_ptr(), Int32(self.p), self.y.unsafe_ptr(), self.d.unsafe_ptr(),
                self.wt.unsafe_ptr(), _dptr(self.ns, at_b), Int32(self.big_p), Int32(self.width),
                self.rows.unsafe_ptr(), Int32(self.n), self.za.unsafe_ptr(), Int32(self.lay.ic), Int32(self.lay.q),
                Int32(self.lay.sc), grid_dim=(_grid(self.n), 1, 1), block_dim=(SURVX_TPB, 1, 1),
            )
        dev_colsum(ctx, self.rows.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), self.n, self.width,
                   _dptr(self.ns, ns_sums(self.big_p)), self.scratch)

    def flags(mut self) raises -> Tuple[Int, Int]:
        """The state's flag and accepted words (NS_FLAG, NS_ACC: adjacent), one read."""
        var got = List[UInt64](length=2, fill=UInt64(0))
        var view = self.ns.create_sub_buffer[DType.uint64](NS_FLAG, 2)
        self.ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(got.unsafe_ptr())),
                              src_buf=view)
        self.ctx.synchronize()
        _ = view^
        return (Int(got[0]), Int(got[1]))


def aft_newton_device(mut f: DeviceAftFit, prep: AftPrepared, penalty: Float64, precision: Float64,
                      r_precision: Float64, max_steps: Int, who: String, init_addr: Int = 0) raises -> AftFit:
    """survx/aft.mojo `aft_newton_host` on the device: the same bodies (survx/aft_newton.mojo) as one-thread
    kernels over the device state, the rows and sums at b or cb; one two-word read per evaluation (the flag and the
    line search's accepted word); the final state comes back once for the P x P finish."""
    var ctx = f.ctx
    var big_p = f.big_p
    var p = f.p
    var state = aft_state_init(prep, f.kind, p, penalty, precision, r_precision, f.width, init_addr)
    ctx.enqueue_copy(dst_buf=f.ns, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](
        unsafe_from_address=Int(state.unsafe_ptr())))
    var ns = f.ns.unsafe_ptr()
    f.sums(ns_b(big_p))
    ctx.enqueue_function[k_survx_aft_newton_start](ns, Int32(p), Int32(big_p), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
    var fl = f.flags()
    aft_state_errors(fl[0], who)
    var it = 0
    while True:  # driver-loop: over Newton iterations
        if fl[0] != AFT_RUNNING or it >= max_steps:
            break
        it += 1
        ctx.enqueue_function[k_survx_aft_direction](ns, Int32(big_p), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
        fl = f.flags()
        if fl[0] != AFT_RUNNING:
            break
        for _ in range(31):  # driver-loop: over the line search's pinned halvings
            ctx.enqueue_function[k_survx_aft_candidate](ns, Int32(big_p), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
            f.sums(ns_cb(big_p))
            ctx.enqueue_function[k_survx_aft_accept](
                ns, Int32(p), Int32(big_p), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
            )
            fl = f.flags()
            if fl[1] == 1 or fl[0] != AFT_RUNNING:
                break
    aft_state_errors(fl[0], who)
    _down(ctx, f.ns, len(state), Int(state.unsafe_ptr()))
    return aft_finish(prep, f.kind, p, state, it, fl[0] == AFT_CONVERGED, who)


def aft_fit_device_run(address: Int, count: Int) raises:
    """RUN of an AFT fit request (survx/aft.mojo FW_*) on this image's device; the fit is published into the
    request's output buffers."""
    if count != FW_LEN:
        raise Error("RuntimeError: survx fit request of " + String(count) + " words")
    var r = request_ptr(address)
    var kind = r[unsafe_offset=FW_KIND]
    var n = r[unsafe_offset=FW_N]
    var p = r[unsafe_offset=FW_P]
    var who = aft_who(kind)
    var penalizer = bitcast[DType.float64](Int64(r[unsafe_offset=FW_PEN]))
    var precision = bitcast[DType.float64](Int64(r[unsafe_offset=FW_PREC]))
    var r_precision = bitcast[DType.float64](Int64(r[unsafe_offset=FW_RPREC]))
    var ctx = process_ctx[_SURVX_DEVCTX_SLOT]()
    var lay = aft_layout(kind, p, r[unsafe_offset=FW_Q], r[unsafe_offset=FW_IC] != 0)
    var f = DeviceAftFit(ctx, kind, n, lay, F64P(unsafe_from_address=r[unsafe_offset=FW_D]), F64P(unsafe_from_address=r[unsafe_offset=FW_WT]))
    var prep = f.prepare(F64P(unsafe_from_address=r[unsafe_offset=FW_X]), F64P(unsafe_from_address=r[unsafe_offset=FW_XA]),
                         F64P(unsafe_from_address=r[unsafe_offset=FW_T]), who)
    var fit = aft_newton_device(f, prep, mul(penalizer, prep.total), precision, r_precision, r[unsafe_offset=FW_MAXSTEPS], who,
                                r[unsafe_offset=FW_INIT])
    aft_publish(fit, r, lay.total, p)
    _ = f^
    _ = prep^


# ================================================================ the Fine-Gray rows


def k_fg_max0(dur: WP64, codes: WP64, cause: UInt64, n: Int32, part: WP64):
    """t_max's first level: the largest duration with the cause of interest in each chunk of SURVX_TPB rows (a
    maximum: exact in any order); -1 when the chunk has none."""
    var c = _tid()
    var lo = c * SURVX_TPB
    if lo >= Int(n):
        return
    var b = dneg(D64_ONE)
    for i in range(lo, min(lo + SURVX_TPB, Int(n))):  # small-loop(one chunk's rows)
        if deq(codes[unsafe_offset=i], cause) and dgt(dur[unsafe_offset=i], b):
            b = dur[unsafe_offset=i]
    part[unsafe_offset=c] = b


def k_fg_max(src: WP64, rows: Int32, part: WP64):
    """t_max's next level: the largest word of each chunk of SURVX_TPB partials."""
    var c = _tid()
    var lo = c * SURVX_TPB
    if lo >= Int(rows):
        return
    var b = src[unsafe_offset=lo]
    for i in range(lo + 1, min(lo + SURVX_TPB, Int(rows))):  # small-loop(one chunk's partials)
        if dgt(src[unsafe_offset=i], b):
            b = src[unsafe_offset=i]
    part[unsafe_offset=c] = b


def k_fg_table(ids: IP32, starts: IP32, dur: WP64, codes: WP64, wt: WP64, seg_of: IP32, seg_t: WP64, rem: WP64,
               cen: WP64, u_count: Int32):
    var s = _tid()
    if s < Int(u_count):
        fg_table_body(s, ids, starts, dur, codes, wt, seg_of, seg_t, rem, cen)


def k_fg_shift(rem: WP64, shifted: WP64, u_count: Int32):
    var s = _tid()
    if s < Int(u_count):
        fg_shift_body(s, rem, shifted)


def k_fg_total(shifted: WP64, rem: WP64, u_count: Int32, tot: WP64):
    if _tid() == 0:
        fg_total_body(shifted, rem, Int(u_count), tot)


def k_fg_terms(shifted: WP64, cen: WP64, lg: WP64, tot: WP64, u_count: Int32):
    var s = _tid()
    if s < Int(u_count):
        fg_terms_body(s, shifted, cen, lg, tot)


def k_fg_curve(lg: WP64, g_seg: WP64, cen: WP64, flags: BP8, u_count: Int32):
    var s = _tid()
    if s < Int(u_count):
        fg_curve_body(s, lg, g_seg)
        fg_flag_body(s, cen, flags)


def k_fg_qmax(jp: IP32, n_jumps: Int32, seg_t: WP64, t_max: UInt64, dst: IP32):
    if _tid() == 0:
        dst[unsafe_offset=0] = Int32(fg_qmax_body(jp, Int(n_jumps), seg_t, t_max))


def k_fg_count(dur: WP64, codes: WP64, cause: UInt64, t_max: UInt64, seg_of: IP32, g_seg: WP64, jp: IP32,
               n_jumps: Int32, q_max: IP32, counts: IP32, offs: IP32, n: Int32):
    var i = _tid()
    if i < Int(n):
        fg_count_body(i, dur, codes, cause, t_max, seg_of, g_seg, jp, Int(n_jumps), Int(q_max[unsafe_offset=0]), counts)
        offs[unsafe_offset=i] = counts[unsafe_offset=i]


def k_fg_rows_total(offs: IP32, counts: IP32, n: Int32, dst: IP32):
    if _tid() == 0:
        dst[unsafe_offset=0] = offs[unsafe_offset=Int(n) - 1] + counts[unsafe_offset=Int(n) - 1]


def k_fg_rows(dur: WP64, codes: WP64, wt: WP64, x: WP64, p: Int32, cause: UInt64, t_max: UInt64, seg_of: IP32,
              seg_t: WP64, g_seg: WP64, jp: IP32, n_jumps: Int32, q_max: IP32, offs: IP32, dst_x: WP64,
              dst_start: WP64, dst_stop: WP64, dst_status: WP64, dst_weight: WP64, dst_subject: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        fg_rows_body(i, dur, codes, wt, x, Int(p), cause, t_max, seg_of, seg_t, g_seg, jp, Int(n_jumps),
                     Int(q_max[unsafe_offset=0]), offs, dst_x, dst_start, dst_stop, dst_status, dst_weight, dst_subject)


def _down_i32(ctx: DeviceContext, buf: DeviceBuffer[DType.int32]) raises -> Int:
    """The first word of an Int32 buffer (a count that sizes the next buffers); waits."""
    var got = List[Int32](length=1, fill=Int32(0))
    var view = buf.create_sub_buffer[DType.int32](0, 1)
    ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(got.unsafe_ptr())),
                     src_buf=view)
    ctx.synchronize()
    _ = view^
    return Int(got[0])


def fg_expand_device(address: Int, count: Int) raises:
    """A Fine-Gray row request (survx/finegray.mojo FGW_*) on this image's device: survx/finegray.mojo's bodies one
    unit per thread, the survival family's sort, segments and fixed-order scans between them. Reads: t_max (the
    refusal), the unique-time count, the jump count and the row count (one word each, each sizing the next buffers),
    then the rows."""
    if count != FGW_LEN:
        raise Error("RuntimeError: survx row request of " + String(count) + " words")
    var r = request_ptr(address)
    var n = r[unsafe_offset=FGW_N]
    var p = r[unsafe_offset=FGW_P]
    var cause = bitcast[DType.uint64](Int64(r[unsafe_offset=FGW_CAUSE]))
    var ctx = process_ctx[_SURVX_DEVCTX_SLOT]()
    var dur = _up(ctx, r[unsafe_offset=FGW_DUR], n)
    var codes = _up(ctx, r[unsafe_offset=FGW_CODES], n)
    var wt = _up(ctx, r[unsafe_offset=FGW_WT], n)
    var x = _up(ctx, r[unsafe_offset=FGW_X], n * p)
    # t_max, a maximum by levels of chunks
    var rows = (n + SURVX_TPB - 1) // SURVX_TPB
    var part_a = ctx.enqueue_create_buffer[DType.uint64](max(rows, 1))
    var part_b = ctx.enqueue_create_buffer[DType.uint64](max(rows, 1))
    ctx.enqueue_function[k_fg_max0](
        dur.unsafe_ptr(), codes.unsafe_ptr(), cause, Int32(n), part_a.unsafe_ptr(),
        grid_dim=(_grid(rows), 1, 1), block_dim=(SURVX_TPB, 1, 1),
    )
    var in_a = True
    while rows > 1:  # driver-loop: over the maximum's levels (log n)
        var next = (rows + SURVX_TPB - 1) // SURVX_TPB
        if in_a:
            ctx.enqueue_function[k_fg_max](
                part_a.unsafe_ptr(), Int32(rows), part_b.unsafe_ptr(), grid_dim=(_grid(next), 1, 1),
                block_dim=(SURVX_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[k_fg_max](
                part_b.unsafe_ptr(), Int32(rows), part_a.unsafe_ptr(), grid_dim=(_grid(next), 1, 1),
                block_dim=(SURVX_TPB, 1, 1),
            )
        in_a = not in_a
        rows = next
    var top = List[Float64](length=1, fill=0.0)
    if in_a:
        _down(ctx, part_a, 1, Int(top.unsafe_ptr()))
    else:
        _down(ctx, part_b, 1, Int(top.unsafe_ptr()))
    var t_max = top[0]
    if not (t_max > 0.0):
        raise Error("ValueError: FineGrayFitter: no subject has an event of the cause of interest")
    var tmw = bitcast[DType.uint64](t_max)
    # the order by (duration, index) and its unique-time segments
    var sorter = Sorter(ctx, n)
    sorter.by_words(ctx, dur.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
    var bounds = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var dummy = ctx.enqueue_create_buffer[DType.int32](1)
    var u_count = _unique_segments(ctx, sorter.vals.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                   dur.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, sorter.bsum,
                                   bounds.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                   dummy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
    var seg_of = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var seg_t = ctx.enqueue_create_buffer[DType.uint64](max(u_count, 1))
    var rem = ctx.enqueue_create_buffer[DType.uint64](max(u_count, 1))
    var cen = ctx.enqueue_create_buffer[DType.uint64](max(u_count, 1))
    var shifted = ctx.enqueue_create_buffer[DType.uint64](max(u_count, 1))
    ctx.enqueue_function[k_fg_table](
        sorter.order(), bounds.unsafe_ptr(), dur.unsafe_ptr(), codes.unsafe_ptr(), wt.unsafe_ptr(),
        seg_of.unsafe_ptr(), seg_t.unsafe_ptr(), rem.unsafe_ptr(), cen.unsafe_ptr(), Int32(u_count),
        grid_dim=(_grid(u_count), 1, 1), block_dim=(SURVX_TPB, 1, 1),
    )
    ctx.enqueue_function[k_fg_shift](
        rem.unsafe_ptr(), shifted.unsafe_ptr(), Int32(u_count), grid_dim=(_grid(u_count), 1, 1),
        block_dim=(SURVX_TPB, 1, 1),
    )
    var first = ctx.enqueue_create_buffer[DType.int8](max(u_count, 1))
    ctx.enqueue_function[k_first_flag](
        first.unsafe_ptr(), Int32(u_count), grid_dim=(_grid(u_count), 1, 1), block_dim=(SURVX_TPB, 1, 1),
    )
    var scratch = Scratch(ctx, chunk_count(u_count) * 2, chunk_count(u_count))
    dev_seg_scan(ctx, shifted.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), u_count, 1, 0, 1,
                 first.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch, False)
    var tot = ctx.enqueue_create_buffer[DType.uint64](1)
    ctx.enqueue_function[k_fg_total](
        shifted.unsafe_ptr(), rem.unsafe_ptr(), Int32(u_count), tot.unsafe_ptr(), grid_dim=(1, 1, 1),
        block_dim=(1, 1, 1),
    )
    var lg = ctx.enqueue_create_buffer[DType.uint64](max(2 * u_count, 1))
    ctx.enqueue_function[k_fg_terms](
        shifted.unsafe_ptr(), cen.unsafe_ptr(), lg.unsafe_ptr(), tot.unsafe_ptr(), Int32(u_count),
        grid_dim=(_grid(u_count), 1, 1), block_dim=(SURVX_TPB, 1, 1),
    )
    dev_seg_scan(ctx, lg.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), u_count, 2, 0, 2,
                 first.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch, False)
    var g_seg = ctx.enqueue_create_buffer[DType.uint64](max(u_count, 1))
    var flags = ctx.enqueue_create_buffer[DType.int8](max(u_count, 1))
    ctx.enqueue_function[k_fg_curve](
        lg.unsafe_ptr(), g_seg.unsafe_ptr(), cen.unsafe_ptr(), flags.unsafe_ptr(), Int32(u_count),
        grid_dim=(_grid(u_count), 1, 1), block_dim=(SURVX_TPB, 1, 1),
    )
    # the censoring jumps (the flag starts, then u_count), q_max
    var jumps = ctx.enqueue_create_buffer[DType.int32](u_count + 1)
    var n_jumps = _segments_of_i8(ctx, flags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), u_count, sorter.bsum,
                                  jumps.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                  dummy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
    var q_max = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_function[k_fg_qmax](
        jumps.unsafe_ptr(), Int32(n_jumps), seg_t.unsafe_ptr(), tmw, q_max.unsafe_ptr(), grid_dim=(1, 1, 1),
        block_dim=(1, 1, 1),
    )
    # the row counts, their exclusive prefix (integers: exact in any order), the row count
    var counts = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var offs = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    ctx.enqueue_function[k_fg_count](
        dur.unsafe_ptr(), codes.unsafe_ptr(), cause, tmw, seg_of.unsafe_ptr(), g_seg.unsafe_ptr(), jumps.unsafe_ptr(),
        Int32(n_jumps), q_max.unsafe_ptr(), counts.unsafe_ptr(), offs.unsafe_ptr(), Int32(n),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURVX_TPB, 1, 1),
    )
    frs_exclusive_scan(ctx, offs, n, sorter.bsum)
    var total_b = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_function[k_fg_rows_total](
        offs.unsafe_ptr(), counts.unsafe_ptr(), Int32(n), total_b.unsafe_ptr(), grid_dim=(1, 1, 1),
        block_dim=(1, 1, 1),
    )
    var total = _down_i32(ctx, total_b)
    var sc = F64P(unsafe_from_address=r[unsafe_offset=FGW_OSCALARS])
    sc[unsafe_offset=0] = Float64(total)
    sc[unsafe_offset=1] = t_max
    sc[unsafe_offset=2] = Float64(n_jumps)
    if total <= r[unsafe_offset=FGW_CAP]:
        var ox = ctx.enqueue_create_buffer[DType.uint64](max(total * p, 1))
        var ostart = ctx.enqueue_create_buffer[DType.uint64](max(total, 1))
        var ostop = ctx.enqueue_create_buffer[DType.uint64](max(total, 1))
        var ostatus = ctx.enqueue_create_buffer[DType.uint64](max(total, 1))
        var oweight = ctx.enqueue_create_buffer[DType.uint64](max(total, 1))
        var osubject = ctx.enqueue_create_buffer[DType.uint64](max(total, 1))
        ctx.enqueue_function[k_fg_rows](
            dur.unsafe_ptr(), codes.unsafe_ptr(), wt.unsafe_ptr(), x.unsafe_ptr(), Int32(p), cause, tmw,
            seg_of.unsafe_ptr(), seg_t.unsafe_ptr(), g_seg.unsafe_ptr(), jumps.unsafe_ptr(), Int32(n_jumps),
            q_max.unsafe_ptr(), offs.unsafe_ptr(), ox.unsafe_ptr(), ostart.unsafe_ptr(), ostop.unsafe_ptr(),
            ostatus.unsafe_ptr(), oweight.unsafe_ptr(), osubject.unsafe_ptr(), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURVX_TPB, 1, 1),
        )
        _down(ctx, ox, total * p, r[unsafe_offset=FGW_OX])
        _down(ctx, ostart, total, r[unsafe_offset=FGW_OSTART])
        _down(ctx, ostop, total, r[unsafe_offset=FGW_OSTOP])
        _down(ctx, ostatus, total, r[unsafe_offset=FGW_OSTATUS])
        _down(ctx, oweight, total, r[unsafe_offset=FGW_OWEIGHT])
        _down(ctx, osubject, total, r[unsafe_offset=FGW_OSUBJECT])
        _ = ox^
        _ = ostart^
        _ = ostop^
        _ = ostatus^
        _ = oweight^
        _ = osubject^
    _ = dur^
    _ = codes^
    _ = wt^
    _ = x^
    _ = part_a^
    _ = part_b^
    _ = sorter^
    _ = bounds^
    _ = dummy^
    _ = seg_of^
    _ = seg_t^
    _ = rem^
    _ = cen^
    _ = shifted^
    _ = first^
    _ = scratch^
    _ = tot^
    _ = lg^
    _ = g_seg^
    _ = flags^
    _ = jumps^
    _ = q_max^
    _ = counts^
    _ = offs^
    _ = total_b^


# ================================================================ the Aalen-Johansen fit


def k_aj_keys(dur: WP64, entry: WP64, has_entry: Int32, n: Int32, keys: WP64):
    var i = _tid()
    if i < Int(n):
        aj_keys_body(i, dur, entry, has_entry != 0, Int(n), keys)


def k_aj_min(dur: WP64, n: Int32, part: WP64, chunks: Int32):
    var c = _tid()
    if c < Int(chunks):
        aj_min_chunk_body(c, dur, Int(n), part)


def k_aj_base(part: WP64, chunks: Int32, keys: WP64, n: Int32):
    if _tid() == 0:
        aj_base_body(part, Int(chunks), keys, Int(n))


def k_aj_rows(ids: IP32, starts: IP32, keys: WP64, n: Int32, has_entry: Int32, wt: WP64, codes: WP64, cause: UInt64,
              tp: WP64, rp: WP64, op: WP64, kp: WP64, cp: WP64, ep: WP64, base_seg: IP32, t_count: Int32):
    var s = _tid()
    if s < Int(t_count):
        aj_rows_body(s, ids, starts, keys, Int(n), has_entry != 0, wt, codes, cause, tp, rp, op, kp, cp, ep, base_seg)


def k_aj_removed_part(t_count: Int32, rp: WP64, tots: WP64, nc: Int32):
    var c = _tid()
    if c < Int(nc):
        aj_removed_part_body(c, Int(t_count), rp, tots)


def k_aj_base_entrance(nc: Int32, tots: WP64, ep: WP64, base_seg: IP32):
    if _tid() == 0:
        aj_base_entrance_body(Int(nc), tots, ep, base_seg)


def k_aj_entrance_part(t_count: Int32, ep: WP64, tots: WP64, nc: Int32):
    var c = _tid()
    if c < Int(nc):
        aj_entrance_part_body(c, Int(t_count), ep, tots)


def k_aj_offsets(nc: Int32, tots: WP64, offs: WP64):
    if _tid() == 0:
        aj_offsets_body(Int(nc), tots, offs)


def k_aj_risk(t_count: Int32, rp: WP64, ep: WP64, offs: WP64, arp: WP64, nc: Int32):
    var c = _tid()
    if c < Int(nc):
        aj_risk_body(c, Int(t_count), rp, ep, offs, arp)


def k_aj_km_terms(t_count: Int32, obp: WP64, atp: WP64, enp: WP64, ltp: WP64, lsum: WP64, first_dead: IP32,
                  nc: Int32):
    var c = _tid()
    if c < Int(nc):
        aj_km_terms_body(c, Int(t_count), obp, atp, enp, ltp, lsum, first_dead)


def k_aj_km_offsets(nc: Int32, t_count: Int32, lsum: WP64, first_dead: IP32, loffs: WP64, dead: IP32):
    if _tid() == 0:
        aj_km_offsets_body(Int(nc), Int(t_count), lsum, first_dead, loffs, dead)


def k_aj_km_scan(t_count: Int32, dead: IP32, obp: WP64, ltp: WP64, loffs: WP64, rsp: WP64, nc: Int32):
    var c = _tid()
    if c < Int(nc):
        aj_km_scan_body(c, Int(t_count), dead, obp, ltp, loffs, rsp)


def k_aj_increment(atp: WP64, enp: WP64, okp: WP64, rsp: WP64, rfp: WP64, t_count: Int32):
    var s = _tid()
    if s < Int(t_count):
        aj_increment_body(s, atp, enp, okp, rsp, rfp)


def k_aj_var_terms(atp: WP64, enp: WP64, obp: WP64, okp: WP64, rsp: WP64, rfp: WP64, wkp: WP64, t_count: Int32):
    var s = _tid()
    if s < Int(t_count):
        aj_var_terms_body(s, atp, enp, obp, okp, rsp, rfp, wkp)


def k_aj_out(given: Int32, timeline: WP64, ttp: WP64, t_count: Int32, rfp: WP64, wkp: WP64, z: UInt64, otp: WP64,
             ofp: WP64, ovp: WP64, olp: WP64, oup: WP64, m: Int32):
    var j = _tid()
    if j < Int(m):
        aj_out_body(j, given != 0, timeline, ttp, Int(t_count), rfp, wkp, z, otp, ofp, ovp, olp, oup)


def _w(ctx: DeviceContext, n: Int) raises -> DeviceBuffer[DType.uint64]:
    return ctx.enqueue_create_buffer[DType.uint64](max(n, 1))


def _i(ctx: DeviceContext, n: Int) raises -> DeviceBuffer[DType.int32]:
    return ctx.enqueue_create_buffer[DType.int32](max(n, 1))


def aj_fit_device(address: Int, count: Int) raises:
    """An Aalen-Johansen fit request (survx/aj.mojo AJW_*) on this image's device: survx/aj.mojo's bodies one unit
    per thread, core/device_sort64.mojo's order by (key, index), the survival family's unique segments and
    fixed-order prefixes between them. Reads: the row count (one word, sizing the table buffers), then the table and
    the output columns."""
    if count != AJW_LEN:
        raise Error("RuntimeError: survx AJ request of " + String(count) + " words")
    var r = request_ptr(address)
    var n = r[unsafe_offset=AJW_N]
    var has_entry = r[unsafe_offset=AJW_HAS_ENTRY] != 0
    var nt = r[unsafe_offset=AJW_NT]
    var cause = bitcast[DType.uint64](Int64(r[unsafe_offset=AJW_CAUSE]))
    var alpha = bitcast[DType.float64](Int64(r[unsafe_offset=AJW_ALPHA]))
    # one scalar of the call's parameter; w95-census-c (2026-12-14): the product pinned, as the host column's
    var z = bitcast[DType.uint64](normal_quantile(1.0 - mul(0.5, alpha)))
    var ctx = process_ctx[_SURVX_DEVCTX_SLOT]()
    var dur = _up(ctx, r[unsafe_offset=AJW_DUR], n)
    var codes = _up(ctx, r[unsafe_offset=AJW_CODES], n)
    var wt = _up(ctx, r[unsafe_offset=AJW_WT], n)
    var entry = _up(ctx, r[unsafe_offset=AJW_ENTRY], n if has_entry else 0)
    var timeline = _up(ctx, r[unsafe_offset=AJW_TIMELINE], nt)
    var ne = n if has_entry else 1
    var mk = n + ne
    var keys = _w(ctx, mk)
    ctx.enqueue_function[k_aj_keys](
        dur.unsafe_ptr(), entry.unsafe_ptr(), Int32(1) if has_entry else Int32(0), Int32(n), keys.unsafe_ptr(),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURVX_TPB, 1, 1),
    )
    var mchunks = (n + AJ_MIN_CHUNK - 1) // AJ_MIN_CHUNK
    var part = _w(ctx, mchunks)
    if not has_entry:
        ctx.enqueue_function[k_aj_min](
            dur.unsafe_ptr(), Int32(n), part.unsafe_ptr(), Int32(mchunks), grid_dim=(_grid(mchunks), 1, 1),
            block_dim=(SURVX_TPB, 1, 1),
        )
        ctx.enqueue_function[k_aj_base](
            part.unsafe_ptr(), Int32(mchunks), keys.unsafe_ptr(), Int32(n), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
        )
    # the order by (key, index) and its unique-key rows
    var ids = ctx.enqueue_create_buffer[DType.uint32](max(mk, 1))
    device_sort_ids64(ctx, keys, mk, ids)
    var bsum = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_bsum_len(mk), 1))
    var bounds = _i(ctx, mk + 1)
    var dummy = _i(ctx, 1)
    var t_count = _unique_segments(ctx, ids.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                   keys.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), mk, bsum,
                                   bounds.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                   dummy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
    var tp = _w(ctx, t_count)
    var rp = _w(ctx, t_count)
    var obp = _w(ctx, t_count)
    var okp = _w(ctx, t_count)
    var cp = _w(ctx, t_count)
    var enp = _w(ctx, t_count)
    var atp = _w(ctx, t_count)
    var base_seg = _i(ctx, 1)
    ctx.enqueue_function[k_aj_rows](
        ids.unsafe_ptr().unsafe_bitcast[Int32]().unsafe_origin_cast[MutAnyOrigin](), bounds.unsafe_ptr(), keys.unsafe_ptr(),
        Int32(n), Int32(1) if has_entry else Int32(0), wt.unsafe_ptr(), codes.unsafe_ptr(), cause, tp.unsafe_ptr(),
        rp.unsafe_ptr(), obp.unsafe_ptr(), okp.unsafe_ptr(), cp.unsafe_ptr(), enp.unsafe_ptr(),
        base_seg.unsafe_ptr(), Int32(t_count), grid_dim=(_grid(t_count), 1, 1), block_dim=(SURVX_TPB, 1, 1),
    )
    # the at-risk weights (km's blocked scan)
    var nc = scan_chunks(t_count)
    var tots = _w(ctx, 2 * nc)
    var offs = _w(ctx, 2 * nc)
    ctx.enqueue_function[k_aj_removed_part](
        Int32(t_count), rp.unsafe_ptr(), tots.unsafe_ptr(), Int32(nc), grid_dim=(_grid(nc), 1, 1),
        block_dim=(SURVX_TPB, 1, 1),
    )
    if not has_entry:
        ctx.enqueue_function[k_aj_base_entrance](
            Int32(nc), tots.unsafe_ptr(), enp.unsafe_ptr(), base_seg.unsafe_ptr(), grid_dim=(1, 1, 1),
            block_dim=(1, 1, 1),
        )
    ctx.enqueue_function[k_aj_entrance_part](
        Int32(t_count), enp.unsafe_ptr(), tots.unsafe_ptr(), Int32(nc), grid_dim=(_grid(nc), 1, 1),
        block_dim=(SURVX_TPB, 1, 1),
    )
    ctx.enqueue_function[k_aj_offsets](
        Int32(nc), tots.unsafe_ptr(), offs.unsafe_ptr(), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
    )
    ctx.enqueue_function[k_aj_risk](
        Int32(t_count), rp.unsafe_ptr(), enp.unsafe_ptr(), offs.unsafe_ptr(), atp.unsafe_ptr(), Int32(nc),
        grid_dim=(_grid(nc), 1, 1), block_dim=(SURVX_TPB, 1, 1),
    )
    # the all-cause curve
    var lt = _w(ctx, t_count)
    var row_s = _w(ctx, t_count)
    var lsum = _w(ctx, nc)
    var loffs = _w(ctx, nc)
    var first_dead = _i(ctx, nc)
    var dead = _i(ctx, 1)
    ctx.enqueue_function[k_aj_km_terms](
        Int32(t_count), obp.unsafe_ptr(), atp.unsafe_ptr(), enp.unsafe_ptr(), lt.unsafe_ptr(), lsum.unsafe_ptr(),
        first_dead.unsafe_ptr(), Int32(nc), grid_dim=(_grid(nc), 1, 1), block_dim=(SURVX_TPB, 1, 1),
    )
    ctx.enqueue_function[k_aj_km_offsets](
        Int32(nc), Int32(t_count), lsum.unsafe_ptr(), first_dead.unsafe_ptr(), loffs.unsafe_ptr(), dead.unsafe_ptr(),
        grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
    )
    ctx.enqueue_function[k_aj_km_scan](
        Int32(t_count), dead.unsafe_ptr(), obp.unsafe_ptr(), lt.unsafe_ptr(), loffs.unsafe_ptr(), row_s.unsafe_ptr(),
        Int32(nc), grid_dim=(_grid(nc), 1, 1), block_dim=(SURVX_TPB, 1, 1),
    )
    # the cumulative incidence and the variance terms, their fixed-order prefixes
    var row_f = _w(ctx, t_count)
    ctx.enqueue_function[k_aj_increment](
        atp.unsafe_ptr(), enp.unsafe_ptr(), okp.unsafe_ptr(), row_s.unsafe_ptr(), row_f.unsafe_ptr(), Int32(t_count),
        grid_dim=(_grid(t_count), 1, 1), block_dim=(SURVX_TPB, 1, 1),
    )
    var first = ctx.enqueue_create_buffer[DType.int8](max(t_count, 1))
    ctx.enqueue_function[k_first_flag](
        first.unsafe_ptr(), Int32(t_count), grid_dim=(_grid(t_count), 1, 1), block_dim=(SURVX_TPB, 1, 1),
    )
    var scratch = Scratch(ctx, chunk_count(t_count) * AJ_VAR_COLUMNS, chunk_count(t_count))
    dev_seg_scan(ctx, row_f.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), t_count, 1, 0, 1,
                 first.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch, False)
    var work = _w(ctx, t_count * AJ_VAR_COLUMNS)
    ctx.enqueue_function[k_aj_var_terms](
        atp.unsafe_ptr(), enp.unsafe_ptr(), obp.unsafe_ptr(), okp.unsafe_ptr(), row_s.unsafe_ptr(),
        row_f.unsafe_ptr(), work.unsafe_ptr(), Int32(t_count), grid_dim=(_grid(t_count), 1, 1),
        block_dim=(SURVX_TPB, 1, 1),
    )
    dev_seg_scan(ctx, work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), t_count, AJ_VAR_COLUMNS, 0,
                 AJ_VAR_COLUMNS, first.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch, False)
    # the output timeline
    var m = t_count if nt == 0 else nt
    var otp = _w(ctx, m)
    var ofp = _w(ctx, m)
    var ovp = _w(ctx, m)
    var olp = _w(ctx, m)
    var oup = _w(ctx, m)
    ctx.enqueue_function[k_aj_out](
        Int32(1) if nt > 0 else Int32(0), timeline.unsafe_ptr(), tp.unsafe_ptr(), Int32(t_count), row_f.unsafe_ptr(),
        work.unsafe_ptr(), z, otp.unsafe_ptr(), ofp.unsafe_ptr(), ovp.unsafe_ptr(), olp.unsafe_ptr(), oup.unsafe_ptr(),
        Int32(m), grid_dim=(_grid(m), 1, 1), block_dim=(SURVX_TPB, 1, 1),
    )
    _down(ctx, tp, t_count, r[unsafe_offset=AJW_TIMES])
    _down(ctx, rp, t_count, r[unsafe_offset=AJW_REMOVED])
    _down(ctx, obp, t_count, r[unsafe_offset=AJW_OBSERVED])
    _down(ctx, okp, t_count, r[unsafe_offset=AJW_OBSERVED_K])
    _down(ctx, cp, t_count, r[unsafe_offset=AJW_CENSORED])
    _down(ctx, enp, t_count, r[unsafe_offset=AJW_ENTRANCE])
    _down(ctx, atp, t_count, r[unsafe_offset=AJW_AT_RISK])
    _down(ctx, otp, m, r[unsafe_offset=AJW_OTIME])
    _down(ctx, ofp, m, r[unsafe_offset=AJW_OCIF])
    _down(ctx, ovp, m, r[unsafe_offset=AJW_OVAR])
    _down(ctx, olp, m, r[unsafe_offset=AJW_OLOWER])
    _down(ctx, oup, m, r[unsafe_offset=AJW_OUPPER])
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=r[unsafe_offset=AJW_OSCALARS])[unsafe_offset=0] = t_count
    _ = dur^
    _ = codes^
    _ = wt^
    _ = entry^
    _ = timeline^
    _ = keys^
    _ = part^
    _ = ids^
    _ = bsum^
    _ = bounds^
    _ = dummy^
    _ = tp^
    _ = rp^
    _ = obp^
    _ = okp^
    _ = cp^
    _ = enp^
    _ = atp^
    _ = base_seg^
    _ = tots^
    _ = offs^
    _ = lt^
    _ = row_s^
    _ = lsum^
    _ = loffs^
    _ = first_dead^
    _ = dead^
    _ = row_f^
    _ = first^
    _ = scratch^
    _ = work^
    _ = otp^
    _ = ofp^
    _ = ovp^
    _ = olp^
    _ = oup^


def survx_run_device(address: Int, count: Int) raises:
    """RUN of one request of the survx GPU image: a read (survx/reads.mojo) or an AFT fit (survx/aft.mojo FW_*)."""
    var r = request_ptr(address)
    if r[unsafe_offset=0] == RUN_AFT_FIT:
        aft_fit_device_run(address, count)
        return
    if r[unsafe_offset=0] == RUN_FG_ROWS:
        fg_expand_device(address, count)
        return
    if r[unsafe_offset=0] == RUN_AJ_FIT:
        aj_fit_device(address, count)
        return
    survx_reads_device(address, count)
