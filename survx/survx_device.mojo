# SPDX-License-Identifier: Apache-2.0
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
    Scratch, Sorter, dev_colsum, _unique_segments, k_cox_moment, k_cox_square, k_take_times,
)
from survx.aft_body import (
    aft_row_body, aft_standardize_body, aft_log_body, aft_start_first_body, aft_start_mid_body, aft_start_second_body,
    aft_start_finish_body,
)
from survx.aft_newton import (
    NS_FLAG, AFT_RUNNING, AFT_CONVERGED, ns_b, ns_cb, ns_sums, ns_len, aft_start_body, aft_direction_body,
    aft_candidate_body, aft_accept_body, aft_state_errors,
)
from survx.aft import (
    AftFit, AftPrepared, aft_state_init, aft_finish, aft_param_count, aft_width, aft_who, aft_publish, RUN_AFT_FIT,
    FW_LEN, FW_KIND, FW_N, FW_P, FW_X, FW_T, FW_D, FW_WT, FW_PEN, FW_PREC, FW_RPREC, FW_MAXSTEPS,
)
from survx.reads import (
    READ_AFT, READ_CSH, READ_FG, READ_AJ, R_LEN, R_OP, R_M, R_P, R_NT, R_KIND, R_READ, R_K, R_WHICH, R_NB, R_EPS,
    R_LOGS, R_X, R_PARAMS, R_MEAN, R_TIMES, R_BASE, R_CURVE, R_DST, R_NPARAMS, R_NDST, request_ptr, word_at,
    aft_read_body, csh_read_body, fg_read_body, aj_read_body,
)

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


def k_survx_aft(kind: Int32, read: Int32, eps: UInt64, x: WP64, p: Int32, params: WP64, log_scale: UInt64,
                times: WP64, nt: Int32, dst: WP64, m: Int32):
    var i = _tid()
    if i >= Int(m):
        return
    aft_read_body(i, Int(kind), Int(read), eps, x, Int(p), params, log_scale, times, Int(nt), dst, Int(m))


def k_survx_csh(x: WP64, p: Int32, mean: WP64, params: WP64, k_count: Int32, which: Int32, base_t: WP64,
                u_count: Int32, hazard: WP64, times: WP64, nt: Int32, work: WP64, dst: WP64, m: Int32):
    var i = _tid()
    if i >= Int(m):
        return
    csh_read_body(i, x, Int(p), mean, params, Int(k_count), Int(which), base_t, Int(u_count), hazard, times,
                  Int(nt), work + i * Int(k_count), dst, Int(m))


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


def k_survx_aj(times: WP64, cif: WP64, count: Int32, xs: WP64, dst: WP64, n: Int32):
    var j = _tid()
    if j >= Int(n):
        return
    aj_read_body(j, times, cif, Int(count), xs, dst)


def k_survx_zero_i32(dst: IP32, n: Int32):
    var i = _tid()
    if i >= Int(n):
        return
    dst[i] = Int32(0)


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
    var op = r[R_OP]
    var m = r[R_M]
    var p = r[R_P]
    var nt = r[R_NT]
    var nb = r[R_NB]
    var n_dst = r[R_NDST]
    var ctx = process_ctx[_SURVX_DEVCTX_SLOT]()
    var dst = ctx.enqueue_create_buffer[DType.uint64](max(n_dst, 1))
    if op == READ_AFT:
        var x = _up(ctx, r[R_X], m * p)
        var params = _up(ctx, r[R_PARAMS], r[R_NPARAMS])
        var times = _up(ctx, r[R_TIMES], nt)
        ctx.enqueue_function[k_survx_aft](
            Int32(r[R_KIND]), Int32(r[R_READ]), word_at(r, R_EPS), x.unsafe_ptr(), Int32(p), params.unsafe_ptr(),
            word_at(r, R_LOGS), times.unsafe_ptr(), Int32(nt), dst.unsafe_ptr(), Int32(m),
            grid_dim=(_grid(m), 1, 1), block_dim=(SURVX_TPB, 1, 1),
        )
        _down(ctx, dst, n_dst, r[R_DST])
        _ = x^
        _ = params^
        _ = times^
    elif op == READ_CSH:
        var k_count = r[R_K]
        var x = _up(ctx, r[R_X], m * p)
        var mean = _up(ctx, r[R_MEAN], p)
        var params = _up(ctx, r[R_PARAMS], r[R_NPARAMS])
        var base_t = _up(ctx, r[R_BASE], nb)
        var hazard = _up(ctx, r[R_CURVE], k_count * nb)
        var times = _up(ctx, r[R_TIMES], nt)
        var work = ctx.enqueue_create_buffer[DType.uint64](max(m * k_count, 1))
        ctx.enqueue_function[k_survx_csh](
            x.unsafe_ptr(), Int32(p), mean.unsafe_ptr(), params.unsafe_ptr(), Int32(k_count), Int32(r[R_WHICH]),
            base_t.unsafe_ptr(), Int32(nb), hazard.unsafe_ptr(), times.unsafe_ptr(), Int32(nt), work.unsafe_ptr(),
            dst.unsafe_ptr(), Int32(m), grid_dim=(_grid(m), 1, 1), block_dim=(SURVX_TPB, 1, 1),
        )
        _down(ctx, dst, n_dst, r[R_DST])
        _ = x^
        _ = mean^
        _ = params^
        _ = base_t^
        _ = hazard^
        _ = times^
        _ = work^
    elif op == READ_FG:
        var x = _up(ctx, r[R_X], m * p)
        var params = _up(ctx, r[R_PARAMS], r[R_NPARAMS])
        var mean = _up(ctx, r[R_MEAN], p)
        var times = _up(ctx, r[R_TIMES], nt)
        var base_t = _up(ctx, r[R_BASE], nb)
        var cum = _up(ctx, r[R_CURVE], nb)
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
        _down(ctx, dst, n_dst, r[R_DST])
        _ = x^
        _ = params^
        _ = mean^
        _ = times^
        _ = base_t^
        _ = cum^
        _ = at_idx^
        _ = strata^
    elif op == READ_AJ:
        var base_t = _up(ctx, r[R_BASE], nb)
        var cif = _up(ctx, r[R_CURVE], nb)
        var xs = _up(ctx, r[R_TIMES], m)
        ctx.enqueue_function[k_survx_aj](
            base_t.unsafe_ptr(), cif.unsafe_ptr(), Int32(nb), xs.unsafe_ptr(), dst.unsafe_ptr(), Int32(m),
            grid_dim=(_grid(m), 1, 1), block_dim=(SURVX_TPB, 1, 1),
        )
        _down(ctx, dst, n_dst, r[R_DST])
        _ = base_t^
        _ = cif^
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
    aft_row_body(i, Int(kind), z, Int(p), y, d, wt, b, Int(big_p), Int(width), dst)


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


def k_survx_aft_start_mid(sums: WP64, st: WP64):
    if _tid() == 0:
        aft_start_mid_body(sums, st)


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
    var z: DeviceBuffer[DType.uint64]
    var y: DeviceBuffer[DType.uint64]
    var d: DeviceBuffer[DType.uint64]
    var wt: DeviceBuffer[DType.uint64]
    var rows: DeviceBuffer[DType.uint64]
    var ns: DeviceBuffer[DType.uint64]
    var scratch: Scratch

    def __init__(out self, ctx: DeviceContext, kind: Int, n: Int, p: Int, d: F64P, wt: F64P) raises:
        self.ctx = ctx
        self.kind = kind
        self.n = n
        self.p = p
        self.big_p = aft_param_count(kind, p)
        self.width = aft_width(self.big_p)
        self.z = ctx.enqueue_create_buffer[DType.uint64](max(n * p, 1))
        self.y = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
        self.d = _up(ctx, Int(d), n)
        self.wt = _up(ctx, Int(wt), n)
        self.rows = ctx.enqueue_create_buffer[DType.uint64](max(n, 1) * self.width)
        self.ns = ctx.enqueue_create_buffer[DType.uint64](ns_len(self.big_p, self.width))
        self.scratch = Scratch(ctx, chunk_count(n) * max(self.width, max(p, 2)), chunk_count(n))

    def prepare(mut self, x: F64P, t: F64P, who: String) raises -> AftPrepared:
        """survx/aft.mojo `aft_prepare` on the device: the moments (the survival family's kernels and fixed-order
        sums), the standardized rows and log times (kept here), the start's two passes, and the timeline (a device
        sort and its unique values). Downloads: the p moments (the constant-column check, as the survival Cox fit),
        the three start words, the unique-value count (one word) and the timeline."""
        var ctx = self.ctx
        var n = self.n
        var p = self.p
        var mean = List[Float64](length=max(p, 1), fill=0.0)
        var std = List[Float64](length=max(p, 1), fill=1.0)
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
            ctx.enqueue_function[k_survx_aft_standardize](
                xb.unsafe_ptr(), mb.unsafe_ptr(), sb.unsafe_ptr(), self.z.unsafe_ptr(), Int32(p), Int32(n),
                grid_dim=(_grid(n), 1, 1), block_dim=(SURVX_TPB, 1, 1),
            )
            _down(ctx, mb, p, Int(mean.unsafe_ptr()))
            _down(ctx, sb, p, Int(std.unsafe_ptr()))
            _ = xb^
            _ = mb^
            _ = sb^
            _ = dev^
            for j in range(p):  # small-loop(p: covariates)
                if not (std[j] > 0.0):
                    raise Error("ValueError: " + who + ": column " + String(j) + " of X is constant; remove it (the "
                                + "intercept is fitted separately)")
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
            sums.unsafe_ptr(), st.unsafe_ptr(), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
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
        return AftPrepared(mean^, std^, List[Float64](), List[Float64](), start[0], start[1], start[2], timeline^)

    def sums(mut self, at_b: Int) raises:
        """The rows at the state's parameters ns[at_b ..] and their fixed-order sums into the state's sums."""
        var ctx = self.ctx
        ctx.enqueue_function[k_survx_aft_rows](
            Int32(self.kind), self.z.unsafe_ptr(), Int32(self.p), self.y.unsafe_ptr(), self.d.unsafe_ptr(),
            self.wt.unsafe_ptr(), _dptr(self.ns, at_b), Int32(self.big_p), Int32(self.width), self.rows.unsafe_ptr(),
            Int32(self.n), grid_dim=(_grid(self.n), 1, 1), block_dim=(SURVX_TPB, 1, 1),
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
                      r_precision: Float64, max_steps: Int, who: String) raises -> AftFit:
    """survx/aft.mojo `aft_newton_host` on the device: the same bodies (survx/aft_newton.mojo) as one-thread
    kernels over the device state, the rows and sums at b or cb; one two-word read per evaluation (the flag and the
    line search's accepted word); the final state comes back once for the P x P finish."""
    var ctx = f.ctx
    var big_p = f.big_p
    var p = f.p
    var state = aft_state_init(prep, f.kind, p, penalty, precision, r_precision, f.width)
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
    var kind = r[FW_KIND]
    var n = r[FW_N]
    var p = r[FW_P]
    var who = aft_who(kind)
    var penalizer = bitcast[DType.float64](Int64(r[FW_PEN]))
    var precision = bitcast[DType.float64](Int64(r[FW_PREC]))
    var r_precision = bitcast[DType.float64](Int64(r[FW_RPREC]))
    var ctx = process_ctx[_SURVX_DEVCTX_SLOT]()
    var f = DeviceAftFit(ctx, kind, n, p, F64P(unsafe_from_address=r[FW_D]), F64P(unsafe_from_address=r[FW_WT]))
    var prep = f.prepare(F64P(unsafe_from_address=r[FW_X]), F64P(unsafe_from_address=r[FW_T]), who)
    var fit = aft_newton_device(f, prep, mul(penalizer, prep.total), precision, r_precision, r[FW_MAXSTEPS], who)
    aft_publish(fit, r, aft_param_count(kind, p), p)
    _ = f^
    _ = prep^


def survx_run_device(address: Int, count: Int) raises:
    """RUN of one request of the survx GPU image: a read (survx/reads.mojo) or an AFT fit (survx/aft.mojo FW_*)."""
    var r = request_ptr(address)
    if r[0] == RUN_AFT_FIT:
        aft_fit_device_run(address, count)
        return
    survx_reads_device(address, count)
