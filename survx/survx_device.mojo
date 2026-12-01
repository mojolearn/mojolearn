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

THE AFT FIT (`aft_fit_device_run`): the host column's prepare (survx/aft.mojo `aft_prepare`: the moments, the
standardized covariates, the log times and the start, once per fit) and Newton driver (`aft_newton`, the documented
P x P host step, generic over the column) with `DeviceAftSteps`: the prepared rows go up once per fit and stay on the
device; an iteration uploads the P parameters, runs one row per thread (`aft_row_body`) and the survival family's
fixed-order column sum (`dev_colsum`, survival/scan.mojo's tree), and downloads the 1 + P + P(P + 1) / 2 sums: the
survival family's Cox pattern (survival/survival_device.mojo `DeviceCoxSteps`).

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
from survival.cox import CoxStep, cox_predict_at_body, cox_step_from_sums
from survival.survival_device import Scratch, dev_colsum
from survx.aft_body import aft_row_body
from survx.aft import (
    AftEvaluator, AftFit, aft_prepare, aft_newton, aft_penalize, aft_param_count, aft_width, aft_who, aft_publish,
    RUN_AFT_FIT, FW_LEN, FW_KIND, FW_N, FW_P, FW_X, FW_T, FW_D, FW_WT, FW_PEN, FW_PREC, FW_RPREC, FW_MAXSTEPS,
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


struct DeviceAftSteps(AftEvaluator, Movable):
    """The device column's step (survx/aft.mojo `AftSteps`, launch for loop): the rows stay on the device for the
    whole fit; an iteration uploads b (P words) and downloads the step sums."""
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
    var b: DeviceBuffer[DType.uint64]
    var rows: DeviceBuffer[DType.uint64]
    var sums: DeviceBuffer[DType.uint64]
    var scratch: Scratch
    var host_sums: List[Float64]
    var penalty: Float64

    def __init__(out self, ctx: DeviceContext, kind: Int, n: Int, p: Int, z: List[Float64], y: List[Float64], d: F64P,
                 wt: F64P, penalty: Float64) raises:
        self.ctx = ctx
        self.kind = kind
        self.n = n
        self.p = p
        self.big_p = aft_param_count(kind, p)
        self.width = aft_width(self.big_p)
        self.z = _up(ctx, Int(z.unsafe_ptr()), n * p)
        self.y = _up(ctx, Int(y.unsafe_ptr()), n)
        self.d = _up(ctx, Int(d), n)
        self.wt = _up(ctx, Int(wt), n)
        self.b = ctx.enqueue_create_buffer[DType.uint64](max(self.big_p, 1))
        self.rows = ctx.enqueue_create_buffer[DType.uint64](max(n, 1) * self.width)
        self.sums = ctx.enqueue_create_buffer[DType.uint64](self.width)
        self.scratch = Scratch(ctx, chunk_count(n) * self.width, chunk_count(n))
        self.host_sums = List[Float64](length=self.width, fill=0.0)
        self.penalty = penalty
        ctx.synchronize()  # z and y are the caller's lists: read before they can go

    def evaluate(mut self, b: List[Float64]) raises -> CoxStep:
        """The penalized step at b: one upload of b, the rows, the fixed-order sums, one download."""
        var ctx = self.ctx
        ctx.enqueue_copy(dst_buf=self.b, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](
            unsafe_from_address=Int(b.unsafe_ptr())))
        ctx.enqueue_function[k_survx_aft_rows](
            Int32(self.kind), self.z.unsafe_ptr(), Int32(self.p), self.y.unsafe_ptr(), self.d.unsafe_ptr(),
            self.wt.unsafe_ptr(), self.b.unsafe_ptr(), Int32(self.big_p), Int32(self.width), self.rows.unsafe_ptr(),
            Int32(self.n), grid_dim=(_grid(self.n), 1, 1), block_dim=(SURVX_TPB, 1, 1),
        )
        dev_colsum(ctx, self.rows.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), self.n, self.width,
                   self.sums.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), self.scratch)
        _down(ctx, self.sums, self.width, Int(self.host_sums.unsafe_ptr()))
        _ = len(b)  # read by the queued copy above, drained by the download's synchronize
        var step = cox_step_from_sums(wp(Int(self.host_sums.unsafe_ptr())), self.big_p)
        aft_penalize(step, b, self.p, self.big_p, self.penalty)
        return step^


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
    var x = F64P(unsafe_from_address=r[FW_X])
    var t = F64P(unsafe_from_address=r[FW_T])
    var d = F64P(unsafe_from_address=r[FW_D])
    var wt = F64P(unsafe_from_address=r[FW_WT])
    var penalizer = bitcast[DType.float64](Int64(r[FW_PEN]))
    var precision = bitcast[DType.float64](Int64(r[FW_PREC]))
    var r_precision = bitcast[DType.float64](Int64(r[FW_RPREC]))
    var prep = aft_prepare(x, n, p, t, wt, who)
    var ctx = process_ctx[_SURVX_DEVCTX_SLOT]()
    var steps = DeviceAftSteps(ctx, kind, n, p, prep.z, prep.y, d, wt, mul(penalizer, prep.total))
    var fit = aft_newton(steps, prep, kind, n, p, t, precision, r_precision, r[FW_MAXSTEPS], who)
    aft_publish(fit, r, aft_param_count(kind, p), p)
    _ = steps^
    _ = prep^


def survx_run_device(address: Int, count: Int) raises:
    """RUN of one request of the survx GPU image: a read (survx/reads.mojo) or an AFT fit (survx/aft.mojo FW_*)."""
    var r = request_ptr(address)
    if r[0] == RUN_AFT_FIT:
        aft_fit_device_run(address, count)
        return
    survx_reads_device(address, count)
