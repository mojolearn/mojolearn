# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of a state-space request on the device (lane nf-kalman, 2026-12-01): ONE thread per filter, every filter of
the batch in one launch, the bodies of statespace/kalman.mojo and statespace/nonlinear.mojo (the host column,
statespace/host.mojo, runs the same bodies and writes the same words).

ONE UPLOAD, ONE DOWNLOAD. The observations and the model arrays go up once; the filter (and, for the smoother, the
backward pass in the same thread) runs on the device; the log-likelihood terms are summed per filter by a second
launch (one thread per filter, the fixed tree of statespace/arith.mojo `tree_sum`); the outputs and the per-filter
status words come down once. The host does no arithmetic on values between the upload and the download.

WORKSPACE. Each thread's matrices live in a device workspace of `ss_ws_words(nb)` words per filter (CUDA reserves a
kernel's frame for every resident thread, so kilobytes per thread go to device memory, AGENTS.md part 6); on Apple
the workspace is the kernel's own words in its frame (Metal returns zeros over a device workspace), selected by
TARGET_HAS_APPLE_GPU (`ss_local_words`, `ss_arena_words`). Same bodies, same words on every column.

Module state: the DeviceContext slot `_SS_CTX_SLOT`.
"""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.fold_x_device import fold_x_emit, fold_x_fill
from core.neural_context import process_ctx
from core.hostptr import f32_ptr, i32_ptr
from core.transfer import transfer_upload_ptr, transfer_download_f32_into, transfer_download_i32_into
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from statespace.arith import SP, IP
from statespace.request import (
    KalmanRequest, SS_OP_SMOOTH, SS_OP_LOGLIK, SS_OP_INFO, SS_OP_UC_FIT, SS_OP_UC_FORECAST, SS_KIND_LINEAR,
    SS_OP_UC_PREDICT, SS_OP_UC_COV, SS_UCM_NM, ss_ws_words, ss_local_words, ss_arena_words, ss_status_raise, SS_X_PRED, UCS_KX, UCS_NQ,
    SS_TM_USER,
)
from statespace.kalman import kf_filter_one, kf_smooth_one, kf_info_one, kf_ll_one
from statespace.nonlinear import nl_filter_one
from statespace.structural import uc_fit_one, uc_forecast_one, uc_predict_one, UC_EXTRA
from statespace.structural_cov import uc_cov_one, uc_cov_words

#: Threads per block (one filter per thread).
comptime SS_TPB = 64

#: This binding's process DeviceContext slot (one per tier).
comptime _SS_CTX_SLOT = (
    "MojolearnXStatespaceContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnXStatespaceContextFastV1"
)
#: The staging pools of the downloads.
comptime _SS_POOL = "MojolearnXStatespaceDownloadV1"
comptime _SS_POOL_I32 = "MojolearnXStatespaceStatusV1"


from core.launch_words import launch_tid as _tid


@always_inline
def _thread_ws(arena: SP, b: Int, nb: Int, local: SP) -> SP:
    """Thread b's workspace: its entry of the device arena, or on Apple the kernel's own frame words."""
    comptime if TARGET_HAS_APPLE_GPU:
        return local
    else:
        return arena.unsafe_offset(b * ss_ws_words(nb))


def ss_linear_kernel[W: Int](
    nf: Int32, nt: Int32, n: Int32, m: Int32, keep: Int32, smooth: Int32,
    x: SP, f: SP, f_per: Int32, h: SP, h_per: Int32, q: SP, q_per: Int32, r: SP, r_per: Int32,
    bo: SP, bo_per: Int32, dof: SP, dof_per: Int32, x0: SP, x0_per: Int32, p0: SP, p0_per: Int32,
    mean: SP, cov: SP, pmean: SP, pcov: SP, llt: SP, st: IP, arena: SP,
    xmask: Int32, x_innov: SP, x_scov: SP, x_gain: SP, x_pmean: SP, x_pcov: SP,
):
    """Filter b = this thread (statespace/kalman.mojo `kf_filter_one`), then its smoother pass when asked."""
    var b = _tid()
    if b >= Int(nf):
        return
    comptime LW = ss_local_words(W)
    var lw = Array[Float32, LW](uninitialized=True)
    var lw_p: SP = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ws = _thread_ws(arena, b, W, lw_p)
    var s = kf_filter_one[W](
        b, Int(nt), Int(n), Int(m), W, x, f, Int(f_per), h, Int(h_per), q, Int(q_per), r, Int(r_per), bo,
        Int(bo_per), dof, Int(dof_per), x0, Int(x0_per), p0, Int(p0_per), mean, Int(keep), cov, Int(keep), pmean,
        pcov, Int(smooth), llt, ws, Int(xmask), x_innov, x_scov, x_gain, x_pmean, x_pcov, 1,
    )
    if s == Int32(0) and smooth != Int32(0):
        s = kf_smooth_one[W](b, Int(nt), Int(n), W, f, Int(f_per), q, Int(q_per), mean, cov, pmean, pcov, ws)
    st[unsafe_offset=b] = s
    # the local words were used through lw_p: named here, after the bodies (AGENTS.md part 6)
    _ = lw^


def ss_info_kernel[W: Int](
    nf: Int32, nt: Int32, n: Int32, m: Int32,
    x: SP, f: SP, f_per: Int32, h: SP, h_per: Int32, q: SP, q_per: Int32, r: SP, r_per: Int32,
    bo: SP, bo_per: Int32, dof: SP, dof_per: Int32, x0: SP, x0_per: Int32, p0: SP, p0_per: Int32,
    info0: Int32, iv0: SP, iv0_per: Int32, im0: SP, im0_per: Int32, ivec: SP, imat: SP, st: IP, arena: SP,
):
    """The information filter of filter b = this thread (statespace/kalman.mojo `kf_info_one`)."""
    var b = _tid()
    if b >= Int(nf):
        return
    comptime LW = ss_local_words(W)
    var lw = Array[Float32, LW](uninitialized=True)
    var lw_p: SP = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ws = _thread_ws(arena, b, W, lw_p)
    st[unsafe_offset=b] = kf_info_one[W](
        b, Int(nt), Int(n), Int(m), W, x, f, Int(f_per), h, Int(h_per), q, Int(q_per), r, Int(r_per), bo,
        Int(bo_per), dof, Int(dof_per), x0, Int(x0_per), p0, Int(p0_per), Int(info0), iv0, Int(iv0_per), im0,
        Int(im0_per), ivec, imat, ws,
    )
    _ = lw^


def ss_nonlinear_kernel[W: Int, UM: Bool](
    nf: Int32, nt: Int32, n: Int32, m: Int32, keep: Int32, kind: Int32, tmodel: Int32, omodel: Int32,
    sqrt_form: Int32, p_dt: Int32, p_sx: Int32, p_sy: Int32, p_alpha: Int32, p_beta: Int32, p_kappa: Int32,
    x: SP, q: SP, q_per: Int32, r: SP, r_per: Int32, x0: SP, x0_per: Int32, p0: SP, p0_per: Int32,
    mean: SP, cov: SP, llt: SP, st: IP, arena: SP,
    xmask: Int32, x_innov: SP, x_scov: SP, x_gain: SP, x_pmean: SP, x_pcov: SP, ut: SP, uo: SP, us: SP, us_words: Int32,
):
    """The extended or unscented filter b = this thread (statespace/nonlinear.mojo `nl_filter_one`). The float
    parameters travel as their bits (statespace/request.mojo `f32_bits`, `_i32` / `_bits` below). UM: the caller's own models,
    their plans at ut and uo, us_words words a filter for them at us."""
    var b = _tid()
    if b >= Int(nf):
        return
    comptime LW = ss_local_words(W)
    var lw = Array[Float32, LW](uninitialized=True)
    var lw_p: SP = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ws = _thread_ws(arena, b, W, lw_p)
    st[unsafe_offset=b] = nl_filter_one[W, UM](
        b, Int(nt), Int(n), Int(m), W, Int(kind), Int(tmodel), Int(omodel), Int(sqrt_form),
        _bits(p_dt), _bits(p_sx), _bits(p_sy), _bits(p_alpha), _bits(p_beta), _bits(p_kappa), x, q, Int(q_per),
        r, Int(r_per), x0, Int(x0_per), p0, Int(p0_per), mean, Int(keep), cov, Int(keep), llt, ws,
        Int(xmask), x_innov, x_scov, x_gain, x_pmean, x_pcov, ut, uo, us.unsafe_offset(b * Int(us_words)),
    )
    _ = lw^


def ss_uc_kernel[W: Int, SEARCH: Bool](
    nf: Int32, nt: Int32, spec: SP, xreg: SP, maxiter: Int32, x: SP, start: SP,
    has_start: Int32, smean: SP, scov: SP, pm: SP, pc: SP, llt: SP, out_mean: SP, out_cov: SP, extra: SP,
    out_pred: SP, keep_pred: Int32, st: IP, arena: SP, xmask: Int32, x_innov: SP, x_scov: SP, x_gain: SP,
    x_pmean: SP, x_pcov: SP, x_llt: SP, keep_llt: Int32, x_sdist: SP, keep_sdist: Int32, method: Int32,
):
    """The structural fit of series b = this thread (statespace/structural.mojo `uc_fit_one`), with its one-step-ahead
    predictions when keep_pred; SEARCH the instance of the optimizers `method` names, else Nelder-Mead's."""
    var b = _tid()
    if b >= Int(nf):
        return
    comptime LW = ss_local_words(W)
    var lw = Array[Float32, LW](uninitialized=True)
    var lw_p: SP = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ws = _thread_ws(arena, b, W, lw_p)
    st[unsafe_offset=b] = uc_fit_one[W, SEARCH](
        b, Int(nt), spec, Int(maxiter), x, xreg, start, Int(has_start), smean, scov, pm,
        pc, llt, out_mean, out_cov, extra, out_pred, Int(keep_pred), ws, Int(xmask), x_innov, x_scov, x_gain, x_pmean,
        x_pcov, x_llt, Int(keep_llt), x_sdist, Int(keep_sdist), Int(method),
    )
    _ = lw^


def ss_uc_predict_kernel[W: Int](
    nf: Int32, nt: Int32, spec: SP, xreg: SP, xrows: Int32, x: SP, params: SP, info: Int32, d: Int32,
    span: Int32, smean: SP, scov: SP, pm: SP, pc: SP, llt: SP, dst: SP, st: IP, arena: SP,
):
    """The structural predictions of series b = this thread (statespace/structural.mojo `uc_predict_one`): dst nf x
    span."""
    var b = _tid()
    if b >= Int(nf):
        return
    comptime LW = ss_local_words(W)
    var lw = Array[Float32, LW](uninitialized=True)
    var lw_p: SP = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ws = _thread_ws(arena, b, W, lw_p)
    st[unsafe_offset=b] = uc_predict_one[W](
        b, Int(nt), spec, x, xreg, Int(xrows), params, Int(info), Int(d), Int(span), smean, scov, pm, pc, llt, dst, ws,
    )
    _ = lw^


def ss_uc_cov_kernel[W: Int](
    nf: Int32, nt: Int32, spec: SP, xreg: SP, x: SP, params: SP, kind: Int32, smean: SP, scov: SP, pm: SP, pc: SP,
    llt: SP, work: SP, dst: SP, st: IP, arena: SP,
):
    """The covariance of series b's fitted parameters, b = this thread (statespace/structural_cov.mojo `uc_cov_one`)."""
    var b = _tid()
    if b >= Int(nf):
        return
    comptime LW = ss_local_words(W)
    var lw = Array[Float32, LW](uninitialized=True)
    var lw_p: SP = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ws = _thread_ws(arena, b, W, lw_p)
    st[unsafe_offset=b] = uc_cov_one[W](
        b, Int(nt), spec, x, xreg, params, Int(kind), smean, scov, pm, pc, llt, work, dst, ws)
    _ = lw^


def ss_uc_forecast_kernel[W: Int](
    nf: Int32, steps: Int32, spec: SP, xreg: SP, xs: SP, params: SP, dst: SP, st: IP, arena: SP,
):
    """The structural forecasts of series b = this thread (statespace/structural.mojo `uc_forecast_one`): xs the
    series' last filtered states (nf x n), params their fitted parameters, dst nf x steps."""
    var b = _tid()
    if b >= Int(nf):
        return
    comptime LW = ss_local_words(W)
    var lw = Array[Float32, LW](uninitialized=True)
    var lw_p: SP = lw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ws = _thread_ws(arena, b, W, lw_p)
    st[unsafe_offset=b] = uc_forecast_one[W](b, Int(steps), spec, xs, params, xreg, dst, ws)
    _ = lw^


def ss_ll_kernel(nf: Int32, nt: Int32, llt: SP, out_ll: SP):
    """out_ll[b] = the fixed tree sum of filter b's terms (statespace/kalman.mojo `kf_ll_one`)."""
    var b = _tid()
    if b >= Int(nf):
        return
    kf_ll_one(b, Int(nt), llt, out_ll)


@always_inline
def _grid(total: Int) -> Int:
    return (max(total, 1) + SS_TPB - 1) // SS_TPB


@always_inline
def _i32(bits: Int) -> Int32:
    """A float's 32 bits as an Int32 launch argument (the kernel reads them back through UInt32)."""
    return bitcast[DType.int32](UInt32(bits))


@always_inline
def _bits(word: Int32) -> Int:
    """The float bits a launch argument carries (`_i32`'s inverse)."""
    return Int(bitcast[DType.uint32](word))


def _up(ctx: DeviceContext, addr: Int, words: Int) raises -> DeviceBuffer[DType.float32]:
    """`words` float32 words at a host address, uploaded (a one-word buffer for an unused slot, address 0); of a negative
    `addr`, a hand-off slot's word, one copy device to device in stream order (a filter's observations)."""
    if addr == 0 or words <= 0:
        return ctx.enqueue_create_buffer[DType.float32](1)
    if addr < 0:
        var there = ctx.enqueue_create_buffer[DType.float32](words)
        fold_x_fill(ctx, there, addr, words)
        return there^
    return transfer_upload_ptr[DType.float32](ctx, f32_ptr(addr), words, words)


def _answer(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], words: Int, addr: Int) raises:
    """The first `words` words of a result's buffer to the address its caller named: host words, or (lane w1180) of a
    negative `addr` left in the hand-off slot it names, one copy device to device. Waits either way."""
    if addr < 0:
        fold_x_emit(ctx, buf, addr, words)
        return
    transfer_download_f32_into[_SS_POOL](ctx, buf, words, f32_ptr(addr))


def _x_buf(ctx: DeviceContext, asked: Bool, words: Int) raises -> Optional[DeviceBuffer[DType.float32]]:
    """An intermediate result's device words when asked, else none (no buffer: `_dev_run`'s `spare`)."""
    if not asked:
        return Optional[DeviceBuffer[DType.float32]]()
    return Optional[DeviceBuffer[DType.float32]](ctx.enqueue_create_buffer[DType.float32](max(1, words)))


@always_inline
def _model_words(per: Int, nf: Int, words: Int) -> Int:
    return nf * words if per != 0 else words


def ss_run_device(r: KalmanRequest) raises:
    """RUN on the device; raises the lowest filter's refusal after every filter ran."""
    if r.nb == 4:
        _dev_run[4](r)
    elif r.nb == 8:
        _dev_run[8](r)
    else:
        _dev_run[16](r)
    ss_status_raise(i32_ptr(r.out_status), r.nf)


def _dev_run[W: Int](r: KalmanRequest) raises:
    var ctx = process_ctx[_SS_CTX_SLOT]()
    var nf = r.nf
    var nt = r.nt
    var n = r.n
    var m = r.m
    var smooth = r.op == SS_OP_SMOOTH
    var uc = r.op == SS_OP_UC_FIT
    # the structural forecasts: x is the series' last filtered states (nf x n), nt the steps ahead, out_mean nf x nt
    var forecast = r.op == SS_OP_UC_FORECAST
    # the structural predictions (SS_OP_UC_PREDICT): out_mean nf x uc_span
    # and the covariance of the parameters (SS_OP_UC_COV), whose inputs and kept steps are theirs: nf x (k + 1) x k
    var spread = r.op == SS_OP_UC_COV
    var predict = r.op == SS_OP_UC_PREDICT or spread
    var answered = r.uc_span
    if spread:
        answered = (r.uc_params() + 1) * r.uc_params()
    var keep_all = smooth or uc or predict
    var keep = 0 if r.op == SS_OP_LOGLIK else 1
    var structural = uc or forecast or predict
    var big_k = r.uc_params()
    var extra_words = nf * (big_k + UC_EXTRA) if uc else 1
    # the structural fit's one-step-ahead predictions (nf x nt) when asked (out_pred 0: none)
    var keep_pred = 1 if (uc and r.out_pred != 0) else 0
    var d_x = _up(ctx, r.x, nf * n if forecast else nf * nt * m)
    # a structural model reads none of the filters' arrays: the first two slots hold its words and its regressors
    var f_words = r.uc_spec_count if structural else _model_words(r.f_per, nf, n * n)
    var h_words = nf * r.uc_rows * r.uc_word(UCS_KX) if structural else _model_words(r.h_per, nf, m * n)
    var d_f = _up(ctx, r.uc_spec if structural else r.f, f_words)
    var d_h = _up(ctx, r.uc_x if structural else r.h, h_words)
    var d_q = _up(ctx, r.q, _model_words(r.q_per, nf, n * n))
    var d_r = _up(ctx, r.r, _model_words(r.r_per, nf, m * m))
    var d_bo = _up(ctx, r.bo, _model_words(r.bo_per, nf, n))
    var d_dof = _up(ctx, r.dof, _model_words(r.dof_per, nf, m))
    var d_x0 = _up(ctx, r.x0, _model_words(r.x0_per, nf, n))
    var d_p0 = _up(ctx, r.p0, _model_words(r.p0_per, nf, n * n))
    # the information prior (n words, or one per filter), or the structural fit's start parameters (one row)
    var iv0_words = big_k if uc else _model_words(r.iv0_per, nf, n)
    if predict or forecast:
        iv0_words = nf * big_k  # the fitted parameters
    var d_iv0 = _up(ctx, r.iv0 if r.info0 != 0 else 0, iv0_words)
    var d_im0 = _up(ctx, r.im0 if r.info0 != 0 else 0, _model_words(r.im0_per, nf, n * n))
    var mean_words = nf * nt * n if keep != 0 else 1
    var cov_words = nf * nt * n * n if keep != 0 else 1
    if forecast:
        # the forecasts only (nf x steps); no covariance is written
        mean_words = nf * nt
        cov_words = 1
    elif predict:
        mean_words = nf * answered
        cov_words = nf * uc_cov_words(nt, big_k) if spread else 1  # (the covariance's own words: nothing else is there)
    var d_mean = ctx.enqueue_create_buffer[DType.float32](max(1, mean_words))
    var d_cov = ctx.enqueue_create_buffer[DType.float32](max(1, cov_words))
    var d_pm = ctx.enqueue_create_buffer[DType.float32](max(1, nf * nt * n if keep_all else 1))
    var d_pc = ctx.enqueue_create_buffer[DType.float32](max(1, nf * nt * n * n if keep_all else 1))
    var d_sm = ctx.enqueue_create_buffer[DType.float32](max(1, nf * nt * n if (uc or predict) else 1))
    var d_sc = ctx.enqueue_create_buffer[DType.float32](max(1, nf * nt * n * n if (uc or predict) else 1))
    var d_extra = ctx.enqueue_create_buffer[DType.float32](max(1, extra_words))
    var d_lt = ctx.enqueue_create_buffer[DType.float32](max(1, nf * nt))
    var d_ll = ctx.enqueue_create_buffer[DType.float32](max(1, nf))
    var d_pred = ctx.enqueue_create_buffer[DType.float32](max(1, nf * nt if keep_pred != 0 else 1))
    var d_st = ctx.enqueue_create_buffer[DType.int32](max(1, nf))
    var d_arena = ctx.enqueue_create_buffer[DType.float32](ss_arena_words(W, nf))
    # THE INTERMEDIATE RESULTS (task T10; statespace/request.mojo): a device buffer for each one asked, downloaded
    # once after the launch; one not asked has NO buffer (audit w530-t10a, AGENTS.md "What we compute and is useful,
    # we expose": a default call creates the same 23 buffers it did before the task). Its pointer argument is
    # `spare`, the observations' buffer: every body writes an intermediate result only under its SS_X_* bit or keep
    # flag (statespace/kalman.mojo `_kf_filter_body` KX, nonlinear.mojo `_nl_filter_body` KX, structural.mojo
    # `uc_fit_one` keep_llt / keep_sdist), all 0 for one not asked, so nothing is ever written through it. The
    # filters' llf_obs is d_lt itself (written by every filter already); the structural fit's is its own.
    var xmask = r.extras_mask()
    var x_pred = (xmask & SS_X_PRED) != 0
    var kpd = r.uc_word(UCS_NQ) if uc else 0
    var keep_llt_uc = 1 if (uc and r.out_llt != 0) else 0
    var keep_sdist = 1 if (uc and r.out_sdist != 0) else 0
    # one pointer a buffer, for whichever launch below runs; every buffer is held to the end of the function
    var p_x: SP = d_x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_f: SP = d_f.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_h: SP = d_h.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_q: SP = d_q.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_r: SP = d_r.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_bo: SP = d_bo.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_dof: SP = d_dof.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_x0: SP = d_x0.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_p0: SP = d_p0.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_iv0: SP = d_iv0.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_mean: SP = d_mean.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_cov: SP = d_cov.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_pm: SP = d_pm.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_pc: SP = d_pc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_sm: SP = d_sm.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_sc: SP = d_sc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_extra: SP = d_extra.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_lt: SP = d_lt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_pred: SP = d_pred.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_st: IP = d_st.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p_arena: SP = d_arena.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var spare = p_x
    var d_xv = _x_buf(ctx, r.out_innov != 0, nf * nt * m)
    var d_xs = _x_buf(ctx, r.out_scov != 0, nf * nt * m * m)
    var d_xk = _x_buf(ctx, r.out_gain != 0, nf * nt * n * m)
    var d_xpm = _x_buf(ctx, x_pred, nf * (nt + 1) * n)
    var d_xpc = _x_buf(ctx, x_pred, nf * (nt + 1) * n * n)
    var d_xl = _x_buf(ctx, keep_llt_uc != 0, nf * nt)
    var d_xd = _x_buf(ctx, keep_sdist != 0, nf * kpd * nt)
    var p_xv = spare
    var p_xs = spare
    var p_xk = spare
    var p_xpm = spare
    var p_xpc = spare
    var p_xl = spare
    var p_xd = spare
    if r.out_innov != 0:
        p_xv = d_xv.value().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if r.out_scov != 0:
        p_xs = d_xs.value().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if r.out_gain != 0:
        p_xk = d_xk.value().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if x_pred:
        p_xpm = d_xpm.value().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if x_pred:
        p_xpc = d_xpc.value().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if keep_llt_uc != 0:
        p_xl = d_xl.value().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if keep_sdist != 0:
        p_xd = d_xd.value().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if uc and r.uc_method == SS_UCM_NM:
        ctx.enqueue_function[ss_uc_kernel[W, False]](
            Int32(nf), Int32(nt), p_f, p_h, Int32(r.uc_maxiter),
            p_x, p_iv0, Int32(r.info0), p_sm, p_sc, p_pm, p_pc, p_lt, p_mean, p_cov, p_extra, p_pred, Int32(keep_pred),
            p_st, p_arena,
            Int32(xmask), p_xv, p_xs, p_xk, p_xpm,
            p_xpc, p_xl, Int32(keep_llt_uc), p_xd, Int32(keep_sdist), Int32(0),
            grid_dim=(_grid(nf), 1, 1), block_dim=(SS_TPB, 1, 1),
        )
    elif uc:
        ctx.enqueue_function[ss_uc_kernel[W, True]](
            Int32(nf), Int32(nt), p_f, p_h, Int32(r.uc_maxiter),
            p_x, p_iv0, Int32(r.info0), p_sm, p_sc, p_pm, p_pc, p_lt, p_mean, p_cov, p_extra, p_pred, Int32(keep_pred),
            p_st, p_arena,
            Int32(xmask), p_xv, p_xs, p_xk, p_xpm,
            p_xpc, p_xl, Int32(keep_llt_uc), p_xd, Int32(keep_sdist), Int32(r.uc_method),
            grid_dim=(_grid(nf), 1, 1), block_dim=(SS_TPB, 1, 1),
        )
    elif spread:
        ctx.enqueue_function[ss_uc_cov_kernel[W]](
            Int32(nf), Int32(nt), p_f, p_h, p_x, p_iv0, Int32(r.uc_method), p_sm, p_sc, p_pm, p_pc, p_lt, p_cov, p_mean,
            p_st, p_arena,
            grid_dim=(_grid(nf), 1, 1), block_dim=(SS_TPB, 1, 1),
        )
    elif predict:
        ctx.enqueue_function[ss_uc_predict_kernel[W]](
            Int32(nf), Int32(nt), p_f, p_h, Int32(r.uc_rows), p_x, p_iv0, Int32(r.uc_method),
            Int32(r.uc_from), Int32(r.uc_span), p_sm, p_sc, p_pm, p_pc, p_lt, p_mean, p_st, p_arena,
            grid_dim=(_grid(nf), 1, 1), block_dim=(SS_TPB, 1, 1),
        )
    elif forecast:
        ctx.enqueue_function[ss_uc_forecast_kernel[W]](
            Int32(nf), Int32(nt), p_f, p_h, p_x, p_iv0, p_mean, p_st, p_arena,
            grid_dim=(_grid(nf), 1, 1), block_dim=(SS_TPB, 1, 1),
        )
    elif r.op == SS_OP_INFO:
        ctx.enqueue_function[ss_info_kernel[W]](
            Int32(nf), Int32(nt), Int32(n), Int32(m), p_x, p_f, Int32(r.f_per), p_h, Int32(r.h_per), p_q, Int32(r.q_per),
            p_r, Int32(r.r_per), p_bo, Int32(r.bo_per), p_dof, Int32(r.dof_per), p_x0, Int32(r.x0_per), p_p0,
            Int32(r.p0_per), Int32(r.info0), p_iv0, Int32(r.iv0_per), d_im0.unsafe_ptr(), Int32(r.im0_per), p_mean,
            p_cov, p_st, p_arena,
            grid_dim=(_grid(nf), 1, 1), block_dim=(SS_TPB, 1, 1),
        )
    elif r.kind == SS_KIND_LINEAR:
        ctx.enqueue_function[ss_linear_kernel[W]](
            Int32(nf), Int32(nt), Int32(n), Int32(m), Int32(keep), Int32(1 if smooth else 0), p_x, p_f, Int32(r.f_per),
            p_h, Int32(r.h_per), p_q, Int32(r.q_per), p_r, Int32(r.r_per), p_bo, Int32(r.bo_per), p_dof,
            Int32(r.dof_per), p_x0, Int32(r.x0_per), p_p0, Int32(r.p0_per), p_mean, p_cov, p_pm, p_pc, p_lt, p_st,
            p_arena, Int32(xmask), p_xv, p_xs,
            p_xk, p_xpm, p_xpc,
            grid_dim=(_grid(nf), 1, 1), block_dim=(SS_TPB, 1, 1),
        )
    elif r.tmodel == SS_TM_USER:
        # the caller's own models: their plans go up, and every filter has words for its evaluations in device memory. They live
        # to the end of this branch's own wait, which no other call makes
        var d_ut = _up(ctx, r.um_t, r.um_t_count)
        var d_uo = _up(ctx, r.um_o, r.um_o_count)
        var d_us = ctx.enqueue_create_buffer[DType.float32](max(1, nf * r.um_words))
        ctx.enqueue_function[ss_nonlinear_kernel[W, True]](
            Int32(nf), Int32(nt), Int32(n), Int32(m), Int32(keep), Int32(r.kind), Int32(r.tmodel),
            Int32(r.omodel), Int32(r.sqrt_form), _i32(r.p_dt), _i32(r.p_sx), _i32(r.p_sy), _i32(r.p_alpha),
            _i32(r.p_beta), _i32(r.p_kappa), p_x, p_q, Int32(r.q_per), p_r, Int32(r.r_per), p_x0, Int32(r.x0_per), p_p0,
            Int32(r.p0_per), p_mean, p_cov, p_lt, p_st, p_arena,
            Int32(xmask), p_xv, p_xs, p_xk, p_xpm,
            p_xpc, d_ut.unsafe_ptr(), d_uo.unsafe_ptr(), d_us.unsafe_ptr(), Int32(r.um_words),
            grid_dim=(_grid(nf), 1, 1), block_dim=(SS_TPB, 1, 1),
        )
        ctx.synchronize()
        _ = d_ut^
        _ = d_uo^
        _ = d_us^
    else:
        ctx.enqueue_function[ss_nonlinear_kernel[W, False]](
            Int32(nf), Int32(nt), Int32(n), Int32(m), Int32(keep), Int32(r.kind), Int32(r.tmodel),
            Int32(r.omodel), Int32(r.sqrt_form), _i32(r.p_dt), _i32(r.p_sx), _i32(r.p_sy), _i32(r.p_alpha),
            _i32(r.p_beta), _i32(r.p_kappa), p_x, p_q, Int32(r.q_per), p_r, Int32(r.r_per), p_x0, Int32(r.x0_per), p_p0,
            Int32(r.p0_per), p_mean, p_cov, p_lt, p_st, p_arena,
            Int32(xmask), p_xv, p_xs, p_xk, p_xpm,
            p_xpc, spare, spare, spare, Int32(0),
            grid_dim=(_grid(nf), 1, 1), block_dim=(SS_TPB, 1, 1),
        )
    if r.op == SS_OP_LOGLIK:
        ctx.enqueue_function[ss_ll_kernel](
            Int32(nf), Int32(nt), p_lt, d_ll.unsafe_ptr(),
            grid_dim=(_grid(nf), 1, 1), block_dim=(SS_TPB, 1, 1),
        )
    ctx.synchronize()
    if forecast:
        # the forecasts only: nf x steps words (the caller's out_mean holds no more)
        transfer_download_f32_into[_SS_POOL](ctx, d_mean, nf * nt, f32_ptr(r.out_mean))
    elif predict:
        transfer_download_f32_into[_SS_POOL](ctx, d_mean, nf * answered, f32_ptr(r.out_mean))
    elif keep != 0:
        _answer(ctx, d_mean, nf * nt * n, r.out_mean)
        _answer(ctx, d_cov, nf * nt * n * n, r.out_cov)
    else:
        _answer(ctx, d_ll, nf, r.out_ll)
    if uc:
        transfer_download_f32_into[_SS_POOL](ctx, d_extra, extra_words, f32_ptr(r.out_extra))
        if keep_pred != 0:
            transfer_download_f32_into[_SS_POOL](ctx, d_pred, nf * nt, f32_ptr(r.out_pred))
    # the asked intermediate results, each downloaded once (none asked: no download)
    if r.out_innov != 0:
        _answer(ctx, d_xv.value(), nf * nt * m, r.out_innov)
    if r.out_scov != 0:
        _answer(ctx, d_xs.value(), nf * nt * m * m, r.out_scov)
    if r.out_gain != 0:
        _answer(ctx, d_xk.value(), nf * nt * n * m, r.out_gain)
    if x_pred:
        _answer(ctx, d_xpm.value(), nf * (nt + 1) * n, r.out_pmean)
        _answer(ctx, d_xpc.value(), nf * (nt + 1) * n * n, r.out_pcov)
    if keep_llt_uc != 0:
        transfer_download_f32_into[_SS_POOL](ctx, d_xl.value(), nf * nt, f32_ptr(r.out_llt))
    elif r.out_llt != 0 and r.op != SS_OP_LOGLIK and not forecast:
        # a filter's llf_obs: the terms every filter wrote (loglikelihood sums them in place; never asked there)
        _answer(ctx, d_lt, nf * nt, r.out_llt)
    if keep_sdist != 0:
        transfer_download_f32_into[_SS_POOL](ctx, d_xd.value(), nf * kpd * nt, f32_ptr(r.out_sdist))
    transfer_download_i32_into[_SS_POOL_I32](ctx, d_st, nf, i32_ptr(r.out_status))
    # every buffer below was read by the launches above; named after the downloads' waits (AGENTS.md part 6)
    _ = d_x^
    _ = d_f^
    _ = d_h^
    _ = d_q^
    _ = d_r^
    _ = d_bo^
    _ = d_dof^
    _ = d_x0^
    _ = d_p0^
    _ = d_iv0^
    _ = d_im0^
    _ = d_mean^
    _ = d_cov^
    _ = d_pm^
    _ = d_pc^
    _ = d_sm^
    _ = d_sc^
    _ = d_extra^
    _ = d_lt^
    _ = d_ll^
    _ = d_pred^
    _ = d_st^
    _ = d_arena^
    _ = d_xv^
    _ = d_xs^
    _ = d_xk^
    _ = d_xpm^
    _ = d_xpc^
    _ = d_xl^
    _ = d_xd^
