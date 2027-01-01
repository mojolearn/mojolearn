# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Host-pointer surface for the batched ARIMA lane, what `bindings/` calls.

Shaped like `tsa/estimator.mojo` and `svm/estimator.mojo`, raw host pointers
in and out, one `DeviceContext` per call destroyed with it, no pointer
retained past the call. The binding is `bindings/_mojolearn_arima.mojo` and
the wrapper is `python/mojolearn/_arima_impl.py`.

THREE ENTRY POINTS, AND THEY ARE THE WHOLE PUBLIC DOOR

    arima_fit_ptr_host       `ARIMA.fit` (`arima.pyx:860-958`) with
                             `method = "ml"`, `start_params = None`,
                             `simple_differencing = True`, with or without
                             exogenous regressors. Runs
                             `estimate_x0`, the inverse Jones transform,
                             the own-written batched L-BFGS, the forward
                             transform and the unpack, then evaluates the
                             log-likelihood once more AT the fitted point
                             so the caller has a number the optimizer's
                             rescaled objective does not give it.
    arima_predict_ptr_host   `ARIMA.predict(start, end, exog)`
                             (`arima.pyx:615`) with `level = None`.
    arima_forecast_ptr_host  `ARIMA.forecast(nsteps)` (`arima.pyx:770`),
                             which the reference spells `predict(n_obs, n_obs +
                             nsteps)` and is that here too.

EVERY OUTPUT SIZE IS A FUNCTION OF `(batch_size, n_obs, order, n_steps)`
ALONE, so the Python caller allocates before it calls and nothing here has
to hand a length back through a second call. Written out because the
question was asked of this design directly and the answer is not obviously
yes for a fit.

    fit       params  N * batch_size,  N = p + q + P + Q + k + n_exog + 1
              x       N * batch_size
              x0      N * batch_size
              stats   2 * batch_size   float32
              flags   2 * batch_size   int32
    predict   out     (end - start) * batch_size
    forecast  out     n_steps * batch_size

`N` is `ARIMAOrder::complexity()`, and the Python side computes the same `N`
from the order tuple and the regressor count the fit was handed. Nothing here is sized by an
answer. Contrast `svm/estimator.mojo`, where `n_support` is not known until
the solve finishes and the caller has to allocate the worst case; ARIMA has
no such quantity.

DEVIATION 990: THE FITTED MODEL CROSSES BACK TO THE HOST AND IS UPLOADED
AGAIN AT EVERY PREDICT. The ARIMA sibling of DEVIATION 873. This boundary
retains no device pointer, so `fit` writes the packed transformed parameter
vector into the caller's array and `predict` and `forecast` take that array
back and `unpack` it onto a fresh device. Upstream keeps `ARIMAParams` on
the device between calls. Nothing numeric changes, because the packed vector
is float32 on both sides and the round trip is a copy; what changes is one
upload of `N * batch_size` floats per predict, which is small beside the
Kalman pass that follows it.

DEVIATION 992: `method` CROSSES AS AN INTEGER (0 ml, 1 css, 2 css-ml), checked
here before the `DeviceContext` exists. Lane w777 (2026-12-23): css and css-ml,
refused before, run: `arima/impl/css_body.mojo` states the objective.

WHAT THIS SURFACE DOES NOT ADD. Every other refusal already exists one layer
down and is raised there by name. `arima/impl/tsa/arima_common.mojo::
validate_order` refuses `n_exog < 0` or above `EXOG_MAX`, `p, q, P, Q
> 8`, `d + D > 2`, a seasonal order with `s < 2` and an order with no
parameters at all; `arima/impl/batched_arima.mojo::series_missing`
refuses an infinite value (a NaN is a missing observation); `predict` refuses `start <
0` and `end <= start`. `validate_order` is called HERE as well, before any
device work, so a refused parameter costs nothing, and it is called again
underneath, which keeps the guarantee independent of this file.

CROSS-VENDOR STATUS. The lane behind this surface is bit-identical on three
vendors at `221aa141`, 139 card records (`arima/arima_main.mojo`'s header
carries the evidence). THAT CARD IS THE KALMAN FILTER AND ITS STAGES, NOT
THIS FILE. The fit landed after it and the card was re-emitted byte
identical, which says the fit moved no stage the card records. The run
THROUGH this door came later: the identity harness's 136-lane record at
4048e1b51 reads IDENTICAL x3 on every training and infer cell of the arima,
arima-011 and arima-seasonal-c lanes across the Apple M4, an H100 and an
MI325X (bench/results/identity_break/2026-09-14_136-lanes/).
"""

# DEVIATION 2486: bulk host staging; stream/lifetime boundaries unchanged.
from core.hostptr import copy_f32
from core.transfer import (
    transfer_download_f32_into, transfer_download_f32_list, transfer_upload_list, transfer_upload_ptr,
)
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE as _DEVCTX_MODE, NUMERIC_IDENTICAL as _DEVCTX_IDENTICAL
#: The pinned download stages of this module and tier (core/transfer.mojo).
comptime _XFER_POOL = "MojolearnArimaTransferStagesIdenticalV1" if _DEVCTX_MODE == _DEVCTX_IDENTICAL else "MojolearnArimaTransferStagesFastV1"

#: This binding's ONE process-lifetime DeviceContext (core/neural_context.mojo,
#: lane/devctx-lifetime): a context per call exhausts Metal command queues.
comptime _DEVCTX_SLOT = "MojolearnArimaContextIdenticalV3" if _DEVCTX_MODE == _DEVCTX_IDENTICAL else "MojolearnArimaContextFastV3"


from core.fold_x_device import fold_x_emit, fold_x_fill  # lane w1132d: a series, and a forecast, in a hand-off slot
from core.identity_trace import IdentityTrace
from std.memory import bitcast

from arima.impl.arima_ic import ARIMA_IC_TPB, arima_ic_kernel
from arima.impl.batched_kalman import KALMAN_TPB
from arima.impl.batched_arima import (
    LoglikeResult, _copy_params, batched_diff, batched_loglike_x, loglike_work, predict_x,
)
from arima.impl.css_body import (
    ARIMA_METHOD_CSS, ARIMA_METHOD_MLE, arima_method_check, arima_method_of, arima_starts_given, arima_truncate_of,
)
from arima.impl.css_device import css_launch
from arima.impl.batched_fit import batched_fit_x
from arima.exog_layout import exog_filter_layout, exog_refuse_constant
from arima.impl.trend_device import trend_device_regressors, trend_device_report
from arima.trend import trend_plan, trend_plan_words
from core.arima_trend_word import (
    arima_asks_variance, arima_concentrates, arima_frees_ar, arima_frees_ma, arima_keeps_differences, arima_trend_check,
    arima_trend_count, arima_trend_intercept,
)
from arima.start_params import arima_start_values
from tsa.impl.timeSeries.arima_helpers import prepare_data
from arima.impl.tsa.arima_common import refuse_batch_shape as _refuse_shape
from arima.impl.tsa.arima_common import (
    ARIMAOrder,
    ARIMAParams,
    pack,
    unpack,
    validate_order,
)


# ---------------------------------------------------------------------------
# the log-likelihood method, as an integer (DEVIATION 992)
# ---------------------------------------------------------------------------
# cuML's `LoglikeMethod` is `{MLE, CSS}` and `arima.pyx:944` accepts the
# three strings "ml", "css" and "css-ml". These are the codes the Python
# wrapper sends, in the same order that file lists them.
#
# Lane w777: all three run (`arima/impl/css_body.mojo` holds the codes, the
# check of them and the conditional objective). `arima.pyx:947-950` silently
# forces `method` to "ml" when the series has missing values; that arm is not
# copied: it is a downgrade the caller cannot see, so "css" and "css-ml" refuse
# a series with a missing value and "ml" serves it.


# ---------------------------------------------------------------------------
# the plumbing this layer owns
# ---------------------------------------------------------------------------


def _order(
    p: Int, d: Int, q: Int, P: Int, D: Int, Q: Int, s: Int, k: Int, n_exog: Int
) raises -> ARIMAOrder:
    """The nine integers as an `ARIMAOrder`, validated before anything opens
    a device (`n_exog` included: negative, or above `EXOG_MAX`, is refused
    by name there). `k` is the trend's word (core/arima_trend_word.mojo): bit 0 the
    intercept, the powers of time above it the first of the order's
    regressors, before the caller's `n_exog`."""
    arima_trend_check(k, d, D)
    var order = ARIMAOrder(p, d, q, P, D, Q, s, arima_trend_intercept(k), arima_trend_count(k) + n_exog,
                           arima_keeps_differences(k) and d + D > 0, variance=arima_asks_variance(k),
                           free_ar=arima_frees_ar(k), free_ma=arima_frees_ma(k),
                           concentrates=arima_concentrates(k) and not arima_asks_variance(k))
    validate_order(order)
    return order


def _upload_f32(
    ctx: DeviceContext, ptr: MutPointer[Float32, MutUntrackedOrigin], n: Int
) raises -> DeviceBuffer[DType.float32]:
    """Copy `n` floats from the caller's memory onto the device (a one-cell
    buffer when `n` is 0). core/transfer.mojo (lane fx-transfer-helpers,
    2026-11-18): read in place at `ptr`, which the caller keeps alive for the
    whole call, and drained before the return; the pinned staging buffer and
    the host copy into it per call are gone."""
    return transfer_upload_ptr[DType.float32](ctx, ptr, n if n > 0 else 0, n if n > 0 else 1)


def _series_on(ctx: DeviceContext, ptr: MutPointer[Float32, MutUntrackedOrigin], n: Int) raises -> DeviceBuffer[DType.float32]:
    """A fit's series on the device: `_upload_f32`, or, where the address is THE FOLD X WORD of a hand-off slot (below 0,
    core/fold_x_device.mojo), one device copy of its words, with no wait: the fit's own launches follow it."""
    if Int(ptr) < 0:
        var there = ctx.enqueue_create_buffer[DType.float32](n)
        fold_x_fill(ctx, there, Int(ptr), n)
        return there^
    return _upload_f32(ctx, ptr, n)


def _upload_list(ctx: DeviceContext, values: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    """`values` onto the device (a one-cell buffer for an empty list), read
    in place from the list (core/transfer.mojo). Gone: a pinned buffer per
    call and one store per word into it."""
    var n = len(values)
    return transfer_upload_list[DType.float32](ctx, values, n, max(1, n))


def _download_f32(
    ctx: DeviceContext,
    buf: DeviceBuffer[DType.float32],
    ptr: MutPointer[Float32, MutUntrackedOrigin],
    n: Int,
) raises:
    """Copy the whole of `buf` back into the caller's memory. `buf` must be
    exactly `n` floats long; every buffer handed here is allocated at that
    length by the routine that produced it. An address below 0 names a
    hand-off slot (core/fold_x_device.mojo): one device copy into it, waited."""
    if Int(ptr) < 0:
        fold_x_emit(ctx, buf, Int(ptr), n)
        return
    # core/transfer.mojo (lane fx-transfer-helpers, 2026-11-18): the copy
    # engine writes the caller's pages. Gone: a pinned buffer per call and one
    # load and store per word out of it.
    transfer_download_f32_into[_XFER_POOL](ctx, buf, n, ptr)


def _write_list_f32(
    ptr: MutPointer[Float32, MutUntrackedOrigin], values: List[Float32], offset: Int
) raises:
    for i in range(len(values)):
        ptr.unsafe_store(offset + i, values[i])


def _write_list_i32(
    ptr: MutPointer[Int32, MutUntrackedOrigin], values: List[Int32], offset: Int
) raises:
    for i in range(len(values)):
        ptr.unsafe_store(offset + i, values[i])


def _loglike_at(
    ctx: DeviceContext,
    mut y: DeviceBuffer[DType.float32],
    mut exog: DeviceBuffer[DType.float32],
    batch_size: Int,
    n_obs: Int,
    order: ARIMAOrder,
    mut params: ARIMAParams,
    ic_address: Int = 0,
    pen_aic: Float64 = 0.0,
    pen_bic: Float64 = 0.0,
) raises -> List[Float32]:
    """The log-likelihood of `params` on `y`, one value per series. With
    `ic_address` (lane cpu3-seq, 2026-10-04) the AIC and BIC are written
    there too, `2 * batch_size` float64, by `arima_ic_kernel` over the
    resident log-likelihood (`arima/impl/arima_ic.mojo`).

    THE OPTIMIZER'S `fx` IS NOT THIS NUMBER. `eval_batch` minimizes
    `-loglike / (n_obs - 1)`, so recovering the log-likelihood from it costs
    a float32 negate and a float32 multiply whose rounding nobody has
    measured. One more Kalman pass at the point the fit returned is cheaper
    to reason about than that arithmetic, and it is what cuML's own
    `information_criterion` does (`batched_arima.cu:592-618` calls
    `batched_loglike` again with `trans = false` rather than reusing
    anything from the fit).

    `trans = false`, because `params` are the FITTED parameters and are
    already forward transformed, which is the same argument `predict` makes
    at `batched_arima.cu:175`. `check_finite = false`, because
    `batched_fit` already refused a non-finite series once and nothing has
    written the buffer since. `infeasible_inf`: a series the fit stopped
    at an infeasible start (retcode NUMERIC_ERROR) reads -inf, reported,
    not raised for the whole batch."""
    var fut = ctx.enqueue_create_buffer[DType.float32](1)
    var n_ser = order.n_exog * batch_size
    if order.need_diff():
        var n_kf = n_obs - order.n_diff()
        var y_kf = ctx.enqueue_create_buffer[DType.float32](n_kf * batch_size)
        batched_diff(ctx, y_kf, y, batch_size, n_obs, order)
        var x_kf = ctx.enqueue_create_buffer[DType.float32](max(1, n_kf * n_ser))
        if n_ser > 0:
            prepare_data(ctx, x_kf, exog, n_ser, n_obs, order.d, order.D, order.s)
        ctx.synchronize()
        var lld = batched_loglike_x(
            ctx, y_kf, x_kf, fut, batch_size, n_kf, order.without_diff(), params,
            False, 0, KALMAN_TPB, False, True,
        )
        if ic_address != 0:
            _ic_into(ctx, lld, batch_size, ic_address, pen_aic, pen_bic)
        var got = lld.loglike.copy()
        _ = lld^
        _ = x_kf^
        _ = y_kf^
        _ = fut^
        return got^
    var ll = batched_loglike_x(
        ctx, y, exog, fut, batch_size, n_obs, order, params, False, 0, KALMAN_TPB, False, True
    )
    if ic_address != 0:
        _ic_into(ctx, ll, batch_size, ic_address, pen_aic, pen_bic)
    var out = ll.loglike.copy()
    _ = ll^
    _ = fut^
    return out^


def _css_loglike_at(
    ctx: DeviceContext, mut y: DeviceBuffer[DType.float32], mut exog: DeviceBuffer[DType.float32], batch_size: Int,
    n_obs: Int, order: ARIMAOrder, mut params: ARIMAParams, ic_address: Int, pen_aic: Float64, pen_bic: Float64,
) raises -> List[Float32]:
    """`_loglike_at` of a "css" fit (lane w777): the conditional log-likelihood of the fitted `params` on the
    differenced series, one launch, with the criteria as there."""
    var n_kf = n_obs - order.n_diff()
    var n_ser = order.n_exog * batch_size
    var y_kf = ctx.enqueue_create_buffer[DType.float32](n_kf * batch_size)
    var x_kf = ctx.enqueue_create_buffer[DType.float32](max(1, n_kf * n_ser))
    if order.need_diff():
        batched_diff(ctx, y_kf, y, batch_size, n_obs, order)
        if n_ser > 0:
            prepare_data(ctx, x_kf, exog, n_ser, n_obs, order.d, order.D, order.s)
    else:
        ctx.enqueue_copy(dst_buf=y_kf, src_buf=y.create_sub_buffer[DType.float32](0, n_kf * batch_size))
        if n_ser > 0:
            ctx.enqueue_copy(dst_buf=x_kf, src_buf=exog.create_sub_buffer[DType.float32](0, n_kf * n_ser))
    var order_kf = order.without_diff()
    var at = loglike_work(ctx, order_kf, batch_size, 1)
    _copy_params(ctx, params, at.t_params, order_kf, batch_size)
    css_launch(ctx, y_kf, x_kf, batch_size, n_kf, order_kf, at)
    if ic_address != 0:
        _ic_into(ctx, at, batch_size, ic_address, pen_aic, pen_bic)
    var got = transfer_download_f32_list[_XFER_POOL](ctx, at.ws.loglike, batch_size)
    _ = at^
    _ = x_kf^
    _ = y_kf^
    return got^


def _ic_into(
    ctx: DeviceContext,
    mut r: LoglikeResult,
    batch_size: Int,
    ic_address: Int,
    pen_aic: Float64,
    pen_bic: Float64,
) raises:
    """AIC then BIC (`2 * batch_size` binary64) into the caller's memory at
    `ic_address`, computed on the device from `r`'s resident log-likelihood
    and refusal codes; one copy out, one wait."""
    if batch_size <= 0:
        return
    var d_ic = ctx.enqueue_create_buffer[DType.uint64](2 * batch_size)
    ctx.enqueue_function[arima_ic_kernel](
        d_ic.unsafe_ptr(), r.ws.loglike.unsafe_ptr(), r.ws.info_init.unsafe_ptr(),
        r.ws.info_loop.unsafe_ptr(), Int32(batch_size),
        bitcast[DType.uint64](pen_aic), bitcast[DType.uint64](pen_bic),
        grid_dim=((batch_size + ARIMA_IC_TPB - 1) // ARIMA_IC_TPB, 1, 1),
        block_dim=(ARIMA_IC_TPB, 1, 1),
    )
    var dst = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=ic_address)
    ctx.enqueue_copy(dst_ptr=dst, src_buf=d_ic)
    ctx.synchronize()
    _ = d_ic^


def arima_ic_from_loglike_ptr_host(
    ll_ptr: MutPointer[Float32, MutUntrackedOrigin],
    ic_address: Int,
    batch_size: Int,
    pen_aic: Float64,
    pen_bic: Float64,
) raises -> Int:
    """AIC then BIC (`2 * batch_size` binary64 at `ic_address`) for a fit
    the AutoARIMA order search produced (MOJOLEARN_ARIMA_FAST_SEARCH_REUSE,
    _CSS_SEARCH, _STEPWISE: `ARIMA._adopt_fit` of the search's fit block,
    lane arima-ics, 2026-10-05). The SAME device kernel the plain fit runs
    (`arima_ic_kernel`, `_ic_into`) over the search's log-likelihood row
    `ll_ptr`. The refusal codes are zero: the search's row already carries
    the -inf of an infeasible series (`order_ll_kernel`'s rule, the kernel's
    own), so the criterion is the plain fit's rule on the same value.
    Returns `batch_size`."""
    if batch_size <= 0:
        return 0
    if ic_address == 0:
        raise Error("arima_ic_from_loglike: a null ic address")
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var d_ll = _upload_f32(ctx, ll_ptr, batch_size)
    var d_info0 = ctx.enqueue_create_buffer[DType.int32](batch_size)
    var d_info1 = ctx.enqueue_create_buffer[DType.int32](batch_size)
    ctx.enqueue_memset(d_info0, Int32(0))
    ctx.enqueue_memset(d_info1, Int32(0))
    var d_ic = ctx.enqueue_create_buffer[DType.uint64](2 * batch_size)
    ctx.enqueue_function[arima_ic_kernel](
        d_ic.unsafe_ptr(), d_ll.unsafe_ptr(), d_info0.unsafe_ptr(),
        d_info1.unsafe_ptr(), Int32(batch_size),
        bitcast[DType.uint64](pen_aic), bitcast[DType.uint64](pen_bic),
        grid_dim=((batch_size + ARIMA_IC_TPB - 1) // ARIMA_IC_TPB, 1, 1),
        block_dim=(ARIMA_IC_TPB, 1, 1),
    )
    var dst = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=ic_address)
    ctx.enqueue_copy(dst_ptr=dst, src_buf=d_ic)
    ctx.synchronize()
    _ = d_ic^
    _ = d_info1^
    _ = d_info0^
    _ = d_ll^
    return batch_size


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------


def arima_fit_ptr_host(
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    exog_address: Int,
    params_ptr: MutPointer[Float32, MutUntrackedOrigin],
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    x0_ptr: MutPointer[Float32, MutUntrackedOrigin],
    stats_ptr: MutPointer[Float32, MutUntrackedOrigin],
    flags_ptr: MutPointer[Int32, MutUntrackedOrigin],
    batch_size: Int,
    n_obs: Int,
    p: Int,
    d: Int,
    q: Int,
    P: Int,
    D: Int,
    Q: Int,
    s: Int,
    k: Int,
    n_exog: Int,
    method_word: Int,
    max_iterations: Int,
    ic_address: Int = 0,
    pen_aic: Float64 = 0.0,
    pen_bic: Float64 = 0.0,
) raises -> Int:
    """`ARIMA(order, seasonal_order, fit_intercept=k).fit(y)`, one shot.
    Returns `N * batch_size`, the number of float32 written to
    `params_ptr`, with `N = p + q + P + Q + k + n_exog + 1`.

    `exog_address` reads `batch_size * n_obs * n_exog` float32 as
    `(batch_size, n_obs, n_exog)` C order (DEVIATION 996), and is not read
    when `n_exog == 0`. A non-finite regressor is refused by name
    (DEVIATION 997) before any device work.

    `y_ptr` reads `batch_size * n_obs` float32 with each SERIES CONTIGUOUS,
    series `b` at `[b * n_obs, (b + 1) * n_obs)`. That is the layout every
    kernel in the lane indexes (`matrix.cuh:74-76`) and it is what cuML's
    `(n_obs, batch_size)` Fortran-order array is in flat bytes. The Python
    wrapper takes `(batch_size, n_obs)` and so hands this over with no
    transpose; it says so, and says why it differs from cuML's Python shape.

    `params_ptr` is written with `N * batch_size` float32, THE FITTED MODEL,
    packed per series in this exact order (`ARIMAParams::pack`'s,
    `arima/impl/tsa/arima_common.mojo`; `k` is the trend's word, the k and
    n_exog of the table the ones `_order` makes of it: the powers of time
    lead the regressors):

        series b occupies [b * N, (b + 1) * N)
            mu       k values     (absent when k == 0)
            beta     n_exog values
            ar       p values
            ma       q values
            sar      P values
            sma      Q values
            sigma2   1 value

    These are FORWARD TRANSFORMED, which is what `predict` must be handed,
    and they are the array `arima_predict_ptr_host` and
    `arima_forecast_ptr_host` take back (DEVIATION 990).

    `x_ptr` is written with `N * batch_size` float32, the UNCONSTRAINED
    optimum in the coordinates the optimizer works in, same packing.
    `x0_ptr` is written with `N * batch_size` float32, the starting point
    the search took, same packing. `method_word` is the method's code with
    fit's start_params and truncate beside it (arima/impl/css_body.mojo THE
    FIT'S METHOD WORD): with ARIMA_FIT_STARTS, `x0_ptr` holds the caller's
    starting parameters, in `params_ptr`'s packing and units, when the call
    begins. Neither is on cuML's Python
    surface. They are here because a fit that goes wrong is nearly always a
    fit that started wrong, and `estimate_x0` is the half of this lane with
    no reference oracle.

    `stats_ptr` is written with `2 * batch_size` float32, in this exact
    order:

        [0 * batch_size, 1 * batch_size)   loglike  (at the fitted point)
        [1 * batch_size, 2 * batch_size)   fx       (the objective the
                                                     optimizer minimized,
                                                     -loglike / (n_obs - 1))

    `flags_ptr` is written with `2 * batch_size` int32, in this exact order:

        [0 * batch_size, 1 * batch_size)   n_iter
        [1 * batch_size, 2 * batch_size)   retcode  (0 is OPT_SUCCESS)

    `ic_address` (lane cpu3-seq, 2026-10-04; 0 = not asked) is written
    with `2 * batch_size` float64: AIC `-2 loglike + pen_aic`, then BIC
    `-2 loglike + pen_bic`, computed on the device in binary64 by
    `arima/impl/arima_ic.mojo` (the host column calls the same arithmetic).
    The penalties are the wrapper's (2N; log(T) N with T after
    differencing). It was the wrapper's native host helper (DEVIATION 991).
    """
    var method = arima_method_of(method_word)
    arima_method_check(method)
    var order = _order(p, d, q, P, D, Q, s, k, n_exog)
    order.truncate = arima_truncate_of(method_word)
    _refuse_shape(batch_size, n_obs, "arima_fit")
    if max_iterations < 1:
        raise Error(
            "arima_fit: max_iterations must be >= 1 (max_iterations="
            + String(max_iterations) + ")"
        )
    var N = order.complexity()
    var exog_host = exog_filter_layout(exog_address, batch_size, n_obs, n_exog, "exog")
    if n_exog > 0 and arima_trend_intercept(k) != 0:
        exog_refuse_constant(exog_host, batch_size, n_obs, n_exog)
    var plan = trend_plan(k, d, D, s, n_obs, n_obs, True)
    var terms = len(plan.powers)
    trend_plan_words(plan, exog_host)  # behind the caller's regressors, in their upload; nothing without a trend
    var starts = List[Float32]()
    if arima_starts_given(method_word):
        starts = arima_start_values(Int(x0_ptr), batch_size, order.k, order.n_exog, p, q, P, Q, plan, order.free_ar,
                                    order.free_ma)

    var ctx = process_ctx[_DEVCTX_SLOT]()
    var trace = IdentityTrace()
    trace.header(
        "arima_fit_ptr_host: batch_size=" + String(batch_size)
        + " n_obs=" + String(n_obs)
        + " order=(" + String(p) + "," + String(d) + "," + String(q) + ")"
        + " seasonal=(" + String(P) + "," + String(D) + "," + String(Q)
        + "," + String(s) + ")"
        + " k=" + String(k) + " max_iterations=" + String(max_iterations)
        + ("" if method == ARIMA_METHOD_MLE else " method=" + String(method))
    )
    var y = _series_on(ctx, y_ptr, batch_size * n_obs)
    # `given` is the regressors themselves without a trend; with one, one launch writes the trend's columns from the time
    # index and the caller's after them. No wait: the fit's own launches come after it on this stream, and `given` is
    # held to the end of the fit (the report reads its last words)
    var given = _upload_list(ctx, exog_host)
    var exog = given.copy() if terms == 0 else trend_device_regressors(ctx, given, terms, batch_size, n_obs, n_exog, 1)
    var params = ARIMAParams(ctx, order, batch_size)
    var r = batched_fit_x(
        ctx, y, exog, batch_size, n_obs, order, params, trace, starts, max_iterations, method=method
    )
    order.missing = r.missing
    # "css" reports the likelihood it maximized, the conditional one; "ml" and "css-ml" the exact one
    var loglike = _css_loglike_at(
        ctx, y, exog, batch_size, n_obs, order, params, ic_address, pen_aic, pen_bic
    ) if method == ARIMA_METHOD_CSS else _loglike_at(
        ctx, y, exog, batch_size, n_obs, order, params, ic_address, pen_aic, pen_bic
    )

    if terms == 0:
        _write_list_f32(params_ptr, r.t_x, 0)
    else:
        # the fitted terms in the caller's units (arima/trend.mojo): `params` packed, turned back in place, read back
        var told = ctx.enqueue_create_buffer[DType.float32](N * batch_size)
        pack(ctx, params, order, batch_size, told)
        trend_device_report(ctx, told, given, terms, order, batch_size, n_obs)
        _download_f32(ctx, told, params_ptr, N * batch_size)
        _ = told^
    _write_list_f32(x_ptr, r.x, 0)
    _write_list_f32(x0_ptr, r.x0, 0)
    _write_list_f32(stats_ptr, loglike, 0)
    _write_list_f32(stats_ptr, r.fx, batch_size)
    _write_list_i32(flags_ptr, r.n_iter, 0)
    _write_list_i32(flags_ptr, r.retcode, batch_size)

    _ = r^
    _ = params^
    _ = exog^
    _ = given^
    _ = y^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return N * batch_size


# ---------------------------------------------------------------------------
# predict and forecast
# ---------------------------------------------------------------------------


def _predict_into(
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    exog_address: Int,
    exog_fut_address: Int,
    params_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    batch_size: Int,
    n_obs: Int,
    start: Int,
    end: Int,
    order: ARIMAOrder,
    trend: Int,
    who: String,
) raises -> Int:
    """The body both public prediction entries share, so `forecast` cannot
    drift from `predict` by an edit to one of them. `trend` is the word
    `order` was made of (`_order`)."""
    _refuse_shape(batch_size, n_obs, who)
    if start < 0 or end <= start:
        raise Error(
            who + ": need 0 <= start < end (start=" + String(start)
            + ", end=" + String(end) + ")"
        )
    if start > n_obs:
        raise Error(
            who + ": there can't be a gap between the data and the"
            " prediction (start=" + String(start) + ", n_obs="
            + String(n_obs) + ")"
        )
    var N = order.complexity()
    var predict_ld = end - start
    var num_steps = end - n_obs if end > n_obs else 0
    var plan = trend_plan(trend, order.d, order.D, order.s, n_obs, end, False)
    var terms = len(plan.powers)
    var n_exog = order.n_exog - terms
    var exog_host = exog_filter_layout(exog_address, batch_size, n_obs, n_exog, "exog")
    var fut_host = exog_filter_layout(
        exog_fut_address, batch_size, num_steps, n_exog, "exog (future values)"
    )
    # the trend's words behind the caller's regressors, in their uploads; nothing without a trend
    trend_plan_words(plan, exog_host)
    trend_plan_words(plan, fut_host)

    var ctx = process_ctx[_DEVCTX_SLOT]()

    # Stage the four immutable inputs as one upload batch.  The generic
    # helpers synchronize before returning because their host allocations
    # cannot outlive the helper.  Keeping all four staging allocations here
    # makes their lifetime explicit and removes three host/device round trips
    # from every predict/forecast call (including the common no-exog case,
    # where the old empty uploads still synchronized).
    var y_count = batch_size * n_obs
    var params_count = N * batch_size
    var exog_count = len(exog_host)
    var fut_count = len(fut_host)
    var y = ctx.enqueue_create_buffer[DType.float32](y_count)
    var given = ctx.enqueue_create_buffer[DType.float32](max(1, exog_count))
    var given_fut = ctx.enqueue_create_buffer[DType.float32](max(1, fut_count))
    var xin = ctx.enqueue_create_buffer[DType.float32](params_count)
    var there = Int(y_ptr) < 0  # the series in a hand-off slot: copied on the device, nothing staged
    var y_host = ctx.enqueue_create_host_buffer[DType.float32](1 if there else y_count)
    var exog_stage = ctx.enqueue_create_host_buffer[DType.float32](max(1, exog_count))
    var fut_stage = ctx.enqueue_create_host_buffer[DType.float32](max(1, fut_count))
    var params_host = ctx.enqueue_create_host_buffer[DType.float32](params_count)
    if there:
        fold_x_fill(ctx, y, Int(y_ptr), y_count)
    else:
        copy_f32(y_ptr, y_host.unsafe_ptr(), y_count)
        ctx.enqueue_copy(dst_buf=y, src_ptr=y_host.unsafe_ptr())
    copy_f32(params_ptr, params_host.unsafe_ptr(), params_count)
    for i in range(exog_count):
        exog_stage.unsafe_ptr().unsafe_store(i, exog_host[i])
    for i in range(fut_count):
        fut_stage.unsafe_ptr().unsafe_store(i, fut_host[i])
    if exog_count > 0:
        ctx.enqueue_copy(dst_buf=given, src_ptr=exog_stage.unsafe_ptr())
    if fut_count > 0:
        ctx.enqueue_copy(dst_buf=given_fut, src_ptr=fut_stage.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=xin, src_ptr=params_host.unsafe_ptr())
    # without a trend the uploads are the regressors; with one, a launch each writes its columns over the sample and past
    # it, then the caller's, ahead of the one wait of the staging
    var exog = given.copy() if terms == 0 else trend_device_regressors(ctx, given, terms, batch_size, n_obs, n_exog, 1)
    var exog_fut = given_fut.copy() if terms == 0 else trend_device_regressors(
        ctx, given_fut, terms, batch_size, num_steps, n_exog, n_obs + 1
    )
    ctx.synchronize()
    _ = given^
    _ = given_fut^
    _ = params_host^
    _ = fut_stage^
    _ = exog_stage^
    _ = y_host^
    var written = arima_predict_device(
        ctx, y, exog, exog_fut, xin, out_ptr, batch_size, n_obs, start, end, order
    )
    _ = xin^
    _ = exog_fut^
    _ = exog^
    _ = y^
    _ = ctx^
    return written


def arima_predict_device(
    ctx: DeviceContext,
    mut y: DeviceBuffer[DType.float32],
    mut exog: DeviceBuffer[DType.float32],
    mut exog_fut: DeviceBuffer[DType.float32],
    mut xin: DeviceBuffer[DType.float32],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    batch_size: Int,
    n_obs: Int,
    start: Int,
    end: Int,
    order: ARIMAOrder,
) raises -> Int:
    """The device half of `_predict_into`, shared with the resident fitted
    state (arima/resident_state.mojo, lane ne1-a-decomp-tsa): `y`, `exog`
    (filter layout) and `xin` (the packed fitted parameters) are already on
    `ctx`, `exog_fut` holds this call's future regressors. Every one of them
    is only read (`predict_x` writes its own differenced copies), so a
    resident copy serves any number of calls with the bytes a per-call
    upload would have staged: the same kernels over the same words."""
    var predict_ld = end - start
    var params = ARIMAParams(ctx, order, batch_size)
    unpack(ctx, params, order, batch_size, xin)
    ctx.synchronize()
    # `pre_diff = true` is cuML's `simple_differencing = True`, the arm this
    # lane carries and the arm the fit optimized in. Predictions before
    # `d + s*D` are undefined under it and come back as the canonical NaN
    # (DEVIATION 676), which is `arima.pyx:672-674`'s warning made into a
    # value.
    var res = predict_x(
        ctx, y, exog, exog_fut, batch_size, n_obs, start, end, order, params, True
    )
    _download_f32(ctx, res.y_p, out_ptr, predict_ld * batch_size)
    _ = res^
    _ = params^
    return predict_ld * batch_size


def arima_predict_ptr_host(
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    exog_address: Int,
    exog_fut_address: Int,
    params_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    batch_size: Int,
    n_obs: Int,
    start: Int,
    end: Int,
    p: Int,
    d: Int,
    q: Int,
    P: Int,
    D: Int,
    Q: Int,
    s: Int,
    k: Int,
    n_exog: Int,
) raises -> Int:
    """`ARIMA.predict(start, end, exog)` with `level = None`
    (`arima.pyx:615-766`). Returns `(end - start) * batch_size`.

    `exog_address` reads the fit's regressors, `(batch_size, n_obs, n_exog)`,
    and `exog_fut_address` their future values, `(batch_size, max(end -
    n_obs, 0), n_exog)` (DEVIATION 996); neither is read when `n_exog == 0`,
    and the second is not read when `end <= n_obs`.

    `end` IS EXCLUDED, which is cuML's convention and is stated in their own
    docstring ("Index where to end the predictions, excluded"). It is NOT
    statsmodels', where `end` is the last index returned. The Python wrapper
    repeats this in three places because it is the one thing on that surface
    a caller can silently get wrong by one.

    `y_ptr` reads `batch_size * n_obs` float32, series contiguous.
    `params_ptr` reads `N * batch_size` float32 in `arima_fit_ptr_host`'s
    packed order, the FITTED, already transformed parameters, so
    `batched_loglike` runs with `trans = false` exactly as
    `batched_arima.cu:175` does.

    `out_ptr` is written with `(end - start) * batch_size` float32, SERIES
    MAJOR: series `b` at step `i` is `[b * (end - start) + i]`. THAT IS A
    TRANSPOSE OF cuML's OUTPUT, whose `y_p` is `(end - start, batch_size)`;
    it matches this lane's own kernel (`in_sample_prediction_kernel` writes
    `d_y_p[bid * ld + i]`) and it matches the input layout, so a caller
    holding `(batch_size, n_obs)` gets `(batch_size, end - start)` back and
    never transposes anything.
    """
    var order = _order(p, d, q, P, D, Q, s, k, n_exog)
    return _predict_into(
        y_ptr, exog_address, exog_fut_address, params_ptr, out_ptr, batch_size,
        n_obs, start, end, order, k, "arima_predict",
    )


def arima_forecast_ptr_host(
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    exog_address: Int,
    exog_fut_address: Int,
    params_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    batch_size: Int,
    n_obs: Int,
    n_steps: Int,
    p: Int,
    d: Int,
    q: Int,
    P: Int,
    D: Int,
    Q: Int,
    s: Int,
    k: Int,
    n_exog: Int,
) raises -> Int:
    """`ARIMA.forecast(nsteps)` (`arima.pyx:770-838`), which in the reference is
    literally `self.predict(self.n_obs, self.n_obs + nsteps, ...)` and is
    that here too. Returns `n_steps * batch_size`.

    `out_ptr` is written with `n_steps * batch_size` float32, series major,
    series `b` at step `i` at `[b * n_steps + i]`. There is no in-sample
    block in it: `start == n_obs`, so `predict`'s in-sample kernel does not
    launch at all and every value comes from the Kalman forecast, undiffed
    by `finalize_forecast` when `d + D > 0`.
    """
    if n_steps < 1:
        raise Error(
            "arima_forecast: n_steps must be >= 1 (n_steps="
            + String(n_steps) + ")"
        )
    var order = _order(p, d, q, P, D, Q, s, k, n_exog)
    return _predict_into(
        y_ptr, exog_address, exog_fut_address, params_ptr, out_ptr, batch_size,
        n_obs, n_obs, n_obs + n_steps, order, k, "arima_forecast",
    )
