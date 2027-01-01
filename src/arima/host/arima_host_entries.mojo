# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed ARIMA host entries behind the Python doors
`bindings/arima_host_predict.mojo` and `bindings/_mojolearn_arima_host.mojo`
(lane thin-trees-metrics, 2026-10-21: moved word for word out of those
shells, so a Python-free caller reaches the same source; no Python here).

`_order`, `_refuse_shape`, `_forecast_into` and `_predict_in_sample_into`
are `bindings/arima_host_predict.mojo`'s, unchanged. `arima_host_fit_into`
is the body `arima_fit_binding` ran with the GIL released.
"""
from std.memory import bitcast

from arima.exog_layout import exog_filter_layout, exog_refuse_constant
from core.hostptr import read_f32
from arima.impl.arima_ic import arima_ic_bits
from arima.impl.css_body import (
    ARIMA_METHOD_MLE, arima_method_check, arima_method_of, arima_starts_given, arima_truncate_of,
)
from arima.trend import trend_host_regressors, trend_host_report, trend_plan, trend_plan_words
from arima.start_params import arima_start_values
from core.arima_trend_word import (
    arima_asks_variance, arima_concentrates, arima_frees_ar, arima_frees_ma, arima_keeps_differences, arima_trend_check,
    arima_trend_count, arima_trend_intercept,
)
from arima.host.arima_oracle import (
    ArimaHostOrder,
    arima_host_fit,
    arima_host_forecast,
    arima_host_predict,
)
from arima.impl.tsa.arima_common import ARIMAOrder, validate_order
from arima.impl.tsa.arima_common import refuse_batch_shape as _refuse_shape


def _order(
    p: Int, d: Int, q: Int, P: Int, D: Int, Q: Int, s: Int, k: Int, n_exog: Int
) raises -> ArimaHostOrder:
    """`arima/estimator.mojo::_order` (`:150-162`): the device's
    `validate_order` on the nine integers, then the host order. `k` is the
    trend's word (core/arima_trend_word.mojo), split as there."""
    arima_trend_check(k, d, D)
    var intercept = arima_trend_intercept(k)
    var regressors = arima_trend_count(k) + n_exog
    validate_order(ARIMAOrder(p, d, q, P, D, Q, s, intercept, regressors))
    return ArimaHostOrder(p, d, q, P, D, Q, s, intercept, regressors, arima_keeps_differences(k) and d + D > 0,
                          variance=arima_asks_variance(k), free_ar=arima_frees_ar(k), free_ma=arima_frees_ma(k),
                          concentrates=arima_concentrates(k) and not arima_asks_variance(k))


def _regressors(
    address: Int, trend: Int, order: ArimaHostOrder, batch_size: Int, n_rows: Int, first: Int, last: Int, name: String,
) raises -> List[Float32]:
    """The filter's regressors from time `first` on for a prediction: the trend's plain powers of time, then the
    caller's at `address`. A model without a trend reads the caller's and nothing else."""
    if arima_trend_count(trend) == 0:
        return exog_filter_layout(address, batch_size, n_rows, order.n_exog, name)
    var plan = trend_plan(trend, order.d, order.D, order.s, last, last, False)
    var n_exog = order.n_exog - len(plan.powers)
    var given = exog_filter_layout(address, batch_size, n_rows, n_exog, name)
    trend_plan_words(plan, given)
    return trend_host_regressors(given, len(plan.powers), batch_size, n_rows, n_exog, first)


def _forecast_into(
    y_address: Int,
    exog_address: Int,
    exog_fut_address: Int,
    params_address: Int,
    op: MutPointer[Float32, MutUntrackedOrigin],
    batch_size: Int,
    n_obs: Int,
    n_steps: Int,
    order: ArimaHostOrder,
    trend: Int = 0,
) raises -> Int:
    """The body both prediction entries share once `start == n_obs`, as
    `_predict_into` is shared on the device. `trend` is the word `order` was
    made of (`_order`)."""
    var N = order.complexity()
    var y = read_f32(y_address, batch_size * n_obs)
    var pr = read_f32(params_address, N * batch_size)
    var last = n_obs + n_steps
    var exog = _regressors(exog_address, trend, order, batch_size, n_obs, 1, last, "exog")
    var fut = _regressors(
        exog_fut_address, trend, order, batch_size, n_steps, n_obs + 1, last, "exog (future values)"
    )
    var fc = arima_host_forecast(y, exog, fut, pr, batch_size, n_obs, n_steps, order)
    if len(fc) != n_steps * batch_size:
        raise Error(
            "arima_forecast: the host oracle returned a forecast of an"
            " unexpected length; nothing written"
        )
    for i in range(n_steps * batch_size):
        op.unsafe_store(i, fc[i])
    return n_steps * batch_size


def _predict_in_sample_into(
    y_address: Int,
    exog_address: Int,
    exog_fut_address: Int,
    params_address: Int,
    op: MutPointer[Float32, MutUntrackedOrigin],
    batch_size: Int,
    n_obs: Int,
    start: Int,
    end: Int,
    order: ArimaHostOrder,
    trend: Int = 0,
) raises -> Int:
    """`start < n_obs`: `arima_host_predict`, the in-sample block and any
    forecast after it, written series major."""
    var N = order.complexity()
    var y = read_f32(y_address, batch_size * n_obs)
    var pr = read_f32(params_address, N * batch_size)
    var ld = end - start
    var num_steps = end - n_obs if end > n_obs else 0
    var exog = _regressors(exog_address, trend, order, batch_size, n_obs, 1, end, "exog")
    var fut = _regressors(
        exog_fut_address, trend, order, batch_size, num_steps, n_obs + 1, end, "exog (future values)"
    )
    var out = arima_host_predict(y, exog, fut, pr, batch_size, n_obs, start, end, order)
    if len(out) != ld * batch_size:
        raise Error(
            "arima_predict: the host oracle returned a prediction of an"
            " unexpected length; nothing written"
        )
    for i in range(ld * batch_size):
        op.unsafe_store(i, out[i])
    return ld * batch_size


def arima_host_fit_into(
    y_address: Int,
    exog_address: Int,
    pp: MutPointer[Float32, MutUntrackedOrigin],
    xp: MutPointer[Float32, MutUntrackedOrigin],
    x0p: MutPointer[Float32, MutUntrackedOrigin],
    sp: MutPointer[Float32, MutUntrackedOrigin],
    fp: MutPointer[Int32, MutUntrackedOrigin],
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
    max_iterations: Int,
    ic_address: Int,
    pen_aic: Float64,
    pen_bic: Float64,
    method_word: Int = ARIMA_METHOD_MLE,
) raises -> Int:
    """`arima_fit_ptr_host` (`arima/estimator.mojo:361-369`), in its order:
    the method code, validate, fit, check the lengths, write the
    params, x, x0, stats and flags, and the AIC/BIC words when
    `ic_address != 0`. Returns `N * batch_size`."""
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
    var y = read_f32(y_address, batch_size * n_obs)
    var exog = exog_filter_layout(exog_address, batch_size, n_obs, n_exog, "exog")
    if n_exog > 0 and arima_trend_intercept(k) != 0:
        exog_refuse_constant(exog, batch_size, n_obs, n_exog)
    var plan = trend_plan(k, d, D, s, n_obs, n_obs, True)
    var terms = len(plan.powers)
    var starts = List[Float32]()
    if arima_starts_given(method_word):
        starts = arima_start_values(Int(x0p), batch_size, order.k, order.n_exog, p, q, P, Q, plan, order.free_ar,
                                    order.free_ma)
    var given = List[Float32]()  # with a trend: the caller's regressors and the trend's words, `exog` the filter's columns
    if terms > 0:
        trend_plan_words(plan, exog)
        given = trend_host_regressors(exog, terms, batch_size, n_obs, n_exog, 1)
        swap(exog, given)
    var r = arima_host_fit(y, exog, batch_size, n_obs, order, max_iterations, starts, method)
    if terms > 0:
        # the fitted terms in the caller's units (arima/trend.mojo), in place, after the likelihood read the fit's
        trend_host_report(r.t_x, given, terms, batch_size, n_obs, order.k, order.n_exog, p, q, P)
    if (
        len(r.t_x) != N * batch_size
        or len(r.x) != N * batch_size
        or len(r.x0) != N * batch_size
        or len(r.loglike) != batch_size
        or len(r.fx) != batch_size
        or len(r.n_iter) != batch_size
        or len(r.retcode) != batch_size
    ):
        raise Error(
            "arima_fit: the host oracle returned arrays of an unexpected"
            " length; nothing written"
        )
    for i in range(N * batch_size):
        pp.unsafe_store(i, r.t_x[i])
        xp.unsafe_store(i, r.x[i])
        x0p.unsafe_store(i, r.x0[i])
    for b in range(batch_size):
        sp.unsafe_store(b, r.loglike[b])
        sp.unsafe_store(batch_size + b, r.fx[b])
        fp.unsafe_store(b, r.n_iter[b])
        fp.unsafe_store(batch_size + b, r.retcode[b])
    # lane cpu3-seq: AIC then BIC, the device kernel's arithmetic
    # (`arima/impl/arima_ic.mojo::arima_ic_bits`) on the host column's
    # log-likelihood (infeasible series already -inf)
    if ic_address != 0:
        var icp = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=ic_address)
        var pa = bitcast[DType.uint64](pen_aic)
        var pb = bitcast[DType.uint64](pen_bic)
        for b in range(batch_size):
            icp.unsafe_store(b, arima_ic_bits(r.loglike[b], pa))
            icp.unsafe_store(batch_size + b, arima_ic_bits(r.loglike[b], pb))
    return N * batch_size
