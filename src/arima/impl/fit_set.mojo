# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHOLE ARIMA FITS AS A SET (lane w1198): several models, each an order over series of its own, fitted beside each other
on the device: AutoARIMA's chosen models (tsa/auto_arima_search.mojo `_fit_models_set`), and the candidates of a grid that
the order search of arima/impl/fast_order_search.mojo does not hold (a `fast` build's 'css' or seasonal one). Before, each
was a fit after the one before it, waiting for its own optimizer.

A round queues one evaluation and one step of every model still running, and one wait every ASYNC_READ_EVERY rounds serves
the whole set (arima/impl/css_order_set.mojo `order_set_run`).

THE BITS are the one-model fit's (arima/impl/batched_fit.mojo `batched_fit_x`): the same differencing, starting point,
per-series optimizer and held evaluation; the likelihood is one more evaluation at the optimum, as the order search reads
it. No model reads a word of another's."""
from max.gpu.host import DeviceBuffer, DeviceContext

from arima.estimator import _DEVCTX_SLOT, _series_on
from arima.impl.batched_arima import series_missing
from arima.impl.batched_kalman import KalmanWorkspace, eval_ws_fits
from arima.impl.css_body import ARIMA_METHOD_CSS, ARIMA_METHOD_CSS_RANKED, ARIMA_METHOD_MLE, css_refuse
from arima.impl.css_order_set import CSS_SET_WORDS, CssEvalWS, order_set_run
from arima.impl.fast_eval_ws import FastEvalWS
from arima.impl.fast_order_search import ORDER_TPB, _enqueue_fit_block, _initial_x_device, _wide_cells, order_ll_kernel
from arima.impl.fast_order_state import ARIMA_ORDER_BATCH, OrderOptimizer
from arima.impl.fit_words import ARIMA_FIT_H, arima_fit_params
from arima.impl.tsa.arima_common import ARIMAOrder, validate_order
from core.lbfgs_words import LBFGSParam
from core.neural_context import process_ctx
from tsa.impl.timeSeries.arima_helpers import prepare_data

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


@fieldwise_init
struct FitSetModel(Copyable, Movable):
    """One model of a set: its order, its series (`rows` x n_obs at `y`: a host address, or a hand-off slot's word, below 0)
    and where its answers go: `ll`, one log-likelihood a series; `fit_f32` and `fit_i32`, the order search's fit block of
    one order (params, x, x0, rows x N each, then fx; n_iter, then retcode), or 0 for both: not asked."""
    var order: ARIMAOrder
    var rows: Int
    var y: Int
    var fit_f32: Int
    var fit_i32: Int
    var ll: Int


def arima_fit_set(models: List[FitSetModel], n_obs: Int, maxiter: Int, method: Int) raises -> Int:
    """Every model fitted by the ARIMA method code `method` (arima/impl/css_body.mojo). The count of models, or 0 when the
    set is not one this takes, and the caller fits one model after another: a series with a missing value, a starting point
    the transform cannot map (that fit says which), a model whose workspace alone is past the held bound."""
    comptime if not ARIMA_ORDER_BATCH:
        return 0
    else:
        var css = method != ARIMA_METHOD_MLE
        var exact = method != ARIMA_METHOD_CSS
        if maxiter < 1:
            return 0
        for i in range(len(models)):  # small-loop(the set's models)
            var o = models[i].order
            validate_order(o)
            var nkf = n_obs - o.n_diff()
            if nkf < 3:
                return 0
            if css:
                css_refuse(nkf, o.p, o.q, o.P, o.Q, o.s, 0, False, False)
            if exact and not eval_ws_fits(models[i].rows * (o.complexity() + 1), _wide_cells(o, nkf)):
                return 0
        var ctx = process_ctx[_DEVCTX_SLOT]()
        var hp = arima_fit_params(maxiter)
        var first = 0
        while first < len(models):  # driver-loop: over the sets that fit the held bound (one, but for very large batches)
            var last = first
            var members = 0
            var cells = CSS_SET_WORDS
            while last < len(models):  # small-loop(the models)
                var o = models[last].order
                var add = models[last].rows * (o.complexity() + 1)
                var widest = max(cells, _wide_cells(o, n_obs - o.n_diff())) if exact else cells
                if last > first and not eval_ws_fits(members + add, widest):
                    break
                members += add
                cells = widest
                last += 1
            if not _fit_part(ctx, models, first, last, n_obs, hp, method):
                return 0
            first = last
        _ = ctx^
        return len(models)


def _fit_part(ctx: DeviceContext, models: List[FitSetModel], first: Int, last: Int, n_obs: Int, hp: LBFGSParam,
              method: Int) raises -> Bool:
    """The models first .. last - 1 together. False: a missing value or a starting point that is not finite."""
    var count = last - first
    var scale = Float32(n_obs - 1)
    var exog = ctx.enqueue_create_buffer[DType.float32](1)
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    var flag_host = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_memset(flag, Int32(0))
    var given = List[DeviceBuffer[DType.float32]]()   # each model's series
    var series = List[DeviceBuffer[DType.float32]]()  # the same, differenced
    var starts = List[DeviceBuffer[DType.float32]]()
    var points = List[DeviceBuffer[DType.float32]]()  # each optimizer's own point, the optimum at the end
    for j in range(count):  # driver-loop: over the set's models
        ref m = models[first + j]
        var o = m.order
        var nkf = n_obs - o.n_diff()
        # the candidates of one grid read one copy of its series
        var again = j > 0 and models[first + j - 1].y == m.y and models[first + j - 1].rows == m.rows
        if again:
            var held = given[j - 1].copy()  # (a handle)
            given.append(held^)
        else:
            given.append(_series_on(ctx, _F32P(unsafe_from_address=m.y), m.rows * n_obs))
            if series_missing(ctx, given[j], m.rows, n_obs):
                return False
        if again and _same_differences(models[first + j - 1].order, o):
            var held = series[j - 1].copy()
            series.append(held^)
        else:
            var differenced = ctx.enqueue_create_buffer[DType.float32](m.rows * nkf)
            if o.need_diff():
                prepare_data(ctx, differenced, given[j], m.rows, n_obs, o.d, o.D, o.s)
            else:
                ctx.enqueue_copy(dst_buf=differenced, src_buf=given[j])
            series.append(differenced^)
        starts.append(_initial_x_device(ctx, given[j], exog, m.rows, n_obs, o, flag))
        var x = ctx.enqueue_create_buffer[DType.float32](m.rows * o.complexity())
        ctx.enqueue_copy(dst_buf=x, src_buf=starts[j])
        points.append(x^)
    ctx.enqueue_copy(dst_ptr=flag_host.unsafe_ptr(), src_buf=flag)
    ctx.synchronize()
    var bad_start = flag_host.unsafe_ptr().unsafe_load(0) != Int32(0)
    _ = flag^
    _ = exog^
    _ = given^
    if bad_start:
        return False
    if method != ARIMA_METHOD_MLE:
        var css_evals = List[CssEvalWS]()
        var css_states = List[OrderOptimizer]()
        for j in range(count):  # small-loop(the set's models)
            ref m = models[first + j]
            var okf = m.order.without_diff()
            var held = CssEvalWS(ctx, series[j], m.rows, n_obs - m.order.n_diff(), okf)
            css_states.append(OrderOptimizer(ctx, held, m.rows, scale, okf, points[j].copy(), hp, ARIMA_FIT_H))
            css_evals.append(held^)
        order_set_run(ctx, css_evals, css_states)
        for j in range(count):  # small-loop(the set's models)
            css_evals[j].settle(ctx, models[first + j].order.without_diff(), points[j])
            if method == ARIMA_METHOD_CSS:
                # (the conditional likelihood of the optimum is the one `settle` evaluated it with)
                _model_home(ctx, models[first + j], css_evals[j].at.ws, css_states[j], starts[j])
        ctx.synchronize()
        _ = css_states^
        _ = css_evals^
        if method == ARIMA_METHOD_CSS:
            _ = points^
            _ = starts^
            _ = series^
            return True
    var evals = List[FastEvalWS]()
    var states = List[OrderOptimizer]()
    var refused = List[DeviceBuffer[DType.int32]]()
    var ranked = method == ARIMA_METHOD_CSS_RANKED
    for j in range(count):  # small-loop(the set's models)
        ref m = models[first + j]
        var okf = m.order.without_diff()
        var held = FastEvalWS(ctx, series[j], m.rows, n_obs - m.order.n_diff(), okf)
        if ranked:  # (the exact likelihood at the conditional optimum, with no second maximization)
            refused.append(ctx.enqueue_create_buffer[DType.int32](m.rows))
        else:
            states.append(OrderOptimizer(ctx, held, m.rows, scale, okf, points[j].copy(), hp, ARIMA_FIT_H))
            refused.append(states[j].bad.copy())
        evals.append(held^)
    if not ranked:
        order_set_run(ctx, evals, states)
    for j in range(count):  # small-loop(the set's models)
        evals[j].loglike_at(ctx, models[first + j].order.without_diff(), ARIMA_FIT_H, points[j], refused[j])
        if ranked:
            _likelihood_home(ctx, models[first + j], evals[j].ws)
        else:
            _model_home(ctx, models[first + j], evals[j].ws, states[j], starts[j])
    ctx.synchronize()
    _ = refused^
    _ = states^
    _ = evals^
    _ = points^
    _ = starts^
    _ = series^
    return True


def _same_differences(a: ARIMAOrder, b: ARIMAOrder) -> Bool:
    return a.d == b.d and a.D == b.D and a.D * a.s == b.D * b.s


def _likelihood_home(ctx: DeviceContext, m: FitSetModel, mut ws: KalmanWorkspace) raises:
    """Each series' log-likelihood of the evaluation in `ws` (member 0, the point itself), -inf where its filter refused, at
    the caller's address. One wait."""
    var ll = ctx.enqueue_create_buffer[DType.float32](m.rows)
    ctx.enqueue_function[order_ll_kernel](
        ll.unsafe_ptr(), ws.loglike.unsafe_ptr(), ws.info_init.unsafe_ptr(), ws.info_loop.unsafe_ptr(), Int32(m.rows),
        Int32(0), grid_dim=((m.rows + ORDER_TPB - 1) // ORDER_TPB, 1, 1), block_dim=(ORDER_TPB, 1, 1),
    )
    ctx.enqueue_copy(dst_ptr=_F32P(unsafe_from_address=m.ll), src_buf=ll)
    ctx.synchronize()
    _ = ll^


def _model_home(ctx: DeviceContext, m: FitSetModel, mut ws: KalmanWorkspace, mut state: OrderOptimizer,
                mut x0: DeviceBuffer[DType.float32]) raises:
    """One model's likelihoods and, where they are asked, its fit block, at the caller's addresses."""
    _likelihood_home(ctx, m, ws)
    if m.fit_f32 != 0:
        _enqueue_fit_block(ctx, state, m.order, m.rows, x0, m.fit_f32, m.fit_i32, 0, 0)
