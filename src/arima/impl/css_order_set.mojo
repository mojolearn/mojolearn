# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AUTOARIMA'S CANDIDATES AS A SET (lane w1180c): the orders whose filters the joint launch of
arima/impl/fast_order_search.mojo does not hold, all of them on the device at once, each round's launches of every order
queued together and one wait for the set every ASYNC_READ_EVERY rounds.

    the conditional likelihood     `css_order_optima`: every order of a 'css' or a 'css-ml' search from its starting point
                                   to its conditional optimum, one thread a (point, series) of an order
                                   (arima/impl/css_device.mojo), the series read where they lie, one copy for the grid
    any exact likelihood           `order_set_run` over `FastEvalWS`: the orders whose state is wider than the joint
                                   launch holds (arima/impl/fast_order_search.mojo `_wide_orders`)

THE BITS are the per-order fits': the optimizer is the per-series one (arima/impl/fast_order_state.mojo), whose iterates
are the lock-step solver's and the host column's, and an evaluation is arima/impl/eval_batch.mojo's stacked form: the same
perturbed points, transform, recursion, differences and flushes (`ew_stack_kernel`, `css_body`, `ew_finish_kernel`). An
order that has stopped launches nothing more: its further rounds would move no word."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from arima.impl.batched_arima import LoglikeResult, loglike_work
from arima.impl.batched_kalman import eval_ws_fits
from arima.impl.css_device import css_launch_shared
from arima.impl.fast_eval_ws import EW_TPB, OrderEval, ew_finish_kernel, ew_stack_kernel
from arima.impl.fast_lbfgs_async import ASYNC_READ_EVERY
from arima.impl.fast_order_state import OrderOptimizer
from arima.impl.fit_words import ARIMA_FIT_H
from arima.impl.lbfgs_device import LBFGS_TPB
from arima.impl.timeSeries.arima_helpers import batched_jones_transform
from arima.impl.tsa.arima_common import ARIMAOrder, ARIMAParams, unpack
from core.lbfgs_words import LBFGSParam


def css_sigma2_kernel(x: MutPointer[Float32, MutAnyOrigin], sigma2: MutPointer[Float32, MutAnyOrigin], bs_in: Int32,
                      n_in: Int32):
    """The concentrated innovation variance of each series' optimum into its last word, which the optimizer never moves
    (arima/impl/batched_fit.mojo `_css_sigma2`)."""
    var b = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if b >= Int(bs_in):
        return
    var n = Int(n_in)
    x.unsafe_store(b * n + n - 1, sigma2.unsafe_load(b))


struct CssEvalWS(OrderEval):
    """One order's conditional evaluation over the grid's series: the N + 1 points of every series stacked, their
    transformed parameters and the workspace of their likelihoods (one observation's worth: no filter runs)."""
    var nb: Int
    var n_obs: Int
    var N: Int
    var eb: Int
    var y: DeviceBuffer[DType.float32]     # the differenced series, the grid's (a handle)
    var exog: DeviceBuffer[DType.float32]  # one word: a search has no regressors
    var x_ext: DeviceBuffer[DType.float32]
    var p_ext: ARIMAParams
    var at: LoglikeResult

    def __init__(out self, ctx: DeviceContext, y: DeviceBuffer[DType.float32], nb: Int, n_obs: Int,
                 order: ARIMAOrder) raises:
        var N = order.complexity()
        var eb = (N + 1) * nb
        self.nb = nb
        self.n_obs = n_obs
        self.N = N
        self.eb = eb
        self.y = y.copy()
        self.exog = ctx.enqueue_create_buffer[DType.float32](1)
        self.x_ext = ctx.enqueue_create_buffer[DType.float32](max(1, eb * N))
        self.p_ext = ARIMAParams(ctx, order, eb)
        self.at = loglike_work(ctx, order, eb, 1)

    def points(mut self, ctx: DeviceContext, order: ARIMAOrder, h: Float32,
               mut d_x: DeviceBuffer[DType.float32]) raises:
        """The conditional log-likelihood and the innovation variance at `d_x` (members 0 .. nb - 1) and at its N
        forward-difference points, left in `at`."""
        ctx.enqueue_function[ew_stack_kernel](
            self.x_ext.unsafe_ptr(), d_x.unsafe_ptr(), Int32(self.nb), Int32(self.N), h,
            grid_dim=((self.eb + EW_TPB - 1) // EW_TPB, 1, 1), block_dim=(EW_TPB, 1, 1),
        )
        unpack(ctx, self.p_ext, order, self.eb, self.x_ext)
        batched_jones_transform(ctx, order, self.eb, False, self.p_ext, self.at.t_params)
        css_launch_shared(ctx, self.y, self.exog, self.eb, self.nb, self.n_obs, order, self.at)

    def eval(
        mut self, ctx: DeviceContext, order: ARIMAOrder, h: Float32, scale: Float32, mut d_x: DeviceBuffer[DType.float32],
        mut d_grad: DeviceBuffer[DType.float32], mut d_x_pert: DeviceBuffer[DType.float32],
        mut d_f: DeviceBuffer[DType.float32], mut d_g: DeviceBuffer[DType.float32], mut d_bad: DeviceBuffer[DType.int32],
    ) raises:
        self.points(ctx, order, h, d_x)
        ctx.enqueue_function[ew_finish_kernel](
            d_f.unsafe_ptr(), d_g.unsafe_ptr(), d_grad.unsafe_ptr(), d_x_pert.unsafe_ptr(), d_x.unsafe_ptr(),
            self.at.ws.loglike.unsafe_ptr(), self.at.ws.info_init.unsafe_ptr(), self.at.ws.info_loop.unsafe_ptr(),
            d_bad.unsafe_ptr(), Int32(self.nb), Int32(self.N), h, scale,
            grid_dim=((self.nb + LBFGS_TPB - 1) // LBFGS_TPB, 1, 1), block_dim=(LBFGS_TPB, 1, 1),
        )

    def settle(mut self, ctx: DeviceContext, order: ARIMAOrder, mut d_x: DeviceBuffer[DType.float32]) raises:
        """The innovation variance of the optimum `d_x` into its last word."""
        self.points(ctx, order, ARIMA_FIT_H, d_x)
        ctx.enqueue_function[css_sigma2_kernel](
            d_x.unsafe_ptr(), self.at.t_params.sigma2.unsafe_ptr(), Int32(self.nb), Int32(self.N),
            grid_dim=((self.nb + LBFGS_TPB - 1) // LBFGS_TPB, 1, 1), block_dim=(LBFGS_TPB, 1, 1),
        )


def order_set_run[W: OrderEval](ctx: DeviceContext, mut evals: List[W], mut states: List[OrderOptimizer]) raises:
    """Every order's optimizer to its end: a round is one evaluation and one step of every order still running, queued
    together; the orders' flags come home at one wait every ASYNC_READ_EVERY rounds."""
    var live = List[Int]()
    var rounds = 0
    while True:  # driver-loop: over the optimizers' rounds (one flag word an order every few rounds)
        if rounds % ASYNC_READ_EVERY == 0:
            for j in range(len(states)):  # small-loop(the set's orders)
                states[j].enqueue_poll(ctx)
            ctx.synchronize()
            live = List[Int]()
            for j in range(len(states)):  # small-loop(the set's orders)
                if states[j].running():
                    live.append(j)
            if len(live) == 0:
                return
        for i in range(len(live)):  # small-loop(the set's orders still running)
            var j = live[i]
            if states[j].rounds < states[j].max_rounds:
                states[j].evaluate(ctx, evals[j])
                states[j].advance(ctx)
        rounds += 1


#: The words of one member that a conditional evaluation and its optimizer hold beside the series, for a set's bound: the
#: optimizer's vectors (about eleven, and two histories of ten) over the N + 1 members of a series, and the member's own
#: point, parameters and likelihood. A bound, not a count: it only decides how many orders run together
comptime CSS_SET_WORDS = 48


def css_order_optima(
    ctx: DeviceContext, y: DeviceBuffer[DType.float32], bs: Int, n_obs: Int, scale: Float32, orders: List[ARIMAOrder],
    mut xs: List[DeviceBuffer[DType.float32]], param: LBFGSParam,
) raises:
    """Each order's packed points `xs[i]` (bs x N, in the unconstrained coordinates) taken in place from its starting
    point to its conditional optimum, the innovation variance in its last word. `y`: the differenced series, `orders`
    without their differences. The orders run together, in sets that fit the held-workspace bound (`eval_ws_fits`)."""
    var first = 0
    while first < len(orders):  # driver-loop: over the sets of orders (one, but for a very large batch)
        var last = first
        var members = 0
        while last < len(orders):  # small-loop(orders: a few dozen)
            var add = bs * (orders[last].complexity() + 1)
            if last > first and not eval_ws_fits(members + add, CSS_SET_WORDS):
                break
            members += add
            last += 1
        var evals = List[CssEvalWS]()
        var states = List[OrderOptimizer]()
        for i in range(first, last):  # small-loop(the set's orders)
            var held = CssEvalWS(ctx, y, bs, n_obs, orders[i])
            states.append(OrderOptimizer(ctx, held, bs, scale, orders[i], xs[i].copy(), param, ARIMA_FIT_H))
            evals.append(held^)
        order_set_run(ctx, evals, states)
        for i in range(first, last):  # small-loop(the set's orders)
            evals[i - first].settle(ctx, orders[i], xs[i])
        ctx.synchronize()
        _ = states^
        _ = evals^
        first = last
