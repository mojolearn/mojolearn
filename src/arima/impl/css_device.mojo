# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The conditional sum of squares on the device (lane w777): arima/impl/css_body.mojo, one thread a series, the series
(and the points of a stacked evaluation) the parallel axis. The two entries are the counterparts of
arima/impl/batched_arima.mojo `loglike_ws_packed` and of `_loglike_at`'s filter pass: they leave the log-likelihood in
the workspace's `loglike`, the two refusal words 0 (no filter runs, so nothing refuses) and the concentrated innovation
variance in the transformed parameters' `sigma2`. Launches only: nothing is read back and nothing waits."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from arima.impl.batched_arima import LoglikeResult
from arima.impl.css_body import CSS_RING, CSS_RING_WIDE, css_body, css_takes_wide_ring
from arima.impl.timeSeries.arima_helpers import batched_jones_transform
from arima.impl.tsa.arima_common import ARIMAOrder, ARIMAParams, unpack

comptime _FP = MutPointer[Float32, MutAnyOrigin]
comptime _IP = MutPointer[Int32, MutAnyOrigin]
comptime CSS_TPB = 128


def css_loglike_kernel[RING: Int, SHARED: Bool](
    y: _FP, exog: _FP, mu: _FP, beta: _FP, ar: _FP, ma: _FP, sar: _FP, sma: _FP, sigma2: _FP, loglike: _FP,
    info0: _IP, info1: _IP, batch_in: Int32, n_in: Int32, p: Int32, q: Int32, P: Int32, Q: Int32, s: Int32, k: Int32,
    n_exog: Int32, truncate: Int32, series: Int32,
):
    """SHARED (a search's stacked points; lane w1180c): the data holds `series` series, and member `bid` reads
    series `bid % series`; else each member has a series of its own."""
    var bid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if bid >= Int(batch_in):
        return
    var row = bid
    comptime if SHARED:
        row = bid % Int(series)
    var r = css_body[RING](bid, row, y, exog, mu, beta, ar, ma, sar, sma, Int(n_in), Int(p), Int(q), Int(P), Int(Q), Int(s),
                           Int(k), Int(n_exog), Int(truncate))
    loglike.unsafe_store(bid, r[0])
    sigma2.unsafe_store(bid, r[1])
    info0.unsafe_store(bid, Int32(0))
    info1.unsafe_store(bid, Int32(0))


def css_launch(
    ctx: DeviceContext, mut d_y: DeviceBuffer[DType.float32], mut d_exog: DeviceBuffer[DType.float32],
    batch_size: Int, n_obs: Int, order: ARIMAOrder, mut r: LoglikeResult,
) raises:
    """The conditional log-likelihood of the transformed parameters `r.t_params`, whose sigma2 it writes."""
    if css_takes_wide_ring(order.p, order.q, order.P, order.Q, order.s):
        _css_launch[CSS_RING_WIDE, False](ctx, d_y, d_exog, batch_size, n_obs, order, r, batch_size)
    else:
        _css_launch[CSS_RING, False](ctx, d_y, d_exog, batch_size, n_obs, order, r, batch_size)


def css_launch_shared(
    ctx: DeviceContext, mut d_y: DeviceBuffer[DType.float32], mut d_exog: DeviceBuffer[DType.float32],
    members: Int, series: Int, n_obs: Int, order: ARIMAOrder, mut r: LoglikeResult,
) raises:
    """`css_launch` of `members` parameter vectors over `series` series, member m's data series m % series: a search's
    stacked points read one copy of the data (lane w1180c). No regressors."""
    if css_takes_wide_ring(order.p, order.q, order.P, order.Q, order.s):
        _css_launch[CSS_RING_WIDE, True](ctx, d_y, d_exog, members, n_obs, order, r, series)
    else:
        _css_launch[CSS_RING, True](ctx, d_y, d_exog, members, n_obs, order, r, series)


def _css_launch[RING: Int, SHARED: Bool](
    ctx: DeviceContext, mut d_y: DeviceBuffer[DType.float32], mut d_exog: DeviceBuffer[DType.float32],
    batch_size: Int, n_obs: Int, order: ARIMAOrder, mut r: LoglikeResult, series: Int,
) raises:
    ref t = r.t_params
    ctx.enqueue_function[css_loglike_kernel[RING, SHARED]](
        d_y.unsafe_ptr(), d_exog.unsafe_ptr(), t.mu.unsafe_ptr(), t.beta.unsafe_ptr(), t.ar.unsafe_ptr(),
        t.ma.unsafe_ptr(), t.sar.unsafe_ptr(), t.sma.unsafe_ptr(), t.sigma2.unsafe_ptr(), r.ws.loglike.unsafe_ptr(),
        r.ws.info_init.unsafe_ptr(), r.ws.info_loop.unsafe_ptr(), Int32(batch_size), Int32(n_obs), Int32(order.p),
        Int32(order.q), Int32(order.P), Int32(order.Q), Int32(order.s), Int32(order.k), Int32(order.n_exog),
        Int32(order.truncate), Int32(series),
        grid_dim=((batch_size + CSS_TPB - 1) // CSS_TPB, 1, 1), block_dim=(CSS_TPB, 1, 1),
    )


def css_ws_packed(
    ctx: DeviceContext, mut d_y: DeviceBuffer[DType.float32], mut d_exog: DeviceBuffer[DType.float32],
    batch_size: Int, n_obs: Int, order: ARIMAOrder, mut d_params: DeviceBuffer[DType.float32],
    mut params: ARIMAParams, mut r: LoglikeResult,
) raises:
    """`loglike_ws_packed` under the conditional objective: the packed unconstrained point unpacked into `params`, the
    forward Jones transform into `r.t_params`, the recursion."""
    unpack(ctx, params, order, batch_size, d_params)
    batched_jones_transform(ctx, order, batch_size, False, params, r.t_params)
    css_launch(ctx, d_y, d_exog, batch_size, n_obs, order, r)
