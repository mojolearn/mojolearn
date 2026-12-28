# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ARIMA's time trend on the device (arima/trend.mojo states the model and holds the bodies): the trend's columns
written where a fit's or a forecast's regressors lie, one launch a term, one thread a value, from the time index alone;
the caller's regressors copied after them; and the fitted terms turned back into the caller's units. Launches only:
nothing is uploaded, read back or waited for. A model without a trend reaches none of it."""
from max.gpu.host import DeviceBuffer, DeviceContext

from arima.impl.tsa.arima_common import ARIMAOrder, ARIMAParams
from arima.trend import TrendPlan, TrendWords, trend_cell, trend_report_term
from core.launch_words import launch_tid

comptime TREND_TPB = 128
comptime _FP = MutPointer[Float32, MutAnyOrigin]


@always_inline
def _dp(buf: DeviceBuffer[DType.float32]) -> _FP:
    """A device buffer as a kernel's argument: the one place this file takes a pointer. The caller holds the buffer past
    its own wait."""
    return _FP(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _grid(units: Int) -> Int:
    return (units + TREND_TPB - 1) // TREND_TPB


def trend_column_kernel(
    dst: _FP, batch_in: Int32, rows_in: Int32, columns_in: Int32, column: Int32, first: Int32, power: Int32,
    scale: Float32, centre: Float32,
):
    """Column `column` of every series, `[(b * columns + column) * rows + t]`, from time `first` on."""
    var unit = launch_tid()
    var rows = Int(rows_in)
    if unit >= Int(batch_in) * rows:
        return
    var b = unit // rows
    var t = unit - b * rows
    TrendWords(dst).store((b * Int(columns_in) + Int(column)) * rows + t,
                          trend_cell(Int(first) + t, Int(power), scale, centre))


def trend_given_kernel(dst: _FP, src: _FP, batch_in: Int32, rows_in: Int32, columns_in: Int32, n_exog_in: Int32):
    """The caller's regressors after the trend's columns; a copy."""
    var unit = launch_tid()
    var rows = Int(rows_in)
    var n_exog = Int(n_exog_in)
    var held = n_exog * rows
    if unit >= Int(batch_in) * held:
        return
    var b = unit // held
    var columns = Int(columns_in)
    TrendWords(dst).store((b * columns + columns - n_exog) * rows + unit - b * held, TrendWords(src).load(unit))


def trend_report_kernel(
    mu: _FP, beta: _FP, ar: _FP, sar: _FP, batch_in: Int32, columns: Int32, column: Int32, p: Int32, seasonal_p: Int32,
    scale: Float32, centre: Float32,
):
    var bid = launch_tid()
    if bid >= Int(batch_in):
        return
    trend_report_term(bid, Int(column), Int(columns), TrendWords(mu), TrendWords(beta), TrendWords(ar), TrendWords(sar),
                      Int(p), Int(seasonal_p), scale, centre)


def trend_device_regressors(
    ctx: DeviceContext, plan: TrendPlan, given: DeviceBuffer[DType.float32], batch_size: Int, n_rows: Int, n_exog: Int,
    first: Int,
) raises -> DeviceBuffer[DType.float32]:
    """The filter's regressors, `[(b * columns + i) * n_rows + t]`: the trend's columns, then `given`'s n_exog. `given`
    is read by a queued launch: the caller holds it past its next wait."""
    var terms = len(plan.powers)
    var columns = terms + n_exog
    var made = ctx.enqueue_create_buffer[DType.float32](max(1, batch_size * columns * n_rows))
    if n_rows == 0:
        return made^
    for j in range(terms):  # driver-loop: over the trend's terms
        ctx.enqueue_function[trend_column_kernel](
            _dp(made), Int32(batch_size), Int32(n_rows), Int32(columns), Int32(j), Int32(first), Int32(plan.powers[j]),
            plan.scales[j], plan.centres[j],
            grid_dim=(_grid(batch_size * n_rows), 1, 1), block_dim=(TREND_TPB, 1, 1),
        )
    if n_exog > 0:
        ctx.enqueue_function[trend_given_kernel](
            _dp(made), _dp(given), Int32(batch_size), Int32(n_rows), Int32(columns), Int32(n_exog),
            grid_dim=(_grid(batch_size * n_exog * n_rows), 1, 1), block_dim=(TREND_TPB, 1, 1),
        )
    return made^


def trend_device_report(
    ctx: DeviceContext, plan: TrendPlan, order: ARIMAOrder, batch_size: Int, mut params: ARIMAParams,
) raises:
    """`trend_report_term` over the fitted parameters, a launch a term, in the terms' order."""
    for j in range(len(plan.powers)):  # driver-loop: over the trend's terms
        ctx.enqueue_function[trend_report_kernel](
            _dp(params.mu), _dp(params.beta), _dp(params.ar), _dp(params.sar), Int32(batch_size), Int32(order.n_exog),
            Int32(j), Int32(order.p), Int32(order.P), plan.scales[j], plan.centres[j],
            grid_dim=(_grid(batch_size), 1, 1), block_dim=(TREND_TPB, 1, 1),
        )
