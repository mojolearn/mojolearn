# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ARIMA's time trend on the device (arima/trend.mojo states the model and holds the bodies): every regressor of a fit
or a forecast, the trend's columns and the caller's after them, written by ONE launch, one thread a value; and the
fitted terms turned back into the caller's units by one more. Launches only: nothing is uploaded, read back or waited
for here (the terms' few words travel behind the caller's regressors, `trend_plan_words`, in the upload the call makes
anyway). A model without a trend reaches none of it."""
from max.gpu.host import DeviceBuffer, DeviceContext

from arima.impl.tsa.arima_common import ARIMAOrder
from arima.trend import TrendWords, trend_cell, trend_held, trend_report_series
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


def trend_regressors_kernel(
    dst: _FP, given: _FP, batch_in: Int32, rows_in: Int32, terms_in: Int32, n_exog_in: Int32, first: Int32,
):
    """One value of `[(b * columns + i) * rows + t]`, columns = terms + n_exog: the trend's term i at time first + t,
    or a copy of the caller's regressor i - terms."""
    var unit = launch_tid()
    var batch = Int(batch_in)
    var rows = Int(rows_in)
    var terms = Int(terms_in)
    var n_exog = Int(n_exog_in)
    var block = (terms + n_exog) * rows
    if unit >= batch * block:
        return
    var b = unit // block
    var i = (unit - b * block) // rows
    var t = unit - b * block - i * rows
    var words = TrendWords(given)
    var value: Float32
    if i < terms:
        var held = trend_held(batch, rows, n_exog) + i
        value = trend_cell(Int(first) + Int(words.load(held + 3 * terms)) + t, Int(words.load(held)),
                           words.load(held + terms), words.load(held + 2 * terms))
    else:
        value = words.load((b * n_exog + i - terms) * rows + t)
    TrendWords(dst).store(unit, value)


def trend_report_kernel(
    packed: _FP, given: _FP, batch_in: Int32, held: Int32, terms: Int32, width: Int32, k: Int32, n_exog: Int32,
    p: Int32, q: Int32, seasonal_p: Int32,
):
    """`trend_report_series`, a thread a series."""
    var bid = launch_tid()
    if bid >= Int(batch_in):
        return
    trend_report_series(TrendWords(packed), bid * Int(width), TrendWords(given), Int(held), Int(terms), Int(k),
                        Int(n_exog), Int(p), Int(q), Int(seasonal_p))


def trend_device_regressors(
    ctx: DeviceContext, given: DeviceBuffer[DType.float32], terms: Int, batch_size: Int, n_rows: Int, n_exog: Int,
    first: Int,
) raises -> DeviceBuffer[DType.float32]:
    """The filter's regressors, `[(b * columns + i) * n_rows + t]`: the trend's `terms` columns from time `first` on,
    then the caller's n_exog. `given` holds the caller's and the terms' words (`trend_plan_words`) and is read by the
    queued launch: the caller holds it past its next wait."""
    var units = batch_size * (terms + n_exog) * n_rows
    var made = ctx.enqueue_create_buffer[DType.float32](max(1, units))
    if units > 0:
        ctx.enqueue_function[trend_regressors_kernel](
            _dp(made), _dp(given), Int32(batch_size), Int32(n_rows), Int32(terms), Int32(n_exog), Int32(first),
            grid_dim=(_grid(units), 1, 1), block_dim=(TREND_TPB, 1, 1),
        )
    return made^


def trend_device_report(
    ctx: DeviceContext, packed: DeviceBuffer[DType.float32], given: DeviceBuffer[DType.float32], terms: Int,
    order: ARIMAOrder, batch_size: Int, n_obs: Int,
) raises:
    """`trend_report_series` over the packed parameters of every series, in place. `given` is the fit's own (the terms'
    words of the coordinates the fit ran in)."""
    ctx.enqueue_function[trend_report_kernel](
        _dp(packed), _dp(given), Int32(batch_size), Int32(trend_held(batch_size, n_obs, order.n_exog - terms)),
        Int32(terms), Int32(order.complexity()), Int32(order.k), Int32(order.n_exog), Int32(order.p), Int32(order.q),
        Int32(order.P),
        grid_dim=(_grid(batch_size), 1, 1), block_dim=(TREND_TPB, 1, 1),
    )
