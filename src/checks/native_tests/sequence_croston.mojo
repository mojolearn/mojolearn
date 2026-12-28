# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Croston classic and SBA against a float64 restatement of statsforecast's
`_croston_classic` / `_croston_sba` (ported from
python/mojolearn/tests/test_x_sequence_croston.py `test_classic_and_sba`).

Four intermittent series of 60 (about 30 percent non-zero demand of 1..8,
hashed; the original drew them from NumPy, and its reference never depended
on the stream), the last one all zeros. Each series' mean from
`sequence/ops_impl.mojo::croston_impl` and its two-step flat forecast from
`croston_forecast_impl` must equal d / itv (classic) or 0.95 d / itv (SBA)
within rtol 1e-5, where d and itv are simple exponential smoothing (alpha
0.1) of the non-zero demands and of their intervals; the all-zero series
forecasts its last value. One fixture per variant.

Three fixtures more, one per variant, judge the fitted values and their
bounds (`sequence/forecast_interval_impl.mojo::croston_fitted_impl`) of
y = 0, 3, 0, 6 by hand, NaN words included (an oracle row states none):
statsforecast's fitted values are NaN, then 0 (no demand yet: the observation
before), then 3 / 2 twice (SBA: 0.95 of it).
"""
# Oracle rows (lane oracle-G6): CrostonClassic and CrostonSBA by the float64 restatement of statsforecast's estimators above.
# oracle-invariant: mojolearn.CrostonClassic
# oracle-invariant: mojolearn.CrostonSBA

from sequence.exec import Exec, HostExec
from std.math import sqrt
from std.memory import bitcast
from sequence.forecast_interval_impl import croston_fitted_impl
from sequence.forecast_levels import FL_FITTED, FL_FITTED_HI, FL_FITTED_LO, FL_LO, FL_MEAN, ForecastIntervals
from sequence.ops_impl import croston_impl, croston_forecast_impl
from core.host_parallel import host_parallelize
from checks.native_tests.sequence_port_common import allclose, u01
from sequence.exec_device import DeviceExec
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, check_cases_serial, require


comptime CROSTON_FIXTURES = 5  # the two forecasts, then the three variants' fitted values
comptime CR_B = 4
comptime CR_N = 60
comptime CR_H = 2
comptime CR_SALT = 0x5EC0C1


def croston_series() -> List[Float32]:
    var y = List[Float32](length=CR_B * CR_N, fill=0.0)
    var yp = y.unsafe_ptr()
    def cell(i: Int) {imm yp}:
        if i // CR_N != CR_B - 1 and u01(CR_SALT, i, 0) < 0.3:
            yp.unsafe_store(i, Float32(1 + Int(u01(CR_SALT, i, 1) * 8.0)))
    host_parallelize(cell, CR_B * CR_N)
    return y^


def ses(x: List[Float64], a: Float64) -> Float64:
    """The original `_ses`: f = x[0], then a v + (1 - a) f over x[:-1]."""
    var f = x[0]
    for k in range(len(x) - 1):  # a recursion: serial by nature
        f = a * x[k] + (1.0 - a) * f
    return a * x[len(x) - 1] + (1.0 - a) * f if len(x) > 1 else x[0]


def run_croston_fixture[E: Exec](mut ex: E, unit: Int) raises:
    var variant = 0 if unit == 0 else 2
    var factor = 1.0 if unit == 0 else 0.95
    var name = String("classic") if unit == 0 else String("SBA")
    var y = croston_series()
    var mean = List[Float32](length=CR_B, fill=-1.0)
    var forecast = List[Float32](length=CR_B * CR_H, fill=-1.0)
    require(croston_impl(ex, [Int(y.unsafe_ptr()), Int(mean.unsafe_ptr())], [CR_B, CR_N, variant]) == CR_B,
            name + ": Croston result count")
    require(croston_forecast_impl(ex, [Int(mean.unsafe_ptr()), Int(forecast.unsafe_ptr())], [CR_B, CR_H])
            == CR_B * CR_H, name + ": Croston forecast count")
    # 0 pass, 1 all-zero series not flat at its last value, 2 fewer than two
    # demands (a vacuous fixture), 3 forecast off the reference
    var failures = List[Int](length=CR_B, fill=0)
    var fp = failures.unsafe_ptr()
    var yp = y.unsafe_ptr()
    var op = forecast.unsafe_ptr()
    def series(i: Int) {imm fp, imm yp, imm op, imm factor}:
        var demands = List[Float64]()
        var intervals = List[Float64]()
        var previous = 0
        for t in range(CR_N):  # one series' demand times, in order
            var v = Float64(yp[i * CR_N + t])
            if v != 0.0:
                demands.append(v)
                intervals.append(Float64(t + 1 - previous))
                previous = t + 1
        if len(demands) == 0:
            if op[i * CR_H] != yp[i * CR_N + CR_N - 1] or op[i * CR_H + 1] != yp[i * CR_N + CR_N - 1]:
                fp.unsafe_store(i, 1)
            return
        if len(demands) < 2:
            fp.unsafe_store(i, 2)
            return
        var want = factor * ses(demands, 0.1) / ses(intervals, 0.1)
        for j in range(CR_H):
            if not allclose(Float64(op[i * CR_H + j]), want, 1e-5, 0.0):
                fp.unsafe_store(i, 3)
    host_parallelize(series, CR_B)
    for i in range(CR_B):
        require(failures[i] != 1, name + ": the all-zero series does not forecast its last value")
        require(failures[i] != 2, name + ": fixture series " + String(i) + " has fewer than two demands")
        require(failures[i] != 3, name + ": series " + String(i) + " forecast is not factor * d / itv (rtol 1e-5)")
    _ = y^
    _ = mean^
    _ = forecast^


def run_croston_fitted[E: Exec](mut ex: E, variant: Int) raises:
    """The fitted values of y = 0, 3, 0, 6 and their bounds at one standard deviation (z = 1). The residuals after the
    first are y less the fitted value, their sum of squares over the four observations sigma^2."""
    var name = String("Croston fitted values, variant ") + String(variant) + ": "
    # the inputs in the holder's own lists: y in the point forecasts' (four steps), z in the first lower bound
    var held = ForecastIntervals(1, 4, 4, 1, True)
    held.values[FL_MEAN] = [Float32(0.0), Float32(3.0), Float32(0.0), Float32(6.0)]
    held.values[FL_LO][0] = Float32(1.0)
    require(croston_fitted_impl(ex, [held.address(FL_MEAN), held.address(FL_LO), held.address(FL_FITTED),
                                     held.address(FL_FITTED_LO), held.address(FL_FITTED_HI)], [1, 4, variant, 1]) == 1,
            name + "result count")
    var level = 1.425 if variant == 2 else 1.5
    var want: List[Float64] = [0.0, 0.0, level, level]
    var y: List[Float64] = [0.0, 3.0, 0.0, 6.0]
    var squares = 0.0
    for i in range(1, 4):  # small-loop(the three residuals)
        squares += (y[i] - want[i]) * (y[i] - want[i])
    var sigma = sqrt(squares / 4.0)
    for k in range(FL_FITTED, FL_FITTED_HI + 1):  # small-loop(the fitted values, their two bounds)
        var shift = 0.0 if k == FL_FITTED else (-sigma if k == FL_FITTED_LO else sigma)
        require(bitcast[DType.uint32](held.values[k][0]) == UInt32(0x7FC00000), name + "the first is not the one NaN word")
        for i in range(1, 4):  # small-loop(the three others)
            require(allclose(Float64(held.values[k][i]), want[i] + shift, 0.0, 1e-5), name + "entry " + String(i)
                    + " of result " + String(k) + " is " + String(held.values[k][i]))


def run_croston_unit[E: Exec](mut ex: E, unit: Int) raises:
    if unit < 2:
        run_croston_fixture(ex, unit)
    else:
        run_croston_fitted(ex, unit - 2)


def _host_fixture(unit: Int) raises:
    var ex = HostExec()
    run_croston_unit(ex, unit)


# Croston classic and SBA against the float64 SES restatement. The host column: the independent fixtures across host
# cores, each on its own HostExec. The device column: the fixtures run in order on one DeviceExec: they share the one
# device and its queue, and each fixture's kernels already spread its work across the device.
def test_croston() raises:
    comptime if CPU_COLUMN_BUILD:
        check_cases("croston", CROSTON_FIXTURES, _host_fixture)
    else:
        var ex = DeviceExec()
        def device_fixture(unit: Int) raises {mut ex}:
            run_croston_unit(ex, unit)
        check_cases_serial("croston", CROSTON_FIXTURES, device_fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
