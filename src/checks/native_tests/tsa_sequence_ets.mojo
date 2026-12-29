# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ETS() (its defaults model AAN, damped: ETS(A, Ad, N), the former DampedETS): the damped forecast flattens and a
batch fit
equals the single-series fits (ported from
python/mojolearn/tests/test_x_sequence_ets.py
`test_damped_flattens_and_batch`).

The original two 80-point series (`np.random.default_rng(0)`, a trend plus
noise and a level plus noise) are NumPy PCG64 draws, stored as raw float32
words in `fixtures/tsa/ets-y.f32` by `tools/tsa_metrics_native_fixtures.py`.
The fit and forecast are the x_sequence glue's ETS operation with the
words `ETS()` sends (`sequence/xseq_forecast_run.mojo`
`forecast_run_ets_words`: error A, trend A, damped, nothing fixed, no
season, period 1; no fixed alpha, beta, phi or gamma), horizon 60:

- the increments of series 0's forecast shrink: d[k] <= d[k - 1] + 1e-4
  for every k >= 1, d = diff(forecast[0]) in float32;
- the batch-of-two forecast equals, value for value, each series fitted
  alone.

`test_against_statsforecast` (lane py2mojo-A, 2026-11-22; ported from
`test_against_statsforecast`): the batch-of-two fit with horizon 8 against
statsforecast AutoETS(model="AAN", damped=True) 8-step means of each series,
stored as binary64 words in `fixtures/tsa_ets_statsforecast/` by
`tools/py2mojo_native_fixtures_b8.py` (statsforecast 2.1.1), to rtol 5e-3
(assert_allclose's default atol 0).
"""
# Oracle row (lane oracle-G6): ETS(A,Ad,N) by its invariants above (the damped forecast flattens; batch equals single).
# oracle-invariant: mojolearn.ETS

from std.math import isnan, nan
from sequence.ets import ETS_NM_SEASON, ets_final_width, ets_scratch, op_ets
from sequence.ets_forms import ets_form
from sequence.ets_paths import ets_path_places, op_ets_path_bounds
from sequence.ets_wide import ets_wide_scratch, op_ets_wide
from sequence.ops import Args
from core.host_predict_threads import host_list_ptr
from checks.native_tests.tsa_metrics_fixture_words import TSA_FIXTURE_DIR
from checks.native_tests.py2mojo_fixture_words import fixture_f64
from core.xseq_entry_table import XS_ETS
from sequence.exec import HostExec
from sequence.xseq_glue import xseq_glue_run
from sequence.xseq_glue_device import xseq_glue_device_run
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, fixture_f32, require
from std.sys.compile import is_defined


comptime ETS_N = 80
comptime ETS_B = 2
comptime ETS_H = 60
#: unit 0 fits both series; unit 1 + i fits series i alone
comptime ETS_UNITS = 1 + ETS_B
#: forecast words: the batch (ETS_B * ETS_H), then one row per single fit
comptime ETS_FORECAST_WORDS = 2 * ETS_B * ETS_H


trait EtsRun:
    @staticmethod
    def run(addresses: List[Int], words: List[Int], floats: List[Float64]) raises -> Int:
        """The glue's XS_ETS operation on this column; returns B * h."""
        ...


def ets_series() raises -> List[Float32]:
    """`_Y()`: series-major `ETS_B x ETS_N` float32."""
    return fixture_f32(TSA_FIXTURE_DIR + "ets-y.f32", ETS_B * ETS_N)


def ets_words(batch: Int) -> List[Int]:
    """batch, n, h, error A, trend A, damped, mask 0, season N, period 1."""
    var words: List[Int] = [batch, ETS_N, ETS_H, 0, 1, 1, 0, 0, 1]
    return words^


def ets_forecast_offset(unit: Int) -> Int:
    return 0 if unit == 0 else (ETS_B + unit - 1) * ETS_H


def ets_unit[R: EtsRun](unit: Int, y_address: Int, forecasts_address: Int) raises:
    """Fit and forecast one unit, writing its forecast into its own words."""
    var batch = ETS_B if unit == 0 else 1
    var series = 0 if unit == 0 else unit - 1
    var info = List[Float32](length=batch * 10, fill=Float32(0))
    var states = List[Float32](length=batch, fill=Float32(0))
    var last = List[Float32](length=batch * 3, fill=Float32(0))  # the final states: level, trend, no season
    var addresses: List[Int] = [y_address + 4 * series * ETS_N, forecasts_address + 4 * ets_forecast_offset(unit),
                                Int(info.unsafe_ptr()), Int(states.unsafe_ptr()), Int(last.unsafe_ptr())]
    var floats: List[Float64] = [0.0, 0.0, 0.0, 0.0]
    require(R.run(addresses, ets_words(batch), floats) == batch * ETS_H, "ETS forecast count, unit " + String(unit))
    _ = info^
    _ = states^
    _ = last^


def _same_value(a: Float32, b: Float32) -> Bool:
    return a == b or (isnan(a) and isnan(b))


def check_forecasts(forecasts: List[Float32]) raises:
    """The original assertions over the three units' forecasts."""
    require(len(forecasts) == ETS_FORECAST_WORDS, "ETS forecast words")
    for k in range(1, ETS_H - 1):  # small-loop(59 increments of one forecast row)
        var step = forecasts[k + 1] - forecasts[k]
        var before = forecasts[k] - forecasts[k - 1]
        require(step <= before + Float32(1e-4),
                "damped ETS forecast increment " + String(k) + " grew: " + String(step) + " > " + String(before))
    for series in range(ETS_B):  # small-loop(two series)
        var alone = ets_forecast_offset(1 + series)
        for i in range(ETS_H):  # small-loop(one forecast row)
            require(_same_value(forecasts[series * ETS_H + i], forecasts[alone + i]),
                    "ETS batch forecast differs from series " + String(series) + " fitted alone at step " + String(i))


# ---- The host column (was tsa_sequence_ets_cpu_suite.mojo) ----
# ETS(A,Ad,N) forecast shape and batch composition on the host column
# (`sequence/xseq_glue.mojo` on `HostExec`, as the host image runs it).
#
# The three fits (the batch, then each series alone) are independent units
# and run across host cores, each with its own executor and its own forecast
# words; the comparisons follow once all three are written.
struct HostEts(EtsRun):
    @staticmethod
    def run(addresses: List[Int], words: List[Int], floats: List[Float64]) raises -> Int:
        var ex = HostExec()
        return xseq_glue_run(ex, XS_ETS, addresses, words, floats)


# ---- The device column (was tsa_sequence_ets_gpu_suite.mojo) ----
# ETS(A,Ad,N) forecast shape and batch composition on the device column
# (`sequence/xseq_glue_device.mojo`: the ETS team where it applies, as the
# device image runs it).
#
# The three fits share the process's one sequence device context, so they
# are submitted in order; each fit's kernels keep their own parallelism
# (one series per block).
struct DeviceEts(EtsRun):
    @staticmethod
    def run(addresses: List[Int], words: List[Int], floats: List[Float64]) raises -> Int:
        return xseq_glue_device_run(XS_ETS, addresses, words, floats)


def _run_gpu() raises:
    comptime if not is_defined["MOJOLEARN_COLUMN_CPU"]():  # discovery instantiates every module function
        var y = ets_series()
        var forecasts = List[Float32](length=ETS_FORECAST_WORDS, fill=Float32(0))
        var y_address = Int(y.unsafe_ptr())
        var f_address = Int(forecasts.unsafe_ptr())
        for unit in range(ETS_UNITS):  # driver-loop: over the three fits on the one device context
            ets_unit[DeviceEts](unit, y_address, f_address)
        check_forecasts(forecasts)
        _ = y^
        print("PASS tsa_sequence_ets_gpu:", ETS_UNITS, "ETS(A,Ad,N) fits")


def _run_cpu() raises:
    var y = ets_series()
    var forecasts = List[Float32](length=ETS_FORECAST_WORDS, fill=Float32(0))
    var y_address = Int(y.unsafe_ptr())
    var f_address = Int(forecasts.unsafe_ptr())
    def unit_fit(unit: Int) raises {imm y_address, imm f_address}:
        ets_unit[HostEts](unit, y_address, f_address)
    check_cases("tsa_sequence_ets", ETS_UNITS, unit_fit)
    check_forecasts(forecasts)
    _ = y^


comptime ETS_SF_H = 8
comptime ETS_SF_DIR = "src/checks/native_tests/fixtures/tsa_ets_statsforecast/"


def ets_statsforecast[R: EtsRun]() raises:
    """`ETS().fit(Y).predict(8)`: both series in one fit, horizon 8, against the stored AutoETS means."""
    var y = ets_series()
    var forecasts = List[Float32](length=ETS_B * ETS_SF_H, fill=Float32(0))
    var info = List[Float32](length=ETS_B * 10, fill=Float32(0))
    var states = List[Float32](length=ETS_B, fill=Float32(0))
    var last = List[Float32](length=ETS_B * 3, fill=Float32(0))
    var addresses: List[Int] = [Int(y.unsafe_ptr()), Int(forecasts.unsafe_ptr()), Int(info.unsafe_ptr()),
                                Int(states.unsafe_ptr()), Int(last.unsafe_ptr())]
    var words: List[Int] = [ETS_B, ETS_N, ETS_SF_H, 0, 1, 1, 0, 0, 1]
    var floats: List[Float64] = [0.0, 0.0, 0.0, 0.0]
    require(R.run(addresses, words, floats) == ETS_B * ETS_SF_H, "ETS forecast count, horizon 8")
    var want = fixture_f64(ETS_SF_DIR + "ets-sf-mean.f64", ETS_B * ETS_SF_H)
    for i in range(ETS_B * ETS_SF_H):  # small-loop(oracle: two 8-step forecasts)
        var got = Float64(forecasts[i])
        require(abs(got - want[i]) <= 5e-3 * abs(want[i]), "ETS series " + String(i // ETS_SF_H) + " step "
                + String(i % ETS_SF_H) + ": " + String(forecasts[i]) + ", statsforecast " + String(want[i]))
    _ = y^
    _ = forecasts^
    _ = info^
    _ = states^
    _ = last^


def test_against_statsforecast() raises:
    comptime if is_defined["MOJOLEARN_COLUMN_CPU"]():
        ets_statsforecast[HostEts]()
    else:
        ets_statsforecast[DeviceEts]()


def test_path_bounds() raises:
    """The bounds of simulated paths (`op_ets_path_bounds`): the values 8, 1, 16, 2, 4 of five paths at one step. Numpy's
    linear quantiles by hand, over 1, 2, 4, 8, 16 at places 4 q from 0: at 80 % q is 0.1 and 0.9, places 0.4 and 3.6, 1 +
    0.4 = 1.4 and 8 + 0.6 * 8 = 12.8; at 50 % places 1 and 3, 2 and 8. Then a path without a value: no bound."""
    var values: List[Float32] = [8.0, 1.0, 16.0, 2.0, 4.0]
    var rows: List[Float32] = [0.0]
    var places = ets_path_places([80.0, 50.0], 5)
    var lo = List[Float32](length=2, fill=Float32(0))
    var hi = List[Float32](length=2, fill=Float32(0))
    var a = Args()
    a.p2 = host_list_ptr(rows)
    a.p3 = host_list_ptr(values)
    a.p6 = host_list_ptr(places)
    a.p7 = host_list_ptr(lo)
    a.p8 = host_list_ptr(hi)
    a.i1 = 1
    a.i3 = 2
    a.i4 = 5
    op_ets_path_bounds(0, a)
    require(abs(lo[0] - Float32(1.4)) < Float32(1e-5) and abs(hi[0] - Float32(12.8)) < Float32(1e-5), "bounds at 80 %")
    require(lo[1] == Float32(2.0) and hi[1] == Float32(8.0), "bounds at 50 %")
    values[2] = nan[DType.float32]()
    op_ets_path_bounds(0, a)
    require(isnan(lo[0]) and isnan(hi[1]), "a path without a value leaves no bound")
    _ = len(values)  # read and written through the pointers above
    _ = len(rows)
    _ = len(places)
    _ = len(lo)
    _ = len(hi)


def _wide_fit(y: List[Float32], n: Int, m: Int, vertices: Int, iterations: Int) raises -> List[Float32]:
    """ETS(A, N, A) of one series by `op_ets_wide`, `vertices` and `iterations` a launch: every word it gives, the
    forecasts of three steps first."""
    var width = ets_final_width(m)
    var rows: List[Float32] = [0.0, Float32(ets_form(0, 0, 1, False))]
    var answer = List[Float32](length=3 + 10 + m + width, fill=Float32(0))
    var scratch = List[Float32](length=ets_wide_scratch(n, m), fill=Float32(0))
    var more: List[Float32] = [1.0]
    var a = Args()
    a.p0 = host_list_ptr(y)
    a.p1 = host_list_ptr(answer)
    a.p2 = a.p1.unsafe_offset(3)
    a.p3 = host_list_ptr(scratch)
    a.p4 = a.p2.unsafe_offset(10)
    a.p5 = a.p4.unsafe_offset(m)
    a.p6 = host_list_ptr(rows)
    a.p7 = host_list_ptr(more)
    a.i0 = n
    a.i1 = 3
    a.i2 = 1
    a.i3 = vertices
    a.i4 = iterations
    a.i7 = m
    a.i8 = ets_wide_scratch(n, m)
    a.i10 = 1
    while more[0] != Float32(0.0):  # (bounded: the vertices and 1000 iterations)
        more[0] = Float32(0.0)
        op_ets_wide(0, a)
        a.i2 = 0
    _ = len(y)  # read and written through the pointers above
    _ = len(rows)
    _ = len(scratch)
    _ = len(more)
    return answer^


def _same_words(a: List[Float32], b: List[Float32], what: String) raises:
    for i in range(len(a)):  # small-loop(one fit's words)
        require(_same_value(a[i], b[i]), what + ": word " + String(i) + " is " + String(b[i]) + " for " + String(a[i]))


def test_long_season_slices() raises:
    """A long season's fit cut into launches (`op_ets_wide`) gives the words of the fit in one: at 59, the first season
    past ETS_NM_SEASON, and at 365, each over the least series a season takes (one value more than it). The iterations of
    the second are cut at every one, its vertices at every seventh; a year's at every 100th. At ETS_NM_SEASON itself the
    fit's words are `op_ets`'s, whose vertices' order is in registers. The values are the squares modulo 7, so the fit
    starts with an error and iterates."""
    var seasons: List[Int] = [ETS_NM_SEASON, 59, 365]
    def one(unit: Int) raises {imm seasons}:
        var m = seasons[unit]
        var n = m + 1
        var y = List[Float32](length=n, fill=Float32(0))
        for i in range(n):  # small-loop(one series)
            y[i] = Float32((i * i) % 7)
        var whole = _wide_fit(y, n, m, m + 6, 1000)
        require(whole[3 + 6] > Float32(1.0), "a long season's fit iterates")
        if m != ETS_NM_SEASON:
            _same_words(whole, _wide_fit(y, n, m, 7 if m == 59 else 100, 1 if m == 59 else 100),
                        "ETS in slices, season " + String(m))
            return
        var width = ets_final_width(m)
        var own = List[Float32](length=3 + 10 + m + width, fill=Float32(0))
        var scratch = List[Float32](length=ets_scratch(n, m), fill=Float32(0))
        var a = Args()
        a.p0 = host_list_ptr(y)
        a.p1 = host_list_ptr(own)
        a.p2 = a.p1.unsafe_offset(3)
        a.p3 = host_list_ptr(scratch)
        a.p4 = a.p2.unsafe_offset(10)
        a.p5 = a.p4.unsafe_offset(m)
        a.i0 = n
        a.i1 = 3
        a.i6 = 1
        a.i7 = m
        a.i8 = ets_scratch(n, m)
        op_ets(0, a)
        _ = len(y)  # read and written through the pointers above
        _ = len(scratch)
        _same_words(own, whole, "ETS of a long season against the short season's fit")
    check_cases("tsa_sequence_ets_long_season", 3, one)
    _ = len(seasons)


def test_fits_then_forecasts() raises:
    comptime if is_defined["MOJOLEARN_COLUMN_CPU"]():
        _run_cpu()
    else:
        _run_gpu()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
