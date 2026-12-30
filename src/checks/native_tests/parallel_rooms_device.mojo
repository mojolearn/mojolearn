# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TWO STRETCHES OF THE ROOM RULE GIVE THE WORDS OF ONE (lane w1142): a driver over several devices joins on the first of them
in rooms of at most `room_cells` words (parallel/parallel_shard_native_run.mojo), 2^27 of them, so that no small test ever took
a second room. Each case runs an estimator with `devices` twice, under the bound of the library and under one so low that the
same few rows take several rooms, and requires the same values bit for bit, and the values worked by hand.

  case 0: NearestNeighbors.kneighbors over reference blocks of two rows. THE ROWS, one feature: the ids 0, 1, 2 at 6, 8, 10
          and 3, 4, 5 at 0, 2, 4. From 5 the first three are 0, 5, 1 at 1, 1, 3; from 2: 4, 3, 5 at 0, 2, 2; from 9: 1, 2, 0
          at 1, 1, 3. Three blocks of three candidates: 9 cells are one query a room, so three rooms.
  case 1: KNeighborsRegressor.predict over the same blocks, y = 0 .. 50 by tens, two neighbors: 25, 35 and 15 (the ids 0 and
          5, 4 and 3, 1 and 2). Three blocks of two candidates: 6 cells are one query a room.
  case 2: IVFIndex.search, the same rows in two lists, both probed, over two parts: the squared distances 1, 1; 0, 4; 1, 1 of
          the ids 0, 5; 4, 3; 1, 2. Two parts of two candidates: 4 cells are one query a room.
  case 3: StandardScaler.fit over single columns: (1, 3, 1, 3), (10, 14, 14, 10), (0, 8, 0, 8) have the means 2, 12, 4 and the
          deviations 1, 2, 4, so (3, 16, 0) becomes 1, 2, -1. Three columns: 6 cells are two rows a room, so two rooms.
  case 4: MinMaxScaler.fit over single columns of the same matrix: (3, 16, 0) becomes 1, 1.5, 0.
  case 5: ExponentialSmoothing of four series over ranges of one: predict and forecast, every series and the third alone. The
          answers and the fitted sums of squares are those of the same estimator without `devices`, which has no rooms. Four
          series: 8 cells are two time steps a room, in the join of the fit's components too.
  case 6: a loaded model has its components in host memory alone: the same estimator saved and loaded, then predict: its
          components are cut in rooms of two rows.

THE DEVICES: two logical ranks on one GPU (core/device_plan.mojo THE MULTI-DRIVER CHECK'S LOGICAL RANKS), or the ids of
MOJOLEARN_ROOMS_DEVICES, a comma list: "0,1" takes the copies between two GPUs. The bound is one word of the process, so the
cases run in order.
Fault arms: tools/identity_lanes/native_faults.checks, the rows of this driver.
"""
from std.os import getenv
from std.testing import TestSuite
from checks.native_tests.parity_b_common import (
    Kw, f64s, pb_attr, pb_call, pb_call_kw, pb_fit, pb_free, pb_load, pb_new, pb_save, pb_set_params,
)
from checks.native_tests.testsuite_cases import check_cases_serial, require
from core.device_plan import device_plan_logical_set
from parallel.parallel_shard_native_run import room_cells_set


def _listed() raises -> List[Float64]:
    """MOJOLEARN_ROOMS_DEVICES's ids; none: two ranks on the device 0."""
    var text = String(getenv("MOJOLEARN_ROOMS_DEVICES", ""))
    if text == "":
        return [0.0, 0.0]
    var ids = List[Float64]()
    for part in text.split(","):  # driver-loop: over the listed device ids
        ids.append(Float64(Int(atol(String(part)))))
    return ids^


def _rows() -> List[Float32]:
    return [6.0, 8.0, 10.0, 0.0, 2.0, 4.0]


def _neighbors(regress: Bool) raises -> List[Float64]:
    var kw = Kw()
    kw.put_int("n_neighbors", 2 if regress else 3)
    kw.put_text("algorithm", "brute")
    kw.put_numbers("devices", _listed())
    kw.put_int("reference_rows_per_shard", 2)
    kw.put_int("rows_per_shard", 1)
    var y = List[Float32]()
    if regress:
        y = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
    var name = String("KNeighborsRegressor") if regress else String("NearestNeighbors")
    var method = String("predict") if regress else String("kneighbors")
    var made = pb_new(name, kw)
    var queries: List[Float32] = [5.0, 2.0, 9.0]
    var found = List[Float64]()
    try:
        pb_fit(made, _rows(), 6, 1, y)
        var got = pb_call(made, method, queries, 3, 1)
        for i in range(len(got)):  # small-loop(the distances, the rows)
            found.extend(f64s(got[i]))
    finally:
        pb_free(made)
    return found^


def _ivf() raises -> List[Float64]:
    var kw = Kw()
    kw.put_int("n_lists", 2)
    kw.put_int("n_probes", 2)
    kw.put_int("n_neighbors", 2)
    kw.put_numbers("devices", _listed())
    var made = pb_new("IVFIndex", kw)
    var queries: List[Float32] = [5.0, 2.0, 9.0]
    var none = List[Float32]()
    var found = List[Float64]()
    try:
        pb_fit(made, _rows(), 6, 1, none)
        var got = pb_call(made, "search", queries, 3, 1)
        for i in range(len(got)):  # small-loop(the distances, the rows)
            found.extend(f64s(got[i]))
    finally:
        pb_free(made)
    return found^


def _scaler(name: String) raises -> List[Float64]:
    var kw = Kw()
    kw.put_numbers("devices", _listed())
    kw.put_int("columns_per_shard", 1)
    var made = pb_new(name, kw)
    var x: List[Float32] = [1.0, 10.0, 0.0, 3.0, 14.0, 8.0, 1.0, 14.0, 0.0, 3.0, 10.0, 8.0]
    var asked: List[Float32] = [3.0, 16.0, 0.0]
    var none = List[Float32]()
    var found = List[Float64]()
    try:
        pb_fit(made, x, 4, 3, none)
        var got = pb_call(made, "transform", asked, 1, 3)
        found.extend(f64s(got[0]))
    finally:
        pb_free(made)
    return found^


def _asked(made: Int) raises -> List[Float64]:
    """predict(2, 14) and forecast(5) of every series, then of the third alone, one after the other."""
    var none = List[Float32]()
    var found = List[Float64]()
    for one in range(2):  # small-loop(every series, one series)
        var past = Kw()
        past.put_int("start", 2)
        past.put_int("end", 14)
        var ahead = Kw()
        ahead.put_int("h", 5)
        if one == 1:
            past.put_int("index", 2)
            ahead.put_int("index", 2)
        var fitted = pb_call_kw(made, "predict", none, 0, 0, past)
        found.extend(f64s(fitted[0]))
        var forecast = pb_call_kw(made, "forecast", none, 0, 0, ahead)
        found.extend(f64s(forecast[0]))
    return found^


def _smoothing(split: Bool, loaded: Bool) raises -> List[Float64]:
    var kw = Kw()
    kw.put_array("endog", [3.0, 5.0, 4.0, 6.0, 5.0, 7.0, 6.0, 8.0, 7.0, 9.0, 8.0, 10.0,
                           2.0, 4.0, 6.0, 4.0, 2.0, 4.0, 6.0, 4.0, 2.0, 4.0, 6.0, 4.0,
                           1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0,
                           9.0, 8.0, 9.0, 7.0, 9.0, 8.0, 9.0, 7.0, 9.0, 8.0, 9.0, 7.0], 12)
    kw.put_int("ts_num", 4)
    kw.put_int("seasonal_periods", 4)
    if split:
        kw.put_numbers("devices", _listed())
        kw.put_int("series_per_shard", 1)
    var made = pb_new("ExponentialSmoothing", kw)
    var none = List[Float32]()
    var found = List[Float64]()
    try:
        pb_fit(made, none, 0, 0, none)
        if loaded:
            var again = pb_load(pb_save(made))
            try:
                if split:
                    var over = Kw()  # (named again: whatever a model file keeps of them, the loaded model is split)
                    over.put_numbers("devices", _listed())
                    over.put_int("series_per_shard", 1)
                    pb_set_params(again, over)
                found = _asked(again)
            finally:
                pb_free(again)
        else:
            found = _asked(made)
            found.extend(pb_attr(made, "sse_"))
    finally:
        pb_free(made)
    return found^


def _answer(unit: Int) raises -> List[Float64]:
    if unit < 2:
        return _neighbors(unit == 1)
    if unit == 2:
        return _ivf()
    if unit < 5:
        return _scaler(String("StandardScaler") if unit == 3 else String("MinMaxScaler"))
    return _smoothing(True, unit == 6)


def _same(got: List[Float64], want: List[Float64], what: String) raises:
    require(len(got) == len(want), what + ": " + String(len(got)) + " values for " + String(len(want)))
    for i in range(len(want)):  # small-loop(a case's few values)
        require(got[i] == want[i], what + ": the value " + String(i) + " is " + String(got[i]) + ", not " + String(want[i]))


def body(unit: Int) raises:
    # the low bounds, in cells (the module note's arithmetic)
    var low: List[Int] = [9, 6, 4, 6, 6, 8, 8]
    var want = List[Float64]()
    if unit == 0:
        want = [1.0, 1.0, 3.0, 0.0, 2.0, 2.0, 1.0, 1.0, 3.0, 0.0, 5.0, 1.0, 4.0, 3.0, 5.0, 1.0, 2.0, 0.0]
    elif unit == 1:
        want = [25.0, 35.0, 15.0]
    elif unit == 2:
        want = [1.0, 1.0, 0.0, 4.0, 1.0, 1.0, 0.0, 5.0, 4.0, 3.0, 1.0, 2.0]
    elif unit == 3:
        want = [1.0, 2.0, -1.0]
    elif unit == 4:
        want = [1.0, 1.5, 0.0]
    else:
        want = _smoothing(False, unit == 6)  # (no devices: no plan, no room)
    var ranks = String(getenv("MOJOLEARN_ROOMS_DEVICES", "")) == ""
    if ranks:
        device_plan_logical_set(2)
    try:
        _same(_answer(unit), want, "one room")
        room_cells_set(low[unit])
        _same(_answer(unit), want, "several rooms")
    finally:
        room_cells_set(0)
        if ranks:
            device_plan_logical_set(0)


def test_rooms() raises:
    check_cases_serial("parallel_rooms_device", 7, body)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
