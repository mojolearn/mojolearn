# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RandomStream OF ONE LIBRARY SEEDING AN ESTIMATOR OF THE OTHER, THROUGH THE C FUNCTIONS (core/seed_stream.mojo
LIBRARIES): on a GPU column, device='cpu' is served by the CPU column's library beside it (the C entries' forward), so
these checks cross the two libraries there; on a CPU column device='cpu' is the column itself and they check the same
sequences in one library.

  test_cpu_estimator_in_a_search   GridSearchCV over DecisionTreeClassifier(device='cpu', random_state=stream of this
                                   library), 2 candidates x 3 folds: 7 draws (6 fits, the refit), the same scores from a
                                   fresh stream of the same seed
  test_cpu_stream_seeds_this_column  KFold(shuffle=True) of this library given a RandomStream made with device='cpu':
                                   one draw a split, the splits differ, a fresh stream repeats them
  test_cpu_splitter_this_stream    KFold(device='cpu', shuffle=True) given a stream of this library: the same

Light: 30 rows; serial (the point is the libraries, not the threads).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.capi_extern import SCHEMA_VALUE_INT
from mojo_api.values import SchemaValue
from native.parity_b_common import (
    Kw, pb_new, pb_free, pb_fit_codes, pb_call_kw, pb_field, pb_test_rows, pb_grid, pb_result, same_values, det_x,
)


def _stream(seed: Int, cpu: Bool) raises -> Int:
    var kw = Kw()
    kw.put_int(String("seed"), seed)
    if cpu:
        kw.put_text(String("device"), String("cpu"))
    return pb_new(String("RandomStream"), kw)


def _counter(stream: Int) raises -> Int:
    var state = pb_call_kw(stream, String("state_dict"), List[Float32](), 0, 0, Kw())
    return Int(pb_field(state, String("counter"))[0])


def _codes(x: List[Float32], rows: Int, cols: Int) -> List[Int32]:
    var codes = List[Int32](capacity=rows)
    for i in range(rows):  # small-loop(a check's rows)
        codes.append(Int32(1) if x[i * cols] + x[i * cols + 1] > 0.0 else Int32(0))
    return codes^


def _search_scores(stream: Int) raises -> List[Float64]:
    var x = det_x(30, 3, 2)
    var codes = _codes(x, 30, 3)
    var tkw = Kw()
    tkw.put_text(String("splitter"), String("random"))
    tkw.put_text(String("device"), String("cpu"))
    tkw.put_estimator(String("random_state"), stream)
    var tree = pb_new(String("DecisionTreeClassifier"), tkw)
    var skw = Kw()
    skw.put_estimator(String("estimator"), tree)
    skw.put_int(String("cv"), 3)
    var search = pb_new(String("GridSearchCV"), skw)
    var collected = List[Float64]()
    try:
        var depths = List[SchemaValue]()
        for d in range(1, 3):  # small-loop(two candidates)
            depths.append(SchemaValue(SCHEMA_VALUE_INT, Float64(d), Int64(d), String("")))
        pb_grid(search, 0, String("max_depth"), depths)
        pb_fit_codes(search, x, 30, 3, codes, 2)
        var fields = pb_result(search, String("cv_results_"))
        for s in range(3):  # small-loop(three folds)
            var one = pb_field(fields, "split" + String(s) + "_test_score")
            for k in range(len(one)):  # small-loop(two candidates)
                collected.append(one[k])
    finally:
        pb_free(search)
        pb_free(tree)
    return collected^


def test_cpu_estimator_in_a_search() raises:
    var rng = _stream(13, False)
    var fresh = _stream(13, False)
    try:
        var got = _search_scores(rng)
        require(_counter(rng) == 7, "a search over device='cpu' trees did not draw one seed per fit and the refit's "
                + "from this library's stream: " + String(_counter(rng)))
        require(same_values(got, _search_scores(fresh)), "a fresh stream of the same seed gave other scores")
    finally:
        pb_free(rng)
        pb_free(fresh)


def _kfold(stream: Int, cpu: Bool) raises -> Int:
    var kw = Kw()
    kw.put_int(String("n_splits"), 3)
    kw.put_bool(String("shuffle"), True)
    if cpu:
        kw.put_text(String("device"), String("cpu"))
    kw.put_estimator(String("random_state"), stream)
    return pb_new(String("KFold"), kw)


def _split(splitter: Int) raises -> List[Float64]:
    return pb_test_rows(pb_call_kw(splitter, String("split"), det_x(30, 2, 1), 30, 2, Kw()))


def _two_libraries(stream_cpu: Bool, splitter_cpu: Bool) raises:
    var rng = _stream(17, stream_cpu)
    var fresh = _stream(17, stream_cpu)
    var kf = _kfold(rng, splitter_cpu)
    var twin = _kfold(fresh, splitter_cpu)
    try:
        var first = _split(kf)
        var second = _split(kf)
        require(_counter(rng) == 2, "two splits across the libraries are not two draws: " + String(_counter(rng)))
        require(not same_values(first, second), "two splits across the libraries are the same split")
        require(same_values(_split(twin), first) and same_values(_split(twin), second),
                "a fresh stream does not repeat the splits across the libraries")
    finally:
        pb_free(kf)
        pb_free(twin)
        pb_free(rng)
        pb_free(fresh)


def test_cpu_stream_seeds_this_column() raises:
    _two_libraries(True, False)


def test_cpu_splitter_this_stream() raises:
    _two_libraries(False, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
