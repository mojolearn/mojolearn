# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""WHAT THE CALLER-HELD RESIDENT SCOPE KEEPS ON A GPU (2026-12-17), through the C functions, as a user calls them.

The AMD column of the core verify refused identity.resident-scope.stacking and
identity.resident-scope.metric-classification: inside the scope their calls kept nothing on the device (no upload,
no hit), so the user paid the copy on every call. Two causes, both fixed in the product:

  - a label metric (cohen_kappa_score) uploaded the host's per-call codes on every call: each side's own codes are
    now kept under the caller's label buffer and mapped in the program (metrics/metrics_fn_cls.mojo `_run_pair`,
    core/resident_scope.mojo `resident_codes_slot`);
  - a StackingClassifier fitted through the C functions offered no member the caller's scope
    (ensemble/ensemble_member.mojo `_stack_fit_scoped`).

  test_kappa_codes_kept      cohen_kappa_score(y1, y2, weights='quadratic') on int64 labels, the same two buffers
                             called twice inside a scope: the same score as outside it; on a GPU library the scope's
                             "metric_codes_i64" cache counts exactly two uploads (the first call) and two hits (the
                             second); on the CPU library the scope keeps nothing ({}).
  test_stacking_fit_kept     StackingClassifier([DecisionTree, RandomForest], final DecisionTree, cv=3,
                             passthrough) fitted and asked predict_proba inside a scope: the same probabilities as
                             outside it; on a GPU library some cache of the scope counts an upload or a hit; on the
                             CPU library the scope keeps nothing.

Light: 40 labels, a 60 x 4 fixture; serial (a scope is per thread).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, pb_new, pb_new0, pb_free, pb_fit_labels, pb_call, pb_used, f64s, same_values,
)
from mojo_api.functions import function_id, function_call, FunctionArray


def _json(path: String, kw: Kw) raises -> String:
    var out = function_call(function_id(path), kw.keys, kw.values, List[String](), List[FunctionArray]())
    var k = out.index(String("value"))
    require(k >= 0 and out.present[k], path + " answered no value")
    if len(out.texts[k]) > 0:
        return out.texts[k][0].copy()
    var bytes = List[UInt8](capacity=len(out.values[k]))
    for i in range(len(out.values[k])):  # small-loop(a short JSON text)
        var b = Int(out.values[k][i])
        if b == 0:
            break
        bytes.append(UInt8(b))
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def _open() raises -> Int:
    var kw = Kw()
    kw.put_int(String("min_words"), 0)
    return Int(atol(_json(String("resident_open"), kw)))


def _close(handle: Int):
    try:
        var kw = Kw()
        kw.put_int(String("scope"), handle)
        _ = _json(String("resident_close"), kw)
    except:
        pass  # the check's own failure is the one reported


def _gpu_column() raises -> Bool:
    var h = pb_new0(String("KMeans"))
    var vendor = pb_used(h)[1]
    pb_free(h)
    return vendor != 0


def _kept_something(stats: String) -> Bool:
    """Some cache of the scope counts an upload or a hit: more "[" pairs than "[0, 0]" ones."""
    return stats.count("[") > stats.count("[0, 0]")


def _kappa(arrays: List[FunctionArray]) raises -> Float64:
    var kw = Kw()
    kw.put_text(String("weights"), String("quadratic"))
    var names: List[String] = [String("y1"), String("y2")]
    var out = function_call(function_id(String("metrics.cohen_kappa_score")), kw.keys, kw.values, names, arrays)
    var k = out.index(String("score"))
    require(k >= 0 and out.present[k] and len(out.values[k]) == 1, "cohen_kappa_score answered no score")
    return out.values[k][0]


def test_kappa_codes_kept() raises:
    var y1 = List[Int64](capacity=40)
    var y2 = List[Int64](capacity=40)
    for i in range(40):  # small-loop(40 labels)
        y1.append(Int64((i * 7) % 5))
        y2.append(Int64((i * 7 + (i % 3)) % 5))
    # the SAME two buffers for every call (a scope's caller keeps them unchanged until the close)
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.i64(y1^, 40, 0))
    arrays.append(FunctionArray.i64(y2^, 40, 0))
    var outside = _kappa(arrays)
    var gpu = _gpu_column()
    var handle = _open()
    try:
        var first = _kappa(arrays)
        var second = _kappa(arrays)
        require(first == outside and second == outside, "cohen_kappa_score inside the scope gave " + String(first)
                + " then " + String(second) + ", outside it " + String(outside))
        var stats = _json(String("resident_stats"), Kw())
        if gpu:
            require(stats.find("\"metric_codes_i64\": [2, 2]") >= 0,
                    "the scope did not keep the two label vectors' codes (two uploads, then two hits): " + stats)
        else:
            require(stats == "{}", "the CPU library's scope kept something: " + stats)
    finally:
        _close(handle)


def _fixture() -> List[Float32]:
    var x = List[Float32](capacity=60 * 4)
    for i in range(60):  # small-loop(60 rows)
        for j in range(4):  # small-loop(4 columns)
            x.append(Float32((i * 7 + j * 3 + i * j) % 11) / Float32(10.0))
    return x^


def _labels() -> List[Float32]:
    var y = List[Float32](capacity=60)
    for i in range(60):  # small-loop(60 rows)
        y.append(Float32((i * 7 + 2) % 11 // 4))
    return y^


def _stack_proba(x: List[Float32], y: List[Float32]) raises -> List[Float64]:
    var dt_kw = Kw()
    dt_kw.put_int(String("max_depth"), 3)
    var rf_kw = Kw()
    rf_kw.put_int(String("n_estimators"), 2)
    rf_kw.put_int(String("max_depth"), 3)
    rf_kw.put_int(String("random_state"), 3)
    var dt = pb_new(String("DecisionTreeClassifier"), dt_kw)
    var rf = pb_new(String("RandomForestClassifier"), rf_kw)
    var last = pb_new(String("DecisionTreeClassifier"), dt_kw)
    var stack = 0
    try:
        var kw = Kw()
        var names: List[String] = [String("dt"), String("rf")]
        var handles: List[Int] = [dt, rf]
        kw.put_estimators(String("estimators"), names, handles)
        kw.put_estimator(String("final_estimator"), last)
        kw.put_int(String("cv"), 3)
        kw.put_bool(String("passthrough"), True)
        stack = pb_new(String("StackingClassifier"), kw)
        pb_fit_labels(stack, x, 60, 4, y, 1)
        var got = pb_call(stack, String("predict_proba"), x, 60, 4)
        require(len(got) >= 1, "StackingClassifier.predict_proba answered nothing")
        return f64s(got[0])
    finally:
        if stack != 0:
            pb_free(stack)
        pb_free(last)
        pb_free(rf)
        pb_free(dt)


def test_stacking_fit_kept() raises:
    var x = _fixture()
    var y = _labels()
    var outside = _stack_proba(x, y)
    var gpu = _gpu_column()
    var handle = _open()
    try:
        var inside = _stack_proba(x, y)
        require(same_values(inside, outside), "StackingClassifier inside the scope answered other probabilities")
        var stats = _json(String("resident_stats"), Kw())
        if gpu:
            require(_kept_something(stats), "a StackingClassifier fit inside the scope kept nothing: " + stats)
        else:
            require(stats == "{}", "the CPU library's scope kept something: " + stats)
    finally:
        _close(handle)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
