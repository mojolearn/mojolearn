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

(2026-12-17, second part) Each call below is made twice inside its own scope (floor 0) on the SAME buffers, with the
same answer as outside the scope, and on a GPU library the scope's caches count exactly what the first call put and
the second found; on the CPU library the scope keeps nothing ({}). Each fails without its fix:

  test_regression_f64_kept   r2_score(multioutput='variance_weighted', force_finite=False) on float64 y_true, y_pred
                             and sample_weight (the program route): the admission's float32 copies are the scope's,
                             kept under the caller's buffers (core/resident_scope.mojo `resident_conversion`), so
                             "x_prep" counts [3, 3] (was: a new copy per call, found again only by allocator chance).
  test_accuracy_kept         accuracy_score (normalize=True) on int64 labels: the narrowed int32 words kept under the
                             caller's buffers, read by the table's device-input form: "metric_narrow_i32" [2, 2].
  test_confusion_kept        confusion_matrix unweighted on int64 labels: each side's own codes kept, mapped on the
                             device (CLUSTER_OP_SLOTS): "metric_codes_i64" [2, 2].
  test_cluster_kept          adjusted_rand_score ("metric_narrow_i32" [2, 2]) and v_measure_score ("metric_codes_i64"
                             [2, 2]) on int64 labels.
  test_ranking_kept          roc_auc_score's default route on int64 labels and float64 scores: "metric_codes_i64"
                             [1, 1] and "x_prep" [1, 1] (the scores' kept conversion).
  test_log_loss_kept         log_loss on int64 labels and float64 probabilities (n x 3): "metric_codes_i64" [1, 1]
                             and "x_prep" [1, 1].
  test_voting_predict_kept   VotingClassifier(voting='soft') of two GaussianNB fitted inside a scope, then
                             predict_proba twice: the members' predict reads the caller's X through the scope (the
                             scope's counts grow over the predicts; was: no scope handed to a member on a predict by
                             view, so nothing changed), the same probabilities as outside it.

Light: 40 labels, a 60 x 4 fixture; serial (a scope is per thread).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, pb_new, pb_new0, pb_free, pb_fit_labels, pb_call, pb_used, f64s, same_values,
)
from mojo_api.functions import function_id, function_call, FunctionArray


def _json(path: String, kw: Kw) raises -> String:
    var no_arrays = List[FunctionArray]()  # (function_call borrows its arrays `mut`: a named list)
    var out = function_call(function_id(path), kw.keys, kw.values, List[String](), no_arrays)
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


def _kappa(mut arrays: List[FunctionArray]) raises -> Float64:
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


# ---- (2026-12-17) every function twice in a scope: the same answer, the expected caches


def _values(path: String, kw: Kw, names: List[String], mut arrays: List[FunctionArray],
            field: String) raises -> List[Float64]:
    # (lane w682c: function_call borrows its arrays `mut`; the same buffers every call, as the scope keys them)
    var out = function_call(function_id(path), kw.keys, kw.values, names, arrays)
    var k = out.index(field)
    require(k >= 0 and out.present[k] and len(out.values[k]) >= 1, path + " answered no " + field)
    return out.values[k].copy()


def _twice_kept(path: String, kw: Kw, names: List[String], mut arrays: List[FunctionArray], field: String,
                expected: List[String]) raises:
    """`path` on `arrays` outside a scope, then twice inside a fresh one (the same buffers): the same values each time;
    on a GPU library each of `expected` (a `"cache": [uploads, hits]` text) is in the scope's counts, on the CPU
    library the scope keeps nothing."""
    var outside = _values(path, kw, names, arrays, field)
    var gpu = _gpu_column()
    var handle = _open()
    try:
        var first = _values(path, kw, names, arrays, field)
        var second = _values(path, kw, names, arrays, field)
        require(same_values(first, outside) and same_values(second, outside),
                path + " inside the scope answered other values than outside it")
        var stats = _json(String("resident_stats"), Kw())
        if gpu:
            for i in range(len(expected)):  # small-loop(the expected caches: one or two)
                require(stats.find(expected[i]) >= 0, path + ": the scope did not count " + expected[i] + ": " + stats)
        else:
            require(stats == "{}", "the CPU library's scope kept something: " + stats)
    finally:
        _close(handle)


def _labels_i64(n: Int, k: Int, shift: Int) -> List[Int64]:
    var y = List[Int64](capacity=n)
    for i in range(n):  # small-loop(a light label vector)
        y.append(Int64((i * 7 + shift + (i % 3) * shift) % k))
    return y^


def test_regression_f64_kept() raises:
    var t: List[Float64] = [1.0, 0.25, 2.5, 0.5, 0.5, 0.75, 3.0, 0.25, 2.0, 1.0, 4.5, 0.5]
    var p: List[Float64] = [1.25, 0.5, 2.0, 0.5, 0.75, 0.5, 2.75, 0.25, 2.5, 0.75, 4.0, 0.75]
    var w: List[Float64] = [0.0, 1.5, 2.25, 0.75, 1.0, 2.5]
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f64(t^, 6, 2))
    arrays.append(FunctionArray.f64(p^, 6, 2))
    arrays.append(FunctionArray.f64(w^, 6, 0))
    var names: List[String] = [String("y_true"), String("y_pred"), String("sample_weight")]
    var kw = Kw()
    kw.put_text(String("multioutput"), String("variance_weighted"))
    kw.put_bool(String("force_finite"), False)
    var expected: List[String] = [String("\"x_prep\": [3, 3]")]
    _twice_kept(String("metrics.r2_score"), kw, names, arrays, String("score"), expected)


def test_accuracy_kept() raises:
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.i64(_labels_i64(40, 4, 0), 40, 0))
    arrays.append(FunctionArray.i64(_labels_i64(40, 4, 1), 40, 0))
    var names: List[String] = [String("y_true"), String("y_pred")]
    var expected: List[String] = [String("\"metric_narrow_i32\": [2, 2]")]
    _twice_kept(String("metrics.accuracy_score"), Kw(), names, arrays, String("score"), expected)


def test_confusion_kept() raises:
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.i64(_labels_i64(40, 4, 0), 40, 0))
    arrays.append(FunctionArray.i64(_labels_i64(40, 4, 1), 40, 0))
    var names: List[String] = [String("y_true"), String("y_pred")]
    var expected: List[String] = [String("\"metric_codes_i64\": [2, 2]")]
    _twice_kept(String("metrics.confusion_matrix"), Kw(), names, arrays, String("matrix"), expected)


def test_cluster_kept() raises:
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.i64(_labels_i64(40, 3, 0), 40, 0))
    arrays.append(FunctionArray.i64(_labels_i64(40, 4, 2), 40, 0))
    var names: List[String] = [String("labels_true"), String("labels_pred")]
    var narrow: List[String] = [String("\"metric_narrow_i32\": [2, 2]")]
    _twice_kept(String("metrics.adjusted_rand_score"), Kw(), names, arrays, String("score"), narrow)
    var codes: List[String] = [String("\"metric_codes_i64\": [2, 2]")]
    _twice_kept(String("metrics.v_measure_score"), Kw(), names, arrays, String("score"), codes)


def test_ranking_kept() raises:
    var s = List[Float64](capacity=40)
    for i in range(40):  # small-loop(40 scores)
        s.append(Float64((i * 13) % 17) / 16.0)
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.i64(_labels_i64(40, 2, 1), 40, 0))
    arrays.append(FunctionArray.f64(s^, 40, 0))
    var names: List[String] = [String("y_true"), String("y_score")]
    var expected: List[String] = [String("\"metric_codes_i64\": [1, 1]"), String("\"x_prep\": [1, 1]")]
    _twice_kept(String("metrics.roc_auc_score"), Kw(), names, arrays, String("score"), expected)


def test_log_loss_kept() raises:
    var y = _labels_i64(12, 3, 0)
    var proba = List[Float64](capacity=36)
    for i in range(12):  # small-loop(12 rows of three probabilities, each summing to one exactly)
        for c in range(3):  # small-loop(3 classes)
            proba.append(0.5 if c == (i % 3) else 0.25)
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.i64(y^, 12, 0))
    arrays.append(FunctionArray.f64(proba^, 12, 3))
    var names: List[String] = [String("y_true"), String("y_pred")]
    var expected: List[String] = [String("\"metric_codes_i64\": [1, 1]"), String("\"x_prep\": [1, 1]")]
    _twice_kept(String("metrics.log_loss"), Kw(), names, arrays, String("loss"), expected)


def _counted(stats: String) -> Int:
    """The sum of every count in a scope's stats text (uploads and hits of every cache)."""
    var total = 0
    var run = 0
    var bytes = stats.as_bytes()
    for i in range(len(bytes)):  # small-loop(a short JSON text)
        var b = Int(bytes[i])
        if b >= 48 and b <= 57:
            run = run * 10 + (b - 48)
        else:
            total += run
            run = 0
    return total + run


def _voting(x: List[Float32], y: List[Float32], mut handles: List[Int]) raises -> Int:
    var a = pb_new0(String("GaussianNB"))
    var b = pb_new0(String("GaussianNB"))
    handles.append(a)
    handles.append(b)
    var kw = Kw()
    var names: List[String] = [String("nb1"), String("nb2")]
    var members: List[Int] = [a, b]
    kw.put_estimators(String("estimators"), names, members)
    kw.put_text(String("voting"), String("soft"))
    var vote = pb_new(String("VotingClassifier"), kw)
    handles.append(vote)
    pb_fit_labels(vote, x, 60, 4, y, 1)
    return vote


def _free_all(handles: List[Int]):
    for i in range(len(handles)):  # small-loop(the test's handles)
        pb_free(handles[len(handles) - 1 - i])


def test_voting_predict_kept() raises:
    var x = _fixture()
    var y = _labels()
    var outside = List[Float64]()
    var held = List[Int]()
    try:
        var vote = _voting(x, y, held)
        var got = pb_call(vote, String("predict_proba"), x, 60, 4)
        require(len(got) >= 1, "VotingClassifier.predict_proba answered nothing")
        outside = f64s(got[0])
    finally:
        _free_all(held)
    var gpu = _gpu_column()
    var handle = _open()
    var inside_held = List[Int]()
    try:
        var vote = _voting(x, y, inside_held)
        var after_fit = _counted(_json(String("resident_stats"), Kw()))
        var first = pb_call(vote, String("predict_proba"), x, 60, 4)
        var second = pb_call(vote, String("predict_proba"), x, 60, 4)
        require(len(first) >= 1 and len(second) >= 1, "VotingClassifier.predict_proba answered nothing in the scope")
        require(same_values(f64s(first[0]), outside) and same_values(f64s(second[0]), outside),
                "VotingClassifier inside the scope answered other probabilities")
        var stats = _json(String("resident_stats"), Kw())
        if gpu:
            require(_counted(stats) > after_fit, "a VotingClassifier predict_proba inside the scope handed its members "
                    + "no scope (the counts did not grow past the fit's " + String(after_fit) + "): " + stats)
        else:
            require(stats == "{}", "the CPU library's scope kept something: " + stats)
    finally:
        _free_all(inside_held)
        _close(handle)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
