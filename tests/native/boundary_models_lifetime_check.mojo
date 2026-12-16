# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE CALLER'S MEMORY AND A COPY'S LIFETIME AT THE CORE'S BOUNDARY, ONE ROW PER MODEL OF THE OLD PYTHON BOUNDARY
TESTS (python_capi/tests/_boundary_models.py, test_boundary_pickle_clone.py test_a_pickled_copy_outlives_the_original
and test_boundary_lifetime.py test_the_callers_arrays_may_change_after_fit / test_a_call_leaves_the_callers_inputs, read
in git history), driven by name through the C functions (tests/native/parity_b_common.mojo), with the old fixtures:
24 x 4 float32 rows in two groups, a float32 target, 0 / 1 labels; the imputers' rows with a missing value.

  check_a_copy_outlives_the_original   the state blob's state (what a pickle, copy and deepcopy carry) answers every
                                       query with the model's own bytes after the model is freed
  check_inputs_may_change_after_fit    overwriting the fit's X and y after the fit leaves the next answers unchanged:
                                       the core keeps what it needs and holds no view of the caller's memory
  check_calls_leave_their_inputs       a fit and a query write nothing into the caller's X and y

The round trips themselves (a blob of a blob, a clone's refit, set_params then refit) are the C program's member cases
py_roundtrip_* (src/capi/tests/member_cases_old_python.json); a member case cannot free its model before a later call
or overwrite an array it passed, so these three are here.

Light: 29 small fits of 24 rows; serial (one Mojo API call at a time per process: mojo_api/functions.mojo "THREADS").
"""
from std.math import nan
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_fit, pb_fit_labels, pb_call, pb_state_save, pb_state_load, f64s, fl,
    same_values,
)

comptime _MODELS = 29
comptime _ROWS = 24


def _name(k: Int) -> String:
    """The old table's row id of model `k` (python_capi/tests/_boundary_models.py MODELS, in order)."""
    var names: List[String] = [
        "Ridge", "LogisticRegression", "LinearSVR", "KernelRidge", "SVC", "LinearDiscriminantAnalysis",
        "NearestCentroid", "GaussianProcessRegressor", "RandomForestClassifier", "RandomForestClassifier-parallel_groves",
        "RandomForestRegressor", "ExtraTreesClassifier", "GradientBoostingRegressor", "IsolationForest", "KernelDensity",
        "KMeans", "MeanShift", "AffinityPropagation", "AgglomerativeClustering", "DBSCAN", "HDBSCAN", "PCA",
        "TruncatedSVD", "KernelPCA", "MLPRegressor", "IterativeImputer-Ridge", "IterativeImputer-BayesianRidge",
        "IterativeImputer-GaussianProcessRegressor", "IterativeImputer-LabelPropagation"]
    return names[k].copy()


def _kind(k: Int) -> Int:
    """0 a fit on X and the float32 target, 1 a fit on X and the 0 / 1 labels, 2 a fit on X alone."""
    if k == 0 or k == 2 or k == 3 or k == 7 or k == 10 or k == 12 or k == 24:
        return 0
    if k == 1 or k == 4 or k == 5 or k == 6 or k == 8 or k == 9 or k == 11:
        return 1
    return 2


def _methods(k: Int) -> List[String]:
    """The queries the old table compared for model `k`."""
    var out = List[String]()
    if k == 1 or k == 5 or k == 8 or k == 9 or k == 11:
        out.append(String("predict_proba"))
    elif k == 13 or k == 14:
        out.append(String("score_samples"))
    elif k == 15:
        out.append(String("predict"))
        out.append(String("transform"))
    elif k == 20:
        out.append(String("approximate_predict"))
    elif k >= 21 and k != 24:
        out.append(String("transform"))
    else:
        out.append(String("predict"))
    return out^


def _make(k: Int, mut held: List[Int]) raises -> Int:
    """Model `k` made by name with the old table's settings; a nested estimator's handle is kept in `held` (the holder
    reads it), freed by the caller."""
    var kw = Kw()
    var name = _name(k)
    if k == 0:
        kw.put_float(String("alpha"), 1.0)
    elif k == 1:
        kw.put_int(String("max_iter"), 50)
    elif k == 2:
        kw.put_int(String("max_iter"), 200)
        kw.put_int(String("random_state"), 0)
    elif k == 3:
        kw.put_float(String("alpha"), 1.0)
        kw.put_text(String("kernel"), String("rbf"))
    elif k == 8 or k == 9 or k == 10 or k == 11:
        kw.put_int(String("n_estimators"), 3)
        kw.put_int(String("max_depth"), 3)
        kw.put_int(String("random_state"), 0)
        if k == 9:
            kw.put_text(String("inference_engine"), String("parallel_groves"))
            name = String("RandomForestClassifier")
    elif k == 12:
        kw.put_int(String("n_estimators"), 3)
    elif k == 13:
        kw.put_int(String("n_estimators"), 8)
        kw.put_int(String("max_samples"), 16)
        kw.put_int(String("random_state"), 5)
    elif k == 14:
        kw.put_float(String("bandwidth"), 0.75)
    elif k == 15:
        kw.put_int(String("n_clusters"), 2)
        kw.put_int(String("n_init"), 1)
        kw.put_int(String("random_state"), 7)
    elif k == 17:
        kw.put_int(String("random_state"), 0)
    elif k == 18:
        kw.put_int(String("n_clusters"), 2)
        kw.put_text(String("linkage"), String("single"))
        kw.put_text(String("metric"), String("euclidean"))
        kw.put_bool(String("prediction_data"), True)
    elif k == 19:
        kw.put_float(String("eps"), 1.5)
        kw.put_int(String("min_samples"), 2)
        kw.put_text(String("algorithm"), String("brute"))
        kw.put_bool(String("prediction_data"), True)
    elif k == 20:
        kw.put_int(String("min_cluster_size"), 3)
        kw.put_bool(String("prediction_data"), True)
    elif k == 21 or k == 22:
        kw.put_int(String("n_components"), 2)
    elif k == 23:
        kw.put_int(String("n_components"), 2)
        kw.put_text(String("kernel"), String("rbf"))
    elif k == 24:
        kw.put_numbers(String("hidden_layer_sizes"), fl(3.0))
        kw.put_int(String("max_iter"), 5)
        kw.put_int(String("random_state"), 7)
    elif k >= 25:
        var inner_names: List[String] = ["Ridge", "BayesianRidge", "GaussianProcessRegressor", "LabelPropagation"]
        var inner = pb_new0(inner_names[k - 25])
        held.append(inner)
        kw.put_estimator(String("estimator"), inner)
        kw.put_int(String("max_iter"), 2 if k <= 26 else 1)
        name = String("IterativeImputer")
    return pb_new(name, kw)


def _cols(k: Int) -> Int:
    return 3 if k == 28 else 4


def _x(k: Int) -> List[Float32]:
    """The old fixture of model `k`: X (two separated groups of 12 rows), X with a missing value in every fourth row's
    second column (the imputers), or small integer codes with a missing value in every fifth row's third column
    (LabelPropagation's imputer)."""
    var cols = _cols(k)
    var x = List[Float32](capacity=_ROWS * cols)
    for i in range(_ROWS):  # small-loop(24 rows)
        for j in range(cols):  # small-loop(3 or 4 columns)
            if k == 28:
                if i % 5 == 0 and j == 2:
                    x.append(nan[DType.float32]())
                else:
                    x.append(Float32((i + j) % 3))
            elif k >= 25 and i % 4 == 0 and j == 1:
                x.append(nan[DType.float32]())
            else:
                x.append(Float32(Float64((3 * i + j) % 11) / 10.0 + (4.0 if i >= 12 else 0.0)))
    return x^


def _y() -> List[Float32]:
    var y = List[Float32](capacity=_ROWS)
    for i in range(_ROWS):  # small-loop(24 rows)
        y.append(Float32(Float64((i * 7) % 5) + (2.0 if i >= 12 else 0.0)))
    return y^


def _labels() -> List[Float32]:
    var y = List[Float32](capacity=_ROWS)
    for i in range(_ROWS):  # small-loop(24 rows)
        y.append(Float32(1.0 if i >= 12 else 0.0))
    return y^


def _fit(h: Int, k: Int, x: List[Float32], y: List[Float32], labels: List[Float32]) raises:
    var kind = _kind(k)
    if kind == 0:
        pb_fit(h, x, _ROWS, _cols(k), y)
    elif kind == 1:
        pb_fit_labels(h, x, _ROWS, _cols(k), labels, 1)
    else:
        pb_fit(h, x, _ROWS, _cols(k), List[Float32]())


def _answers(h: Int, k: Int, x: List[Float32]) raises -> List[Float64]:
    """Every value of every query of model `k` on `x` (HDBSCAN's approximate_predict on the first four rows), in
    order."""
    var out = List[Float64]()
    var methods = _methods(k)
    for q in range(len(methods)):  # small-loop(one or two queries)
        var rows = 4 if methods[q] == "approximate_predict" else _ROWS
        var got = pb_call(h, methods[q], x, rows, _cols(k))
        for f in range(len(got)):  # small-loop(the answer's few fields)
            var v = f64s(got[f])
            for i in range(len(v)):  # small-loop(the answer's values)
                out.append(v[i])
    return out^


def _same_bits(a: List[Float32], b: List[Float32]) -> Bool:
    """Equal word for word (a NaN equals the same NaN)."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(an input's values)
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            return False
    return True


def _free_all(held: List[Int]):
    for i in range(len(held)):  # small-loop(a nested estimator or none)
        pb_free(held[i])


def check_a_copy_outlives_the_original() raises:
    var failures = Failures()
    failures.ran = _MODELS
    for k in range(_MODELS):  # small-loop(the old table's 29 models)
        var held = List[Int]()
        var h = 0
        var back = 0
        try:
            try:
                h = _make(k, held)
                var x = _x(k)
                _fit(h, k, x, _y(), _labels())
                var want = _answers(h, k, x)
                back = pb_state_load(pb_state_save(h))
                pb_free(h)
                h = 0
                require(same_values(_answers(back, k, x), want), "the copy answers other bytes once the model is freed")
            finally:
                if h != 0:
                    pb_free(h)
                if back != 0:
                    pb_free(back)
                _free_all(held)
        except error:
            failures.note(_name(k), error)
    failures.raise_if_any(String("a state blob's copy outliving its model"))


def check_inputs_may_change_after_fit() raises:
    var failures = Failures()
    failures.ran = _MODELS
    for k in range(_MODELS):  # small-loop(the old table's 29 models)
        var held = List[Int]()
        var h = 0
        try:
            try:
                h = _make(k, held)
                var x = _x(k)
                var fx = _x(k)
                var fy = _y()
                var flabels = _labels()
                _fit(h, k, fx, fy, flabels)
                var want = _answers(h, k, x)
                for i in range(len(fx)):  # small-loop(the fit's X)
                    fx[i] = Float32(1.0e30)
                for i in range(len(fy)):  # small-loop(the fit's y)
                    fy[i] = Float32(-7.0)
                    flabels[i] = Float32(5.0)
                require(same_values(_answers(h, k, x), want), "the answers changed with the fit's arrays")
                _ = len(fx)
                _ = len(fy)
                _ = len(flabels)
            finally:
                if h != 0:
                    pb_free(h)
                _free_all(held)
        except error:
            failures.note(_name(k), error)
    failures.raise_if_any(String("the caller's arrays changed after a fit"))


def check_calls_leave_their_inputs() raises:
    var failures = Failures()
    failures.ran = _MODELS
    for k in range(_MODELS):  # small-loop(the old table's 29 models)
        var held = List[Int]()
        var h = 0
        try:
            try:
                h = _make(k, held)
                var x = _x(k)
                var y = _y()
                var labels = _labels()
                _fit(h, k, x, y, labels)
                _ = _answers(h, k, x)
                require(_same_bits(x, _x(k)), "X was written")
                require(_same_bits(y, _y()) and _same_bits(labels, _labels()), "y was written")
            finally:
                if h != 0:
                    pb_free(h)
                _free_all(held)
        except error:
            failures.note(_name(k), error)
    failures.raise_if_any(String("a call writing its inputs"))


def test_a_copy_outlives_the_original() raises:
    check_a_copy_outlives_the_original()


def test_inputs_may_change_after_fit() raises:
    check_inputs_may_change_after_fit()


def test_calls_leave_their_inputs() raises:
    check_calls_leave_their_inputs()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
