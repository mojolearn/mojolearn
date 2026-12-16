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
  check_replaced_centers_answer_the_next_query_and_are_detached
                                       (test_boundary_lifetime.py) KMeans' assigned cluster_centers_ decide the next
                                       predict, read back, and a later change of the caller's values reaches nothing
  check_a_replacement_of_the_same_values_keeps_the_answers
                                       (test_boundary_lifetime.py) IncrementalPCA, GaussianRandomProjection,
                                       TruncatedSVD components_ and AlternatingLeastSquares item_factors assigned their
                                       own values: every answer keeps its bytes
  check_module_functions_leave_their_inputs
                                       (test_boundary_lifetime.py) astro, image, linalg and metrics functions write
                                       none of the arrays they were given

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
    same_values, pb_attr, pb_call_kw, ResultArray, _adopt, _give_back,
)
from native.parity_c_common import Block
from native.parity_c_common2 import fn_call, same_bytes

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
    var found =List[String]()
    if k == 1 or k == 5 or k == 8 or k == 9 or k == 11:
        found.append(String("predict_proba"))
    elif k == 13 or k == 14:
        found.append(String("score_samples"))
    elif k == 15:
        found.append(String("predict"))
        found.append(String("transform"))
    elif k == 20:
        found.append(String("approximate_predict"))
    elif k >= 21 and k != 24:
        found.append(String("transform"))
    else:
        found.append(String("predict"))
    return found^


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
    var found =List[Float64]()
    var methods = _methods(k)
    for q in range(len(methods)):  # small-loop(one or two queries)
        var rows = 4 if methods[q] == "approximate_predict" else _ROWS
        var got = pb_call(h, methods[q], x, rows, _cols(k))
        for f in range(len(got)):  # small-loop(the answer's few fields)
            var v = f64s(got[f])
            for i in range(len(v)):  # small-loop(the answer's values)
                found.append(v[i])
    return found^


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


def _assign(h: Int, name: String, values: List[Float64], rows: Int, cols: Int) raises:
    """mojolearn_estimator_set_attribute of `values` (rows x cols, float64) on state `h` (the Mojo adapter's
    Member.set_attribute, as Python's `est.<name> = A` reaches it)."""
    var m = _adopt(h)
    try:
        m.set_attribute(name, values, rows, cols)
    finally:
        _give_back(m)


def _life_data(seed: Int, rows: Int, cols: Int) -> List[Float32]:
    """The old test's `_life_data`: ((seed + 1) * 31 + 7 i + 3 j) mod 17 over 17, row-major."""
    var x = List[Float32](capacity=rows * cols)
    for i in range(rows):  # small-loop(the fixture's rows)
        for j in range(cols):  # small-loop(its columns)
            x.append(Float32(Float64(((seed + 1) * 31 + 7 * i + 3 * j) % 17) / 17.0))
    return x^


def _all_values(got: List[ResultArray]) -> List[Float64]:
    var found =List[Float64]()
    for f in range(len(got)):  # small-loop(an answer's few fields)
        var v = f64s(got[f])
        for i in range(len(v)):  # small-loop(the field's values)
            found.append(v[i])
    return found^


def check_replaced_centers_answer_the_next_query_and_are_detached() raises:
    """KMeans(n_clusters=2, init='array', init_centroids [[0, 0], [10, 0]], n_init=1, max_iter=10, random_state=7,
    numeric_mode='identical') on six points on a line; (1, 0) is nearest the first centre; with the centres replaced by
    [[100, 0], [10, 0]] it is nearest the second, the attribute reads the new centres, and changing the caller's
    values afterwards changes nothing (the core copied them)."""
    var kw = Kw()
    kw.put_int(String("n_clusters"), 2)
    kw.put_text(String("init"), String("array"))
    kw.put_array(String("init_centroids"), fl(0.0, 0.0, 10.0, 0.0), 2)
    kw.put_int(String("n_init"), 1)
    kw.put_int(String("max_iter"), 10)
    kw.put_int(String("random_state"), 7)
    kw.put_text(String("numeric_mode"), String("identical"))
    var h = pb_new(String("KMeans"), kw)
    try:
        var data: List[Float32] = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 9.0, 0.0, 10.0, 0.0, 11.0, 0.0]
        pb_fit(h, data, 6, 2, List[Float32]())
        var query: List[Float32] = [1.0, 0.0]
        require(same_values(f64s(pb_call(h, String("predict"), query, 1, 2)[0]), fl(0.0)), "(1, 0) is not in cluster 0")
        var replacement = fl(100.0, 0.0, 10.0, 0.0)
        _assign(h, String("cluster_centers_"), replacement, 2, 2)
        require(same_values(f64s(pb_call(h, String("predict"), query, 1, 2)[0]), fl(1.0)),
                "the replaced centres do not answer the next query")
        require(same_values(pb_attr(h, String("cluster_centers_")), fl(100.0, 0.0, 10.0, 0.0)),
                "cluster_centers_ does not read the replaced centres")
        replacement[0] = 0.0
        require(same_values(f64s(pb_call(h, String("predict"), query, 1, 2)[0]), fl(1.0)),
                "a change of the caller's values after the assignment reached the model")
        _ = len(replacement)
    finally:
        pb_free(h)


def check_a_replacement_of_the_same_values_keeps_the_answers() raises:
    """The old test's four models: a fitted array assigned back with its own values leaves every answer's bytes
    (IncrementalPCA components_ and GaussianRandomProjection components_ and TruncatedSVD components_ under
    transform / inverse_transform; AlternatingLeastSquares item_factors under recommend and similar_items)."""
    var failures = Failures()
    failures.ran = 4
    for k in range(4):  # small-loop(four models)
        var h = 0
        try:
            try:
                var kw = Kw()
                var name = String("IncrementalPCA")
                var attr = String("components_")
                var fit_x = _life_data(0, 40, 6)
                var rows = 40
                var cols = 6
                var query = _life_data(1, 40, 6)
                if k == 0:
                    kw.put_int(String("n_components"), 3)
                    kw.put_bool(String("whiten"), True)
                elif k == 1:
                    name = String("GaussianRandomProjection")
                    kw.put_int(String("n_components"), 4)
                    kw.put_int(String("random_state"), 0)
                    query = _life_data(2, 40, 6)
                elif k == 2:
                    name = String("TruncatedSVD")
                    kw.put_int(String("n_components"), 3)
                    kw.put_text(String("algorithm"), String("covariance_eigh"))
                    query = _life_data(0, 40, 6)
                else:
                    name = String("AlternatingLeastSquares")
                    attr = String("item_factors")
                    kw.put_int(String("factors"), 4)
                    kw.put_int(String("iterations"), 3)
                    kw.put_int(String("random_state"), 0)
                    rows = 24
                    cols = 16
                    fit_x = List[Float32](capacity=24 * 16)
                    for i in range(24):  # small-loop(24 users)
                        for j in range(16):  # small-loop(16 items)
                            fit_x.append(Float32(1.0 if (3 * i + 5 * j) % 7 < 2 else 0.0))
                h = pb_new(name, kw)
                pb_fit(h, fit_x, rows, cols, List[Float32]())
                var before = _answers_of_replacement(h, k, query)
                var held = pb_attr(h, attr)
                var a_rows = 4 if k == 1 else (16 if k == 3 else 3)
                _assign(h, attr, held, a_rows, len(held) // a_rows)
                require(same_values(_answers_of_replacement(h, k, query), before),
                        "the same values assigned back changed the answers")
                _ = len(fit_x)
            finally:
                if h != 0:
                    pb_free(h)
        except error:
            failures.note(String("model ") + String(k), error)
    failures.raise_if_any(String("a replacement of a fitted array's own values"))


def check_an_assigned_projection_answers_the_next_transform() raises:
    """(test_boundary_returned_objects.py test_an_assigned_projection_answers_the_next_transform) a
    GaussianRandomProjection(n_components=2, random_state=0) fitted on 3 x 4 rows, its components_ replaced by zeros:
    the next transform of the rows is all zeros (each output is a dot product with a zero row)."""
    var kw = Kw()
    kw.put_int(String("n_components"), 2)
    kw.put_int(String("random_state"), 0)
    var h = pb_new(String("GaussianRandomProjection"), kw)
    try:
        var x = List[Float32](capacity=12)
        for i in range(12):  # small-loop(3 x 4 values)
            x.append(Float32(i))
        pb_fit(h, x, 3, 4, List[Float32]())
        _assign(h, String("components_"), List[Float64](length=8, fill=0.0), 2, 4)
        require(same_values(_all_values(pb_call(h, String("transform"), x, 3, 4)), List[Float64](length=6, fill=0.0)),
                "the zero projection's transform is not zero")
    finally:
        pb_free(h)


def check_assigned_fitted_arrays_are_the_models() raises:
    """(test_boundary_returned_objects.py test_assigned_fitted_arrays_are_the_models) SkewedChi2Sampler(n_components=3,
    random_state=0) fitted on 6 x 2 positive rows: its random_weights_ assigned 0.25 everywhere read back as 0.25;
    BatchNorm1d(2)'s running_mean_ assigned [1, 2] reads back [1, 2]."""
    var kw = Kw()
    kw.put_int(String("n_components"), 3)
    kw.put_int(String("random_state"), 0)
    var h = pb_new(String("SkewedChi2Sampler"), kw)
    var bn = 0
    try:
        var x = List[Float32](capacity=12)
        for i in range(12):  # small-loop(6 x 2 values)
            x.append(Float32(i) + 0.5)
        pb_fit(h, x, 6, 2, List[Float32]())
        var count = len(pb_attr(h, String("random_weights_")))
        _assign(h, String("random_weights_"), List[Float64](length=count, fill=0.25), 2, count // 2)
        require(same_values(pb_attr(h, String("random_weights_")), List[Float64](length=count, fill=0.25)),
                "random_weights_ does not read the assigned values")
        var bkw = Kw()
        bkw.put_int(String("num_features"), 2)
        bn = pb_new(String("BatchNorm1d"), bkw)
        _assign(bn, String("running_mean_"), fl(1.0, 2.0), 2, 0)
        require(same_values(pb_attr(bn, String("running_mean_")), fl(1.0, 2.0)),
                "running_mean_ does not read the assigned values")
    finally:
        pb_free(h)
        if bn != 0:
            pb_free(bn)


def _answers_of_replacement(h: Int, k: Int, query: List[Float32]) raises -> List[Float64]:
    """The old test's queries: transform (and, but for the projection, inverse_transform of it) of the query rows;
    ALS's recommend(userid 1, user_items None, N 5) and similar_items(itemid 2, N 5)."""
    if k == 3:
        var rec = Kw()
        rec.put_int(String("userid"), 1)
        rec.put_none(String("user_items"))  # (required, as implicit's; the old test's recommend(1, None, N=5))
        rec.put_int(String("N"), 5)
        var ranked = _all_values(pb_call_kw(h, String("recommend"), List[Float32](), 0, 0, rec))
        var sim = Kw()
        sim.put_int(String("itemid"), 2)
        sim.put_int(String("N"), 5)
        var more = _all_values(pb_call_kw(h, String("similar_items"), List[Float32](), 0, 0, sim))
        for i in range(len(more)):  # small-loop(a few ids and scores)
            ranked.append(more[i])
        return ranked^
    var t = pb_call(h, String("transform"), query, 40, 6)
    var found =_all_values(t)
    if k != 1:
        var width = len(found) // 40
        var z = List[Float32](capacity=len(found))
        for i in range(len(found)):  # small-loop(the transform's values)
            z.append(Float32(found[i]))
        var back = _all_values(pb_call(h, String("inverse_transform"), z, 40, width))
        for i in range(len(back)):  # small-loop(the round trip's values)
            found.append(back[i])
    return found^


def _leaves_its_inputs(name: String, kw: Kw, keys: List[String], mut block: Block) raises:
    """Function `name` run once on `block`; every array of the block holds the same bytes after the call."""
    var before = List[List[UInt8]]()
    for i in range(len(block.bytes)):  # small-loop(the call's arrays)
        before.append(block.bytes[i].copy())
    _ = fn_call(name, kw, keys, block)
    for i in range(len(before)):  # small-loop(the call's arrays)
        require(same_bytes(block.bytes[i], before[i]), name + " wrote its array " + keys[i])


def check_module_functions_leave_their_inputs() raises:
    """The old test's functions (astro quaternion_to_euler 'ZXZ' and quaternion_slerp, image resize to (3, 4) and
    zoom 0.5, linalg qr mode 'r', metrics accuracy_score of int64 labels): none writes the arrays it was given (the
    header's BORROWED INPUTS)."""
    var failures = Failures()
    failures.ran = 6
    var q: List[Float32] = [0.1, 0.2, 0.3, 0.9, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.70710678, 0.70710678, 0.3, 0.1, 0.4,
                            0.8]
    var square: List[Int] = [4, 4]
    try:
        var b = Block()
        b.f32(q, square)
        var kw = Kw()
        kw.put_text(String("seq"), String("ZXZ"))
        var keys: List[String] = ["q"]
        _leaves_its_inputs(String("astro.quaternion_to_euler"), kw, keys, b)
    except error:
        failures.note(String("astro.quaternion_to_euler"), error)
    try:
        var flipped = List[Float32](capacity=16)
        for r in range(4):  # small-loop(four rows)
            for c in range(4):  # small-loop(four values)
                flipped.append(q[(3 - r) * 4 + c])
        var b = Block()
        b.f32(q, square)
        b.f32(flipped, square)
        var t: List[Float32] = [0.25]
        b.f32(t, List[Int]())
        var keys: List[String] = ["q0", "q1", "t"]
        _leaves_its_inputs(String("astro.quaternion_slerp"), Kw(), keys, b)
    except error:
        failures.note(String("astro.quaternion_slerp"), error)
    var img = List[Float32](capacity=48)
    for i in range(48):  # small-loop(a 6 x 8 image)
        img.append(Float32(i))
    var tall: List[Int] = [6, 8]
    try:
        var b = Block()
        b.f32(img, tall)
        var kw = Kw()
        kw.put_numbers(String("output_shape"), fl(3.0, 4.0))
        var keys: List[String] = ["image"]
        _leaves_its_inputs(String("image.resize"), kw, keys, b)
    except error:
        failures.note(String("image.resize"), error)
    try:
        var b = Block()
        b.f32(img, tall)
        var kw = Kw()
        kw.put_float(String("zoom"), 0.5)
        var keys: List[String] = ["input"]
        _leaves_its_inputs(String("image.zoom"), kw, keys, b)
    except error:
        failures.note(String("image.zoom"), error)
    try:
        var a: List[Float32] = [2.0, 1.0, 1.0, 3.0, 0.5, 0.25]
        var shape: List[Int] = [3, 2]
        var b = Block()
        b.f32(a, shape)
        var kw = Kw()
        kw.put_text(String("mode"), String("r"))
        var keys: List[String] = ["a"]
        _leaves_its_inputs(String("linalg.qr"), kw, keys, b)
    except error:
        failures.note(String("linalg.qr"), error)
    try:
        var y_true: List[Int] = [0, 1, 1, 0, 1]
        var y_pred: List[Int] = [0, 1, 0, 0, 1]
        var five: List[Int] = [5]
        var b = Block()
        b.i64(y_true, five)
        b.i64(y_pred, five)
        var keys: List[String] = ["y_true", "y_pred"]
        _leaves_its_inputs(String("metrics.accuracy_score"), Kw(), keys, b)
    except error:
        failures.note(String("metrics.accuracy_score"), error)
    failures.raise_if_any(String("module functions writing their inputs"))


def test_replaced_centers_answer_the_next_query_and_are_detached() raises:
    check_replaced_centers_answer_the_next_query_and_are_detached()


def test_a_replacement_of_the_same_values_keeps_the_answers() raises:
    check_a_replacement_of_the_same_values_keeps_the_answers()


def test_module_functions_leave_their_inputs() raises:
    check_module_functions_leave_their_inputs()


def test_an_assigned_projection_answers_the_next_transform() raises:
    check_an_assigned_projection_answers_the_next_transform()


def test_assigned_fitted_arrays_are_the_models() raises:
    check_assigned_fitted_arrays_are_the_models()


def test_a_copy_outlives_the_original() raises:
    check_a_copy_outlives_the_original()


def test_inputs_may_change_after_fit() raises:
    check_inputs_may_change_after_fit()


def test_calls_leave_their_inputs() raises:
    check_calls_leave_their_inputs()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
