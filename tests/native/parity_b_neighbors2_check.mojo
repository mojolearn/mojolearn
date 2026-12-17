# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_neighbors2_suite.mojo and its wrapper
# parity_b_neighbors2_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""NEIGHBOURS, LEIDEN, SPARSE TWINS AND SAVED CLUSTER MODELS AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09): old rows
with no successor check (ids of checks-b-work/missing.tsv in brackets), driven by name
(checks/native_tests/parity_b_common.mojo). References are the old tests' hand values or definitions:

  check_leiden_fit_predict       [73] Leiden(random_state=3) on three 4-node blocks: fit_predict == labels_, labels in
                                 0 .. n_communities_ - 1 (both ends used), every community connected in the graph
  check_leiden_csr_twin          [75] modularity (resolution 1), CPM and 'cpm' (0.5): the CSR graph gives the dense
                                 graph's labels (the old (indptr, indices, n) tuple form is a Python container: none
                                 here)
  check_centroid_empty_query     [88] NearestCentroid on four points: predict, decision_function, predict_proba and
                                 predict_log_proba of a supplied (0, 2) X refused in scikit-learn's words
                                 ("ValueError: Found array with 0 sample(s) ...")
  check_saved_cluster_model      [91] GaussianMixture(3, device='cpu') and KMeans(3) on blobs: the loaded model's device
                                 is None, it runs on the library's vendor (the vendor a default construction uses),
                                 and answers one row per query
  check_sparse_twins             [102] SVC, SVR, KernelRidge(rbf), Nystroem, RBFSampler, KNeighborsClassifier,
                                 KNeighborsRegressor, NearestNeighbors, KernelDensity: a CSR fit and CSR / CSC queries
                                 answer the dense twin's bytes (the core densifies exactly: the schema's "densify")
  check_radius_returned          [424] NearestNeighbors(radius=1) on [0, 1, 2, 3]: radius_neighbors() sorted leaves
                                 each point out: indptr [0, 1, 3, 5, 6], indices [1, 0, 2, 1, 3, 2], row 1's
                                 distances [1, 1]; radius_neighbors([0], radius=1.5) -> {0, 1};
                                 radius_neighbors_graph(mode='distance') indptr [0, 1, 3, 5, 6]; the connectivity
                                 graph of X4 holds ten ones
  check_radius_x_none            [427] radius 0.3, outlier_label 'most_frequent': radius_neighbors() rows never hold
                                 their own index; predict(None) answers one value per fitted row (classifier and
                                 regressor)
  check_radius_multi_output      [421] two-output labels: predict (10, 2); one output: 0.5 < score <= 1; the
                                 regressor's score > 0.5
  check_radius_text_labels       [426] text classes 'a', 'b': classes_ ['a', 'b'], predict([1.5]) the index of 'a'
                                 (the core writes class indexes for a text fit; every adapter maps them through
                                 classes_), an outlier label 'z' answered without refusal
  check_radius_fingerprint       [419] metric 'tanimoto' on 60 packed fingerprints (16 bytes each, uint8 rows
                                 as numpy.packbits gives them): predict_proba rows sum to 1 (1e-6)
  check_text_form_after_load     (w22-core) LogisticRegression on text labels given as objects / as a fixed-width
                                 array: classes_' form word and predict's texts kept after a model-file load and after
                                 the loaded state's state blob is loaded
  check_label_dtype_after_load   LogisticRegression on int32 labels 1 / 4, DecisionTreeClassifier on uint8 labels 3 / 7: predict
                                 answers the labels' dtype and values after a model-file load (the file's
                                 classes_dtype member) and after the loaded state's state blob is loaded; was int64

Moved to the function conformance owner (item 2 of the RESULT): [92] estimator.check is the function `check`
(core/schema/functions/check.json), not an estimator method.

Light: at most 240 rows; serial.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.capi_extern import SCHEMA_VALUE_NONE
from mojo_api.capi_extern import MEMBER_I32, MEMBER_U8  # the label dtypes of check_label_dtype_after_load
from native.parity_b_common import (
    Kw, Failures, Sparse, pb_new, pb_new0, pb_free, pb_fit, pb_fit_codes, pb_fit_labels, pb_fit_labels_u8,
    pb_fit_labels_as,
    pb_call_u8, pb_fit_predict,
    pb_fit_text_labels, pb_fit_sparse, pb_call, pb_call_kw, pb_call_sparse, pb_call_rows0_refusal, pb_attr,
    pb_attr_texts, pb_param, pb_save, pb_load, pb_used, pb_fit_text_objects, pb_classes_text_form, pb_state_save,
    pb_state_load, pb_score, pb_field, f64s, det, det_x, fl, same_values,
    same_texts, shown_texts, texts_of, all_close, has_words, shown,
)
from native.parity_b_common import ResultArray


# ---- Leiden [73] [75]

def _blocks() -> List[Float32]:
    """Three 4-node blocks, edge weights 1 + (i + j) % 3 inside a block, one unit edge between consecutive blocks."""
    var n = 12
    var a = List[Float32](length=n * n, fill=Float32(0.0))
    for i in range(n):  # small-loop(fixture)
        for j in range(i + 1, n):  # small-loop(fixture)
            var w = Float32(0.0)
            if i // 4 == j // 4:
                w = Float32(1 + (i + j) % 3)
            elif j == i + 1:
                w = Float32(1.0)
            a[i * n + j] = w
            a[j * n + i] = w
    return a^


def _connected(a: List[Float32], n: Int, labels: List[Float64]) -> Bool:
    """Every community a connected subgraph of `a` (the old `_connected`: a search from its first member)."""
    for c in range(n):  # small-loop(at most n communities)
        var members = List[Int]()
        for i in range(n):  # small-loop(n nodes)
            if labels[i] == Float64(c):
                members.append(i)
        if len(members) == 0:
            continue
        var seen = List[Bool](length=n, fill=False)
        var stack: List[Int] = [members[0]]
        seen[members[0]] = True
        var count = 1
        while len(stack) > 0:
            var u = stack.pop()
            for k in range(len(members)):  # small-loop(a community's members)
                var v = members[k]
                if not seen[v] and a[u * n + v] != 0.0:
                    seen[v] = True
                    count += 1
                    stack.append(v)
        if count != len(members):
            return False
    return True


def check_leiden_fit_predict() raises:
    var a = _blocks()
    var kw = Kw()
    kw.put_int(String("random_state"), 3)
    var h = pb_new(String("Leiden"), kw)
    try:
        var got = pb_fit_predict(h, a, 12, 12, List[Float32]())
        require(same_values(got, pb_attr(h, String("labels_"))), "fit_predict != labels_")
        var count = pb_attr(h, String("n_communities_"))[0]
        var low = 1e300
        var high = -1e300
        for i in range(12):  # small-loop(12 nodes)
            low = min(low, got[i])
            high = max(high, got[i])
        require(low == 0.0 and high == count - 1.0, "labels span " + String(low) + " .. " + String(high)
                + " for " + String(count) + " communities")
        require(_connected(a, 12, got), "a community is not connected")
    finally:
        pb_free(h)


def check_leiden_csr_twin() raises:
    var objectives: List[String] = ["modularity", "CPM", "cpm"]
    for o in range(3):  # small-loop(three objectives)
        var kw = Kw()
        kw.put_float(String("resolution"), 1.0 if o == 0 else 0.5)
        kw.put_text(String("objective_function"), objectives[o])
        var dense = pb_new(String("Leiden"), kw)
        var sparse = pb_new(String("Leiden"), kw)
        try:
            var a = _blocks()
            pb_fit(dense, a, 12, 12, List[Float32]())
            var csr = Sparse(a, 12, 12, False)
            pb_fit_sparse(sparse, csr, List[Float32](), List[Int32](), 0)
            var ld = pb_attr(dense, String("labels_"))
            require(same_values(pb_attr(sparse, String("labels_")), ld), objectives[o] + ": CSR labels differ")
            require(_connected(a, 12, ld), objectives[o] + ": a community is not connected")
        finally:
            pb_free(dense)
            pb_free(sparse)


# ---- NearestCentroid [88]

def check_centroid_empty_query() raises:
    var x: List[Float32] = [-2.0, -1.0, -2.0, 1.0, 2.0, -1.0, 2.0, 1.0]
    var codes: List[Int32] = [0, 0, 1, 1]
    var h = pb_new0(String("NearestCentroid"))
    try:
        pb_fit_codes(h, x, 4, 2, codes, 2)
        var methods: List[String] = ["predict", "decision_function", "predict_proba", "predict_log_proba"]
        for m in range(4):  # small-loop(four methods)
            var said = pb_call_rows0_refusal(h, methods[m], 2)
            # scikit-learn's words for an empty X (check_array's ensure_min_samples, the core's admission); the old
            # door's "X is empty" was its own text
            require(has_words(said, "ValueError") and has_words(said, "0 sample(s)"),
                    methods[m] + " of a (0, 2) X: '" + said + "'")
    finally:
        pb_free(h)


# ---- a saved cluster model loads on the default device [91]

def _blobs() -> List[Float32]:
    """240 x 5: three centres 6 * spread, unit spread noise (the old `blobs`)."""
    var x = List[Float32](capacity=1200)
    for i in range(240):  # small-loop(240 rows)
        var c = i % 3
        for j in range(5):  # small-loop(five features)
            x.append(Float32(6.0 * det(c * 5 + j, 31) + det(i * 5 + j, 33)))
    return x^


def check_saved_cluster_model() raises:
    var x = _blobs()
    var names: List[String] = ["GaussianMixture", "KMeans"]
    for k in range(2):  # small-loop(two classes)
        var kw = Kw()
        kw.put_int(String("n_components" if k == 0 else "n_clusters"), 3)
        kw.put_int(String("random_state"), 0)
        var plain = pb_new(names[k], kw)
        kw.put_text(String("device"), String("cpu"))
        var h = pb_new(names[k], kw)
        var loaded = 0
        try:
            pb_fit(h, x, 240, 5, List[Float32]())
            loaded = pb_load(pb_save(h))
            require(pb_param(loaded, String("device")).kind == SCHEMA_VALUE_NONE, names[k] + " loaded device is not None")
            require(pb_used(loaded)[1] == pb_used(plain)[1], names[k] + " loaded on vendor " + String(pb_used(loaded)[1])
                    + ", the library's is " + String(pb_used(plain)[1]))
            var p = pb_call(loaded, String("predict"), x, 240, 5)
            require(len(f64s(p[0])) == 240, names[k] + " loaded predict is not one per row")
        finally:
            pb_free(plain)
            pb_free(h)
            if loaded != 0:
                pb_free(loaded)


# ---- sparse X is its dense twin [102]

def _sparse_x() -> List[Float32]:
    """120 x 6, about half the cells zero (the old `_data`)."""
    var x = det_x(120, 6, 8)
    for i in range(720):  # small-loop(720 cells)
        if (i * 13) % 4 < 2:
            x[i] = 0.0
    return x^


def _twin_kw(which: Int) -> Kw:
    var kw = Kw()
    if which == 0 or which == 1:
        kw.put_float(String("C"), 0.5)
    elif which == 2:
        kw.put_float(String("alpha"), 1.0)
        kw.put_text(String("kernel"), String("rbf"))
        kw.put_float(String("gamma"), 0.2)
    elif which == 3 or which == 4:
        kw.put_int(String("n_components"), 16)
        kw.put_int(String("random_state"), 1)
    elif which == 5 or which == 6:
        kw.put_int(String("n_neighbors"), 5)
    elif which == 7:
        kw.put_int(String("n_neighbors"), 4)
    else:
        kw.put_float(String("bandwidth"), 0.8)
    return kw^


def _same_answers(a: List[ResultArray], b: List[ResultArray]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a few fields)
        if not same_values(f64s(a[i]), f64s(b[i])):
            return False
    return True


def check_sparse_twins() raises:
    var names: List[String] = [
        "SVC", "SVR", "KernelRidge", "Nystroem", "RBFSampler", "KNeighborsClassifier", "KNeighborsRegressor",
        "NearestNeighbors", "KernelDensity",
    ]
    var probes: List[String] = [
        "decision_function", "predict", "predict", "transform", "transform", "predict", "predict", "kneighbors",
        "score_samples",
    ]
    var x = _sparse_x()
    var yc = List[Int32](capacity=120)
    var yr = List[Float32](capacity=120)
    for i in range(120):  # small-loop(120 rows)
        yc.append(Int32(1) if x[i * 6] > 0.0 else Int32(0))
        yr.append(x[i * 6 + 1] + Float32(0.5) * x[i * 6 + 2])
    var q = List[Float32](capacity=240)
    for i in range(240):  # small-loop(40 query rows)
        q.append(x[i])
    var failures = Failures()
    failures.ran = 9
    for k in range(9):  # small-loop(nine classes)
        var classifier = k == 0 or k == 5
        var regressor = k == 1 or k == 2 or k == 6
        try:
            var dense = pb_new(names[k], _twin_kw(k))
            var sparse = pb_new(names[k], _twin_kw(k))
            try:
                var fit_x = Sparse(x, 120, 6, False)
                if classifier:
                    pb_fit_codes(dense, x, 120, 6, yc, 2)
                    pb_fit_sparse(sparse, fit_x, List[Float32](), yc, 2)
                elif regressor:
                    pb_fit(dense, x, 120, 6, yr)
                    pb_fit_sparse(sparse, fit_x, yr, List[Int32](), 0)
                else:
                    pb_fit(dense, x, 120, 6, List[Float32]())
                    pb_fit_sparse(sparse, fit_x, List[Float32](), List[Int32](), 0)
                var want = pb_call(dense, probes[k], q, 40, 6)
                var csr = Sparse(q, 40, 6, False)
                require(_same_answers(pb_call_sparse(sparse, probes[k], csr), want), "the CSR query differs")
                var csc = Sparse(q, 40, 6, True)
                require(_same_answers(pb_call_sparse(sparse, probes[k], csc), want), "the CSC query differs")
                if k == 0:
                    var p_dense = f64s(pb_call(dense, String("predict"), q, 40, 6)[0])
                    var q2 = Sparse(q, 40, 6, False)
                    require(same_values(f64s(pb_call_sparse(sparse, String("predict"), q2)[0]), p_dense),
                            "the CSR predict differs")
            finally:
                pb_free(dense)
                pb_free(sparse)
        except error:
            failures.note(names[k], error)
    failures.raise_if_any(String("sparse twins"))


# ---- radius neighbours [419] [421] [424] [426] [427]

def _x4() -> List[Float32]:
    var x: List[Float32] = [0.0, 1.0, 2.0, 3.0]
    return x^


def check_radius_returned() raises:
    var kw = Kw()
    kw.put_float(String("radius"), 1.0)
    var h = pb_new(String("NearestNeighbors"), kw)
    try:
        pb_fit(h, _x4(), 4, 1, List[Float32]())
        var sorted_kw = Kw()
        sorted_kw.put_bool(String("sort_results"), True)
        var got = pb_call_kw(h, String("radius_neighbors"), List[Float32](), 0, 0, sorted_kw)
        require(same_values(pb_field(got, String("indptr")), fl(0.0, 1.0, 3.0, 5.0, 6.0)), "indptr "
                + shown(pb_field(got, String("indptr"))))
        require(same_values(pb_field(got, String("indices")), fl(1.0, 0.0, 2.0, 1.0, 3.0, 2.0)), "indices "
                + shown(pb_field(got, String("indices"))))
        var d = pb_field(got, String("distances"))
        require(d[1] == 1.0 and d[2] == 1.0, "row 1's distances " + shown(d))
        var wide = Kw()
        wide.put_float(String("radius"), 1.5)
        wide.put_bool(String("return_distance"), False)
        var zero: List[Float32] = [0.0]
        var only = pb_field(pb_call_kw(h, String("radius_neighbors"), zero, 1, 1, wide), String("indices"))
        require(len(only) == 2 and min(only[0], only[1]) == 0.0 and max(only[0], only[1]) == 1.0,
                "radius 1.5 around 0: " + shown(only))
        var dist_kw = Kw()
        dist_kw.put_text(String("mode"), String("distance"))
        var g = pb_call_kw(h, String("radius_neighbors_graph"), List[Float32](), 0, 0, dist_kw)
        require(same_values(pb_field(g, String("indptr")), fl(0.0, 1.0, 3.0, 5.0, 6.0)), "graph indptr")
        var c = pb_call(h, String("radius_neighbors_graph"), _x4(), 4, 1)
        var ones = pb_field(c, String("data"))
        require(same_values(ones, List[Float64](length=10, fill=1.0)), "connectivity data " + shown(ones))
    finally:
        pb_free(h)


def _rdata() -> List[Float32]:
    """200 x 3 in [0, 1) with row 11 a copy of row 2 (the old `_data`)."""
    var x = List[Float32](capacity=600)
    for i in range(600):  # small-loop(600 cells)
        x.append(Float32((det(i, 7) + 1.0) / 2.0))
    for j in range(3):  # small-loop(three features)
        x[11 * 3 + j] = x[2 * 3 + j]
    return x^


def _rlabels(x: List[Float32]) -> List[Float32]:
    var y = List[Float32](capacity=200)
    for i in range(200):  # small-loop(200 rows)
        y.append(Float32(min(max(Int(x[i * 3] * 3.0), 0), 2)))
    return y^


def _rtarget(x: List[Float32]) -> List[Float32]:
    var t = List[Float32](capacity=200)
    for i in range(200):  # small-loop(200 rows)
        t.append(x[i * 3] + 2.0 * x[i * 3 + 1])
    return t^


def _radius_kw(outlier: Bool) -> Kw:
    var kw = Kw()
    kw.put_float(String("radius"), 0.3)
    if outlier:
        kw.put_text(String("outlier_label"), String("most_frequent"))
    return kw^


def check_radius_x_none() raises:
    var x = _rdata()
    var clf = pb_new(String("RadiusNeighborsClassifier"), _radius_kw(True))
    var reg = pb_new(String("RadiusNeighborsRegressor"), _radius_kw(False))
    try:
        pb_fit_labels(clf, x, 200, 3, _rlabels(x), 1)
        var got = pb_call(clf, String("radius_neighbors"), List[Float32](), 0, 0)
        var indptr = pb_field(got, String("indptr"))
        var indices = pb_field(got, String("indices"))
        for i in range(200):  # small-loop(200 rows)
            for k in range(Int(indptr[i]), Int(indptr[i + 1])):
                require(indices[k] != Float64(i), "row " + String(i) + " holds its own index")
        require(len(f64s(pb_call(clf, String("predict"), List[Float32](), 0, 0)[0])) == 200,
                "the classifier's predict(None) is not one per fitted row")
        pb_fit(reg, x, 200, 3, _rtarget(x))
        require(len(f64s(pb_call(reg, String("predict"), List[Float32](), 0, 0)[0])) == 200,
                "the regressor's predict(None) is not one per fitted row")
    finally:
        pb_free(clf)
        pb_free(reg)


def check_radius_multi_output() raises:
    var x = _rdata()
    var y = _rlabels(x)
    var y2 = List[Float32](capacity=400)
    for i in range(200):  # small-loop(200 rows)
        y2.append(y[i])
        y2.append(Float32(1.0) if x[i * 3 + 1] > 0.5 else Float32(0.0))
    var two = pb_new(String("RadiusNeighborsClassifier"), _radius_kw(True))
    var one = pb_new(String("RadiusNeighborsClassifier"), _radius_kw(True))
    var reg = pb_new(String("RadiusNeighborsRegressor"), _radius_kw(False))
    try:
        pb_fit_labels(two, x, 200, 3, y2, 2)
        var head = List[Float32](capacity=30)
        for i in range(30):  # small-loop(ten rows)
            head.append(x[i])
        require(len(f64s(pb_call(two, String("predict"), head, 10, 3)[0])) == 20, "two-output predict is not 10 x 2")
        pb_fit_labels(one, x, 200, 3, y, 1)
        var s = pb_score(one, x, 200, 3, y)
        require(s > 0.5 and s <= 1.0, "classifier score " + String(s))
        pb_fit(reg, x, 200, 3, _rtarget(x))
        var r = pb_score(reg, x, 200, 3, _rtarget(x))
        require(r > 0.5, "regressor score " + String(r))
    finally:
        pb_free(two)
        pb_free(one)
        pb_free(reg)


def check_radius_text_labels() raises:
    var kw = Kw()
    kw.put_float(String("radius"), 1.0)
    kw.put_text(String("outlier_label"), String("z"))
    var h = pb_new(String("RadiusNeighborsClassifier"), kw)
    try:
        var labels: List[String] = ["a", "a", "b", "b"]
        pb_fit_text_labels(h, _x4(), 4, 1, labels)
        var classes = pb_attr_texts(h, String("classes_"))
        var want: List[String] = ["a", "b"]
        require(same_texts(classes, want), "classes_ " + shown_texts(classes))
        # predict answers the TEXT labels themselves (the core's label RESULT field, lane w14-core), as the old test's
        # list(out) == ["a", "z"]: was read as numbers (the byte of 'a', 97)
        var q: List[Float32] = [1.5, 9.0]
        var got = texts_of(pb_call(h, String("predict"), q, 2, 1)[0])
        var expected: List[String] = ["a", "z"]
        require(same_texts(got, expected), "predict([[1.5], [9.0]]) is not ['a', 'z']: " + shown_texts(got))
    finally:
        pb_free(h)


def _text_form_round(objects: Bool) raises:
    """One fit of LogisticRegression on text labels 'a', 'a', 'b', 'b' (objects or a fixed-width text array), then its
    model file loaded, then the loaded state's state blob (Python's pickle) loaded: classes_' form (word 3) and
    predict's texts are the fit's at every step."""
    var want_form = -1 if objects else 1  # core/member_present.mojo `member_present_text_form`: -1 objects, else fixed
    var shown_form = String("objects") if objects else String("fixed-width")
    var labels: List[String] = ["a", "a", "b", "b"]
    var h = pb_new0(String("LogisticRegression"))
    var loaded = 0
    var pickled = 0
    try:
        if objects:
            pb_fit_text_objects(h, _x4(), 4, 1, labels)
        else:
            pb_fit_text_labels(h, _x4(), 4, 1, labels)
        require(pb_classes_text_form(h) == want_form, shown_form + " fit: classes_ form " + String(pb_classes_text_form(h)))
        var q: List[Float32] = [0.0, 3.0]
        var fitted = texts_of(pb_call(h, String("predict"), q, 2, 1)[0])
        loaded = pb_load(pb_save(h))
        require(pb_classes_text_form(loaded) == want_form, shown_form + " fit, model file loaded: classes_ form "
            + String(pb_classes_text_form(loaded)))
        var back = texts_of(pb_call(loaded, String("predict"), q, 2, 1)[0])
        require(same_texts(back, fitted), "model file loaded: predict " + shown_texts(back) + " vs " + shown_texts(fitted))
        pickled = pb_state_load(pb_state_save(loaded))
        require(pb_classes_text_form(pickled) == want_form, shown_form + " fit, loaded then pickled: classes_ form "
            + String(pb_classes_text_form(pickled)))
    finally:
        if pickled != 0:
            pb_free(pickled)
        if loaded != 0:
            pb_free(loaded)
        pb_free(h)


def check_text_form_after_load() raises:
    # lane w22-core: a model file stores text classes as a list of str whatever their form; the label form is now the
    # file's `classes_objects` mark (core/archive_member_common.mojo ARCHIVE_TEXT_OBJECTS). Was: objects came back as
    # fixed-width text after a model-file load. A fixed-width fit stays fixed-width (no mark, as every older file)
    _text_form_round(True)
    _text_form_round(False)


def _label_dtype_round(name: String, y: List[UInt8], dtype: Int, shown_dtype: String) raises:
    """One fit of `name` on _x4() with numeric labels `y` (their bytes) of dtype word `dtype`, then its model file
    loaded, then the loaded state's state blob loaded: predict's dtype word and values are the fit's at every step.
    The class table of a model file holds int64 words; the dtype is the file's classes_dtype member
    (core/archive_member_common.mojo ARCHIVE_LABELS_DTYPE)."""
    var h = pb_new0(name)
    var loaded = 0
    var pickled = 0
    try:
        pb_fit_labels_as(h, _x4(), 4, 1, y, dtype)
        var q: List[Float32] = [0.0, 3.0]
        var fitted_out = pb_call(h, String("predict"), q, 2, 1)
        var fitted = fitted_out[0].copy()
        require(fitted.dtype == dtype, name + " on " + shown_dtype + " labels: predict dtype word "
            + String(fitted.dtype))
        loaded = pb_load(pb_save(h))
        var back_out = pb_call(loaded, String("predict"), q, 2, 1)
        var back = back_out[0].copy()
        require(back.dtype == dtype, name + " on " + shown_dtype + " labels, model file loaded: predict dtype word "
            + String(back.dtype))
        require(same_values(f64s(back), f64s(fitted)), name + " model file loaded: predict " + shown(f64s(back))
            + " vs " + shown(f64s(fitted)))
        pickled = pb_state_load(pb_state_save(loaded))
        var again_out = pb_call(pickled, String("predict"), q, 2, 1)
        var again = again_out[0].copy()
        require(again.dtype == dtype, name + " on " + shown_dtype + " labels, loaded then pickled: predict dtype word "
            + String(again.dtype))
    finally:
        if pickled != 0:
            pb_free(pickled)
        if loaded != 0:
            pb_free(loaded)
        pb_free(h)


def check_label_dtype_after_load() raises:
    # a model file stores a classifier's numeric classes as int64 words whatever dtype the fit's labels had; the dtype
    # is now the file's `classes_dtype` member. Was: int32 / uint8 labels came back as int64 after a model-file load
    var i32 = List[UInt8]()
    var codes: List[Int] = [1, 1, 4, 4]
    for i in range(4):  # small-loop(four int32 labels, little-endian)
        i32.append(UInt8(codes[i]))
        i32.append(UInt8(0))
        i32.append(UInt8(0))
        i32.append(UInt8(0))
    _label_dtype_round(String("LogisticRegression"), i32, MEMBER_I32, String("int32"))
    var u8: List[UInt8] = [UInt8(3), UInt8(3), UInt8(7), UInt8(7)]
    # DecisionTreeClassifier: a classifier with a model file (mojolearn-randomforest-1); GaussianNB has none
    _label_dtype_round(String("DecisionTreeClassifier"), u8, MEMBER_U8, String("uint8"))


def check_radius_fingerprint() raises:
    # numpy.packbits' uint8 rows, as the old test passed them (the core refuses a float array of fingerprints in the
    # old door's words: they are integer words of bits, never numbers it casts)
    var packed = List[UInt8](capacity=60 * 16)
    var y = List[Float32](capacity=60)
    for i in range(60):  # small-loop(60 fingerprints)
        var parity = 0
        for b in range(16):  # small-loop(16 bytes)
            var byte = 0
            for bit in range(8):  # small-loop(8 bits)
                if det(i * 128 + b * 8 + bit, 41) < -0.8:  # about one bit in ten set
                    byte |= 1 << (7 - bit)
                    if b < 2:
                        parity += 1
            packed.append(UInt8(byte))
        y.append(Float32(parity % 2))
    var kw = Kw()
    kw.put_float(String("radius"), 0.9)
    kw.put_text(String("metric"), String("tanimoto"))
    kw.put_text(String("outlier_label"), String("most_frequent"))
    var h = pb_new(String("RadiusNeighborsClassifier"), kw)
    try:
        pb_fit_labels_u8(h, packed, 60, 16, y)
        var head = List[UInt8](capacity=128)
        for i in range(128):  # small-loop(eight rows)
            head.append(packed[i])
        var proba = f64s(pb_call_u8(h, String("predict_proba"), head, 8, 16)[0])
        var width = len(proba) // 8
        for i in range(8):  # small-loop(eight rows)
            var s = 0.0
            for c in range(width):
                s += proba[i * width + c]
            require(abs(s - 1.0) <= 1e-6, "row " + String(i) + " probabilities sum to " + String(s))
    finally:
        pb_free(h)


def run_checks() raises:
    var failures = Failures()
    failures.ran = 12
    try:
        check_leiden_fit_predict()
    except error:
        failures.note(String("leiden_fit_predict"), error)
    try:
        check_leiden_csr_twin()
    except error:
        failures.note(String("leiden_csr_twin"), error)
    try:
        check_centroid_empty_query()
    except error:
        failures.note(String("centroid_empty_query"), error)
    try:
        check_saved_cluster_model()
    except error:
        failures.note(String("saved_cluster_model"), error)
    try:
        check_sparse_twins()
    except error:
        failures.note(String("sparse_twins"), error)
    try:
        check_radius_returned()
    except error:
        failures.note(String("radius_returned"), error)
    try:
        check_radius_x_none()
    except error:
        failures.note(String("radius_x_none"), error)
    try:
        check_radius_multi_output()
    except error:
        failures.note(String("radius_multi_output"), error)
    try:
        check_radius_text_labels()
    except error:
        failures.note(String("radius_text_labels"), error)
    try:
        check_radius_fingerprint()
    except error:
        failures.note(String("radius_fingerprint"), error)
    try:
        check_text_form_after_load()
    except error:
        failures.note(String("text_form_after_load"), error)
    try:
        check_label_dtype_after_load()
    except error:
        failures.note(String("label_dtype_after_load"), error)
    failures.raise_if_any(String("parity_b neighbors2"))


def test_leiden_fit_predict() raises:
    check_leiden_fit_predict()


def test_leiden_csr_twin() raises:
    check_leiden_csr_twin()


def test_centroid_empty_query() raises:
    check_centroid_empty_query()


def test_saved_cluster_model() raises:
    check_saved_cluster_model()


def test_saved_mixture_keeps_no_seed() raises:
    # random_state=None is saved as -1: a loaded GaussianMixture answered -1, which its own next fit refuses
    var x = det_x(40, 2, 3)
    var mixture = pb_new0(String("GaussianMixture"))
    var loaded = 0
    try:
        pb_fit(mixture, x, 40, 2, List[Float32]())
        loaded = pb_load(pb_save(mixture))
        require(pb_param(loaded, String("random_state")).kind == SCHEMA_VALUE_NONE,
                "a loaded GaussianMixture's random_state is not None")
        pb_fit(loaded, x, 40, 2, List[Float32]())
    finally:
        pb_free(mixture)
        if loaded != 0:
            pb_free(loaded)


def test_sparse_twins() raises:
    check_sparse_twins()


def test_radius_returned() raises:
    check_radius_returned()


def test_radius_x_none() raises:
    check_radius_x_none()


def test_radius_multi_output() raises:
    check_radius_multi_output()


def test_radius_text_labels() raises:
    check_radius_text_labels()


def test_radius_fingerprint() raises:
    check_radius_fingerprint()


def test_text_form_after_load() raises:
    check_text_form_after_load()


def test_label_dtype_after_load() raises:
    check_label_dtype_after_load()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
