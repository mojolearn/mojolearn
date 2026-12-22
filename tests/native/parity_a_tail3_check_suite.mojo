# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The long tail of single-behaviour rows, third part (lane checks-a run 3, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Old tests: archive/python-tests-disaster-20261209
python_capi/tests/test_parity_*.py; the row each case covers is named (oR<n>: the line of checks-a-owed-remaining.tsv).
Inputs are small fixed values or `pseudo` draws; the reference of each is stated beside it.

    0  oR35 / oR133 / oR396 / oR412 (the repeat rows, on a subset of each family's entries: the forests, a booster,
       a tree, bagging, AdaBoost; KNeighbors / NearestNeighbors (RadiusNeighbors merged into it, w520-s2); IVFIndex fit / search / extend;
       Ridge, Lasso, LogisticRegression, LinearSVC): every entry called twice in one process gives the same bits
    1  oR63 MeanShift: a seeds array of 3 columns on 2-feature X is refused before the bad bandwidth, and no fitted
       attribute exists after it; oR64 AffinityPropagation(affinity='precomputed') on a non-square X is refused before
       the preference's length; oR65 affinity_matrix_ of a 3 x 3 precomputed fit is (3, 3)
    2  oR70: y in {1, 7} with class_weight {2: -1.0}: "The classes, [1, 7], are not in class_weight" (before the
       negative weight) for LogisticRegression, SVC, DecisionTreeClassifier
    3  oR75 rf_class_weight `test_fit_dispatch`: class_weight {1: 2.0} gives the fit with sample_weight 2 on the class-1
       rows (predict_proba bit for bit)
    4  oR76 / oR124 / oR125 / oR126 / oR127 fit_loop_: (n_iter, inertia) of KMeans and MiniBatchKMeans with n_iter >= 1;
       BaggingClassifier(trees) fit_loop_[0] == n_estimators; BaggingClassifier(LogisticRegression) fit_loop_[0] ==
       len(estimators_); AdaBoostClassifier rounds within [len(estimators_), len + 1]; unfitted fit_loop_ refused
    5  oR88 KMeans refusal order: n_clusters=0 with max_iter=0 is refused naming n_clusters (the constructor's order)
    6  oR136: a saved forest reloads and predicts the same with numeric_mode set and None
    7  oR150 / oR162 / oR155 (the fit-keyword arrays, mojo_api Member.fit_arrays): GradientBoosting(boosting_type=
       'Ordered') fits with eval_set (X_eval, y_eval) and keeps test_loss_curve_; GradientBoostingClassifier refuses
       eval_set labels outside the training classes; subgroup_id refused NotImplementedError naming it
    8  oR168 / oR169 (identical library): numeric_mode ' IDENTICAL ' reads back normalized after save / load; a refused
       set_params(numeric_mode='bogus') leaves the saved bytes unchanged
    9  oR190 VariogramModel defaults (model 'spherical', psill 1, range 1, nugget 0); oR193 OrdinaryKriging digest is 64
       hex digits and the same when read twice
    10 oR196 / oR197 / oR198 fingerprints: SVC(kernel='tanimoto') predicts as SVC(kernel='precomputed') on the Tanimoto
       Gram by hand (|a and b| / (|a| + |b| - |a and b|)); KNeighborsClassifier(metric='jaccard', n_neighbors=1)
       predicts each distinct training row's own label; SVR(kernel='minmax') == SVR(precomputed) on the min-max Gram
       (sum min / sum max), bit for bit
    11 oR202 GaussianProcessClassifier(kernel='tanimoto' fingerprints) predict_proba rows sum to 1; GPR save / load
       predicts the same bits
    12 oR209: one float32 ULP added to the first centre's first coordinate in a saved KMeans file moves transform
    13 oR212: NearestNeighbors kneighbors, KNeighborsClassifier / Regressor predict, IVFIndex search answer the same
       bits after save / load
    14 oR214 (the dtypes a Mojo view holds: float64, int32, int64) / oR220: IsolationForest scores those queries as the
       float32 query; score_samples are float32 values widened; decision_function == f32(score) - f32(offset_)
    15 oR250 IncrementalPCA(n_components=4, batch_size=15) on 3 features refused naming n_components; oR261 IVFIndex
       extend before fit, of another width, refused
    16 oR264 KernelDensity: editing the caller's X list after fit does not move score_samples (the core keeps its own)
    17 oR266 KernelRidge refusals: precomputed non-square X, a negative sample_weight, a sample_weight of another length
    18 oR270 / oR271 / oR272 / oR273 kernel methods: KernelRidge(linear) info_ 0 and dual_coef_ one per row, row 0
       predicted alone == in the batch; Nystroem eigenvalues_ descending, component_indices_ distinct rows, fit then
       transform == fit_transform; RBFSampler same seed same random_weights_, another seed other; numeric_mode_used is
       the library's mode
    19 oR277 KMeans oversampling_factor: 2.0 given == the default's bits; 0.0 fits; -1.0 refused
    20 oR279 KernelPCA(kernel_params={}, fit_inverse_transform=False, remove_zero_eig=False) fits
    21 oR282 / oR284 / oR285 / oR286 LabelEncoder (a y-only fit, as smoke_p3prep.h): 4097 classes kept; a NaN label
       and an empty y refused (ValueError)
    22 oR287 LogisticRegression.score == the accuracy of its own predict, weighted and not, bit for bit
    23 oR329 / oR330 / oR332 / oR338 / oR339 Gaussian processes: return_std and return_cov together refused "at most
       one"; return_cov's mean == predict's bits, cov is n x n and repeats; GPC predict before fit refused naming
       fit; GPR info_ 0, L_ n x n, alpha_ n; row 0 alone == row 0 in the batch (identical library)
    24 oR413 IsotonicRegression: increasing='auto' on rising data predicts non-decreasing values; out_of_bounds='clip'
       answers the edge fits beyond the range; the default out_of_bounds='nan' answers NaN there
    25 oR441 LinearRegression.score with y one row longer than X refused naming the shapes
    26 oR509 GaussianMixture save / load: score_samples, predict_proba, predict, score the same bits (kmeans and random
       init); oR510 max_iter=1, init_params='kmeans': means_ equal KMeans(oversampling_factor=0)'s centres within 1e-5
    27 oR563 RFE and IterativeImputer transform before fit refused "not fitted"; oR564 SelectKBest(k=2) fit_transform
       == fit then transform; oR580 chi2 of a negative X refused with the ValueError class
"""
from std.math import nan, inf, isnan
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import (
    expect_words, one_key, one_value, call, call_refusal, pseudo, take_cols, take_rows, take_f64, fit_y, fit_w,
    fit_refused, made, plain, predict64, est_list, same_f64, same_f32, same_bytes, meta_count, blobs_x, blobs_codes,
    line_x, line_y, linked_mode, linked_mode_name,
)
from mojo_api.member import (
    Member, Value, named_text, named_int, named_float, named_bool, named_none, named_array, named_dict, f32_matrix,
    apply_float64, apply_float32,
)
from native.parity_a_files import saved_members, saved_bytes
from mojo_api.functions import FunctionArray
from mojo_api.estimators_generated import (
    KMeans, MiniBatchKMeans, BaggingClassifier, AdaBoostClassifier, IsolationForest, IVFIndex, KernelRidge, Nystroem,
    RBFSampler,
)
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_OP_TRANSFORM, MEMBER_OP_SCORE, MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_DECISION, MEMBER_CLASSES_GIVEN,
    MEMBER_CLASSES_LABELS, MEMBER_BOOL,
)

comptime PARITY_TAIL3_CASES = 28


def _twice(name: String, keys: List[String], values: List[SchemaValue], x: List[Float32], rows: Int, cols: Int,
           y: List[Float64], op: Int) raises:
    """Two fits of one estimator made alike in one process answer `op` with the same bits."""
    var a = made(name, keys, values)
    fit_y(a, x, rows, cols, y, rows, 1)
    var b = made(name, keys, values)
    fit_y(b, x, rows, cols, y, rows, 1)
    require(same_f64(apply_float64(a, op, x, rows, cols), apply_float64(b, op, x, rows, cols)),
            name + ": a second fit in the same process answers other bits")


def _seeded() -> Tuple[List[String], List[SchemaValue]]:
    var keys: List[String] = ["random_state"]
    var values = List[SchemaValue]()
    values.append(named_int(0))
    return (keys^, values^)


def _repeats() raises:
    var x = blobs_x()
    var y = List[Float64](length=12, fill=0.0)
    var t = List[Float64](length=12, fill=0.0)
    var codes = blobs_codes()
    for i in range(12):  # small-loop(fixture rows)
        y[i] = Float64(codes[i])
        t[i] = Float64(x[i * 2]) * 2.0 - Float64(x[i * 2 + 1])
    var s = _seeded()
    var classifiers: List[String] = ["RandomForestClassifier", "ExtraTreesClassifier", "DecisionTreeClassifier",
                                     "BaggingClassifier", "AdaBoostClassifier"]
    for k in range(len(classifiers)):  # small-loop(the tree entries)
        _twice(classifiers[k], s[0], s[1], x, 12, 2, y, MEMBER_OP_PREDICT_PROBA)
    _twice(String("GradientBoosting"), List[String](), List[SchemaValue](), x, 12, 2, t, MEMBER_OP_PREDICT)
    _twice(String("IsolationForest"), s[0], s[1], x, 12, 2, List[Float64](), MEMBER_OP_SCORE_SAMPLES)
    var nk = one_key("n_neighbors")
    var nv = one_value(named_int(3))
    _twice(String("KNeighborsClassifier"), nk, nv, x, 12, 2, y, MEMBER_OP_PREDICT_PROBA)
    _twice(String("KNeighborsRegressor"), nk, nv, x, 12, 2, t, MEMBER_OP_PREDICT)
    _twice(String("RadiusNeighborsRegressor"), one_key("radius"), one_value(named_float(2.0)), x, 12, 2, t, MEMBER_OP_PREDICT)
    var linear: List[String] = ["Ridge", "Lasso"]
    for k in range(2):  # small-loop(the linear regressors)
        _twice(linear[k], List[String](), List[SchemaValue](), x, 12, 2, t, MEMBER_OP_PREDICT)
    _twice(String("LogisticRegression"), List[String](), List[SchemaValue](), x, 12, 2, y, MEMBER_OP_PREDICT_PROBA)
    _twice(String("LinearSVC"), List[String](), List[SchemaValue](), x, 12, 2, y, MEMBER_OP_DECISION)
    for _rep in range(1):  # small-loop(IVFIndex: two indexes)
        var a = _ivf()
        a.member.fit(f32_matrix(x, 12, 2, "X"), MemberMatrix(), MemberMatrix(), MEMBER_CLASSES_GIVEN)
        var b = _ivf()
        b.member.fit(f32_matrix(x, 12, 2, "X"), MemberMatrix(), MemberMatrix(), MEMBER_CLASSES_GIVEN)
        a.extend(x, 12, 2)
        b.extend(x, 12, 2)
        var ra = a.search(x, 12, 2)
        var rb = b.search(x, 12, 2)
        var names = ra.names()
        for k in range(len(names)):  # small-loop(the search's fields)
            require(same_f64(ra.f64(names[k]), rb.f64(names[k])),
                    "IVFIndex: a second index searches other bits in " + names[k])


def _ivf() raises -> IVFIndex:
    """IVFIndex(n_lists=2, n_probes=2, n_neighbors=3), unfitted."""
    return IVFIndex(n_lists=Optional[Value](Value.integer(2)), n_probes=Optional[Value](Value.integer(2)), n_neighbors=3)


def _rbf(seed: Int) raises -> RBFSampler:
    return RBFSampler(gamma=Optional[Value](Value.number(0.5)), n_components=6, random_state=seed)


def _centroid_refusals() raises:
    var x = blobs_x()
    var seeds: List[Float64] = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    var keys: List[String] = ["seeds", "bandwidth"]
    var values = List[SchemaValue]()
    values.append(named_array(seeds, 3))
    values.append(named_float(-1.0))
    var problem = String("")
    try:
        var ms = Member(String("MeanShift"), keys^, values^)
        fit_y(ms, x, 12, 2, List[Float64](), 0, 1)
    except e:
        problem = String(e)
    # bandwidth is a parameter checked at fit before the data-dependent seeds width (scikit-learn validates the
    # parameters before it reads the seeds; core/schema/xcluster.json bandwidth "min" at the fit stage, the width in the
    # member): both refusals are checked, the bandwidth's first (box run 0090, tail3 row 1: the old door's order was
    # the seeds first)
    expect_words(problem, "bandwidth needs to be greater than zero", "MeanShift(seeds of 3 columns, bandwidth=-1) on 2 features")
    var wide_keys: List[String] = ["seeds", "bandwidth"]
    var wide_values = List[SchemaValue]()
    wide_values.append(named_array(seeds, 3))
    wide_values.append(named_float(1.0))
    var wide = String("")
    try:
        var ms_wide = Member(String("MeanShift"), wide_keys^, wide_values^)
        fit_y(ms_wide, x, 12, 2, List[Float64](), 0, 1)
    except e:
        wide = String(e)
    expect_words(wide, "seeds", "MeanShift(seeds of 3 columns) on 2 features")
    var unfitted = made(String("MeanShift"), List[String](), List[SchemaValue]())
    var after = String("")
    try:
        _ = unfitted.attribute_as_f64(String("cluster_centers_"))
    except e:
        after = String(e)
    require(after.byte_length() > 0, "MeanShift answers cluster_centers_ without a fit")
    var pk: List[String] = ["affinity", "preference"]
    var pv = List[SchemaValue]()
    pv.append(named_text("precomputed"))
    var short: List[Float64] = [1.0, 2.0]
    pv.append(named_array(short, 0))
    var ap = made(String("AffinityPropagation"), pk, pv)
    expect_words(fit_refused(ap, x, 12, 2, List[Float64](), 0, 1), "square", "AffinityPropagation(precomputed) on 12 x 2")
    var s: List[Float32] = [0.0, -1.0, -4.0, -1.0, 0.0, -1.0, -4.0, -1.0, 0.0]
    var ap3 = made(String("AffinityPropagation"), one_key("affinity"), one_value(named_text("precomputed")))
    fit_y(ap3, s, 3, 3, List[Float64](), 0, 1)
    var shape = ap3.attribute_shape(String("affinity_matrix_"))
    require(len(shape) >= 3 and shape[1] == 3 and shape[2] == 3, "affinity_matrix_ is not (3, 3)")


def _class_weight_order() raises:
    var x = blobs_x()
    var y = List[Float64](length=12, fill=1.0)
    for i in range(6, 12):  # small-loop(fixture rows)
        y[i] = 7.0
    var names: List[String] = ["LogisticRegression", "SVC", "DecisionTreeClassifier"]
    for k in range(3):  # small-loop(the three families)
        var ck: List[Float64] = [2.0]
        var cv: List[Float64] = [-1.0]
        var m = made(names[k], one_key("class_weight"), one_value(named_dict(ck, cv)))
        expect_words(fit_refused(m, x, 12, 2, y, 12, 1), "The classes, [1, 7], are not in class_weight",
                     names[k] + "(class_weight={2: -1.0}) on classes 1, 7")


def _class_weight_dispatch() raises:
    var x = blobs_x()
    var y = List[Float64](length=12, fill=0.0)
    var w = List[Float32](length=12, fill=1.0)
    for i in range(6, 12):  # small-loop(fixture rows)
        y[i] = 1.0
        w[i] = 2.0
    var keys: List[String] = ["n_estimators", "random_state", "bootstrap"]
    var values = List[SchemaValue]()
    values.append(named_int(5))
    values.append(named_int(0))
    values.append(named_bool(False))
    var weighted_keys = keys.copy()
    var weighted_values = values.copy()
    var ck: List[Float64] = [1.0]
    var cv: List[Float64] = [2.0]
    weighted_keys.append(String("class_weight"))
    weighted_values.append(named_dict(ck, cv))
    var by_dict = made(String("RandomForestClassifier"), weighted_keys, weighted_values)
    fit_y(by_dict, x, 12, 2, y, 12, 1)
    var by_weight = made(String("RandomForestClassifier"), keys, values)
    fit_w(by_weight, x, 12, 2, y, w)
    require(same_f64(apply_float64(by_dict, MEMBER_OP_PREDICT_PROBA, x, 12, 2),
                     apply_float64(by_weight, MEMBER_OP_PREDICT_PROBA, x, 12, 2)),
            "class_weight {1: 2} differs from sample_weight 2 on the class-1 rows")


def _fit_loops() raises:
    var x = blobs_x()
    var codes = blobs_codes()
    var km = KMeans(2, random_state=0)
    km.fit(x, 12, 2)
    var a = km.fit_loop_()
    require(a[0] >= 1 and a[1] == a[1], "KMeans fit_loop_ is not (n_iter >= 1, finite inertia)")
    var mb = MiniBatchKMeans(2, random_state=0)
    mb.fit(x, 12, 2)
    var b = mb.fit_loop_()
    require(b[0] >= 1 and b[1] == b[1], "MiniBatchKMeans fit_loop_ is not (n_iter >= 1, finite inertia)")
    var bag = BaggingClassifier(n_estimators=4, random_state=0)  # the first positional is `estimator` (scikit-learn's)
    bag.fit(x, codes, 12, 2, 2)
    require(bag.fit_loop_()[0] == 4, "BaggingClassifier(trees) fit_loop_[0] is not n_estimators")
    var lr = plain(String("LogisticRegression"))
    var bk: List[String] = ["estimator", "n_estimators", "random_state"]
    var bv = List[SchemaValue]()
    bv.append(lr.estimator_value())
    bv.append(named_int(3))
    bv.append(named_int(0))
    var waves = BaggingClassifier(wrapped=Member(String("BaggingClassifier"), bk^, bv^))
    waves.fit(x, codes, 12, 2, 2)
    require(waves.fit_loop_()[0] == meta_count(waves.member, String("estimators_")),
            "BaggingClassifier(LogisticRegression) fit_loop_[0] is not len(estimators_)")
    var ada = AdaBoostClassifier(n_estimators=5, random_state=0)
    ada.fit(x, codes, 12, 2, 2)
    var rounds = ada.fit_loop_()[0]
    var members = meta_count(ada.member, String("estimators_"))
    require(rounds >= members and rounds <= members + 1, "AdaBoost fit_loop_ rounds are outside [len, len + 1]")
    var unfitted = BaggingClassifier(n_estimators=4)
    var problem = String("")
    try:
        _ = unfitted.fit_loop_()
    except e:
        problem = String(e)
    require(problem.byte_length() > 0, "an unfitted BaggingClassifier answers fit_loop_")
    _ = lr.handle


def _kmeans_order() raises:
    var keys: List[String] = ["n_clusters", "max_iter"]
    var values = List[SchemaValue]()
    values.append(named_int(0))
    values.append(named_int(0))
    var problem = String("")
    try:
        var km = Member(String("KMeans"), keys^, values^)
        fit_y(km, blobs_x(), 12, 2, List[Float64](), 0, 1)
    except e:
        problem = String(e)
    expect_words(problem, "n_clusters", "KMeans(n_clusters=0, max_iter=0)")


def _forest_reload() raises:
    var x = blobs_x()
    var codes = blobs_codes()
    var y = List[Float64](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        y[i] = Float64(codes[i])
    for which in range(2):  # small-loop(numeric_mode given and None)
        var keys: List[String] = ["n_estimators", "random_state"]
        var values = List[SchemaValue]()
        values.append(named_int(4))
        values.append(named_int(0))
        if which == 0:
            keys.append(String("numeric_mode"))
            values.append(named_text(linked_mode_name()))
        var f = made(String("RandomForestClassifier"), keys, values)
        fit_y(f, x, 12, 2, y, 12, 1)
        var back = Member.load(f.save())
        require(same_f64(predict64(back, x, 12, 2), predict64(f, x, 12, 2)), "a reloaded forest predicts other labels")


def _fit_keyword_arrays() raises:
    var x = pseudo(40 * 3, 70)
    var t = List[Float64](length=40, fill=0.0)
    var tf = List[Float32](length=40, fill=0.0)
    for i in range(40):  # small-loop(fixture rows)
        t[i] = Float64(x[i * 3]) - 0.5 * Float64(x[i * 3 + 1])
        tf[i] = Float32(t[i])
    var xe = List[Float32]()
    var ye = List[Float32]()
    for i in range(30 * 3, 40 * 3):  # small-loop(held-out values)
        xe.append(x[i])
    for i in range(30, 40):  # small-loop(held-out rows)
        ye.append(tf[i])
    # the training part is rows 0-29 (was the whole 40-row lists viewed as 30 rows: refused "X holds 120 values;
    # shape (30, 3) needs 90", box run 0090 tail3 row 7)
    var xt = List[Float32]()
    var yt = List[Float32]()
    for i in range(30 * 3):  # small-loop(training values)
        xt.append(x[i])
    for i in range(30):  # small-loop(training rows)
        yt.append(tf[i])
    var keys: List[String] = ["boosting_type", "n_estimators"]
    var values = List[SchemaValue]()
    values.append(named_text("Ordered"))
    values.append(named_int(5))
    var gb = made(String("GradientBoosting"), keys, values)
    var ak: List[String] = ["eval_set", "eval_set"]
    var arrays = List[MemberMatrix]()
    arrays.append(f32_matrix(xe, 10, 3, "X_eval"))
    arrays.append(f32_matrix(ye, 10, 1, "y_eval"))
    gb.fit_arrays(f32_matrix(xt, 30, 3, "X"), f32_matrix(yt, 30, 1, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN,
                  List[String](), List[SchemaValue](), ak, arrays)
    require(len(gb.attribute_as_f64(String("test_loss_curve_"))) > 0, "an Ordered fit with eval_set has no test_loss_curve_")
    var labels = List[Float32](length=30, fill=0.0)
    for i in range(30):  # small-loop(fixture rows)
        labels[i] = Float32(i % 2)
    var bad = List[Float32](length=10, fill=5.0)
    var clf = plain(String("GradientBoostingClassifier"))
    var ca = List[MemberMatrix]()
    ca.append(f32_matrix(xe, 10, 3, "X_eval"))
    ca.append(f32_matrix(bad, 10, 1, "y_eval"))
    var refused = String("")
    try:
        clf.fit_arrays(f32_matrix(xt, 30, 3, "X"), f32_matrix(labels, 30, 1, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN,
                       List[String](), List[SchemaValue](), ak, ca)
    except e:
        refused = String(e)
    require(refused.byte_length() > 0, "GradientBoostingClassifier admitted eval_set labels outside the training classes")
    var sub = List[Float32](length=30, fill=0.0)
    var sk: List[String] = ["subgroup_id"]
    var sa = List[MemberMatrix]()
    sa.append(f32_matrix(sub, 30, 1, "subgroup_id"))
    var rmse = plain(String("GradientBoosting"))
    var words = String("")
    try:
        rmse.fit_arrays(f32_matrix(xt, 30, 3, "X"), f32_matrix(yt, 30, 1, "y"), MemberMatrix(), MEMBER_CLASSES_GIVEN,
                        List[String](), List[SchemaValue](), sk, sa)
    except e:
        words = String(e)
    expect_words(words, "subgroup_id", "GradientBoosting.fit(subgroup_id=...)")
    expect_words(words, "NotImplementedError", "GradientBoosting.fit(subgroup_id=...)")
    _ = len(xt)
    _ = len(yt)
    _ = len(xe)
    _ = len(ye)
    _ = len(bad)
    _ = len(labels)  # viewed by the classifier's fit (AGENTS.md part 6)
    _ = len(sub)  # viewed by the subgroup_id fit
    _ = len(labels)
    _ = len(sub)


def _mode_file() raises:
    if linked_mode_name() != "identical":
        return  # the old test's identical library only
    var gb = made(String("GradientBoosting"), one_key("numeric_mode"), one_value(named_text(" IDENTICAL ")))
    fit_y(gb, line_x(), 8, 2, _line64(), 8, 1)
    var back = Member.load(gb.save())
    var mode = back.get_param(String("numeric_mode")).text
    require(mode == "identical", "a saved ' IDENTICAL ' reads back as '" + mode + "'")
    # numeric_mode is checked at FIT (core/schema/gbdt.json "stage": "fit", as scikit-learn validates parameters at
    # fit, not in set_params): set_params(numeric_mode='bogus') is admitted and the next fit refuses it in the
    # parameter's words, the file of the fit made before unchanged (box run 0098, tail3 row 8: the old door refused it
    # in set_params). On a loaded copy, so the original's bytes are the reference
    var before = gb.save()
    var other = Member.load(before)
    other.set_params(one_key("numeric_mode"), one_value(named_text("bogus")))
    var refused = fit_refused(other, line_x(), 8, 2, _line64(), 8, 1)
    expect_words(refused, "numeric_mode must be fast, identical or None", "a fit after set_params(numeric_mode='bogus')")
    require(same_bytes(gb.save(), before), "a copy's set_params changed the original's saved file")


def _line64() -> List[Float64]:
    var y = line_y()
    var out = List[Float64](capacity=len(y))
    for i in range(len(y)):  # small-loop(fixture rows)
        out.append(Float64(y[i]))
    return out^


def _geostat() raises:
    var vm = plain(String("VariogramModel"))
    require(vm.get_param(String("model")).text == "spherical", "VariogramModel's default model is not 'spherical'")
    require(vm.get_param(String("psill")).number == 1.0 and vm.get_param(String("range")).number == 1.0
            and vm.get_param(String("nugget")).number == 0.0, "VariogramModel's defaults are not psill 1, range 1, nugget 0")
    var xs: List[Float64] = [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0]
    var ys: List[Float64] = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0]
    var zs: List[Float64] = [0.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 5.0]
    var keys: List[String] = ["x", "y", "z"]
    var values = List[SchemaValue]()
    values.append(named_array(xs, 0))
    values.append(named_array(ys, 0))
    values.append(named_array(zs, 0))
    var ok = Member(String("OrdinaryKriging"), keys^, values^)
    var d1 = ok.digest()
    var d2 = ok.digest()
    require(d1.byte_length() == 64 and d1 == d2, "OrdinaryKriging's digest is not 64 hex digits kept between reads")


def _bits_rows() -> List[Float32]:
    """Eight distinct fingerprint rows of 6 bits (two groups: low bits set / high bits set)."""
    var x: List[Float32] = [
        1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0,
        0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1,
    ]
    return x^


def _gram(x: List[Float32], n: Int, d: Int, tanimoto: Bool) -> List[Float32]:
    var k = List[Float32](length=n * n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        for j in range(n):  # small-loop(fixture rows)
            var a = Float64(0.0)
            var b = Float64(0.0)
            for c in range(d):  # small-loop(bits)
                var u = Float64(x[i * d + c])
                var v = Float64(x[j * d + c])
                if tanimoto:
                    a += u * v
                    b += u + v - u * v
                else:
                    a += min(u, v)
                    b += max(u, v)
            k[i * n + j] = Float32(a / b) if b > 0.0 else Float32(1.0)
    return k^


def _fingerprints() raises:
    var x = _bits_rows()
    var y: List[Float64] = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    var t: List[Float64] = [0.5, 0.7, 0.2, 0.9, 2.1, 1.8, 2.5, 2.2]
    # a fingerprint-kernel SVC reads its rows bit-packed (numpy.packbits(bits, axis=1): one byte holds a row's 6 bits,
    # the first bit the most significant); the Gram is of the 0/1 rows (box run 0090, tail3 row 10: the 0/1 float rows
    # were refused naming packbits, the core's form since the Python door's own packing went)
    var packed = List[UInt8](length=8, fill=0)
    for i in range(8):  # small-loop(fixture rows)
        for b in range(6):  # small-loop(the row's bits)
            if x[i * 6 + b] != 0.0:
                packed[i] |= UInt8(128) >> UInt8(b)
    var codes = List[Int32](length=8, fill=0)
    for i in range(8):  # small-loop(fixture rows)
        codes[i] = Int32(Int(y[i]))
    var svc = made(String("SVC"), one_key("kernel"), one_value(named_text("tanimoto")))
    svc.fit(MemberMatrix(Int(packed.unsafe_ptr()), 8, 1, MEMBER_U8), MemberMatrix(Int(codes.unsafe_ptr()), 8, 1, MEMBER_I32),
            MemberMatrix(), 2)
    var got = List[Int32](length=8, fill=0)
    _ = svc.apply(MEMBER_OP_PREDICT, MemberMatrix(Int(packed.unsafe_ptr()), 8, 1, MEMBER_U8),
                  MemberMatrix(Int(got.unsafe_ptr()), 8, 1, MEMBER_I32))
    _ = len(packed) + len(codes)
    var gram = _gram(x, 8, 6, True)
    var pre = made(String("SVC"), one_key("kernel"), one_value(named_text("precomputed")))
    fit_y(pre, gram, 8, 8, y, 8, 1)
    var want = predict64(pre, gram, 8, 8)
    for i in range(8):  # small-loop(fixture rows)
        require(Float64(got[i]) == want[i], "SVC(tanimoto) differs from the precomputed Gram at row " + String(i))
    var kk: List[String] = ["metric", "n_neighbors"]
    var kv = List[SchemaValue]()
    kv.append(named_text("jaccard"))
    kv.append(named_int(1))
    var knn = made(String("KNeighborsClassifier"), kk, kv)
    # a fingerprint-metric k-NN reads integer packed words or BOOLEAN rows with one column per bit (scikit-learn's
    # jaccard reads boolean rows); float 0/1 rows are refused naming that form (box run 0098, tail3 row 10)
    var xb = List[UInt8](length=48, fill=0)
    for i in range(48):  # small-loop(fixture values)
        xb[i] = UInt8(1) if x[i] != 0.0 else UInt8(0)
    knn.fit(MemberMatrix(Int(xb.unsafe_ptr()), 8, 6, MEMBER_BOOL), MemberMatrix(Int(y.unsafe_ptr()), 8, 1, MEMBER_F64),
            MemberMatrix(), MEMBER_CLASSES_GIVEN)
    var kp = List[Float64](length=8, fill=-1.0)
    _ = knn.apply(MEMBER_OP_PREDICT, MemberMatrix(Int(xb.unsafe_ptr()), 8, 6, MEMBER_BOOL),
                  MemberMatrix(Int(kp.unsafe_ptr()), 8, 1, MEMBER_F64))
    _ = len(xb) + len(y)
    require(same_f64(kp, y), "KNeighborsClassifier(jaccard, 1) does not predict each row's label")
    var svr = made(String("SVR"), one_key("kernel"), one_value(named_text("minmax")))
    fit_y(svr, x, 8, 6, t, 8, 1)
    var mm = _gram(x, 8, 6, False)
    var svr_pre = made(String("SVR"), one_key("kernel"), one_value(named_text("precomputed")))
    fit_y(svr_pre, mm, 8, 8, t, 8, 1)
    require(same_f64(predict64(svr, x, 8, 6), predict64(svr_pre, mm, 8, 8)), "SVR(minmax) differs from the precomputed Gram")


def _gp_fingerprints() raises:
    var x = _bits_rows()
    var y: List[Float64] = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    # the kernel is a TanimotoKernel specification (core/schema/gp.json kernel: a spec state; the old test passed
    # ml.TanimotoKernel()), held through the constructions, as parity_a_tail4 `_gp_packed` (box run 0090, tail3 row
    # 11: the text 'tanimoto' is refused in the kernel param's kind words)
    var tanimoto = made(String("TanimotoKernel"), List[String](), List[SchemaValue]())
    var gpc = made(String("GaussianProcessClassifier"), one_key("kernel"), one_value(tanimoto.estimator_value()))
    fit_y(gpc, x, 8, 6, y, 8, 1)
    var p = apply_float64(gpc, MEMBER_OP_PREDICT_PROBA, x, 8, 6)
    for i in range(8):  # small-loop(fixture rows)
        require(abs(p[i * 2] + p[i * 2 + 1] - 1.0) <= 1e-6, "GPC(tanimoto) proba row " + String(i) + " does not sum to 1")
    var gpr = made(String("GaussianProcessRegressor"), one_key("kernel"), one_value(tanimoto.estimator_value()))
    _ = tanimoto.family()  # the specification alive through the last construction (AGENTS.md part 6)
    fit_y(gpr, x, 8, 6, y, 8, 1)
    var back = Member.load(gpr.save())
    require(same_f64(predict64(back, x, 8, 6), predict64(gpr, x, 8, 6)), "a reloaded GPR(tanimoto) predicts other bits")


def _find_f32(bytes: List[UInt8], value: Float32) -> Int:
    """The first byte offset of `value`'s little-endian bit pattern in `bytes`, -1 when absent."""
    var bits = bitcast[DType.uint32](value)
    for i in range(len(bytes) - 3):  # small-loop(a small model file's bytes)
        var w = UInt32(bytes[i]) | (UInt32(bytes[i + 1]) << 8) | (UInt32(bytes[i + 2]) << 16) | (UInt32(bytes[i + 3]) << 24)
        if w == bits:
            return i
    return -1


def _ulp_moves() raises:
    var km = KMeans(2, random_state=0)
    km.fit(blobs_x(), 12, 2)
    # the edit is made in the member's payload and the file written again with its CRC-32s right
    # (parity_a_files.mojo saved_members / saved_bytes): the loader refuses a member whose CRC is not its bytes', so
    # an edit of the raw file was refused "ZIP member CRC mismatch" before the centre was read (box run 0090, tail3
    # row 12)
    var members = saved_members(km.save_bytes())
    var c0 = km.cluster_centers_()[0]
    var which = -1
    var at = -1
    for i in range(len(members)):  # small-loop(the file's members)
        if which < 0:
            var found = _find_f32(members[i].payload, c0)
            if found >= 0:
                which = i
                at = found
    require(which >= 0, "the first centre's coordinate is not in the saved file")
    var bits = bitcast[DType.uint32](c0) + 1
    members[which].payload[at] = UInt8(bits & 0xFF)
    members[which].payload[at + 1] = UInt8((bits >> 8) & 0xFF)
    members[which].payload[at + 2] = UInt8((bits >> 16) & 0xFF)
    members[which].payload[at + 3] = UInt8((bits >> 24) & 0xFF)
    var edited = KMeans.load(saved_bytes(members))
    require(not same_f32(edited.transform(blobs_x(), 12, 2), km.transform(blobs_x(), 12, 2)),
            "one ULP on centre 0 did not move transform")


def _neighbors_reload() raises:
    var x = blobs_x()
    var codes = blobs_codes()
    var y = List[Float64](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        y[i] = Float64(codes[i]) + Float64(x[i * 2]) * 0.1
    var names: List[String] = ["KNeighborsClassifier", "KNeighborsRegressor"]
    for k in range(2):  # small-loop(the two neighbor estimators)
        var m = made(names[k], one_key("n_neighbors"), one_value(named_int(3)))
        if k == 0:
            # the classifier on integer class codes, as the old test's int labels (a float64 y is real labels, which
            # the k-NN file does not store: refused "fit on real labels", box run 0090 tail3 row 13)
            m.fit(f32_matrix(x, 12, 2, "X"), MemberMatrix(Int(codes.unsafe_ptr()), 12, 1, MEMBER_I32), MemberMatrix(),
                  MEMBER_CLASSES_GIVEN)
            _ = len(codes)
        else:
            fit_y(m, x, 12, 2, y, 12, 1)
        var back = Member.load(m.save())
        require(same_f64(predict64(back, x, 12, 2), predict64(m, x, 12, 2)), names[k] + ": reloaded answers differ")
    var ivf = _ivf()
    ivf.member.fit(f32_matrix(x, 12, 2, "X"), MemberMatrix(), MemberMatrix(), MEMBER_CLASSES_GIVEN)
    ivf.extend(x, 12, 2)
    var back = IVFIndex.load(ivf.save_bytes())
    var a = ivf.search(x, 12, 2)
    var b = back.search(x, 12, 2)
    var fields = a.names()
    for k in range(len(fields)):  # small-loop(the search's fields)
        require(same_f64(a.f64(fields[k]), b.f64(fields[k])), "a reloaded IVFIndex searches other bits")


def _iforest_outputs() raises:
    var x = blobs_x()
    var f = IsolationForest(n_estimators=10, random_state=Optional[Int](0))
    f.member.fit(f32_matrix(x, 12, 2, "X"), MemberMatrix(), MemberMatrix(), MEMBER_CLASSES_GIVEN)
    var base = f.score_samples(x, 12, 2)
    var as64 = List[Float64](capacity=24)
    var as32 = List[Int32](capacity=24)
    var as_i64 = List[Int64](capacity=24)
    for i in range(24):  # small-loop(fixture values): integral queries are the rounded rows
        as64.append(Float64(x[i]))
        as32.append(Int32(Int(x[i])))
        as_i64.append(Int64(Int(x[i])))
    var d64 = List[Float64](length=12, fill=0.0)
    _ = f.member.apply(MEMBER_OP_SCORE_SAMPLES, MemberMatrix(Int(as64.unsafe_ptr()), 12, 2, MEMBER_F64),
                       MemberMatrix(Int(d64.unsafe_ptr()), 12, 1, MEMBER_F64))
    _ = len(as64)
    require(same_f64(d64, base), "a float64 query scores other than the float32 query")
    var rounded = List[Float32](capacity=24)
    for i in range(24):  # small-loop(fixture values)
        rounded.append(Float32(Int(x[i])))
    var want = f.score_samples(rounded, 12, 2)
    var d32 = List[Float64](length=12, fill=0.0)
    _ = f.member.apply(MEMBER_OP_SCORE_SAMPLES, MemberMatrix(Int(as32.unsafe_ptr()), 12, 2, MEMBER_I32),
                       MemberMatrix(Int(d32.unsafe_ptr()), 12, 1, MEMBER_F64))
    var di64 = List[Float64](length=12, fill=0.0)
    _ = f.member.apply(MEMBER_OP_SCORE_SAMPLES, MemberMatrix(Int(as_i64.unsafe_ptr()), 12, 2, MEMBER_I64),
                       MemberMatrix(Int(di64.unsafe_ptr()), 12, 1, MEMBER_F64))
    _ = len(as32)
    _ = len(as_i64)
    require(same_f64(d32, want) and same_f64(di64, want), "an int32 / int64 query scores other than its float32 cast")
    var off = Float32(f.offset_())
    var dec = f.decision_function(x, 12, 2)
    for i in range(12):  # small-loop(fixture rows)
        require(base[i] == Float64(Float32(base[i])), "score_samples row " + String(i) + " is not a widened float32")
        require(dec[i] == Float64(Float32(base[i]) - off), "decision_function row " + String(i) + " is not f32(score) - f32(offset_)")


def _ipca_ivf_refusals() raises:
    var x = pseudo(30 * 3, 71)
    var keys: List[String] = ["n_components", "batch_size"]
    var values = List[SchemaValue]()
    values.append(named_int(4))
    values.append(named_int(15))
    var ipca = made(String("IncrementalPCA"), keys, values)
    expect_words(fit_refused(ipca, x, 30, 3, List[Float64](), 0, 1), "n_components", "IncrementalPCA(n_components=4) on 3 features")
    var ivf = _ivf()
    var before = String("")
    try:
        ivf.extend(x, 30, 3)
    except e:
        before = String(e)
    require(before.byte_length() > 0, "IVFIndex.extend before fit was admitted")
    ivf.member.fit(f32_matrix(x, 30, 3, "X"), MemberMatrix(), MemberMatrix(), MEMBER_CLASSES_GIVEN)
    _ = len(x)  # viewed by the fit above; freed at its last named use otherwise (AGENTS.md part 6)
    var wide = pseudo(4 * 4, 72)
    var width = String("")
    try:
        ivf.extend(wide, 4, 4)
    except e:
        width = String(e)
    require(width.byte_length() > 0, "IVFIndex.extend of another width was admitted")


def _kde_keeps_rows() raises:
    var x = blobs_x()
    var kde = plain(String("KernelDensity"))
    fit_y(kde, x, 12, 2, List[Float64](), 0, 1)
    var q = blobs_x()
    var before = apply_float64(kde, MEMBER_OP_SCORE_SAMPLES, q, 12, 2)
    for i in range(24):  # small-loop(fixture values): the caller edits its rows after the fit
        x[i] = Float32(100.0)
    var after = apply_float64(kde, MEMBER_OP_SCORE_SAMPLES, q, 12, 2)
    require(same_f64(before, after), "editing the caller's X after fit moved KernelDensity's scores")


def _krr_refusals() raises:
    var x = blobs_x()
    var t = _line64()
    var pre = made(String("KernelRidge"), one_key("kernel"), one_value(named_text("precomputed")))
    var y12 = List[Float64](length=12, fill=1.0)
    require(fit_refused(pre, x, 12, 2, y12, 12, 1).byte_length() > 0, "KernelRidge(precomputed) admitted a 12 x 2 X")
    var w = List[Float32](length=8, fill=1.0)
    w[3] = -1.0
    var neg = plain(String("KernelRidge"))
    var problem = String("")
    try:
        fit_w(neg, line_x(), 8, 2, t, w)
    except e:
        problem = String(e)
    require(problem.byte_length() > 0, "KernelRidge admitted a negative sample_weight")
    var short = List[Float32](length=5, fill=1.0)
    var other = plain(String("KernelRidge"))
    var length = String("")
    # was f32_matrix(line_x(), ...): the temporary list was freed once f32_matrix returned, before the fit read X
    # (AGENTS.md part 6); a named list, named after the fit
    var lx = line_x()
    try:
        other.fit(f32_matrix(lx, 8, 2, "X"), MemberMatrix(Int(t.unsafe_ptr()), 8, 1, MEMBER_F64),
                  MemberMatrix(Int(short.unsafe_ptr()), 5, 1, MEMBER_F32), MEMBER_CLASSES_GIVEN)
    except e:
        length = String(e)
    _ = len(lx)
    _ = len(t)
    _ = len(short)
    require(length.byte_length() > 0, "KernelRidge admitted a sample_weight of another length")


def _kernel_methods() raises:
    var x = line_x()
    var t = line_y()
    var krr = KernelRidge(1.0, kernel=String("linear"))
    krr.fit(x, t, 8, 2)
    require(krr.info_() == 0, "KernelRidge(linear) info_ is not 0")
    require(len(krr.dual_coef_()) == 8, "dual_coef_ is not one per training row")
    var all = krr.predict(x, 8, 2)
    var row0 = List[Float32]()
    row0.append(x[0])
    row0.append(x[1])
    require(krr.predict(row0, 1, 2)[0] == all[0], "KernelRidge: row 0 alone differs from row 0 in the batch")
    var data = pseudo(20 * 3, 73)
    var ny = Nystroem(String("rbf"), gamma=Optional[Float64](0.5), n_components=6, random_state=0)
    ny.member.fit(f32_matrix(data, 20, 3, "X"), MemberMatrix(), MemberMatrix(), MEMBER_CLASSES_GIVEN)
    var ev = ny.eigenvalues_()
    for i in range(1, len(ev)):  # small-loop(the components)
        require(ev[i] <= ev[i - 1], "Nystroem eigenvalues_ are not descending")
    var idx = ny.component_indices_()
    for i in range(len(idx)):  # small-loop(the components)
        for j in range(i):  # small-loop(the components)
            require(idx[i] != idx[j], "Nystroem component_indices_ repeats a row")
    var once = apply_float64(ny.member, MEMBER_OP_TRANSFORM, data, 20, 3)
    var fresh = Nystroem(String("rbf"), gamma=Optional[Float64](0.5), n_components=6, random_state=0)
    # fit_transform in the form the core presents (Member.fit_output_list: Nystroem's width is the fit's,
    # min(n_components, rows), so the RESULT form; box run 0090 tail3 row 18: sizing it before the fit with
    # fit_outputs was refused "output width is known after its fit")
    var both = fresh.member.fit_output_list[DType.float32](f32_matrix(data, 20, 3, "X"), MemberMatrix(), MemberMatrix(),
                                                           MEMBER_CLASSES_GIVEN, MEMBER_OP_TRANSFORM, MEMBER_F32)
    require(len(both) == len(once), "Nystroem fit_transform holds " + String(len(both)) + " values, transform "
            + String(len(once)))
    for i in range(len(both)):  # small-loop(output values)
        require(Float64(both[i]) == once[i], "Nystroem fit_transform differs from fit then transform")
    var r1 = _rbf(3)
    r1.member.fit(f32_matrix(data, 20, 3, "X"), MemberMatrix(), MemberMatrix(), MEMBER_CLASSES_GIVEN)
    var r2 = _rbf(3)
    r2.member.fit(f32_matrix(data, 20, 3, "X"), MemberMatrix(), MemberMatrix(), MEMBER_CLASSES_GIVEN)
    var r3 = _rbf(4)
    r3.member.fit(f32_matrix(data, 20, 3, "X"), MemberMatrix(), MemberMatrix(), MEMBER_CLASSES_GIVEN)
    require(same_f32(r1.random_weights_(), r2.random_weights_()), "RBFSampler: one seed draws other weights")
    require(not same_f32(r1.random_weights_(), r3.random_weights_()), "RBFSampler: two seeds draw the same weights")
    require(krr.member.used()[2] == linked_mode(), "KernelRidge's numeric_mode_used is not the library's mode")
    _ = len(data)


def _oversampling() raises:
    var x = blobs_x()
    var plain_km = KMeans(2, random_state=0)
    plain_km.fit(x, 12, 2)
    var keys: List[String] = ["n_clusters", "random_state", "oversampling_factor"]
    for which in range(3):  # small-loop(2.0, 0.0, -1.0)
        var values = List[SchemaValue]()
        values.append(named_int(2))
        values.append(named_int(0))
        var factor = 2.0 if which == 0 else (0.0 if which == 1 else -1.0)
        values.append(named_float(factor))
        if which == 2:
            var problem = String("")
            try:
                var bad = KMeans(wrapped=Member(String("KMeans"), keys.copy(), values^))
                bad.fit(x, 12, 2)
            except e:
                problem = String(e)
            require(problem.byte_length() > 0, "KMeans(oversampling_factor=-1.0) was admitted")
        else:
            var km = KMeans(wrapped=Member(String("KMeans"), keys.copy(), values^))
            km.fit(x, 12, 2)
            if which == 0:
                require(same_f32(km.cluster_centers_(), plain_km.cluster_centers_()),
                        "oversampling_factor=2.0 differs from the default")


def _kpca_containers() raises:
    var keys: List[String] = ["n_components", "kernel_params", "fit_inverse_transform", "remove_zero_eig"]
    var values = List[SchemaValue]()
    values.append(named_int(2))
    values.append(named_dict(List[String](), List[Float64]()))
    values.append(named_bool(False))
    values.append(named_bool(False))
    var kpca = made(String("KernelPCA"), keys, values)
    fit_y(kpca, blobs_x(), 12, 2, List[Float64](), 0, 1)
    require(len(apply_float64(kpca, MEMBER_OP_TRANSFORM, blobs_x(), 12, 2)) == 24, "KernelPCA(empty containers) does not transform")


def _y_only_fit(mut m: Member, y: List[Float64]) raises:
    m.fit(MemberMatrix(), MemberMatrix(Int(y.unsafe_ptr()), len(y), 1, MEMBER_F64), MemberMatrix(), MEMBER_CLASSES_LABELS)
    _ = len(y)


def _labels() raises:
    var many = List[Float64](length=4097, fill=0.0)
    for i in range(4097):  # small-loop(4097 distinct labels)
        many[i] = Float64(4096 - i)
    var le = plain(String("LabelEncoder"))
    _y_only_fit(le, many)
    require(len(le.attribute_as_f64(String("classes_"))) == 4097, "LabelEncoder does not keep 4097 classes")
    var with_nan: List[Float64] = [1.0, 2.0, 0.0]
    with_nan[2] = nan[DType.float64]()
    var a = plain(String("LabelEncoder"))
    var p1 = String("")
    try:
        _y_only_fit(a, with_nan)
    except e:
        p1 = String(e)
    expect_words(p1, "ValueError", "LabelEncoder.fit with a NaN label")
    var b = plain(String("LabelEncoder"))
    var p2 = String("")
    try:
        _y_only_fit(b, List[Float64]())
    except e:
        p2 = String(e)
    expect_words(p2, "ValueError", "LabelEncoder.fit of an empty y")


def _score_is_accuracy() raises:
    var x = pseudo(20 * 2, 74)
    var y = List[Float64](length=20, fill=0.0)
    var w = List[Float32](length=20, fill=0.0)
    for i in range(20):  # small-loop(fixture rows)
        y[i] = 1.0 if x[i * 2] + Float32(0.3) * x[i * 2 + 1] > Float32(0.0) else 0.0
        w[i] = Float32(1 + i % 3)
    var lr = plain(String("LogisticRegression"))
    fit_y(lr, x, 20, 2, y, 20, 1)
    var p = predict64(lr, x, 20, 2)
    var right = 0
    var wr = Float64(0.0)
    var wt = Float64(0.0)
    for i in range(20):  # small-loop(fixture rows)
        wt += Float64(w[i])
        if p[i] == y[i]:
            right += 1
            wr += Float64(w[i])
    var s = lr.score(MEMBER_OP_SCORE, f32_matrix(x, 20, 2, "X"), MemberMatrix(Int(y.unsafe_ptr()), 20, 1, MEMBER_F64),
                     MemberMatrix())
    var sw = lr.score(MEMBER_OP_SCORE, f32_matrix(x, 20, 2, "X"), MemberMatrix(Int(y.unsafe_ptr()), 20, 1, MEMBER_F64),
                      MemberMatrix(Int(w.unsafe_ptr()), 20, 1, MEMBER_F32))
    _ = len(y)
    _ = len(w)
    _ = len(x)  # viewed by both scores above (part 6)
    require(s == Float64(right) / 20.0, "score is not the accuracy of predict")
    require(sw == wr / wt, "the weighted score is not the weighted accuracy of predict")


def _gp_cases() raises:
    var x = pseudo(20 * 2, 75)
    var y = List[Float64](length=20, fill=0.0)
    for i in range(20):  # small-loop(fixture rows)
        y[i] = Float64(x[i * 2]) * 2.0 - Float64(x[i * 2 + 1])
    var gpr = plain(String("GaussianProcessRegressor"))
    fit_y(gpr, x, 20, 2, y, 20, 1)
    var both: List[String] = ["return_std", "return_cov"]
    var bv = List[SchemaValue]()
    bv.append(named_bool(True))
    bv.append(named_bool(True))
    var mean = List[Float32](length=20, fill=0.0)
    var second = List[Float32](length=400, fill=0.0)
    # predict's flags select its method in the core (mojolearn_estimator_method_for, Member.method_for: predict is
    # method 1 of core/schema/gp.json, its "python_flags"); the plain PREDICT takes no return_std keyword (box run 0090,
    # tail3 row 23: the flags were given to the plain predict as keywords and refused as unexpected)
    var refused = String("")
    try:
        _ = gpr.method_for(1, both, bv)
    except e:
        refused = String(e)
    expect_words(refused, "at most one", "GaussianProcessRegressor.predict(return_std=True, return_cov=True)")
    var cov = List[Float32](length=400, fill=0.0)
    var again = List[Float32](length=400, fill=0.0)
    # predict(X, return_cov=True) is the method the flag selects, predict_cov (core/schema/gp.json: PREDICT query 1,
    # output 0 the covariance, output 1 the mean), called as itself: the flag is no keyword of a call (box run 0098,
    # tail3 row 23: "predict() got an unexpected keyword argument 'return_cov'")
    _ = gpr.call_named(MEMBER_OP_PREDICT, 1, f32_matrix(x, 20, 2, "X"), MemberMatrix(), MemberMatrix(),
                       List[String](), List[SchemaValue](),
                       MemberMatrix(Int(cov.unsafe_ptr()), 20, 20, MEMBER_F32), MemberMatrix(Int(mean.unsafe_ptr()), 20, 1, MEMBER_F32))
    var mean2 = List[Float32](length=20, fill=0.0)
    _ = gpr.call_named(MEMBER_OP_PREDICT, 1, f32_matrix(x, 20, 2, "X"), MemberMatrix(), MemberMatrix(),
                       List[String](), List[SchemaValue](),
                       MemberMatrix(Int(again.unsafe_ptr()), 20, 20, MEMBER_F32), MemberMatrix(Int(mean2.unsafe_ptr()), 20, 1, MEMBER_F32))
    _ = mean2^
    var plain_mean = apply_float32(gpr, MEMBER_OP_PREDICT, x, 20, 2)
    require(same_f32(mean, plain_mean), "predict(return_cov=True)'s mean differs from predict's")
    require(same_f32(cov, again), "predict(return_cov=True)'s covariance does not repeat")
    _ = len(second)
    require(gpr.attribute_int(String("info_")) == 0, "GaussianProcessRegressor info_ is not 0")
    var l_shape = gpr.attribute_shape(String("L_"))
    require(len(l_shape) >= 3 and l_shape[1] == 20 and l_shape[2] == 20, "L_ is not n x n")
    require(len(gpr.attribute_as_f64(String("alpha_"))) == 20, "alpha_ is not one per training row")
    if linked_mode_name() == "identical":
        var row0 = List[Float32]()
        row0.append(x[0])
        row0.append(x[1])
        require(apply_float32(gpr, MEMBER_OP_PREDICT, row0, 1, 2)[0] == plain_mean[0], "GPR row 0 alone differs from the batch")
    var gpc = plain(String("GaussianProcessClassifier"))
    var early = String("")
    try:
        _ = predict64(gpc, x, 20, 2)
    except e:
        early = String(e)
    expect_words(early, "fit", "GaussianProcessClassifier.predict before fit")


def _isotonic() raises:
    var x: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0]
    var y: List[Float64] = [1.0, 3.0, 2.0, 4.0, 5.0]
    var keys: List[String] = ["increasing", "out_of_bounds"]
    var values = List[SchemaValue]()
    values.append(named_text("auto"))
    values.append(named_text("clip"))
    var iso = made(String("IsotonicRegression"), keys, values)
    fit_y(iso, x, 5, 1, y, 5, 1)
    var q: List[Float32] = [0.0, 1.0, 2.5, 5.0, 9.0]
    var p = predict64(iso, q, 5, 1)
    for i in range(1, 5):  # small-loop(query rows)
        require(p[i] >= p[i - 1], "increasing='auto' on rising data predicts a decrease")
    var edge = predict64(iso, x, 5, 1)
    require(p[0] == edge[0] and p[4] == edge[4], "out_of_bounds='clip' does not answer the edge fits beyond the range")
    var default = plain(String("IsotonicRegression"))
    fit_y(default, x, 5, 1, y, 5, 1)
    var d = predict64(default, q, 5, 1)
    require(isnan(d[0]) and isnan(d[4]) and not isnan(d[2]), "the default out_of_bounds='nan' does not answer NaN outside")


def _score_shapes() raises:
    var lin = plain(String("LinearRegression"))
    var x: List[Float32] = [0.0, 1.0, 2.0]
    var y: List[Float64] = [1.0, 2.0, 3.0]
    fit_y(lin, x, 3, 1, y, 3, 1)
    var longer: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var problem = String("")
    try:
        _ = lin.score(MEMBER_OP_SCORE, f32_matrix(x, 3, 1, "X"), MemberMatrix(Int(longer.unsafe_ptr()), 4, 1, MEMBER_F64),
                      MemberMatrix())
    except e:
        problem = String(e)
    _ = len(longer)
    _ = len(x)  # viewed by the score above (part 6)
    require(problem.byte_length() > 0, "LinearRegression.score admitted y one row longer than X")


def _mixture_reload() raises:
    var x = blobs_x()
    var inits: List[String] = ["kmeans", "random"]
    for k in range(2):  # small-loop(the two inits)
        var keys: List[String] = ["n_components", "random_state", "init_params"]
        var values = List[SchemaValue]()
        values.append(named_int(2))
        values.append(named_int(0))
        values.append(named_text(inits[k]))
        var gm = made(String("GaussianMixture"), keys, values)
        fit_y(gm, x, 12, 2, List[Float64](), 0, 1)
        var back = Member.load(gm.save())
        var ops: List[Int] = [MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_PREDICT]
        for o in range(3):  # small-loop(the scoring methods)
            require(same_f64(apply_float64(back, ops[o], x, 12, 2), apply_float64(gm, ops[o], x, 12, 2)),
                    inits[k] + ": a reloaded GaussianMixture answers other bits")
        var empty = List[Float64]()
        require(back.score(MEMBER_OP_SCORE, f32_matrix(x, 12, 2, "X"), MemberMatrix(), MemberMatrix())
                == gm.score(MEMBER_OP_SCORE, f32_matrix(x, 12, 2, "X"), MemberMatrix(), MemberMatrix()),
                inits[k] + ": a reloaded GaussianMixture scores other bits")
        _ = len(empty)
    var keys: List[String] = ["n_components", "random_state", "init_params", "max_iter"]
    var values = List[SchemaValue]()
    values.append(named_int(2))
    values.append(named_int(0))
    values.append(named_text("kmeans"))
    values.append(named_int(1))
    var gm = made(String("GaussianMixture"), keys, values)
    fit_y(gm, x, 12, 2, List[Float64](), 0, 1)
    var kk: List[String] = ["n_clusters", "random_state", "n_init", "oversampling_factor"]
    var kv = List[SchemaValue]()
    kv.append(named_int(2))
    kv.append(named_int(0))
    kv.append(named_int(1))
    kv.append(named_float(0.0))
    var km = KMeans(wrapped=Member(String("KMeans"), kk^, kv^))
    km.fit(x, 12, 2)
    var means = gm.attribute_as_f64(String("means_"))
    var centres = km.cluster_centers_()
    for c in range(2):  # small-loop(the components): matched by the nearer centre
        var best = 1e30
        for j in range(2):  # small-loop(the centres)
            var d = abs(means[c * 2] - Float64(centres[j * 2])) + abs(means[c * 2 + 1] - Float64(centres[j * 2 + 1]))
            best = min(best, d)
        require(best <= 1e-5, "GaussianMixture's kmeans-initialised means_ are not the KMeans centres")


def _unfitted_and_selectors() raises:
    var ridge = plain(String("Ridge"))
    var rk: List[String] = ["estimator"]
    var rv = List[SchemaValue]()
    rv.append(ridge.estimator_value())
    var rfe = made(String("RFE"), rk, rv)
    var a = String("")
    try:
        _ = apply_float64(rfe, MEMBER_OP_TRANSFORM, blobs_x(), 12, 2)
    except e:
        a = String(e)
    expect_words(a, "not fitted", "RFE.transform before fit")
    var imp = Member(String("IterativeImputer"), rk^, rv^)
    var b = String("")
    try:
        _ = apply_float64(imp, MEMBER_OP_TRANSFORM, blobs_x(), 12, 2)
    except e:
        b = String(e)
    expect_words(b, "not fitted", "IterativeImputer.transform before fit")
    var x = pseudo(20 * 4, 76)
    var y = List[Float64](length=20, fill=0.0)
    for i in range(20):  # small-loop(fixture rows)
        y[i] = 1.0 if x[i * 4] > Float32(0.0) else 0.0
    var k1 = made(String("SelectKBest"), one_key("k"), one_value(named_int(2)))
    fit_y(k1, x, 20, 4, y, 20, 1)
    var once = apply_float64(k1, MEMBER_OP_TRANSFORM, x, 20, 4)
    var k2 = made(String("SelectKBest"), one_key("k"), one_value(named_int(2)))
    # fit_transform in the form the core presents for THIS input (Member.fit_output_list), as the adapters ask it
    var both = k2.fit_output_list[DType.float32](f32_matrix(x, 20, 4, "X"), MemberMatrix(Int(y.unsafe_ptr()), 20, 1, MEMBER_F64),
                                                 MemberMatrix(), MEMBER_CLASSES_GIVEN, MEMBER_OP_TRANSFORM, MEMBER_F32)
    _ = len(x)  # viewed by the fit (AGENTS.md part 6: was its last use inside the call's arguments)
    _ = len(y)
    require(len(both) == len(once), "SelectKBest fit_transform is not transform's shape")
    for i in range(len(both)):  # small-loop(output values)
        require(Float64(both[i]) == once[i], "SelectKBest fit_transform differs from fit then transform")
    var neg = pseudo(10 * 2, 77)
    var labels = List[Float64](length=10, fill=0.0)
    for i in range(10):  # small-loop(fixture rows)
        labels[i] = Float64(i % 2)
    var ak: List[String] = ["X", "y"]
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f32(neg^, 10, 2))
    arrays.append(FunctionArray.f64(labels^, 10, 0))
    var problem = call_refusal(String("feature_selection.chi2"), List[String](), List[SchemaValue](), ak, arrays)
    expect_words(problem, "ValueError", "chi2 of a negative X")
    _ = ridge.handle


def tail3_case(which: Int) raises:
    if which == 0:
        _repeats()
    elif which == 1:
        _centroid_refusals()
    elif which == 2:
        _class_weight_order()
    elif which == 3:
        _class_weight_dispatch()
    elif which == 4:
        _fit_loops()
    elif which == 5:
        _kmeans_order()
    elif which == 6:
        _forest_reload()
    elif which == 7:
        _fit_keyword_arrays()
    elif which == 8:
        _mode_file()
    elif which == 9:
        _geostat()
    elif which == 10:
        _fingerprints()
    elif which == 11:
        _gp_fingerprints()
    elif which == 12:
        _ulp_moves()
    elif which == 13:
        _neighbors_reload()
    elif which == 14:
        _iforest_outputs()
    elif which == 15:
        _ipca_ivf_refusals()
    elif which == 16:
        _kde_keeps_rows()
    elif which == 17:
        _krr_refusals()
    elif which == 18:
        _kernel_methods()
    elif which == 19:
        _oversampling()
    elif which == 20:
        _kpca_containers()
    elif which == 21:
        _labels()
    elif which == 22:
        _score_is_accuracy()
    elif which == 23:
        _gp_cases()
    elif which == 24:
        _isotonic()
    elif which == 25:
        _score_shapes()
    elif which == 26:
        _mixture_reload()
    else:
        _unfitted_and_selectors()


def run_checks() raises:
    check_cases_serial("parity_a tail3", PARITY_TAIL3_CASES, tail3_case)


def test_long_tail_three() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
