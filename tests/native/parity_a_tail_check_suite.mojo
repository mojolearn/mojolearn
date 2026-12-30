# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The long tail of public-boundary rows (lane checks-a, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link): one case per old test whose MISSING rows are one small
behaviour each. Old tests: archive/python-tests-disaster-20261209 python_capi/tests/test_parity_*.py. Through the Mojo
API (mojo_api/estimators_generated.mojo, mojo_api/member.mojo by name, mojo_api/functions.mojo).

    0  test_cluster_input_refusals: DBSCAN (NaN and -inf), KernelDensity and KMeans (fit, predict, transform) refuse
       a non-finite X "Input X contains NaN or infinity"
    1  test_cluster_native_boundary `test_cluster_not_fitted_error_is_native`: predict before fit is refused for
       KMeans, MiniBatchKMeans, GaussianMixture, DBSCAN and AgglomerativeClustering
    2  test_agglo_native_boundary: a ward fit's predict refused "only linkage='single' with metric='euclidean'";
       fit_predict equals labels_; children_ is (n - 1, 2)
    3  test_decomp_boundary: PCA and TruncatedSVD transform refuse inf "NaN or infinity"
    4  test_forest_fit_mode / test_forest_protocol: numeric_mode '' and 'other' refused naming numeric_mode; score is
       the accuracy of predict; an X with a NaN fits and predicts (a missing value); a refit with an infinity is refused
    5  test_gbdt_search_option_guards: score_function='L2' with random_strength=0.5 refused "random_strength=0.5 does
       nothing under score_function='L2'"
    6  test_linalg_boundary `test_eigh_refuses_a_non_square_matrix`: linalg.eigh of 2 x 3 refused in SciPy's words "expected square \"a\" matrix"
    7  test_iforest_output_boundary / test_iforest_save_forest: score_samples (3,), predict in {-1, 1} and the sign of
       decision_function; an unfitted save refused "not fitted"; a refit of a loaded forest equals a fresh fit
    8  test_kernel_methods_boundary / test_km_kernels: KernelRidge(kernel='poly') degree -1 and 33 refused; chi2
       KernelRidge on a negative X refused naming negative values
    9  test_multiclass_ova_surface: MultiClassOneVsAll refuses labels [-1, 0, 1], [0, 0.5, 1] and a single
       class naming class, NaN and inf as a non-finite y; save / load keeps the loss and the predict bits
    10 test_fowlkes_mallows_score: two empty labelings score 0.0; a length mismatch refused "same length"
    11 test_lof_native_state: a refit refused for NaN leaves the last good fit answering the same score_samples
    12 test_native_prep_finite_connection / test_native_prep_composition_lifecycle: RFE(Ridge) refuses inf in X and
       NaN in y "NaN or infinity"; RFE and IterativeImputer transform before fit refused "not fitted"
    13 test_native_sgd_weight_lifetime: SGDClassifier class_weight='balanced' over equal class counts gives the
       unweighted coef_ bits
    14 test_mf_ens6_members: QuantileTransformer(subsample=0) refused at fit; KBinsDiscretizer subsample=2.5 refused
    15 test_mf_rows8d_search_rows / test_mf_iterimp7_members: GridSearchCV(estimator=None) refused "The 'estimator'
       parameter of GridSearchCV must be an object implement"; IterativeImputer(NearestNeighbors) refused
       "The 'estimator' parameter of IterativeImputer must be None or an object implementing 'fit' and 'predict'"
    16 test_linear_svc_score_native_boundary: a score whose y has one row fewer refused "y must be 1-D with one entry
       per row of X"; a truth label the fit never saw is a miss (0.5 for one of two rows)
"""
from std.collections import Optional
from std.math import nan, inf
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import (
    expect_words, one_key, one_value, new_refusal, call, call_refusal, has, blobs_x, blobs_codes, line_x, line_y,
    same_bytes, same_f32, same_i32,
)
from mojo_api.member import Member, Value, named_text, named_int, named_float, named_none, named_bool, f32_matrix
from mojo_api.functions import FunctionArray
from mojo_api.estimators_generated import (
    DBSCAN, KernelDensity, KMeans, MiniBatchKMeans, GaussianMixture, AgglomerativeClustering, PCA, TruncatedSVD,
    RandomForestClassifier, GradientBoosting, IsolationForest, KernelRidge, LocalOutlierFactor, SGDClassifier,
    QuantileTransformer, LinearSVC,
)
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import (
    MEMBER_F64, MEMBER_F32, MEMBER_I32, MEMBER_OP_TRANSFORM, MEMBER_OP_PREDICT, MEMBER_OP_SCORE, MEMBER_CLASSES_GIVEN,
)

comptime PARITY_TAIL_CASES = 17
comptime _NONFINITE = "Input X contains NaN or infinity"


def _bad(value: Float32) -> List[Float32]:
    var x = blobs_x()
    x[3] = value
    return x^


def _cluster_nan() raises:
    var nan32 = nan[DType.float32]()
    var minus = -inf[DType.float32]()
    var problems = List[String]()
    for k in range(2):  # small-loop(NaN and -inf)
        var p = String("")
        try:
            var d = DBSCAN()
            d.fit(_bad(nan32 if k == 0 else minus), 12, 2)
        except e:
            p = String(e)
        expect_words(p, _NONFINITE, "DBSCAN.fit with " + ("NaN" if k == 0 else "-inf"))
    var kde = String("")
    try:
        var m = KernelDensity()
        m.fit(_bad(nan32), 12, 2)
    except e:
        kde = String(e)
    expect_words(kde, _NONFINITE, "KernelDensity.fit with NaN")
    var at_fit = String("")
    try:
        var m = KMeans(2)
        m.fit(_bad(nan32), 12, 2)
    except e:
        at_fit = String(e)
    expect_words(at_fit, _NONFINITE, "KMeans.fit with NaN")
    var km = KMeans(2)
    km.fit(blobs_x(), 12, 2)
    var at_predict = String("")
    try:
        _ = km.predict(_bad(nan32), 12, 2)
    except e:
        at_predict = String(e)
    expect_words(at_predict, _NONFINITE, "KMeans.predict with NaN")
    var at_transform = String("")
    try:
        _ = km.transform(_bad(nan32), 12, 2)
    except e:
        at_transform = String(e)
    expect_words(at_transform, _NONFINITE, "KMeans.transform with NaN")
    _ = len(problems)


def _unfitted(name: String) -> String:
    """predict of an unfitted `name` made by name with its defaults: the refusal, "" when it answered."""
    try:
        var m = Member(name, List[String](), List[SchemaValue]())
        var x = blobs_x()
        var dst = List[Int32](length=12, fill=0)
        _ = m.apply(MEMBER_OP_PREDICT, f32_matrix(x, 12, 2, "X"),
                    MemberMatrix(Int(dst.unsafe_ptr()), 12, 1, MEMBER_I32))
        _ = len(x)
        _ = len(dst)
    except problem:
        return String(problem)
    return String("")


def _not_fitted() raises:
    var names: List[String] = ["KMeans", "MiniBatchKMeans", "GaussianMixture", "DBSCAN", "AgglomerativeClustering"]
    for k in range(len(names)):  # small-loop(the five estimators)
        require(_unfitted(names[k]).byte_length() > 0, names[k] + ": predict before fit was answered")


def _agglo() raises:
    var ward = AgglomerativeClustering()
    var joined = ward.fit_predict(blobs_x(), 12, 2)
    var labels = ward.labels_()
    require(len(labels) == 12, "labels_ is not 12 long")
    for i in range(12):  # small-loop(fixture rows)
        require(Float64(joined[i]) == labels[i], "fit_predict differs from labels_ at row " + String(i))
    require(len(ward.children_()) == 22, "children_ is not (11, 2)")
    var bare = String("")
    try:
        _ = ward.predict(blobs_x(), 12, 2)
    except e:
        bare = String(e)
    # predict exists only with prediction_data truthy (core/schema/hierarchy.json predict "available_when", origin/main's
    # _hierarchy_impl.py): a plain ward fit has no predict at all, in scikit-learn's attribute words; the rule text is
    # reached by a ward fit whose prediction_data is set after the fit (box run 0090, tail row 2: the old expectation
    # was asked of the plain fit)
    expect_words(bare, "has no attribute 'predict'", "predict of a ward fit without prediction_data")
    ward.member.set_params(one_key("prediction_data"), one_value(named_bool(True)))
    var problem = String("")
    try:
        _ = ward.predict(blobs_x(), 12, 2)
    except e:
        problem = String(e)
    expect_words(problem, "only linkage='single' with metric='euclidean'", "predict of a ward fit")


def _decomp_inf() raises:
    var pca = PCA()
    pca.fit(line_x(), 8, 2)
    var svd = TruncatedSVD(Optional[Int](1))
    svd.fit(line_x(), 8, 2)
    var bad = line_x()
    bad[1] = inf[DType.float32]()
    var a = String("")
    try:
        _ = pca.transform(bad, 8, 2)
    except e:
        a = String(e)
    expect_words(a, "NaN or infinity", "PCA.transform with inf")
    var b = String("")
    try:
        _ = svd.transform(bad, 8, 2)
    except e:
        b = String(e)
    expect_words(b, "NaN or infinity", "TruncatedSVD.transform with inf")


def _forest_mode() raises:
    var words: List[String] = ["", "other"]
    for k in range(2):  # small-loop(the two words)
        # numeric_mode's stage is fit (core/schema/forest.json, as scikit-learn validates parameters at fit): made,
        # then refused at fit naming numeric_mode (box run 0090, tail row 4: the old expectation was the construction)
        var problem = new_refusal(String("RandomForestClassifier"), one_key("numeric_mode"), one_value(named_text(words[k])))
        if problem.byte_length() == 0:
            try:
                var odd = RandomForestClassifier(wrapped=Member(String("RandomForestClassifier"), one_key("numeric_mode"),
                                                                one_value(named_text(words[k]))))
                odd.fit(blobs_x(), blobs_codes(), 12, 2, 2)
            except e:
                problem = String(e)
        expect_words(problem, "numeric_mode", "RandomForestClassifier(numeric_mode='" + words[k] + "').fit")
    var forest = RandomForestClassifier(10, random_state=0)
    var x = blobs_x()
    forest.fit(x, blobs_codes(), 12, 2, 2)
    var pred = forest.predict(x, 12, 2)
    var hits = 0
    for i in range(12):  # small-loop(fixture rows)
        if pred[i] == blobs_codes()[i]:
            hits += 1
    require(forest.score(x, blobs_codes(), 12, 2, 2) == Float64(hits) / 12.0, "score is not the accuracy of predict")
    # a NaN is a missing value (scikit-learn's forests take one); an infinity is refused
    var holed = _bad(nan[DType.float32]())
    var missing = RandomForestClassifier(10, random_state=0)
    missing.fit(holed, blobs_codes(), 12, 2, 2)
    var codes = missing.predict(holed, 12, 2)
    require(len(codes) == 12, "a forest fitted on an X with a NaN does not predict 12 labels")
    for i in range(12):  # small-loop(fixture rows)
        require(codes[i] == 0 or codes[i] == 1, "a forest fitted on an X with a NaN predicts no class at row " + String(i))
    var refused = String("")
    try:
        forest.fit(_bad(inf[DType.float32]()), blobs_codes(), 12, 2, 2)
    except e:
        refused = String(e)
    expect_words(refused, "infinity", "a refit with an infinity in X")


def _random_strength() raises:
    var keys: List[String] = ["score_function", "random_strength"]
    var values = List[SchemaValue]()
    values.append(named_text("L2"))
    values.append(named_float(0.5))
    var problem = new_refusal(String("GradientBoosting"), keys, values)
    if problem.byte_length() == 0:
        try:
            var m = GradientBoosting(wrapped=Member(String("GradientBoosting"), keys^, values^))
            m.fit(line_x(), line_y(), 8, 2)
        except e:
            problem = String(e)
    expect_words(problem, "random_strength=0.5 does nothing under score_function='L2'", "L2 with random_strength")


def _eigh() raises:
    var a: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f64(a^, 2, 3))
    var keys: List[String] = ["a"]
    expect_words(call_refusal(String("linalg.eigh"), List[String](), List[SchemaValue](), keys, arrays),
                 "expected square \"a\" matrix", "eigh of a 2 x 3 matrix")  # SciPy's words (audit w530-t8a)


def _iforest() raises:
    var x = blobs_x()
    var f = IsolationForest(n_estimators=10, random_state=Optional[Int](0))
    f.fit(x, 12, 2)
    var q = List[Float32](length=6, fill=0.0)
    for i in range(6):  # small-loop(three query rows)
        q[i] = x[i]
    var scores = f.score_samples(q, 3, 2)
    require(len(scores) == 3, "score_samples is not (3,)")
    var labels = f.predict(q, 3, 2)
    var decision = f.decision_function(q, 3, 2)
    for i in range(3):  # small-loop(query rows)
        require(labels[i] == 1 or labels[i] == -1, "predict answers a label other than +-1")
        require((labels[i] == 1) == (decision[i] >= 0.0), "predict is not the sign of decision_function")
    var unfitted = String("")
    try:
        var g = IsolationForest(n_estimators=10)
        _ = g.save_bytes()
    except e:
        unfitted = String(e)
    expect_words(unfitted, "not fitted", "save of an unfitted IsolationForest")
    var loaded = IsolationForest.load(f.save_bytes())
    var other = line_x()
    loaded.fit(other, 8, 2)
    var fresh = IsolationForest(n_estimators=10, random_state=Optional[Int](0))
    fresh.fit(other, 8, 2)
    var d1 = loaded.decision_function(other, 8, 2)
    var d2 = fresh.decision_function(other, 8, 2)
    require(len(d1) == len(d2), "a refit of a loaded forest answers another size")
    for i in range(len(d1)):  # small-loop(fixture rows)
        require(d1[i] == d2[i], "a refit of a loaded forest differs from a fresh fit at row " + String(i))


def _kernel_ridge() raises:
    var degrees: List[Int] = [-1, 33]
    for k in range(2):  # small-loop(the two degrees)
        var problem = String("")
        try:
            var m = KernelRidge(1.0, kernel=String("poly"), gamma=None, degree=degrees[k])
            m.fit(line_x(), line_y(), 8, 2)
        except e:
            problem = String(e)
        require(problem.byte_length() > 0, "KernelRidge(kernel='poly', degree=" + String(degrees[k]) + ") was admitted")
    var negative = line_x()
    negative[0] = -1.0
    var chi = String("")
    try:
        var m = KernelRidge(1.0, kernel=String("chi2"))
        m.fit(negative, line_y(), 8, 2)
    except e:
        chi = String(e)
    expect_words(chi, "negative", "chi2 KernelRidge on a negative X")


def _ova_refusal(labels: List[Float32]) -> String:
    try:
        var m = GradientBoosting(Optional[Int](5), depth=Optional[Int](2), loss_function=String("MultiClassOneVsAll"))
        m.fit(line_x(), labels, 8, 2)
    except problem:
        return String(problem)
    return String("")


def _ova() raises:
    for k in range(5):  # small-loop(the five label sets)
        var y = List[Float32](length=8, fill=0.0)
        for i in range(8):  # small-loop(fixture rows)
            y[i] = Float32(i % 3)
        if k == 0:
            y[0] = -1.0
        elif k == 1:
            y[1] = 0.5
        elif k == 2:
            y[2] = nan[DType.float32]()
        elif k == 3:
            y[2] = inf[DType.float32]()
        else:
            for i in range(8):  # small-loop(fixture rows)
                y[i] = 0.0
        # (a non-finite y is refused as every boosting fit refuses one, before the loss reads its classes)
        var word = String("Input y contains NaN or infinity") if k == 2 or k == 3 else String("class")
        expect_words(_ova_refusal(y), word, "MultiClassOneVsAll label set " + String(k))
    var good = List[Float32](length=8, fill=0.0)
    for i in range(8):  # small-loop(fixture rows)
        good[i] = Float32(i % 3)
    var m = GradientBoosting(Optional[Int](5), depth=Optional[Int](2), loss_function=String("MultiClassOneVsAll"))
    m.fit(line_x(), good, 8, 2)
    var back = GradientBoosting.load(m.save_bytes())
    require(back.member.get_param("loss_function").text == "MultiClassOneVsAll", "load lost the loss")
    var form = Optional[String](String("RawFormulaVal"))  # (predict's own answer for this loss is the class)
    require(same_f32(back.predict(line_x(), 8, 2, prediction_type=form), m.predict(line_x(), 8, 2, prediction_type=form)),
            "a loaded OVA model predicts other bits")


def _fowlkes() raises:
    var empty = List[Float64]()
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f64(empty.copy(), 0, 0))
    arrays.append(FunctionArray.f64(empty.copy(), 0, 0))
    var keys: List[String] = ["labels_true", "labels_pred"]
    var score = call(String("metrics.fowlkes_mallows_score"), List[String](), List[SchemaValue](), keys, arrays)
    require(score.values[0][0] == 0.0, "two empty labelings do not score 0.0")
    var a: List[Float64] = [0.0, 1.0, 1.0]
    var b: List[Float64] = [0.0, 1.0]
    var mismatch = List[FunctionArray]()
    mismatch.append(FunctionArray.f64(a^, 3, 0))
    mismatch.append(FunctionArray.f64(b^, 2, 0))
    expect_words(call_refusal(String("metrics.fowlkes_mallows_score"), List[String](), List[SchemaValue](), keys,
                              mismatch), "same length", "labelings of other lengths")


def _lof_refit() raises:
    var lof = LocalOutlierFactor(5, novelty=True)
    lof.fit(blobs_x(), 12, 2)
    var before = lof.score_samples(blobs_x(), 12, 2)
    var refused = String("")
    try:
        lof.fit(_bad(nan[DType.float32]()), 12, 2)
    except e:
        refused = String(e)
    require(refused.byte_length() > 0, "a LocalOutlierFactor refit with NaN was admitted")
    require(same_f32(lof.score_samples(blobs_x(), 12, 2), before), "a refused refit moved the last good fit")


def _rfe_ridge(x: List[Float32], y: List[Float64]) -> String:
    try:
        var ridge = Member(String("Ridge"), List[String](), List[SchemaValue]())
        var keys: List[String] = ["estimator", "n_features_to_select"]
        var values = List[SchemaValue]()
        values.append(ridge.estimator_value())
        values.append(named_int(1))
        var rfe = Member(String("RFE"), keys^, values^)
        rfe.fit(f32_matrix(x, 12, 2, "X"), MemberMatrix(Int(y.unsafe_ptr()), 12, 1, MEMBER_F64), MemberMatrix(),
                MEMBER_CLASSES_GIVEN)
        _ = len(y)
        _ = ridge.handle
    except problem:
        return String(problem)
    return String("")


def _rfe_finite() raises:
    var y = List[Float64](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        y[i] = Float64(i)
    expect_none_or(_rfe_ridge(blobs_x(), y), "RFE(Ridge) on finite data")
    expect_words(_rfe_ridge(_bad(inf[DType.float32]()), y), "NaN or infinity", "RFE(Ridge) with inf in X")
    var holes = y.copy()
    holes[4] = nan[DType.float64]()
    expect_words(_rfe_ridge(blobs_x(), holes), "NaN or infinity", "RFE(Ridge) with NaN in y")
    var names: List[String] = ["RFE", "IterativeImputer"]
    for k in range(2):  # small-loop(the two compositions)
        var problem = String("")
        try:
            var keys = List[String]()
            var values = List[SchemaValue]()
            if k == 0:
                var ridge = Member(String("Ridge"), List[String](), List[SchemaValue]())
                keys.append(String("estimator"))
                values.append(ridge.estimator_value())
                var m = Member(names[k], keys^, values^)
                var dst = List[Float32](length=24, fill=0.0)
                var x = blobs_x()
                _ = m.apply(MEMBER_OP_TRANSFORM, f32_matrix(x, 12, 2, "X"),
                            MemberMatrix(Int(dst.unsafe_ptr()), 12, 2, MEMBER_F32))
                _ = len(dst)
                _ = len(x)  # viewed by the call above; freed at its last named use otherwise (AGENTS.md part 6)
                _ = ridge.handle
            else:
                var m = Member(names[k], keys^, values^)
                var dst = List[Float32](length=24, fill=0.0)
                var x = blobs_x()
                _ = m.apply(MEMBER_OP_TRANSFORM, f32_matrix(x, 12, 2, "X"),
                            MemberMatrix(Int(dst.unsafe_ptr()), 12, 2, MEMBER_F32))
                _ = len(dst)
                _ = len(x)  # viewed by the call above (part 6)
        except e:
            problem = String(e)
        expect_words(problem, "not fitted", names[k] + ".transform before fit")


def expect_none_or(problem: String, what: String) raises:
    if problem.byte_length() > 0:
        raise Error(what + ": refused: " + problem)


def _sgd_balanced() raises:
    var plain = SGDClassifier(random_state=Optional[Int](0))
    plain.fit(blobs_x(), blobs_codes(), 12, 2, 2)
    var balanced = SGDClassifier(random_state=Optional[Int](0), class_weight=Optional[String](String("balanced")))
    balanced.fit(blobs_x(), blobs_codes(), 12, 2, 2)
    require(same_f32(plain.coef_(), balanced.coef_()), "class_weight='balanced' over equal counts changed coef_")


def _subsample() raises:
    var problem = String("")
    try:
        var q = QuantileTransformer(subsample=Optional[Int](0))
        q.fit(blobs_x(), 12, 2)
    except e:
        problem = String(e)
    expect_words(problem, "subsample", "QuantileTransformer(subsample=0)")
    var bins = new_refusal(String("KBinsDiscretizer"), one_key("subsample"), one_value(named_float(2.5)))
    if bins.byte_length() == 0:
        try:
            var m = Member(String("KBinsDiscretizer"), one_key("subsample"), one_value(named_float(2.5)))
            var x = blobs_x()
            m.fit(f32_matrix(x, 12, 2, "X"), MemberMatrix(), MemberMatrix(), 0)
            _ = len(x)  # viewed by the fit above (part 6)
        except e:
            bins = String(e)
    expect_words(bins, "subsample", "KBinsDiscretizer(subsample=2.5)")


def _estimator_words() raises:
    var search = String("")
    try:
        var m = Member(String("GridSearchCV"), one_key("estimator"), one_value(named_none()))
        var x = blobs_x()
        var y = List[Float64](length=12, fill=0.0)
        m.fit(f32_matrix(x, 12, 2, "X"), MemberMatrix(Int(y.unsafe_ptr()), 12, 1, MEMBER_F64), MemberMatrix(),
              MEMBER_CLASSES_GIVEN)
        _ = len(y)
        _ = len(x)  # viewed by the fit above (part 6)
    except e:
        search = String(e)
    expect_words(search, "The 'estimator' parameter of GridSearchCV must be an object implement",
                 "GridSearchCV(estimator=None)")
    var imputer = String("")
    try:
        var nn = Member(String("NearestNeighbors"), List[String](), List[SchemaValue]())
        var m = Member(String("IterativeImputer"), one_key("estimator"), one_value(nn.estimator_value()))
        var x = blobs_x()
        m.fit(f32_matrix(x, 12, 2, "X"), MemberMatrix(), MemberMatrix(), 0)
        _ = len(x)  # viewed by the fit above (part 6)
        _ = nn.handle
    except e:
        imputer = String(e)
    expect_words(imputer, "The 'estimator' parameter of IterativeImputer must be None or an object implementing 'fit' "
                 + "and 'predict'", "IterativeImputer(NearestNeighbors)")


def _svc_score() raises:
    var x = blobs_x()
    var words = List[String]()
    for i in range(12):  # small-loop(fixture rows)
        words.append(String("a") if i < 6 else String("b"))
    var svc = LinearSVC()
    svc.fit(x, words, 12, 2)
    var short = List[String]()
    for i in range(11):  # small-loop(one row short)
        short.append(words[i])
    var problem = String("")
    try:
        _ = svc.member.score_text(MEMBER_OP_SCORE, f32_matrix(x, 12, 2, "X"), short, MemberMatrix())
    except e:
        problem = String(e)
    expect_words(problem, "y must be 1-D with one entry per row of X", "a score with y one row short")
    var two = List[Float32](length=4, fill=0.0)
    for j in range(2):  # small-loop(two rows)
        two[j] = x[j]
        two[2 + j] = x[22 + j]
    var truth: List[String] = ["a", "c"]
    var s = svc.member.score_text(MEMBER_OP_SCORE, f32_matrix(two, 2, 2, "X"), truth, MemberMatrix())
    _ = len(two)  # viewed by the score above (part 6)
    require(s == 0.5, "an unseen truth label is not a miss: score " + String(s))


def tail_case(unit: Int) raises:
    if unit == 0:
        _cluster_nan()
    elif unit == 1:
        _not_fitted()
    elif unit == 2:
        _agglo()
    elif unit == 3:
        _decomp_inf()
    elif unit == 4:
        _forest_mode()
    elif unit == 5:
        _random_strength()
    elif unit == 6:
        _eigh()
    elif unit == 7:
        _iforest()
    elif unit == 8:
        _kernel_ridge()
    elif unit == 9:
        _ova()
    elif unit == 10:
        _fowlkes()
    elif unit == 11:
        _lof_refit()
    elif unit == 12:
        _rfe_finite()
    elif unit == 13:
        _sgd_balanced()
    elif unit == 14:
        _subsample()
    elif unit == 15:
        _estimator_words()
    else:
        _svc_score()


def run_checks() raises:
    check_cases_serial("parity_a tail", PARITY_TAIL_CASES, tail_case)


def test_long_tail() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
