# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Meta-estimator members and RFE rounds at the public boundary (lane checks-a run 3, 2026-12-09; suite module, no
`main`: checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Old tests (archive/python-tests-disaster-20261209):
python_capi/tests/test_parity_meta.py, test_parity_mf.py (old test_mf_del8_refusals, test_mf_rfe6_members,
test_mf_rfe7_members, test_rfe_gbdt_fit_params), test_parity_prep_boundary.py. The old inputs were NumPy draws; here
they are `pseudo` draws (checks/native_tests/parity_a_public.mojo) of the same sizes or smaller: every case checks an
INVARIANT between two public calls (a member against its own fit, RFE against its elimination written out over the
estimator's own attribute) or the refusal words the old test asserted, so no value depends on the draw.

    0  meta `test_bagging_members_hold_their_own_seeds_and_the_validated_parameters`: BaggingClassifier(
       DecisionTreeClassifier(max_depth=3), n_estimators=5, random_state=3): five members, five distinct
       random_state values, each max_depth 3, each predicts one label per row
    1  mf_del8 `test_bagging_members_hold_every_class` (scikit-learn 1.9.1 _bagging.py:164-172: a weight-taking
       member is fitted on the whole y with the draw's counts): 3 rows of class 2 in 40, max_samples=6,
       max_features 3 and 1.0: every member's classes_ is [0, 1, 2], predict_proba is (n, 3) and each row sums to 1
    2  meta `test_no_round_accepts_what_check_X_y_accepts`: RFE(NearestNeighbors, n_features_to_select=d) fits a
       2-D y and text labels; support_ all True
    3  meta `test_no_round_y_refusals_in_scikit_learn_words`: RFE(NearestNeighbors) without y "requires y to be
       passed, but the target y is None"; RFE(OPTICS(min_samples=4)) with a NaN in y "Input y contains NaN";
       RFE(MDS) with y one short "inconsistent numbers of samples"
    4  meta `test_meta_fits_a_target_free_member_and_predict_fails_as_scikit_learn`: VotingClassifier([("nn",
       NearestNeighbors(n_neighbors=3))]) is refused at fit, "The estimator NearestNeighbors should be a classifier."
       (scikit-learn 1.9.1 ensemble/_base.py `_validate_estimators`), and does not predict
    5  meta `test_roc_auc_over_a_mixture_models_columns`: GridSearchCV(GaussianMixture(random_state=0),
       {n_components: [1]}, scoring='roc_auc', cv=3, refit=False) on 12 rows: each split scores 0.5 (one component:
       every score ties); n_components 2 with error_score='raise': "y should be a 1d array, got an array of shape
       (4, 2) instead"; with error_score=-3.0 every split is -3.0
    6  mf_del8 VotingRegressor rows: inf in X refused "Input X contains NaN or infinity" and nothing fitted (predict
       refused); y one short "inconsistent numbers of samples: [30, 29]"; NaN in y "Input y contains NaN or infinity"
    7  rfe_gbdt `test_booster_sample_weight_equals_its_own_fit`: RFE(GradientBoosting(n_estimators=10),
       n_features_to_select=d).fit(sample_weight=w): estimator_ predicts and keeps loss_curve_ as the booster's own
       weighted fit, bit for bit; support_ all True
    8  rfe_gbdt `test_a_round_over_gbdt_reads_its_feature_importances`: RFE(GradientBoosting(n_estimators=4), 2):
       support_ and ranking_ == the elimination written out over its own feature_importances_; importance_getter=
       'coef_' refused "'GradientBoosting' object has no attribute 'coef_'"
    9  mf_rfe7 `test_linear_svc_rounds_read_the_member_coef` (2 and 3 classes) and `..._svr_...`: RFE(SVC(kernel=
       'linear'), 3) support_ / ranking_ == the elimination over its own coef_; predict == SVC fitted on the kept
       columns; RFE(SVR(kernel='linear'), 2, importance_getter='coef_') ranking_ likewise
    10 mf_rfe7 `test_named_array_table_rows_and_blocks`: getters scale_ (StandardScaler), data_range_
       (MinMaxScaler), cluster_centers_ (KMeans(3, random_state=0)), components_ (PCA(2)), X_fit_ (KernelRidge):
       ranking_ == the elimination over that attribute
    11 mf_rfe7 `test_meta_with_a_plain_getter`: RFE(GridSearchCV(LinearDiscriminantAnalysis, {tol: [1e-4]},
       cv=[(every, every)]), d) keeps every column and predicts as the search fitted alone; with a round it is
       refused "RFE needs an estimator with coef_ or feature_importances_"
    12 mf_rfe7 `test_rfe_refusals_in_the_door_words`: SVC(kernel='rbf') "coef_ is only available for
       kernel='linear'"; ExtraTreesRegressor "RFE needs an estimator with coef_ or feature_importances_";
       GaussianNB importance_getter='sigma_' "'GaussianNB' object has no attribute 'sigma_'"; Bagging(LDA)
       'estimators_.coef_' "is not one fitted estimator RFE can follow natively"; RandomForestRegressor(oob_score)
       with sample_weight is not refused for the weights (lane w707a); ExtraTreesRegressor keeping
       every column fits (no round reads importances)
    13 mf_rfe6 `test_forest_leaf_importances_under_a_search_equal_the_forest_itself`: RFE(GridSearchCV(
       RandomForestClassifier(4, max_depth=4, random_state=0), {max_depth: [4]}, cv=[(every, every)]), 3,
       importance_getter='best_estimator_.feature_importances_') == RFE(the forest, 3, 'feature_importances_'):
       support_, ranking_, predict
    14 mf_rfe6 `test_weighted_forest_regressor_rounds_equal_its_own_weighted_importances`: RFE(RandomForestRegressor
       (4, max_depth=4, random_state=0), 3).fit(sample_weight=w) support_ == the elimination over its own weighted
       feature_importances_ (served by every fit)
    15 prep_boundary `test_binary_label_binarizer_inverse_rejects_three_columns`: LabelBinarizer fitted on [3, 7]
       (a y-only fit, as the C smoke smoke_p3prep.h fits one) refuses inverse_transform of a (2, 3) matrix
    16 prep_boundary `test_rfe_booster_fit_parameter_refusals_are_the_members_words` (the keyword half): RFE(
       GradientBoosting).fit(bogus=1) refuses in the booster's own words, the same text as GradientBoosting.fit(
       bogus=1). (The array keywords eval_set / pairs / pairs_weight / subgroup_id are a PRODUCT GAP: see the
       RESULT; not pinned.)
"""
from std.math import nan, inf
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import (
    expect_words, one_key, one_value, pseudo, take_cols, codes_f64, fit_y, fit_w, fit_refused, made, plain, predict64,
    est_list, grid_reals, grid_ints, every_fold, folds_of, meta_state, meta_count, bools_of, ints_of, eliminate,
    same_f64, near_f64,
)
from mojo_api.member import (
    Member, FoldPairs, named_text, named_int, named_float, named_bool, f32_matrix, apply_float64,
)
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import (
    MEMBER_F32, MEMBER_F64, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_CLASSES_GIVEN,
    MEMBER_CLASSES_LABELS,
)

comptime PARITY_META2_CASES = 17


def _clf(n: Int, d: Int, seed: Int, classes: Int) -> Tuple[List[Float32], List[Float64]]:
    """n x d draws; y from the score x0 + 0.7 x2 - 0.4 x(d-1) (two classes: > 0; three: cut at -0.5 / 0.5)."""
    var x = pseudo(n * d, seed)
    var y = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        var s = Float64(x[i * d]) + 0.7 * Float64(x[i * d + 2]) - 0.4 * Float64(x[i * d + d - 1])
        if classes == 2:
            y[i] = 1.0 if s > 0.0 else 0.0
        else:
            y[i] = 0.0 if s < -0.5 else (1.0 if s < 0.5 else 2.0)
    return (x^, y^)


def _reg(n: Int, d: Int, seed: Int) -> Tuple[List[Float32], List[Float64]]:
    """n x d draws; t = 2 x0 - x(d-3) + 0.3 x(d-1)."""
    var x = pseudo(n * d, seed)
    var t = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        t[i] = 2.0 * Float64(x[i * d]) - Float64(x[i * d + d - 3]) + 0.3 * Float64(x[i * d + d - 1])
    return (x^, t^)


def _rfe(estimator: Member, keep: Int, getter: String) raises -> Member:
    var keys: List[String] = ["estimator", "n_features_to_select"]
    var values = List[SchemaValue]()
    values.append(estimator.estimator_value())
    values.append(named_int(keep))
    if getter.byte_length() > 0:
        keys.append(String("importance_getter"))
        values.append(named_text(getter))
    return Member(String("RFE"), keys^, values^)


def _bagging_seeds() raises:
    var data = _clf(40, 4, 1, 2)
    var tree = made(String("DecisionTreeClassifier"), one_key("max_depth"), one_value(named_int(3)))
    var keys: List[String] = ["estimator", "n_estimators", "random_state"]
    var values = List[SchemaValue]()
    values.append(tree.estimator_value())
    values.append(named_int(5))
    values.append(named_int(3))
    var bag = Member(String("BaggingClassifier"), keys^, values^)
    fit_y(bag, data[0], 40, 4, data[1], 40, 1)
    require(meta_count(bag, String("estimators_")) == 5, "BaggingClassifier(n_estimators=5) holds other than 5 members")
    var seeds = List[Float64]()
    for k in range(5):  # small-loop(the members)
        var member = meta_state(bag, String("estimators_"), k)
        var seed = member.get_param(String("random_state")).number
        for j in range(len(seeds)):  # small-loop(the seeds so far)
            require(seeds[j] != seed, "members " + String(j) + " and " + String(k) + " share random_state")
        seeds.append(seed)
        require(member.get_param(String("max_depth")).number == 3.0, "member " + String(k) + " lost max_depth=3")
        require(len(predict64(member, data[0], 40, 4)) == 40, "member " + String(k) + " predicts other than 40 rows")
    _ = tree.handle


def _bagging_classes() raises:
    var n = 40
    var x = pseudo(n * 4, 2)
    var y = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows): three rows of class 2, seventeen of class 1
        y[i] = 2.0 if i < 3 else (1.0 if i < 20 else 0.0)
        x[i * 4] += Float32(y[i])
    for which in range(2):  # small-loop(max_features 3 and 1.0)
        var tree = made(String("DecisionTreeClassifier"), one_key("random_state"), one_value(named_int(0)))
        var keys: List[String] = ["estimator", "n_estimators", "max_samples", "max_features", "bootstrap",
                                  "random_state"]
        var values = List[SchemaValue]()
        values.append(tree.estimator_value())
        values.append(named_int(12))
        values.append(named_int(6))
        values.append(named_int(3) if which == 0 else named_float(1.0))
        values.append(named_bool(True))
        values.append(named_int(0))
        var bag = Member(String("BaggingClassifier"), keys^, values^)
        fit_y(bag, x, n, 4, y, n, 1)
        for k in range(12):  # small-loop(the members)
            var member = meta_state(bag, String("estimators_"), k)
            var classes = member.attribute_as_f64(String("classes_"))
            require(len(classes) == 3 and classes[0] == 0.0 and classes[1] == 1.0 and classes[2] == 2.0,
                    "member " + String(k) + " does not hold every class [0, 1, 2]")
        var proba = apply_float64(bag, MEMBER_OP_PREDICT_PROBA, x, n, 4)
        require(len(proba) == n * 3, "predict_proba is not (n, 3)")
        for i in range(n):  # small-loop(fixture rows)
            require(abs(proba[i * 3] + proba[i * 3 + 1] + proba[i * 3 + 2] - 1.0) < 1e-5,
                    "predict_proba row " + String(i) + " does not sum to 1")
        _ = tree.handle


def _no_round_accepts() raises:
    var data = _reg(24, 3, 3)
    var two = List[Float64](length=48, fill=0.0)
    var texts = List[String]()
    for i in range(24):  # small-loop(fixture rows)
        two[i * 2] = data[1][i]
        two[i * 2 + 1] = -data[1][i]
        texts.append(String("pos") if data[1][i] > 0.0 else String("neg"))
    var nn = plain(String("NearestNeighbors"))
    var rfe = _rfe(nn, 3, String(""))
    fit_y(rfe, data[0], 24, 3, two, 24, 2)
    var s = bools_of(rfe, String("support_"))
    require(len(s) == 3 and s[0] and s[1] and s[2], "RFE(NearestNeighbors) on a 2-D y does not keep every column")
    var nn2 = plain(String("NearestNeighbors"))
    var rfe2 = _rfe(nn2, 3, String(""))
    rfe2.fit_text(f32_matrix(data[0], 24, 3, "X"), texts, MemberMatrix(), List[String](), List[SchemaValue]())
    # w32-meta (meta2 row 2): `data` was last named inside f32_matrix, so Mojo freed it before the fit read X
    # (AGENTS.md part 6): RFE's admission refused the freed words "Input X contains NaN or infinity"
    _ = len(data[0])
    var s2 = bools_of(rfe2, String("support_"))
    require(len(s2) == 3 and s2[0] and s2[1] and s2[2], "RFE(NearestNeighbors) on text labels does not keep every column")
    require(meta_count(rfe2, String("estimator_")) == 1, "RFE(NearestNeighbors) has no estimator_")
    _ = nn.handle
    _ = nn2.handle


def _no_round_refusals() raises:
    var data = _reg(24, 3, 3)
    var nn = plain(String("NearestNeighbors"))
    var a = _rfe(nn, 3, String(""))
    expect_words(fit_refused(a, data[0], 24, 3, List[Float64](), 0, 1),
                 "requires y to be passed, but the target y is None", "RFE(NearestNeighbors).fit(X, None)")
    var bad = data[1].copy()
    bad[3] = nan[DType.float64]()
    var optics = made(String("OPTICS"), one_key("min_samples"), one_value(named_int(4)))
    var b = _rfe(optics, 3, String(""))
    expect_words(fit_refused(b, data[0], 24, 3, bad, 24, 1), "Input y contains NaN", "RFE(OPTICS) with a NaN in y")
    var mds = made(String("MDS"), one_key("random_state"), one_value(named_int(0)))
    var c = _rfe(mds, 3, String(""))
    expect_words(fit_refused(c, data[0], 24, 3, data[1], 23, 1), "inconsistent numbers of samples",
                 "RFE(MDS) with y one short")
    _ = nn.handle
    _ = optics.handle
    _ = mds.handle


def _target_free_vote() raises:
    var data = _clf(24, 3, 4, 2)
    var nn = made(String("NearestNeighbors"), one_key("n_neighbors"), one_value(named_int(3)))
    var handles: List[Int] = [nn.handle]
    var names: List[String] = ["nn"]
    var vote = Member(String("VotingClassifier"), one_key("estimators"), one_value(est_list(handles, names)))
    expect_words(fit_refused(vote, data[0], 24, 3, data[1], 24, 1),
                 "ValueError: The estimator NearestNeighbors should be a classifier.", "VotingClassifier(NearestNeighbors).fit")
    var unfitted = String("")
    try:
        _ = predict64(vote, data[0], 24, 3)
    except e:
        unfitted = String(e)
    require(unfitted.byte_length() > 0, "a VotingClassifier whose fit was refused predicts")
    _ = nn.handle


def _gm_search(n_components: Int, scoring: String, error_score: SchemaValue, x: List[Float32],
               y: List[Float64]) raises -> Member:
    var gm = made(String("GaussianMixture"), one_key("random_state"), one_value(named_int(0)))
    var keys: List[String] = ["estimator", "param_grid", "scoring", "cv", "refit", "error_score"]
    var values = List[SchemaValue]()
    values.append(gm.estimator_value())
    var counts: List[Int] = [n_components]
    values.append(grid_ints(String("n_components"), counts))
    values.append(named_text(scoring))
    values.append(named_int(3))
    values.append(named_bool(False))
    values.append(error_score.copy())
    var search = Member(String("GridSearchCV"), keys^, values^)
    fit_y(search, x, 12, 3, y, 12, 1)
    _ = gm.handle
    return search^


def _split_scores(search: Member, folds: Int) raises -> List[Float64]:
    """split<k>_test_score[0] of cv_results_ for k < folds (the search's first candidate)."""
    var results = search.attribute_result(String("cv_results_"))
    var out = List[Float64]()
    for k in range(folds):  # small-loop(the folds)
        out.append(results.f64("split" + String(k) + "_test_score")[0])
    return out^


def _roc_auc_mixture() raises:
    var x = List[Float32](length=36, fill=0.0)
    var y = List[Float64](length=12, fill=0.0)
    for i in range(36):  # small-loop(fixture values): numpy.linspace(0, 1, 36)
        x[i] = Float32(Float64(i) / 35.0)
    for i in range(12):  # small-loop(fixture rows)
        y[i] = Float64(i % 2)
    var one = _gm_search(1, String("roc_auc"), named_float(nan[DType.float64]()), x, y)
    var scores = _split_scores(one, 3)
    for k in range(3):  # small-loop(the folds)
        require(scores[k] == 0.5, "one component: split " + String(k) + " scores " + String(scores[k]) + ", not 0.5")
    var problem = String("")
    try:
        _ = _gm_search(2, String("roc_auc"), named_text("raise"), x, y)
    except e:
        problem = String(e)
    expect_words(problem, "y should be a 1d array, got an array of shape (4, 2) instead",
                 "roc_auc over GaussianMixture(2) columns, error_score='raise'")
    var tolerated = _gm_search(2, String("roc_auc"), named_float(-3.0), x, y)
    var t = _split_scores(tolerated, 3)
    for k in range(3):  # small-loop(the folds)
        require(t[k] == -3.0, "error_score=-3.0: split " + String(k) + " scores " + String(t[k]))


def _voting_refusals() raises:
    var data = _reg(30, 3, 5)
    var t0 = made(String("DecisionTreeRegressor"), one_key("random_state"), one_value(named_int(0)))
    var t1 = made(String("DecisionTreeRegressor"), one_key("random_state"), one_value(named_int(1)))
    var two_h: List[Int] = [t0.handle, t1.handle]
    var two_n: List[String] = ["t", "u"]
    var vote = Member(String("VotingRegressor"), one_key("estimators"), one_value(est_list(two_h, two_n)))
    var x = data[0].copy()
    x[6] = inf[DType.float32]()
    expect_words(fit_refused(vote, x, 30, 3, data[1], 30, 1), "Input X contains NaN or infinity",
                 "VotingRegressor.fit with inf in X")
    var unfitted = String("")
    try:
        _ = predict64(vote, data[0], 30, 3)
    except e:
        unfitted = String(e)
    require(unfitted.byte_length() > 0, "VotingRegressor predicts after a refused fit: a member was fitted")
    var one_h: List[Int] = [t0.handle]
    var one_n: List[String] = ["t"]
    var short = Member(String("VotingRegressor"), one_key("estimators"), one_value(est_list(one_h, one_n)))
    expect_words(fit_refused(short, data[0], 30, 3, data[1], 29, 1), "inconsistent numbers of samples: [30, 29]",
                 "VotingRegressor.fit with y one short")
    var bad = data[1].copy()
    bad[4] = nan[DType.float64]()
    var nan_y = Member(String("VotingRegressor"), one_key("estimators"), one_value(est_list(one_h, one_n)))
    expect_words(fit_refused(nan_y, data[0], 30, 3, bad, 30, 1), "Input y contains NaN or infinity",
                 "VotingRegressor.fit with NaN in y")
    _ = t0.handle
    _ = t1.handle


def _gbdt_weighted() raises:
    var data = _reg(60, 5, 6)
    var w = List[Float32](length=60, fill=0.0)
    for i in range(60):  # small-loop(fixture rows): numpy.linspace(0.5, 2.0, n)
        w[i] = Float32(0.5 + 1.5 * Float64(i) / 59.0)
    var gb = made(String("GradientBoosting"), one_key("n_estimators"), one_value(named_int(10)))
    var rfe = _rfe(gb, 5, String(""))
    fit_w(rfe, data[0], 60, 5, data[1], w)
    var own = made(String("GradientBoosting"), one_key("n_estimators"), one_value(named_int(10)))
    fit_w(own, data[0], 60, 5, data[1], w)
    var est = meta_state(rfe, String("estimator_"), 0)
    require(same_f64(predict64(est, data[0], 60, 5), predict64(own, data[0], 60, 5)),
            "RFE's estimator_ predicts other bits than the booster's own weighted fit")
    require(same_f64(est.attribute_as_f64(String("loss_curve_")), own.attribute_as_f64(String("loss_curve_"))),
            "RFE's estimator_ has another loss_curve_")
    var s = bools_of(rfe, String("support_"))
    for c in range(5):  # small-loop(the features)
        require(s[c], "RFE keeping every column dropped column " + String(c))
    _ = gb.handle


def _gbdt_rounds() raises:
    var data = _reg(60, 5, 7)
    var gb = made(String("GradientBoosting"), one_key("n_estimators"), one_value(named_int(4)))
    var rfe = _rfe(gb, 2, String(""))
    fit_y(rfe, data[0], 60, 5, data[1], 60, 1)
    var want = eliminate(String("GradientBoosting"), one_key("n_estimators"), one_value(named_int(4)),
                         String("feature_importances_"), data[0], 60, 5, data[1], 2, List[Float32]())
    var s = bools_of(rfe, String("support_"))
    var r = ints_of(rfe, String("ranking_"))
    for c in range(5):  # small-loop(the features)
        require(s[c] == want[0][c], "RFE(GradientBoosting) support_ differs from the elimination at column " + String(c))
        require(r[c] == want[1][c], "RFE(GradientBoosting) ranking_ differs from the elimination at column " + String(c))
    var gb2 = made(String("GradientBoosting"), one_key("n_estimators"), one_value(named_int(4)))
    var coef = _rfe(gb2, 2, String("coef_"))
    expect_words(fit_refused(coef, data[0], 60, 5, data[1], 60, 1), "'GradientBoosting' object has no attribute 'coef_'",
                 "RFE(GradientBoosting, importance_getter='coef_')")
    _ = gb.handle
    _ = gb2.handle


def _require_rounds(mut rfe: Member, want: Tuple[List[Bool], List[Int]], d: Int, what: String) raises:
    var s = bools_of(rfe, String("support_"))
    var r = ints_of(rfe, String("ranking_"))
    require(len(s) == d and len(r) == d, what + ": support_ / ranking_ are not of the feature count")
    for c in range(d):  # small-loop(the features)
        require(s[c] == want[0][c], what + ": support_ differs from the elimination at column " + String(c))
        require(r[c] == want[1][c], what + ": ranking_ differs from the elimination at column " + String(c))


def _svm_rounds() raises:
    var keys: List[String] = ["kernel", "C"]
    var values = List[SchemaValue]()
    values.append(named_text("linear"))
    values.append(named_float(1.0))
    for classes in range(2, 4):  # small-loop(two and three classes)
        var data = _clf(48, 7, 11, classes)
        var svc = made(String("SVC"), keys, values)
        var rfe = _rfe(svc, 3, String(""))
        fit_y(rfe, data[0], 48, 7, data[1], 48, 1)
        var want = eliminate(String("SVC"), keys, values, String("coef_"), data[0], 48, 7, data[1], 3, List[Float32]())
        _require_rounds(rfe, want, 7, "RFE(SVC linear, " + String(classes) + " classes)")
        var kept = List[Int]()
        for c in range(7):  # small-loop(the features)
            if want[0][c]:
                kept.append(c)
        var sub = take_cols(data[0], 48, 7, kept)
        var own = made(String("SVC"), keys, values)
        fit_y(own, sub, 48, 3, data[1], 48, 1)
        require(same_f64(predict64(rfe, data[0], 48, 7), predict64(own, sub, 48, 3)),
                "RFE(SVC linear) predicts other than SVC fitted on the kept columns")
        _ = svc.handle
    var reg = _reg(48, 7, 12)
    var svr = made(String("SVR"), keys, values)
    var rfe_r = _rfe(svr, 2, String("coef_"))
    fit_y(rfe_r, reg[0], 48, 7, reg[1], 48, 1)
    var want_r = eliminate(String("SVR"), keys, values, String("coef_"), reg[0], 48, 7, reg[1], 2, List[Float32]())
    _require_rounds(rfe_r, want_r, 7, "RFE(SVR linear, importance_getter='coef_')")
    _ = svr.handle


def _table_getters() raises:
    var data = _clf(48, 7, 13, 2)
    var reg = _reg(48, 7, 13)
    var names: List[String] = ["StandardScaler", "MinMaxScaler", "KMeans", "PCA", "KernelRidge"]
    var getters: List[String] = ["scale_", "data_range_", "cluster_centers_", "components_", "X_fit_"]
    for k in range(5):  # small-loop(the five getters)
        var keys = List[String]()
        var values = List[SchemaValue]()
        if names[k] == "KMeans":
            keys.append(String("n_clusters"))
            values.append(named_int(3))
            keys.append(String("random_state"))
            values.append(named_int(0))
        elif names[k] == "PCA":
            keys.append(String("n_components"))
            values.append(named_int(2))
        var target = reg[1].copy() if names[k] == "KernelRidge" else data[1].copy()
        var est = made(names[k], keys, values)
        var rfe = _rfe(est, 3, getters[k])
        fit_y(rfe, data[0], 48, 7, target, 48, 1)
        var want = eliminate(names[k], keys, values, getters[k], data[0], 48, 7, target, 3, List[Float32]())
        _require_rounds(rfe, want, 7, "RFE(" + names[k] + ", importance_getter='" + getters[k] + "')")
        _ = est.handle


struct LdaSearch(Movable):
    """GridSearchCV(LinearDiscriminantAnalysis(), {tol: [1e-4]}, cv=[(every, every)]) with the base and the folds it
    names, kept alive together."""

    var lda: Member
    var folds: FoldPairs
    var search: Member

    def __init__(out self, rows: Int) raises:
        self.lda = plain(String("LinearDiscriminantAnalysis"))
        self.folds = every_fold(rows)
        var keys: List[String] = ["estimator", "param_grid", "cv"]
        var values = List[SchemaValue]()
        values.append(self.lda.estimator_value())
        var tols: List[Float64] = [1e-4]
        values.append(grid_reals(String("tol"), tols))
        values.append(self.folds.value())
        self.search = Member(String("GridSearchCV"), keys^, values^)


def _plain_getter_meta() raises:
    var data = _clf(48, 7, 14, 2)
    var first = LdaSearch(48)
    var rfe = _rfe(first.search, 7, String(""))
    fit_y(rfe, data[0], 48, 7, data[1], 48, 1)
    var s = bools_of(rfe, String("support_"))
    for c in range(7):  # small-loop(the features)
        require(s[c], "RFE(search) keeping every column dropped column " + String(c))
    var alone = LdaSearch(48)
    fit_y(alone.search, data[0], 48, 7, data[1], 48, 1)
    require(same_f64(predict64(rfe, data[0], 48, 7), predict64(alone.search, data[0], 48, 7)),
            "RFE(search) keeping every column predicts other than the search fitted alone")
    var third = LdaSearch(48)
    var round = _rfe(third.search, 3, String(""))
    expect_words(fit_refused(round, data[0], 48, 7, data[1], 48, 1),
                 "RFE needs an estimator with coef_ or feature_importances_", "RFE(search over LDA) with a round")
    _ = first.search.handle
    _ = third.search.handle


def _rfe_refusals() raises:
    var data = _clf(48, 7, 15, 2)
    var reg = _reg(48, 7, 15)
    var rbf = made(String("SVC"), one_key("kernel"), one_value(named_text("rbf")))
    var a = _rfe(rbf, 3, String(""))
    expect_words(fit_refused(a, data[0], 48, 7, data[1], 48, 1), "coef_ is only available for kernel='linear'",
                 "RFE(SVC(kernel='rbf'))")
    var et = made(String("ExtraTreesRegressor"), one_key("n_estimators"), one_value(named_int(3)))
    var b = _rfe(et, 3, String(""))
    expect_words(fit_refused(b, data[0], 48, 7, reg[1], 48, 1), "RFE needs an estimator with coef_ or feature_importances_",
                 "RFE(ExtraTreesRegressor)")
    var nb = plain(String("GaussianNB"))
    var c = _rfe(nb, 3, String("sigma_"))
    expect_words(fit_refused(c, data[0], 48, 7, data[1], 48, 1), "'GaussianNB' object has no attribute 'sigma_'",
                 "RFE(GaussianNB, importance_getter='sigma_')")
    var lda = plain(String("LinearDiscriminantAnalysis"))
    var bag_keys: List[String] = ["estimator", "n_estimators"]
    var bag_values = List[SchemaValue]()
    bag_values.append(lda.estimator_value())
    bag_values.append(named_int(2))
    var bag = Member(String("BaggingClassifier"), bag_keys^, bag_values^)
    var d = _rfe(bag, 3, String("estimators_.coef_"))
    expect_words(fit_refused(d, data[0], 48, 7, data[1], 48, 1), "is not one fitted estimator RFE can follow natively",
                 "RFE(BaggingClassifier(LDA), importance_getter='estimators_.coef_')")
    var rf_keys: List[String] = ["n_estimators", "oob_score", "random_state"]
    var rf_values = List[SchemaValue]()
    rf_values.append(named_int(4))
    rf_values.append(named_bool(True))
    rf_values.append(named_int(0))
    var rf = made(String("RandomForestRegressor"), rf_keys, rf_values)
    var e = _rfe(rf, 3, String(""))
    var ones = List[Float32](length=48, fill=1.0)
    var weighted = String("")
    try:
        fit_w(e, data[0], 48, 7, reg[1], ones)
    except problem:
        weighted = String(problem)
    # (lane w707a) the out-of-bag regressor takes sample_weight: refused before
    if "sample_weight" in weighted:
        raise Error("RFE(RandomForestRegressor(oob_score=True)).fit(sample_weight): refused for the weights: " + weighted)
    var et_keys: List[String] = ["n_estimators", "random_state"]
    var et_values = List[SchemaValue]()
    et_values.append(named_int(3))
    et_values.append(named_int(0))
    var et2 = made(String("ExtraTreesRegressor"), et_keys, et_values)
    var kept = _rfe(et2, 7, String(""))
    fit_y(kept, data[0], 48, 7, reg[1], 48, 1)
    var s = bools_of(kept, String("support_"))
    for col in range(7):  # small-loop(the features)
        require(s[col], "RFE(ExtraTreesRegressor) keeping every column dropped column " + String(col))
    _ = rbf.handle
    _ = et.handle
    _ = nb.handle
    _ = lda.handle
    _ = bag.handle
    _ = rf.handle
    _ = et2.handle


def _forest_values() -> Tuple[List[String], List[SchemaValue]]:
    var keys: List[String] = ["n_estimators", "max_depth", "random_state"]
    var values = List[SchemaValue]()
    values.append(named_int(4))
    values.append(named_int(4))
    values.append(named_int(0))
    return (keys^, values^)


def _forest_under_search() raises:
    var data = _clf(64, 6, 16, 2)
    var fv = _forest_values()
    var forest = made(String("RandomForestClassifier"), fv[0], fv[1])
    var folds = every_fold(64)
    var keys: List[String] = ["estimator", "param_grid", "cv", "refit"]
    var values = List[SchemaValue]()
    values.append(forest.estimator_value())
    var depths: List[Int] = [4]
    values.append(grid_ints(String("max_depth"), depths))
    values.append(folds.value())
    values.append(named_bool(True))
    var search = Member(String("GridSearchCV"), keys^, values^)
    var member = _rfe(search, 3, String("best_estimator_.feature_importances_"))
    fit_y(member, data[0], 64, 6, data[1], 64, 1)
    var forest2 = made(String("RandomForestClassifier"), fv[0], fv[1])
    var leaf = _rfe(forest2, 3, String("feature_importances_"))
    fit_y(leaf, data[0], 64, 6, data[1], 64, 1)
    var s1 = bools_of(member, String("support_"))
    var s2 = bools_of(leaf, String("support_"))
    var r1 = ints_of(member, String("ranking_"))
    var r2 = ints_of(leaf, String("ranking_"))
    for c in range(6):  # small-loop(the features)
        require(s1[c] == s2[c] and r1[c] == r2[c], "RFE over the search ranks column " + String(c)
                + " other than RFE over the forest")
    require(same_f64(predict64(member, data[0], 64, 6), predict64(leaf, data[0], 64, 6)),
            "RFE over the search predicts other than RFE over the forest")
    _ = forest.handle
    _ = forest2.handle
    _ = search.handle
    _ = folds.member.handle


def _weighted_forest() raises:
    var data = _reg(64, 6, 17)
    var w = List[Float32](length=64, fill=0.0)
    for i in range(64):  # small-loop(fixture rows): numpy.linspace(0.5, 2.0, n)
        w[i] = Float32(0.5 + 1.5 * Float64(i) / 63.0)
    var fv = _forest_values()
    var forest = made(String("RandomForestRegressor"), fv[0], fv[1])
    var rfe = _rfe(forest, 3, String(""))
    fit_w(rfe, data[0], 64, 6, data[1], w)
    # the elimination over the forest's own WEIGHTED importances (every fit serves them since lane w520-s4a)
    var support = List[Bool](length=6, fill=True)
    var left = 6
    while left > 3:  # small-loop(the elimination rounds)
        var kept = List[Int]()
        for c in range(6):  # small-loop(the features)
            if support[c]:
                kept.append(c)
        var sub = take_cols(data[0], 64, 6, kept)
        var own = made(String("RandomForestRegressor"), fv[0], fv[1])
        own.fit(f32_matrix(sub, 64, len(kept), "X"), MemberMatrix(Int(data[1].unsafe_ptr()), 64, 1, MEMBER_F64),
                MemberMatrix(Int(w.unsafe_ptr()), 64, 1, MEMBER_F32), MEMBER_CLASSES_GIVEN, List[String](),
                List[SchemaValue]())
        _ = len(sub)  # w32-meta (meta2 row 14): viewed by the fit above; freed at its last use otherwise (part 6)
        var imp = own.attribute_as_f64(String("feature_importances_"))
        require(len(imp) == len(kept), "feature_importances_ is not one value per kept column")
        var weakest = 0
        for i in range(1, len(kept)):  # small-loop(the kept features): ties to the lowest column
            if imp[i] < imp[weakest]:
                weakest = i
        support[kept[weakest]] = False
        left -= 1
    var s = bools_of(rfe, String("support_"))
    for c in range(6):  # small-loop(the features)
        require(s[c] == support[c], "weighted RFE support_ differs from the weighted elimination at column " + String(c))
    _ = len(w)
    _ = len(data[1])  # viewed by the fits above (AGENTS.md part 6)
    _ = forest.handle


def _label_binarizer() raises:
    var y: List[Float64] = [3.0, 7.0]
    var lb = plain(String("LabelBinarizer"))
    lb.fit(MemberMatrix(), MemberMatrix(Int(y.unsafe_ptr()), 2, 1, MEMBER_F64), MemberMatrix(), MEMBER_CLASSES_LABELS)
    _ = len(y)
    var zeros = List[Float32](length=6, fill=0.0)
    var problem = String("")
    try:
        _ = apply_float64(lb, MEMBER_OP_INVERSE_TRANSFORM, zeros, 2, 3)
    except e:
        problem = String(e)
    expect_words(problem, "ValueError", "LabelBinarizer (binary) inverse_transform of three columns")


def _gbdt_keyword_words() raises:
    var data = _reg(40, 5, 18)
    var gb = made(String("GradientBoosting"), one_key("n_estimators"), one_value(named_int(4)))
    var rfe = _rfe(gb, 5, String(""))
    var ours = String("")
    try:
        rfe.fit(f32_matrix(data[0], 40, 5, "X"), MemberMatrix(Int(data[1].unsafe_ptr()), 40, 1, MEMBER_F64),
                MemberMatrix(), MEMBER_CLASSES_GIVEN, one_key("bogus"), one_value(named_int(1)))
    except e:
        ours = String(e)
    var own = made(String("GradientBoosting"), one_key("n_estimators"), one_value(named_int(4)))
    var theirs = String("")
    try:
        own.fit(f32_matrix(data[0], 40, 5, "X"), MemberMatrix(Int(data[1].unsafe_ptr()), 40, 1, MEMBER_F64),
                MemberMatrix(), MEMBER_CLASSES_GIVEN, one_key("bogus"), one_value(named_int(1)))
    except e:
        theirs = String(e)
    _ = len(data[1])
    expect_words(theirs, "unexpected keyword argument 'bogus'", "GradientBoosting.fit(bogus=1)")
    require(ours == theirs, "RFE(GradientBoosting).fit(bogus=1) says \"" + ours + "\", the booster says \"" + theirs + "\"")
    _ = gb.handle


def meta2_case(which: Int) raises:
    if which == 0:
        _bagging_seeds()
    elif which == 1:
        _bagging_classes()
    elif which == 2:
        _no_round_accepts()
    elif which == 3:
        _no_round_refusals()
    elif which == 4:
        _target_free_vote()
    elif which == 5:
        _roc_auc_mixture()
    elif which == 6:
        _voting_refusals()
    elif which == 7:
        _gbdt_weighted()
    elif which == 8:
        _gbdt_rounds()
    elif which == 9:
        _svm_rounds()
    elif which == 10:
        _table_getters()
    elif which == 11:
        _plain_getter_meta()
    elif which == 12:
        _rfe_refusals()
    elif which == 13:
        _forest_under_search()
    elif which == 14:
        _weighted_forest()
    elif which == 15:
        _label_binarizer()
    else:
        _gbdt_keyword_words()


def run_checks() raises:
    check_cases_serial("parity_a meta2", PARITY_META2_CASES, meta2_case)


def test_meta_members_and_rfe_rounds() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
