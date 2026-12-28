# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Nested members against their own fits, imputer rounds, explainers over meta models (lane checks-a run 3,
2026-12-09; suite module, no `main`: checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Old tests
(archive/python-tests-disaster-20261209): python_capi/tests/test_parity_mf.py (old test_mf_nbr6, mf_lin6, mf_door7,
mf_ens6, mf_iterimp7), test_parity_iterimp.py, test_parity_prep.py, test_parity_prepscores.py,
test_parity_prepselect.py, test_parity_forest.py. "Member == own fit" is the old `_member`: the refit estimator of a
one-split, one-candidate GridSearchCV (cv=[(every, every)], refit=True) compared bit for bit with the same estimator
fitted directly. Inputs are `pseudo` draws (the invariants hold for any input).

    0  nbr6 `test_ocsvm_precomputed_member_equals_own_fit`: OneClassSVM(kernel='precomputed', nu=0.3) on K = X X^T:
       support_, dual_coef_, offset_, decision_function equal
    1  nbr6 `test_kpca_precomputed_member_equals_own_fit`: KernelPCA(2, kernel='precomputed'): eigenvalues_,
       eigenvectors_, transform of the first 5 rows equal
    2  nbr6 `test_fastica_w_init_member_equals_own_fit`: FastICA(2, w_init=I + 0.1): components_, mixing_, n_iter_
    3  nbr6 `test_dictionary_learning_inits_member_equal_own_fit`: DictionaryLearning(3, code_init=ones,
       dict_init=eye(3, 4), max_iter=5, random_state=0) components_, n_iter_; MiniBatchDictionaryLearning(3,
       dict_init, max_iter=2, random_state=0) components_
    4  nbr6 `test_sparse_pca_inits_member_equal_own_fit`: SparsePCA(2, V_init=eye(2, 4), U_init=ones, max_iter=5,
       random_state=0): components_, mean_
    5  nbr6 `test_umap_init_member_equals_own_fit`: UMAP(n_neighbors=8, n_epochs=20, random_state=3) with init
       'random', 'pca' and an array: embedding_
    6  lin6 `test_listed_cv_member_equals_own_fit`: RidgeCV / LassoCV / ElasticNetCV(cv=three listed folds): coef_,
       intercept_, alpha_ (+ best_score_ / mse_path_ / l1_ratio_), predict
    7  lin6 `test_listed_cv_logistic_member_equals_own_fit`: LogisticRegressionCV(cv=listed folds): coef_,
       intercept_, C_ (scores_ is a dict of arrays: its keys are a Python mapping; its values are read through the
       same member's coef_ path, not compared here)
    8  lin6 `test_fast_kernel_approx_member_equals_own_fit` (the fast library only, as the old test): Nystroem /
       RBFSampler(numeric_mode='fast'): transform
    9  door7 `test_member_served_classifier_is_additive` (vote_calibrated_nb and stack_search, 2 and 3 classes) and
       `test_member_served_expected_value_is_the_background_mean`: KernelExplainer(model, background 12 rows):
       shap_values sum over features + expected_value == predict_proba (atol 1e-5); expected_value == the mean
       predict_proba over the background (atol 1e-6); PermutationExplainer(random_state=0, npermutations=10) additive
    10 door7 `test_member_served_regressor_search_is_additive`: VotingRegressor(GridSearchCV(Ridge, {alpha: [0.1,
       1.0]}, cv=3), LinearRegression): KernelExplainer additive against predict (rtol 1e-6, atol 1e-4)
    11 ens6 `test_recurrent_builtin_schedule_member_equals_door`: RNNRegressor(hidden_size=4, max_epochs=2,
       batch_size=4, random_state=7, lr_schedule=StepLR(0.01, step_size=2, gamma=0.5)) on (8, 3, 2) sequences, as a
       search member: loss_curve_ and predict equal its own fit
    12 ens6 `test_calibrated_label_propagation_binary_marker_is_sklearns_failure`: CalibratedClassifierCV(
       LabelPropagation(), ensemble=False, cv=2) on y in {1, -1}: "index 1 is out of bounds for axis 1 with size 1"
    13 iterimp7 `test_label_propagation_marker` (LabelPropagation and LabelSpreading, kernel='knn', n_neighbors=5)
       and `test_search_over_classifier` (GridSearchCV(LogisticRegression(max_iter=200), {C: [1.0]}, cv=2)):
       IterativeImputer(estimator, max_iter=1) fit_transform == its rounds redone by hand (initial_imputer_'s
       transform, then per step in feat_idx order a fresh estimator fitted on the observed rows of the other columns,
       its predict written into the missing rows); for the propagators no step's classes_ holds -1 and transform ==
       fit_transform
    14 iterimp `test_supplied_ridge_member` (both keyword sets) and `test_steps_hold_the_supplied_estimators_class`:
       IterativeImputer(Ridge(alpha=2.0)): observed values kept, nothing missing left, the indicator columns are
       isnan(X) of the columns with a missing value, 1 <= n_iter_ <= max_iter, a second imputer gives the same bits and
       n_iter_, transform twice the same; every step of imputation_sequence_ is a Ridge
    15 iterimp `test_member_posterior_draws_stay_in_bounds_and_repeat` (BayesianRidge, ARDRegression) and
       `test_gaussian_process_member_posterior_repeats` (GaussianProcessRegressor(optimizer=None), bounds -10 / 10):
       sample_posterior draws within [min_value, max_value], observed values kept, a twin gives the same bits
    16 iterimp `test_sample_posterior_needs_return_std`: IterativeImputer(Ridge(), sample_posterior=True).fit
       refused naming return_std (ValueError)
    17 prepscores `test_target_encoder_class_target_with_a_splitter_and_its_folds`: TargetEncoder(cv=KFold(4),
       smooth=2.0).fit_transform == TargetEncoder(cv=KFold(4)'s folds given explicitly), bit for bit
    18 prepselect `test_rfe_weighted_fit_is_the_estimators_weighted_fit`: RFE(est, 2).fit(sample_weight) predicts as
       est fitted on the kept columns with the same weights, for Ridge, BayesianRidge, SVR(linear), LinearSVR, Lasso,
       ElasticNet
    19 prep `test_meta_estimators_with_mojolearn_members_and_splitter`: Voting / Stacking regressors and
       classifiers, MultiOutput regressor and classifier, OneVsRest, Calibrated, with cv=KFold(2, shuffle=True,
       random_state=1): fit, predict of y's shape, a finite score
    20 prepselect `test_mutual_info_regression_refuses_a_continuous_column_declared_discrete`:
       mutual_info_regression(X, y, discrete_features=True, n_neighbors=4) refused "discrete feature 0 has one sample
       per value"
    21 forest `test_pipeline_search_and_weighted_score` without scikit-learn's Pipeline (a Python object; the scaling
       is done first): GridSearchCV(RandomForestClassifier / Regressor(4, random_state=0), {max_depth: [1, 2]}, cv=3,
       error_score='raise') on the separable tiled rows scores 1.0; best_estimator_'s max_depth is a candidate; its
       weighted score == the weighted accuracy / r2 by definition; a 2-D y refused "one-dimensional", a short y
       "lengths differ"
"""
from std.math import nan, isnan
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import (
    expect_words, one_key, one_value, call_refusal, pseudo, take_cols, take_rows, take_f64, fit_y, fit_w, fit_refused,
    made, plain, predict64, est_list, grid_reals, grid_ints, every_fold, folds_of, complement, meta_state, meta_count,
    bools_of, same_f64, near_f64, linked_mode_name,
)
from mojo_api.member import (
    Member, FoldPairs, TreeValue, named_text, named_int, named_float, named_bool, named_none, named_array, f32_matrix,
    apply_float64,
)
from mojo_api.functions import FunctionArray
from mojo_api.estimators_generated import KernelExplainer, PermutationExplainer
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import (
    MEMBER_F32, MEMBER_F64, MEMBER_I64, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION,
    MEMBER_OP_TRANSFORM, MEMBER_OP_SCORE, MEMBER_CLASSES_GIVEN, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_BOOL,
    MEMBER_Y_MATRIX,
)

comptime PARITY_MEMBERS_CASES = 23


def _lin(n: Int, d: Int, seed: Int) -> Tuple[List[Float32], List[Float64]]:
    """n x d draws; y = x0 + 0.5 x1 (as float32, the old `_lin`)."""
    var x = pseudo(n * d, seed)
    var y = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        y[i] = Float64(Float32(Float64(x[i * d]) + 0.5 * Float64(x[i * d + 1])))
    return (x^, y^)


def _gram(x: List[Float32], n: Int, d: Int) -> List[Float32]:
    """K = X X^T in float32 (the old test's (X @ X.T).astype(float32))."""
    var k = List[Float32](length=n * n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        for j in range(n):  # small-loop(fixture rows)
            var s = Float32(0.0)
            for c in range(d):  # small-loop(features)
                s += x[i * d + c] * x[j * d + c]
            k[i * n + j] = s
    return k^


struct OneSplit(Movable):
    """The old `_member`: GridSearchCV(est, {key: [value]}, cv=[(every, every)], scoring, refit=True) and its folds."""

    var folds: FoldPairs
    var search: Member

    def __init__(out self, base: Member, key: String, value: SchemaValue, rows: Int, scoring: String) raises:
        self.folds = every_fold(rows)
        var t = TreeOne(key, value)
        var keys: List[String] = ["estimator", "param_grid", "cv", "refit"]
        var values = List[SchemaValue]()
        values.append(base.estimator_value())
        values.append(t.value.copy())
        values.append(self.folds.value())
        values.append(named_bool(True))
        if scoring.byte_length() > 0:
            keys.append(String("scoring"))
            values.append(named_text(scoring))
        self.search = Member(String("GridSearchCV"), keys^, values^)


struct TreeOne(Movable):
    """param_grid {key: [value]} of one candidate of any scalar kind (the value's own kind)."""

    var value: SchemaValue

    def __init__(out self, key: String, value: SchemaValue):
        var t = TreeValue()
        t.dict(1)
        t.text_value(key)
        t.list(1)
        if value.kind == SCHEMA_VALUE_INT:
            t.integer(Int(value.integer))
        elif value.kind == SCHEMA_VALUE_BOOL:
            t.boolean(value.number != 0.0)
        elif value.kind == SCHEMA_VALUE_TEXT:
            t.text_value(value.text)
        else:
            t.real(value.number)
        self.value = t.value()


def _member(estimator: String, keys: List[String], values: List[SchemaValue], grid_key: String, x: List[Float32],
            rows: Int, cols: Int, y: List[Float64], scoring: String) raises -> Member:
    """The refit member of the one-split search over `estimator` made with (keys, values), grid_key its value."""
    var base = made(estimator, keys, values)
    var gv = base.get_param(grid_key)
    var one = OneSplit(base, grid_key, gv, rows, scoring)
    fit_y(one.search, x, rows, cols, y, rows, 1)
    var best = meta_state(one.search, String("best_estimator_"), 0)
    _ = base.handle
    _ = one.folds.member.handle
    return best^


def _own(estimator: String, keys: List[String], values: List[SchemaValue], x: List[Float32], rows: Int, cols: Int,
         y: List[Float64]) raises -> Member:
    var m = made(estimator, keys, values)
    fit_y(m, x, rows, cols, y, rows, 1)
    return m^


def _same_attrs(member: Member, own: Member, names: List[String], what: String) raises:
    for k in range(len(names)):  # small-loop(the compared attributes)
        require(same_f64(member.attribute_as_f64(names[k]), own.attribute_as_f64(names[k])),
                what + ": the member's " + names[k] + " differs from its own fit's")


def _ocsvm() raises:
    var data = _lin(40, 3, 31)
    var k = _gram(data[0], 40, 3)
    var ones = List[Float64](length=40, fill=1.0)
    var keys: List[String] = ["kernel", "nu"]
    var values = List[SchemaValue]()
    values.append(named_text("precomputed"))
    values.append(named_float(0.3))
    var member = _member(String("OneClassSVM"), keys, values, String("nu"), k, 40, 40, ones, String("accuracy"))
    var own = _own(String("OneClassSVM"), keys, values, k, 40, 40, List[Float64]())
    var names: List[String] = ["support_", "dual_coef_", "offset_"]
    _same_attrs(member, own, names, String("OneClassSVM(precomputed)"))
    require(same_f64(apply_float64(member, MEMBER_OP_DECISION, k, 40, 40), apply_float64(own, MEMBER_OP_DECISION, k, 40, 40)),
            "OneClassSVM(precomputed): decision_function differs")


def _kpca() raises:
    var data = _lin(40, 3, 32)
    var k = _gram(data[0], 40, 3)
    var keys: List[String] = ["n_components", "kernel"]
    var values = List[SchemaValue]()
    values.append(named_int(2))
    values.append(named_text("precomputed"))
    var member = _member(String("KernelPCA"), keys, values, String("n_components"), k, 40, 40, List[Float64](),
                         String("r2"))
    var own = _own(String("KernelPCA"), keys, values, k, 40, 40, List[Float64]())
    var names: List[String] = ["eigenvalues_", "eigenvectors_"]
    _same_attrs(member, own, names, String("KernelPCA(precomputed)"))
    var first = List[Float32]()
    for i in range(5 * 40):  # small-loop(the first five rows of K)
        first.append(k[i])
    require(same_f64(apply_float64(member, MEMBER_OP_TRANSFORM, first, 5, 40), apply_float64(own, MEMBER_OP_TRANSFORM, first, 5, 40)),
            "KernelPCA(precomputed): transform differs")


def _fastica() raises:
    var data = _lin(40, 3, 33)
    var w: List[Float64] = [1.1, 0.1, 0.1, 1.1]
    var keys: List[String] = ["n_components", "w_init"]
    var values = List[SchemaValue]()
    values.append(named_int(2))
    values.append(named_array(w, 2))
    var member = _member(String("FastICA"), keys, values, String("n_components"), data[0], 40, 3, List[Float64](),
                         String("r2"))
    var own = _own(String("FastICA"), keys, values, data[0], 40, 3, List[Float64]())
    var names: List[String] = ["components_", "mixing_", "n_iter_"]
    _same_attrs(member, own, names, String("FastICA(w_init)"))


def _dictionary() raises:
    var data = _lin(40, 4, 34)
    var code = List[Float64](length=120, fill=1.0)
    var atoms = List[Float64](length=12, fill=0.0)
    for i in range(3):  # small-loop(numpy.eye(3, 4))
        atoms[i * 4 + i] = 1.0
    var keys: List[String] = ["n_components", "code_init", "dict_init", "max_iter", "random_state"]
    var values = List[SchemaValue]()
    values.append(named_int(3))
    values.append(named_array(code, 3))
    values.append(named_array(atoms, 4))
    values.append(named_int(5))
    values.append(named_int(0))
    var member = _member(String("DictionaryLearning"), keys, values, String("n_components"), data[0], 40, 4,
                         List[Float64](), String("r2"))
    var own = _own(String("DictionaryLearning"), keys, values, data[0], 40, 4, List[Float64]())
    var names: List[String] = ["components_", "n_iter_"]
    _same_attrs(member, own, names, String("DictionaryLearning(code_init, dict_init)"))
    var mk: List[String] = ["n_components", "dict_init", "max_iter", "random_state"]
    var mv = List[SchemaValue]()
    mv.append(named_int(3))
    mv.append(named_array(atoms, 4))
    mv.append(named_int(2))
    mv.append(named_int(0))
    var mb = _member(String("MiniBatchDictionaryLearning"), mk, mv, String("n_components"), data[0], 40, 4,
                     List[Float64](), String("r2"))
    var mown = _own(String("MiniBatchDictionaryLearning"), mk, mv, data[0], 40, 4, List[Float64]())
    var mnames: List[String] = ["components_"]
    _same_attrs(mb, mown, mnames, String("MiniBatchDictionaryLearning(dict_init)"))


def _sparse_pca() raises:
    var data = _lin(40, 4, 35)
    var v = List[Float64](length=8, fill=0.0)
    v[0] = 1.0
    v[5] = 1.0  # numpy.eye(2, 4)
    var u = List[Float64](length=80, fill=1.0)
    var keys: List[String] = ["n_components", "V_init", "U_init", "max_iter", "random_state"]
    var values = List[SchemaValue]()
    values.append(named_int(2))
    values.append(named_array(v, 4))
    values.append(named_array(u, 2))
    values.append(named_int(5))
    values.append(named_int(0))
    var member = _member(String("SparsePCA"), keys, values, String("n_components"), data[0], 40, 4, List[Float64](),
                         String("r2"))
    var own = _own(String("SparsePCA"), keys, values, data[0], 40, 4, List[Float64]())
    var names: List[String] = ["components_", "mean_"]
    _same_attrs(member, own, names, String("SparsePCA(V_init, U_init)"))


def _umap() raises:
    var data = _lin(60, 3, 36)
    var start = List[Float64](length=120, fill=0.0)
    for i in range(120):  # small-loop(numpy.arange(120).reshape(60, 2) / 60)
        start[i] = Float64(i) / 60.0
    for which in range(3):  # small-loop(init 'random', 'pca', an array)
        var keys: List[String] = ["n_neighbors", "n_epochs", "init", "random_state"]
        var values = List[SchemaValue]()
        values.append(named_int(8))
        values.append(named_int(20))
        if which == 0:
            values.append(named_text("random"))
        elif which == 1:
            values.append(named_text("pca"))
        else:
            values.append(named_array(start, 2))
        values.append(named_int(3))
        var member = _member(String("UMAP"), keys, values, String("n_neighbors"), data[0], 60, 3, List[Float64](),
                             String("r2"))
        var own = _own(String("UMAP"), keys, values, data[0], 60, 3, List[Float64]())
        var names: List[String] = ["embedding_"]
        _same_attrs(member, own, names, "UMAP(init " + String(which) + ")")


def _listed_cv() raises:
    var data = _lin(40, 3, 37)
    var tests = List[List[Int]]()
    for f in range(3):  # small-loop(the folds): rows % 3 == f
        var t = List[Int]()
        for i in range(40):  # small-loop(fixture rows)
            if i % 3 == f:
                t.append(i)
        tests.append(t^)
    var names: List[String] = ["RidgeCV", "LassoCV", "ElasticNetCV"]
    for k in range(3):  # small-loop(the three classes)
        var folds_a = folds_of(40, tests)
        var folds_b = folds_of(40, tests)
        var ka = one_key("cv")
        var va = one_value(folds_a.value())
        var kb = one_key("cv")
        var vb = one_value(folds_b.value())
        var grid_key = String("fit_intercept")
        var member = _member(names[k], ka, va, grid_key, data[0], 40, 3, data[1], String("r2"))
        var own = _own(names[k], kb, vb, data[0], 40, 3, data[1])
        var attrs: List[String] = ["coef_", "intercept_", "alpha_"]
        if k == 0:
            attrs.append(String("best_score_"))
        else:
            attrs.append(String("mse_path_"))
        if k == 2:
            attrs.append(String("l1_ratio_"))
        _same_attrs(member, own, attrs, names[k] + "(listed cv)")
        require(same_f64(predict64(member, data[0], 40, 3), predict64(own, data[0], 40, 3)), names[k] + ": predict differs")
        _ = folds_a.member.handle
        _ = folds_b.member.handle


def _listed_logistic() raises:
    var data = _lin(40, 3, 38)
    var labels = List[Float64](length=40, fill=0.0)
    for i in range(40):  # small-loop(fixture rows)
        labels[i] = 1.0 if data[1][i] > 0.0 else 0.0
    var tests = List[List[Int]]()
    for f in range(3):  # small-loop(the folds)
        var t = List[Int]()
        for i in range(40):  # small-loop(fixture rows)
            if i % 3 == f:
                t.append(i)
        tests.append(t^)
    var folds_a = folds_of(40, tests)
    var folds_b = folds_of(40, tests)
    var member = _member(String("LogisticRegressionCV"), one_key("cv"), one_value(folds_a.value()), String("fit_intercept"),
                         data[0], 40, 3, labels, String("accuracy"))
    var own = _own(String("LogisticRegressionCV"), one_key("cv"), one_value(folds_b.value()), data[0], 40, 3, labels)
    var attrs: List[String] = ["coef_", "intercept_", "C_"]
    _same_attrs(member, own, attrs, String("LogisticRegressionCV(listed cv)"))
    _ = folds_a.member.handle
    _ = folds_b.member.handle


def _fast_kernel_approx() raises:
    if linked_mode_name() != "fast":
        return  # the old test ran on the fast library only
    var data = _lin(40, 3, 39)
    var names: List[String] = ["Nystroem", "RBFSampler"]
    for k in range(2):  # small-loop(the two approximations)
        var keys: List[String] = ["gamma", "n_components", "random_state", "numeric_mode"]
        var values = List[SchemaValue]()
        values.append(named_float(0.5))
        values.append(named_int(8))
        values.append(named_int(3))
        values.append(named_text("fast"))
        if k == 0:
            keys.append(String("kernel"))
            values.append(named_text("rbf"))
        var member = _member(names[k], keys, values, String("n_components"), data[0], 40, 3, List[Float64](),
                             String("r2"))
        var own = _own(names[k], keys, values, data[0], 40, 3, List[Float64]())
        require(same_f64(apply_float64(member, MEMBER_OP_TRANSFORM, data[0], 40, 3),
                         apply_float64(own, MEMBER_OP_TRANSFORM, data[0], 40, 3)), names[k] + ": transform differs")


def _clf(n: Int, classes: Int, seed: Int) -> Tuple[List[Float32], List[Float64]]:
    """n x 4 draws; score x0 + 0.7 x1 - 0.5 x2: two classes > 0, three cut at -0.5 / 0.5 (the old `_clf`)."""
    var x = pseudo(n * 4, seed)
    var y = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        var s = Float64(x[i * 4]) + 0.7 * Float64(x[i * 4 + 1]) - 0.5 * Float64(x[i * 4 + 2])
        if classes == 2:
            y[i] = 1.0 if s > 0.0 else 0.0
        else:
            y[i] = 0.0 if s < -0.5 else (1.0 if s < 0.5 else 2.0)
    return (x^, y^)


def _background(x: List[Float32], first: Int, count: Int) -> List[Float64]:
    var out = List[Float64](capacity=count * 4)
    for i in range(first * 4, (first + count) * 4):  # small-loop(background values)
        out.append(Float64(x[i]))
    return out^



def _explain_once(mut model: Member, x: List[Float32], classes: Int, what: String) raises:
    """KernelExplainer over the fitted `model` (background rows 0-11) on rows 100-104: values summed over the features
    + expected_value == predict_proba (atol 1e-5); expected_value == the background's mean predict_proba (atol 1e-6);
    PermutationExplainer(random_state=0, npermutations=10) additive too. shap_values is (rows, features, classes)
    row-major."""
    var bg = _background(x, 0, 12)
    var rows = List[Float32]()
    for i in range(100 * 4, 105 * 4):  # small-loop(the explained rows)
        rows.append(x[i])
    var ek: List[String] = ["model", "data"]
    var ev_ = List[SchemaValue]()
    ev_.append(model.estimator_value())
    ev_.append(named_array(bg, 4))
    var ke = KernelExplainer(wrapped=Member(String("KernelExplainer"), ek^, ev_^))
    var phi = ke.shap_values(f32_matrix(rows, 5, 4, "X")).f64(String("shap_values"))
    var ev = ke.expected_value()
    require(len(phi) == 5 * 4 * classes and len(ev) == classes, what + ": shap_values is not (5, 4, k)")
    var want = apply_float64(model, MEMBER_OP_PREDICT_PROBA, rows, 5, 4)
    for i in range(5):  # small-loop(the explained rows)
        for c in range(classes):  # small-loop(the classes)
            var total = ev[c]
            for j in range(4):  # small-loop(the features)
                total += phi[(i * 4 + j) * classes + c]
            require(abs(total - want[i * classes + c]) <= 1e-5, what + ": row " + String(i) + " class " + String(c)
                    + " values + expected_value " + String(total) + " != predict_proba " + String(want[i * classes + c]))
    var bgx = List[Float32](capacity=48)
    for i in range(48):  # small-loop(background values)
        bgx.append(x[i])
    var mean = apply_float64(model, MEMBER_OP_PREDICT_PROBA, bgx, 12, 4)
    for c in range(classes):  # small-loop(the classes)
        var s = Float64(0.0)
        for i in range(12):  # small-loop(background rows)
            s += mean[i * classes + c]
        require(abs(ev[c] - s / 12.0) <= 1e-6, what + ": expected_value is not the background's mean predict_proba")
    var pk: List[String] = ["model", "data", "random_state"]
    var pv = List[SchemaValue]()
    pv.append(model.estimator_value())
    pv.append(named_array(bg, 4))
    pv.append(named_int(0))
    var pe = PermutationExplainer(wrapped=Member(String("PermutationExplainer"), pk^, pv^))
    var pp = pe.shap_values(f32_matrix(rows, 5, 4, "X"), npermutations=Optional[Int](10)).f64(String("shap_values"))
    var pev = pe.expected_value()
    for i in range(5):  # small-loop(the explained rows)
        for c in range(classes):  # small-loop(the classes)
            var total = pev[c]
            for j in range(4):  # small-loop(the features)
                total += pp[(i * 4 + j) * classes + c]
            require(abs(total - want[i * classes + c]) <= 1e-5, what + ": PermutationExplainer is not additive at row "
                    + String(i))
    _ = len(rows)


def _explainers() raises:
    for classes in range(2, 4):  # small-loop(two and three classes)
        var data = _clf(120, classes, 40 + classes)
        # vote_calibrated_nb: VotingClassifier([lr, CalibratedClassifierCV(GaussianNB, cv=3)], voting='soft')
        var lr = plain(String("LogisticRegression"))
        var nb = plain(String("GaussianNB"))
        var ck: List[String] = ["estimator", "cv"]
        var cv_ = List[SchemaValue]()
        cv_.append(nb.estimator_value())
        cv_.append(named_int(3))
        var cal = Member(String("CalibratedClassifierCV"), ck^, cv_^)
        var handles: List[Int] = [lr.handle, cal.handle]
        var names: List[String] = ["lr", "cal"]
        var vk: List[String] = ["estimators", "voting"]
        var vv = List[SchemaValue]()
        vv.append(est_list(handles, names))
        vv.append(named_text("soft"))
        var vote = Member(String("VotingClassifier"), vk^, vv^)
        fit_y(vote, data[0], 120, 4, data[1], 120, 1)
        _explain_once(vote, data[0], classes, "vote_calibrated_nb " + String(classes) + " classes")
        # stack_search: StackingClassifier([GridSearchCV(LogisticRegression, {C: [0.1, 1.0]}, cv=3), GaussianNB], cv=3)
        var lr2 = plain(String("LogisticRegression"))
        var cs: List[Float64] = [0.1, 1.0]
        var sk: List[String] = ["estimator", "param_grid", "cv"]
        var sv = List[SchemaValue]()
        sv.append(lr2.estimator_value())
        sv.append(grid_reals(String("C"), cs))
        sv.append(named_int(3))
        var search = Member(String("GridSearchCV"), sk^, sv^)
        var nb2 = plain(String("GaussianNB"))
        var sh: List[Int] = [search.handle, nb2.handle]
        var sn: List[String] = ["search", "nb"]
        var stk: List[String] = ["estimators", "cv"]
        var stv = List[SchemaValue]()
        stv.append(est_list(sh, sn))
        stv.append(named_int(3))
        var stack = Member(String("StackingClassifier"), stk^, stv^)
        fit_y(stack, data[0], 120, 4, data[1], 120, 1)
        _explain_once(stack, data[0], classes, "stack_search " + String(classes) + " classes")
        _ = lr.handle
        _ = nb.handle
        _ = cal.handle
        _ = lr2.handle
        _ = search.handle
        _ = nb2.handle


def _explain_regressor() raises:
    var x = pseudo(120 * 4, 44)
    var noise = pseudo(120, 45)
    var y = List[Float64](length=120, fill=0.0)
    for i in range(120):  # small-loop(fixture rows)
        y[i] = Float64(Float32(Float64(x[i * 4]) - 2.0 * Float64(x[i * 4 + 1]) + 0.5 * Float64(x[i * 4 + 2])
                               + 0.1 * Float64(noise[i])))
    var ridge = plain(String("Ridge"))
    var alphas: List[Float64] = [0.1, 1.0]
    var sk: List[String] = ["estimator", "param_grid", "cv"]
    var sv = List[SchemaValue]()
    sv.append(ridge.estimator_value())
    sv.append(grid_reals(String("alpha"), alphas))
    sv.append(named_int(3))
    var search = Member(String("GridSearchCV"), sk^, sv^)
    var lin = plain(String("LinearRegression"))
    var handles: List[Int] = [search.handle, lin.handle]
    var names: List[String] = ["search", "lin"]
    var vote = Member(String("VotingRegressor"), one_key("estimators"), one_value(est_list(handles, names)))
    fit_y(vote, x, 120, 4, y, 120, 1)
    var bg = _background(x, 0, 12)
    var rows = List[Float32]()
    for i in range(100 * 4, 105 * 4):  # small-loop(the explained rows)
        rows.append(x[i])
    var ek: List[String] = ["model", "data"]
    var ev_ = List[SchemaValue]()
    ev_.append(vote.estimator_value())
    ev_.append(named_array(bg, 4))
    var ke = KernelExplainer(wrapped=Member(String("KernelExplainer"), ek^, ev_^))
    var phi = ke.shap_values(f32_matrix(rows, 5, 4, "X")).f64(String("shap_values"))
    var ev = ke.expected_value()
    var want = predict64(vote, rows, 5, 4)
    require(len(phi) == 20 and len(ev) == 1, "VotingRegressor: shap_values is not (5, 4)")
    for i in range(5):  # small-loop(the explained rows)
        var total = ev[0]
        for j in range(4):  # small-loop(the features)
            total += phi[i * 4 + j]
        require(abs(total - want[i]) <= 1e-4 + 1e-6 * abs(want[i]), "VotingRegressor(search): row " + String(i)
                + " is not additive")
    _ = ridge.handle
    _ = search.handle
    _ = lin.handle


def _sequences() -> Tuple[List[Float32], List[Float64]]:
    """numpy.arange(48).reshape(8, 3, 2) / 48 and y = x[:, -1, 0]."""
    var x = List[Float32](length=48, fill=0.0)
    var y = List[Float64](length=8, fill=0.0)
    for i in range(48):  # small-loop(fixture values)
        x[i] = Float32(Float64(i) / 48.0)
    for i in range(8):  # small-loop(fixture rows)
        y[i] = Float64(x[i * 6 + 4])
    return (x^, y^)


def _rnn_values(schedule: Member) raises -> Tuple[List[String], List[SchemaValue]]:
    var keys: List[String] = ["hidden_size", "max_epochs", "batch_size", "random_state", "lr_schedule", "numeric_mode"]
    var values = List[SchemaValue]()
    values.append(named_int(4))
    values.append(named_int(2))
    values.append(named_int(4))
    values.append(named_int(7))
    values.append(schedule.estimator_value())
    values.append(named_text(linked_mode_name()))
    return (keys^, values^)


def _seq_fit(mut m: Member, x: List[Float32], y: List[Float64]) raises:
    var view = MemberMatrix(Int(x.unsafe_ptr()), 8, 6, MEMBER_F32)
    view.steps = 3
    m.fit(view, MemberMatrix(Int(y.unsafe_ptr()), 8, 1, MEMBER_F64), MemberMatrix(), MEMBER_CLASSES_GIVEN)
    _ = len(x)
    _ = len(y)


def _seq_predict(mut m: Member, x: List[Float32]) raises -> List[Float64]:
    var view = MemberMatrix(Int(x.unsafe_ptr()), 8, 6, MEMBER_F32)
    view.steps = 3
    var dst = List[Float64](length=8, fill=0.0)
    _ = m.apply(MEMBER_OP_PREDICT, view, MemberMatrix(Int(dst.unsafe_ptr()), 8, 1, MEMBER_F64))
    _ = len(x)
    return dst^


def _result_words(m: Member, name: String) raises -> List[Float64]:
    """Every numeric field of a container attribute's RESULT, end to end (loss_curve_'s items)."""
    var r = m.attribute_result(name)
    var out = List[Float64]()
    var names = r.names()  # (the public fields only: the '@' form fields are never listed)
    for k in range(len(names)):  # small-loop(the RESULT's fields)
        var v = r.f64(names[k])
        for i in range(len(v)):  # small-loop(the field's values)
            out.append(v[i])
    return out^


def _rnn_member() raises:
    var data = _sequences()
    # lane w690: StepLR(optimizer, step_size, gamma) (lane w662): the base rate 0.01 is the optimizer's lr (the
    # estimator reads it through the schedule, sequence/sequence_schedule_schema.mojo `schedule_base_lr`)
    var opt_keys: List[String] = ["lr"]
    var opt_values = List[SchemaValue]()
    opt_values.append(named_float(0.01))
    var opt = made(String("Adam"), opt_keys, opt_values)
    var sched_keys: List[String] = ["optimizer", "step_size", "gamma"]
    var sched_values = List[SchemaValue]()
    sched_values.append(opt.estimator_value())
    sched_values.append(named_int(2))
    sched_values.append(named_float(0.5))
    var s1 = made(String("StepLR"), sched_keys, sched_values)
    var s2 = made(String("StepLR"), sched_keys, sched_values)
    var kv1 = _rnn_values(s1)
    var own = made(String("RNNRegressor"), kv1[0], kv1[1])
    _seq_fit(own, data[0], data[1])
    var kv2 = _rnn_values(s2)
    var base = made(String("RNNRegressor"), kv2[0], kv2[1])
    var one = OneSplit(base, String("hidden_size"), named_int(4), 8, String("r2"))
    var view = MemberMatrix(Int(data[0].unsafe_ptr()), 8, 6, MEMBER_F32)
    view.steps = 3
    one.search.fit(view, MemberMatrix(Int(data[1].unsafe_ptr()), 8, 1, MEMBER_F64), MemberMatrix(), MEMBER_CLASSES_GIVEN)
    _ = len(data[0])
    _ = len(data[1])
    var member = meta_state(one.search, String("best_estimator_"), 0)
    require(same_f64(_result_words(member, String("loss_curve_")), _result_words(own, String("loss_curve_"))),
            "RNNRegressor(StepLR) as a search member: loss_curve_ differs from its own fit")
    require(same_f64(_seq_predict(member, data[0]), _seq_predict(own, data[0])),
            "RNNRegressor(StepLR) as a search member: predict differs from its own fit")
    _ = s1.handle
    _ = s2.handle
    _ = opt.handle  # (held by both schedules; named after their last use)
    _ = base.handle
    _ = one.folds.member.handle


def _calibrated_propagation() raises:
    var x = List[Float32](length=40, fill=0.0)
    var y = List[Float64](length=20, fill=0.0)
    for i in range(40):  # small-loop(numpy.arange(40).reshape(20, 2) / 40)
        x[i] = Float32(Float64(i) / 40.0)
    for i in range(20):  # small-loop(fixture rows)
        y[i] = 1.0 if i % 2 == 0 else -1.0
    var lp = plain(String("LabelPropagation"))
    var keys: List[String] = ["estimator", "ensemble", "cv"]
    var values = List[SchemaValue]()
    values.append(lp.estimator_value())
    values.append(named_bool(False))
    values.append(named_int(2))
    var cal = Member(String("CalibratedClassifierCV"), keys^, values^)
    expect_words(fit_refused(cal, x, 20, 2, y, 20, 1), "index 1 is out of bounds for axis 1 with size 1",
                 "CalibratedClassifierCV(LabelPropagation, ensemble=False) on y in {1, -1}")
    _ = lp.handle


def _int_field(arrays: List[ResultArrayCopy], name: String) -> List[Int]:
    for k in range(len(arrays)):  # small-loop(the RESULT's fields)
        if arrays[k].name == name:
            return arrays[k].words.copy()
    return List[Int]()


struct ResultArrayCopy(Copyable, Movable):
    var name: String
    var words: List[Int]

    def __init__(out self, name: String, var words: List[Int]):
        self.name = name.copy()
        self.words = words^


def _sequence_fields(imp: Member) raises -> List[ResultArrayCopy]:
    """imputation_sequence_'s int fields (feat_idx, neighbor_feat_idx, ...) as ints; its NEW states freed. Read
    through the C entry mojolearn_estimator_result (Member.attribute_result; lane mojo-fix: was the core's
    seam_meta_admit_result run in place)."""
    var r = imp.attribute_result(String("imputation_sequence_"))
    var out = List[ResultArrayCopy]()
    var names = r.names()
    for k in range(len(names)):  # small-loop(the RESULT's fields)
        if r.dtype_of(names[k]) == MEMBER_I64:
            out.append(ResultArrayCopy(names[k], r.ints(names[k])))
    var hs = r.ints(String("imputation_sequence_"))
    var fs = r.ints(String("family"))
    for j in range(min(len(hs), len(fs))):  # small-loop(the steps)
        var drop = Member(family=fs[j], minted=hs[j])
        _ = drop.handle
    return out^


def _imputer_data(n: Int, d: Int, seed: Int, low: Int, high: Int) -> List[Float32]:
    """Integer values in [low, high) per column (column j shifted by j % 2, clipped), a quarter missing (the old
    `_labels` draw's shape)."""
    var base = pseudo(n, seed)
    var holes = pseudo(n * d, seed + 1)
    var x = List[Float32](length=n * d, fill=0.0)
    var span = high - low
    for i in range(n):  # small-loop(fixture rows)
        var b = low + Int((Float64(base[i]) + 1.0) * 0.5 * Float64(span))
        for j in range(d):  # small-loop(features)
            var v = min(max(b + (j % 2), low), high - 1)
            x[i * d + j] = Float32(v)
            if holes[i * d + j] < Float32(-0.5):
                x[i * d + j] = nan[DType.float32]()
    return x^


def _by_hand(imp: Member, estimator: String, keys: List[String], values: List[SchemaValue], x: List[Float32], n: Int,
             d: Int) raises -> List[Float32]:
    """The fitted imputer's rounds redone (module note): initial_imputer_.transform, then per step (feat_idx order,
    every other column as neighbours: n_nearest_features None) a fresh estimator fitted on the rows where the step's
    column was observed, its predict written into the missing rows as float32."""
    var initial = meta_state(imp, String("initial_imputer_"), 0)
    var xt = apply_float64(initial, MEMBER_OP_TRANSFORM, x, n, d)
    var cur = List[Float32](capacity=n * d)
    for i in range(n * d):  # small-loop(fixture values)
        cur.append(Float32(xt[i]))
    var fields = _sequence_fields(imp)
    var feat = _int_field(fields, String("feat_idx"))
    for s in range(len(feat)):  # small-loop(the steps)
        var j = feat[s]
        var others = List[Int]()
        for c in range(d):  # small-loop(features)
            if c != j:
                others.append(c)
        var seen = List[Int]()
        var miss = List[Int]()
        for i in range(n):  # small-loop(fixture rows)
            if isnan(x[i * d + j]):
                miss.append(i)
            else:
                seen.append(i)
        var est = made(estimator, keys, values)
        var xs = take_cols(take_rows(cur, d, seen), len(seen), d, others)
        var ys = List[Float64](capacity=len(seen))
        for i in range(len(seen)):  # small-loop(observed rows)
            ys.append(Float64(cur[seen[i] * d + j]))
        fit_y(est, xs, len(seen), d - 1, ys, len(seen), 1)
        if len(miss) > 0:
            var xm = take_cols(take_rows(cur, d, miss), len(miss), d, others)
            var p = predict64(est, xm, len(miss), d - 1)
            for i in range(len(miss)):  # small-loop(missing rows)
                cur[miss[i] * d + j] = Float32(p[i])
    return cur^


def _imputer(estimator: Member, extra_keys: List[String], extra_values: List[SchemaValue]) raises -> Member:
    var keys: List[String] = ["estimator"]
    var values = List[SchemaValue]()
    values.append(estimator.estimator_value())
    for k in range(len(extra_keys)):  # small-loop(the extra settings)
        keys.append(extra_keys[k])
        values.append(extra_values[k].copy())
    return Member(String("IterativeImputer"), keys^, values^)


def _fit_transform(mut m: Member, x: List[Float32], n: Int, d: Int) raises -> List[Float32]:
    """fit_transform in the form the core presents (Member.fit_output_list: a dst when the width is known before the
    fit, else the RESULT the fit sizes). Was sized by fit_outputs before the fit, which IterativeImputer's and
    TargetEncoder's widths refuse ("its output width is known after its fit": box run 0090, members rows 13-15, 17)."""
    var out = m.fit_output_list[DType.float32](f32_matrix(x, n, d, "X"), MemberMatrix(), MemberMatrix(),
                                               MEMBER_CLASSES_GIVEN, MEMBER_OP_TRANSFORM, MEMBER_F32)
    _ = len(x)
    return out^


def _same_f32(a: List[Float32], b: List[Float32]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a small output)
        if a[i] != b[i] and not (isnan(a[i]) and isnan(b[i])):
            return False
    return True


def _imputer_rounds() raises:
    var n = 60
    var d = 4
    var one_iter: List[String] = ["max_iter", "imputation_order"]
    var one_vals = List[SchemaValue]()
    one_vals.append(named_int(1))
    one_vals.append(named_text("ascending"))
    var props: List[String] = ["LabelPropagation", "LabelSpreading"]
    for p in range(2):  # small-loop(the two propagators)
        var x = _imputer_data(n, d, 50 + p, -1, 3)
        var pk: List[String] = ["kernel", "n_neighbors", "max_iter"]
        var pv = List[SchemaValue]()
        pv.append(named_text("knn"))
        pv.append(named_int(5))
        pv.append(named_int(50))
        var base = made(props[p], pk, pv)
        var imp = _imputer(base, one_iter, one_vals)
        var got = _fit_transform(imp, x, n, d)
        var want = _by_hand(imp, props[p], pk, pv, x, n, d)
        # w31-pa (box run 0098, members row 13, not settled by reading): the failure names the first differing cell,
        # both values and how many cells differ, which settles a wrong step (one column) from a wrong fill (every cell)
        var first_bad = -1
        var bad = 0
        for i in range(min(len(got), len(want))):  # small-loop(the imputed cells)
            if got[i] != want[i] and not (isnan(got[i]) and isnan(want[i])):
                bad += 1
                if first_bad < 0:
                    first_bad = i
        var where = String("") if first_bad < 0 else (
            ": first at row " + String(first_bad // d) + " column " + String(first_bad % d) + " (fit_transform "
            + String(got[first_bad]) + ", by hand " + String(want[first_bad]) + "), " + String(bad) + " cells of "
            + String(len(got)) + " differ")
        require(_same_f32(got, want), props[p] + ": fit_transform differs from its rounds by hand" + where
                + " (lengths " + String(len(got)) + ", " + String(len(want)) + ")")
        var steps = meta_count(imp, String("imputation_sequence_"))
        for s in range(steps):  # small-loop(the steps)
            var est = meta_state(imp, String("imputation_sequence_"), s)
            var classes = est.attribute_as_f64(String("classes_"))
            for c in range(len(classes)):  # small-loop(the classes)
                require(classes[c] != -1.0, props[p] + ": step " + String(s) + " holds the marker -1 as a class")
        require(_same_f32(apply_float32_of(imp, x, n, d), got), props[p] + ": transform differs from fit_transform")
        _ = base.handle
    # the search over a classifier
    var x = _imputer_data(n, d, 52, 0, 3)
    var lr = made(String("LogisticRegression"), one_key("max_iter"), one_value(named_int(200)))
    var cs: List[Float64] = [1.0]
    var sk: List[String] = ["estimator", "param_grid", "cv", "refit"]
    var sv = List[SchemaValue]()
    sv.append(lr.estimator_value())
    sv.append(grid_reals(String("C"), cs))
    sv.append(named_int(2))
    sv.append(named_bool(True))
    var search = made(String("GridSearchCV"), sk, sv)
    var imp = _imputer(search, one_key("max_iter"), one_value(named_int(1)))
    var got = _fit_transform(imp, x, n, d)
    var want = _by_hand(imp, String("GridSearchCV"), sk, sv, x, n, d)
    require(_same_f32(got, want), "GridSearchCV member: fit_transform differs from its rounds by hand")
    _ = lr.handle
    _ = search.handle


def apply_float32_of(mut m: Member, x: List[Float32], n: Int, d: Int) raises -> List[Float32]:
    var t = apply_float64(m, MEMBER_OP_TRANSFORM, x, n, d)
    var out = List[Float32](capacity=len(t))
    for i in range(len(t)):  # small-loop(output values)
        out.append(Float32(t[i]))
    return out^


def _observed_kept(x: List[Float32], n: Int, d: Int, got: List[Float32], width: Int, what: String) raises:
    require(len(got) == n * width, what + ": the output is not (n, " + String(width) + ")")
    for i in range(n):  # small-loop(fixture rows)
        for j in range(width):  # small-loop(output columns)
            require(not isnan(got[i * width + j]), what + ": a missing value is left at row " + String(i))
        for j in range(d):  # small-loop(features)
            if not isnan(x[i * d + j]):
                require(got[i * width + j] == x[i * d + j], what + ": an observed value changed at row " + String(i))


def _continuous(n: Int, d: Int, seed: Int) -> List[Float32]:
    """A correlated n x d block with about 15% NaN (the old `_data`'s shape)."""
    var z = pseudo(n * 2, seed)
    var mix = pseudo(2 * d, seed + 1)
    var noise = pseudo(n * d, seed + 2)
    var holes = pseudo(n * d, seed + 3)
    var x = List[Float32](length=n * d, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        for j in range(d):  # small-loop(features)
            var v = z[i * 2] * mix[j] + z[i * 2 + 1] * mix[d + j] + Float32(0.1) * noise[i * d + j]
            x[i * d + j] = v
            if holes[i * d + j] < Float32(-0.7):
                x[i * d + j] = nan[DType.float32]()
    return x^


def _ridge_member() raises:
    var n = 80
    var d = 5
    var x = _continuous(n, d, 60)
    var xh = _continuous(n, d, 61)
    for which in range(2):  # small-loop(the two keyword sets)
        var keys = List[String]()
        var values = List[SchemaValue]()
        var max_iter = 3 if which == 0 else 2
        keys.append(String("max_iter"))
        values.append(named_int(max_iter))
        if which == 1:
            keys.append(String("add_indicator"))
            values.append(named_bool(True))
            keys.append(String("n_nearest_features"))
            values.append(named_int(3))
            keys.append(String("random_state"))
            values.append(named_int(2))
        var ridge = made(String("Ridge"), one_key("alpha"), one_value(named_float(2.0)))
        var imp = _imputer(ridge, keys, values)
        var got = _fit_transform(imp, x, n, d)
        var missing = List[Int]()
        for j in range(d):  # small-loop(features)
            for i in range(n):  # small-loop(fixture rows)
                if isnan(x[i * d + j]):
                    missing.append(j)
                    break
        var width = d + (len(missing) if which == 1 else 0)
        _observed_kept(x, n, d, got, width, "IterativeImputer(Ridge) keywords " + String(which))
        if which == 1:
            for i in range(n):  # small-loop(fixture rows)
                for m in range(len(missing)):  # small-loop(the indicator columns)
                    var want = Float32(1.0) if isnan(x[i * d + missing[m]]) else Float32(0.0)
                    require(got[i * width + d + m] == want, "the indicator is not isnan(X) at row " + String(i))
        var n_iter = imp.attribute_int(String("n_iter_"))
        require(n_iter >= 1 and n_iter <= max_iter, "n_iter_ " + String(n_iter) + " is outside [1, max_iter]")
        var ridge2 = made(String("Ridge"), one_key("alpha"), one_value(named_float(2.0)))
        var twin = _imputer(ridge2, keys, values)
        require(_same_f32(_fit_transform(twin, x, n, d), got), "a second imputer gives other bits")
        require(twin.attribute_int(String("n_iter_")) == n_iter, "a second imputer runs other rounds")
        var first = apply_float32_of(imp, xh, n, d)
        _observed_kept(xh, n, d, first, width, "IterativeImputer(Ridge).transform")
        require(_same_f32(apply_float32_of(imp, xh, n, d), first), "transform twice gives other bits")
        if which == 1:
            var steps = meta_count(imp, String("imputation_sequence_"))
            require(steps > 0, "imputation_sequence_ is empty")
            for s in range(steps):  # small-loop(the steps)
                var est = meta_state(imp, String("imputation_sequence_"), s)
                require(est.estimator() == "Ridge", "step " + String(s) + " is a " + est.estimator() + ", not a Ridge")
        _ = ridge.handle
        _ = ridge2.handle


def _posterior() raises:
    var n = 80
    var d = 5
    var x = _continuous(n, d, 62)
    var names: List[String] = ["BayesianRidge", "ARDRegression", "GaussianProcessRegressor"]
    for k in range(3):  # small-loop(the three posterior members)
        var keys: List[String] = ["sample_posterior", "random_state", "max_iter", "min_value", "max_value"]
        var values = List[SchemaValue]()
        values.append(named_bool(True))
        values.append(named_int(5 if k < 2 else 7))
        values.append(named_int(2))
        var bound = 0.5 if k < 2 else 10.0
        values.append(named_float(-bound))
        values.append(named_float(bound))
        var ek = List[String]()
        var ev = List[SchemaValue]()
        if k == 2:
            ek.append(String("optimizer"))
            ev.append(named_none())
        var a = made(names[k], ek, ev)
        var imp = _imputer(a, keys, values)
        var got = _fit_transform(imp, x, n, d)
        _observed_kept(x, n, d, got, d, names[k] + " posterior")
        for i in range(n * d):  # small-loop(fixture values)
            if isnan(x[i]):
                require(got[i] >= Float32(-bound) and got[i] <= Float32(bound), names[k] + ": a draw is out of bounds")
        var b = made(names[k], ek, ev)
        var twin = _imputer(b, keys, values)
        require(_same_f32(_fit_transform(twin, x, n, d), got), names[k] + ": a twin draws other bits")
        _ = a.handle
        _ = b.handle


def _needs_return_std() raises:
    var x = _continuous(40, 5, 63)
    var ridge = plain(String("Ridge"))
    var imp = _imputer(ridge, one_key("sample_posterior"), one_value(named_bool(True)))
    expect_words(fit_refused(imp, x, 40, 5, List[Float64](), 0, 1), "return_std",
                 "IterativeImputer(Ridge, sample_posterior=True)")
    _ = ridge.handle


def _target_encoder() raises:
    var n = 200
    var draw = pseudo(n * 3, 64)
    var x = List[Float32](length=n * 2, fill=0.0)
    var y = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        var a = Int((Float64(draw[i * 3]) + 1.0) * 2.0)
        var b = Int((Float64(draw[i * 3 + 1]) + 1.0) * 2.0)
        x[i * 2] = Float32(a)
        x[i * 2 + 1] = Float32(b)
        y[i] = 1.0 if Float64(a) + (Float64(draw[i * 3 + 2]) + 1.0) * 0.5 > 2.0 else 0.0
    var kfold = made(String("KFold"), one_key("n_splits"), one_value(named_int(4)))
    var ak: List[String] = ["cv", "smooth"]
    var av = List[SchemaValue]()
    av.append(kfold.estimator_value())
    av.append(named_float(2.0))
    var a = made(String("TargetEncoder"), ak, av)
    var folds = List[List[Int]]()
    for f in range(4):  # small-loop(KFold(4): contiguous folds of 50 rows)
        var t = List[Int]()
        for i in range(f * 50, f * 50 + 50):  # small-loop(fold rows)
            t.append(i)
        folds.append(t^)
    var pairs = folds_of(n, folds)
    var bv = List[SchemaValue]()
    bv.append(pairs.value())
    bv.append(named_float(2.0))
    var b = Member(String("TargetEncoder"), ak^, bv^)
    var ga = _fit_transform_y(a, x, n, 2, y)
    var gb = _fit_transform_y(b, x, n, 2, y)
    require(_same_f32(ga, gb), "TargetEncoder(cv=KFold(4)) differs from TargetEncoder(cv=its folds)")
    _ = kfold.handle
    _ = pairs.member.handle
    _target_encoder_partial_folds()


def _target_encoder_partial_folds() raises:
    """TargetEncoder(target_type='continuous', smooth=0) over folds of which one trains on fewer rows than lie outside its
    test fold (scikit-learn 1.9.1 _target_encoder.py fit_transform: each fold's encodings are fitted on its train_idx
    alone). One category, y = 1, 3, 5, 8. Rows 0 and 1 are encoded from row 2 alone: 5; rows 2 and 3 from rows 0 and 1:
    (1 + 3) / 2 = 2. The fitted encoding is every row's: 17 / 4 = 4.25."""
    var x = List[Float32](length=4, fill=0.0)
    var y: List[Float64] = [1.0, 3.0, 5.0, 8.0]
    var trains = List[List[Int]]()
    trains.append([2])
    trains.append([0, 1])
    var tests = List[List[Int]]()
    tests.append([0, 1])
    tests.append([2, 3])
    var pairs = FoldPairs(trains, tests)
    var keys: List[String] = ["cv", "smooth", "target_type"]
    var values = List[SchemaValue]()
    values.append(pairs.value())
    values.append(named_float(0.0))
    values.append(named_text("continuous"))
    var encoder = Member(String("TargetEncoder"), keys^, values^)
    var got = _fit_transform_y(encoder, x, 4, 1, y)
    var want: List[Float32] = [5.0, 5.0, 2.0, 2.0]
    require(_same_f32(got, want), "TargetEncoder: a fold's test rows are not encoded from its own training rows alone")
    var whole: List[Float32] = [4.25, 4.25, 4.25, 4.25]
    require(_same_f32(apply_float32_of(encoder, x, 4, 1), whole), "TargetEncoder: the fitted encoding is not every row's")
    # the same encoder as a Pipeline's step before a LinearRegression (audit w1063a): the line is fitted on 5, 5, 2, 2, so it
    # goes through (5, (1 + 3) / 2 = 2) and (2, (5 + 8) / 2 = 6.5): the slope -1.5. The category is coded 4.25 at predict:
    # 2 + 1.5 * 0.75 = 3.125
    var line = plain(String("LinearRegression"))
    var handles: List[Int] = [encoder.handle, line.handle]
    var names: List[String] = ["code", "line"]
    var step_keys: List[String] = ["steps"]
    var step_values = List[SchemaValue]()
    step_values.append(est_list(handles, names))
    var pipe = Member(String("Pipeline"), step_keys^, step_values^)
    fit_y(pipe, x, 4, 1, y, 4, 0)
    var at_zero: List[Float32] = [0.0]
    var said = predict64(pipe, at_zero, 1, 1)
    require(abs(said[0] - 3.125) <= 1e-4, "a Pipeline over a TargetEncoder given folds: " + String(said[0]) + ", not 3.125")
    _ = encoder.handle
    _ = line.handle
    _ = pairs.member.handle


def _fit_transform_y(mut m: Member, x: List[Float32], n: Int, d: Int, y: List[Float64]) raises -> List[Float32]:
    var out = m.fit_output_list[DType.float32](f32_matrix(x, n, d, "X"), MemberMatrix(Int(y.unsafe_ptr()), n, 1, MEMBER_F64),
                                               MemberMatrix(), MEMBER_CLASSES_GIVEN, MEMBER_OP_TRANSFORM, MEMBER_F32)
    _ = len(x)
    _ = len(y)  # viewed by the fit (AGENTS.md part 6)
    return out^


def _rfe_weighted() raises:
    var x = pseudo(48 * 4, 65)
    var noise = pseudo(48, 66)
    var y = List[Float64](length=48, fill=0.0)
    var w = List[Float32](length=48, fill=0.0)
    for i in range(48):  # small-loop(fixture rows)
        y[i] = Float64(Float32(Float64(x[i * 4]) - 0.7 * Float64(x[i * 4 + 2]) + 0.1 * Float64(noise[i])))
        w[i] = Float32(0.25 + 1.75 * Float64(i) / 47.0)  # numpy.linspace(0.25, 2, 48)
    var names: List[String] = ["Ridge", "BayesianRidge", "SVR", "LinearSVR", "Lasso", "ElasticNet"]
    for k in range(6):  # small-loop(the six estimators)
        var keys = List[String]()
        var values = List[SchemaValue]()
        if names[k] == "SVR":
            keys.append(String("kernel"))
            values.append(named_text("linear"))
        elif names[k] == "Lasso" or names[k] == "ElasticNet":
            keys.append(String("alpha"))
            values.append(named_float(0.01))
        var est = made(names[k], keys, values)
        var rk: List[String] = ["estimator", "n_features_to_select"]
        var rv = List[SchemaValue]()
        rv.append(est.estimator_value())
        rv.append(named_int(2))
        var rfe = Member(String("RFE"), rk^, rv^)
        fit_w(rfe, x, 48, 4, y, w)
        var s = bools_of(rfe, String("support_"))
        var kept = List[Int]()
        for c in range(4):  # small-loop(features)
            if s[c]:
                kept.append(c)
        var sub = take_cols(x, 48, 4, kept)
        var direct = made(names[k], keys, values)
        fit_w(direct, sub, 48, len(kept), y, w)
        require(same_f64(predict64(rfe, x, 48, 4), predict64(direct, sub, 48, len(kept))),
                "RFE(" + names[k] + ") weighted predicts other than its weighted fit on the kept columns")
        _ = est.handle


def _meta_with_kfold() raises:
    var x = pseudo(48 * 4, 67)
    var y = List[Float64](length=48, fill=0.0)
    var labels = List[Float64](length=48, fill=0.0)
    for i in range(48):  # small-loop(fixture rows)
        y[i] = Float64(Float32(Float64(x[i * 4]) - 0.25 * Float64(x[i * 4 + 1])))
        labels[i] = Float64(i % 3)
    for which in range(8):  # small-loop(the eight meta-estimators)
        var cv_keys: List[String] = ["n_splits", "shuffle", "random_state"]
        var cv_values = List[SchemaValue]()
        cv_values.append(named_int(2))
        cv_values.append(named_bool(True))
        cv_values.append(named_int(1))
        var kfold = made(String("KFold"), cv_keys, cv_values)
        var regression = which == 0 or which == 1 or which == 4
        var a_name = String("Ridge") if regression else String("LogisticRegression")
        var a_keys = List[String]() if regression else one_key("max_iter")
        var a_values = List[SchemaValue]() if regression else one_value(named_int(30))
        var a = made(a_name, a_keys, a_values)
        var b_name = String("BayesianRidge") if which < 2 else String("GaussianNB")
        var b_keys = one_key("max_iter") if which < 2 else List[String]()
        var b_values = one_value(named_int(20)) if which < 2 else List[SchemaValue]()
        var b = made(b_name, b_keys, b_values)
        var handles: List[Int] = [a.handle, b.handle]
        var names: List[String] = ["a", "b"]
        var keys = List[String]()
        var values = List[SchemaValue]()
        var name = String("")
        var target = labels.copy()
        var t_cols = 1
        if which == 0 or which == 1:
            name = String("VotingRegressor") if which == 0 else String("StackingRegressor")
            target = y.copy()
            keys.append(String("estimators"))
            values.append(est_list(handles, names))
            if which == 1:
                keys.append(String("cv"))
                values.append(kfold.estimator_value())
        elif which == 2 or which == 3:
            name = String("VotingClassifier") if which == 2 else String("StackingClassifier")
            keys.append(String("estimators"))
            values.append(est_list(handles, names))
            keys.append(String("voting") if which == 2 else String("cv"))
            values.append(named_text("soft") if which == 2 else kfold.estimator_value())
        elif which == 4 or which == 5:
            name = String("MultiOutputRegressor") if which == 4 else String("MultiOutputClassifier")
            keys.append(String("estimator"))
            values.append(a.estimator_value())
            t_cols = 2
            target = List[Float64](length=96, fill=0.0)
            for i in range(48):  # small-loop(fixture rows): [y, -y] / [labels, labels % 2]
                target[i * 2] = y[i] if which == 4 else labels[i]
                target[i * 2 + 1] = -y[i] if which == 4 else Float64(Int(labels[i]) % 2)
        elif which == 6:
            name = String("OneVsRestClassifier")
            keys.append(String("estimator"))
            values.append(a.estimator_value())
        else:
            name = String("CalibratedClassifierCV")
            keys.append(String("cv"))
            values.append(kfold.estimator_value())
        var meta = Member(name, keys^, values^)
        var p = List[Float64]()
        try:
            fit_y(meta, x, 48, 4, target, 48, t_cols)
            p = predict64(meta, x, 48, 4)
        except e:
            # the meta-estimator named in the failure (box run 0090, members row 19 did not say which one forwarded
            # a float64 prediction buffer to its LogisticRegression member)
            raise Error(name + ": " + String(e))
        require(len(p) == 48 * t_cols, name + ": predict is not of y's shape")
        var score = meta.score(MEMBER_OP_SCORE, f32_matrix(x, 48, 4, "X"),
                               MemberMatrix(Int(target.unsafe_ptr()), 48, t_cols, MEMBER_F64), MemberMatrix())
        _ = len(target)
        require(score == score and abs(score) < 1e300, name + ": the score is not finite")
        _ = kfold.handle
        _ = a.handle
        _ = b.handle


def _mutual_info() raises:
    var x = pseudo(40 * 3, 68)  # continuous columns: every value once
    var y = List[Float64](length=40, fill=0.0)
    for i in range(40):  # small-loop(fixture rows)
        y[i] = Float64(x[i * 3]) * 2.0
    var keys: List[String] = ["discrete_features", "n_neighbors"]
    var values = List[SchemaValue]()
    values.append(named_bool(True))
    values.append(named_int(4))
    var ak: List[String] = ["X", "y"]
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f32(x^, 40, 3))
    arrays.append(FunctionArray.f64(y^, 40, 0))
    expect_words(call_refusal(String("feature_selection.mutual_info_regression"), keys, values, ak, arrays),
                 "discrete feature 0 has one sample per value", "mutual_info_regression(discrete_features=True)")


def _forest_search_score() raises:
    var raw = List[Float32](length=24, fill=0.0)
    for i in range(24):  # small-loop(numpy.tile([[-2], [2]], (12, 1)))
        raw[i] = Float32(-2.0) if i % 2 == 0 else Float32(2.0)
    var scaler = plain(String("StandardScaler"))
    fit_y(scaler, raw, 24, 1, List[Float64](), 0, 1)
    var xs32 = apply_float64(scaler, MEMBER_OP_TRANSFORM, raw, 24, 1)
    var xs = List[Float32](capacity=24)
    for i in range(24):  # small-loop(fixture rows)
        xs.append(Float32(xs32[i]))
    var y = List[Float64](length=24, fill=0.0)
    var w = List[Float32](length=24, fill=0.0)
    for i in range(24):  # small-loop(fixture rows)
        y[i] = Float64(i % 2)
        w[i] = Float32(i + 1)
    var names: List[String] = ["RandomForestClassifier", "RandomForestRegressor"]
    for k in range(2):  # small-loop(classifier and regressor)
        var fk: List[String] = ["n_estimators", "random_state"]
        var fv = List[SchemaValue]()
        fv.append(named_int(4))
        fv.append(named_int(0))
        var forest = made(names[k], fk, fv)
        var depths: List[Int] = [1, 2]
        var sk: List[String] = ["estimator", "param_grid", "cv", "error_score"]
        var sv = List[SchemaValue]()
        sv.append(forest.estimator_value())
        sv.append(grid_ints(String("max_depth"), depths))
        sv.append(named_int(3))
        sv.append(named_text("raise"))
        var search = Member(String("GridSearchCV"), sk^, sv^)
        fit_y(search, xs, 24, 1, y, 24, 1)
        var s = search.score(MEMBER_OP_SCORE, f32_matrix(xs, 24, 1, "X"), MemberMatrix(Int(y.unsafe_ptr()), 24, 1, MEMBER_F64),
                             MemberMatrix())
        require(abs(s - 1.0) <= 1e-6, names[k] + ": the search does not score 1.0 on separable rows")
        var best = meta_state(search, String("best_estimator_"), 0)
        var depth = best.get_param(String("max_depth")).number
        require(depth == 1.0 or depth == 2.0, names[k] + ": best max_depth is not a candidate")
        var pred = predict64(best, xs, 24, 1)
        var want = Float64(0.0)
        if k == 0:  # the weighted accuracy: sum of the weights of right rows / sum of weights
            var right = Float64(0.0)
            var total = Float64(0.0)
            for i in range(24):  # small-loop(fixture rows)
                total += Float64(w[i])
                if pred[i] == y[i]:
                    right += Float64(w[i])
            want = right / total
        else:  # the weighted r2: 1 - sum w (y - p)^2 / sum w (y - mean_w)^2
            var sw = Float64(0.0)
            var mean = Float64(0.0)
            for i in range(24):  # small-loop(fixture rows)
                sw += Float64(w[i])
                mean += Float64(w[i]) * y[i]
            mean /= sw
            var res = Float64(0.0)
            var tot = Float64(0.0)
            for i in range(24):  # small-loop(fixture rows)
                res += Float64(w[i]) * (y[i] - Float64(Float32(pred[i]))) * (y[i] - Float64(Float32(pred[i])))
                tot += Float64(w[i]) * (y[i] - mean) * (y[i] - mean)
            want = 1.0 - res / tot
        var got = best.score(MEMBER_OP_SCORE, f32_matrix(xs, 24, 1, "X"), MemberMatrix(Int(y.unsafe_ptr()), 24, 1, MEMBER_F64),
                             MemberMatrix(Int(w.unsafe_ptr()), 24, 1, MEMBER_F32))
        require(abs(got - want) <= 1e-6 + 1e-6 * abs(want), names[k] + ": the weighted score " + String(got)
                + " is not the definition's " + String(want))
        # y[:, None]: a one-column MATRIX (MOJOLEARN_LAYOUT_Y_MATRIX, mojo_api/capi_extern.mojo MEMBER_Y_MATRIX), not a
        # vector. scikit-learn scores it as the vector (accuracy_score's `_check_targets` takes column_or_1d of it;
        # r2_score's `_check_reg_targets` reshapes both to one output), so the score is the vector y's (box run 0098,
        # members row 21: the old Python door refused it "one-dimensional", which scikit-learn does not)
        var plain_score = best.score(MEMBER_OP_SCORE, f32_matrix(xs, 24, 1, "X"),
                                     MemberMatrix(Int(y.unsafe_ptr()), 24, 1, MEMBER_F64), MemberMatrix())
        var column_score = best.score(MEMBER_OP_SCORE, f32_matrix(xs, 24, 1, "X"),
                                      MemberMatrix(Int(y.unsafe_ptr()), 24, 1, MEMBER_F64 | MEMBER_Y_MATRIX),
                                      MemberMatrix())
        require(column_score == plain_score, names[k] + ".score of a one-column y is not the vector y's score")
        var short = String("")
        try:
            _ = best.score(MEMBER_OP_SCORE, f32_matrix(xs, 24, 1, "X"), MemberMatrix(Int(y.unsafe_ptr()), 23, 1, MEMBER_F64),
                           MemberMatrix())
        except e:
            short = String(e)
        expect_words(short, "lengths differ", names[k] + ".score with a short y")
        _ = len(y)
        _ = len(w)
        _ = forest.handle
    _ = len(xs)


def _estimator_grid_saved() raises:
    """A search whose candidates are estimators, saved and loaded (lane w1063). y = 2 x on 0 .. 23: Ridge with alpha 1e9 answers
    the mean and with 1e-3 the line, so the second is the best and 10 answers 20. The file holds the candidates' settings: the
    loaded search answers the same and, its caller's estimators freed, fits again to the same best one."""
    var x = List[Float32](length=24, fill=0.0)
    var y = List[Float64](length=24, fill=0.0)
    for i in range(24):  # small-loop(fixture rows)
        x[i] = Float32(i)
        y[i] = Float64(2 * i)
    var ten: List[Float32] = [10.0]
    var bytes = List[UInt8]()
    if True:  # (the caller's states end with this block)
        var flat = made(String("Ridge"), one_key(String("alpha")), one_value(named_float(1e9)))
        var line = made(String("Ridge"), one_key(String("alpha")), one_value(named_float(1e-3)))
        var base = plain(String("TransformedTargetRegressor"))
        var t = TreeValue()
        t.dict(1)
        t.text_value(String("regressor"))
        t.list(2)
        t.estimator(flat.words())
        t.estimator(line.words())
        var sk: List[String] = ["estimator", "param_grid", "cv"]
        var sv = List[SchemaValue]()
        sv.append(base.estimator_value())
        sv.append(t.value())
        sv.append(named_int(3))
        var search = Member(String("GridSearchCV"), sk^, sv^)
        fit_y(search, x, 24, 1, y, 24, 0)
        var first = predict64(search, ten, 1, 1)
        require(abs(first[0] - 20.0) <= 0.05, "a search over estimators: 10 answers " + String(first[0]) + ", not 20")
        bytes = search.save()
        _ = flat.handle
        _ = line.handle
        _ = base.handle
        _ = search.handle
    var back = Member.load(bytes)
    var second = predict64(back, ten, 1, 1)
    require(abs(second[0] - 20.0) <= 0.05, "the loaded search: 10 answers " + String(second[0]) + ", not 20")
    fit_y(back, x, 24, 1, y, 24, 0)
    var third = predict64(back, ten, 1, 1)
    require(abs(third[0] - 20.0) <= 0.05, "the loaded search fitted again: 10 answers " + String(third[0]) + ", not 20")


def members_case(which: Int) raises:
    if which == 0:
        _ocsvm()
    elif which == 1:
        _kpca()
    elif which == 2:
        _fastica()
    elif which == 3:
        _dictionary()
    elif which == 4:
        _sparse_pca()
    elif which == 5:
        _umap()
    elif which == 6:
        _listed_cv()
    elif which == 7:
        _listed_logistic()
    elif which == 8:
        _fast_kernel_approx()
    elif which == 9:
        _explainers()
    elif which == 10:
        _explain_regressor()
    elif which == 11:
        _rnn_member()
    elif which == 12:
        _calibrated_propagation()
    elif which == 13:
        _imputer_rounds()
    elif which == 14:
        _ridge_member()
    elif which == 15:
        _posterior()
    elif which == 16:
        _needs_return_std()
    elif which == 17:
        _target_encoder()
    elif which == 18:
        _rfe_weighted()
    elif which == 19:
        _meta_with_kfold()
    elif which == 20:
        _mutual_info()
    elif which == 21:
        _estimator_grid_saved()
    else:
        _forest_search_score()


def run_checks() raises:
    check_cases_serial("parity_a members", PARITY_MEMBERS_CASES, members_case)


def test_members_imputers_and_explainers() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
