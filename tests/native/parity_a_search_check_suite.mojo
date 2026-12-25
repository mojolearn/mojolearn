# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Searches, scorers, splitters and cross-validation functions at the public boundary (lane checks-a run 3,
2026-12-09; suite module, no `main`: checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Old tests
(archive/python-tests-disaster-20261209): python_capi/tests/test_parity_mf.py (old test_mf_rows8b / 8c / 8d,
test_mf_r9d, test_mf_fitadm7) and test_parity_msel.py (public_model_selection_verifier_gaps, ne2_search_workers).
Every case compares two public calls (a search's split score against the estimator's own score on that fold, a
delegating method against best_estimator_'s, a call made twice) or the words the old test asserted. A make_scorer is
its SPEC state made by name (core/schema/scorer.json: score_func the metric's public name, response_method a name or
names joined by chr(31)); a splitter's split / get_n_splits are its TRANSFORM / SCORE methods (core/schema/split.json:
fields train, train_ends, test, test_ends; n_splits).

    0  rows8b `test_stratified_kfold_over_a_multi_output_target_is_sklearns_words`: a search with
       cv=StratifiedKFold(3) over a two-column integer target: "Supported target types are: ('binary',
       'multiclass'). Got 'multiclass-multioutput' instead."
    1  rows8b `test_multi_capable_member_on_a_one_output_target_scores_natively`: KNeighborsClassifier search,
       scoring='accuracy', folds testing [0,2,4] [1,3,5] [6,7,8]: each split score == the accuracy of the fold's own
       KNeighborsClassifier(3) (the definition: the fraction of equal labels)
    2  rows8b `test_cross_val_predict_of_a_mixture_models_proba_is_its_own_columns`: cross_val_predict(
       GaussianMixture(2, random_state=0), method='predict_proba') over those folds of 9 rows == each fold's own
       predict_proba (atol 1e-7 + rtol 1e-5, the old test's)
    3  rows8c `test_scoring_none_regressor_without_member_score_is_r2`: scoring=None, cv=3 (KFold: contiguous
       folds, the first n % 3 one row longer) over RandomForestRegressor {max_depth: [2, 3]}, KNeighborsRegressor
       {n_neighbors: [3, 5]}, KernelRidge {alpha: [0.5, 1.0]}: split scores == the class's own score per fold, bit
       for bit
    4  rows8c `test_scoring_none_classifier_without_member_score_is_accuracy`: KNeighborsClassifier {n_neighbors:
       [3, 5]} and GaussianNB {var_smoothing: [1e-9, 1e-6]} over explicit folds (the old test's StratifiedKFold(3)
       split, given here as its folds to both sides): split scores == own score
    5  rows8c `test_scoring_none_elliptic_envelope_is_accuracy`: EllipticEnvelope(random_state=0) {contamination:
       [0.1, 0.2]} over the old test's three folds of 40 rows: split scores == own score
    6  rows8c `test_nested_meta_refusal_every_fit_fails_in_sklearn_words` (the error_score=nan half; the old test
       failed each fit through a Python splitter object, here every fit fails through the data: MultinomialNB on
       negative X): "All the 6 fits failed" (3 folds x 2 candidates; model_selection/msel_search_run.mojo)
    7  rows8d `test_stratified_shuffle_over_a_multi_output_{classifier,regressor}_in_the_search_member`: an inner
       search (cv=StratifiedShuffleSplit(2, test_size=8, random_state=0), scoring='r2', refit) over
       MultiOutputClassifier(KNeighborsClassifier) {estimator__n_neighbors: [1, 3]} and over KNeighborsRegressor
       {n_neighbors: [1, 3]} on two-column targets, nested in an outer one-split search {refit: [True]}: the outer
       best_estimator_'s mean_test_score == the inner search fitted alone; twice: the inner search's base kept alive,
       and (wave49-core-causes.md entry 6) a base freed before the outer search is made (the search owns its copies)
    8  rows8d `test_cross_val_predict_of_bool_multi_output_labels`: cross_val_predict(MultiOutputClassifier(
       KNeighborsClassifier(3))) of 0 / 1 labels == the per-column cross_val_predict of KNeighborsClassifier(3)
    9  r9d `test_r2_over_predict_log_proba_scores_the_log_of_the_positive_column`: make_scorer(r2_score,
       response_method='predict_log_proba') over LogisticRegression(max_iter=30): each split == r2 (1 - SS_res /
       SS_tot) of the test labels against the fold's own predict_log_proba positive column (rtol 1e-5, atol 1e-6)
    10 r9d `test_a_metric_row_with_a_response_tuple_scores_the_first_method_the_class_has`: make_scorer(hinge_loss,
       response_method=(decision_function, predict), greater_is_better=False): each split == -mean(max(0, 1 -
       y' d)) of the fold's own decision_function, y' = +1 / -1
    11 r9d `test_numeric_mode_of_either_tier_scores_on_that_tier`: make_scorer(r2_score, numeric_mode=<mode>) over
       KNeighborsRegressor(3): this library's tier scores each split as r2 of the fold's own predict; the other tier
       is refused in the same words metrics.r2_score(numeric_mode=<mode>) raises
    12 msel `test_check_cv_partitions_and_scorers_match_r2` (all but calling a scorer object, a Python call
       protocol): check_cv(3, y, classifier=False) splits every row into one test side, train and test disjoint;
       get_scorer_names() sorted, unique, holding 'r2'; get_scorer('missing-metric-name') refused
    13 msel `test_learning_curve_matches_native_models_on_each_training_prefix`: learning_curve(Ridge, cv=KFold(3)
       folds, train_sizes [0.5, 1.0], scoring='neg_mean_squared_error') on 36 rows: sizes [12, 24]; each score ==
       -MSE of Ridge fitted on that fold's train prefix (rtol 2e-5, atol 2e-6)
    14 msel `test_randomized_search_fit_predict_score_and_refit_state`: RandomizedSearchCV(Ridge, {alpha: [0.5,
       2.0]}, n_iter=2, random_state=7, cv=3): two candidates; predict and score == Ridge(alpha=best) fitted directly;
       refit=False: predict refused
    15 msel `test_randomized_search_classification_response_delegations`: predict_proba and decision_function ==
       best_estimator_'s, bit for bit; proba rows sum to 1
    16 msel `test_randomized_search_transform_delegates_to_the_refitted_scaler`: StandardScaler {with_mean: [False,
       True]} scored by make_scorer(mean_squared_error, greater_is_better=False, response_method='transform'):
       transform == best_estimator_'s
    17 ne2 `test_permutation_test_score_with_groups_is_deterministic`: permutation_test_score(Ridge(1.0), groups,
       cv=KFold(3), n_permutations=5, random_state=4) twice: score, permutation_scores and pvalue equal bit for bit
    18 ne2 `test_every_splitter_kind_splits_and_counts`: the 15 splitters: the split count == get_n_splits, and a
       second splitter of the same settings gives the same splits
    19 ne2 `test_group_count_matches_the_distinct_labels` (the numeric spellings; list / text groups are Python
       spellings): LeaveOneGroupOut / LeavePGroupsOut(2) get_n_splits of [3, 1, 3, 2, 1, 7] = 4 / 6, of [0.5, 1.0,
       0.5, 2.0, 1.0, 1.0] = 3 / 3
    20 fitadm7 `test_calibrated_over_search_with_metric_row_fits`: CalibratedClassifierCV(GridSearchCV(
       LogisticRegression, {C: [0.5, 1.0]}, cv=2, scoring=make_scorer(zero_one_loss, greater_is_better=False)), cv=2)
       fits; predict_proba is (12, 3) and each row sums to 1
    21 fitadm7 `test_stacking_unknown_stack_method_is_the_doors_words`: StackingClassifier(stack_method='bogus'):
       "stack_method must be auto, predict_proba, decision_function or predict"
    22 lane w728a, a matrix of texts given to a function: train_test_split(stratify=) of two columns makes each distinct
       row one class (scikit-learn's StratifiedShuffleSplit joins a row's str by a space); cross_val_predict of a
       k-NN classifier of two text outputs answers the labels; check_cv of a y of two columns is KFold
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import (
    expect_words, one_key, one_value, call, call_refusal, pseudo, take_rows, take_f64, fit_y, fit_refused, made, plain,
    predict64, grid_reals, grid_ints, grid_bools, every_fold, folds_of, complement, meta_state, same_f64, near_f64,
    est_list, adopt_answered,
)
from mojo_api.member import (
    Member, FoldPairs, NamedOutputs, named_text, named_int, named_float, named_bool, named_none, f32_matrix,
    apply_float64,
)
from mojo_api.functions import FunctionArray, FunctionOutputs
from mojo_api.estimators_generated import LogisticRegression, StandardScaler
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import (
    MEMBER_F64, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_SCORE, MEMBER_OP_TRANSFORM,
    MEMBER_CLASSES_GIVEN, SCHEMA_VALUE_NONE,
)

comptime PARITY_SEARCH_CASES = 23


def _x(n: Int) -> List[Float32]:
    """numpy.linspace(0, 1, 2n) as n x 2 (the old tests' `_x`)."""
    var x = List[Float32](length=2 * n, fill=0.0)
    for i in range(2 * n):  # small-loop(fixture values)
        x[i] = Float32(Float64(i) / Float64(2 * n - 1))
    return x^


def _tests8() -> List[List[Int]]:
    var t: List[List[Int]] = [[0, 2, 4], [1, 3, 5], [6, 7, 8]]
    return t^


def _search(estimator: Member, grid: SchemaValue, cv: SchemaValue, scoring: SchemaValue, refit: Bool,
            error_raise: Bool) raises -> Member:
    """GridSearchCV made by name (scoring a NONE value: scoring=None)."""
    var keys: List[String] = ["estimator", "param_grid", "cv", "refit"]
    var values = List[SchemaValue]()
    values.append(estimator.estimator_value())
    values.append(grid.copy())
    values.append(cv.copy())
    values.append(named_bool(refit))
    keys.append(String("scoring"))
    values.append(scoring.copy())  # (a NONE value: scoring=None)
    if error_raise:
        keys.append(String("error_score"))
        values.append(named_text("raise"))
    return Member(String("GridSearchCV"), keys^, values^)


def _split(search: Member, fold: Int, candidate: Int) raises -> Float64:
    return search.attribute_result(String("cv_results_")).f64("split" + String(fold) + "_test_score")[candidate]


def _own_score(estimator: String, keys: List[String], values: List[SchemaValue], x: List[Float32], cols: Int,
               y: List[Float64], train: List[Int], test: List[Int]) raises -> Float64:
    """A fresh estimator fitted on the fold's train rows, its own score on the test rows."""
    var m = made(estimator, keys, values)
    var xt = take_rows(x, cols, train)
    var yt = take_f64(y, train)
    fit_y(m, xt, len(train), cols, yt, len(train), 1)
    var xs = take_rows(x, cols, test)
    var ys = take_f64(y, test)
    var s = m.score(MEMBER_OP_SCORE, f32_matrix(xs, len(test), cols, "X"),
                    MemberMatrix(Int(ys.unsafe_ptr()), len(test), 1, MEMBER_F64), MemberMatrix())
    # w32-meta (search rows 3, 4, 5): `xs` was last NAMED inside f32_matrix, so Mojo freed it before the score read it
    # (AGENTS.md part 6): the own score read freed rows (RandomForest / k-NN scores off by whole rows, EllipticEnvelope
    # "input must be finite"). Both views' lists are named after the call.
    _ = len(xs)
    _ = len(ys)
    return s


def _kfold(n: Int, k: Int) -> List[List[Int]]:
    """KFold(k) without shuffle (its definition): contiguous test folds, the first n % k one row longer."""
    var out = List[List[Int]]()
    var at = 0
    for f in range(k):  # small-loop(the folds)
        var size = n // k + (1 if f < n % k else 0)
        var rows = List[Int]()
        for i in range(at, at + size):  # small-loop(fold rows)
            rows.append(i)
        out.append(rows^)
        at += size
    return out^


def _stratified_multi() raises:
    var x = _x(12)
    var y = List[Float64](length=24, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        y[i * 2] = Float64(i % 3)
        y[i * 2 + 1] = Float64(i % 4)
    var knn = plain(String("KNeighborsClassifier"))
    var skf = made(String("StratifiedKFold"), one_key("n_splits"), one_value(named_int(3)))
    var nn: List[Int] = [3]
    var s = _search(knn, grid_ints(String("n_neighbors"), nn), skf.estimator_value(), named_text("accuracy"), False, True)
    expect_words(fit_refused(s, x, 12, 2, y, 12, 2),
                 "Supported target types are: ('binary', 'multiclass'). Got 'multiclass-multioutput' instead.",
                 "a StratifiedKFold search over a two-column target")
    _ = knn.handle
    _ = skf.handle


def _accuracy_splits() raises:
    var x = _x(12)
    var y = List[Float64](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        y[i] = Float64(i % 3)
    var knn = plain(String("KNeighborsClassifier"))
    var folds = folds_of(12, _tests8())
    var nn: List[Int] = [3]
    var s = _search(knn, grid_ints(String("n_neighbors"), nn), folds.value(), named_text("accuracy"), False, True)
    fit_y(s, x, 12, 2, y, 12, 1)
    var tests = _tests8()
    for f in range(3):  # small-loop(the folds)
        var train = complement(12, tests[f])
        var est = made(String("KNeighborsClassifier"), one_key("n_neighbors"), one_value(named_int(3)))
        fit_y(est, take_rows(x, 2, train), len(train), 2, take_f64(y, train), len(train), 1)
        var got = predict64(est, take_rows(x, 2, tests[f]), len(tests[f]), 2)
        var right = 0
        for i in range(len(tests[f])):  # small-loop(fold rows)
            if got[i] == y[tests[f][i]]:
                right += 1
        var want = Float64(right) / Float64(len(tests[f]))
        require(abs(_split(s, f, 0) - want) <= 1e-6 * abs(want), "split " + String(f) + " is not the fold's accuracy")
    _ = knn.handle
    _ = folds.member.handle


def _cvp_mixture() raises:
    var x = _x(9)
    var gm_keys: List[String] = ["n_components", "random_state"]
    var gm_values = List[SchemaValue]()
    gm_values.append(named_int(2))
    gm_values.append(named_int(0))
    var gm = made(String("GaussianMixture"), gm_keys, gm_values)
    var folds = folds_of(9, _tests8())
    var keys: List[String] = ["estimator", "cv", "method"]
    var values = List[SchemaValue]()
    values.append(gm.estimator_value())
    values.append(folds.value())
    values.append(named_text("predict_proba"))
    var ak: List[String] = ["X"]
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f32(x.copy(), 9, 2))
    var got = call(String("model_selection.cross_val_predict"), keys, values, ak, arrays)
    var k = got.index(String("predictions"))
    require(k >= 0 and len(got.values[k]) == 18, "cross_val_predict(GaussianMixture, predict_proba) is not (9, 2)")
    var tests = _tests8()
    for f in range(3):  # small-loop(the folds)
        var train = complement(9, tests[f])
        var own = made(String("GaussianMixture"), gm_keys, gm_values)
        fit_y(own, take_rows(x, 2, train), len(train), 2, List[Float64](), 0, 1)
        var p = apply_float64(own, MEMBER_OP_PREDICT_PROBA, take_rows(x, 2, tests[f]), len(tests[f]), 2)
        for i in range(len(tests[f])):  # small-loop(fold rows)
            for c in range(2):  # small-loop(the components)
                var a = got.values[k][tests[f][i] * 2 + c]
                var b = p[i * 2 + c]
                require(abs(a - b) <= 1e-7 + 1e-5 * abs(b), "row " + String(tests[f][i]) + " column " + String(c)
                        + " is not the fold's own predict_proba")
    _ = gm.handle
    _ = folds.member.handle


def _regression(n: Int, seed: Int) -> Tuple[List[Float32], List[Float64]]:
    var x = pseudo(n * 3, seed)
    var noise = pseudo(n, seed + 100)
    var y = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        y[i] = Float64(Float32(Float64(x[i * 3]) * 2.0 - Float64(x[i * 3 + 1]) + 0.1 * Float64(noise[i])))
    return (x^, y^)


def _none_equals_own(estimator: String, keys: List[String], values: List[SchemaValue], grid_key: String,
                     grid: SchemaValue, candidates: List[SchemaValue], x: List[Float32], y: List[Float64], n: Int,
                     cv: SchemaValue, tests: List[List[Int]]) raises:
    """scoring=None, refit=False: split<f>_test_score[c] == the estimator (made with grid_key = candidates[c])'s own
    score on fold f, bit for bit (the old test's `same`)."""
    var base = made(estimator, keys, values)
    var s = _search(base, grid, cv, named_none(), False, True)
    fit_y(s, x, n, 3, y, n, 1)
    for c in range(len(candidates)):  # small-loop(the candidates)
        var k2 = keys.copy()
        var v2 = values.copy()
        k2.append(grid_key)
        v2.append(candidates[c].copy())
        for f in range(len(tests)):  # small-loop(the folds)
            var train = complement(n, tests[f])
            var own = _own_score(estimator, k2, v2, x, 3, y, train, tests[f])
            require(_split(s, f, c) == own, estimator + ": scoring=None split " + String(f) + " candidate " + String(c)
                    + " is " + String(_split(s, f, c)) + ", its own score " + String(own))
    _ = base.handle


def _none_regressors() raises:
    var data = _regression(40, 21)
    var tests = _kfold(40, 3)
    var rf_keys: List[String] = ["n_estimators", "random_state"]
    var rf_values = List[SchemaValue]()
    rf_values.append(named_int(4))
    rf_values.append(named_int(0))
    var depths: List[Int] = [2, 3]
    var dc = List[SchemaValue]()
    dc.append(named_int(2))
    dc.append(named_int(3))
    _none_equals_own(String("RandomForestRegressor"), rf_keys, rf_values, String("max_depth"),
                     grid_ints(String("max_depth"), depths), dc, data[0], data[1], 40, named_int(3), tests)
    var ks: List[Int] = [3, 5]
    var kc = List[SchemaValue]()
    kc.append(named_int(3))
    kc.append(named_int(5))
    _none_equals_own(String("KNeighborsRegressor"), List[String](), List[SchemaValue](), String("n_neighbors"),
                     grid_ints(String("n_neighbors"), ks), kc, data[0], data[1], 40, named_int(3), tests)
    var alphas: List[Float64] = [0.5, 1.0]
    var ac = List[SchemaValue]()
    ac.append(named_float(0.5))
    ac.append(named_float(1.0))
    _none_equals_own(String("KernelRidge"), List[String](), List[SchemaValue](), String("alpha"),
                     grid_reals(String("alpha"), alphas), ac, data[0], data[1], 40, named_int(3), tests)


def _none_classifiers() raises:
    var data = _regression(40, 22)
    var y = List[Float64](length=40, fill=0.0)
    for i in range(40):  # small-loop(fixture rows)
        y[i] = 1.0 if Float64(data[0][i * 3]) + 0.3 * Float64(data[0][i * 3 + 1]) > 0.0 else 0.0
    var tests: List[List[Int]] = [
        [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39], [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37],
        [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38],
    ]
    var folds = folds_of(40, tests)
    var ks: List[Int] = [3, 5]
    var kc = List[SchemaValue]()
    kc.append(named_int(3))
    kc.append(named_int(5))
    _none_equals_own(String("KNeighborsClassifier"), List[String](), List[SchemaValue](), String("n_neighbors"),
                     grid_ints(String("n_neighbors"), ks), kc, data[0], y, 40, folds.value(), tests)
    var vs: List[Float64] = [1e-9, 1e-6]
    var vc = List[SchemaValue]()
    vc.append(named_float(1e-9))
    vc.append(named_float(1e-6))
    _none_equals_own(String("GaussianNB"), List[String](), List[SchemaValue](), String("var_smoothing"),
                     grid_reals(String("var_smoothing"), vs), vc, data[0], y, 40, folds.value(), tests)
    _ = folds.member.handle


def _none_envelope() raises:
    var data = _regression(40, 23)
    var y = List[Float64](length=40, fill=0.0)
    for i in range(40):  # small-loop(fixture rows): the old test's |x0| < 1.5 -> 1 else -1, on this draw's scale
        y[i] = 1.0 if abs(Float64(data[0][i * 3])) < 0.75 else -1.0
    var tests = List[List[Int]]()
    var a = List[Int]()
    for i in range(0, 14):  # small-loop(fold rows)
        a.append(i)
    var b = List[Int]()
    for i in range(14, 27):  # small-loop(fold rows)
        b.append(i)
    var c = List[Int]()
    for i in range(27, 40):  # small-loop(fold rows)
        c.append(i)
    tests.append(a^)
    tests.append(b^)
    tests.append(c^)
    var folds = folds_of(40, tests)
    var cs: List[Float64] = [0.1, 0.2]
    var cc = List[SchemaValue]()
    cc.append(named_float(0.1))
    cc.append(named_float(0.2))
    _none_equals_own(String("EllipticEnvelope"), one_key("random_state"), one_value(named_int(0)), String("contamination"),
                     grid_reals(String("contamination"), cs), cc, data[0], y, 40, folds.value(), tests)
    _ = folds.member.handle


def _all_fits_failed() raises:
    var x = pseudo(40 * 3, 24)  # values in [-1, 1): negative counts
    var y = List[Float64](length=40, fill=0.0)
    for i in range(40):  # small-loop(fixture rows)
        y[i] = Float64(i % 2)
    var nb = plain(String("MultinomialNB"))
    var alphas: List[Float64] = [0.5, 1.0]
    var s = _search(nb, grid_reals(String("alpha"), alphas), named_int(3), named_text("accuracy"), False, False)
    expect_words(fit_refused(s, x, 40, 3, y, 40, 1), "All the 6 fits failed",
                 "a search whose every fit fails, error_score=nan")
    _ = nb.handle


def _multi_target(regressor: Bool) -> List[Float64]:
    var y = List[Float64](length=32, fill=0.0)
    for i in range(16):  # small-loop(fixture rows)
        if regressor:
            y[i * 2] = Float64(i % 2) * 0.5
            y[i * 2 + 1] = Float64((i // 2) % 2) + 1.25
        else:
            y[i * 2] = Float64(i % 2)
            y[i * 2 + 1] = Float64((i // 2) % 2 + 3)
    return y^


def _inner(base: Member, grid: SchemaValue, sss: Member) raises -> Member:
    var keys: List[String] = ["estimator", "param_grid", "cv", "scoring", "refit"]
    var values = List[SchemaValue]()
    values.append(base.estimator_value())
    values.append(grid.copy())
    values.append(sss.estimator_value())
    values.append(named_text("r2"))
    values.append(named_bool(True))
    return Member(String("GridSearchCV"), keys^, values^)


def _base_of(regressor: Bool, knc: Member) raises -> Member:
    if regressor:
        return plain(String("KNeighborsRegressor"))
    return made(String("MultiOutputClassifier"), one_key("estimator"), one_value(knc.estimator_value()))


def _inner_freed_base(regressor: Bool, key: String, ks: List[Int], sss: Member, knc: Member) raises -> Member:
    """The inner search over a base of its own that is FREED when this returns (its last use is the construction: Mojo
    frees it there, AGENTS.md part 6), before the outer search is made and fitted (wave49-core-causes.md entry 6)."""
    var base = _base_of(regressor, knc)
    return _inner(base, grid_ints(key, ks), sss)


def _nested_once(regressor: Bool, keep_base: Bool) raises:
    var x = _x(16)
    var y = _multi_target(regressor)
    var sss_keys: List[String] = ["n_splits", "test_size", "random_state"]
    var sss_values = List[SchemaValue]()
    sss_values.append(named_int(2))
    sss_values.append(named_int(8))
    sss_values.append(named_int(0))
    var sss = made(String("StratifiedShuffleSplit"), sss_keys, sss_values)
    var ks: List[Int] = [1, 3]
    var knc = plain(String("KNeighborsClassifier"))
    var base = _base_of(regressor, knc)
    var key = String("n_neighbors") if regressor else String("estimator__n_neighbors")
    var alone = _inner(base, grid_ints(key, ks), sss)
    fit_y(alone, x, 16, 2, y, 16, 2)
    var own = alone.attribute_result(String("cv_results_")).f64(String("mean_test_score"))
    # keep_base: the inner search's base stays alive to the end, as the old Python test's variable did; else the inner
    # search is made over a base of its own that is freed before the outer search exists (lane w50-core: the search owns
    # copies of its base's nested estimators, core/member_state_ops.mojo `_search_base_copies`; the same score either way)
    var inner: Member
    if keep_base:
        inner = _inner(base, grid_ints(key, ks), sss)
    else:
        inner = _inner_freed_base(regressor, key, ks, sss, knc)
    var folds = every_fold(16)
    var refits: List[Bool] = [True]
    var outer = _search(inner, grid_bools(String("refit"), refits), folds.value(), named_text("r2"), True, False)
    fit_y(outer, x, 16, 2, y, 16, 2)
    var best = meta_state(outer, String("best_estimator_"), 0)
    var nested = best.attribute_result(String("cv_results_")).f64(String("mean_test_score"))
    require(same_f64(nested, own), ("regressor" if regressor else "classifier")
            + (" (base kept)" if keep_base else " (inner base freed before the outer search)")
            + ": the nested search's mean_test_score differs from the search fitted alone")
    _ = knc.handle
    _ = sss.handle
    _ = inner.handle
    _ = base.handle  # `alone`'s base (and, with keep_base, the inner's): alive to the end in both forms
    _ = folds.member.handle


def _nested_searches() raises:
    for keep in range(2):  # small-loop(the two forms: base kept, inner base freed)
        _nested_once(False, keep == 1)
        _nested_once(True, keep == 1)


def _cvp(estimator: Member, x: List[Float32], y: List[Float64], y_cols: Int, folds: SchemaValue) raises -> List[Float64]:
    var keys: List[String] = ["estimator", "cv"]
    var values = List[SchemaValue]()
    values.append(estimator.estimator_value())
    values.append(folds.copy())
    var ak: List[String] = ["X", "y"]
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f32(x.copy(), 16, 2))
    arrays.append(FunctionArray.f64(y.copy(), 16, y_cols))
    var got = call(String("model_selection.cross_val_predict"), keys, values, ak, arrays)
    return got.values[got.index(String("predictions"))].copy()


def _cvp_bool_multi() raises:
    var x = _x(16)
    var y = List[Float64](length=32, fill=0.0)
    for i in range(16):  # small-loop(fixture rows): _multi_labels() % 2 == 1
        y[i * 2] = Float64(i % 2)
        y[i * 2 + 1] = Float64(((i // 2) % 2 + 3) % 2)
    var tests: List[List[Int]] = [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]]
    var folds = folds_of(16, tests)
    var knc = made(String("KNeighborsClassifier"), one_key("n_neighbors"), one_value(named_int(3)))
    var moc = made(String("MultiOutputClassifier"), one_key("estimator"), one_value(knc.estimator_value()))
    var got = _cvp(moc, x, y, 2, folds.value())
    require(len(got) == 32, "cross_val_predict(MultiOutputClassifier) is not (16, 2)")
    for j in range(2):  # small-loop(the outputs)
        var col = List[Float64](length=16, fill=0.0)
        for i in range(16):  # small-loop(fixture rows)
            col[i] = y[i * 2 + j]
        var one = made(String("KNeighborsClassifier"), one_key("n_neighbors"), one_value(named_int(3)))
        var want = _cvp(one, x, col, 0, folds.value())
        for i in range(16):  # small-loop(fixture rows)
            require(got[i * 2 + j] == want[i], "row " + String(i) + " output " + String(j)
                    + " differs from the per-column cross_val_predict")
    _ = knc.handle
    _ = folds.member.handle


def _scorer(func: String, response: String, greater: Bool) raises -> Member:
    var keys: List[String] = ["score_func"]
    var values = List[SchemaValue]()
    values.append(named_text(func))
    if response.byte_length() > 0:
        keys.append(String("response_method"))
        values.append(named_text(response))
    if not greater:
        keys.append(String("greater_is_better"))
        values.append(named_bool(False))
    return Member(String("make_scorer"), keys^, values^)


def _lr30() -> Tuple[List[String], List[SchemaValue]]:
    var keys: List[String] = ["max_iter", "C"]
    var values = List[SchemaValue]()
    values.append(named_int(30))
    values.append(named_float(1.0))
    return (keys^, values^)


def _r9d_search(scorer: Member, x: List[Float32], y: List[Float64]) raises -> Member:
    var lr = made(String("LogisticRegression"), one_key("max_iter"), one_value(named_int(30)))
    var folds = folds_of(12, _r9d_tests())
    var cs: List[Float64] = [1.0]
    var s = _search(lr, grid_reals(String("C"), cs), folds.value(), scorer.estimator_value(), False, True)
    fit_y(s, x, 12, 2, y, 12, 1)
    _ = lr.handle
    _ = folds.member.handle
    return s^


def _r9d_tests() -> List[List[Int]]:
    var t: List[List[Int]] = [[0, 2, 4, 9], [1, 3, 5, 10], [6, 7, 8, 11]]
    return t^


def _own_lr(x: List[Float32], y: List[Float64], train: List[Int]) raises -> LogisticRegression:
    var kv = _lr30()
    var lr = LogisticRegression(wrapped=made(String("LogisticRegression"), kv[0], kv[1]))
    lr.fit(take_rows(x, 2, train), take_f64(y, train), len(train), 2)
    return lr^


def _r2_log_proba() raises:
    var x = _x(12)
    var y = List[Float64](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        y[i] = Float64(i % 2)
    var scorer = _scorer(String("r2_score"), String("predict_log_proba"), True)
    var s = _r9d_search(scorer, x, y)
    var tests = _r9d_tests()
    for f in range(3):  # small-loop(the folds)
        var lr = _own_lr(x, y, complement(12, tests[f]))
        var lp = lr.predict_log_proba(take_rows(x, 2, tests[f]), len(tests[f]), 2)
        var mean = Float64(0.0)
        for i in range(len(tests[f])):  # small-loop(fold rows)
            mean += y[tests[f][i]]
        mean /= Float64(len(tests[f]))
        var res = Float64(0.0)
        var tot = Float64(0.0)
        for i in range(len(tests[f])):  # small-loop(fold rows): r2 of the positive column (as float32, the old test's)
            var p = Float64(Float32(lp[i * 2 + 1]))
            res += (y[tests[f][i]] - p) * (y[tests[f][i]] - p)
            tot += (y[tests[f][i]] - mean) * (y[tests[f][i]] - mean)
        var want = 1.0 - res / tot
        require(abs(_split(s, f, 0) - want) <= 1e-6 + 1e-5 * abs(want), "split " + String(f) + " r2 over "
                + "predict_log_proba is " + String(_split(s, f, 0)) + ", the definition gives " + String(want))
    _ = scorer.handle


def _hinge_tuple() raises:
    var x = _x(12)
    var y = List[Float64](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        y[i] = Float64(i % 2)
    var tuple_names = String("decision_function") + chr(31) + String("predict")
    var scorer = _scorer(String("hinge_loss"), tuple_names, False)
    var s = _r9d_search(scorer, x, y)
    var tests = _r9d_tests()
    for f in range(3):  # small-loop(the folds)
        var lr = _own_lr(x, y, complement(12, tests[f]))
        var d = lr.decision_function(take_rows(x, 2, tests[f]), len(tests[f]), 2)
        var loss = Float64(0.0)
        for i in range(len(tests[f])):  # small-loop(fold rows)
            var signed = 1.0 if y[tests[f][i]] > 0.5 else -1.0
            loss += max(0.0, 1.0 - signed * Float64(d[i]))
        var want = -loss / Float64(len(tests[f]))
        require(abs(_split(s, f, 0) - want) <= 1e-6 + 1e-5 * abs(want), "split " + String(f) + " negated hinge is "
                + String(_split(s, f, 0)) + ", the definition gives " + String(want))
    _ = scorer.handle


def _tier_scorer() raises:
    var x = _x(12)
    var y = List[Float64](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows): numpy.linspace(0, 2, 12) as float32
        y[i] = Float64(Float32(2.0 * Float64(i) / 11.0))
    var modes: List[String] = ["fast", "identical"]
    var tests = _r9d_tests()
    for m in range(2):  # small-loop(the two tiers)
        var keys: List[String] = ["score_func", "numeric_mode"]
        var values = List[SchemaValue]()
        values.append(named_text("r2_score"))
        values.append(named_text(modes[m]))
        var scorer = Member(String("make_scorer"), keys^, values^)
        var knr = made(String("KNeighborsRegressor"), one_key("n_neighbors"), one_value(named_int(3)))
        var folds = folds_of(12, tests)
        var ns: List[Int] = [3]
        var s = _search(knr, grid_ints(String("n_neighbors"), ns), folds.value(), scorer.estimator_value(), False, True)
        # the metric itself on this tier: refused or not
        var mk: List[String] = ["numeric_mode"]
        var mv = List[SchemaValue]()
        mv.append(named_text(modes[m]))
        var ak: List[String] = ["y_true", "y_pred"]
        var arrays = List[FunctionArray]()
        var y4: List[Float64] = [0.0, 1.0, 2.0, 3.0]
        var p4: List[Float64] = [0.0, 1.0, 2.0, 2.5]
        arrays.append(FunctionArray.f64(y4^, 4, 0))
        arrays.append(FunctionArray.f64(p4^, 4, 0))
        var metric = call_refusal(String("metrics.r2_score"), mk, mv, ak, arrays)
        if metric.byte_length() > 0:
            # the old test's first 40 characters of the metric's words (ASCII words: bytes are characters)
            var head = String(StringSlice(unsafe_from_utf8=metric.as_bytes()[: min(40, metric.byte_length())]))
            expect_words(fit_refused(s, x, 12, 2, y, 12, 1), head, "a " + modes[m] + " scorer on this library")
        else:
            fit_y(s, x, 12, 2, y, 12, 1)
            for f in range(3):  # small-loop(the folds)
                var train = complement(12, tests[f])
                var own = made(String("KNeighborsRegressor"), one_key("n_neighbors"), one_value(named_int(3)))
                fit_y(own, take_rows(x, 2, train), len(train), 2, take_f64(y, train), len(train), 1)
                var p = predict64(own, take_rows(x, 2, tests[f]), len(tests[f]), 2)
                var mean = Float64(0.0)
                for i in range(len(tests[f])):  # small-loop(fold rows)
                    mean += y[tests[f][i]]
                mean /= Float64(len(tests[f]))
                var res = Float64(0.0)
                var tot = Float64(0.0)
                for i in range(len(tests[f])):  # small-loop(fold rows)
                    res += (y[tests[f][i]] - p[i]) * (y[tests[f][i]] - p[i])
                    tot += (y[tests[f][i]] - mean) * (y[tests[f][i]] - mean)
                var want = 1.0 - res / tot
                require(abs(_split(s, f, 0) - want) <= 1e-6 + 1e-5 * abs(want), modes[m] + " scorer: split "
                        + String(f) + " is not r2 of the fold's own predict")
        _ = scorer.handle
        _ = knr.handle
        _ = folds.member.handle


def _gaps_data() -> Tuple[List[Float32], List[Float64]]:
    """36 x 3 draws; y = x0 + 2 x1 + 0.5 x2 + 1 (a stand-in for the old `gaps_data`: the invariants hold for any)."""
    var x = pseudo(36 * 3, 25)
    var y = List[Float64](length=36, fill=0.0)
    for i in range(36):  # small-loop(fixture rows)
        y[i] = Float64(Float32(Float64(x[i * 3]) + 2.0 * Float64(x[i * 3 + 1]) + 0.5 * Float64(x[i * 3 + 2]) + 1.0))
    return (x^, y^)


def _pairs(a: NamedOutputs) raises -> Tuple[List[List[Int]], List[List[Int]]]:
    """A splitter's split answer, the core's LIST of (train, test) pairs (core/member_result.mojo THE PAIRS FORM: fields
    "<j>.0" / "<j>.1"; every splitter's split has "pairs", so the four flat fields train / train_ends / test / test_ends
    are not in the RESULT). w32-meta (search rows 12, 18: "no field named 'train'"): was a cut of the flat fields."""
    var n = a.count(String(""))
    require(n >= 0, "split answered no list of (train, test) pairs")
    var trains = List[List[Int]]()
    var tests = List[List[Int]]()
    for j in range(n):  # small-loop(the folds)
        trains.append(a.ints(String(j) + ".0"))
        tests.append(a.ints(String(j) + ".1"))
    return (trains^, tests^)


def _split_member(mut m: Member, x: List[Float32], rows: Int, cols: Int) raises -> Tuple[List[List[Int]], List[List[Int]]]:
    """A splitter's split(X): its (train, test) folds."""
    var a = m.call_named(MEMBER_OP_TRANSFORM, -1, f32_matrix(x, rows, cols, "X"), MemberMatrix(), MemberMatrix(),
                         List[String](), List[SchemaValue](), MemberMatrix(), MemberMatrix())
    _ = len(x)
    return _pairs(a)


def _check_cv() raises:
    var data = _gaps_data()
    var keys: List[String] = ["cv", "classifier"]
    var values = List[SchemaValue]()
    values.append(named_int(3))
    values.append(named_bool(False))
    var ak: List[String] = ["y"]
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f64(data[1].copy(), 36, 0))
    var got = call(String("model_selection.check_cv"), keys, values, ak, arrays)
    # (the splitter owned by a Member from here, with its family: functions_generated.mojo
    # FN_MODEL_SELECTION_CHECK_CV_CV_HANDLE_FAMILY)
    var splitter = adopt_answered(got.take_handle(String("cv"), 57))
    var folds = _split_member(splitter, data[0], 36, 3)
    require(len(folds[1]) == 3, "check_cv(3) does not split in three")
    var seen = List[Int](length=36, fill=0)
    for f in range(3):  # small-loop(the folds)
        require(len(folds[0][f]) + len(folds[1][f]) == 36, "fold " + String(f) + " does not cover every row")
        for i in range(len(folds[1][f])):  # small-loop(fold rows)
            var row = folds[1][f][i]  # one reference into the tuple at a time (two in one compare are refused)
            seen[row] += 1
            for j in range(len(folds[0][f])):  # small-loop(fold rows)
                require(folds[0][f][j] != row, "fold " + String(f) + " trains on a test row")
    for i in range(36):  # small-loop(fixture rows)
        require(seen[i] == 1, "row " + String(i) + " is tested " + String(seen[i]) + " times")
    var names_out = call(String("metrics.get_scorer_names"), List[String](), List[SchemaValue](), List[String](),
                         List[FunctionArray]())
    var names = names_out.texts[0].copy()
    var has_r2 = False
    for i in range(len(names)):  # small-loop(the scorer names)
        if names[i] == "r2":
            has_r2 = True
        if i > 0:
            require(names[i - 1] < names[i], "get_scorer_names() is not sorted and unique at " + names[i])
    require(has_r2, "get_scorer_names() lacks 'r2'")
    var problem = call_refusal(String("metrics.get_scorer"), one_key("scoring"),
                               one_value(named_text("missing-metric-name")), List[String](), List[FunctionArray]())
    expect_words(problem, "ValueError", "get_scorer('missing-metric-name')")


def _neg_mse(mut m: Member, x: List[Float32], y: List[Float64], rows: List[Int]) raises -> Float64:
    var p = predict64(m, take_rows(x, 3, rows), len(rows), 3)
    var s = Float64(0.0)
    for i in range(len(rows)):  # small-loop(fold rows)
        s += (y[rows[i]] - p[i]) * (y[rows[i]] - p[i])
    return -s / Float64(len(rows))


def _learning_curve() raises:
    var data = _gaps_data()
    var tests = _kfold(36, 3)
    var folds = folds_of(36, tests)
    var ridge = plain(String("Ridge"))
    var keys: List[String] = ["estimator", "cv", "train_sizes", "shuffle", "scoring", "error_score"]
    var values = List[SchemaValue]()
    values.append(ridge.estimator_value())
    values.append(folds.value())
    var sizes: List[Float64] = [0.5, 1.0]
    values.append(SchemaValue(sizes^))
    values.append(named_bool(False))
    values.append(named_text("neg_mean_squared_error"))
    values.append(named_text("raise"))
    var ak: List[String] = ["X", "y"]
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f32(data[0].copy(), 36, 3))
    arrays.append(FunctionArray.f64(data[1].copy(), 36, 0))
    var got = call(String("model_selection.learning_curve"), keys, values, ak, arrays)
    var abs_sizes = got.values[got.index(String("train_sizes_abs"))].copy()
    require(len(abs_sizes) == 2 and abs_sizes[0] == 12.0 and abs_sizes[1] == 24.0, "train_sizes_abs is not [12, 24]")
    var train_scores = got.values[got.index(String("train_scores"))].copy()
    var test_scores = got.values[got.index(String("test_scores"))].copy()
    var at = 0
    for size in range(12, 25, 12):  # small-loop(the two sizes)
        for f in range(3):  # small-loop(the folds)
            var train = complement(36, tests[f])
            var prefix = List[Int]()
            for i in range(size):  # small-loop(the prefix rows)
                prefix.append(train[i])
            var m = plain(String("Ridge"))
            fit_y(m, take_rows(data[0], 3, prefix), size, 3, take_f64(data[1], prefix), size, 1)
            var wtr = _neg_mse(m, data[0], data[1], prefix)
            var wte = _neg_mse(m, data[0], data[1], tests[f])
            require(abs(train_scores[at] - wtr) <= 2e-6 + 2e-5 * abs(wtr), "train score " + String(at) + " differs")
            require(abs(test_scores[at] - wte) <= 2e-6 + 2e-5 * abs(wte), "test score " + String(at) + " differs")
            at += 1
    _ = ridge.handle
    _ = folds.member.handle


def _randomized(estimator: Member, grid: SchemaValue, refit: Bool, scoring: SchemaValue) raises -> Member:
    var keys: List[String] = ["estimator", "param_distributions", "n_iter", "random_state", "cv", "error_score", "refit"]
    var values = List[SchemaValue]()
    values.append(estimator.estimator_value())
    values.append(grid.copy())
    values.append(named_int(2 if refit else 1))
    values.append(named_int(7))
    values.append(named_int(3))
    values.append(named_text("raise"))
    values.append(named_bool(refit))
    if scoring.kind != SCHEMA_VALUE_NONE:
        keys.append(String("scoring"))
        values.append(scoring.copy())
    return Member(String("RandomizedSearchCV"), keys^, values^)


def _randomized_refit() raises:
    var data = _gaps_data()
    var ridge = plain(String("Ridge"))
    var alphas: List[Float64] = [0.5, 2.0]
    var s = _randomized(ridge, grid_reals(String("alpha"), alphas), True, named_none())
    fit_y(s, data[0], 36, 3, data[1], 36, 1)
    var results = s.attribute_result(String("cv_results_"))
    require(len(results.f64(String("mean_test_score"))) == 2, "RandomizedSearchCV(n_iter=2) ran other than two candidates")
    var best = meta_state(s, String("best_estimator_"), 0)
    var alpha = best.get_param(String("alpha")).number
    require(alpha == 0.5 or alpha == 2.0, "best alpha is not a candidate")
    var direct = made(String("Ridge"), one_key("alpha"), one_value(named_float(alpha)))
    fit_y(direct, data[0], 36, 3, data[1], 36, 1)
    require(same_f64(predict64(s, data[0], 36, 3), predict64(direct, data[0], 36, 3)),
            "the refit search predicts other than Ridge(alpha=best) fitted directly")
    var ys = data[1].copy()
    var a = s.score(MEMBER_OP_SCORE, f32_matrix(data[0], 36, 3, "X"), MemberMatrix(Int(ys.unsafe_ptr()), 36, 1, MEMBER_F64),
                    MemberMatrix())
    var b = direct.score(MEMBER_OP_SCORE, f32_matrix(data[0], 36, 3, "X"),
                         MemberMatrix(Int(ys.unsafe_ptr()), 36, 1, MEMBER_F64), MemberMatrix())
    _ = len(ys)
    require(a == b, "the refit search scores other than the direct fit")
    var one: List[Float64] = [0.5]
    var unrefit = _randomized(ridge, grid_reals(String("alpha"), one), False, named_none())
    fit_y(unrefit, data[0], 36, 3, data[1], 36, 1)
    var problem = String("")
    try:
        _ = predict64(unrefit, data[0], 36, 3)
    except e:
        problem = String(e)
    require(problem.byte_length() > 0, "a refit=False search predicts")
    _ = ridge.handle


def _randomized_delegations() raises:
    var data = _gaps_data()
    var y = List[Float64](length=36, fill=0.0)
    for i in range(36):  # small-loop(fixture rows)
        y[i] = 1.0 if data[0][i * 3] > 0.0 else 0.0
    var lr = made(String("LogisticRegression"), one_key("max_iter"), one_value(named_int(30)))
    var cs: List[Float64] = [0.5, 2.0]
    var s = _randomized(lr, grid_reals(String("C"), cs), True, named_none())
    fit_y(s, data[0], 36, 3, y, 36, 1)
    var best = meta_state(s, String("best_estimator_"), 0)
    var p = apply_float64(s, MEMBER_OP_PREDICT_PROBA, data[0], 36, 3)
    var d = apply_float64(s, MEMBER_OP_DECISION, data[0], 36, 3)
    require(same_f64(p, apply_float64(best, MEMBER_OP_PREDICT_PROBA, data[0], 36, 3)),
            "predict_proba is not best_estimator_'s")
    require(same_f64(d, apply_float64(best, MEMBER_OP_DECISION, data[0], 36, 3)), "decision_function is not best_estimator_'s")
    require(len(p) == 72, "predict_proba is not (n, 2)")
    for i in range(36):  # small-loop(fixture rows)
        require(abs(p[i * 2] + p[i * 2 + 1] - 1.0) <= 1e-6, "proba row " + String(i) + " does not sum to 1")
        require(d[i] == d[i], "decision_function row " + String(i) + " is not finite")
    _ = lr.handle


def _randomized_transform() raises:
    var data = _gaps_data()
    var scaler = plain(String("StandardScaler"))
    var means: List[Bool] = [False, True]
    var scorer = _scorer(String("mean_squared_error"), String("transform"), False)
    var s = _randomized(scaler, grid_bools(String("with_mean"), means), True, scorer.estimator_value())
    var y = List[Float64](length=108, fill=0.0)
    for i in range(108):  # small-loop(fixture values): fit(x, x)
        y[i] = Float64(data[0][i])
    fit_y(s, data[0], 36, 3, y, 36, 3)
    var best = meta_state(s, String("best_estimator_"), 0)
    require(same_f64(apply_float64(s, MEMBER_OP_TRANSFORM, data[0], 36, 3),
                     apply_float64(best, MEMBER_OP_TRANSFORM, data[0], 36, 3)), "transform is not best_estimator_'s")
    _ = scaler.handle
    _ = scorer.handle


def _permutation_twice() raises:
    var x = pseudo(48 * 3, 26)
    var y = List[Float64](length=48, fill=0.0)
    var groups = List[Float64](length=48, fill=0.0)
    for i in range(48):  # small-loop(fixture rows)
        y[i] = Float64(Float32(Float64(x[i * 3]) - Float64(x[i * 3 + 1])))
        groups[i] = Float64(i // 8)
    var answers = List[List[Float64]]()
    for _rep in range(2):  # small-loop(the two calls)
        var ridge = made(String("Ridge"), one_key("alpha"), one_value(named_float(1.0)))
        var kfold = made(String("KFold"), one_key("n_splits"), one_value(named_int(3)))
        var keys: List[String] = ["estimator", "cv", "n_permutations", "random_state"]
        var values = List[SchemaValue]()
        values.append(ridge.estimator_value())
        values.append(kfold.estimator_value())
        values.append(named_int(5))
        values.append(named_int(4))
        var ak: List[String] = ["X", "y", "groups"]
        var arrays = List[FunctionArray]()
        arrays.append(FunctionArray.f32(x.copy(), 48, 3))
        arrays.append(FunctionArray.f64(y.copy(), 48, 0))
        arrays.append(FunctionArray.f64(groups.copy(), 48, 0))
        var got = call(String("model_selection.permutation_test_score"), keys, values, ak, arrays)
        var all = got.values[got.index(String("score"))].copy()
        var ps = got.values[got.index(String("permutation_scores"))].copy()
        for i in range(len(ps)):  # small-loop(the permutations)
            all.append(ps[i])
        all.append(got.values[got.index(String("pvalue"))][0])
        answers.append(all^)
        _ = ridge.handle
        _ = kfold.handle
    require(same_f64(answers[0], answers[1]), "permutation_test_score with groups differs between two calls")


def _splitter(which: Int) raises -> Member:
    """The old test's 15 splitters, in its order."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    var name = String("")
    if which == 0 or which == 1:
        name = String("KFold")
        keys.append(String("n_splits"))
        values.append(named_int(3))
        if which == 1:
            keys.append(String("shuffle"))
            values.append(named_bool(True))
            keys.append(String("random_state"))
            values.append(named_int(1))
    elif which == 2 or which == 3 or which == 4 or which == 5:
        var names: List[String] = ["StratifiedKFold", "GroupKFold", "StratifiedGroupKFold", "TimeSeriesSplit"]
        name = names[which - 2]
        keys.append(String("n_splits"))
        values.append(named_int(3))
    elif which == 6:
        name = String("LeaveOneOut")
    elif which == 7:
        name = String("LeavePOut")
        keys.append(String("p"))
        values.append(named_int(2))
    elif which == 8:
        name = String("LeaveOneGroupOut")
    elif which == 9:
        name = String("LeavePGroupsOut")
        keys.append(String("n_groups"))
        values.append(named_int(2))
    elif which == 10 or which == 11 or which == 12:
        var names: List[String] = ["ShuffleSplit", "GroupShuffleSplit", "StratifiedShuffleSplit"]
        name = names[which - 10]
        keys.append(String("n_splits"))
        values.append(named_int(3))
        keys.append(String("random_state"))
        values.append(named_int(0))
    else:
        name = String("RepeatedKFold") if which == 13 else String("RepeatedStratifiedKFold")
        keys.append(String("n_splits"))
        values.append(named_int(2))
        keys.append(String("n_repeats"))
        values.append(named_int(2))
        keys.append(String("random_state"))
        values.append(named_int(0))
    return Member(name, keys^, values^)


def _splits_of(mut m: Member, x: List[Float32], y: List[Float64], groups: List[Float64]) raises -> Tuple[List[Int], Int]:
    """split(X, y, groups) flattened (train rows, -1, test rows, -2 per fold) and get_n_splits(X, y, groups)."""
    var keys: List[String] = ["groups"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(groups.copy()))
    var xv = f32_matrix(x, 12, 2, "X")
    var yv = MemberMatrix(Int(y.unsafe_ptr()), 12, 1, MEMBER_F64)
    var a = m.call_named(MEMBER_OP_TRANSFORM, -1, xv, yv, MemberMatrix(), keys, values, MemberMatrix(), MemberMatrix())
    var n = m.call_named(MEMBER_OP_SCORE, -1, xv, yv, MemberMatrix(), keys, values, MemberMatrix(), MemberMatrix())
    _ = len(x)
    _ = len(y)
    var folds = _pairs(a)
    var flat = List[Int]()
    for f in range(len(folds[0])):  # small-loop(the folds): train rows, -1, test rows, -2
        for i in range(len(folds[0][f])):  # small-loop(fold rows)
            flat.append(folds[0][f][i])
        flat.append(-1)
        for i in range(len(folds[1][f])):  # small-loop(fold rows)
            flat.append(folds[1][f][i])
        flat.append(-2)
    var count = Int(n.value) if n.index(String("n_splits")) < 0 else n.int_at(String("n_splits"))
    return (flat^, count)


def _every_splitter() raises:
    var x = List[Float32](length=24, fill=0.0)
    var y = List[Float64](length=12, fill=0.0)
    var groups = List[Float64](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        y[i] = Float64(i % 2)
        groups[i] = Float64(i // 3)
    for which in range(15):  # small-loop(the 15 splitters)
        var a = _splitter(which)
        var b = _splitter(which)
        var first = _splits_of(a, x, y, groups)
        var again = _splits_of(b, x, y, groups)
        var keys: List[String] = ["groups"]
        var values = List[SchemaValue]()
        values.append(SchemaValue(groups.copy()))
        var split = a.call_named(MEMBER_OP_TRANSFORM, -1, f32_matrix(x, 12, 2, "X"),
                                 MemberMatrix(Int(y.unsafe_ptr()), 12, 1, MEMBER_F64), MemberMatrix(), keys, values,
                                 MemberMatrix(), MemberMatrix())
        _ = len(x)  # viewed by the call above (AGENTS.md part 6: the last splitter's call was its last use)
        _ = len(y)
        require(split.count(String("")) == first[1], "splitter " + String(which)
                + ": the split count is not get_n_splits " + String(first[1]))
        require(len(first[0]) == len(again[0]), "splitter " + String(which) + ": a second splitter splits otherwise")
        for i in range(len(first[0])):  # small-loop(the split words)
            require(first[0][i] == again[0][i], "splitter " + String(which) + ": a second splitter splits otherwise")


def _group_count(groups: List[Float64], distinct: Int) raises:
    var x = List[Float32](length=6, fill=0.0)
    var keys: List[String] = ["groups"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(groups.copy()))
    var logo = plain(String("LeaveOneGroupOut"))
    var a = logo.call_named(MEMBER_OP_SCORE, -1, f32_matrix(x, 6, 1, "X"), MemberMatrix(), MemberMatrix(), keys, values,
                            MemberMatrix(), MemberMatrix())
    var lpgo = made(String("LeavePGroupsOut"), one_key("n_groups"), one_value(named_int(2)))
    var b = lpgo.call_named(MEMBER_OP_SCORE, -1, f32_matrix(x, 6, 1, "X"), MemberMatrix(), MemberMatrix(), keys, values,
                            MemberMatrix(), MemberMatrix())
    _ = len(x)
    var na = Int(a.value) if a.index(String("n_splits")) < 0 else a.int_at(String("n_splits"))
    var nb = Int(b.value) if b.index(String("n_splits")) < 0 else b.int_at(String("n_splits"))
    require(na == distinct, "LeaveOneGroupOut.get_n_splits is " + String(na) + ", not " + String(distinct))
    require(nb == distinct * (distinct - 1) // 2, "LeavePGroupsOut(2).get_n_splits is " + String(nb))


def _group_counts() raises:
    var a: List[Float64] = [3.0, 1.0, 3.0, 2.0, 1.0, 7.0]
    _group_count(a, 4)
    var b: List[Float64] = [0.5, 1.0, 0.5, 2.0, 1.0, 1.0]
    _group_count(b, 3)


def _three_classes() -> Tuple[List[Float32], List[Float64]]:
    var x: List[Float32] = [0.0, 0.1, 0.2, 0.0, 1.0, 1.1, 1.2, 0.9, 2.0, 2.1, 2.2, 1.9, 0.1, 0.3, 1.1, 1.0, 2.1, 2.0, 0.3,
                            0.2, 1.3, 1.2, 2.3, 2.2]
    var y: List[Float64] = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0]
    return (x^, y^)


def _calibrated_search() raises:
    var data = _three_classes()
    var lr = made(String("LogisticRegression"), one_key("max_iter"), one_value(named_int(50)))
    var scorer = _scorer(String("zero_one_loss"), String(""), False)
    var cs: List[Float64] = [0.5, 1.0]
    var s = _search(lr, grid_reals(String("C"), cs), named_int(2), scorer.estimator_value(), True, False)
    var keys: List[String] = ["estimator", "cv"]
    var values = List[SchemaValue]()
    values.append(s.estimator_value())
    values.append(named_int(2))
    var cal = Member(String("CalibratedClassifierCV"), keys^, values^)
    fit_y(cal, data[0], 12, 2, data[1], 12, 1)
    var p = apply_float64(cal, MEMBER_OP_PREDICT_PROBA, data[0], 12, 2)
    require(len(p) == 36, "CalibratedClassifierCV(search) predict_proba is not (12, 3)")
    for i in range(12):  # small-loop(fixture rows)
        require(abs(p[i * 3] + p[i * 3 + 1] + p[i * 3 + 2] - 1.0) <= 1e-5, "row " + String(i) + " does not sum to 1")
    _ = lr.handle
    _ = scorer.handle
    _ = s.handle


def _stack_method() raises:
    var data = _three_classes()
    var lr = made(String("LogisticRegression"), one_key("max_iter"), one_value(named_int(50)))
    var handles: List[Int] = [lr.handle]
    var names: List[String] = ["lr"]
    var keys: List[String] = ["estimators", "stack_method"]
    var values = List[SchemaValue]()
    values.append(est_list(handles, names))
    values.append(named_text("bogus"))
    var problem = String("")
    try:
        var stack = Member(String("StackingClassifier"), keys^, values^)
        fit_y(stack, data[0], 12, 2, data[1], 12, 1)
    except e:
        problem = String(e)
    expect_words(problem, "stack_method must be auto, predict_proba, decision_function or predict",
                 "StackingClassifier(stack_method='bogus')")
    _ = lr.handle


def _joined_rows_split(stratify: FunctionArray, what: String) raises:
    """train_test_split of rows 0 .. 3 in halves, rows 0 and 1 one class of `stratify` and rows 2 and 3 another: each
    side holds one of each."""
    var keys: List[String] = ["test_size", "random_state"]
    var values = List[SchemaValue]()
    values.append(named_int(2))
    values.append(named_int(0))
    var ak: List[String] = ["arrays", "stratify"]
    var arrays = List[FunctionArray]()
    var ids: List[Float64] = [0.0, 1.0, 2.0, 3.0]
    arrays.append(FunctionArray.f64(ids^, 4, 0))
    arrays.append(stratify.copy())
    var got = call(String("model_selection.train_test_split"), keys, values, ak, arrays)
    # train and test are lists, one item per array given (the RESULT's "train.<i>" fields under its nesting)
    var sides: List[String] = ["train", "test"]
    for s in range(2):  # small-loop(the two sides)
        var side = got.list(sides[s])
        require(len(side) == 1, what + ": " + sides[s] + " is not a list of the one array given")
        var rows = side[0].copy()
        require(len(rows) == 2 and (rows[0] < 2.0) != (rows[1] < 2.0), what + ": " + sides[s]
                + " does not hold one row of each class")


def _text_matrices() raises:
    # rows 0 and 1 join alike ("a b c"), rows 2 and 3 too ("a x"): coded by cell, or by the first column alone, a class
    # of rows 0 and 1 has one row or none
    var labels: List[String] = ["a", "b c", "a b", "c", "a", "x", "a", "x"]
    _joined_rows_split(FunctionArray.text(labels, 2), String("stratify of two text columns"))
    var numbers: List[Float64] = [1.0, 2.0, 1.0, 2.0, 1.0, 3.0, 1.0, 3.0]
    _joined_rows_split(FunctionArray.f64(numbers^, 4, 2), String("stratify of two number columns"))
    # KFold(2): each test row's nearest training row (0.1 apart, the others 10) has its own two labels
    var x: List[Float32] = [0.0, 10.0, 0.1, 10.1]
    var y: List[String] = ["b", "é", "a", "b", "b", "é", "a", "b"]
    var knc = made(String("KNeighborsClassifier"), one_key("n_neighbors"), one_value(named_int(1)))
    var keys: List[String] = ["estimator", "cv"]
    var values = List[SchemaValue]()
    values.append(knc.estimator_value())
    values.append(named_int(2))
    var ak: List[String] = ["X", "y"]
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f32(x.copy(), 4, 1))
    arrays.append(FunctionArray.text(y, 2))
    var got = call(String("model_selection.cross_val_predict"), keys, values, ak, arrays).text(String("predictions"))
    _ = knc.handle
    require(len(got) == 8, "cross_val_predict of two text outputs: " + String(len(got)) + " labels, 8 expected")
    for i in range(8):  # small-loop(the labels)
        require(got[i] == y[i], "cross_val_predict of two text outputs: label " + String(i) + " is " + got[i])
    # check_cv: a y of several columns is neither binary nor multiclass: KFold, whose split reads no y
    var cv_keys: List[String] = ["cv", "classifier"]
    var cv_values = List[SchemaValue]()
    cv_values.append(named_int(2))
    cv_values.append(named_bool(True))
    var cv_arrays = List[FunctionArray]()
    cv_arrays.append(FunctionArray.text(y, 2))
    var made_cv = call(String("model_selection.check_cv"), cv_keys, cv_values, one_key("y"), cv_arrays)
    var splitter = adopt_answered(made_cv.take_handle(String("cv"), 57))
    var folds = _split_member(splitter, x, 4, 1)
    require(len(folds[1]) == 2 and folds[1][0][0] == 0 and folds[1][0][1] == 1, "check_cv of two text columns: not KFold")


def search_case(which: Int) raises:
    if which == 0:
        _stratified_multi()
    elif which == 1:
        _accuracy_splits()
    elif which == 2:
        _cvp_mixture()
    elif which == 3:
        _none_regressors()
    elif which == 4:
        _none_classifiers()
    elif which == 5:
        _none_envelope()
    elif which == 6:
        _all_fits_failed()
    elif which == 7:
        _nested_searches()
    elif which == 8:
        _cvp_bool_multi()
    elif which == 9:
        _r2_log_proba()
    elif which == 10:
        _hinge_tuple()
    elif which == 11:
        _tier_scorer()
    elif which == 12:
        _check_cv()
    elif which == 13:
        _learning_curve()
    elif which == 14:
        _randomized_refit()
    elif which == 15:
        _randomized_delegations()
    elif which == 16:
        _randomized_transform()
    elif which == 17:
        _permutation_twice()
    elif which == 18:
        _every_splitter()
    elif which == 19:
        _group_counts()
    elif which == 20:
        _calibrated_search()
    elif which == 22:
        _text_matrices()
    else:
        _stack_method()


def run_checks() raises:
    check_cases_serial("parity_a search", PARITY_SEARCH_CASES, search_case)


def test_searches_scorers_and_splitters() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
