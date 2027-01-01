# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HALVING SEARCHES AND THE COMPOSITIONS (lane w28-compose, 2026-12-12), driven through the core's C steps as a C
caller drives them (parity_b_common: made by name, fitted, asked, read). The cases run in parallel (one per host task),
each on its own states.

EXPECTED VALUES ARE DERIVED INDEPENDENTLY, never read from the class under test:
- a halving search over a PARAMETER resource is, iteration by iteration, a GridSearchCV over the same candidates with the
  resource set to that iteration's value and the same int cv folds; the candidates of the next iteration are chosen by
  hand from those means (ascending, the NaN means first, the last ceil(n / factor); equal means keep candidate order:
  a stable sort, as scikit-learn's stable argsort over the rank keeps them), and the schedule is scikit-learn's
  formula worked by hand in the case's comment. The refitted best is the best candidate made alone with the last
  resource, fitted on every row.
- a composition's answer is its members made alone by name and run by hand through the same C steps (a float64 RESULT
  rounded to float32 where the next estimator's C admission rounds it), compared BIT FOR BIT.

    test_compose_cases
      case 0  HalvingGridSearchCV(Lasso(), {"alpha": [0.01, 0.1, 1.0, 10.0]}, resource="max_iter", max_resources=4,
              factor=2, cv=2) on a plane: scikit-learn's schedule by hand (n_required = 1 + floor(log2 4) = 3;
              min_resources 'exhaust' = max(1, 4 // 2**2) = 1; n_possible = 1 + floor(log2(4 // 1)) = 3; 3 iterations,
              n_resources [1, 2, 4], n_candidates [4, 2, 1]); every row's mean_test_score equals GridSearchCV(Lasso(
              max_iter=r)) over the same alphas at that row's candidate; each iteration's candidates are the previous
              one's best half in ascending order; predict equals Lasso(alpha=best, max_iter=4) fitted alone.
      case 1  HalvingGridSearchCV(Ridge(), {"alpha": [0.1, 1.0, 10.0, 100.0]}, factor=2, cv=2) on 12 rows (resource
              n_samples): min_resources 'exhaust' = max(2 * 2, 12 // 2**2) = 4, n_possible = 1 + floor(log2 3) = 2,
              n_iterations_ 2, n_resources_ [4, 8], n_candidates_ [4, 2], n_remaining_candidates_ 1, cv_results_ iter
              [0, 0, 0, 0, 1, 1] and n_resources [4, 4, 4, 4, 8, 8], best_index_ in the last iteration.
      case 2  the halving refusals in scikit-learn's words: a resource among the searched keys, max_resources='auto'
              with a parameter resource, factor=0 (its parameter validation).
      case 3  make_pipeline(StandardScaler(), StandardScaler(), LinearRegression()) names its steps 'standardscaler-1',
              'standardscaler-2', 'linearregression' and predicts as the three steps by hand; make_union(StandardScaler(),
              MinMaxScaler()) names 'standardscaler', 'minmaxscaler' in FeatureUnion's transformer_list.
      case 4  get_feature_names_out (scikit-learn's rules by hand, over x0 x1 x2): Pipeline(StandardScaler, PCA(2))
              pca0 pca1; FeatureUnion std__x0 .. pca__pca1; ColumnTransformer([("a", StandardScaler, [0, 1]), ("b",
              "passthrough", [2])]) a__x0 a__x1 b__x2.
      case 5  ColumnTransformer given as one TREE of (name, transformer, columns) entries, columns by name ["c0", "c1"]
              and index [2], fitted on columns named c0 c1 c2: transform equals StandardScaler alone on columns 0, 1
              then column 2 (core/meta_make_names.mojo, ensemble/meta_admit_union.mojo `meta_columns_renew`).
      case 6  Pipeline([("sel", SelectKBest(k=2)), ("clf", LogisticRegression())]) on labels: SelectKBest reads y as
              numbers (the labels' values), predict_proba equals the steps by hand.
      case 7  TransformedTargetRegressor(LinearRegression, KBinsDiscretizer(n_bins=2, encode='ordinal')) leaves the
              check_inverse warning (notice 27); check_inverse=False leaves none.
      case 8  a search inside a Pipeline (GridSearchCV(Ridge, {"alpha": [0.5]}) as the final step) and a Pipeline inside
              VotingRegressor (one member) answer as the steps by hand (Ridge(alpha=0.5) / LinearRegression after
              StandardScaler).
      case 9  save / load (model file), pickle (state blob) and clone + fit of Pipeline, FeatureUnion,
              TransformedTargetRegressor and HalvingGridSearchCV answer bit for bit as the fitted state.
      case 10 Pipeline([ColumnTransformer by name (a TREE), GridSearchCV(Ridge, {"alpha": [0.5]})]) on columns named
              c0 c1 c2: the nested by-name renew (word 3) beside the nested search's (word 5); predict equals by hand.
      case 11 a Pipeline inside cross_val_score (each fold's score by hand), StackingRegressor (meta features over
              KFold(2) by hand) and BaggingRegressor (n_estimators=1, bootstrap=False: equals its one fitted unit).
      case 12 (lane w33-compose-audit; lane w35-core) an empty ColumnTransformer selection left unfitted with no output
              column (transform = the passthrough entry alone, names, state blob); FeatureUnion with
              verbose_feature_names_out=False over two scalers refused naming ['x0', 'x1', 'x2'] (Counter.most_common);
              HalvingGridSearchCV with factor=0.5 refused at admission (n_iterations_ = -1, worked by hand).
      case 13 an IterativeImputer(Pipeline) plan taken as a nested plan (a search candidate's) owns its own copy of the
              Pipeline's entry, named by its word 1 and the nested word 1; over the built-in ridge it owns nothing.
      case 14 (lane w520-s5) make_column_transformer((StandardScaler(), [0]), (StandardScaler(), [1]), (MinMaxScaler(),
              [2]), remainder='passthrough') on four columns: entries named 'standardscaler-1', 'standardscaler-2',
              'minmaxscaler' (scikit-learn's `_name_estimators` by hand), each keeping its column run; transform equals
              each scaler fitted alone on its column then column 3 as it is; get_feature_names_out
              standardscaler-1__x0 standardscaler-2__x1 minmaxscaler__x2 remainder__x3; the same ColumnTransformer
              named explicitly transforms to the same words; output_indices_ [0, 1] [1, 2] [2, 3] and remainder [3, 4].
      case 15 the folds given with mojolearn_estimator_folds are a RegressorChain's cv: KNeighborsRegressor(n_neighbors=1)
              on x = 0, 0, 1, 1 with the outputs 0, 0, 4, 4 and 1, 1, 9, 9, each half predicted by the other: the second
              member is fitted on (0, 4) -> 1 and (1, 0) -> 9, and asked for (0, 0) and (1, 4), whose nearest are the
              other's: 9 and 1. Without cross-validation it is fitted on (0, 0) and (1, 4): 1 and 9.
      case 16 MultiOutputRegressor(Ridge(alpha=2)) on x = -1, 1 twice over with the outputs 0, 6 and 3, -3: x has the
              mean 0 and the sum of squares 4, so the slopes are 12 / 6 and -12 / 6 about the means 3 and 0: at 0, 1, 2
              the answers are 3 0, 5 -2, 7 -4. (On a fast GPU build too, where a plain Ridge has a one-program route.)
    (Already in src/checks/native_tests/w25_pipeline.mojo: a Pipeline inside GridSearchCV with a `step__param` grid.)
    Fail-proof: in model_selection/msel_halving_run.mojo `_top_k`, keep the FIRST candidates instead of the last: case 0's
    iteration 1 rows differ.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.native_tests.parity_b_common import (
    Kw, pb_new, pb_new0, pb_free, pb_grid, pb_fit, pb_call, f64s, pb_fit_refusal, pb_result, pb_field, pb_param,
    pb_fit_y2, pb_fit_labels, pb_save, pb_load, pb_state_save, pb_state_load, pb_clone, pb_score,
)
from checks.native_tests.parity_c_common import Block
from checks.native_tests.parity_c_common2 import fn_call
from ensemble.ensemble_member import meta_state_notices_read
from core.member_notices import MEMBER_NOTICE_TTR_INVERSE
from model_selection.msel_halving_run import _floor_log
from core.host_parallel import host_parallelize
from core.member_schema_types import (
    SchemaValue, SchemaNested, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_HANDLE_PASSTHROUGH,
    SCHEMA_VALUE_TEXT, SCHEMA_VALUE_INT, SCHEMA_VALUE_ESTIMATOR,
)
from core.member_param_tree import (
    SCHEMA_VALUE_TREE as SCHEMA_VALUE_TREE_KIND, TREE_LIST as TREE_LIST_KIND, TREE_TUPLE as TREE_TUPLE_KIND,
)
from checks.native_tests.parity_b_common import texts_of
from core.member_state_table import member_state_find
from core.member_host_make import member_host_nested
from core.member_host_door import member_host_folds
from core.seam_meta import seam_meta_names_out
from ensemble.meta_admit import meta_nested_of_plan, meta_nested_release  # case 13
from core.meta_iterimp_words import II_OWNER_STORE, II_OWNER_HEAD
from ensemble.ensemble_member import meta_plan_wrapped  # case 13 (lane w35-core: the imputer's own entry)

comptime _ROWS = 12
comptime _COLS = 3


def _x() -> List[Float32]:
    """Two groups of six rows (around 0 and around 10), columns spread by quarters: exact float32 values."""
    var x = List[Float32](capacity=_ROWS * _COLS)
    for g in range(2):  # small-loop(the two groups)
        for i in range(6):  # small-loop(six rows a group)
            for j in range(_COLS):  # small-loop(three columns)
                x.append(Float32(Float64(g * 10) + Float64(((i * (j + 1) + j) % 5) - 2) * 0.25))
    return x^


def _plane(x: List[Float32]) -> List[Float32]:
    var y = List[Float32](capacity=_ROWS)
    for r in range(_ROWS):  # small-loop(the rows: one exact plane)
        y.append(Float32(1.0 + 2.0 * Float64(x[3 * r]) - Float64(x[3 * r + 1]) + 0.5 * Float64(x[3 * r + 2])))
    return y^


def _floats(values: List[Float64]) -> List[SchemaValue]:
    var out = List[SchemaValue](capacity=len(values))
    for i in range(len(values)):  # small-loop(a grid's values)
        out.append(SchemaValue(SCHEMA_VALUE_FLOAT, values[i], String("")))
    return out^


def _same(a: List[Float64], b: List[Float64]) -> Bool:
    if len(a) != len(b) or len(a) == 0:
        return False
    for i in range(len(a)):  # small-loop(a check's values)
        if a[i] != b[i]:
            return False
    return True


def _ints(values: List[Float64], expected: List[Int]) -> Bool:
    if len(values) != len(expected):
        return False
    for i in range(len(values)):  # small-loop(a check's values)
        if values[i] != Float64(expected[i]):
            return False
    return True


def _grid_means(base: String, resource: String, value: Int, alphas: List[Float64], x: List[Float32],
                y: List[Float32]) raises -> List[Float64]:
    """GridSearchCV(base(resource=value), {"alpha": alphas}, cv=2): every candidate's mean_test_score (by hand)."""
    var kw = Kw()
    kw.put_int(resource, value)
    var est = pb_new(base, kw)
    var gs = 0
    var out = List[Float64]()
    try:
        var gs_kw = Kw()
        gs_kw.put_estimator(String("estimator"), est)
        gs_kw.put_int(String("cv"), 2)
        gs = pb_new(String("GridSearchCV"), gs_kw)
        pb_grid(gs, 0, String("alpha"), _floats(alphas))
        pb_fit(gs, x, _ROWS, _COLS, y)
        out = pb_field(pb_result(gs, String("cv_results_")), String("mean_test_score"))
    finally:
        if gs != 0:
            pb_free(gs)
        pb_free(est)
    return out^


def _keep_best(means: List[Float64], survivors: List[Int], keep: Int) -> List[Int]:
    """By hand: the survivors in ascending order of their means (NaN first, ties in order), the last `keep`."""
    var nan = List[Int]()
    var num = List[Int]()
    for i in range(len(survivors)):  # small-loop(the iteration's candidates)
        if means[i] != means[i]:
            nan.append(i)
        else:
            var at = len(num)
            num.append(i)
            while at > 0 and means[num[at - 1]] > means[i]:  # small-loop(selection by insertion)
                num[at] = num[at - 1]
                at -= 1
            num[at] = i
    var order = nan.copy()
    for i in range(len(num)):  # small-loop(the numbers after the NaN)
        order.append(num[i])
    var out = List[Int]()
    for j in range(max(len(order) - keep, 0), len(order)):  # small-loop(the kept candidates)
        out.append(survivors[order[j]])
    return out^


def _case_halving_param() raises -> Bool:
    var x = _x()
    var y = _plane(x)
    var alphas: List[Float64] = [0.01, 0.1, 1.0, 10.0]
    var resources: List[Int] = [1, 2, 4]
    var kept: List[Int] = [4, 2, 1]
    # by hand: each iteration's GridSearchCV means at its resource, the survivors chosen from them
    var expected_means = List[Float64]()
    var expected_alpha = List[Float64]()
    var survivors: List[Int] = [0, 1, 2, 3]
    for it in range(3):  # small-loop(the three iterations)
        var all_means = _grid_means(String("Lasso"), String("max_iter"), resources[it], alphas, x, y)
        var means_it = List[Float64]()
        for s in range(len(survivors)):  # small-loop(the iteration's candidates)
            means_it.append(all_means[survivors[s]])
            expected_means.append(all_means[survivors[s]])
            expected_alpha.append(alphas[survivors[s]])
        if it < 2:
            survivors = _keep_best(means_it, survivors, kept[it + 1])
    var best_alpha = expected_alpha[len(expected_alpha) - 1]
    var lasso_kw = Kw()
    lasso_kw.put_float(String("alpha"), best_alpha)
    lasso_kw.put_int(String("max_iter"), 4)
    var alone = pb_new(String("Lasso"), lasso_kw)
    var expected_pred = List[Float64]()
    try:
        pb_fit(alone, x, _ROWS, _COLS, y)
        expected_pred = f64s(pb_call(alone, String("predict"), x, _ROWS, _COLS)[0])
    finally:
        pb_free(alone)
    var base = pb_new0(String("Lasso"))
    var hs = 0
    var ok = False
    try:
        var kw = Kw()
        kw.put_estimator(String("estimator"), base)
        kw.put_text(String("resource"), String("max_iter"))
        kw.put_int(String("max_resources"), 4)
        kw.put_int(String("factor"), 2)
        kw.put_int(String("cv"), 2)
        hs = pb_new(String("HalvingGridSearchCV"), kw)
        pb_grid(hs, 0, String("alpha"), _floats(alphas))
        pb_fit(hs, x, _ROWS, _COLS, y)
        var cv = pb_result(hs, String("cv_results_"))
        ok = _same(pb_field(cv, String("mean_test_score")), expected_means)
        ok = ok and _same(pb_field(cv, String("param_alpha")), expected_alpha)
        ok = ok and _ints(pb_field(cv, String("iter")), [0, 0, 0, 0, 1, 1, 2])
        ok = ok and _ints(pb_field(cv, String("n_resources")), [1, 1, 1, 1, 2, 2, 4])
        ok = ok and _ints(pb_field(cv, String("param_max_iter")), [1, 1, 1, 1, 2, 2, 4])
        ok = ok and _ints(pb_field(pb_result(hs, String("n_resources_")), String("n_resources_")), resources)
        ok = ok and _ints(pb_field(pb_result(hs, String("n_candidates_")), String("n_candidates_")), kept)
        ok = ok and _ints(pb_field(pb_result(hs, String("best_index_")), String("best_index_")), [6])
        ok = ok and _same(f64s(pb_call(hs, String("predict"), x, _ROWS, _COLS)[0]), expected_pred)
    finally:
        if hs != 0:
            pb_free(hs)
        pb_free(base)
    return ok


def _case_halving_samples() raises -> Bool:
    var x = _x()
    var y = _plane(x)
    var base = pb_new0(String("Ridge"))
    var hs = 0
    var ok = False
    try:
        var kw = Kw()
        kw.put_estimator(String("estimator"), base)
        kw.put_int(String("factor"), 2)
        kw.put_int(String("cv"), 2)
        hs = pb_new(String("HalvingGridSearchCV"), kw)
        var alphas: List[Float64] = [0.1, 1.0, 10.0, 100.0]
        pb_grid(hs, 0, String("alpha"), _floats(alphas))
        pb_fit(hs, x, _ROWS, _COLS, y)
        var cv = pb_result(hs, String("cv_results_"))
        ok = _ints(pb_field(cv, String("iter")), [0, 0, 0, 0, 1, 1])
        ok = ok and _ints(pb_field(cv, String("n_resources")), [4, 4, 4, 4, 8, 8])
        ok = ok and _ints(pb_field(pb_result(hs, String("n_resources_")), String("n_resources_")), [4, 8])
        ok = ok and _ints(pb_field(pb_result(hs, String("n_candidates_")), String("n_candidates_")), [4, 2])
        ok = ok and _ints(pb_field(pb_result(hs, String("n_iterations_")), String("n_iterations_")), [2])
        ok = ok and _ints(pb_field(pb_result(hs, String("n_possible_iterations_")), String("n_possible_iterations_")),
                          [2])
        ok = ok and _ints(pb_field(pb_result(hs, String("n_required_iterations_")), String("n_required_iterations_")),
                          [3])
        ok = ok and _ints(pb_field(pb_result(hs, String("min_resources_")), String("min_resources_")), [4])
        ok = ok and _ints(pb_field(pb_result(hs, String("max_resources_")), String("max_resources_")), [12])
        ok = ok and _ints(pb_field(pb_result(hs, String("n_remaining_candidates_")),
                                   String("n_remaining_candidates_")), [1])
        var best = pb_field(pb_result(hs, String("best_index_")), String("best_index_"))
        ok = ok and len(best) == 1 and best[0] >= 4.0 and best[0] <= 5.0
        # the iteration count at exact powers, by integer arithmetic (243 candidates, factor 3: floor(log) 5; 1000, 10: 3)
        ok = ok and _floor_log(243.0, 3.0) == 5 and _floor_log(1000.0, 10.0) == 3 and _floor_log(242.0, 3.0) == 4
    finally:
        if hs != 0:
            pb_free(hs)
        pb_free(base)
    return ok


def _halving_refusal(kw: Kw, base: Int, grid_key: String, words: String) raises -> Bool:
    var x = _x()
    var y = _plane(x)
    var hs = 0
    var ok = False
    try:
        var made = kw.copy()
        made.put_estimator(String("estimator"), base)
        hs = pb_new(String("HalvingGridSearchCV"), made)
        var alphas: List[Float64] = [0.1, 1.0]
        pb_grid(hs, 0, grid_key, _floats(alphas))
        ok = pb_fit_refusal(hs, x, _ROWS, _COLS, y).find(words) >= 0
    finally:
        if hs != 0:
            pb_free(hs)
    return ok


def _case_halving_refusals() raises -> Bool:
    var base = pb_new0(String("Lasso"))
    var ok = False
    try:
        var in_grid = Kw()
        in_grid.put_text(String("resource"), String("alpha"))
        in_grid.put_int(String("max_resources"), 4)
        ok = _halving_refusal(in_grid, base, String("alpha"), String("ValueError: Cannot use parameter alpha as the "
                              + "resource since it is part of the searched parameters."))
        var auto = Kw()
        auto.put_text(String("resource"), String("max_iter"))
        ok = ok and _halving_refusal(auto, base, String("alpha"), String("ValueError: resource can only be "
                                     + "'n_samples' when max_resources='auto'"))
        var zero = Kw()
        zero.put_int(String("factor"), 0)
        ok = ok and _halving_refusal(zero, base, String("alpha"), String("ValueError: The 'factor' parameter of "
                                     + "HalvingGridSearchCV must be a float in the range (0, inf). Got 0 instead."))
    finally:
        pb_free(base)
    return ok


def _rounded(values: List[Float64]) -> List[Float32]:
    """A RESULT's float64 values rounded to float32 (the next estimator's C admission of X)."""
    var out = List[Float32](capacity=len(values))
    for i in range(len(values)):  # small-loop(a check's values)
        out.append(Float32(values[i]))
    return out^


def _transformed(name: String, x: List[Float32]) raises -> List[Float32]:
    """Transformer `name` fitted alone on x, its transform of x rounded to float32 (one step by hand)."""
    var est = pb_new0(name)
    var out = List[Float32]()
    try:
        pb_fit(est, x, _ROWS, _COLS, List[Float32]())
        out = _rounded(f64s(pb_call(est, String("transform"), x, _ROWS, _COLS)[0]))
    finally:
        pb_free(est)
    return out^


def _same_texts(a: List[String], b: List[String]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a few names)
        if a[i] != b[i]:
            return False
    return True


def _case_makers() raises -> Bool:
    """make_pipeline(StandardScaler(), StandardScaler(), LinearRegression()): a Pipeline whose steps are named
    'standardscaler-1', 'standardscaler-2', 'linearregression' (scikit-learn's `_name_estimators`, by hand), whose
    predict equals the three steps by hand; make_union(StandardScaler(), MinMaxScaler()): a FeatureUnion whose
    transformer_list is named 'standardscaler', 'minmaxscaler'."""
    var x = _x()
    var y = _plane(x)
    var once = _transformed(String("StandardScaler"), x)
    var twice = _transformed(String("StandardScaler"), once)
    var lin_alone = pb_new0(String("LinearRegression"))
    var expected = List[Float64]()
    try:
        pb_fit(lin_alone, twice, _ROWS, _COLS, y)
        expected = f64s(pb_call(lin_alone, String("predict"), twice, _ROWS, _COLS)[0])
    finally:
        pb_free(lin_alone)
    var s1 = pb_new0(String("StandardScaler"))
    var s2 = pb_new0(String("StandardScaler"))
    var lin = pb_new0(String("LinearRegression"))
    var mm = pb_new0(String("MinMaxScaler"))
    var pipe = 0
    var union = 0
    var ok = False
    try:
        var kw = Kw()
        var handles: List[Int] = [s1, s2, lin]
        kw.put_estimators(String("steps"), List[String](), handles)
        pipe = pb_new(String("make_pipeline"), kw)
        var names = pb_param(pipe, String("steps")).keys.copy()
        var want: List[String] = [String("standardscaler-1"), String("standardscaler-2"), String("linearregression")]
        ok = _same_texts(names, want)
        pb_fit(pipe, x, _ROWS, _COLS, y)
        ok = ok and _same(f64s(pb_call(pipe, String("predict"), x, _ROWS, _COLS)[0]), expected)
        var ukw = Kw()
        var uhandles: List[Int] = [s1, mm]
        ukw.put_estimators(String("transformers"), List[String](), uhandles)
        union = pb_new(String("make_union"), ukw)
        var unames = pb_param(union, String("transformer_list")).keys.copy()
        var uwant: List[String] = [String("standardscaler"), String("minmaxscaler")]
        ok = ok and _same_texts(unames, uwant)
    finally:
        if union != 0:
            pb_free(union)
        if pipe != 0:
            pb_free(pipe)
        pb_free(mm)
        pb_free(lin)
        pb_free(s2)
        pb_free(s1)
    return ok


def _names(handle: Int) raises -> List[String]:
    """get_feature_names_out() of a composition, through the C entry's own dispatch (core/seam_meta.mojo)."""
    var entry = member_state_find(handle)
    return texts_of(seam_meta_names_out(entry[].plan, entry[].record, entry[].state, List[String](),
                                        List[SchemaValue]()))


def _case_names() raises -> Bool:
    """get_feature_names_out, scikit-learn's rules worked by hand over X's three columns (no feature names: x0 x1 x2):
    Pipeline(StandardScaler, PCA(n_components=2)): StandardScaler keeps x0 x1 x2, PCA names pca0 pca1;
    FeatureUnion([("std", StandardScaler), ("pca", PCA(2))]): std__x0 std__x1 std__x2 pca__pca0 pca__pca1;
    ColumnTransformer([("a", StandardScaler, [0, 1]), ("b", "passthrough", [2])]): a__x0 a__x1 b__x2."""
    var x = _x()
    var std = pb_new0(String("StandardScaler"))
    var pkw = Kw()
    pkw.put_int(String("n_components"), 2)
    var pca = pb_new(String("PCA"), pkw)
    var pipe = 0
    var union = 0
    var ct = 0
    var ok = False
    try:
        var kw = Kw()
        var handles: List[Int] = [std, pca]
        kw.put_estimators(String("steps"), [String("std"), String("pca")], handles)
        pipe = pb_new(String("Pipeline"), kw)
        pb_fit(pipe, x, _ROWS, _COLS, List[Float32]())
        var want_pipe: List[String] = [String("pca0"), String("pca1")]
        ok = _same_texts(_names(pipe), want_pipe)
        var ukw = Kw()
        ukw.put_estimators(String("transformer_list"), [String("std"), String("pca")], handles)
        union = pb_new(String("FeatureUnion"), ukw)
        pb_fit(union, x, _ROWS, _COLS, List[Float32]())
        var want_union: List[String] = [String("std__x0"), String("std__x1"), String("std__x2"), String("pca__pca0"),
                                        String("pca__pca1")]
        ok = ok and _same_texts(_names(union), want_union)
        # ColumnTransformer's entries with their column runs (ensemble/meta_admit_union.mojo: [selection, count,
        # payload...] per entry in the list value's numbers; selection 1 = indices)
        var words: List[Int64] = [Int64(std), Int64(SCHEMA_HANDLE_PASSTHROUGH)]
        var listed = SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, words^, [String("a"), String("b")])
        var std_entry = member_state_find(std)
        listed.nested.append(member_host_nested(std_entry[].plan, std_entry[].state, std_entry[].record, std))
        listed.nested.append(SchemaNested())
        listed.numbers = [1.0, 2.0, 0.0, 1.0, 1.0, 1.0, 2.0]
        var ckw = Kw()
        ckw.keys.append(String("transformers"))
        ckw.values.append(listed^)
        ct = pb_new(String("ColumnTransformer"), ckw)
        pb_fit(ct, x, _ROWS, _COLS, List[Float32]())
        var want_ct: List[String] = [String("a__x0"), String("a__x1"), String("b__x2")]
        ok = ok and _same_texts(_names(ct), want_ct)
    finally:
        if ct != 0:
            pb_free(ct)
        if union != 0:
            pb_free(union)
        if pipe != 0:
            pb_free(pipe)
        pb_free(pca)
        pb_free(std)
    return ok


def _node(mut v: SchemaValue, kind: Int, count: Int, word: Int64, text: String):
    """One TREE node, pre-order (core/member_param_tree.mojo's layout)."""
    v.exact.append(Int64(kind | (count << 8)))
    v.exact.append(word)
    v.numbers.append(0.0)
    v.texts.append(text.copy())


def _case_columns_by_name() raises -> Bool:
    """ColumnTransformer([("a", StandardScaler(), ["c0", "c1"]), ("b", "passthrough", [2])]) given as ONE TREE (as an
    adapter sends the language's list of tuples) and fitted on columns named c0 c1 c2: transform equals StandardScaler
    fitted alone on columns 0 and 1 (its transform), then column 2 as it is (by hand)."""
    var x = _x()
    var left = List[Float32](capacity=_ROWS * 2)
    for r in range(_ROWS):  # small-loop(the rows: columns 0 and 1)
        left.append(x[r * _COLS])
        left.append(x[r * _COLS + 1])
    var alone = pb_new0(String("StandardScaler"))
    var scaled = List[Float64]()
    try:
        pb_fit(alone, left, _ROWS, 2, List[Float32]())
        scaled = f64s(pb_call(alone, String("transform"), left, _ROWS, 2)[0])
    finally:
        pb_free(alone)
    var expected = List[Float64](capacity=_ROWS * 3)
    for r in range(_ROWS):  # small-loop(the rows: the scaled block, then column 2)
        expected.append(scaled[2 * r])
        expected.append(scaled[2 * r + 1])
        expected.append(Float64(x[r * _COLS + 2]))
    var std = pb_new0(String("StandardScaler"))
    var ct = 0
    var ok = False
    try:
        var kw = Kw()
        kw.keys.append(String("transformers"))
        kw.values.append(_ct_tree(std))
        ct = pb_new(String("ColumnTransformer"), kw)
        # the C entry keeps a ColumnTransformer-by-name fit's feature names before its fit
        # (capi/mojolearn_core_capi.mojo `_feature_names_before_fit`): the same here
        member_state_find(ct)[].record.feature_names = [String("c0"), String("c1"), String("c2")]
        pb_fit(ct, x, _ROWS, _COLS, List[Float32]())
        ok = _same(f64s(pb_call(ct, String("transform"), x, _ROWS, _COLS)[0]), expected)
    finally:
        if ct != 0:
            pb_free(ct)
        pb_free(std)
    return ok


def _ct_tree(std: Int) -> SchemaValue:
    """[("a", <std>, ["c0", "c1"]), ("b", "passthrough", [2])] as ONE TREE, as an adapter sends the language's list."""
    var tree = SchemaValue(SCHEMA_VALUE_TREE_KIND, 0.0, String(""))
    _node(tree, TREE_LIST_KIND, 2, 0, String(""))
    _node(tree, TREE_TUPLE_KIND, 3, 0, String(""))
    _node(tree, SCHEMA_VALUE_TEXT, 0, 0, String("a"))
    _node(tree, SCHEMA_VALUE_ESTIMATOR, 0, Int64(std), String(""))
    _node(tree, TREE_LIST_KIND, 2, 0, String(""))
    _node(tree, SCHEMA_VALUE_TEXT, 0, 0, String("c0"))
    _node(tree, SCHEMA_VALUE_TEXT, 0, 0, String("c1"))
    _node(tree, TREE_TUPLE_KIND, 3, 0, String(""))
    _node(tree, SCHEMA_VALUE_TEXT, 0, 0, String("b"))
    _node(tree, SCHEMA_VALUE_TEXT, 0, 0, String("passthrough"))
    _node(tree, TREE_LIST_KIND, 1, 0, String(""))
    _node(tree, SCHEMA_VALUE_INT, 0, 2, String(""))
    tree.integer = Int64(len(tree.numbers))
    return tree^


def _case_nested_by_name() raises -> Bool:
    """A ColumnTransformer by name nested in a Pipeline that ALSO nests a search (the two fit-time marks in their own
    words): Pipeline([("ct", ColumnTransformer([("a", StandardScaler(), ["c0", "c1"]), ("b", "passthrough", [2])])),
    ("gs", GridSearchCV(Ridge(), {"alpha": [0.5]}, cv=2))]) fitted on columns named c0 c1 c2 predicts as, by hand,
    StandardScaler on columns 0, 1 and column 2 (float32-rounded), then Ridge(alpha=0.5) fitted on that."""
    var x = _x()
    var y = _plane(x)
    var left = List[Float32](capacity=_ROWS * 2)
    for r in range(_ROWS):  # small-loop(the rows: columns 0 and 1)
        left.append(x[r * _COLS])
        left.append(x[r * _COLS + 1])
    var alone = pb_new0(String("StandardScaler"))
    var ridge_alone = 0
    var expected = List[Float64]()
    try:
        pb_fit(alone, left, _ROWS, 2, List[Float32]())
        var scaled = f64s(pb_call(alone, String("transform"), left, _ROWS, 2)[0])
        var xt = List[Float32](capacity=_ROWS * 3)
        for r in range(_ROWS):  # small-loop(the rows: the scaled block, then column 2)
            xt.append(Float32(scaled[2 * r]))
            xt.append(Float32(scaled[2 * r + 1]))
            xt.append(x[r * _COLS + 2])
        var rkw = Kw()
        rkw.put_float(String("alpha"), 0.5)
        ridge_alone = pb_new(String("Ridge"), rkw)
        pb_fit(ridge_alone, xt, _ROWS, _COLS, y)
        expected = f64s(pb_call(ridge_alone, String("predict"), xt, _ROWS, _COLS)[0])
    finally:
        if ridge_alone != 0:
            pb_free(ridge_alone)
        pb_free(alone)
    var std = pb_new0(String("StandardScaler"))
    var ridge = pb_new0(String("Ridge"))
    var ct = 0
    var gs = 0
    var pipe = 0
    var ok = False
    try:
        var ckw = Kw()
        ckw.keys.append(String("transformers"))
        ckw.values.append(_ct_tree(std))
        ct = pb_new(String("ColumnTransformer"), ckw)
        var gkw = Kw()
        gkw.put_estimator(String("estimator"), ridge)
        gkw.put_int(String("cv"), 2)
        gs = pb_new(String("GridSearchCV"), gkw)
        var alphas: List[Float64] = [0.5]
        pb_grid(gs, 0, String("alpha"), _floats(alphas))
        var kw = Kw()
        var handles: List[Int] = [ct, gs]
        kw.put_estimators(String("steps"), [String("ct"), String("gs")], handles)
        pipe = pb_new(String("Pipeline"), kw)
        member_state_find(pipe)[].record.feature_names = [String("c0"), String("c1"), String("c2")]
        pb_fit(pipe, x, _ROWS, _COLS, y)
        ok = _same(f64s(pb_call(pipe, String("predict"), x, _ROWS, _COLS)[0]), expected)
    finally:
        if pipe != 0:
            pb_free(pipe)
        if gs != 0:
            pb_free(gs)
        if ct != 0:
            pb_free(ct)
        pb_free(ridge)
        pb_free(std)
    return ok


def _take_rows(x: List[Float32], first: Int, count: Int, cols: Int) -> List[Float32]:
    """Rows first .. first + count - 1 of a row-major block."""
    var out = List[Float32](capacity=max(count * cols, 1))
    for r in range(first, first + count):  # small-loop(a fold's rows)
        for j in range(cols):  # small-loop(the columns)
            out.append(x[r * cols + j])
    return out^


def _pipe_hand(xtr: List[Float32], ytr: List[Float32], xte: List[Float32], yte: List[Float32], n_tr: Int,
               n_te: Int) raises -> Tuple[List[Float64], Float64]:
    """Pipeline([StandardScaler, LinearRegression]) by hand on a train block: the scaler fitted alone, its transforms
    rounded to float32, LinearRegression fitted; its predict and its own score (R^2) on the test block."""
    var scaler = pb_new0(String("StandardScaler"))
    var lin = pb_new0(String("LinearRegression"))
    var pred = List[Float64]()
    var score = 0.0
    try:
        pb_fit(scaler, xtr, n_tr, _COLS, List[Float32]())
        var ttr = _rounded(f64s(pb_call(scaler, String("transform"), xtr, n_tr, _COLS)[0]))
        var tte = _rounded(f64s(pb_call(scaler, String("transform"), xte, n_te, _COLS)[0]))
        pb_fit(lin, ttr, n_tr, _COLS, ytr)
        pred = f64s(pb_call(lin, String("predict"), tte, n_te, _COLS)[0])
        score = pb_score(lin, tte, n_te, _COLS, yte)
    finally:
        pb_free(lin)
        pb_free(scaler)
    return (pred^, score)


def _case_carriers() raises -> Bool:
    """A Pipeline([StandardScaler, LinearRegression]) inside the carriers, every expected value by hand over KFold(2)'s
    two contiguous folds (rows 0-5 then 6-11; scikit-learn's KFold without shuffling):
    - cross_val_score(pipe, X, y, cv=2): each fold's score is the pipeline fitted by hand on the other fold, LinearRegression's
      own score (R^2) on the test fold's float32-rounded transform (Pipeline.score is its final step's).
    - StackingRegressor([("p", pipe)], final_estimator=LinearRegression(), cv=2).predict: the meta feature of each row
      the by-hand pipeline fitted on the other fold, the final LinearRegression fitted on those (float32-rounded) and y,
      then asked on the by-hand pipeline refitted on every row.
    - BaggingRegressor(pipe, n_estimators=1, bootstrap=False).predict equals its one fitted unit's (estimators_[0], a
      Pipeline) predict: the mean of one member is that member."""
    var x = _x()
    var y = _plane(x)
    var half = _ROWS // 2
    var x0 = _take_rows(x, 0, half, _COLS)
    var x1 = _take_rows(x, half, half, _COLS)
    var y0 = _take_rows(y, 0, half, 1)
    var y1 = _take_rows(y, half, half, 1)
    var fold0 = _pipe_hand(x1, y1, x0, y0, half, half)  # test fold 0 (rows 0-5)
    var fold1 = _pipe_hand(x0, y0, x1, y1, half, half)  # test fold 1 (rows 6-11)
    var meta = List[Float32](capacity=_ROWS)
    for i in range(half):  # small-loop(fold 0's meta features)
        meta.append(Float32(fold0[0][i]))
    for i in range(half):  # small-loop(fold 1's meta features)
        meta.append(Float32(fold1[0][i]))
    var full = _scaled_linear(x, y, String("LinearRegression"), 0.0)
    var final_alone = pb_new0(String("LinearRegression"))
    var want_stack = List[Float64]()
    try:
        pb_fit(final_alone, meta, _ROWS, 1, y)
        want_stack = f64s(pb_call(final_alone, String("predict"), _rounded(full), _ROWS, 1)[0])
    finally:
        pb_free(final_alone)
    var lin = pb_new0(String("LinearRegression"))
    var pipe = 0
    var stack = 0
    var bag = 0
    var unit = 0
    var ok = False
    try:
        pipe = _scaler_pipe(lin)
        # cross_val_score through its schema function (the C library's function call)
        var fkw = Kw()
        fkw.put_estimator(String("estimator"), pipe)
        fkw.put_int(String("cv"), 2)
        var block = Block()
        block.f32(x, [_ROWS, _COLS])
        block.f32(y, [_ROWS])
        var scores = pb_field(fn_call(String("model_selection.cross_val_score"), fkw, [String("X"), String("y")], block),
                              String("scores"))
        ok = len(scores) == 2 and scores[0] == fold0[1] and scores[1] == fold1[1]
        var skw = Kw()
        var members: List[Int] = [pipe]
        skw.put_estimators(String("estimators"), [String("p")], members)
        skw.put_estimator(String("final_estimator"), lin)
        skw.put_int(String("cv"), 2)
        stack = pb_new(String("StackingRegressor"), skw)
        pb_fit(stack, x, _ROWS, _COLS, y)
        ok = ok and _same(f64s(pb_call(stack, String("predict"), x, _ROWS, _COLS)[0]), want_stack)
        var bkw = Kw()
        bkw.put_estimator(String("estimator"), pipe)
        bkw.put_int(String("n_estimators"), 1)
        bkw.put_bool(String("bootstrap"), False)
        bkw.put_int(String("random_state"), 0)
        bag = pb_new(String("BaggingRegressor"), bkw)
        pb_fit(bag, x, _ROWS, _COLS, y)
        var units = pb_field(pb_result(bag, String("estimators_")), String("estimators_"))
        if len(units) == 1:
            unit = Int(units[0])
            ok = ok and member_state_find(unit)[].record.name == "Pipeline"
            ok = ok and _same(f64s(pb_call(bag, String("predict"), x, _ROWS, _COLS)[0]),
                              f64s(pb_call(unit, String("predict"), x, _ROWS, _COLS)[0]))
        else:
            ok = False
    finally:
        if unit != 0:
            pb_free(unit)
        if bag != 0:
            pb_free(bag)
        if stack != 0:
            pb_free(stack)
        if pipe != 0:
            pb_free(pipe)
        pb_free(lin)
    return ok


def _groups() -> List[Float32]:
    var y = List[Float32](capacity=_ROWS)
    for r in range(_ROWS):  # small-loop(the rows' groups)
        y.append(Float32(r // 6))
    return y^


def _case_numbers_step() raises -> Bool:
    """Pipeline([("sel", SelectKBest(k=2)), ("clf", LogisticRegression())]) fitted on the labels 0.0 / 1.0: SelectKBest
    reads y as numbers (scikit-learn hands every step y as given), so by hand: SelectKBest(k=2) fitted alone on X and the
    labels as float32 targets, its transform rounded to float32, LogisticRegression fitted on that and the labels;
    predict_proba equals it bit for bit."""
    var x = _x()
    var y = _groups()
    var skw = Kw()
    skw.put_int(String("k"), 2)
    var sel_alone = pb_new(String("SelectKBest"), skw)
    var lr_alone = pb_new0(String("LogisticRegression"))
    var expected = List[Float64]()
    try:
        pb_fit(sel_alone, x, _ROWS, _COLS, y)
        var xt = _rounded(f64s(pb_call(sel_alone, String("transform"), x, _ROWS, _COLS)[0]))
        pb_fit_labels(lr_alone, xt, _ROWS, 2, y, 1)
        expected = f64s(pb_call(lr_alone, String("predict_proba"), xt, _ROWS, 2)[0])
    finally:
        pb_free(lr_alone)
        pb_free(sel_alone)
    var sel = pb_new(String("SelectKBest"), skw)
    var lr = pb_new0(String("LogisticRegression"))
    var pipe = 0
    var ok = False
    try:
        var kw = Kw()
        var handles: List[Int] = [sel, lr]
        kw.put_estimators(String("steps"), [String("sel"), String("clf")], handles)
        pipe = pb_new(String("Pipeline"), kw)
        pb_fit_labels(pipe, x, _ROWS, _COLS, y, 1)
        ok = _same(f64s(pb_call(pipe, String("predict_proba"), x, _ROWS, _COLS)[0]), expected)
    finally:
        if pipe != 0:
            pb_free(pipe)
        pb_free(lr)
        pb_free(sel)
    return ok


def _case_check_inverse() raises -> Bool:
    """TransformedTargetRegressor(LinearRegression(), transformer=KBinsDiscretizer(n_bins=2, encode='ordinal')): its
    inverse_transform gives the bin centres, not the targets, so the fit leaves scikit-learn's check_inverse warning
    (notice code 27, MEMBER_NOTICE_TTR_INVERSE); with check_inverse=False it leaves none."""
    var x = _x()
    var y = _plane(x)
    var ok = True
    for flag in range(2):  # small-loop(check_inverse True, then False)
        var reg = pb_new0(String("LinearRegression"))
        var bkw = Kw()
        bkw.put_int(String("n_bins"), 2)
        bkw.put_text(String("encode"), String("ordinal"))
        var bins = pb_new(String("KBinsDiscretizer"), bkw)
        var ttr = 0
        try:
            var kw = Kw()
            kw.put_estimator(String("regressor"), reg)
            kw.put_estimator(String("transformer"), bins)
            kw.put_bool(String("check_inverse"), flag == 0)
            ttr = pb_new(String("TransformedTargetRegressor"), kw)
            pb_fit(ttr, x, _ROWS, _COLS, y)
            var owners = List[Int]()
            var words = List[List[Float64]]()
            meta_state_notices_read(member_state_find(ttr)[].state, owners, words)
            var warned = False
            for i in range(len(words)):  # small-loop(the fit's notice lists)
                var t = 0
                while t + 3 <= len(words[i]):  # small-loop(one list's triples)
                    warned = warned or Int(words[i][t]) == MEMBER_NOTICE_TTR_INVERSE
                    t += 3
            ok = ok and (warned == (flag == 0))
        finally:
            if ttr != 0:
                pb_free(ttr)
            pb_free(bins)
            pb_free(reg)
    return ok


def _scaled_linear(x: List[Float32], y: List[Float32], name: String, alpha: Float64) raises -> List[Float64]:
    """By hand: StandardScaler fitted alone, its transform rounded to float32, then `name` (Ridge with `alpha`, or
    LinearRegression) fitted on it and y; its predict."""
    var xt = _transformed(String("StandardScaler"), x)
    var kw = Kw()
    if alpha > 0.0:
        kw.put_float(String("alpha"), alpha)
    var est = pb_new(name, kw)
    var out = List[Float64]()
    try:
        pb_fit(est, xt, _ROWS, _COLS, y)
        out = f64s(pb_call(est, String("predict"), xt, _ROWS, _COLS)[0])
    finally:
        pb_free(est)
    return out^


def _scaler_pipe(final: Int) raises -> Int:
    """Pipeline([("scaler", StandardScaler()), ("final", <final>)]) (the step handles cloned at construction)."""
    var scaler = pb_new0(String("StandardScaler"))
    var pipe = 0
    try:
        var kw = Kw()
        var handles: List[Int] = [scaler, final]
        kw.put_estimators(String("steps"), [String("scaler"), String("final")], handles)
        pipe = pb_new(String("Pipeline"), kw)
    finally:
        pb_free(scaler)
    return pipe


def _case_nested() raises -> Bool:
    """A search inside a Pipeline: Pipeline([StandardScaler, GridSearchCV(Ridge(), {"alpha": [0.5]}, cv=2)]).predict
    equals StandardScaler then Ridge(alpha=0.5) by hand (the search's one candidate refitted on every row); a Pipeline
    inside VotingRegressor([("p", Pipeline([StandardScaler, LinearRegression]))]) predicts as the steps by hand (the mean
    of one member is that member)."""
    var x = _x()
    var y = _plane(x)
    var want_ridge = _scaled_linear(x, y, String("Ridge"), 0.5)
    var want_lin = _scaled_linear(x, y, String("LinearRegression"), 0.0)
    var ridge = pb_new0(String("Ridge"))
    var gs = 0
    var pipe = 0
    var lin = pb_new0(String("LinearRegression"))
    var inner = 0
    var vote = 0
    var ok = False
    try:
        var gkw = Kw()
        gkw.put_estimator(String("estimator"), ridge)
        gkw.put_int(String("cv"), 2)
        gs = pb_new(String("GridSearchCV"), gkw)
        var alphas: List[Float64] = [0.5]
        pb_grid(gs, 0, String("alpha"), _floats(alphas))
        pipe = _scaler_pipe(gs)
        pb_fit(pipe, x, _ROWS, _COLS, y)
        ok = _same(f64s(pb_call(pipe, String("predict"), x, _ROWS, _COLS)[0]), want_ridge)
        inner = _scaler_pipe(lin)
        var vkw = Kw()
        var members: List[Int] = [inner]
        vkw.put_estimators(String("estimators"), [String("p")], members)
        vote = pb_new(String("VotingRegressor"), vkw)
        pb_fit(vote, x, _ROWS, _COLS, y)
        ok = ok and _same(f64s(pb_call(vote, String("predict"), x, _ROWS, _COLS)[0]), want_lin)
    finally:
        if vote != 0:
            pb_free(vote)
        if inner != 0:
            pb_free(inner)
        if pipe != 0:
            pb_free(pipe)
        if gs != 0:
            pb_free(gs)
        pb_free(lin)
        pb_free(ridge)
    return ok


def _round_trips(handle: Int, method: String, x: List[Float32], y: List[Float32]) raises -> Bool:
    """The fitted state `handle`'s answer to `method` on x, equal bit for bit from: its model file loaded back
    (save / load), its state blob loaded back (pickle), and its clone fitted on the same data."""
    var want = f64s(pb_call(handle, method, x, _ROWS, _COLS)[0])
    var ok = len(want) > 0
    var loaded = pb_load(pb_save(handle))
    try:
        ok = ok and _same(f64s(pb_call(loaded, method, x, _ROWS, _COLS)[0]), want)
    finally:
        pb_free(loaded)
    var unpickled = pb_state_load(pb_state_save(handle))
    try:
        ok = ok and _same(f64s(pb_call(unpickled, method, x, _ROWS, _COLS)[0]), want)
    finally:
        pb_free(unpickled)
    var cloned = pb_clone(handle)
    try:
        pb_fit(cloned, x, _ROWS, _COLS, y)
        ok = ok and _same(f64s(pb_call(cloned, method, x, _ROWS, _COLS)[0]), want)
    finally:
        pb_free(cloned)
    return ok


def _case_round_trips() raises -> Bool:
    """Save / load, pickle and clone of each composition class answer as the fitted state does, bit for bit: Pipeline
    (predict), FeatureUnion (transform), TransformedTargetRegressor (predict), HalvingGridSearchCV (predict)."""
    var x = _x()
    var y = _plane(x)
    var lin = pb_new0(String("LinearRegression"))
    var std = pb_new0(String("StandardScaler"))
    var mm = pb_new0(String("MinMaxScaler"))
    var ridge = pb_new0(String("Ridge"))
    var pipe = 0
    var union = 0
    var ttr = 0
    var hs = 0
    var ok = False
    try:
        pipe = _scaler_pipe(lin)
        pb_fit(pipe, x, _ROWS, _COLS, y)
        ok = _round_trips(pipe, String("predict"), x, y)
        var ukw = Kw()
        var uhandles: List[Int] = [std, mm]
        ukw.put_estimators(String("transformer_list"), [String("std"), String("mm")], uhandles)
        union = pb_new(String("FeatureUnion"), ukw)
        pb_fit(union, x, _ROWS, _COLS, List[Float32]())
        ok = ok and _round_trips(union, String("transform"), x, List[Float32]())
        var tkw = Kw()
        tkw.put_estimator(String("regressor"), lin)
        tkw.put_estimator(String("transformer"), std)
        ttr = pb_new(String("TransformedTargetRegressor"), tkw)
        pb_fit(ttr, x, _ROWS, _COLS, y)
        ok = ok and _round_trips(ttr, String("predict"), x, y)
        var hkw = Kw()
        hkw.put_estimator(String("estimator"), ridge)
        hkw.put_int(String("factor"), 2)
        hkw.put_int(String("cv"), 2)
        hs = pb_new(String("HalvingGridSearchCV"), hkw)
        var alphas: List[Float64] = [0.1, 1.0, 10.0, 100.0]
        pb_grid(hs, 0, String("alpha"), _floats(alphas))
        pb_fit(hs, x, _ROWS, _COLS, y)
        ok = ok and _round_trips(hs, String("predict"), x, y)
    finally:
        if hs != 0:
            pb_free(hs)
        if ttr != 0:
            pb_free(ttr)
        if union != 0:
            pb_free(union)
        if pipe != 0:
            pb_free(pipe)
        pb_free(ridge)
        pb_free(mm)
        pb_free(std)
        pb_free(lin)
    return ok


def _case_audit_refusals() raises -> Bool:
    """Case 12 (lane w33-compose-audit), each expected value worked by hand:
    (a) ColumnTransformer([("a", StandardScaler(), []), ("b", "passthrough", [0, 1, 2])]): entry 0 selects no column.
        Lane w35-core (was refused "selects no column"; before that StandardScaler was fitted on EVERY column, the
        member set reading column count 0 as all): scikit-learn leaves entry "a" unfitted and gives it no output
        column, so transform(X) is entry "b" alone, X itself: 12 x 3, every word X's (bit for bit, float32 widened);
        get_feature_names_out is ['b__x0', 'b__x1', 'b__x2'] (verbose prefixes; "a" is skipped); the state blob of the
        fitted ColumnTransformer (its unfitted entry saved as a nested member with no state) loads back to the same
        transform word for word.
    (b) FeatureUnion([("a", StandardScaler()), ("b", MinMaxScaler())], verbose_feature_names_out=False): both name
        x0 x1 x2, each twice; Counter.most_common(6) keeps the three (count 2), sorted: "Output feature names:
        ['x0', 'x1', 'x2'] are not unique."
    (c) HalvingGridSearchCV(Ridge(), 4 alphas, factor=0.5, cv=2) on 12 rows: n_required = 1 + floor(log(4, 0.5)) =
        1 + (-2) = -1; min_resources_ 'exhaust' = max(2 * 2, 12 // 0.5 ** -2) = max(4, 3.0) = 4; n_possible = 1 +
        floor(log(12 // 4, 0.5)) = 1 + floor(log(3, 0.5)) = 1 + (-2) = -1; n_iterations_ = min(-1, -1) = -1: refused
        at admission ("makes no iteration (n_iterations_=-1")."""
    var x = _x()
    var y = _plane(x)
    var std = pb_new0(String("StandardScaler"))
    var mm = pb_new0(String("MinMaxScaler"))
    var ridge = pb_new0(String("Ridge"))
    var ct = 0
    var union = 0
    var hs = 0
    var ok = False
    try:
        var words: List[Int64] = [Int64(std), Int64(SCHEMA_HANDLE_PASSTHROUGH)]
        var listed = SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, words^, [String("a"), String("b")])
        var std_entry = member_state_find(std)
        listed.nested.append(member_host_nested(std_entry[].plan, std_entry[].state, std_entry[].record, std))
        listed.nested.append(SchemaNested())
        listed.numbers = [1.0, 0.0, 1.0, 3.0, 0.0, 1.0, 2.0]  # a: indices, none; b: indices 0, 1, 2
        var ckw = Kw()
        ckw.keys.append(String("transformers"))
        ckw.values.append(listed^)
        ct = pb_new(String("ColumnTransformer"), ckw)
        pb_fit(ct, x, _ROWS, _COLS, List[Float32]())
        var out = f64s(pb_call(ct, String("transform"), x, _ROWS, _COLS)[0])
        ok = len(out) == _ROWS * _COLS
        for i in range(min(len(out), _ROWS * _COLS)):  # small-loop(oracle: X itself, 12 x 3)
            ok = ok and out[i] == Float64(x[i])
        var ct_names = _names(ct)
        ok = (ok and len(ct_names) == 3 and ct_names[0] == "b__x0" and ct_names[1] == "b__x1"
              and ct_names[2] == "b__x2")
        var loaded = pb_state_load(pb_state_save(ct))
        try:
            ok = ok and _same(out, f64s(pb_call(loaded, String("transform"), x, _ROWS, _COLS)[0]))
        finally:
            pb_free(loaded)
        var ukw = Kw()
        var handles: List[Int] = [std, mm]
        ukw.put_estimators(String("transformer_list"), [String("a"), String("b")], handles)
        ukw.put_bool(String("verbose_feature_names_out"), False)
        union = pb_new(String("FeatureUnion"), ukw)
        pb_fit(union, x, _ROWS, _COLS, List[Float32]())
        var words_b = String("")
        try:
            _ = _names(union)
        except error:
            words_b = String(error)
        ok = ok and words_b.find("Output feature names: ['x0', 'x1', 'x2'] are not unique.") >= 0
        var hkw = Kw()
        hkw.put_estimator(String("estimator"), ridge)
        hkw.put_float(String("factor"), 0.5)
        hkw.put_int(String("cv"), 2)
        hs = pb_new(String("HalvingGridSearchCV"), hkw)
        var alphas: List[Float64] = [0.1, 1.0, 10.0, 100.0]
        pb_grid(hs, 0, String("alpha"), _floats(alphas))
        ok = ok and pb_fit_refusal(hs, x, _ROWS, _COLS, y).find("makes no iteration (n_iterations_=-1") >= 0
        _ = len(y)  # read by the refused fit above
    finally:
        if hs != 0:
            pb_free(hs)
        if union != 0:
            pb_free(union)
        if ct != 0:
            pb_free(ct)
        pb_free(ridge)
        pb_free(mm)
        pb_free(std)
    return ok


def _case_iterimp_nested_plan() raises -> Bool:
    """Case 13 (wave33-core-causes B): the plan of IterativeImputer(estimator=Pipeline([StandardScaler,
    LinearRegression])) taken as a nested plan (`meta_nested_of_plan`, every candidate of a GridSearchCV over an
    IterativeImputer base) is admitted (was refused "a meta member takes six parameters"); by hand: the copy owns one
    new entry, named by the plan's word 1 (II_OWNER_STORE), not the imputer state's own entry; lane w35-core (THE
    IMPUTER'S OWN ENTRY): that entry holds the Pipeline's plan, whose word 1 names a Pipeline entry of the COPY's (not
    the source's), while the source's held Pipeline word 1 is its admission's tail word II_OWNER_HEAD + 2; no foreign
    pair. IterativeImputer() over its built-in ridge: admitted, owning nothing."""
    var scale = pb_new0(String("StandardScaler"))
    var lr = pb_new0(String("LinearRegression"))
    var pipe = 0
    var imp = 0
    var plain = 0
    var ok = False
    try:
        var pkw = Kw()
        var steps: List[Int] = [scale, lr]
        pkw.put_estimators(String("steps"), [String("scale"), String("lr")], steps)
        pipe = pb_new(String("Pipeline"), pkw)
        var ikw = Kw()
        ikw.put_estimator(String("estimator"), pipe)
        imp = pb_new(String("IterativeImputer"), ikw)
        var own_plan = member_state_find(imp)[].plan.copy()
        var own_store = Int(own_plan.params[II_OWNER_STORE])
        var nested = meta_nested_of_plan(own_plan.copy())
        var made = Int(nested.plan.params[II_OWNER_STORE])
        var foreign = 1
        var source_held = meta_plan_wrapped(own_store, foreign)
        var copy_held = meta_plan_wrapped(made, foreign)
        ok = (own_store != 0 and len(nested.owned) == 1 and nested.owned[0] == made and made != own_store
              and foreign == 0 and Int(source_held.params[1]) == Int(own_plan.params[II_OWNER_HEAD + 2])
              and Int(copy_held.params[1]) != 0 and Int(copy_held.params[1]) != Int(source_held.params[1]))
        meta_nested_release(nested)
        plain = pb_new0(String("IterativeImputer"))
        var leaf = meta_nested_of_plan(member_state_find(plain)[].plan.copy())
        ok = ok and len(leaf.owned) == 0 and Int(leaf.plan.params[II_OWNER_STORE]) == 0
        meta_nested_release(leaf)
    finally:
        if plain != 0:
            pb_free(plain)
        if imp != 0:
            pb_free(imp)
        if pipe != 0:
            pb_free(pipe)
        pb_free(lr)
        pb_free(scale)
    return ok


comptime _COLS4 = 4


def _x4() -> List[Float32]:
    """_x()'s three columns and a fourth, (r % 4) - 1.5 (exact float32 values): the remainder's column of case 14."""
    var x = _x()
    var out = List[Float32](capacity=_ROWS * _COLS4)
    for r in range(_ROWS):  # small-loop(the rows)
        for j in range(_COLS):  # small-loop(three columns)
            out.append(x[r * _COLS + j])
        out.append(Float32(Float64(r % 4) - 1.5))
    return out^


def _column_of(x: List[Float32], cols: Int, j: Int) -> List[Float32]:
    """Column j of a row-major rows x cols matrix as a rows x 1 matrix."""
    var out = List[Float32](capacity=_ROWS)
    for r in range(_ROWS):  # small-loop(the rows)
        out.append(x[r * cols + j])
    return out^


def _alone_column(name: String, x: List[Float32], j: Int) raises -> List[Float64]:
    """Transformer `name` fitted alone on column j of the 4-column X, its transform of that column (by hand)."""
    var col = _column_of(x, _COLS4, j)
    var est = pb_new0(name)
    var out = List[Float64]()
    try:
        pb_fit(est, col, _ROWS, 1, List[Float32]())
        out = f64s(pb_call(est, String("transform"), col, _ROWS, 1)[0])
    finally:
        pb_free(est)
    return out^


def _entries(handles: List[Int], names: List[String]) raises -> SchemaValue:
    """The transformers value of three entries over columns [0], [1], [2] (one index run each, as an adapter sends
    them after `meta_columns_value`), the entries named `names` (none: make_column_transformer's unnamed entries)."""
    var words = List[Int64](capacity=len(handles))
    for i in range(len(handles)):  # small-loop(the entries)
        words.append(Int64(handles[i]))
    var listed = SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, words^, names.copy())
    for i in range(len(handles)):  # small-loop(the entries)
        var entry = member_state_find(handles[i])
        listed.nested.append(member_host_nested(entry[].plan, entry[].state, entry[].record, handles[i]))
    listed.numbers = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0]
    return listed^


def _case_make_column_transformer() raises -> Bool:
    """make_column_transformer((StandardScaler(), [0]), (StandardScaler(), [1]), (MinMaxScaler(), [2]),
    remainder='passthrough') on a 4-column X (lane w520-s5; the naming and conversion no verify lane runs). By hand,
    scikit-learn's `_name_estimators`: each entry its class name in lower case, a name held twice numbered in entry
    order, so 'standardscaler-1', 'standardscaler-2', 'minmaxscaler'; each entry keeps its own columns (the runs [1, 1,
    0], [1, 1, 1], [1, 1, 2]); transform is StandardScaler fitted alone on column 0, StandardScaler alone on column 1,
    MinMaxScaler alone on column 2, then column 3 as it is (the remainder); get_feature_names_out is
    standardscaler-1__x0, standardscaler-2__x1, minmaxscaler__x2, remainder__x3; and the same ColumnTransformer built
    with those names explicitly transforms to the same words."""
    var x = _x4()
    var c0 = _alone_column(String("StandardScaler"), x, 0)
    var c1 = _alone_column(String("StandardScaler"), x, 1)
    var c2 = _alone_column(String("MinMaxScaler"), x, 2)
    var expected = List[Float64](capacity=_ROWS * _COLS4)
    for r in range(_ROWS):  # small-loop(the rows: three entries, then the remainder's column)
        expected.append(c0[r])
        expected.append(c1[r])
        expected.append(c2[r])
        expected.append(Float64(x[r * _COLS4 + 3]))
    var s1 = pb_new0(String("StandardScaler"))
    var s2 = pb_new0(String("StandardScaler"))
    var mm = pb_new0(String("MinMaxScaler"))
    var made = 0
    var ct = 0
    var ok = False
    try:
        var handles: List[Int] = [s1, s2, mm]
        var kw = Kw()
        kw.keys.append(String("transformers"))
        kw.values.append(_entries(handles, List[String]()))
        kw.put_text(String("remainder"), String("passthrough"))
        made = pb_new(String("make_column_transformer"), kw)
        var given = pb_param(made, String("transformers"))
        var want: List[String] = [String("standardscaler-1"), String("standardscaler-2"), String("minmaxscaler")]
        ok = _same_texts(given.keys, want)
        var runs: List[Float64] = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0]
        ok = ok and _same(given.numbers, runs)
        pb_fit(made, x, _ROWS, _COLS4, List[Float32]())
        var got = f64s(pb_call(made, String("transform"), x, _ROWS, _COLS4)[0])
        ok = ok and _same(got, expected)
        var want_names: List[String] = [String("standardscaler-1__x0"), String("standardscaler-2__x1"),
                                        String("minmaxscaler__x2"), String("remainder__x3")]
        ok = ok and _same_texts(_names(made), want_names)
        # output_indices_ (lane w520-s5): each entry's [start, stop) in the output, the remainder last, by hand
        var bounds = pb_result(made, String("output_indices_"))
        var b0: List[Float64] = [0.0, 1.0]
        var b1: List[Float64] = [1.0, 2.0]
        var b2: List[Float64] = [2.0, 3.0]
        var b3: List[Float64] = [3.0, 4.0]
        ok = ok and _same(pb_field(bounds, String("standardscaler-1")), b0)
        ok = ok and _same(pb_field(bounds, String("standardscaler-2")), b1)
        ok = ok and _same(pb_field(bounds, String("minmaxscaler")), b2)
        ok = ok and _same(pb_field(bounds, String("remainder")), b3)
        var ckw = Kw()
        ckw.keys.append(String("transformers"))
        ckw.values.append(_entries(handles, want))
        ckw.put_text(String("remainder"), String("passthrough"))
        ct = pb_new(String("ColumnTransformer"), ckw)
        pb_fit(ct, x, _ROWS, _COLS4, List[Float32]())
        ok = ok and _same(f64s(pb_call(ct, String("transform"), x, _ROWS, _COLS4)[0]), got)
    finally:
        if ct != 0:
            pb_free(ct)
        if made != 0:
            pb_free(made)
        pb_free(mm)
        pb_free(s2)
        pb_free(s1)
    return ok


def _case_folds_given() raises -> Bool:
    """Case 15 (module docstring): a RegressorChain's folds given after its construction."""
    var x: List[Float32] = [0.0, 0.0, 1.0, 1.0]
    var y: List[Float32] = [0.0, 1.0, 0.0, 1.0, 4.0, 9.0, 4.0, 9.0]
    var first: List[Int64] = [0, 1]
    var second: List[Int64] = [2, 3]
    var one = Kw()
    one.put_int(String("n_neighbors"), 1)
    var base = pb_new(String("KNeighborsRegressor"), one)
    var chain = 0
    var ok = False
    try:
        var kw = Kw()
        kw.put_estimator(String("estimator"), base)
        chain = pb_new(String("RegressorChain"), kw)
        var held = member_state_find(chain)
        member_host_folds(held[].record, 0, Int(second.unsafe_ptr()), 2, Int(first.unsafe_ptr()), 2)
        member_host_folds(held[].record, 1, Int(first.unsafe_ptr()), 2, Int(second.unsafe_ptr()), 2)
        pb_fit_y2(chain, x, 4, 1, y, 2)
        var asked: List[Float32] = [0.0, 1.0]
        ok = _same(f64s(pb_call(chain, String("predict"), asked, 2, 1)[0]), [0.0, 9.0, 4.0, 1.0])
    finally:
        if chain != 0:
            pb_free(chain)
        pb_free(base)
    _ = len(first)  # copied into the record through their addresses above
    _ = len(second)
    return ok


def _case_multi_ridge() raises -> Bool:
    """Case 16 (module docstring): MultiOutputRegressor over a plain Ridge, on this build's own route."""
    var x: List[Float32] = [-1.0, 1.0, -1.0, 1.0]
    var y: List[Float32] = [0.0, 3.0, 6.0, -3.0, 0.0, 3.0, 6.0, -3.0]
    var two = Kw()
    two.put_float(String("alpha"), 2.0)
    var base = pb_new(String("Ridge"), two)
    var multi = 0
    var ok = True
    try:
        var kw = Kw()
        kw.put_estimator(String("estimator"), base)
        multi = pb_new(String("MultiOutputRegressor"), kw)
        pb_fit_y2(multi, x, 4, 1, y, 2)
        var asked: List[Float32] = [0.0, 1.0, 2.0]
        var got = f64s(pb_call(multi, String("predict"), asked, 3, 1)[0])
        var want: List[Float64] = [3.0, 0.0, 5.0, -2.0, 7.0, -4.0]
        ok = len(got) == len(want)
        for i in range(len(want) if ok else 0):  # small-loop(the six answers)
            ok = ok and abs(got[i] - want[i]) < 1e-4
    finally:
        if multi != 0:
            pb_free(multi)
        pb_free(base)
    return ok


def test_compose_cases() raises:
    comptime cases = 17
    var failed = List[UInt8](length=cases, fill=UInt8(0))
    var failed_at = Int(failed.unsafe_ptr())
    # w51-native (job 0105: case 4 failed "verdict 2" with its cause swallowed): a raising case keeps its error's
    # words, and each verdict below carries them
    var messages = List[String](length=cases, fill=String(""))
    var mp = messages.unsafe_ptr()

    def one_case(c: Int) {imm failed_at, imm mp}:
        var verdict = UInt8(0)
        try:
            var ok = False
            if c == 0:
                ok = _case_halving_param()
            elif c == 1:
                ok = _case_halving_samples()
            elif c == 2:
                ok = _case_halving_refusals()
            elif c == 3:
                ok = _case_makers()
            elif c == 4:
                ok = _case_names()
            elif c == 5:
                ok = _case_columns_by_name()
            elif c == 6:
                ok = _case_numbers_step()
            elif c == 7:
                ok = _case_check_inverse()
            elif c == 8:
                ok = _case_nested()
            elif c == 9:
                ok = _case_round_trips()
            elif c == 10:
                ok = _case_nested_by_name()
            elif c == 11:
                ok = _case_carriers()
            elif c == 12:
                ok = _case_audit_refusals()
            elif c == 13:
                ok = _case_iterimp_nested_plan()
            elif c == 15:
                ok = _case_folds_given()
            elif c == 16:
                ok = _case_multi_ridge()
            else:
                ok = _case_make_column_transformer()
            if not ok:
                verdict = UInt8(1)
        except problem:
            verdict = UInt8(2)
            mp[unsafe_offset=c] = String(problem)
        MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)[c] = verdict

    host_parallelize(one_case, cases)
    # lane w63-compose-ct (box jobs cpc1-0003 .. 0006: one require per case in order, so each run showed only the
    # first failing case and hid the rest): every failing case is collected and named in ONE error, each by its index,
    # its label and its verdict (with a raised case's words)
    var labels: List[String] = [
        String("HalvingGridSearchCV over a parameter resource equals GridSearchCV per iteration with the best half "
               + "kept by hand"),
        String("HalvingGridSearchCV over n_samples: scikit-learn's schedule and cv_results_ iter / n_resources"),
        String("the halving refusals in scikit-learn's words"),
        String("make_pipeline / make_union name their entries as scikit-learn does and answer as the steps by hand"),
        String("get_feature_names_out of Pipeline / FeatureUnion / ColumnTransformer as scikit-learn names them"),
        String("ColumnTransformer given as (name, transformer, columns) entries with columns by name equals the "
               + "entries by hand"),
        String("a classifier Pipeline's step that reads y as numbers gets the labels' values"),
        String("TransformedTargetRegressor's check_inverse warning"),
        String("a search inside a Pipeline and a Pipeline inside VotingRegressor answer as the steps by hand"),
        String("save / load, pickle and clone of Pipeline, FeatureUnion, TransformedTargetRegressor and "
               + "HalvingGridSearchCV answer as the fitted state"),
        String("a ColumnTransformer by name nested in a Pipeline that also nests a search answers as the steps by hand"),
        String("a Pipeline inside cross_val_score, StackingRegressor and BaggingRegressor answers as by hand"),
        String("an empty ColumnTransformer selection is left unfitted with no column (transform, names, state blob by "
               + "hand), repeated names without prefixes and a halving schedule with no iteration are refused with "
               + "their causes"),
        String("an IterativeImputer plan over a Pipeline is taken as a nested plan with its own copy of the Pipeline's "
               + "entry"),
        String("make_column_transformer names its entries as scikit-learn does (class name in lower case, -1 / -2 for "
               + "a shared name), keeps each entry's columns, names its outputs with the remainder last and transforms "
               + "as the entries by hand and as the same ColumnTransformer named explicitly"),
        String("the folds given to a RegressorChain after its construction are its cv"),
        String("MultiOutputRegressor over a plain Ridge fits each output on its own"),
    ]
    var failures = String("")
    var failing = 0
    for c in range(cases):  # small-loop(the cases' verdicts, with a raised case's words)
        if failed[c] == UInt8(0):
            continue
        var said = String(Int(failed[c])) + (": " + messages[c] if messages[c].byte_length() > 0 else String(""))
        if failing > 0:
            failures += "; "
        failures += "case " + String(c) + ": " + labels[c] + " (verdict " + said + ")"
        failing += 1
    require(failing == 0, String(failing) + " of " + String(cases) + " cases failed: " + failures)
    _ = len(failed)
    _ = len(messages)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
