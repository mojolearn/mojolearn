# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GradientBoosting's constructor refusals that no current check holds (lane checks-a, 2026-12-09; suite module, no
`main`: checks/native_tests/parity_a_gbdt_check.mojo runs it). From the old package's tests at e8b04101e1^:
bindings/mojolearn/tests/test_min_split_gain.py (`test_bad_gain_rejected`, `test_symmetric_gain_rejected`,
`test_finite_nonnegative_gain_accepted`), test_min_child_weight.py (`test_invalid_child_hessian_rejected`,
`test_symmetric_policy_refuses_enabled_guard`, `test_first_order_weights_are_not_exposed_as_hessians`,
`test_unaudited_objective_curvature_refused`, `test_supported_curvature_profiles`), test_gbdt_feature_fraction.py
(`test_invalid_fraction_refused`, `test_enabled_fraction_refuses_categorical_paths`,
`test_default_does_not_disable_existing_categorical_options`) and test_gbdt_catboost_defaults.py
(`test_default_bayesian_refuses_subsample_in_catboost_words`).

The entry is gbdt/gbdt_schema.mojo `gbdt_store`, THE constructor check (rules R1-R36) the C interface runs for
GradientBoosting and its adapters, over the learner's values in schema order (`_learner_defaults`, the old
`GradientBoosting.__init__` defaults: loss RMSE, grow_policy None = SymmetricTree, score None). Each case changes the
defaults in one or two places; the expected words are the old tests' (the refusal's name and reason; the class word
is the adapter's mapping, not checked here: plan 6b lists the core texts that lost "ValueError:").

    0      the defaults are admitted (the control)
    1-3    min_split_gain -1, inf, NaN: "min_split_gain must be finite and nonnegative or None"
    4      min_split_gain 0.5 under the default SymmetricTree: "only supported for Depthwise and Lossguide"
    5      min_split_gain 0.5 under Depthwise: admitted
    6-9    min_child_weight -1, inf, NaN, 1e39 (above Float32.MAX_FINITE): "min_child_weight must be finite
           nonnegative and <= Float32.MAX_FINITE or None"
    10     min_child_weight 1 under SymmetricTree: "requires Depthwise or Lossguide"
    11     min_child_weight 1 under Depthwise with the default score (Cosine): admitted (a bound on the summed weight)
    12     min_child_weight 1 under Depthwise, NewtonL2, loss MAE: "supports RMSE, Logloss, CrossEntropy, lambdarank
           and rank_xendcg"
    13, 14 min_child_weight 1 under Depthwise / NewtonL2 / RMSE and Lossguide / NewtonCosine / Logloss: admitted
    15-18  feature_fraction 0, -0.5, 1.5, NaN: "feature_fraction must be finite and in (0, 1]"
    19     feature_fraction 0.5 with cat_features [0]: "NotImplementedError: mojolearn: feature_fraction < 1 requires
           numeric features"
    20     the default feature_fraction 1.0 with cat_features [0]: admitted
    21     subsample 0.5 under the default (Bayesian, defaulted): "the default bootstrap_type='Bayesian'" ... "does not
           support subsample" (CatBoost's words, bootstrap_options.h:18)
    22-26  class_weights under Logloss: [] "class_weights is empty", [1, -1] and [1, inf] "must have finite nonnegative
           entries", [1, 2] admitted; [1, 1] under RMSE "not accepted with loss_function='RMSE'" (test_gbdt_input_safety.py
           `test_nonfinite_class_weights_refused`)
    27     loss MultiClassOneVsAll under Depthwise: refused naming the loss and the scheme (test_multiclass_ova_surface.py
           `test_ova_remains_symmetric_only`)
    28-30  max_ctr_complexity 0 refused (">= 1 or None"); 2 with no cat_features refused (read only by the categorical
           path); 2 with cat_features under Depthwise refused (requires SymmetricTree)
    31, 32 fold_len_multiplier 3 under boosting_type='Plain' refused (read only by Ordered boosting); 1 refused
           ("should be greater than 1")
    33     permutation_count 2 with no cat_features under Plain refused (read only by the categorical path)

Every case builds its own values: independent units across the host cores (`check_cases`).
"""
from std.math import inf, nan
from checks.native_tests.testsuite_cases import check_cases, require
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_NONE,
    SCHEMA_INTEGERS_BOOLS,
)
# audit w1070a: the forms of HistGradientBoosting's categorical_features
from gbdt.gbdt_sk_words import (
    GBDT_SK_CAT_NONE, GBDT_SK_CAT_INDICES, GBDT_SK_CAT_MASK, GBDT_SK_CAT_NAMES, GBDT_SK_CAT_DTYPE,
    GBDT_SK_CAT_MASK_NONE,
)
from gbdt.gbdt_schema import _sk_categorical
from gbdt.gbdt_schema import (
    gbdt_store, _learner_defaults, _LOSS, _SUBSAMPLE, _CLASS_WEIGHTS, _COMPLEXITY, _BOOSTING, _FOLD_LEN, _PERM_COUNT, _CAT, _SCORE, _GROW, _GAIN, _HESSIAN, _FRACTION,
)

comptime PARITY_GBDT_CASES = 34


def _i(x: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(x), Int64(x), String(""))


def _f(x: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, x, String(""))


def _t(s: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, s.copy())


def _first_column() -> SchemaValue:
    var v = SchemaValue(SCHEMA_VALUE_NUMBERS, 0.0, String(""))
    v.numbers.append(0.0)
    return v^


def _bad(i: Int) -> Float64:
    """-1, inf, NaN, then 1e39 (above Float32.MAX_FINITE)."""
    if i == 0:
        return -1.0
    if i == 1:
        return inf[DType.float64]()
    if i == 2:
        return nan[DType.float64]()
    return 1e39


def _bad_fraction(i: Int) -> Float64:
    if i == 0:
        return 0.0
    if i == 1:
        return -0.5
    if i == 2:
        return 1.5
    return nan[DType.float64]()


def _refusal(v: List[SchemaValue]) -> String:
    """The store's refusal, "" when it admits the values."""
    try:
        gbdt_store(v)
    except problem:
        return String(problem)
    return String("")


def store_case(unit: Int) raises:
    var v = _learner_defaults()
    var want = String("")
    if unit == 0:
        pass
    elif unit <= 3:
        v[_GAIN] = _f(_bad(unit - 1))
        want = String("min_split_gain must be finite and nonnegative or None")
    elif unit == 4:
        v[_GAIN] = _f(0.5)
        want = String("min_split_gain is only supported for Depthwise and Lossguide")
    elif unit == 5:
        v[_GAIN] = _f(0.5)
        v[_GROW] = _t("Depthwise")
    elif unit <= 9:
        v[_HESSIAN] = _f(_bad(unit - 6))
        want = String("min_child_weight must be finite nonnegative and <= Float32.MAX_FINITE or None")
    elif unit == 10:
        v[_HESSIAN] = _f(1.0)
        want = String("min_child_weight requires Depthwise or Lossguide")
    elif unit == 11:
        # (lane w520-s4a) admitted: under the first-order default score the bound reads each child's summed weight
        # (gbdt/options/child_hessian.mojo), the scikit-learn classes' min_samples_leaf
        v[_HESSIAN] = _f(1.0)
        v[_GROW] = _t("Depthwise")
    elif unit == 12:
        v[_HESSIAN] = _f(1.0)
        v[_GROW] = _t("Depthwise")
        v[_SCORE] = _t("NewtonL2")
        v[_LOSS] = _t("MAE")
        want = String("min_child_weight supports RMSE, Logloss, CrossEntropy, lambdarank and rank_xendcg")
    elif unit == 13:
        v[_HESSIAN] = _f(1.0)
        v[_GROW] = _t("Depthwise")
        v[_SCORE] = _t("NewtonL2")
    elif unit == 14:
        v[_HESSIAN] = _f(1.0)
        v[_GROW] = _t("Lossguide")
        v[_SCORE] = _t("NewtonCosine")
        v[_LOSS] = _t("Logloss")
    elif unit <= 18:
        v[_FRACTION] = _f(_bad_fraction(unit - 15))
        want = String("feature_fraction must be finite and in (0, 1]")
    elif unit == 19:
        v[_FRACTION] = _f(0.5)
        v[_CAT] = _first_column()
        want = String("NotImplementedError: mojolearn: feature_fraction < 1 requires numeric features")
    elif unit == 20:
        v[_CAT] = _first_column()
    elif unit == 21:
        v[_SUBSAMPLE] = _f(0.5)
        want = String("the default bootstrap_type='Bayesian'")
    elif unit >= 28:
        # test_gbdt_catboost_defaults.py `test_max_ctr_complexity_default_is_unset_and_explicit_values_are_checked`,
        # `test_fold_options_are_ordered_only`
        if unit == 28:
            v[_COMPLEXITY] = _i(0)
            want = String("max_ctr_complexity must be >= 1 or None, got 0")
        elif unit == 29:
            v[_COMPLEXITY] = _i(2)
            want = String("max_ctr_complexity is read only by the categorical path")
        elif unit == 30:
            v[_COMPLEXITY] = _i(2)
            v[_CAT] = _first_column()
            v[_GROW] = _t("Depthwise")
            want = String("max_ctr_complexity above 1 requires grow_policy='SymmetricTree'")
        elif unit == 31:
            v[_BOOSTING] = _t("Plain")
            v[_FOLD_LEN] = _f(3.0)
            want = String("fold_len_multiplier and fold_permutation_block are read only by Ordered boosting")
        elif unit == 32:
            v[_FOLD_LEN] = _f(1.0)
            want = String("fold len multiplier should be greater than 1")
        else:
            v[_BOOSTING] = _t("Plain")
            v[_PERM_COUNT] = _i(2)
            want = String("permutation_count is read only by the categorical")
    elif unit == 27:
        # MultiClassOneVsAll stays symmetric-only (test_multiclass_ova_surface.py `test_ova_remains_symmetric_only`)
        v[_LOSS] = _t("MultiClassOneVsAll")
        v[_GROW] = _t("Depthwise")
        want = String("Loss=MultiClassOneVsAll;OptimizationScheme=Depthwise")
    elif unit >= 22:
        # class_weights under Logloss (RMSE has no classes): [] refused empty, [1, -1] and [1, inf] refused,
        # [1, 2] admitted; [1, 1] under RMSE refused
        v[_LOSS] = _t("Logloss")
        var weights = SchemaValue(SCHEMA_VALUE_NUMBERS, 0.0, String(""))
        if unit == 22:
            want = String("class_weights is empty; pass None for none")
        elif unit == 23:
            weights.numbers.append(1.0)
            weights.numbers.append(-1.0)
            want = String("class_weights must have finite nonnegative entries")
        elif unit == 24:
            weights.numbers.append(1.0)
            weights.numbers.append(inf[DType.float64]())
            want = String("class_weights must have finite nonnegative entries")
        elif unit == 25:
            weights.numbers.append(1.0)
            weights.numbers.append(2.0)
        else:
            v[_LOSS] = _t("RMSE")
            weights.numbers.append(1.0)
            weights.numbers.append(1.0)
            want = String("class_weights is not accepted with loss_function='RMSE'")
        v[_CLASS_WEIGHTS] = weights^
    var said = _refusal(v)
    if want.byte_length() == 0:
        require(said.byte_length() == 0, "case " + String(unit) + ": admitted values were refused: " + said)
    else:
        require(want in said, "case " + String(unit) + ": expected the words '" + want + "', got '" + said + "'")
        if unit == 21:
            require("does not support subsample" in said, "case 21: the refusal does not name subsample: " + said)


def check_gbdt_store_refusals() raises:
    check_cases("parity_a_gbdt store", PARITY_GBDT_CASES, store_case)


def _indices(items: List[Int], bools: Bool) -> SchemaValue:
    """An INTEGERS value as the C boundary decodes one (core/member_schema_types.mojo: `numbers` the float64 views,
    `exact` the int64 elements), a boolean array's with `bools` (SCHEMA_INTEGERS_BOOLS)."""
    var v = SchemaValue(SCHEMA_VALUE_NUMBERS, 0.0, String(""))
    for i in range(len(items)):  # small-loop(a test value's items)
        v.numbers.append(Float64(items[i]))
        v.exact.append(Int64(items[i]))
    if bools:
        v.integer = Int64(SCHEMA_INTEGERS_BOOLS)
    return v^


def check_sk_categorical_forms() raises:
    """(audit w1070a) The form of HistGradientBoosting's categorical_features, each value by hand against
    scikit-learn 1.9.1's sklearn/utils/validation.py `_check_categorical_features`: 'from_dtype' is its own form (the
    fit reads a table's categorical columns), None and an empty array are none, a boolean array is a mask (the fit
    without the parameter when no flag is set), an integer array is indices, floats that are whole are indices and
    any other float is refused by dtype, a list of str is names. No case file has a form for a boolean array, so the
    mask is judged here and its fit through the Python adapter's test (python_capi/tests/
    test_hgb_categorical_w1070a.py)."""
    require(_sk_categorical(_t("from_dtype")) == GBDT_SK_CAT_DTYPE, "'from_dtype' is its own form")
    require(_sk_categorical(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))) == GBDT_SK_CAT_NONE, "None: no feature")
    var none = List[Int]()
    require(_sk_categorical(_indices(none, False)) == GBDT_SK_CAT_NONE, "an empty array: no feature")
    var one: List[Int] = [1]
    require(_sk_categorical(_indices(one, False)) == GBDT_SK_CAT_INDICES, "[1] of integers: the column 1")
    var mask: List[Int] = [0, 1]
    require(_sk_categorical(_indices(mask, True)) == GBDT_SK_CAT_MASK, "[False, True]: a mask, never the columns 0, 1")
    var unset: List[Int] = [0, 0, 0]
    require(_sk_categorical(_indices(unset, True)) == GBDT_SK_CAT_MASK_NONE, "a mask without a set flag")
    var whole = SchemaValue(SCHEMA_VALUE_NUMBERS, 0.0, String(""))
    whole.numbers.append(2.0)
    require(_sk_categorical(whole) == GBDT_SK_CAT_INDICES, "[2.0]: a whole float is an index")
    var half = SchemaValue(SCHEMA_VALUE_NUMBERS, 0.0, String(""))
    half.numbers.append(0.5)
    require(_sk_categorical(half) < 0, "[0.5]: refused, an array of floats")
    var names = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("c"))
    names.texts.append(String("c"))
    require(_sk_categorical(names) == GBDT_SK_CAT_NAMES, "['c']: a column name")
    require(_sk_categorical(_t("auto")) < 0, "another str is refused")


def run_checks() raises:
    check_gbdt_store_refusals()
    check_sk_categorical_forms()
