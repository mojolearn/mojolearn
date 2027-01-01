# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GBDT SCHEMA'S HOOKS (lane M-GBDT, pass 3 wave 1, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 2.1 and 7.1 row
M-GBDT; docs/plans/SCHEMA_READER_SPEC.md 4.2 "the GBDT validator pass"): the cross-parameter validator of the gradient
boosting learner (`gbdt_store`, 36 rule groups), its packer (the member's NEW words, `gbdt_config_words`), the fit's
own option-table and multi-target refusals, the subclasses' checks and words (OrderedRMSE, ExperimentalTwoLevel-
FeatureFreq), GradientBoosting.from_text's construction from a saved model's fields (was HostGBDT), and the CatBoost / XGBoost / LightGBM parameter
names (the alias table). ONE BODY: everything the Python doors decide over these classes' named values is decided
here; the doors (bindings/trees_public_gbdt_fit_door.mojo `_gbdt_store` / `gbdt_config` / `_gbdt_check_constraints`,
bindings/trees_public_gbdt_door.mojo `ordered_option_values`, bindings/member_gbdt_boundary_door.mojo
`_learner_admit`, bindings/host_tree_native_door.mojo `host_tree_initialize_gbdt`, bindings/trees_gbdt_parameter_
names_unpack.mojo) switch to these functions in the Python pass (spec 7.4) and their copies are deleted then.

SOURCE OF EVERY TEXT AND ORDER: ~/mojolearn-evidence/briefs-20261205/afam1-c-gbdt-rules.md (R1-R36, S1-S4, the
tables T1-T23), each rule's door line named beside it below. The tables are bindings/mojolearn/ensemble.py:144-453
(LOSSES ... OD_TYPES); their Python reprs are printed literally (one source: the same strings the schema's own
enum texts in core/schema/gbdt.json carry).

THE HOOKS (core/member_schema_table.mojo `schema_hook` calls them as `(e, at, finals, mut words, validate)`; `validate`
False: pack only, never raise; the staged construction also packs with `validate` True and, on a refusal, packs
again with False, so the packer is total over any values):

  gbdt_learner_hook          param `reg_alpha` of GradientBoosting (stage construct: where `GradientBoosting.__init__`
                             raises) and param `loss` of the four scikit-learn classes, (Hist)GradientBoostingClassifier / Regressor (stage fit: scikit-
                             learn validates at fit). VALIDATE: R2-R36 in the door's order (R1 is the `loss` enum
                             before it); for the two scikit-learn classes first `_sk_refusals` (their parameters in
                             scikit-learn's words, or refused by name where the kernels cannot honour them). PACK: the
                             whole NEW word list [kind, the learner's config words, cat, hot, C, H] from the learner's
                             values; the two scikit-learn classes' learner is `_sk_learner` (their parameters mapped
                             onto the learner, lane w520-s4) and their words carry `_sk_words` before the feature-list
                             tail (max_features and the early stopping settings, read at the fit).
  gbdt_fit_hook              param `od_type` (stage fit) of GradientBoosting: the fit's refusals before its readings
                             (`_learner_admit`: a multi-target loss's three; `gbdt_check_option_tables`: od_type).
  gbdt_names_hook            param `monotone_constraints` (stage fit_x): a constraint that names a feature by column
                             name (a dict with str keys) is refused at the fit as Python refuses it for an X without
                             column names (DOOR:308): the C path has no column names.
  gbdt_ordered_hook          OrderedRMSE `learning_rate` (stage construct): S1's float32 positivity (the param's own
                             range checks ran first) and the kind-4 words [4, config, n_estimators, max_depth,
                             border_count, learning_rate, l2_leaf_reg, 0, 0].
  gbdt_feature_freq_hook     ExperimentalTwoLevelFeatureFreq `sources` (stage construct): S2 and the kind-3 words
                             [3, config, learning rate, l2_leaf_reg, random_state, the S source columns, S, 0, 0].
  gbdt_text_model_hook       GradientBoosting.from_text `text` (stage construct): the old HostGBDT door's checks in order and
                             the words of NEW kind word 6 [6, config carrying the loss, THE SAVED MODEL, its count,
                             0, 0] (gbdt/gbdt_member.mojo `_KIND_TEXT_MODEL`): the booster imports the model at NEW
                             through `_import`; category_map exact (its 64-bit words as 32-bit halves; given as text,
                             or as an array only of words |x| <= 2**53).

THE NAMES are CatBoost's (lane w1057). Their aliases and the other libraries' names that mean something else are rows
of core/schema/gbdt.json ("aliases", "refused_names"), resolved before the reader reads the keys by
core/member_param_aliases.mojo, the one resolver of every estimator. `loss_function` is CatBoost's text, the loss's name
and its written parameter ('Quantile:alpha=0.3': `_loss_text_read`).

VALUE FORMS ON THE C PATH (what a C caller gives where Python takes an object): `monotone_constraints` a NUMBERS /
ARRAY vector of signs, the text form "(1,0,-1)", or a DICT column index -> sign (str keys name features: refused at
fit, above); `interaction_constraints` a rows x cols ARRAY (one group per row), or the text form "[[0, 1], [2, 3]]";
`cat_features` / `one_hot_features` / `class_weights` / `sources` a NUMBERS or ARRAY vector.
INT AGAINST FLOAT (audit lane AUDIT-P3-M-GBDT): a SCALAR is read by the KIND the caller gave (INT / FLOAT / BOOL),
never by its value: the one scalar Python tells by type, fold_permutation_block (`isinstance(block, Integral)`, R32),
refuses a FLOAT 2.0 as the door does; OrderedRMSE's three integers refuse any FLOAT by their kind texts. Every other
scalar the door reads through int() / float() (max_depth 3.7 -> 3, as Python), so there the kind never decides.
The ELEMENTS of a NUMBERS / ARRAY / DICT value are float64 in the ABI (capi/mojolearn_core.h MOJOLEARN_VALUE_NUMBERS
/ _ARRAY / _DICT): no kind travels per element, so a whole element is read as Python reads an int (`_whole_value`).
Of the element readers only `_constraint_feature` (a constraint's column index: `isinstance(key, Integral)`) tells
the two apart in Python; cat_features / one_hot_features / sources go through int(), class_weights and the
monotone signs through float(), where 2 and 2.0 are one value. So the one difference left is a column index given
as a whole float in a constraint list, which Python refuses and C reads as the index. An INTEGERS value (C
MOJOLEARN_VALUE_INTEGERS, ABI 10 decision (c); SchemaValue `exact`) carries its elements as int64: `_items` reads
them as ints by their kind (exact above 2**53 too) and `_category_map_words` takes from_text's map words from them
whole (sfix-gbdt). So cat_features / one_hot_features / sources / a constraint's indices / category_map are each
given exactly as INTEGERS; the float64 forms above stay accepted as before.
SCHEMA FLAG `hook_default` (core/schema/gbdt.json, on reg_alpha and od_type; read by core/member_schema.mojo `_param`):
the learner's validator and the fit's refusals run whatever was given, as Python's constructor and fit run
`_gbdt_store` / `_learner_admit` over every value; without it a rule whose parameters did not include reg_alpha was
never checked (sfix-gbdt: 17 of the smoke's rule groups).

Cost: a hook runs once per construction and once per fit stage of these estimators (the adapters: once per fit),
never per row, tree or iteration. The learner's 52 values are matched by name once per hook call (52 x the
estimator's ~52 parameters String compares). Serial by nature (one estimator's settings).
"""
from std.math import isfinite
from std.memory import bitcast
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR,
    SCHEMA_VALUE_CALLABLE, SCHEMA_INTEGERS_BOOLS,
)
from core.msel_scorer_words import MselScorerOptions, msel_scorer_code  # lane w1068: HistGradientBoosting's scoring by name
# lane w1089b: HistGradientBoosting's scoring as a make_scorer
from model_selection.msel_scorer_spec import MselScorerResolved, msel_scorer_spec_of_handle, msel_scorer_spec_resolve
from core.member_schema_text import (
    schema_hook_refuse, schema_text_repr, schema_text_str, schema_text_type, schema_param_index, schema_parse_int,
    schema_parse_float, schema_characters, schema_float_repr,
)
from gbdt.gbdt_config_run import (
    GbdtConfig, GBDT_UNSET, GBDT_RATE_AUTO, gbdt_config_words, gbdt_apply_constraints, gbdt_apply_scale_pos_weight,
)
from gbdt.options.split_constraints_request import (
    SplitConstraintsRequest, MONOTONE_METHOD_ADVANCED, MONOTONE_METHOD_BASIC, MONOTONE_METHOD_BASIC_NAMED,
    MONOTONE_METHOD_INTERMEDIATE, symmetric_monotone_loss, symmetric_monotone_searcher,
)
from gbdt.options.ctr_descriptions import ctr_descriptions_words  # lane w1089g: simple_ctr, combinations_ctr
from gbdt.targets.pfound_metric import pfound_words  # lane w1068: eval_metric='PFound'
from core.member_fit_names import MEMBER_COLUMN_BY_NAME  # lane w1056: a constraint's feature given by column name
from core.member_fit_names import member_listed_groups, member_value_nested  # lane w1089: groups given as lists
from gbdt.trees_gbdt_fit_run import (
    GbdtOrderedFacts, GbdtSearchFacts, GBDT_F32_MAX, gbdt_nan, gbdt_check_ordered_options,
    gbdt_validate_search_options,
)
from gbdt.gbdt_auto_rate_table import gbdt_auto_rate_row
from gbdt.host_archive_gbdt import host_archive_gbdt_text
from core.seed_u64 import seed_word_of

# the four scikit-learn classes' own words: their count, their indices and the forms they hold
from gbdt.gbdt_sk_words import (
    GBDT_SK_WORDS, GBDT_SK_GB as _SK_GB, GBDT_SK_HGB as _SK_HGB, GBDT_SK_MF_ALL as _SK_MF_ALL,
    GBDT_SK_MF_COUNT as _SK_MF_COUNT, GBDT_SK_MF_FRACTION as _SK_MF_FRACTION, GBDT_SK_MF_SQRT as _SK_MF_SQRT,
    GBDT_SK_MF_LOG2 as _SK_MF_LOG2, GBDT_SK_INTER_PAIRWISE, GBDT_SK_INTER_SINGLE,
    GBDT_SK_CAT_NONE as _SK_CAT_NONE, GBDT_SK_CAT_INDICES as _SK_CAT_INDICES, GBDT_SK_CAT_MASK as _SK_CAT_MASK,
    GBDT_SK_CAT_NAMES as _SK_CAT_NAMES, GBDT_SK_CAT_DTYPE as _SK_CAT_DTYPE,
    GBDT_SK_CAT_MASK_NONE as _SK_CAT_MASK_NONE,
)

# ---- the member kinds: core/gbdt_names.mojo (lane split-seams-a; model-free)
from core.gbdt_names import (
    GBDT_KIND_CLASSIFIER, GBDT_KIND_BOOSTER, GBDT_KIND_REGRESSOR, GBDT_KIND_FEATURE_FREQ, GBDT_KIND_ORDERED,
    GBDT_KIND_TEXT_MODEL, GBDT_KIND_HIST_CLASSIFIER, GBDT_KIND_HIST_REGRESSOR, gbdt_loss_base,
)

# ---- the learner's parameters (T23 `_INIT_NAMES` but `device`): their index in the value list a hook builds
comptime _LOSS = 0
comptime _N_EST = 1
comptime _DEPTH = 2
comptime _LR = 3
comptime _L2 = 4
comptime _BORDER_COUNT = 5
comptime _SEED = 6
comptime _LOSS_ALPHA = 7
comptime _LOSS_Q = 8
comptime _LOSS_DELTA = 9
comptime _LOSS_POWER = 10
comptime _LOSS_BORDER = 11
comptime _METHOD = 12
comptime _ITERS = 13
comptime _BOOTSTRAP = 14
comptime _BAGGING = 15
comptime _SUBSAMPLE = 16
comptime _CAT = 17
comptime _HOT = 18
comptime _OD_TYPE = 19
comptime _OD_PVALUE = 20
comptime _OD_WAIT = 21
comptime _USE_BEST = 22
comptime _BEST_MIN = 23
comptime _SCORE = 24
comptime _NAN_MODE = 25
comptime _STRENGTH = 26
comptime _POINTWISE = 27
comptime _BFA = 28
comptime _BORDER_ROWS = 29
comptime _CLASS_WEIGHTS = 30
comptime _PERM_COUNT = 31
comptime _CTR_PERM = 32
comptime _GROW = 33
comptime _MAX_LEAVES = 34
comptime _MIN_DATA = 35
comptime _GAIN = 36
comptime _HESSIAN = 37
comptime _FRACTION = 38
comptime _BORDER_TYPE = 39
comptime _BOOSTING = 40
comptime _FOLD_LEN = 41
comptime _FOLD_BLOCK = 42
comptime _COMPLEXITY = 43
comptime _MONO = 44
comptime _INTER = 45
comptime _REG_ALPHA = 46
comptime _MAX_DELTA = 47
comptime _POS_WEIGHT = 48
comptime _MONO_METHOD = 49
comptime _MONO_PENALTY = 50
comptime _RSM = 51  # (lane w1074) CatBoost's rsm, the per-split feature draw
comptime _SIZE_REG = 52  # (lane w1089d) CatBoost's model_size_reg; None: not given
comptime _SIMPLE_CTR = 53  # (lane w1089g) CatBoost's simple_ctr and combinations_ctr
comptime _COMBO_CTR = 54
comptime _FEATURE_CTR = 55  # (lane w1089h) CatBoost's per_feature_ctr
comptime _LEARNER_PARAMS = 56

# ---- the option tables (bindings/mojolearn/ensemble.py), their Python reprs as the refusals print them
# (one literal each: a long line, never a comptime `+` of literals, which the tree never compiles)
comptime _LOSSES_REPR = "('MultiClass', 'MultiClassOneVsAll', 'RMSE', 'Logloss', 'CrossEntropy', 'Quantile', 'MAE', 'LogLinQuantile', 'MAPE', 'Poisson', 'Lq', 'Expectile', 'Tweedie', 'Huber', 'QueryRMSE', 'PairLogit', 'YetiRank', 'MultiRMSE', 'lambdarank', 'rank_xendcg', 'QuerySoftMax')"
comptime _BOOTSTRAP_REPR = "('Bayesian', 'Bernoulli', 'Poisson', 'No')"
comptime _LEAF_REPR = "('Gradient', 'Newton', 'Exact', 'Simple')"
comptime _GROW_REPR = "('SymmetricTree', 'Depthwise', 'Lossguide', 'Region')"
comptime _SCORE_REPR = "('Cosine', 'L2', 'LOOL2', 'NewtonCosine', 'NewtonL2', 'SatL2', 'SolarL2')"
comptime _NAN_REPR = "('Min', 'Max', 'Forbidden')"
comptime _BORDER_REPR = "('GreedyLogSum', 'Median', 'Uniform', 'UniformAndQuantiles', 'MaxLogSum', 'MinEntropy', 'GreedyMinEntropy')"
comptime _BOOSTING_REPR = "('Plain', 'Ordered')"
comptime _OD_REPR = "('None', 'IncToDec', 'Iter', 'Wilcoxon')"
#: sorted(_NON_SYMMETRIC_LOSSES): a list (sorted() returns one)
comptime _NON_SYMMETRIC_SORTED_REPR = "['CrossEntropy', 'Expectile', 'Huber', 'LogLinQuantile', 'Logloss', 'MAE', 'MAPE', 'Poisson', 'Quantile', 'RMSE', 'Tweedie', 'lambdarank', 'rank_xendcg']"
#: _CATBOOST_ITERATIONS, _CATBOOST_DEPTH / _CATBOOST_DEPTH_LOSSGUIDE, _CATBOOST_LEARNING_RATE / _LEGACY_LEARNING_RATE,
#: _CATBOOST_RANDOM_STRENGTH / _LEGACY_RANDOM_STRENGTH, _ORDERED_MAX_ROWS / _ORDERED_MIN_ITERATIONS
comptime _CATBOOST_ITERATIONS = 1000
comptime _CATBOOST_DEPTH = 6
comptime _CATBOOST_DEPTH_LOSSGUIDE = 16
comptime _CATBOOST_LEARNING_RATE = 0.03
comptime _LEGACY_LEARNING_RATE = 0.03
comptime _CATBOOST_RANDOM_STRENGTH = 1.0
comptime _LEGACY_RANDOM_STRENGTH = 0.0
comptime _ORDERED_MAX_ROWS = 50000
comptime _ORDERED_MIN_ITERATIONS = 500
#: `_LEAF_ESTIMATION_NAMES["Newton"]`
comptime _NEWTON_CODE = 1


# ---------------------------------------------------------------- values, as Python reads them


def _none() -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _text(s: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, s.copy())


def _int_value(i: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(i), Int64(i), String(""))


def _float_value(x: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, x, String(""))


def _bool_value(b: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if b else 0.0, String(""))


@always_inline
def _is_none(v: SchemaValue) -> Bool:
    return v.kind == SCHEMA_VALUE_NONE


@always_inline
def _is(v: SchemaValue, s: String) -> Bool:
    """`v == 'text'` (only a str equals a str)."""
    return v.kind == SCHEMA_VALUE_TEXT and v.text == s


def _real(v: SchemaValue) -> Bool:
    """`isinstance(v, numbers.Real) and not a bool` (the door's `_real`)."""
    return v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_FLOAT


def _parsed_real(v: SchemaValue) -> Float64:
    """The door's `_parsed_real`: float() of a real non-bool, NaN for anything else."""
    if _real(v):
        return v.number
    return gbdt_nan()


def _truthy(v: SchemaValue) -> Bool:
    """Python's truthiness."""
    if v.kind == SCHEMA_VALUE_NONE:
        return False
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL:
        return v.number != 0.0
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.byte_length() > 0
    if v.kind == SCHEMA_VALUE_DICT:
        return len(v.keys) > 0 or len(v.numbers) > 0
    return len(v.numbers) > 0


def _repr(v: SchemaValue) -> String:
    return schema_text_repr(v)


def _str(v: SchemaValue) -> String:
    return schema_text_str(v)


def _py_int(v: SchemaValue) raises -> Int:
    """Python's int(v)."""
    if v.kind == SCHEMA_VALUE_INT:
        return Int(v.integer)
    if v.kind == SCHEMA_VALUE_BOOL:
        return 1 if v.number != 0.0 else 0
    if v.kind == SCHEMA_VALUE_FLOAT:
        if v.number != v.number:
            raise Error("ValueError: cannot convert float NaN to integer")
        if not isfinite(v.number):
            raise Error("OverflowError: cannot convert float infinity to integer")
        if v.number >= 9.2e18:
            return 9223372036854775807  # Python's int is unbounded: every check below reads it as too large
        if v.number <= -9.2e18:
            return -9223372036854775807
        return Int(v.number)
    if v.kind == SCHEMA_VALUE_TEXT:
        var parsed = schema_parse_int(v.text)
        if parsed.ok and not parsed.overflow:
            return Int(parsed.integer)
        raise Error("ValueError: invalid literal for int() with base 10: " + _repr(v))
    raise Error("TypeError: int() argument must be a string, a bytes-like object or a real number, not '"
        + schema_text_type(v) + "'")


def _py_float(v: SchemaValue) raises -> Float64:
    """Python's float(v)."""
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL:
        return v.number
    if v.kind == SCHEMA_VALUE_TEXT:
        var parsed = schema_parse_float(v.text)
        if parsed.ok:
            return parsed.number
        raise Error("ValueError: could not convert string to float: " + _repr(v))
    raise Error("TypeError: float() argument must be a string or a real number, not '" + schema_text_type(v) + "'")


def _int_or(v: SchemaValue, fallback: Int) -> Int:
    """`_py_int` for the packer (never raises: a value a later stage refuses packs `fallback`)."""
    try:
        return _py_int(v)
    except:
        return fallback


def _float_or(v: SchemaValue, fallback: Float64) -> Float64:
    try:
        return _py_float(v)
    except:
        return fallback


def _py_len(v: SchemaValue) raises -> Int:
    """Python's len(v)."""
    if v.kind == SCHEMA_VALUE_TEXT:
        return len(schema_characters(v.text))
    if v.kind == SCHEMA_VALUE_DICT:
        return len(v.keys) if len(v.keys) > 0 else len(v.numbers) // 2
    if v.kind == SCHEMA_VALUE_NUMBERS:
        return len(v.numbers)
    if v.kind == SCHEMA_VALUE_ARRAY:
        if v.cols > 0:
            return len(v.numbers) // v.cols
        return len(v.numbers)
    raise Error("TypeError: object of type '" + schema_text_type(v) + "' has no len()")


def _whole_value(x: Float64) -> SchemaValue:
    """An element of a C list: a whole finite float64 is read as the int a Python caller passes (module note)."""
    if isfinite(x) and x == Float64(Int(x)) and x > -9.2e18 and x < 9.2e18:
        return _int_value(Int(x))
    return _float_value(x)


def _items(v: SchemaValue) raises -> List[SchemaValue]:
    """Python's list(v): a vector's elements, an array's rows, a str's characters, a dict's keys."""
    var out = List[SchemaValue]()
    # an INTEGERS value (C MOJOLEARN_VALUE_INTEGERS, decision (c)): its `exact` int64 elements ARE ints, read as the
    # ints a Python caller passes, never through their float64 views (sfix-gbdt, the audit's S-G applied on the GBDT
    # side: an index above 2**53 stays exact, and a constraint's column index is an int by its kind)
    var exact = len(v.exact) > 0 and len(v.exact) == len(v.numbers)
    if v.kind == SCHEMA_VALUE_NUMBERS or (v.kind == SCHEMA_VALUE_ARRAY and v.cols <= 0):
        for k in range(len(v.numbers)):  # small-loop(the elements of one parameter value)
            if exact:
                out.append(SchemaValue(SCHEMA_VALUE_INT, v.numbers[k], v.exact[k], String("")))
            else:
                out.append(_whole_value(v.numbers[k]))
        return out^
    if v.kind == SCHEMA_VALUE_ARRAY:
        var rows = len(v.numbers) // v.cols
        for r in range(rows):  # small-loop(the rows of one parameter array)
            var row = List[Float64](capacity=v.cols)
            for c in range(v.cols):  # small-loop(one row's elements)
                row.append(v.numbers[r * v.cols + c])
            var item = SchemaValue(row^)
            if exact:
                # the row keeps its exact elements (an interaction group's column indices)
                item.exact = List[Int64](capacity=v.cols)
                for c in range(v.cols):  # small-loop(one row's elements)
                    item.exact.append(v.exact[r * v.cols + c])
            out.append(item^)
        return out^
    if v.kind == SCHEMA_VALUE_TEXT:
        var chars = schema_characters(v.text)
        for k in range(len(chars)):  # small-loop(the characters of one parameter string)
            out.append(_text(chars[k]))
        return out^
    if v.kind == SCHEMA_VALUE_DICT:
        if len(v.keys) > 0:
            for k in range(len(v.keys)):  # small-loop(the keys of one dict value)
                out.append(_text(v.keys[k]))
        else:
            var n = len(v.numbers) // 2
            for k in range(n):  # small-loop(the keys of one dict value)
                out.append(_whole_value(v.numbers[k]))
        return out^
    raise Error("TypeError: '" + schema_text_type(v) + "' object is not iterable")


def _equals_number(v: SchemaValue, x: Float64) -> Bool:
    """Python's `v == x` for a float x (an int, float or bool compares by value; anything else is unequal)."""
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL:
        return v.number == x
    return False


# ---------------------------------------------------------------- the tables (T1 ... T22)


def _in(v: SchemaValue, table: List[String]) -> Bool:
    if v.kind != SCHEMA_VALUE_TEXT:
        return False
    for k in range(len(table)):  # small-loop(one option table)
        if table[k] == v.text:
            return True
    return False


def _losses() -> List[String]:
    var t: List[String] = ["MultiClass", "MultiClassOneVsAll", "RMSE", "Logloss", "CrossEntropy", "Quantile", "MAE",
        "LogLinQuantile", "MAPE", "Poisson", "Lq", "Expectile", "Tweedie", "Huber", "QueryRMSE", "PairLogit",
        "YetiRank", "MultiRMSE", "lambdarank", "rank_xendcg", "QuerySoftMax"]
    return t^


def _sk_only_loss(loss: SchemaValue) -> Bool:
    """(lane w1049) The learner's losses only the scikit-learn classes reach: HistGradientBoostingRegressor's gamma
    deviance and GradientBoostingClassifier's exponential loss (gbdt/targets/pointwise_bodies.mojo). GradientBoosting's
    own `loss` list, CatBoost's, does not hold them (`_losses`)."""
    return _is(loss, "Gamma") or _is(loss, "Exponential")


def _multi_output_losses() -> List[String]:
    var t: List[String] = ["MultiClass", "MultiClassOneVsAll"]
    return t^


def _multi_regression_losses() -> List[String]:
    var t: List[String] = ["MultiRMSE"]
    return t^


def _querywise_losses() -> List[String]:
    var t: List[String] = ["QueryRMSE", "PairLogit", "YetiRank", "lambdarank", "rank_xendcg", "QuerySoftMax"]
    return t^


def _boost_from_average_losses() -> List[String]:
    var t: List[String] = ["RMSE", "MAE", "Quantile", "MAPE"]
    return t^


def _non_symmetric_losses() -> List[String]:
    var t: List[String] = ["Poisson", "MAPE", "MAE", "Quantile", "LogLinQuantile", "RMSE", "Logloss",
        "CrossEntropy", "Expectile", "Tweedie", "Huber", "lambdarank", "rank_xendcg"]
    return t^


def _bootstrap_types() -> List[String]:
    var t: List[String] = ["Bayesian", "Bernoulli", "Poisson", "No"]
    return t^


def _nan_modes() -> List[String]:
    var t: List[String] = ["Min", "Max", "Forbidden"]
    return t^


def _border_types() -> List[String]:
    var t: List[String] = ["GreedyLogSum", "Median", "Uniform", "UniformAndQuantiles", "MaxLogSum", "MinEntropy",
        "GreedyMinEntropy"]
    return t^


def _boosting_types() -> List[String]:
    var t: List[String] = ["Plain", "Ordered"]
    return t^


def _od_types() -> List[String]:
    var t: List[String] = ["None", "IncToDec", "Iter", "Wilcoxon"]
    return t^


def _leaf_code(v: SchemaValue) -> Int:
    """`_LEAF_ESTIMATION_NAMES[v]`, -1 for a name it lacks."""
    if _is(v, "Gradient"):
        return 0
    if _is(v, "Newton"):
        return 1
    if _is(v, "Exact"):
        return 2
    if _is(v, "Simple"):
        return 3
    return -1


def _score_code(v: SchemaValue) -> Int:
    """`_SCORE_FUNCTION_NAMES[v]` (SCORE_FUNCTION_SOLAR_L2 0, COSINE 1, NEWTON_L2 2, NEWTON_COSINE 3, LOO_L2 4, SAT_L2 5,
    L2 6), -1 otherwise."""
    if _is(v, "SolarL2"):
        return 0
    if _is(v, "LOOL2"):
        return 4
    if _is(v, "SatL2"):
        return 5
    if _is(v, "Cosine"):
        return 1
    if _is(v, "NewtonL2"):
        return 2
    if _is(v, "NewtonCosine"):
        return 3
    if _is(v, "L2"):
        return 6
    return -1


def _grow_code(v: SchemaValue) -> Int:
    """`_GROW_POLICY_CODES[v]`, -1 otherwise."""
    if _is(v, "SymmetricTree"):
        return 0
    if _is(v, "Depthwise"):
        return 1
    if _is(v, "Lossguide"):
        return 2
    if _is(v, "Region"):  # (lane w1289d) one path of splits a tree (gbdt/options/catboost_options.mojo GROW_REGION)
        return 3
    return -1


def _pointwise_score(v: SchemaValue) -> Bool:
    """SolarL2, LOOL2 or SatL2 (lane w1289c): the scores the doc-parallel searcher alone computes, on both columns
    (gbdt/methods/score_calcer_body.mojo), for a loss of one output."""
    return _is(v, "SolarL2") or _is(v, "LOOL2") or _is(v, "SatL2")


# ---------------------------------------------------------------- the learner's values


def _learner_names() -> List[String]:
    """The learner's parameter names in `_LOSS` ... `_RSM` order, CatBoost's where it has them. The five after
    the seed are no constructor parameters: `loss_function`'s text gives them (`_loss_text_read`)."""
    var t: List[String] = ["loss_function", "iterations", "depth", "learning_rate", "l2_leaf_reg", "border_count",
        "random_seed", "(alpha)", "(q)", "(delta)", "(variance_power)", "(border)",
        "leaf_estimation_method", "leaf_estimation_iterations", "bootstrap_type", "bagging_temperature", "subsample",
        "cat_features", "one_hot_features", "od_type", "od_pvalue", "od_wait", "use_best_model",
        "best_model_min_trees", "score_function", "nan_mode", "random_strength", "use_pointwise_searcher",
        "boost_from_average", "border_build_max_samples", "class_weights", "permutation_count",
        "ctr_estimation_permutation_id", "grow_policy", "max_leaves", "min_data_in_leaf", "min_split_gain",
        "min_child_weight", "feature_fraction", "feature_border_type", "boosting_type", "fold_len_multiplier",
        "fold_permutation_block", "max_ctr_complexity", "monotone_constraints", "interaction_constraints",
        "reg_alpha", "max_delta_step", "scale_pos_weight", "monotone_constraints_method", "monotone_penalty", "rsm",
        "model_size_reg", "simple_ctr", "combinations_ctr", "per_feature_ctr"]
    return t^


def _learner_defaults() -> List[SchemaValue]:
    """`GradientBoosting.__init__`'s defaults (core/schema/gbdt.json)."""
    var v = List[SchemaValue](capacity=_LEARNER_PARAMS)
    for _ in range(_LEARNER_PARAMS):  # small-loop(the learner's parameters)
        v.append(_none())
    v[_LOSS] = _text("RMSE")
    v[_N_EST] = _int_value(_CATBOOST_ITERATIONS)
    v[_BORDER_COUNT] = _int_value(128)
    v[_SEED] = _int_value(0)
    v[_BAGGING] = _float_value(1.0)
    v[_BEST_MIN] = _int_value(1)
    v[_NAN_MODE] = _text("Min")
    v[_POINTWISE] = _bool_value(False)
    v[_BORDER_ROWS] = _int_value(200000)
    v[_MIN_DATA] = _int_value(1)
    v[_FRACTION] = _float_value(1.0)
    v[_BORDER_TYPE] = _text("GreedyLogSum")
    v[_FOLD_LEN] = _float_value(2.0)
    # ((lane w1074c) monotone_constraints_method is None by default: the word not given keeps the search a monotone
    # fit always ran; `_text("basic")` stood here, which made the default and the word 'basic' one value)
    v[_MONO_PENALTY] = _float_value(0.0)
    return v^


def _learner(e: SchemaEstimator, finals: List[SchemaValue]) -> List[SchemaValue]:
    """The learner's values (`_LEARNER_PARAMS` of them) for estimator `e`: its own parameters' final values by name, GradientBoosting's
    defaults for the rest, then the class's fixed settings: OrderedRMSE's and FeatureFreq's overrides
    (`gbdt_ordered_construct` / `gbdt_feature_freq_construct`). GradientBoostingClassifier / Regressor take
    scikit-learn's parameters and build their learner with `_sk_learner` (their old CatBoost-named branch here, the
    fixed Logloss / RMSE loss, was removed with those names, lane w520-s4)."""
    var names = _learner_names()
    var v = _learner_defaults()
    for i in range(_LEARNER_PARAMS):  # small-loop(the learner's parameters, once per hook call)
        var j = schema_param_index(e, names[i])
        if j >= 0 and j < len(finals):
            v[i] = finals[j].copy()
    if _is_none(v[_N_EST]):
        v[_N_EST] = _int_value(_CATBOOST_ITERATIONS)
    if _is_none(v[_DEPTH]):
        # CatBoost's documented default: 6, and 16 under Lossguide, whose trees max_leaves bounds (lane w1057)
        v[_DEPTH] = _int_value(_CATBOOST_DEPTH_LOSSGUIDE if _is(v[_GROW], "Lossguide") else _CATBOOST_DEPTH)
    try:
        _loss_text_read(v, False)  # the loss's name and its written parameter (refused, if at all, by the hook)
    except:
        pass
    if e.kind == GBDT_KIND_ORDERED:
        v[_LOSS] = _text("RMSE")
        v[_BFA] = _bool_value(False)
        v[_NAN_MODE] = _text("Forbidden")
    elif e.kind == GBDT_KIND_FEATURE_FREQ:
        v[_LOSS] = _text("RMSE")
        v[_N_EST] = _int_value(1)
        v[_DEPTH] = _int_value(2)
    # (lane w1074b) `_symmetric_class_draw_refusal` and the two `v[_RSM] = _none()` of lane w1074 stood here and in the
    # two classes' hooks: dead. OrderedRMSE and ExperimentalTwoLevelFeatureFreq have no `rsm` parameter
    # (core/schema/gbdt.json: the word is GradientBoosting's alone), so `schema_param_index(e, "rsm")` is -1, the value
    # read was always None and the refusal could not be raised; `v[_RSM]` is `_learner_defaults`' None for them. The
    # word given to either class is the schema's own unknown-parameter error.
    return v^


# ---------------------------------------------------------------- the scikit-learn classes (lanes w520-s4, w520-s4a)
# GradientBoostingClassifier / GradientBoostingRegressor (sklearn/ensemble/_gb.py :1484, :2089) and
# HistGradientBoostingClassifier / HistGradientBoostingRegressor (sklearn/ensemble/_hist_gradient_boosting/
# gradient_boosting.py :2040, :1646) take scikit-learn 1.9.1's parameters (core/schema/gbdt.json;
# docs/plans/SKLEARN_ALIGNMENT_2026-12-20.md item 1). All four run the one GBDT learner and its histogram kernels
# (gbdt/train.mojo, the greedy searchers); `_sk_learner` maps their values onto the learner's 52, `_sk_refusals` refuses
# in scikit-learn's words what is out of range and by name what the kernels cannot honour, `_sk_words` packs what only
# the fit can resolve (gbdt/gbdt_member.mojo `_sk_fit_config`, `_sk_fit_split`). Once per fit (the hook's stage);
# nothing per row, tree or iteration.
#
# WHY TWO PAIRS ON ONE BODY (AGENTS.md "No duplicates": scikit-learn itself has both, and they compute different
# models): the GradientBoosting pair grows LEVEL-WISE trees to max_depth (default 3) as scikit-learn's exact trees do,
# with its friedman_mse-style split score on the gradients and one Newton step per leaf; the HistGradientBoosting pair
# grows BEST-FIRST trees to max_leaf_nodes leaves (default 31) with min_samples_leaf 20, l2_regularization on the
# leaves, max_bins bins a feature and early stopping 'auto', as scikit-learn's histogram trees do. The kernels are
# histogram kernels throughout: the GradientBoosting pair takes 255 borders a feature (the most the one-byte index
# holds) where scikit-learn searches exact thresholds, which their docstrings state.
#
# COMMON TO THE FOUR: splits are scored on the gradients with each row weighted by its sample weight (the learner's
# first-order L2 score), so min_samples_leaf bounds a child's summed weight, its row count when unweighted
# (min_child_hessian under a first-order score, gbdt/options/child_hessian.mojo); a missing value goes to the right
# child (nan_mode Max), so each tree of estimators_ predicts as it does inside the model; random_state None is the
# fixed seed 0 (AGENTS.md "Unseeded calls"); more than two classes fit the MultiClass loss, starting at the log of each
# class's weighted share (init='zero': at zero): one tree
# per class each stage (HistGradientBoostingClassifier, and GradientBoostingClassifier with a parameter that acts on a
# node's own rows), or GradientBoostingClassifier's default, one symmetric tree with a value per class
# (gbdt/gbdt_member.mojo `_sk_fit_config`).

# The words the four append to their NEW words before the feature-list tail, and the forms two of them hold:
# gbdt/gbdt_sk_words.mojo (imported at the top), written by `_sk_words` below in that order.
#: max_depth=None of the GradientBoosting pair, and the deepest tree its level-wise searcher grows
#: (gbdt/options/catboost_options.mojo MAX_FULL_TREE_DEPTH); a deeper one is grown best-first, to the same tree.
comptime _SK_DEPTH_NONE = 16
#: No limit (max_depth=None and max_leaf_nodes=None of a best-first tree): cut to the fit's rows when the fit is made
#: (gbdt/gbdt_member.mojo `_sk_tree_size`).
comptime _SK_NO_LIMIT = 2147483647
#: The GradientBoosting pair's borders a feature: the most the kernels' one-byte compressed index holds
#: (catboost_options MAX_BORDER_COUNT).
comptime _SK_BORDERS = 255


def _sk_stop_wait(wait: Int, stages: Float64) -> Int:
    """(lane w1049) The count of losses the stopping rule keeps for n_iter_no_change = `wait` in a fit of `stages`
    stages (n_estimators, max_iter; a warm fit's total): `wait` itself up to one more than the stages. Both rules
    (gbdt/overfitting_detector/overfitting_detector.mojo OD_SK_GB, OD_SK_HGB) stop only once more than `wait` losses
    exist, the HistGradientBoosting one counting the baseline's too, so a rule of stages + 1 losses never stops, as
    any larger one never does: the detector's memory is bounded by the fit's own length and the parameter by nothing.
    (It was refused above 1000000.)"""
    var most = 2147483647.0
    var bound = Int(stages if stages < most else most) + 1
    return max(min(wait, bound), 1)


def _sk_family(e: SchemaEstimator) -> Int:
    """`_SK_GB`, `_SK_HGB`, or 0 for a class that is not one of the four."""
    if e.name == "GradientBoostingClassifier" or e.name == "GradientBoostingRegressor":
        return _SK_GB
    if e.name == "HistGradientBoostingClassifier" or e.name == "HistGradientBoostingRegressor":
        return _SK_HGB
    return 0


def _sk_text(e: SchemaEstimator, name: String, what: String, v: SchemaValue) -> String:
    """scikit-learn's InvalidParameterError words (sklearn/utils/_param_validation.py), raised as ValueError."""
    return ("ValueError: The '" + name + "' parameter of " + e.name + " must be " + what + ". Got " + _repr(v)
        + " instead.")


def _sk_count(v: SchemaValue) -> Bool:
    """An int count as scikit-learn takes one: an int, or a whole float of at least 1 from a language whose numbers
    are floats (R, Julia and MATLAB give 5 as 5.0); a bool is no count."""
    if v.kind == SCHEMA_VALUE_INT:
        return True
    return (v.kind == SCHEMA_VALUE_FLOAT and isfinite(v.number) and v.number >= 1.0 and v.number < 9.2e18
            and v.number == Float64(Int(v.number)))


def _sk_split_fraction(v: SchemaValue) -> Bool:
    """Whether min_samples_split is given as a fraction of the rows: any float in (0, 1], 1.0 (every row) included, as
    scikit-learn reads a float (audit w1049a: 1.0 was read as the count 1 and refused)."""
    return v.kind == SCHEMA_VALUE_FLOAT and v.number > 0.0 and v.number <= 1.0


def _sk_max_features(v: SchemaValue, mut value: Float64) -> Int:
    """max_features' form (`_SK_MF_*`) and its number into `value`; -1 for a value scikit-learn refuses. A float in
    (0, 1] is a fraction (scikit-learn's rule, 1.0 included); a whole number above 1 a count (`_sk_count`)."""
    value = 0.0
    if v.kind == SCHEMA_VALUE_NONE:
        return _SK_MF_ALL
    if v.kind == SCHEMA_VALUE_TEXT:
        if v.text == "sqrt":
            return _SK_MF_SQRT
        if v.text == "log2":
            return _SK_MF_LOG2
        return -1
    if v.kind == SCHEMA_VALUE_FLOAT and isfinite(v.number) and v.number > 0.0 and v.number <= 1.0:
        value = v.number
        return _SK_MF_FRACTION
    if _sk_count(v) and v.number >= 1.0:
        value = v.number
        return _SK_MF_COUNT
    return -1


def _sk_leaf_count(v: SchemaValue) -> Float64:
    """min_samples_leaf as the learner's child bound: the count, 1 for any value the checks refuse."""
    if _sk_count(v) and v.number >= 1.0:
        return v.number
    return 1.0


def _sk_od(e: SchemaEstimator, family: Int, classifier: Bool, loss: SchemaValue) -> String:
    """The detector spelling of the class's early stopping (gbdt/overfitting_detector/overfitting_detector.mojo
    `OD_SK_GB` note): the rule and the scaling that turns the learner's metric into the reference's loss. A classifier
    is scaled as a binary one here; a fit of more than two classes takes the plain spelling
    (gbdt/gbdt_member.mojo `_sk_fit_config`)."""
    var absolute = not classifier and _is(loss, "absolute_error")  # the learner's MAE curve is half the absolute error
    if family == _SK_GB:
        if classifier and _is(loss, "exponential"):
            return String("sklearn_gb")  # (lane w1049) scikit-learn's factor is 1 for the exponential loss
        if classifier or absolute:
            return String("sklearn_gb_x2")  # a classifier: 2 * HalfBinomialLoss, the deviance, the Logloss doubled
        return String("sklearn_gb")  # the squared error too: 2 * HalfSquaredError is the learner's mean squared error
    if absolute:
        return String("sklearn_hgb_x2")
    if not classifier and _is(loss, "squared_error"):
        return String("sklearn_hgb_half")  # HalfSquaredError: half the learner's mean squared error
    return String("sklearn_hgb")


def _sk_scoring_word(classifier: Bool, scoring: SchemaValue) -> Int:
    """(lane w1068) HistGradientBoosting's `scoring` as its word (gbdt/gbdt_sk_words.mojo GBDT_SK_W_SCORING): 0 for
    'loss', the scorer's code + 1 for a name of the scorers' one table (core/msel_scorer_words.mojo: the class has
    decision_function, so a scorer of either response reads it, as scikit-learn picks), None the class's own score
    (sklearn check_scoring: accuracy, or R^2); -1 for a name that is no scorer. Once per construction and per fit."""
    if _is(scoring, "loss"):
        return 0
    if scoring.kind == SCHEMA_VALUE_NONE:
        return msel_scorer_code(String("accuracy") if classifier else String("r2"), True) + 1
    if scoring.kind == SCHEMA_VALUE_ESTIMATOR:
        # (lane w1089b) a make_scorer: the row its metric, response and keywords name. A dual row's predict_proba half
        # where the scorer names that response; the class has decision_function, which every other one reads first
        try:
            var made = _sk_made_scorer(scoring)
            return msel_scorer_code(made.name, made.decision != 0) + 1
        except:
            return -1  # (`_sk_refusals` raises its words)
    if scoring.kind != SCHEMA_VALUE_TEXT:
        return -1
    var code = msel_scorer_code(scoring.text, True)
    return code + 1 if code > 0 else -1


def _sk_made_scorer(scoring: SchemaValue) raises -> MselScorerResolved:
    """(lane w1089b) HistGradientBoosting's `scoring` given as a make_scorer over one of the library's metrics: the row
    and the options a search scores it with (model_selection/msel_scorer_spec.mojo, the one resolution). What the
    stage scorer has no words for is refused by name: a response the metric does not read by itself, a pos_label of the
    caller's own, sample_weight (each side is weighed by the fit's), and an average that gives no one number. Once per
    fit given one."""
    if len(scoring.handles) == 0:
        raise Error("TypeError: scoring is an estimator that is no scorer; use a scorer's name or make_scorer")
    var made = msel_scorer_spec_resolve(msel_scorer_spec_of_handle(Int(scoring.handles[0])))
    if made.refusal.byte_length() > 0:
        raise Error(made.refusal)
    if made.avg_none or made.opts.samples:
        raise Error("ValueError: early stopping reads one number a score, and " + made.shown
            + " gives one a label; pass another average")
    if made.resp_mode != 0:
        raise Error("NotImplementedError: scoring=" + made.shown + ": early stopping scores the response the metric reads "
            + "by itself; leave response_method at the metric's own")
    if made.pos_given or made.ignored.byte_length() > 0:
        raise Error("NotImplementedError: scoring=" + made.shown + ": early stopping scores the label 1 as the positive "
            + "class; leave pos_label out")
    if made.weights.kind != SCHEMA_VALUE_NONE:
        raise Error("NotImplementedError: scoring=" + made.shown + ": early stopping weighs each side by the fit's own "
            + "sample weights; leave sample_weight out of make_scorer")
    return made^


def _sk_scorer_words(scoring: SchemaValue, mut words: List[Float64]):
    """(lane w1089b) The scorer's options (gbdt/gbdt_sk_words.mojo GBDT_SK_W_SCORER_OPTS, in its order). Total: anything
    but a served make_scorer packs the row's own."""
    var opts = MselScorerOptions()
    if scoring.kind == SCHEMA_VALUE_ESTIMATOR:
        try:
            opts = _sk_made_scorer(scoring).opts
        except:
            opts = MselScorerOptions()
    words.append(1.0 if opts.flip else 0.0)
    words.append(Float64(opts.k))
    words.append(opts.beta)
    words.append(Float64(opts.zd))
    words.append(Float64(opts.mo))
    words.append(Float64(opts.ff))
    words.append(1.0 if opts.param_word >= 0 else 0.0)
    words.append(opts.param)
    words.append(Float64(opts.flag))
    words.append(Float64(opts.wmode))


def _sk_monotone(mono: SchemaValue) -> Bool:
    """Whether HistGradientBoosting's monotonic_cst constrains a feature: some value that is not 0, of a list by
    position or of a dict by column name (a dict keyed by numbers is refused, `_sk_refusals`). Total."""
    if mono.kind == SCHEMA_VALUE_NONE or mono.kind == SCHEMA_VALUE_TEXT:
        return False
    var count = len(mono.numbers)
    if mono.kind == SCHEMA_VALUE_DICT:
        count = min(len(mono.keys), len(mono.numbers))
    for k in range(count):  # small-loop(the constraints of one parameter value, once per construction or fit)
        if mono.numbers[k] != 0.0:
            return True
    return False


comptime _SK_CAT_REFUSED = -1  # a value scikit-learn's parameter check refuses
comptime _SK_CAT_FLOATS = -2  # an array of numbers that are not whole: its dtype is refused


def _sk_categorical(v: SchemaValue) -> Int:
    """(lane w1070) The form of HistGradientBoosting's categorical_features (`_SK_CAT_*`,
    sklearn/utils/validation.py `_check_categorical_features`): None and an empty array are no categorical feature;
    'from_dtype' (audit w1070a: `_SK_CAT_DTYPE`) is the columns a table X gives as categoricals, which the fit reads
    (gbdt/gbdt_member.mojo `_sk_set_columns`; an array X has none); a list of str column names; a boolean array is a
    mask, one flag a feature (`_SK_CAT_MASK_NONE` when no flag is set: the fit checks its length and is the fit
    without the parameter); an integer array holds column indices. An array given as float64 words whose every
    element is whole is one of indices, as a language whose numbers are floats gives them. Total."""
    if _is_none(v):
        return _SK_CAT_NONE
    if _is(v, "from_dtype"):
        return _SK_CAT_DTYPE
    if v.kind == SCHEMA_VALUE_TEXT:
        if len(v.texts) > 0:
            return _SK_CAT_NAMES
        return _SK_CAT_NONE if v.text.byte_length() == 0 else _SK_CAT_REFUSED
    if v.kind == SCHEMA_VALUE_NUMBERS or (v.kind == SCHEMA_VALUE_ARRAY and v.cols <= 0):
        if len(v.numbers) == 0:
            return _SK_CAT_NONE
        if len(v.exact) == len(v.numbers):
            if v.integer != Int64(SCHEMA_INTEGERS_BOOLS):
                return _SK_CAT_INDICES
            for k in range(len(v.numbers)):  # small-loop(the flags of one parameter value, once per construction or fit)
                if v.numbers[k] != 0.0:
                    return _SK_CAT_MASK
            return _SK_CAT_MASK_NONE
        for k in range(len(v.numbers)):  # small-loop(the elements of one parameter value, once per construction or fit)
            var x = v.numbers[k]
            if not (isfinite(x) and x > -9.2e18 and x < 9.2e18 and x == Float64(Int(x))):
                return _SK_CAT_FLOATS
        return _SK_CAT_INDICES
    return _SK_CAT_REFUSED


def _sk_names_columns(form: Int) -> Bool:
    """Whether a categorical_features form names columns at construction (indices, a mask with a flag set, names):
    every fit of it has categorical columns. 'from_dtype' does not: only a fit on a table knows (the member turns
    that fit's working config into this one's, gbdt/gbdt_member.mojo `_sk_config_bounded`)."""
    return form == _SK_CAT_INDICES or form == _SK_CAT_MASK or form == _SK_CAT_NAMES


def _sk_sets(e: SchemaEstimator, finals: List[SchemaValue]) -> Bool:
    """(lane w1070) Whether a HistGradientBoosting fit is given categorical features: its trees then split a
    categorical column by category sets, in scikit-learn's bounded search (`_sk_rows_rule`). Total."""
    return _sk_family(e) == _SK_HGB and _sk_names_columns(
        _sk_categorical(_host_value(e, finals, "categorical_features")))


def _sk_rows_rule(e: SchemaEstimator, finals: List[SchemaValue]) -> Bool:
    """(audit w1056a) Whether this fit is grown by scikit-learn's own constrained search
    (gbdt/methods/greedy_subsets_searcher/leafwise_score_body.mojo, "SCIKIT-LEARN'S BOUNDED CALCER"): a
    HistGradientBoosting fit with a monotone constraint, of any loss (binary for the classifier), or with
    interaction_cst under a loss the learner's other constrained search does not carry, or (lane w1070) with
    categorical_features. Its children's values and gains
    are Newton steps of the summed Hessians, its min_samples_leaf counts rows, whatever their weights. Total."""
    if _sk_family(e) != _SK_HGB:
        return False
    if _sk_monotone(_host_value(e, finals, "monotonic_cst")):
        return True
    if _sk_names_columns(_sk_categorical(_host_value(e, finals, "categorical_features"))):
        return True
    var loss = _host_value(e, finals, "loss")
    return (not _is_none(_host_value(e, finals, "interaction_cst"))
            and not (_is(loss, "squared_error") or _is(loss, "log_loss")))


def _sk_solved_leaves(loss: SchemaValue) -> Bool:
    """The losses whose leaf is a percentile of its residuals (scikit-learn's not differentiable ones): their Hessian
    is 1, a row's weight, and the reference replaces the searched leaf values, bounds and all, by the percentile
    (gradient_boosting.py `_update_leaves_values`)."""
    return _is(loss, "absolute_error") or _is(loss, "quantile")


def _sk_refusals(e: SchemaEstimator, finals: List[SchemaValue]) raises:
    """The four scikit-learn classes' own checks at the fit, before the learner's: the loss, the union-typed
    parameters (min_samples_split, min_samples_leaf, max_features, validation_fraction, early_stopping, scoring,
    monotonic_cst, interaction_cst, categorical_features, class_weight); each simple range is the schema's own."""
    var family = _sk_family(e)
    var classifier = e.kind == GBDT_KIND_CLASSIFIER or e.kind == GBDT_KIND_HIST_CLASSIFIER
    var loss = _host_value(e, finals, "loss")
    # (lane w1089b) max_depth and max_leaf_nodes have no limit of this library's, as scikit-learn has none (they were
    # refused above 16 and 65536: CatBoost's limits, which GradientBoosting keeps): `_sk_learner`, and
    # gbdt/gbdt_member.mojo `_sk_tree_size`, which bounds the pools by the fit's rows
    if classifier:
        # (lane w1049) GradientBoostingClassifier's 'exponential' is served (`_sk_learner`); more than two classes are
        # refused at the fit in scikit-learn's words (gbdt/gbdt_member.mojo `_sk_fit_config`)
        if not (_is(loss, "log_loss") or (family == _SK_GB and _is(loss, "exponential"))):
            raise Error(_sk_text(e, "loss", String("a str among {'exponential', 'log_loss'}") if family == _SK_GB
                else String("a str among {'log_loss'}"), loss))
    elif family == _SK_GB:
        # (lane w1049) 'huber' is served: its threshold re-estimated every stage (`_sk_learner`, `_sk_words`)
        if not (_is(loss, "squared_error") or _is(loss, "absolute_error") or _is(loss, "quantile")
                or _is(loss, "huber")):
            raise Error(_sk_text(e, "loss", "a str among {'absolute_error', 'huber', 'quantile', 'squared_error'}",
                loss))
    else:
        if not (_is(loss, "squared_error") or _is(loss, "absolute_error") or _is(loss, "quantile")
                or _is(loss, "poisson") or _is(loss, "gamma")):
            raise Error(_sk_text(e, "loss",
                "a str among {'absolute_error', 'gamma', 'poisson', 'quantile', 'squared_error'}", loss))
        if _is(loss, "quantile"):
            var q = _host_value(e, finals, "quantile")
            if _is_none(q):
                raise Error("ValueError: When loss=quantile, quantile must be set to a float in [0, 1].")
            # (audit w1049a) the parameter takes [0, 1] and the fit refuses its two ends, in scikit-learn's words: its
            # pinball loss is made for a level strictly inside (sklearn/_loss/loss.py PinballLoss, `check_scalar`)
            if _real(q) and q.number <= 0.0:
                raise Error("ValueError: quantile == " + _str(q) + ", must be > 0.")
            if _real(q) and q.number >= 1.0:
                raise Error("ValueError: quantile == " + _str(q) + ", must be < 1.")
    if family == _SK_GB:
        var split = _host_value(e, finals, "min_samples_split")
        # (lane w1049) a float in (0, 1] is a fraction of the fit's rows, resolved at the fit by scikit-learn's rule,
        # max(2, ceil(fraction rows)) (`_sk_words`, gbdt/gbdt_member.mojo `_sk_fit_config`)
        if not _sk_split_fraction(split) and not (_sk_count(split) and split.number >= 2.0):
            raise Error(_sk_text(e, "min_samples_split",
                "an int in the range [2, inf) or a float in the range (0.0, 1.0]", split))
    var leaf = _host_value(e, finals, "min_samples_leaf")
    if _sk_count(leaf):
        if leaf.number < 1.0:
            raise Error(_sk_text(e, "min_samples_leaf", String("an int in the range [1, inf)") if family == _SK_HGB
                else String("an int in the range [1, inf) or a float in the range (0.0, 1.0)"), leaf))
    elif not (family == _SK_GB and leaf.kind == SCHEMA_VALUE_FLOAT and leaf.number > 0.0 and leaf.number < 1.0):
        # (lane w1049) the GradientBoosting pair's float in (0, 1) is a fraction of the fit's rows, ceil(fraction rows)
        # at the fit
        raise Error(_sk_text(e, "min_samples_leaf", String("an int in the range [1, inf)") if family == _SK_HGB
            else String("an int in the range [1, inf) or a float in the range (0.0, 1.0)"), leaf))
    var mf = _host_value(e, finals, "max_features")
    var mf_value = 0.0
    var form = _sk_max_features(mf, mf_value)
    if family == _SK_HGB:
        if form != _SK_MF_FRACTION:
            raise Error(_sk_text(e, "max_features", "a float in the range (0.0, 1.0]", mf))
    elif form < 0:
        raise Error(_sk_text(e, "max_features",
            "an int in the range [1, inf), a float in the range (0.0, 1.0], a str among {'log2', 'sqrt'} or None", mf))
    # (lane w1049) n_iter_no_change has no cap: the stopping rule keeps no more losses than the fit has stages
    # (`_sk_learner`, `_sk_stop_wait`)
    if family == _SK_HGB:
        var early = _host_value(e, finals, "early_stopping")
        if not (_is(early, "auto") or early.kind == SCHEMA_VALUE_BOOL):
            raise Error(_sk_text(e, "early_stopping", "a str among {'auto'} or an instance of 'bool'", early))
        # (lane w1068) `scoring` given as a scorer's name is served: the score of the validation (or training) rows at
        # the start and after every iteration (gbdt/stage_scorer.mojo). scikit-learn looks the name up only in a fit that
        # may stop early. (lane w1089b) A make_scorer over one of the library's metrics is served too, by its row and its
        # options (`_sk_made_scorer`)
        var scoring = _host_value(e, finals, "scoring")
        var may_stop = not (early.kind == SCHEMA_VALUE_BOOL and early.number == 0.0)
        if scoring.kind == SCHEMA_VALUE_ESTIMATOR:
            if may_stop:
                _ = _sk_made_scorer(scoring)
        elif scoring.kind != SCHEMA_VALUE_TEXT and scoring.kind != SCHEMA_VALUE_NONE:
            if scoring.kind == SCHEMA_VALUE_CALLABLE:
                raise Error("NotImplementedError: scoring takes 'loss', None, the name of a scorer (one of "
                    + "get_scorer_names()) or make_scorer over one of the library's metrics on " + e.name
                    + "; a callable of the caller's own is not called.")
            raise Error(_sk_text(e, "scoring", "an instance of 'str', a callable or None", scoring))
        if may_stop and scoring.kind != SCHEMA_VALUE_ESTIMATOR and _sk_scoring_word(classifier, scoring) < 0:
            raise Error("ValueError: " + _repr(scoring) + " is not a valid scoring value. Use "
                + "sklearn.metrics.get_scorer_names() to get valid options.")
        var vfrac = _host_value(e, finals, "validation_fraction")
        if not _is_none(vfrac):
            var fraction_ok = vfrac.kind == SCHEMA_VALUE_FLOAT and vfrac.number > 0.0 and vfrac.number < 1.0
            var count_ok = vfrac.kind == SCHEMA_VALUE_INT and vfrac.number >= 1.0
            if not (fraction_ok or count_ok):
                raise Error(_sk_text(e, "validation_fraction",
                    "a float in the range (0, 1), an int in the range [1, inf) or None", vfrac))
        # (lane w1070) categorical_features is served: column indices, a boolean mask, or column names (resolved at
        # the fit from its feature names). Its values are refused here in scikit-learn's words where they need no X
        # (sklearn/utils/validation.py `_check_categorical_features`); an index past X's width, a mask of another
        # length and a name X does not hold are the fit's (gbdt/gbdt_member.mojo `_sk_set_columns`,
        # core/member_fit_names.mojo). It was refused whole
        var categorical = _host_value(e, finals, "categorical_features")
        var cat_form = _sk_categorical(categorical)
        if cat_form == _SK_CAT_FLOATS:
            raise Error("ValueError: categorical_features must be an array-like of bool, int or str, got: float64.")
        if cat_form == _SK_CAT_REFUSED:
            raise Error(_sk_text(e, "categorical_features", "an array-like, a str among {'from_dtype'} or None",
                categorical))
        if cat_form == _SK_CAT_INDICES:
            for i in range(len(categorical.numbers)):  # small-loop(the indices of one parameter value, once per fit)
                if categorical.numbers[i] < 0.0:
                    raise Error("ValueError: categorical_features set as integer indices must be in [0, n_features "
                        + "- 1]")
        # (audit w1070a) max_features below 1 and warm_start=True with categorical features are served (they were
        # refused here by name): the per-tree feature sample draws a categorical column as any other
        # (gbdt/gpu_data/feature_sampling.mojo, the one stream of every column), and a warm fit keeps the first fit's
        # categories and their bins as it keeps every feature's bins (gbdt/gbdt_member.mojo `_fit_body`)
        var mono = _host_value(e, finals, "monotonic_cst")
        if mono.kind == SCHEMA_VALUE_TEXT:
            # (audit w1056a) the text form is the booster's (XGBoost's "(1,0,-1)"); this class refuses it, as its own
            raise Error(_sk_text(e, "monotonic_cst", "an array-like, an instance of 'dict' or None", mono))
        if mono.kind == SCHEMA_VALUE_DICT and len(mono.keys) == 0 and len(mono.numbers) > 0:
            # (lane w1056) a dict keyed by column NAMES is served: resolved at the fit from its feature names
            # (core/member_fit_names.mojo). scikit-learn's dict has no other keys: one keyed by numbers names no column
            # of any table, refused in its words for a fit without feature names (`_check_monotonic_cst`)
            raise Error("ValueError: " + e.name + " was not fitted on data with feature names. Pass monotonic_cst as "
                + "an integer array instead.")
        if mono.kind == SCHEMA_VALUE_DICT and len(mono.numbers) >= len(mono.keys):
            for i in range(len(mono.keys)):  # small-loop(the dict's entries, once per fit)
                var cst = mono.numbers[i]
                if not (cst == -1.0 or cst == 0.0 or cst == 1.0):
                    # scikit-learn's words (`_check_monotonic_cst`), before the learner's own of the same rule
                    raise Error("ValueError: monotonic_cst['" + mono.keys[i] + "'] must be either -1, 0 or 1. Got "
                        + _repr(_whole_value(cst)) + ".")
        if mono.kind == SCHEMA_VALUE_NUMBERS or mono.kind == SCHEMA_VALUE_ARRAY:
            # (audit w1056a) scikit-learn's words for a list (`_check_monotonic_cst`: the other values, sorted, each
            # once); they were the learner's, which name another parameter
            var other = List[Float64]()
            for i in range(len(mono.numbers)):  # small-loop(the constraints of one parameter value, once per fit)
                var cst = mono.numbers[i]
                if cst == -1.0 or cst == 0.0 or cst == 1.0:
                    continue
                var pos = 0
                while pos < len(other) and other[pos] < cst:  # small-loop(the refused values)
                    pos += 1
                if pos < len(other) and other[pos] == cst:
                    continue
                other.insert(pos, cst)
            if len(other) > 0:
                var listed = String("[")
                for i in range(len(other)):  # small-loop(the refused values, refusal words only)
                    listed += (", " if i > 0 else "") + _repr(_whole_value(other[i]))
                raise Error("ValueError: monotonic_cst must be an array-like of -1, 0 or 1. Observed values: "
                    + listed + "].")
        # (audit w1056a) every loss of the regressor and the binary classifier take a monotone constraint, as
        # scikit-learn's (`_sk_rows_rule`); more than two classes are refused at the fit in its words
        # (gbdt/gbdt_member.mojo `_sk_fit_config`)
        # (lane w1049) interaction_cst 'pairwise' and 'no_interactions' are served: their groups are made at the fit,
        # which knows the feature count (`_sk_learner`, `_sk_words`, gbdt/gbdt_member.mojo `_sk_interaction_text`)
        # (lane w1089) groups given as lists hold column indices only: a name in one is refused as scikit-learn's
        # `_check_interaction_cst` refuses it (the booster's interaction_constraints, XGBoost's, takes names)
        var inter = _host_value(e, finals, "interaction_cst")
        if member_value_nested(inter):
            var groups = member_listed_groups(inter, "interaction_cst")
            for g in range(len(groups)):  # small-loop(the interaction groups, once per fit)
                for m in range(len(groups[g])):  # small-loop(one group's features)
                    if groups[g][m].kind != SCHEMA_VALUE_INT:
                        raise Error("ValueError: Interaction constraints must consist of integer indices in [0, "
                            + "n_features - 1], specifying the position of features, got " + _repr(groups[g][m]))
        if classifier:
            # (lane w1049) class_weight='balanced' is served: each row's weight times n_samples / (n_classes * its
            # class's count), made at the fit from the class codes (`_sk_words`, gbdt/gbdt_member.mojo `_fit`).
            # (lane w1056) A dict is served: it is keyed by class labels, which the core matches to the fit's classes
            # and lends as one weight a class (core/member_host_door.mojo `_class_weight_given`: its keys and values
            # are refused there, in scikit-learn's words); nothing is packed for it here (it was refused)
            var weights = _host_value(e, finals, "class_weight")
            if not _is_none(weights) and not _is(weights, "balanced") and weights.kind != SCHEMA_VALUE_DICT:
                raise Error(_sk_text(e, "class_weight",
                    "an instance of 'dict', a str among {'balanced'} or None", weights))


def _sk_learner(e: SchemaEstimator, finals: List[SchemaValue]) -> List[SchemaValue]:
    """The learner's 52 values of one of the four scikit-learn classes (the section note). Total: a value
    `_sk_refusals` or the schema refuses packs a value the learner accepts."""
    var v = _learner_defaults()
    var family = _sk_family(e)
    var classifier = e.kind == GBDT_KIND_CLASSIFIER or e.kind == GBDT_KIND_HIST_CLASSIFIER
    var loss = _host_value(e, finals, "loss")
    if classifier:
        # binary here; more classes switch the fit to MultiClass (gbdt/gbdt_member.mojo `_sk_fit_config`)
        # (lane w1049) 'exponential': AdaBoost's loss on the class code (gbdt/targets/pointwise_bodies.mojo
        # BODY_OBJ_EXPONENTIAL), the same one Newton step a leaf (sklearn/ensemble/_gb.py `_update_terminal_regions`)
        v[_LOSS] = _text("Exponential") if family == _SK_GB and _is(loss, "exponential") else _text("Logloss")
        v[_METHOD] = _text("Newton")  # scikit-learn's leaf value: one Newton step of the binomial deviance
        v[_ITERS] = _int_value(1)
    elif _is(loss, "absolute_error") or (family == _SK_GB and _is(loss, "huber")):
        # the leaves' median of the residuals (the loss's Exact estimation). (lane w1049) 'huber' is fitted over the
        # same learner loss: scikit-learn's Huber fit starts at the median and its leaf value begins with the leaf's
        # median; the stage driver takes the rest from the `_SK_W_HUBER` word (gbdt/options/stage_options.mojo
        # `huber_level`): each stage's threshold, the clipped gradient the tree is grown on and the leaf's second term
        v[_LOSS] = _text("MAE")
    elif _is(loss, "quantile"):
        v[_LOSS] = _text("Quantile")
        var level = _host_value(e, finals, String("alpha") if family == _SK_GB else String("quantile"))
        v[_LOSS_ALPHA] = _float_value(_float_or(level, 0.9 if family == _SK_GB else 0.5))
    elif family == _SK_HGB and _is(loss, "poisson"):
        v[_LOSS] = _text("Poisson")  # the log link, as scikit-learn's HalfPoissonLoss
        v[_METHOD] = _text("Newton")
        v[_ITERS] = _int_value(1)
    elif family == _SK_HGB and _is(loss, "gamma"):
        # (lane w1049) the half gamma deviance under the log link, scikit-learn's HalfGammaLoss
        # (gbdt/targets/pointwise_bodies.mojo BODY_OBJ_GAMMA): one Newton step a leaf, predict the exponential
        v[_LOSS] = _text("Gamma")
        v[_METHOD] = _text("Newton")
        v[_ITERS] = _int_value(1)
    else:
        v[_LOSS] = _text("RMSE")
    var lr = _host_value(e, finals, "learning_rate")
    v[_LR] = _float_value(_float_or(lr, 0.1))
    var seed = _host_value(e, finals, "random_state")
    # random_state None is the fixed seed 0 (AGENTS.md "Unseeded calls": a fit with no seed is the same every run)
    v[_SEED] = _int_value(0 if _is_none(seed) else _int_or(seed, 0))
    var depth = _host_value(e, finals, "max_depth")
    var levels = _int_or(depth, 3)
    if _is_none(depth):
        levels = _SK_NO_LIMIT if family == _SK_HGB else _SK_DEPTH_NONE
    v[_DEPTH] = _int_value(levels)
    var leaves = _host_value(e, finals, "max_leaf_nodes")
    if family == _SK_GB:
        v[_N_EST] = _int_value(_int_or(_host_value(e, finals, "n_estimators"), 100))
        v[_L2] = _float_value(0.0)
        v[_BORDER_COUNT] = _int_value(_SK_BORDERS)
        var subsample = _float_or(_host_value(e, finals, "subsample"), 1.0)
        if subsample < 1.0:
            v[_BOOTSTRAP] = _text("Bernoulli")
            v[_SUBSAMPLE] = _float_value(subsample)
        else:
            v[_BOOTSTRAP] = _text("No")
        if _is_none(leaves) and levels <= _SK_DEPTH_NONE:
            v[_GROW] = _text("Depthwise")
        elif _is_none(leaves):
            # (lane w1089b) more levels than the level-wise searcher's pool of 2^depth leaves can be made for: the
            # best-first searcher with no leaf budget and the level-wise one's own rule, a split must improve. Every
            # leaf that may split does, whichever comes first, so the tree is the level-wise one
            v[_GROW] = _text("Lossguide")
            v[_MAX_LEAVES] = _int_value(_SK_NO_LIMIT)
            v[_GAIN] = _float_value(0.0)
        else:
            v[_GROW] = _text("Lossguide")
            v[_MAX_LEAVES] = _int_value(_int_or(leaves, 31))
        # min_samples_split: a node of fewer rows is a leaf, which is min_data_in_leaf's own meaning
        var split = _host_value(e, finals, "min_samples_split")
        v[_MIN_DATA] = _int_value(_int_or(split, 2) if _sk_count(split) and not _sk_split_fraction(split) else 1)
        v[_BFA] = _bool_value(_is_none(_host_value(e, finals, "init")))
    else:
        v[_N_EST] = _int_value(_int_or(_host_value(e, finals, "max_iter"), 100))
        v[_L2] = _float_value(_float_or(_host_value(e, finals, "l2_regularization"), 0.0))
        # max_bins bins a feature for the values that are present: max_bins - 1 borders
        v[_BORDER_COUNT] = _int_value(max(_int_or(_host_value(e, finals, "max_bins"), 255) - 1, 1))
        v[_BOOTSTRAP] = _text("No")
        v[_GROW] = _text("Lossguide")
        v[_MAX_LEAVES] = _int_value(_SK_NO_LIMIT if _is_none(leaves) else _int_or(leaves, 31))
        # (lane w1089b) a split must have a gain above 0, scikit-learn's own test (splitting.pyx: `gain >
        # self.min_gain_to_split`, 0 here), for every fit and not the constrained ones alone: without it the best-first
        # searcher split leaves that no split improves until the leaf budget or the depth ended it
        v[_GAIN] = _float_value(0.0)
        # scikit-learn's baseline prediction: the loss's optimal constant (Poisson: the log of the mean target; more
        # than two classes: the log of each class's share)
        v[_BFA] = _bool_value(True)
        var mono = _host_value(e, finals, "monotonic_cst")
        if not _is_none(mono):
            v[_MONO] = mono.copy()
        var inter = _host_value(e, finals, "interaction_cst")
        if _is(inter, "pairwise") or _is(inter, "no_interactions"):
            # (lane w1049) the two words name groups over EVERY feature, a count only the fit knows: one group of
            # column 0 stands here, so the learner's checks and settings of an interaction-constrained fit are this
            # fit's (R6, R7, the grow policy and the score), and the fit writes the word's own groups in its place
            v[_INTER] = _text("[[0]]")
        elif not _is_none(inter):
            v[_INTER] = inter.copy()
    var leaf = _sk_leaf_count(_host_value(e, finals, "min_samples_leaf"))
    v[_SCORE] = _text("L2")
    if _sk_rows_rule(e, finals):
        # (lane w1056, audit w1056a) scikit-learn's bounded search: the search plane is the summed Hessian of the loss
        # ("NewtonL2"; under the squared error a row's Hessian is its weight), and the summed weight where the Hessian
        # is 1 ("L2": the losses of a solved leaf). A bounded split need not improve either: the gain above 0 every
        # HistGradientBoosting fit asks for is set above. Nothing here for a fit without a constraint
        if not _sk_solved_leaves(loss):
            v[_SCORE] = _text("NewtonL2")
    if leaf > 1.0:
        # under the first-order score each row enters a child's bound with its weight: the row count unweighted
        v[_HESSIAN] = _float_value(leaf)
    v[_NAN_MODE] = _text("Max")
    v[_STRENGTH] = _float_value(0.0)
    # scikit-learn keeps every tree an early-stopped fit grew: never truncated to the best iteration
    v[_USE_BEST] = _bool_value(False)
    var stop = _host_value(e, finals, "n_iter_no_change")
    var early = not _is_none(stop)
    if family == _SK_HGB:
        var mode = _host_value(e, finals, "early_stopping")
        early = early and (_is(mode, "auto") or (mode.kind == SCHEMA_VALUE_BOOL and mode.number != 0.0))
    if early:
        v[_OD_TYPE] = _text(_sk_od(e, family, classifier, loss))
        v[_OD_PVALUE] = _float_value(_float_or(_host_value(e, finals, "tol"), 1e-4 if family == _SK_GB else 1e-7))
        v[_OD_WAIT] = _int_value(_sk_stop_wait(_int_or(stop, 10), v[_N_EST].number))
    v[_BOOSTING] = _text("Plain")
    return v^


def _sk_bounded(v: SchemaValue, high: Float64) -> Float64:
    """A number in [0, high] as given, 0 for any value the schema's range check refuses."""
    var x = _float_or(v, 0.0)
    return x if x >= 0.0 and x <= high else 0.0


def _sk_words(e: SchemaEstimator, finals: List[SchemaValue], mut words: List[Float64]):
    """`GBDT_SK_WORDS` words of the four scikit-learn classes, appended after the config (the packer: total). A value
    out of its range packs one the member's NEW accepts: scikit-learn constructs with any value and refuses at the fit
    (the schema's own range texts, stage fit), so NEW never sees it (a ccp_alpha of -1 was refused at construction)."""
    var family = _sk_family(e)
    var mf_value = 0.0
    var form = _sk_max_features(_host_value(e, finals, "max_features"), mf_value)
    words.append(Float64(max(form, 0)))
    words.append(mf_value)
    var stop = _host_value(e, finals, "n_iter_no_change")
    words.append(0.0 if _is_none(stop) else Float64(max(_int_or(stop, 0), 0)))
    var vfrac = _host_value(e, finals, "validation_fraction")
    if _is_none(vfrac):
        words.append(0.0)
    elif vfrac.kind == SCHEMA_VALUE_INT:
        words.append(-max(vfrac.number, 1.0))
    else:
        var part = _float_or(vfrac, 0.1)
        words.append(part if part > 0.0 and part < 1.0 else 0.1)
    var early = 1.0 if not _is_none(stop) else 0.0
    if family == _SK_HGB:
        var mode = _host_value(e, finals, "early_stopping")
        if _is(mode, "auto"):
            early = 2.0
        elif mode.kind == SCHEMA_VALUE_BOOL:
            early = mode.number
    words.append(early)
    words.append(Float64(family))
    words.append(_sk_leaf_count(_host_value(e, finals, "min_samples_leaf")))
    words.append(_sk_bounded(_host_value(e, finals, "min_weight_fraction_leaf"), 0.5) if family == _SK_GB else 0.0)
    # lane w706: the GradientBoosting pair's min_impurity_decrease (HistGradientBoosting has none)
    words.append(_sk_bounded(_host_value(e, finals, "min_impurity_decrease"), 1.7976931348623157e308)
        if family == _SK_GB else 0.0)
    # lane w707: ccp_alpha (the GradientBoosting pair's; HistGradientBoosting has none) and warm_start (all four)
    words.append(_sk_bounded(_host_value(e, finals, "ccp_alpha"), 1.7976931348623157e308) if family == _SK_GB else 0.0)
    words.append(1.0 if _host_value(e, finals, "warm_start").number != 0.0 else 0.0)
    # lane w1049: GradientBoostingRegressor(loss='huber')'s level, its `alpha` (0: any other loss)
    var huber = 0.0
    if family == _SK_GB and e.kind == GBDT_KIND_REGRESSOR and _is(_host_value(e, finals, "loss"), "huber"):
        huber = _float_or(_host_value(e, finals, "alpha"), 0.9)
        if not (huber > 0.0 and huber < 1.0):
            huber = 0.9
    words.append(huber)
    # lane w1049: min_samples_split and min_samples_leaf given as fractions of the rows (the GradientBoosting pair's;
    # 0: a count, or the other family), resolved against the fit's rows
    var split_fraction = 0.0
    var leaf_fraction = 0.0
    if family == _SK_GB:
        var split = _host_value(e, finals, "min_samples_split")
        if _sk_split_fraction(split):
            split_fraction = split.number
        var leaf = _host_value(e, finals, "min_samples_leaf")
        if not _sk_count(leaf) and leaf.kind == SCHEMA_VALUE_FLOAT and leaf.number > 0.0 and leaf.number < 1.0:
            leaf_fraction = leaf.number
    words.append(split_fraction)
    words.append(leaf_fraction)
    # lane w1049: HistGradientBoosting's interaction_cst given as a word (0: none or the groups themselves, 1
    # 'pairwise', 2 'no_interactions')
    var inter_word = 0.0
    if family == _SK_HGB:
        var inter = _host_value(e, finals, "interaction_cst")
        if _is(inter, "pairwise"):
            inter_word = Float64(GBDT_SK_INTER_PAIRWISE)
        elif _is(inter, "no_interactions"):
            inter_word = Float64(GBDT_SK_INTER_SINGLE)
    words.append(inter_word)
    # lane w1049: HistGradientBoostingClassifier's class_weight (0 None, 1 'balanced')
    var balanced = 0.0
    if family == _SK_HGB and e.kind == GBDT_KIND_HIST_CLASSIFIER and _is(_host_value(e, finals, "class_weight"),
                                                                           "balanced"):
        balanced = 1.0
    words.append(balanced)
    # lane w1068: HistGradientBoosting's scoring (0 'loss', else the scorer's code + 1; a value the checks refuse is 0)
    var scoring = 0
    if family == _SK_HGB:
        scoring = max(_sk_scoring_word(e.kind == GBDT_KIND_HIST_CLASSIFIER, _host_value(e, finals, "scoring")), 0)
    words.append(Float64(scoring))
    # lane w1070: HistGradientBoosting's categorical_features: the value's form (its items are the feature-list
    # tail's, `_sk_categorical_tail`); 0 for a value its check refuses, and for the other family. Before the init
    # word, which stays the last (gbdt/gbdt_sk_words.mojo)
    var cat_form = _sk_categorical(_host_value(e, finals, "categorical_features")) if family == _SK_HGB else 0
    words.append(Float64(max(cat_form, 0)))
    # lane w1089b: a make_scorer's options (the other family has no scoring: the row's own)
    _sk_scorer_words(_host_value(e, finals, "scoring") if family == _SK_HGB else _none(), words)
    # lane w1072: the GradientBoosting pair's init=<an estimator>, its state's handle as its bits (0: none), the last word
    var start = Int64(0)
    if family == _SK_GB:
        var init = _host_value(e, finals, "init")
        if init.kind == SCHEMA_VALUE_ESTIMATOR and len(init.handles) > 0:
            start = init.handles[0]
    words.append(bitcast[DType.float64](start))


def _sk_categorical_tail(e: SchemaEstimator, finals: List[SchemaValue], mut words: List[Float64]):
    """(lane w1070) NEW's feature-list tail of a HistGradientBoosting class given categorical_features
    (`_feature_lists`' layout: the C words, then C, then H = 0): the column indices, the mask's 0 / 1 words, or one
    MEMBER_COLUMN_BY_NAME a column name (a column no table has: the fit writes the names' own columns,
    core/member_fit_names.mojo). The member resolves them against each fit's X (gbdt/gbdt_member.mojo
    `_sk_set_columns`). A mask without a set flag packs ONE item, its length, which the fit holds against X's width
    (scikit-learn's refusal of a mask of another shape). Total: a refused value, None and 'from_dtype' pack no item
    (the tail `_feature_lists` packs for them)."""
    var value = _host_value(e, finals, "categorical_features")
    var form = _sk_categorical(value)
    var count = 0
    if form == _SK_CAT_MASK_NONE:
        count = 1
        words.append(Float64(len(value.numbers)))
    elif form == _SK_CAT_NAMES:
        count = len(value.texts)
        for _ in range(count):  # small-loop(the column names of one parameter value)
            words.append(Float64(MEMBER_COLUMN_BY_NAME))
    elif form == _SK_CAT_INDICES or form == _SK_CAT_MASK:
        count = len(value.numbers)
        for k in range(count):  # small-loop(the items of one parameter value)
            words.append(value.numbers[k])
    words.append(Float64(count))
    words.append(0.0)


# ---------------------------------------------------------------- the split constraints (DOOR:254-438)


def _scan_int_text(text: String, name: String, mut values: List[Int], mut offsets: List[Int]) raises:
    """DOOR:254 `_scan_int_text`, word for word: the integers of a constraint given as text, and the index at which
    each bracketed group starts."""
    var bytes = text.as_bytes()
    var n = len(bytes)
    var k = 0
    var in_group = False
    while k < n:  # small-loop(the characters of one parameter string)
        var ch = Int(bytes[k])
        if ch == 32 or ch == 44 or ch == 40 or ch == 41:
            k += 1
        elif ch == 91:
            if not (in_group and len(offsets) > 0 and offsets[len(offsets) - 1] == len(values)):
                offsets.append(len(values))
            in_group = True
            k += 1
        elif ch == 93:
            in_group = False
            k += 1
        elif ch == 45 or ch == 43 or (ch >= 48 and ch <= 57):
            var negative = ch == 45
            if ch == 45 or ch == 43:
                k += 1
            if k >= n or Int(bytes[k]) < 48 or Int(bytes[k]) > 57:
                raise Error("ValueError: mojolearn: " + name + " given as text must hold integers, got " + text)
            var x = 0
            while k < n and Int(bytes[k]) >= 48 and Int(bytes[k]) <= 57:  # small-loop(the digits of one integer)
                x = x * 10 + (Int(bytes[k]) - 48)
                if x > 1000000000:
                    raise Error("ValueError: mojolearn: " + name + " holds an integer that is too large")
                k += 1
            values.append(-x if negative else x)
        else:
            raise Error("ValueError: mojolearn: " + name + " given as text must hold integers, got " + text)


def _constraint_feature(key: SchemaValue, what: String) raises -> Int:
    """DOOR:295 `_constraint_feature` with no X (`resolve` False): an integer is the index. (Lane w1056) A column name
    has no index before a fit: it stands as MEMBER_COLUMN_BY_NAME, a column no table has, and the fit writes the name's
    own column in its place from its feature names (core/member_fit_names.mojo); a fit the names do not reach refuses
    it in words (gbdt/gbdt_member.mojo `_named_constraints`). It stood as column 0, which a fit that missed the refusal
    would have constrained. (lane w1089) A name in an interaction group is resolved the same way (it was refused)."""
    if key.kind == SCHEMA_VALUE_TEXT:
        return MEMBER_COLUMN_BY_NAME
    if key.kind != SCHEMA_VALUE_INT:
        raise Error("TypeError: " + what + " takes column indices or column names, got " + _repr(key))
    var index = Int(key.integer)
    if index < 0:
        raise Error("ValueError: mojolearn: " + what + " column indices must be nonnegative, got " + _repr(key))
    return index


def _constraint_sign(value: SchemaValue) raises -> Int:
    """DOOR:322."""
    var x = _parsed_real(value)
    if x == 1.0:
        return 1
    if x == -1.0:
        return -1
    if x == 0.0:
        return 0
    raise Error("ValueError: mojolearn: monotone_constraints entries must be -1, 0 or 1, got " + _repr(value))


def _constraint_request(mono: SchemaValue, inter: SchemaValue, reg_alpha: Float64, max_delta_step: Float64,
                        monotone_penalty: Float64) raises -> SplitConstraintsRequest:
    """DOOR:335 `gbdt_constraint_request` over the C value forms (module note), names standing as a column no table
    has (`_constraint_feature`)."""
    var r = SplitConstraintsRequest()
    r.reg_alpha = reg_alpha
    r.max_delta_step = max_delta_step
    r.monotone_penalty = monotone_penalty
    if not _is_none(mono):
        if mono.kind == SCHEMA_VALUE_TEXT:
            var signs = List[Int]()
            var unused = List[Int]()
            _scan_int_text(mono.text, "monotone_constraints", signs, unused)
            r.monotone_length = len(signs)
            for i in range(len(signs)):  # small-loop(the signs of the text form)
                if signs[i] < -1 or signs[i] > 1:
                    raise Error("ValueError: mojolearn: monotone_constraints entries must be -1, 0 or 1, got " + String(signs[i]))
                if signs[i] != 0:
                    r.monotone_features.append(i)
                    r.monotone_signs.append(signs[i])
        elif mono.kind == SCHEMA_VALUE_DICT:
            var keys = _items(mono)
            var n = len(keys)
            for i in range(n):  # small-loop(the constrained features of the dict form)
                var at = i if len(mono.keys) > 0 else n + i
                var sign = _constraint_sign(_whole_value(mono.numbers[at]))
                var feature = _constraint_feature(keys[i], "monotone_constraints")
                if sign != 0:
                    r.monotone_features.append(feature)
                    r.monotone_signs.append(sign)
        else:
            var listed = _items(mono)
            r.monotone_length = len(listed)
            for i in range(len(listed)):  # small-loop(the signs given by position)
                var sign = _constraint_sign(listed[i])
                if sign != 0:
                    r.monotone_features.append(i)
                    r.monotone_signs.append(sign)
    if not _is_none(inter):
        if inter.kind == SCHEMA_VALUE_TEXT and len(inter.texts) > 0:
            # (lane w1089) one flat list of names holds no group: it was read as an empty text, no constraint at all
            raise Error("TypeError: interaction_constraints takes a list of groups, each a list of column indices or "
                + "column names, got the group " + _repr(_text(inter.texts[0])))
        if member_value_nested(inter):
            # (lane w1089) the groups as lists, of any sizes and by index or by name; as a list of lists reached here
            # from a caller's language it was refused ("object is not iterable")
            var nested = member_listed_groups(inter, "interaction_constraints")
            for g in range(len(nested)):  # small-loop(the interaction groups)
                if len(nested[g]) == 0:
                    continue
                if len(r.group_offsets) == 0:
                    r.group_offsets.append(0)
                for m in range(len(nested[g])):  # small-loop(one group's features)
                    r.group_features.append(_constraint_feature(nested[g][m], "interaction_constraints"))
                r.group_offsets.append(len(r.group_features))
        elif inter.kind == SCHEMA_VALUE_TEXT:
            var members = List[Int]()
            var starts = List[Int]()
            _scan_int_text(inter.text, "interaction_constraints", members, starts)
            for g in range(len(starts)):  # small-loop(the groups of the text form)
                var first = starts[g]
                var last = starts[g + 1] if g + 1 < len(starts) else len(members)
                if last == first:
                    continue
                if len(r.group_offsets) == 0:
                    r.group_offsets.append(0)
                for m in range(first, last):  # small-loop(one group's features)
                    if members[m] < 0:
                        raise Error("ValueError: mojolearn: interaction_constraints column indices must be nonnegative")
                    r.group_features.append(members[m])
                r.group_offsets.append(len(r.group_features))
        else:
            var groups = _items(inter)
            for g in range(len(groups)):  # small-loop(the interaction groups)
                ref group = groups[g]
                if group.kind == SCHEMA_VALUE_TEXT or group.kind == SCHEMA_VALUE_DICT:
                    raise Error("TypeError: interaction_constraints takes a list of groups, each a list of "
                        + "column indices or column names, got the group " + _repr(group))
                var listed = _items(group)
                if len(listed) == 0:
                    continue
                if len(r.group_offsets) == 0:
                    r.group_offsets.append(0)
                for m in range(len(listed)):  # small-loop(one group's features)
                    r.group_features.append(_constraint_feature(listed[m], "interaction_constraints"))
                r.group_offsets.append(len(r.group_features))
    return r^


def _constraint_scalar(v: SchemaValue, name: String) raises -> Float64:
    """DOOR:416: None is 0, else a finite nonnegative real a float32 holds."""
    if _is_none(v):
        return 0.0
    var x = _parsed_real(v)
    if not isfinite(x) or not (x >= 0.0 and x <= GBDT_F32_MAX):
        raise Error("ValueError: mojolearn: " + name + " must be a finite nonnegative number or None, got " + _repr(v))
    return x


def _constraint_real(v: SchemaValue, name: String) raises -> Float64:
    """DOOR:429: None is 0, else any finite real a float32 holds."""
    if _is_none(v):
        return 0.0
    var x = _parsed_real(v)
    if not isfinite(x) or not (x >= -GBDT_F32_MAX and x <= GBDT_F32_MAX):
        raise Error("ValueError: mojolearn: " + name + " must be a finite number or None, got " + _repr(v))
    return x


@always_inline
def _step_limit(max_delta_step: Float64) -> Float64:
    """DOOR:487: at or below 0 is no limit, sent as 0."""
    if max_delta_step > 0.0:
        return max_delta_step
    return 0.0


comptime _CONSTRAINT_NONE = 0
comptime _CONSTRAINT_SHAPED = 1
comptime _CONSTRAINT_MONOTONE = 2
#: (lane w1074) rsm below 1 and no constraint: the constrained search for its per-leaf feature rows alone, so the
#: grow policy resolves as a constrained fit's and no rule on the loss, the score or the leaves is asked
comptime _CONSTRAINT_DRAW = 3


def _request_kind(r: SplitConstraintsRequest) -> Int:
    if len(r.monotone_features) > 0:
        return _CONSTRAINT_MONOTONE
    if r.constrains():
        return _CONSTRAINT_SHAPED
    if r.draws():
        return _CONSTRAINT_DRAW
    return _CONSTRAINT_NONE


def _rsm_share(v: List[SchemaValue]) -> Float64:
    """CatBoost's rsm as the share the fit draws: 1 for None and for a value the schema's range refuses (the refusal
    is the schema's own, at its stage)."""
    ref rsm = v[_RSM]
    if _real(rsm) and rsm.number > 0.0 and rsm.number < 1.0:
        return rsm.number
    return 1.0


def _mono_method_code(how: SchemaValue) -> Int:
    """LightGBM's monotone_constraints_method as the learner's code. (lane w1074c) The word GIVEN, any of the three, is
    LightGBM's method whole, its own term included ('basic' given: MONOTONE_METHOD_BASIC_NAMED); None, and a word R36
    refuses, is MONOTONE_METHOD_BASIC: the search and the bits a monotone fit had before the word was read."""
    if _is(how, "intermediate"):
        return MONOTONE_METHOD_INTERMEDIATE
    if _is(how, "advanced"):
        return MONOTONE_METHOD_ADVANCED
    if _is(how, "basic"):
        return MONOTONE_METHOD_BASIC_NAMED
    return MONOTONE_METHOD_BASIC


# (lane w1074b) `_draw_refusals` stood here: lane w1074's four refusals of rsm below 1 (grow_policy='SymmetricTree',
# use_pointwise_searcher, boosting_type='Ordered', the losses the non-symmetric trees are not grown for). Each is
# served: a symmetric tree draws its features once a level (methods/greedy_subsets_searcher/split_feature_draw.mojo,
# THE RULE), in the greedy and the pointwise searcher and under Ordered boosting, on every loss those grow, feature
# combinations included.


def _symmetric_monotone(r: SplitConstraintsRequest, grow: SchemaValue, how: SchemaValue) -> Bool:
    """(lane w1089d) Whether the request is monotone constraints for SYMMETRIC trees, which CatBoost's rule serves
    (gbdt/methods/greedy_subsets_searcher/isotonic_body.mojo, THE RULE): grow_policy given as 'SymmetricTree', signs,
    and none of the Depthwise and Lossguide learner's other constraints (interaction_constraints, reg_alpha,
    max_delta_step, monotone_penalty, monotone_constraints_method `how`). The learner's own test is
    `TSplitConstraints.symmetric_monotone`. Once per hook call."""
    return (_is(grow, "SymmetricTree") and len(r.monotone_features) > 0 and r.group_count() == 0
            and not (r.reg_alpha > 0.0) and not (r.max_delta_step > 0.0) and not (r.monotone_penalty > 0.0)
            and _is_none(how) and not r.sets and not r.rows_rule)


def _grow_resolved(grow: SchemaValue, kind: Int) -> SchemaValue:
    """DOOR:513. (lane w1074b) rsm below 1 alone leaves an unset grow_policy at CatBoost's default, 'SymmetricTree',
    whose levels draw; lane w1074 resolved it to 'Depthwise'."""
    if not _is_none(grow):
        return grow.copy()
    if kind != _CONSTRAINT_NONE and kind != _CONSTRAINT_DRAW:
        return _text("Depthwise")
    return _text("SymmetricTree")


def _score_resolved(score: SchemaValue, loss: SchemaValue, grow: SchemaValue, kind: Int) -> SchemaValue:
    """DOOR:523."""
    if not _is_none(score):
        return score.copy()
    # ((lane w1089d) monotone constraints on symmetric trees score as every symmetric tree does, CatBoost's default
    # Cosine: the Newton default below is the Depthwise and Lossguide learner's, whose value bounds are Newton steps)
    if ((kind == _CONSTRAINT_MONOTONE and not _is(grow, "SymmetricTree")) or _is(loss, "lambdarank")
            or _is(loss, "rank_xendcg") or _is(grow, "Lossguide")):
        return _text("NewtonL2")
    return _text("Cosine")


def _search_facts(v: List[SchemaValue], grow: SchemaValue, score: SchemaValue) -> GbdtSearchFacts:
    """DOOR:204 `_validate_search_options`' facts (the texts built only on a refusal, as the door does)."""
    ref rs = v[_STRENGTH]
    return GbdtSearchFacts(_truthy(v[_POINTWISE]), _is(grow, "SymmetricTree"), _repr(grow),
        _is(score, "L2") or _is(score, "NewtonL2") or _pointwise_score(score), _repr(score), _is_none(rs), _parsed_real(rs),
        schema_float_repr(_parsed_real(rs)), _CATBOOST_RANDOM_STRENGTH, _LEGACY_RANDOM_STRENGTH)


def _ordered_facts(v: List[SchemaValue], grow: SchemaValue, score: SchemaValue) -> GbdtOrderedFacts:
    ref loss = v[_LOSS]
    return GbdtOrderedFacts(_is(grow, "SymmetricTree"), _in(loss, _multi_output_losses()),
        _in(loss, _multi_regression_losses()), _in(loss, _querywise_losses()),
        _is(score, "Cosine") or _is(score, "NewtonCosine"), _is(v[_METHOD], "Exact"), _truthy(v[_POINTWISE]),
        _str(loss), _repr(loss), _str(score))


# ---------------------------------------------------------------- R1-R36: the constructor's refusals (DOOR:1839)


def _gbdt_check_constraints(v: List[SchemaValue], constraints: SplitConstraintsRequest, monotone: Bool,
                            symmetric: Bool, score: SchemaValue, rows_rule: Bool) raises:
    """R36, DOOR:1750 `_gbdt_check_constraints`, in its order and words. `rows_rule`: `gbdt_store`'s."""
    ref how = v[_MONO_METHOD]
    if not _is_none(how):
        # (lane w1074) LightGBM's two other methods are served (methods/greedy_subsets_searcher/
        # leafwise_score_body.mojo, "LIGHTGBM'S INTERMEDIATE AND ADVANCED METHODS"). (lane w1074c) The default is
        # None, so 'basic' is a word given like the two others: LightGBM's 'basic', read with monotone_constraints
        # only (it was the default's own value, taken with or without them)
        if not (_is(how, "basic") or _is(how, "intermediate") or _is(how, "advanced")):
            raise Error("ValueError: mojolearn: monotone_constraints_method must be 'basic', 'intermediate' or "
                + "'advanced', got " + _repr(how))
        if not monotone:
            raise Error("ValueError: mojolearn: monotone_constraints_method is read only with "
                + "monotone_constraints; without them it would be accepted and ignored")
    if constraints.monotone_penalty > 0.0 and not monotone:
        raise Error("ValueError: mojolearn: monotone_penalty is read only with monotone_constraints; without "
            + "them it would be accepted and ignored")
    ref pos_weight = v[_POS_WEIGHT]
    if not _is_none(pos_weight):
        var w = _parsed_real(pos_weight)
        if not isfinite(w) or not (w > 0.0 and w <= GBDT_F32_MAX):
            raise Error("ValueError: mojolearn: scale_pos_weight must be a finite number above 0 or None, got " + _repr(pos_weight))
        if not _is(v[_LOSS], "Logloss"):
            raise Error("ValueError: mojolearn: scale_pos_weight weights the positive class of a binary "
                + "classification and requires loss_function='Logloss', got loss_function=" + _repr(v[_LOSS]))
        if not _is_none(v[_CLASS_WEIGHTS]):
            raise Error("ValueError: mojolearn: scale_pos_weight and class_weights are two spellings of the class "
                + "weights; give one of them (class_weights=[1.0, scale_pos_weight])")
    if not constraints.constrains():
        # none, or the draw alone (rsm below 1), which every grow policy serves
        return
    ref method = v[_METHOD]
    if symmetric and _symmetric_monotone(constraints, v[_GROW], how):
        # (lane w1089d) monotone constraints on symmetric trees, CatBoost's rule: every candidate of a level scored
        # with its leaf values projected onto the constraint, and every leaf estimate projected
        # (gbdt/methods/greedy_subsets_searcher/isotonic_body.mojo). What CatBoost refuses is refused in its words
        # (Q12 and Q16 of the lane's probes, catboost 1.2.10); what the symmetric trainer does not carry is refused by
        # name here, before a fit, and again by the fit's admission (`TSplitConstraints.check_symmetric_fit`)
        ref loss = v[_LOSS]
        if _is(loss, "MultiClass") or _is(loss, "MultiClassOneVsAll"):
            raise Error("ValueError: mojolearn: Monotone constraints is unsupported for multiclass.")
        if _is(method, "Exact"):
            raise Error("ValueError: mojolearn: Monotone constraints are unsupported for Exact leaves estimation method.")
        if not symmetric_monotone_loss(_str(loss)):
            raise Error("NotImplementedError: mojolearn: monotone_constraints with grow_policy='SymmetricTree' support "
                + "CatBoost's losses, not 'lambdarank' or 'rank_xendcg', got loss_function=" + _repr(loss))
        # ((lane w1089g) the method left unset is each loss's own, 'Gradient' for MAE, Quantile and MAPE, whose own is
        # 'Exact': gbdt/gbdt_config_run.mojo `gbdt_apply_constraints`)
        if not _is_none(method) and not (_is(method, "Newton") or _is(method, "Gradient")):
            raise Error("ValueError: mojolearn: monotone_constraints with grow_policy='SymmetricTree' require "
                + "leaf_estimation_method 'Newton' or 'Gradient' (None resolves to the loss's own of the two), got "
                + _repr(method))
        # ((lane w1089g) both serve every loss but the ranking ones, and Ordered alone MultiRMSE)
        if not symmetric_monotone_searcher(_str(loss), _is(v[_BOOSTING], "Ordered"), _truthy(v[_POINTWISE])):
            raise Error("NotImplementedError: mojolearn: monotone_constraints with grow_policy='SymmetricTree' and a "
                + "ranking loss run boosting_type='Plain' with the default searcher, and 'MultiRMSE' the default "
                + "searcher; leave use_pointwise_searcher out, and boosting_type='Ordered' with a ranking loss")
        return
    if symmetric:
        raise Error("ValueError: mojolearn: monotone_constraints, interaction_constraints, reg_alpha and "
            + "max_delta_step require grow_policy='Depthwise' or 'Lossguide' (the constrained "
            + "learner chooses one split per leaf); got grow_policy='SymmetricTree'. Leave "
            + "grow_policy unset (None resolves to 'Depthwise' with these parameters)")
    if not _is_none(method) and not (_is(method, "Newton") or _is(method, "Gradient")):
        raise Error("ValueError: mojolearn: monotone_constraints, interaction_constraints, reg_alpha and "
            + "max_delta_step require leaf_estimation_method 'Newton' or 'Gradient' (None "
            + "resolves to 'Newton'), got " + _repr(method))
    if monotone and not rows_rule:
        if not (_is(score, "NewtonL2") or _is(score, "NewtonCosine")):
            raise Error("ValueError: mojolearn: monotone_constraints requires score_function 'NewtonL2' or "
                + "'NewtonCosine' (the value bounds are Newton steps), got " + _repr(score)
                + "; leave score_function unset (it resolves to 'NewtonL2') or pass one of the two")
        if not _is_none(method) and not _is(method, "Newton"):
            raise Error("ValueError: mojolearn: monotone_constraints requires leaf_estimation_method 'Newton' "
                + "(None resolves to it), got " + _repr(method))
    if constraints.reg_alpha > 0.0:
        ref iters = v[_ITERS]
        if not _is_none(iters) and _py_int(iters) != 1:
            raise Error("ValueError: mojolearn: reg_alpha requires leaf_estimation_iterations=1 (the one-step soft "
                + "threshold; None resolves to 1), got " + _repr(iters))


def _loss_parameter(loss: SchemaValue) -> Tuple[String, Int]:
    """The one parameter CatBoost's loss text takes for `loss` and its place among the learner's values; ("", -1) for a
    loss with none. The learner's readers of them: gbdt/options/loss_description.mojo `kernel_alpha`,
    `get_logloss_border`; the CPU column's gbdt/mojolearn_gbdt_host_run.mojo `_resolve_pointwise_loss`."""
    if _is(loss, "Quantile") or _is(loss, "LogLinQuantile") or _is(loss, "Expectile"):
        return (String("alpha"), _LOSS_ALPHA)
    if _is(loss, "Lq"):
        return (String("q"), _LOSS_Q)
    if _is(loss, "Huber"):
        return (String("delta"), _LOSS_DELTA)
    if _is(loss, "Tweedie"):
        return (String("variance_power"), _LOSS_POWER)
    if _is(loss, "Logloss"):
        return (String("border"), _LOSS_BORDER)
    return (String(""), -1)


def _loss_text_read(mut v: List[SchemaValue], validate: Bool) raises:
    """GradientBoosting's `loss_function` as CatBoost writes it (lane w1057): the loss's name, then ':' and its
    parameters as name=value, separated by ';'. v[_LOSS] becomes the name alone and the parameter its own place among
    the learner's values. `validate` False: total, a part that does not read is left out. A parameter the loss does not
    have is refused by name (lane w848: it was accepted and ignored). Once per hook call."""
    if v[_LOSS].kind != SCHEMA_VALUE_TEXT:
        return  # (`gbdt_store` R1 refuses it)
    var text = v[_LOSS].text.copy()
    var cut = text.find(":")
    if cut < 0:
        return
    v[_LOSS] = _text(gbdt_loss_base(text))
    if not _in(v[_LOSS], _losses()):
        return  # R1 refuses the name first
    var shown = "loss_function=" + _repr(_text(text))
    var takes = _loss_parameter(v[_LOSS])
    var parts = String(text[byte=cut + 1:text.byte_length()]).split(";")
    for k in range(len(parts)):  # small-loop(the loss's written parameters: one)
        var part = String(parts[k])
        var eq = part.find("=")
        if eq < 1 or eq + 1 >= part.byte_length():
            if validate:
                raise Error("ValueError: mojolearn: " + shown + " is not a loss and its parameters: write "
                    + "'<loss>:<name>=<value>', several separated by ';'")
            continue
        var name = String(part[byte=0:eq])
        var given = String(part[byte=eq + 1:part.byte_length()])
        if name != takes[0]:
            if validate:
                raise Error("ValueError: mojolearn: " + shown + ": " + v[_LOSS].text + " takes no parameter '" + name
                    + "'" + ("; it takes '" + takes[0] + "'" if takes[1] >= 0 else String("; it takes none")))
            continue
        if validate and not _is_none(v[takes[1]]):
            raise Error("ValueError: mojolearn: " + shown + " gives '" + name + "' twice")
        var parsed = schema_parse_float(given)
        if not parsed.ok:
            if validate:
                raise Error("ValueError: mojolearn: " + shown + ": " + name + " must be a number, got '" + given + "'")
            continue
        var x = parsed.number
        # the ranges CatBoost documents (Lq's q, Tweedie's variance_power); the rest finite and not negative, the
        # learner's word for a parameter that is not given
        var range_words = String("")
        if takes[1] == _LOSS_Q and not (x >= 1.0 and isfinite(x)):
            range_words = String("at least 1")
        elif takes[1] == _LOSS_POWER and not (x > 1.0 and x < 2.0):
            range_words = String("above 1 and below 2")
        elif not (x >= 0.0 and isfinite(x)):
            range_words = String("a finite number of at least 0")
        if range_words.byte_length() > 0:
            if validate:
                raise Error("ValueError: mojolearn: " + shown + ": " + name + " must be " + range_words)
            continue
        v[takes[1]] = _float_value(x)


def _eval_metric_words(given: SchemaValue, loss: SchemaValue) raises -> String:
    """GradientBoosting's `eval_metric` (lane w1068) as the config's words (gbdt/targets/pfound_metric.mojo
    `pfound_words`), empty for None: the metric of the held-out queries in place of the loss's own, by CatBoost's name
    and in its text, 'PFound' or 'PFound:top=<positions>;decay=<probability>' (either parameter, CatBoost's defaults
    -1 and 0.85). Anything else is refused by name, and a loss that has no held-out queries. Once per hook call."""
    if _is_none(given):
        return String("")
    var shown = "ValueError: mojolearn: eval_metric=" + _repr(given)
    var served = (" is not served: write 'PFound' or 'PFound:top=<positions>;decay=<probability>', or None for the "
        + "loss's own metric")
    if given.kind != SCHEMA_VALUE_TEXT or gbdt_loss_base(given.text) != "PFound":
        raise Error(shown + served)
    if not _in(loss, _querywise_losses()) or _is(loss, "QuerySoftMax"):
        raise Error(shown + " ranks the held-out queries of a loss_function that takes them: 'QueryRMSE', 'PairLogit', "
            + "'YetiRank', 'lambdarank' or 'rank_xendcg', not " + _repr(loss))
    var top = -1
    var decay = Float32(0.85)
    var cut = given.text.find(":")
    if cut < 0:
        return pfound_words(top, decay)
    var seen: List[Bool] = [False, False]
    var parts = String(given.text[byte=cut + 1:given.text.byte_length()]).split(";")
    for k in range(len(parts)):  # small-loop(the metric's written parameters: two)
        var part = String(parts[k])
        var eq = part.find("=")
        if eq < 1 or eq + 1 >= part.byte_length():
            raise Error(shown + served)
        var name = String(part[byte=0:eq])
        var text = String(part[byte=eq + 1:part.byte_length()])
        var which = 0 if name == "top" else (1 if name == "decay" else -1)
        if which < 0:
            raise Error(shown + ": PFound takes no parameter '" + name + "'; it takes 'top' and 'decay'")
        if seen[which]:
            raise Error(shown + " gives '" + name + "' twice")
        seen[which] = True
        var parsed = schema_parse_float(text)
        var x = parsed.number
        if which == 0:
            var whole = parsed.ok and (x == -1.0 or (x >= 1.0 and x <= 2147483647.0))
            if whole:
                top = Int(x)
                whole = Float64(top) == x
            if not whole:
                raise Error(shown + ": top must be -1 (every position) or a whole number of at least 1")
        else:
            if not parsed.ok or not (x >= 0.0 and x <= 1.0):
                raise Error(shown + ": decay must be a number from 0 to 1")
            decay = Float32(x)
    return pfound_words(top, decay)


def _ctr_list(v: SchemaValue, name: String) raises -> List[String]:
    """simple_ctr / combinations_ctr / per_feature_ctr as the list of its descriptions: None is an empty list (unset),
    one string is one description; anything else is refused in CatBoost's words, and an empty list, on which its trainer crashes, in ours
    (Q36 of w1089's probes)."""
    var out = List[String]()
    if _is_none(v):
        return out^
    if v.kind == SCHEMA_VALUE_TEXT:
        if len(v.texts) > 0:
            return v.texts.copy()
        out.append(v.text.copy())
        return out^
    if (v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY) and len(v.numbers) == 0:
        raise Error("ValueError: mojolearn: " + name + " is an empty list; give at least one description, such as "
            + "'Borders:TargetBorderCount=2:Prior=0.5/1', or None for the default ones")
    raise Error("ValueError: mojolearn: " + name + "=" + _repr(v) + ": Not a string; write each description as CatBoost's "
        + "text, such as 'Borders:TargetBorderCount=2:Prior=0.5/1'")


def _ctr_words(v: List[SchemaValue]) raises -> String:
    """The three parameters as the fit's words, "" for three unset ones (gbdt/options/ctr_descriptions.mojo).
    per_feature_ctr is a list alone, as CatBoost's: one string is refused (Q37 of w1089's probes)."""
    ref own = v[_FEATURE_CTR]
    if own.kind == SCHEMA_VALUE_TEXT and len(own.texts) == 0:
        raise Error("ValueError: mojolearn: per_feature_ctr=" + _repr(own) + " is one string; it takes a list of texts, "
            + "'<column index>:<description>' each")
    return ctr_descriptions_words(_ctr_list(v[_SIMPLE_CTR], "simple_ctr"), _ctr_list(v[_COMBO_CTR], "combinations_ctr"),
        _ctr_list(own, "per_feature_ctr"))


def _settings_not_negative(v: List[SchemaValue]) raises:
    """Lane w848 (2026-12-24): a negative number is the learner's word for "not given" (loss_description.mojo
    `make_loss_description`) for od_pvalue, od_wait and leaf_estimation_iterations: it fitted the default without a
    word, so it is refused. Three compares, once per construction."""
    var names = _learner_names()
    var counts: List[Int] = [_OD_PVALUE, _OD_WAIT, _ITERS]
    for i in range(len(counts)):  # small-loop(three settings, once per construction)
        ref value = v[counts[i]]
        if not _is_none(value) and not (_float_or(value, 0.0) >= 0.0):
            raise Error("ValueError: mojolearn: " + names[counts[i]] + " must be >= 0 when given, got " + _str(value))


def gbdt_store(v: List[SchemaValue], sk: Bool = False, rows_rule: Bool = False) raises:
    """The constructor's refusals R1-R36 over the learner's values, in DOOR:1839 `_gbdt_store`'s order and words
    (afam1-c-gbdt-rules.md). Stores nothing: the values are the named state's own. `sk`: the values are one of the
    four scikit-learn classes' (`_sk_learner`), whose two own losses (`_sk_only_loss`) pass R1 and R18. `rows_rule`
    (`_sk_rows_rule`): their constraints run in scikit-learn's bounded search, which carries every loss
    HistGradientBoosting has and counts rows, so the losses of R7 and R23 and the score of R36 are not asked."""
    ref loss = v[_LOSS]
    var sk_loss = sk and _sk_only_loss(loss)
    if not sk_loss and not _in(loss, _losses()):
        if _is(loss, "QueryCrossEntropy"):
            # by design, in CatBoost's words (its CPU training refuses it: Q4 of w1089/probes.txt)
            raise Error("NotImplementedError: mojolearn: loss_function='QueryCrossEntropy': QueryCrossEntropy loss"
                + " function is not supported for CPU learning; the values it takes are " + _LOSSES_REPR)
        raise Error("ValueError: mojolearn: loss_function must be one of " + _LOSSES_REPR + ", got " + _repr(loss))  # R1
    if _is(loss, "Lq") or _is(loss, "Huber") or _is(loss, "Tweedie") or _is(loss, "Expectile"):  # R2 :1858
        var needs = _loss_parameter(loss)
        if _is_none(v[needs[1]]):
            raise Error("ValueError: mojolearn: loss_function=" + _repr(loss) + " requires its parameter " + needs[0]
                + ", as CatBoost does: write '" + _str(loss) + ":" + needs[0] + "=<value>'")
    _settings_not_negative(v)
    var reg_alpha = _constraint_scalar(v[_REG_ALPHA], "reg_alpha")  # R3 :1866
    var max_delta_step = _step_limit(_constraint_real(v[_MAX_DELTA], "max_delta_step"))  # R4 :1867
    var monotone_penalty = _constraint_scalar(v[_MONO_PENALTY], "monotone_penalty")  # R5 :1868
    var constraints = _constraint_request(v[_MONO], v[_INTER], reg_alpha, max_delta_step, monotone_penalty)  # R6
    var monotone = len(constraints.monotone_features) > 0
    # (lane w1074) rsm below 1: the draw at each split selection (lane w1074b: under every grow policy, searcher and
    # boosting type; its one refusal is R35's below)
    constraints.rsm = _rsm_share(v)
    var kind = _request_kind(constraints)
    # ((lane w1089d) monotone constraints on symmetric trees have their own losses and words: R36)
    if kind != _CONSTRAINT_NONE and kind != _CONSTRAINT_DRAW and not rows_rule and not (
            _is(loss, "RMSE") or _is(loss, "Logloss") or _is(loss, "CrossEntropy")) and not _symmetric_monotone(
            constraints, v[_GROW], v[_MONO_METHOD]):
        raise Error("ValueError: mojolearn: monotone_constraints, interaction_constraints, reg_alpha and "  # R7 :1874
            + "max_delta_step support loss_function 'RMSE', 'Logloss' and 'CrossEntropy', got loss_function=" + _repr(loss))
    var grow = _grow_resolved(v[_GROW], kind)
    var symmetric = _is(grow, "SymmetricTree")
    var lightgbm_rank = _is(loss, "lambdarank") or _is(loss, "rank_xendcg")
    var bootstrap = v[_BOOTSTRAP].copy()
    var bootstrap_defaulted = _is_none(bootstrap) and symmetric
    if _is_none(bootstrap) and symmetric:
        bootstrap = _text("No") if lightgbm_rank else _text("Bayesian")
    if not _is_none(bootstrap) and not _in(bootstrap, _bootstrap_types()):  # R8 :1893
        raise Error("ValueError: mojolearn: bootstrap_type must be one of " + _BOOTSTRAP_REPR + ", got " + _repr(bootstrap))
    ref subsample = v[_SUBSAMPLE]
    if _is(bootstrap, "Bayesian") and not _is_none(subsample):  # R9 :1896
        if bootstrap_defaulted:
            raise Error("ValueError: mojolearn: the default bootstrap_type='Bayesian' "
                + "(CatBoost's GPU default) does "
                + "not support subsample; pass bootstrap_type='Bernoulli' "
                + "or 'Poisson' with it")
        raise Error("ValueError: mojolearn: bootstrap_type='Bayesian' does not support "
            + "subsample; it takes bagging_temperature")
    if not _equals_number(v[_BAGGING], 1.0) and not _is(bootstrap, "Bayesian"):  # R10 :1904
        raise Error("ValueError: mojolearn: bagging_temperature is read only by "
            + "bootstrap_type='Bayesian'; with bootstrap_type="
            + _repr(bootstrap) + " it would be ignored, so it is refused")
    if not _is_none(subsample) and not (_is(bootstrap, "Bernoulli") or _is(bootstrap, "Poisson")):  # R11 :1908
        raise Error("ValueError: mojolearn: subsample is read only by bootstrap_type="
            + "'Bernoulli' or 'Poisson'; with bootstrap_type="
            + _repr(bootstrap) + " it would be ignored, so it is refused")
    ref method = v[_METHOD]
    if not _is_none(method) and _leaf_code(method) < 0:  # R12 :1913
        raise Error("ValueError: mojolearn: leaf_estimation_method must be one of " + _LEAF_REPR + ", got " + _repr(method))
    # (R13 :1916, the refusal of 'Region', stood here: lane w1289d grows it on both columns)
    if _grow_code(grow) < 0:  # R14 :1920
        raise Error("ValueError: mojolearn: grow_policy must be one of " + _GROW_REPR + ", got " + _repr(grow))
    var fraction = _parsed_real(v[_FRACTION])
    if not isfinite(fraction) or not (fraction > 0.0 and fraction <= 1.0):  # R15 :1924
        raise Error("ValueError: mojolearn: feature_fraction must be finite and in (0, 1]")
    ref cat = v[_CAT]
    # (R16, feature_fraction below 1 with categorical or one-hot features, stood here: lane w1089b serves it, a
    # categorical feature one feature of the draw: methods/greedy_subsets_searcher/split_feature_draw.mojo)
    ref gain = v[_GAIN]
    if not _is_none(gain):  # R17 :1934
        var parsed = _parsed_real(gain)
        if not isfinite(parsed) or parsed < 0:
            raise Error("ValueError: mojolearn: min_split_gain must be finite and nonnegative or None")
        if symmetric:
            raise Error("ValueError: mojolearn: min_split_gain is only supported for Depthwise and Lossguide")
    if not symmetric and not sk_loss and not _in(loss, _non_symmetric_losses()):  # R18 :1941
        if _is(loss, "QuerySoftMax"):
            raise Error("ValueError: QuerySoftMax requires grow_policy='SymmetricTree'")
        raise Error("NotImplementedError: mojolearn: Error: optimization scheme is not supported for "
            + "GPU learning Loss=" + _str(loss) + ";OptimizationScheme=" + _str(grow) + " "
            + "supported non-symmetric objectives: " + _NON_SYMMETRIC_SORTED_REPR)
    ref max_leaves = v[_MAX_LEAVES]
    ref depth = v[_DEPTH]
    if not _is_none(depth):  # R19 :1956
        var depth_int = _py_int(depth)
        # (lane w1089b) CatBoost's cap, not scikit-learn's: a deeper tree of the four classes is Lossguide's, which the
        # leaf budget bounds (`_sk_learner`)
        if depth_int < 0 or (depth_int > 16 and not (sk and _is(grow, "Lossguide"))):
            raise Error("ValueError: mojolearn: depth must be in 0..16 (CatBoost's maximum tree depth), got " + _str(depth))
    if not _is_none(max_leaves):  # R20 :1961
        var leaves = _py_int(max_leaves)
        if leaves < 2:
            raise Error("ValueError: mojolearn: max_leaves must be at least 2, got " + _str(max_leaves))
        var shift = _py_int(depth)
        var pinned = 1 << shift if shift >= 0 and shift < 63 else 0
        if _is(grow, "Region") and leaves != shift + 1:  # (lane w1289d) a path of depth splits
            raise Error("ValueError: mojolearn: max_leaves option works only with lossguide "
                + "tree growing; under grow_policy='Region' it is depth + 1 == " + String(shift + 1)
                + ", got " + _str(max_leaves))
        if not _is(grow, "Lossguide") and not _is(grow, "Region") and leaves != pinned:
            raise Error("ValueError: mojolearn: max_leaves option works only with lossguide "
                + "tree growing; under "
                + "grow_policy=" + _repr(grow) + " CatBoost pins it to "
                + "2 ** depth == " + String(pinned) + ", got " + _str(max_leaves))
        if _is(grow, "Lossguide") and leaves > 65536 and not sk:  # (lane w1089b) scikit-learn has no such cap
            raise Error("ValueError: mojolearn: Maximum leaves count for Lossguide grow "
                + "policy is 65536, got " + _str(max_leaves))
    ref min_data = v[_MIN_DATA]
    var min_data_int = _py_int(min_data)  # R21 :1971
    if min_data_int < 0:
        raise Error("ValueError: mojolearn: min_data_in_leaf must be >= 0, got " + _str(min_data))
    if symmetric and min_data_int != 1:
        raise Error("ValueError: mojolearn: min_data_in_leaf=" + _str(min_data) + " does "
            + "nothing under grow_policy='SymmetricTree': the leaf size is "
            + "tested only under Depthwise and Lossguide. Use one of them "
            + "or leave it at 1.")
    var score = _score_resolved(v[_SCORE], loss, grow, kind)
    if _pointwise_score(score):  # R22 :1989
        # (lane w1289c) refused without the searcher that computes it, never scored by another
        if not symmetric or not _truthy(v[_POINTWISE]) or _is(v[_BOOSTING], "Ordered"):
            raise Error("ValueError: mojolearn: score_function=" + _repr(score) + " is computed by the pointwise searcher: pass "
                + "use_pointwise_searcher=True with grow_policy='SymmetricTree' and boosting_type='Plain'")
        # (lane w1289d) the losses of query groups are served. CatBoost grows a tree of several outputs by its greedy
        # searcher alone, which has no such score and raises
        if _in(loss, _multi_output_losses()) or _in(loss, _multi_regression_losses()):
            raise Error("NotImplementedError: mojolearn: score_function=" + _repr(score) + " is not served with loss_function="
                + _repr(loss) + ": the pointwise searcher grows trees of one output; pass 'Cosine' or 'L2'")
        if monotone or not _is_none(v[_SIZE_REG]):
            raise Error("NotImplementedError: mojolearn: score_function=" + _repr(score) + " is not served with "
                + "monotone_constraints or model_size_reg; pass 'Cosine' or 'L2'")
    if _score_code(score) < 0:
        raise Error("ValueError: mojolearn: score_function must be one of " + _SCORE_REPR + ", got " + _repr(score))
    ref hessian = v[_HESSIAN]
    if not _is_none(hessian):  # R23 :1998
        var parsed = _parsed_real(hessian)
        if not isfinite(parsed) or not (parsed >= 0 and parsed <= GBDT_F32_MAX):
            raise Error("ValueError: mojolearn: min_child_weight must be finite nonnegative and <= Float32.MAX_FINITE or None")
        if symmetric:
            raise Error("ValueError: mojolearn: min_child_weight requires Depthwise or Lossguide")
        # (lane w520-s4a) under a first-order score (Cosine, L2) the plane the bound reads holds each child's summed
        # sample weight, its row count unweighted (gbdt/options/child_hessian.mojo): any loss; under a Newton score
        # the weighted Hessian, for the losses whose Hessian the kernels store there
        var newton_score = _is(score, "NewtonL2") or _is(score, "NewtonCosine")
        if newton_score and not rows_rule and not (_is(loss, "RMSE") or _is(loss, "Logloss") or _is(loss, "CrossEntropy") or lightgbm_rank):
            raise Error("ValueError: mojolearn: min_child_weight supports RMSE, Logloss, CrossEntropy, lambdarank and rank_xendcg")
    if not _in(v[_NAN_MODE], _nan_modes()):  # R24 :2008
        raise Error("ValueError: mojolearn: nan_mode must be one of " + _NAN_REPR + ", got " + _repr(v[_NAN_MODE]))
    if not _in(v[_BORDER_TYPE], _border_types()):  # R25 :2011
        raise Error("ValueError: mojolearn: feature_border_type must be one of " + _BORDER_REPR + ", got "
            + _repr(v[_BORDER_TYPE]))
    var facts = _search_facts(v, grow, score)  # R26 :2016 (RUN:123)
    _ = gbdt_validate_search_options(facts)
    ref border_rows = v[_BORDER_ROWS]  # R27 :2022
    if not _real(border_rows) and border_rows.kind != SCHEMA_VALUE_BOOL:
        raise Error("TypeError: '<' not supported between instances of '" + schema_text_type(border_rows)
            + "' and 'int'")
    if border_rows.number < 0.0:
        raise Error("ValueError: mojolearn: border_build_max_samples must be >= 0 (0 means "
            + "every row), got " + _str(border_rows))
    ref class_weights = v[_CLASS_WEIGHTS]
    if not _is_none(class_weights):  # R28 :2028
        if _py_len(class_weights) == 0:
            raise Error("ValueError: mojolearn: class_weights is empty; pass None for none")
        var listed = _items(class_weights)
        for i in range(len(listed)):  # small-loop(the class_weights argument)
            var w = _py_float(listed[i])
            if not isfinite(w) or w < 0:
                raise Error("ValueError: mojolearn: class_weights must have finite nonnegative entries")
        if _is(loss, "RMSE"):
            raise Error("ValueError: mojolearn: class_weights is not accepted with "
                + "loss_function='RMSE', which has no class structure to weight")
    ref boosting = v[_BOOSTING]
    if not _is_none(boosting) and not _in(boosting, _boosting_types()):  # R29 :2043
        raise Error("ValueError: mojolearn: boosting_type must be one of " + _BOOSTING_REPR + " or None, got " + _repr(boosting))
    gbdt_check_ordered_options(  # R30 :2053 (RUN:73)
        boosting.text.copy() if boosting.kind == SCHEMA_VALUE_TEXT else String(""),
        _ordered_facts(v, grow, score))
    ref fold_len = v[_FOLD_LEN]
    var fold_ok = _real(fold_len) and isfinite(fold_len.number) and fold_len.number > 1.0
    if not fold_ok:  # R31 :2061
        raise Error("ValueError: mojolearn: fold len multiplier should be greater than 1, got " + _repr(fold_len))
    ref block = v[_FOLD_BLOCK]
    if not _is_none(block):  # R32 :2064
        var ok = block.kind == SCHEMA_VALUE_INT and block.integer >= 0 and block.integer <= 256
        if not ok:
            raise Error("ValueError: mojolearn: fold_permutation_block must be an integer in "
                + "0..256 or None, got " + _repr(block))
    if _is(boosting, "Plain") and (fold_len.number != 2.0 or not _is_none(block)):  # R33 :2070
        raise Error("ValueError: mojolearn: fold_len_multiplier and fold_permutation_block are "
            + "read only by Ordered boosting; "
            + "with boosting_type='Plain' they would be accepted and ignored")
    for i in range(2):  # small-loop(the two permutation arguments) R34 :2075
        var name = String("permutation_count") if i == 0 else String("ctr_estimation_permutation_id")
        var which = _PERM_COUNT if i == 0 else _CTR_PERM
        ref value = v[which]
        if _is_none(value):
            continue
        if _py_int(value) < 0:
            raise Error("ValueError: mojolearn: " + name + " must be >= 0 when given, got " + _str(value))
        var may_be_ordered = i == 0 and not _is(boosting, "Plain") and symmetric
        if not _truthy(cat) and not may_be_ordered:
            raise Error("ValueError: mojolearn: " + name + " is read only by the categorical "
                + "path"
                + (" and by Ordered boosting" if i == 0 else "")
                + "; with no cat_features it would be accepted and "
                + "ignored. Pass cat_features= or leave it unset.")
    ref complexity = v[_COMPLEXITY]
    var complexity_int = 0
    if not _is_none(complexity):  # R35 :2091
        complexity_int = _py_int(complexity)
        if complexity_int < 1:
            raise Error("ValueError: mojolearn: max_ctr_complexity must be >= 1 or None, got " + _str(complexity))
    if complexity_int > 1:
        if not _truthy(cat):
            raise Error("ValueError: mojolearn: max_ctr_complexity is read only by the categorical "
                + "path (it combines categorical features); with no cat_features "
                + "it would be accepted and ignored. Pass cat_features= or leave it unset.")
        if not symmetric:
            raise Error("ValueError: mojolearn: max_ctr_complexity above 1 requires "
                + "grow_policy='SymmetricTree', got " + _repr(grow))
        if _truthy(v[_POINTWISE]):
            raise Error("ValueError: mojolearn: max_ctr_complexity above 1 is not available with "
                + "use_pointwise_searcher=True")
        # ((lane w1089b) feature_fraction below 1 too: a tree's combinations are of the features it drew. (lane w1074c) rsm below 1 with feature combinations is served: a level draws among its own candidates,
        # combinations included (methods/greedy_subsets_searcher/split_feature_draw.mojo, THE COMBINATION COLUMNS).
        # Lane w1074b's refusal of the pair stood here; CatBoost has none.)
    if not _is_none(v[_SIMPLE_CTR]) or not _is_none(v[_COMBO_CTR]) or not _is_none(v[_FEATURE_CTR]):
        # (lane w1089g) the category statistics by name: the grammar once, and the fits that would not read them (a
        # column per_feature_ctr names is asked against X's and cat_features' at the fit: gbdt/gbdt_member.mojo)
        _ = _ctr_words(v)
        if not _truthy(cat):
            raise Error("ValueError: mojolearn: simple_ctr, per_feature_ctr and combinations_ctr are read only by the categorical path; "
                + "with no cat_features they would be accepted and ignored. Pass cat_features= or leave them unset.")
        var combines = complexity_int > 1 if not _is_none(complexity) else (
            symmetric and not _truthy(v[_POINTWISE]) and not _in(loss, _querywise_losses()))
        if not _is_none(v[_COMBO_CTR]) and not combines:
            raise Error("ValueError: mojolearn: combinations_ctr is read only by a fit that makes feature combinations "
                + "(max_ctr_complexity above 1), and this one makes none; it would be accepted and ignored")
    # (lane w1089d) CatBoost's model_size_reg, given: its range here; which fits read it is the fit's admission
    # (gbdt/methods/greedy_subsets_searcher/structure_searcher_options.mojo `check_sized_fit`)
    ref size_reg = v[_SIZE_REG]
    if not _is_none(size_reg):
        var size_given = _parsed_real(size_reg)
        if not isfinite(size_given) or not (size_given >= 0.0 and size_given <= 1.0e30):
            raise Error("ValueError: mojolearn: model_size_reg must be a finite number of at least 0 or None, got "
                + _repr(size_reg))
    _gbdt_check_constraints(v, constraints, monotone, symmetric, score, rows_rule)  # R36 :2111


# ---------------------------------------------------------------- the packer (DOOR:536 `gbdt_config`)


def _unset_or(v: SchemaValue) -> Float64:
    if _is_none(v):
        return GBDT_UNSET
    return _float_or(v, GBDT_UNSET)


def _int_unset(v: SchemaValue) -> Int:
    if _is_none(v):
        return -1
    return _int_or(v, -1)


def _tri_word(v: SchemaValue) -> Int:
    if _is_none(v):
        return -1
    return 1 if _truthy(v) else 0


def gbdt_learner_config(v: List[SchemaValue], rows_rule: Bool = False, sets: Bool = False) -> GbdtConfig:
    """DOOR:536 `gbdt_config(fields, model, texts=True)` over the learner's values: the member's config, in the
    door's order. Total: a value its stage refuses packs a value the member accepts (the refusal comes at that
    stage); a constraint's column name stands as a column no table has (`_constraint_feature`). `rows_rule`
    (`_sk_rows_rule`): the constraints run in scikit-learn's bounded search, which the request says. `sets`
    (`_sk_sets`, lane w1070): that search with category-set columns, which the fit names in the request's tail."""
    var c = GbdtConfig()
    ref loss = v[_LOSS]
    var reg_alpha = 0.0 if _is_none(v[_REG_ALPHA]) else _float_or(v[_REG_ALPHA], 0.0)
    var max_delta_step = _step_limit(0.0 if _is_none(v[_MAX_DELTA]) else _float_or(v[_MAX_DELTA], 0.0))
    var constrained = (not _is_none(v[_MONO]) or not _is_none(v[_INTER]) or reg_alpha > 0.0
                       or max_delta_step > 0.0 or sets)
    var request = SplitConstraintsRequest()
    if constrained:
        try:
            request = _constraint_request(v[_MONO], v[_INTER], reg_alpha, max_delta_step,
                0.0 if _is_none(v[_MONO_PENALTY]) else _float_or(v[_MONO_PENALTY], 0.0))
        except:
            request = SplitConstraintsRequest()
    request.rows_rule = rows_rule
    request.sets = sets
    if not rows_rule:
        # (lane w1074) the method of a monotone fit, and rsm below 1 with the seed that keys its draws: the three
        # words a request that sets one of them adds to its string
        request.monotone_method = _mono_method_code(v[_MONO_METHOD])
        request.rsm = _rsm_share(v)
        request.draw_seed = _int_or(v[_SEED], 0)
        # (lane w1089d) CatBoost's model_size_reg, GIVEN (None keeps the fit and the string as they were): one word
        # more of the request (a value its range refuses packs 0: the refusal is `gbdt_store`'s)
        if not _is_none(v[_SIZE_REG]):
            var size_reg = _float_or(v[_SIZE_REG], 0.0)
            request.sized = True
            request.model_size_reg = size_reg if size_reg >= 0.0 and size_reg <= 1.0e30 else 0.0
    var kind = _request_kind(request)
    c.loss = loss.text.copy() if loss.kind == SCHEMA_VALUE_TEXT else String("RMSE")
    var grow = _grow_resolved(v[_GROW], kind)
    var score = _score_resolved(v[_SCORE], loss, grow, kind)
    try:
        c.strength = gbdt_validate_search_options(_search_facts(v, grow, score))
    except:
        c.strength = _LEGACY_RANDOM_STRENGTH
    c.grow_symmetric = _is(grow, "SymmetricTree")
    ref cw = v[_CLASS_WEIGHTS]
    if not _is_none(cw) and _truthy(cw):
        try:
            var listed = _items(cw)
            for k in range(len(listed)):  # small-loop(class weights): one per class, once per pack
                c.class_weights.append(_float_or(listed[k], 0.0))
        except:
            c.class_weights = List[Float64]()
    ref method = v[_METHOD]
    c.method_code = -1 if _is_none(method) else _leaf_code(method)
    c.leaf_iters = _int_unset(v[_ITERS])
    c.n_estimators = _int_or(v[_N_EST], _CATBOOST_ITERATIONS)  # 1000 under every grow policy (`_learner`)
    ref l2 = v[_L2]
    ref lr = v[_LR]
    if not _is_none(lr):
        c.rate = _float_or(lr, _CATBOOST_LEARNING_RATE)
    elif not c.grow_symmetric:
        c.rate = _LEGACY_LEARNING_RATE
    elif not _is_none(l2) or not _is_none(method) or not _is_none(v[_ITERS]):
        c.rate = _CATBOOST_LEARNING_RATE
    else:
        c.rate_form = GBDT_RATE_AUTO
        c.catboost_rate = _CATBOOST_LEARNING_RATE
        if _is(loss, "Logloss") or _is(loss, "MultiClass") or _is(loss, "RMSE"):
            var bfa = _in(loss, _boost_from_average_losses()) if _is_none(v[_BFA]) else _truthy(v[_BFA])
            for u in range(2):  # small-loop(use_best_model): the two table rows
                var row = gbdt_auto_rate_row(False, loss.text, u == 1, bfa)
                if row.found:
                    c.auto_have[u] = True
                    c.auto_coef[4 * u] = row.a
                    c.auto_coef[4 * u + 1] = row.b
                    c.auto_coef[4 * u + 2] = row.c
                    c.auto_coef[4 * u + 3] = row.d
    ref fraction_value = v[_FRACTION]
    ref gain = v[_GAIN]
    ref hessian = v[_HESSIAN]
    if not _equals_number(fraction_value, 1.0):
        c.tail.append(GBDT_UNSET if _is_none(gain) else _float_or(gain, GBDT_UNSET))
        c.tail.append(GBDT_UNSET if _is_none(hessian) else _float_or(hessian, GBDT_UNSET))
        c.tail.append(_float_or(fraction_value, 1.0))
    elif not _is_none(hessian):
        c.tail.append(GBDT_UNSET if _is_none(gain) else _float_or(gain, GBDT_UNSET))
        c.tail.append(_float_or(hessian, GBDT_UNSET))
    elif not _is_none(gain):
        c.tail.append(_float_or(gain, GBDT_UNSET))
    c.l2 = (0.0 if _is(loss, "YetiRank") else 3.0) if _is_none(l2) else _float_or(l2, 3.0)
    c.border_count = _int_or(v[_BORDER_COUNT], 128)
    c.max_depth = _int_or(v[_DEPTH], _CATBOOST_DEPTH)
    c.random_state = _int_or(v[_SEED], 0)
    var score_code = _score_code(score)
    c.score_code = score_code if score_code >= 0 else 1
    c.loss_alpha = _unset_or(v[_LOSS_ALPHA])
    c.loss_q = _unset_or(v[_LOSS_Q])
    c.loss_delta = _unset_or(v[_LOSS_DELTA])
    c.loss_variance_power = _unset_or(v[_LOSS_POWER])
    c.loss_border = _unset_or(v[_LOSS_BORDER])
    c.bagging_temperature = _float_or(v[_BAGGING], 1.0)
    c.subsample = _unset_or(v[_SUBSAMPLE])
    c.od_pvalue = _unset_or(v[_OD_PVALUE])
    c.od_wait = _int_unset(v[_OD_WAIT])
    c.use_best = _tri_word(v[_USE_BEST])
    c.best_model_min_trees = _int_or(v[_BEST_MIN], 1)
    c.pointwise = _truthy(v[_POINTWISE])
    c.border_build_max_samples = _int_or(v[_BORDER_ROWS], 200000)
    c.permutation_set = not _is_none(v[_PERM_COUNT])
    c.permutation_count = _int_unset(v[_PERM_COUNT])
    c.ctr_permutation_id = _int_unset(v[_CTR_PERM])
    c.boost_from_average = _tri_word(v[_BFA])
    var grow_code = _grow_code(grow)
    c.grow_code = grow_code if grow_code >= 0 else 0
    c.max_leaves = _int_unset(v[_MAX_LEAVES])
    # THE MEANING OF min_data_in_leaf (lane w800) is CatBoost's documented one: no split is searched in a leaf of FEWER rows
    # than this (its parameter reference; scikit-learn's min_samples_split reads the same way). The learner's word, on every
    # column, is the largest leaf that is terminal (`leaf.size <= min_leaf_size`, the test of CatBoost's GPU trainer, whose
    # own trees therefore stop one row earlier than its documentation says): one less, and never below 1, since a leaf of
    # one row has no split. Converted here once per fit, for every column alike
    c.min_data_in_leaf = max(_int_or(v[_MIN_DATA], 1) - 1, 1)
    var multi_output = _in(loss, _multi_output_losses())
    var multi_regression = _in(loss, _multi_regression_losses())
    var cosine = _is(score, "Cosine") or _is(score, "NewtonCosine")
    var below_one = _real(fraction_value) and fraction_value.number < 1.0
    ref explicit = v[_BOOSTING]
    if not _is_none(explicit):
        c.explicit = _str(explicit)
    # (lane w1089d) monotone constraints on symmetric trees (gbdt/methods/greedy_subsets_searcher/isotonic_body.mojo):
    # boosting_type left unset resolves to 'Plain' for them; 'Ordered' given by name is served
    var symmetric_monotone = _symmetric_monotone(request, v[_GROW], v[_MONO_METHOD])
    c.plain_forced = (not c.grow_symmetric or multi_output or multi_regression or not cosine or c.pointwise
                      or below_one or _is(loss, "QuerySoftMax") or _is(loss, "lambdarank") or _is(loss, "rank_xendcg")
                      # ((lane w1089d) and model_size_reg given: over query groups the Plain loop alone reads it;
                      # (lane w1089g) for every other loss the Ordered fit does too)
                      or symmetric_monotone or (request.sized and _is(loss, "QueryRMSE"))
                      # ((lane w1089e) boosting_type left unset resolves to 'Ordered' only where the Ordered fit
                      # carries the loss: over query groups that is QueryRMSE ((lane w1089g) with category statistics
                      # too, whose fits stayed 'Plain' while 'Ordered' refused them)
                      # (gbdt/data/ordered_group_plan.mojo `ordered_grouped_served_loss`). PairLogit and YetiRank at
                      # under 50000 rows and 500 iterations or more resolved to 'Ordered' and were refused there: a
                      # parameter left unset must not refuse a fit its other value serves. Given by name, 'Ordered' is
                      # served for PairLogit too (its pool must hold four groups, which pairs without group_id do
                      # not: unset stays 'Plain' for it) and refused in words for the others)
                      or (_in(loss, _querywise_losses()) and not _is(loss, "QueryRMSE")))
    c.ordered_max_rows = _ORDERED_MAX_ROWS
    c.ordered_min_iterations = _ORDERED_MIN_ITERATIONS
    c.fold_len = _float_or(v[_FOLD_LEN], 2.0)
    c.fold_block_set = not _is_none(v[_FOLD_BLOCK])
    if c.fold_block_set:
        c.fold_block = _int_or(v[_FOLD_BLOCK], 0)
    c.has_cat = _truthy(v[_CAT])
    ref complexity = v[_COMPLEXITY]
    if not _is_none(complexity):
        c.max_ctr_complexity = _int_or(complexity, 1)
    elif (c.has_cat and c.grow_symmetric and not c.pointwise
          # ((lane w1074c) with rsm below 1 too: the default is CatBoost's 4 whatever rsm is; lane w1074b resolved
          # it to 1 there)
          # ((lane w1089f) and with monotone constraints on symmetric trees, which serve combinations)
          and not _in(loss, _querywise_losses())):
        c.max_ctr_complexity = 4
    else:
        c.max_ctr_complexity = 1
    try:
        c.ctr_words = _ctr_words(v)
    except:
        c.ctr_words = String("")  # (the refusal is `gbdt_store`'s)
    var bootstrap = v[_BOOTSTRAP].copy()
    if _is_none(bootstrap) and c.grow_symmetric:
        bootstrap = _text("No") if _is(loss, "lambdarank") or _is(loss, "rank_xendcg") else _text("Bayesian")
    c.bootstrap = String("") if not _truthy(bootstrap) else _str(bootstrap)
    ref od = v[_OD_TYPE]
    c.od = String("") if not _truthy(od) else _str(od)
    c.nan_mode = _str(v[_NAN_MODE])
    c.border = _str(v[_BORDER_TYPE])
    c.ordered_texts = True
    c.ordered = _ordered_facts(v, grow, score)
    if constrained or request.draws() or request.sized:
        gbdt_apply_constraints(c, request, _NEWTON_CODE)
    ref pos_weight = v[_POS_WEIGHT]
    if not _is_none(pos_weight):
        try:
            gbdt_apply_scale_pos_weight(c, _float_or(pos_weight, 1.0))
        except:
            pass  # both spellings given: R36 refuses it at its stage; the class weights stay as given
    return c^


def _feature_lists(v: List[SchemaValue], mut words: List[Float64]):
    """NEW's feature-list tail (gbdt/gbdt_member.mojo `_feature_tail`; bindings/member_gbdt_boundary_door.mojo
    `_learner_admit`): int() of each cat_features, then each one_hot_features index, then their two counts."""
    var counts = List[Int](length=2, fill=0)
    for which in range(2):  # small-loop(the two feature-list arguments)
        var index = _CAT if which == 0 else _HOT
        ref values = v[index]
        if not _truthy(values):
            continue
        try:
            var listed = _items(values)
            for k in range(len(listed)):  # small-loop(the feature-list argument indices)
                words.append(Float64(_int_or(listed[k], 0)))
            counts[which] = len(listed)
        except:
            counts[which] = 0
    words.append(Float64(counts[0]))
    words.append(Float64(counts[1]))


def _put_words(mut words: List[Float64], kind: Int, config: GbdtConfig):
    """words = [kind, the config words]; the caller appends the kind's settings and the feature-list tail."""
    words.resize(1, 0.0)
    words[0] = Float64(kind)
    words.extend(gbdt_config_words(config))


# ---------------------------------------------------------------- the hooks


def gbdt_learner_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                      validate: Bool) raises:
    """GradientBoosting `reg_alpha` / the four scikit-learn classes' `loss` (GradientBoostingClassifier, -Regressor,
    HistGradientBoostingClassifier, -Regressor; module note): their own checks (`_sk_refusals`), R2-R36, then the NEW
    words [kind, config, (the four classes' `_sk_words`), cat, hot, C, H]."""
    var sk = _sk_family(e) != 0  # the four scikit-learn classes (kinds 0, 2, 7, 8)
    if sk and validate:
        _sk_refusals(e, finals)
    var v: List[SchemaValue]
    if sk:
        v = _sk_learner(e, finals)
    else:
        if validate:
            var raw = _learner_defaults()
            raw[_LOSS] = _host_value(e, finals, "loss_function")
            _loss_text_read(raw, True)
        # (lane w1074: rsm is one of the learner's values, `_RSM`; a value below 1 draws features at each split
        # selection, `gbdt_store` and `gbdt_learner_config`. Its refusal stood here.)
        v = _learner(e, finals)
    var rows_rule = sk and _sk_rows_rule(e, finals)
    var sets = sk and _sk_sets(e, finals)  # (lane w1070) HistGradientBoosting's categorical_features
    if validate:
        gbdt_store(v, sk, rows_rule)
    var config = gbdt_learner_config(v, rows_rule, sets)
    if not sk:
        try:
            config.eval_metric = _eval_metric_words(_host_value(e, finals, "eval_metric"), v[_LOSS])
        except refused:
            if validate:
                raise Error(String(refused))
    _put_words(words, e.kind, config)
    if sk:
        _sk_words(e, finals, words)
    if sk and _sk_family(e) == _SK_HGB:
        # (lane w1070) the items of categorical_features, for the fit; no item, and so `_feature_lists`' own two
        # zero counts, for None and 'from_dtype' (a HistGradientBoosting class has no other feature list)
        _sk_categorical_tail(e, finals, words)
    else:
        _feature_lists(v, words)
    _ = at


def _multi_target_refusals(v: List[SchemaValue]) raises:
    """bindings/member_gbdt_boundary_door.mojo `_learner_admit` (:262-280): a multi-target loss's refusals that read
    no rows."""
    ref loss = v[_LOSS]
    if not _in(loss, _multi_regression_losses()):
        return
    if not _is_none(v[_CLASS_WEIGHTS]):
        raise Error("ValueError: mojolearn: class_weights do not apply to loss_function=" + _repr(loss))
    # (lane w1089) one_hot_features and boost_from_average=True are served: a one-hot column reads no target statistic,
    # and the model holds one starting point a target. (lane w1089b) cat_features too: the category statistics read
    # the last target, as CatBoost's do (gbdt/train.mojo). (All three were refused here)


def gbdt_fit_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                  validate: Bool) raises:
    """GradientBoosting's `od_type` (stage fit): the fit's refusals before its readings, in `_learner_admit`'s
    order: the multi-target ones, then `gbdt_check_option_tables` (DOOR:738: od_type; feature_border_type, which
    the constructor checked, never refuses here). Packs nothing."""
    if not validate:
        return
    var v = _learner(e, finals)
    _multi_target_refusals(v)
    ref od = v[_OD_TYPE]
    if not _is_none(od) and not _in(od, _od_types()):
        raise Error("ValueError: mojolearn: od_type must be one of " + _OD_REPR + ", got " + _repr(od))
    if not _in(v[_BORDER_TYPE], _border_types()):
        raise Error("ValueError: mojolearn: feature_border_type must be one of " + _BORDER_REPR + ", got "
            + _repr(v[_BORDER_TYPE]))
    # the feature-list tail's int() of each cat_features / one_hot_features element (`_learner_admit` :309-318,
    # Python's int() words: NaN, an infinity or a text that is no integer); the packer reads them as int() too, and
    # packed 0 for a refused one, so without this a NaN index was read as column 0 (audit lane AUDIT-P3-M-GBDT)
    for which in range(2):  # small-loop(the two feature-list arguments)
        ref values = v[_CAT if which == 0 else _HOT]
        if not _truthy(values):
            continue
        var listed = _items(values)
        for k in range(len(listed)):  # small-loop(one feature-list argument's indices, once per fit)
            _ = _py_int(listed[k])
    _ = at
    _ = len(words)


def gbdt_names_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                    validate: Bool) raises:
    """`monotone_constraints` (stage fit_x). Packs nothing and refuses nothing: (lane w1056) a feature named by column
    name is resolved at the fit from the fit's own feature names, and refused there when X has none or does not hold
    the name (core/member_fit_names.mojo `member_fit_name_words`, called by the core's fit with the names this
    hook has no argument for; gbdt/gbdt_member.mojo `_named_constraints` for a fit they did not reach). It refused
    every such fit: "X has no column names"."""
    _ = validate
    _ = at
    _ = len(finals)
    _ = e.kind
    _ = len(words)


def gbdt_ordered_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                      validate: Bool) raises:
    """OrderedRMSE `learning_rate` (stage construct): S1's last rule the param's own range does not hold (the float32
    cast of a tiny rate is 0: refused as non-positive, bindings/trees_public_gbdt_door.mojo:438), then the kind-4
    words. The five settings' other checks are the schema's (core/schema/gbdt.json), in `ordered_option_values`'
    order."""
    var v = _learner(e, finals)
    if validate and at >= 0 and at < len(finals):
        var rate = _parsed_real(finals[at])
        if _real(finals[at]) and (not isfinite(rate) or Float32(rate) <= 0):
            raise Error("ValueError: mojolearn: learning_rate must be finite float32 and positive")
    var config = gbdt_learner_config(v)
    _put_words(words, GBDT_KIND_ORDERED, config)
    words.append(Float64(_int_or(v[_N_EST], 100)))
    words.append(Float64(_int_or(v[_DEPTH], 6)))
    words.append(Float64(_int_or(v[_BORDER_COUNT], 128)))
    words.append(_float_or(v[_LR], 0.03))
    words.append(_float_or(v[_L2], 3.0))
    words.append(0.0)  # the feature-list tail: no cat_features, no one_hot_features
    words.append(0.0)


def _source_columns(value: SchemaValue) raises -> List[Int]:
    """S2 (DOOR:2280-2291): int() of each element of tuple(sources); a TypeError or ValueError is the door's own
    words; fewer than two, or a repeated index, refused."""
    var parsed = List[Int]()
    try:
        var items = _items(value)
        for i in range(len(items)):  # small-loop(the sources argument's column indices)
            parsed.append(_py_int(items[i]))
    except error:
        var message = String(error)
        if message.startswith("TypeError:") or message.startswith("ValueError:"):
            raise Error("ValueError: mojolearn: sources must be integer indices")
        raise error^
    var unique = True
    for i in range(len(parsed)):  # small-loop(the source columns)
        for k in range(i):  # small-loop(the source columns before i)
            if parsed[k] == parsed[i]:
                unique = False
    if len(parsed) < 2 or not unique:
        raise Error("ValueError: mojolearn: sources need at least two unique indices")
    return parsed^


def gbdt_feature_freq_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                           validate: Bool) raises:
    """ExperimentalTwoLevelFeatureFreq `sources` (stage construct): S2, then the kind-3 words (the FeatureFreq fit's
    settings as `feature_freq_unpack` reads them: float(learning_rate), float(l2_leaf_reg), int(random_state), the
    source columns and their count)."""
    var v = _learner(e, finals)
    var sources = List[Int]()
    if at >= 0 and at < len(finals):
        if validate:
            sources = _source_columns(finals[at])
        else:
            try:
                sources = _source_columns(finals[at])
            except:
                sources = List[Int]()
    if len(sources) < 2:
        sources = [0, 1]  # a refused value packs words the member's NEW accepts (its refusal is the stage's)
    var config = gbdt_learner_config(v)
    _put_words(words, GBDT_KIND_FEATURE_FREQ, config)
    words.append(_float_or(v[_LR], 0.03))
    words.append(_float_or(v[_L2], 3.0))
    # (parity-wiring, lane seeds W9: the seed's int64 BITS, read back with seed_of_word by gbdt/gbdt_member.mojo; its
    # float64 VALUE rounded every seed above 2**53, so two seeds drew one stream)
    words.append(seed_word_of(_int_or(v[_SEED], 0)))
    for i in range(len(sources)):  # small-loop(the source columns)
        words.append(Float64(sources[i]))
    words.append(Float64(len(sources)))
    words.append(0.0)  # the feature-list tail
    words.append(0.0)


# ---------------------------------------------------------------- GradientBoosting.from_text, was HostGBDT (bindings/host_tree_native_door.mojo:287)


def _host_value(e: SchemaEstimator, finals: List[SchemaValue], name: String) -> SchemaValue:
    var j = schema_param_index(e, name)
    if j >= 0 and j < len(finals):
        return finals[j].copy()
    return _none()


def _host_loss_allowed(estimator: String, loss: String) -> Bool:
    """`GBDT_ESTIMATORS[estimator]` (bindings/mojolearn/_gbdt_host.py:37): None (any loss) for GradientBoosting,
    ('RMSE',) for its two subclasses."""
    if estimator == "GradientBoosting":
        return True
    return loss == "RMSE"


comptime _MAP_TEXT_HINT = "; give category_map as text: its int64 (or uint64) words in decimal, separated by spaces or commas"


def _category_map_text(text: String) raises -> List[UInt64]:
    """The category map given as TEXT: its 64-bit words in decimal (a signed int64, as the saved `<i8` member holds
    them, or the same word unsigned), separated by spaces, commas, brackets or parentheses. Exact for every word.
    One pass over the text, once per construction."""
    var out = List[UInt64]()
    var bytes = text.as_bytes()
    var n = len(bytes)
    var k = 0
    while k < n:  # small-loop(the characters of the map's text, once per construction)
        var ch = Int(bytes[k])
        if ch == 32 or ch == 9 or ch == 10 or ch == 13 or ch == 44 or ch == 91 or ch == 93 or ch == 40 or ch == 41:
            k += 1
            continue
        var negative = ch == 45
        if ch == 45 or ch == 43:
            k += 1
        if k >= n or Int(bytes[k]) < 48 or Int(bytes[k]) > 57:
            raise Error("ValueError: mojolearn core C API: category_map given as text holds no integer at byte "
                + String(k) + _MAP_TEXT_HINT)
        var magnitude = UInt64(0)
        var limit = (UInt64(1) << 63) if negative else ~UInt64(0)  # 2**63 for a negative int64, else 2**64 - 1
        while k < n and Int(bytes[k]) >= 48 and Int(bytes[k]) <= 57:  # small-loop(the digits of one word)
            var digit = UInt64(Int(bytes[k]) - 48)
            if magnitude > (limit - digit) // 10:
                raise Error("ValueError: mojolearn core C API: category_map given as text holds a word outside 64 bits"
                    + _MAP_TEXT_HINT)
            magnitude = magnitude * 10 + digit
            k += 1
        out.append(UInt64(0) - magnitude if negative else magnitude)
    return out^


def _category_map_words(v: SchemaValue) raises -> List[UInt64]:
    """GradientBoosting.from_text's `category_map` as the map's exact 64-bit words (bindings/host_archive_helpers_door.mojo:115: the
    saved `<i8` words, never cast): None no map; TEXT the words in decimal (`_category_map_text`); an ARRAY / NUMBERS
    only when every element is a whole number a float64 holds exactly (|x| <= 2**53), else refused in words naming
    the text form: a map's keys are 64-bit words above 2**53 (gbdt/data/category_map.mojo THE KEY), which a float64
    rounds, and a rounded key codes a category as another (audit lane AUDIT-P3-M-GBDT). Once per construction."""
    if _is_none(v):
        return List[UInt64]()
    if v.kind == SCHEMA_VALUE_TEXT:
        return _category_map_text(v.text)
    if v.kind != SCHEMA_VALUE_ARRAY and v.kind != SCHEMA_VALUE_NUMBERS:
        raise Error("TypeError: mojolearn core C API: category_map is the model's int64 words (an array, or their "
            + "text in decimal), got " + schema_text_type(v))
    var out = List[UInt64](capacity=len(v.numbers))
    if len(v.exact) > 0 and len(v.exact) == len(v.numbers):
        # an INTEGERS value (C MOJOLEARN_VALUE_INTEGERS): the map's int64 words themselves, never through a float64
        # (sfix-gbdt; decision (c)): every word exact, above 2**53 too
        for i in range(len(v.exact)):  # small-loop(the category map's words, once per construction)
            out.append(bitcast[DType.uint64](v.exact[i]))
        return out^
    for i in range(len(v.numbers)):  # small-loop(the category map's words, once per construction)
        var x = v.numbers[i]
        if not isfinite(x) or x > 9007199254740992.0 or x < -9007199254740992.0 or x != Float64(Int(x)):
            raise Error("ValueError: mojolearn core C API: category_map word " + String(i) + " is "
                + schema_float_repr(x) + ", which a float64 array cannot hold exactly (a map's keys are 64-bit words "
                + "above 2**53)" + _MAP_TEXT_HINT)
        out.append(bitcast[DType.uint64](Int64(Int(x))))
    return out^


def gbdt_text_model_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                         validate: Bool) raises:
    """GradientBoosting.from_text `text` (stage construct): `host_tree_initialize_gbdt`'s checks in its order and words (the estimator
    name, the scalar conversions, the class's losses, the parse of the text, the three agreements), then the kind-6
    words [6, a config carrying the loss, THE SAVED MODEL, its word count, 0, 0] (gbdt/gbdt_member.mojo
    `_KIND_TEXT_MODEL`: the booster imports it at NEW through its one import body: text bytes, features, approx_dim,
    n_classes (0 None), bias, the category map's words as exact 32-bit halves). The model travels in the setup words:
    a copy of the text per construction (the record keeps the named values and the words for its life: MERGE NOTE
    of ~/mojolearn-evidence/briefs-20261206/audit-p3-m-gbdt-RESULT.md)."""
    var estimator = _host_value(e, finals, "estimator")
    var loss_value = _host_value(e, finals, "loss_function")
    var features = _host_value(e, finals, "n_features_in")
    var dim = _host_value(e, finals, "approx_dim")
    var classes = _host_value(e, finals, "n_classes")
    var bias = _host_value(e, finals, "bias")
    var category_map = _host_value(e, finals, "category_map")
    var loss = gbdt_loss_base(_str(loss_value))  # (its written parameter shaped the fit; the model does not read it)
    # the model text: str() of the value read in place (one copy of the text, not two: audit lane AUDIT-P3-M-GBDT)
    var text_at = schema_param_index(e, "text")
    var text_kind = finals[text_at].kind if text_at >= 0 and text_at < len(finals) else SCHEMA_VALUE_NONE
    var text = _str(finals[text_at]) if text_at >= 0 and text_at < len(finals) else String("None")
    var parsed_features = 0
    var parsed_dim = 0
    var parsed_bias = 0.0
    var parsed = False
    var model_classes = 0
    var map_words = List[UInt64]()
    try:
        if estimator.kind != SCHEMA_VALUE_TEXT or not (estimator.text == "GradientBoosting"
                or estimator.text == "OrderedRMSE" or estimator.text == "ExperimentalTwoLevelFeatureFreq"):
            raise Error("not a gradient boosting class this loader reads")
        # `host_tree_scalar` of args 0..4 and 6 (bindings/host_input_native_door.mojo:140): a value that is no
        # native scalar is refused in its words (audit lane AUDIT-P3-M-GBDT: the check was missing)
        var scalar_kinds: List[Int] = [loss_value.kind, text_kind, features.kind, dim.kind, classes.kind, bias.kind]
        for i in range(len(scalar_kinds)):  # small-loop(the six scalar arguments, once per construction)
            var k = scalar_kinds[i]
            if not (k == SCHEMA_VALUE_INT or k == SCHEMA_VALUE_FLOAT or k == SCHEMA_VALUE_BOOL
                    or k == SCHEMA_VALUE_TEXT or k == SCHEMA_VALUE_NONE):
                raise Error("TypeError: tree scalar options require native scalar values without Python conversion "
                    + "hooks")
        if not _host_loss_allowed(estimator.text, loss):
            raise Error("a " + estimator.text + " archive with loss " + loss + "; that class saves RMSE only")
        var state = host_archive_gbdt_text(text)
        parsed_features = state.metadata["n_input_features"]
        parsed_dim = state.metadata["dim"]
        parsed_bias = state.bias
        parsed = True
        if _py_int(features) != parsed_features:
            raise Error("archive feature count disagrees with model text")
        if _py_int(dim) != parsed_dim:
            raise Error("archive approx_dim disagrees with model text")
        if not _is_none(bias) and _py_float(bias) != parsed_bias:
            raise Error("archive bias disagrees with model text")
        # The class count of a multi-output classification model is fixed by its text (MultiClass keeps one score per
        # class but the last, MultiClassOneVsAll one per class: gbdt/gbdt_member.mojo's fit sets classes so): given,
        # it must agree; None, it is read from the text, so its predict_proba answers one column per class.
        if loss == "MultiClass" and state.non_symmetric and parsed_dim > 1:
            # (lane w1067) the learner's own MultiClass model is of symmetric trees with the last class at 0; a model
            # of Depthwise or Lossguide trees with several score columns is a scikit-learn classifier's, one tree per
            # class and one score column a class, none held at 0: read as this booster's it would answer one class too
            # many. Refused in words, never misread
            raise Error("ValueError: mojolearn: this model text holds one score column a class (a "
                + "GradientBoostingClassifier's or HistGradientBoostingClassifier's model of " + String(parsed_dim)
                + " classes); GradientBoosting's loss='MultiClass' holds the last class at 0. Load it with the class "
                + "that saved it")
        var text_classes = parsed_dim + 1 if loss == "MultiClass" else (parsed_dim if loss == "MultiClassOneVsAll" else 0)
        if not _is_none(classes):
            model_classes = _py_int(classes)
            if text_classes > 0 and model_classes != text_classes:
                raise Error("archive n_classes disagrees with model text")
        else:
            model_classes = text_classes
        map_words = _category_map_words(category_map)
    except error:
        if validate:
            raise error^
        map_words = List[UInt64]()
    var config = GbdtConfig()
    config.loss = loss.copy()
    _put_words(words, GBDT_KIND_TEXT_MODEL, config)
    # THE SAVED MODEL (gbdt/gbdt_member.mojo GB_HOST_MODEL): [the text's byte count B, ceil(B / 4) words of four bytes
    # each (little-endian, zero padded: the export's text block form, exact in a float64), features, approx_dim,
    # n_classes (0: None), bias, the category map's word count M, its 2 M halves, then the model word count]; a text the
    # parse refused packs a count of 0 (no model: the construct stage refused it, or the staged path packs a state
    # the member makes unfitted)
    var model = List[Float64]()
    if parsed:
        var bytes = text.as_bytes()
        var n = len(bytes)
        model.append(Float64(n))
        var k = 0
        while k < n:  # small-loop(the model text's bytes, four per word, once per construction)
            var word = 0
            for b in range(4):  # small-loop(the four bytes of one word)
                if k + b < n:
                    word |= Int(bytes[k + b]) << (8 * b)
            model.append(Float64(word))
            k += 4
        model.append(Float64(parsed_features))
        model.append(Float64(parsed_dim))
        model.append(Float64(max(model_classes, 0)))
        model.append(parsed_bias)
        # the map's M words, each as two exact 32-bit halves (low, high): a key is a 64-bit word far above 2**53
        # (gbdt/data/category_map.mojo THE KEY: v + 2**61, or a hash with the top bit set), which one float64
        # cannot hold (audit lane AUDIT-P3-M-GBDT: the lane packed each word as one float64, so every key was
        # rounded and the codes of a saved CTR model were silently wrong)
        model.append(Float64(len(map_words)))
        for i in range(len(map_words)):  # small-loop(the category map's words, once per construction)
            model.append(Float64(Int(map_words[i] & UInt64(0xFFFFFFFF))))
            model.append(Float64(Int(map_words[i] >> 32)))
    var count = len(model)
    words.extend(model^)
    words.append(Float64(count))
    words.append(0.0)  # the feature-list tail
    words.append(0.0)
    _ = at


