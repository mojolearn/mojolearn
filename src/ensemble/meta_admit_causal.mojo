# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAUSAL FAMILY'S ADMISSION, BY NAME (lane causal, E3a META-CAUSAL, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md
3.3, 3.5, 3.7 row CAUSAL, 7.2 row E3a): what the C library does, once per construction of a causal estimator made by
name, that the Python doors do at each fit on Python objects: read the constructor's fields and the nested models
(bindings/causal_unpack.mojo `logit_spec`, `linear_spec`, `clip_pair`, `float_pair`, `alpha_level`;
bindings/causal_ipw_door.mojo `_estimand`, `_weighting`, `trim_rule`; bindings/causal_dr_door.mojo `_seed` and the
DRLearner field checks; bindings/causal_match_door.mojo's field reads; bindings/causal_uplift_door.mojo `_pair`,
`_common_checks`) and admit the nuisance models as the linear family's members on this library's column
(bindings/causal_members_unpack.mojo `logit_member`, `linear_member`; the fit arguments the door overrides on a
default template, every other parameter its default). The result: the causal state's NEW words
(causal/causal_plans.mojo CAUSAL_W_*, the settings as numbers) and its admitted settings handed to the member
(`CausalPlans.mint`, core/handoff_store.mojo; NEW word 1).

THE CONTRACT (core/meta_admit_named.mojo, the E1 kind lanes' form):
  meta_admit_causal_serves(e)                     e's family is CAUSAL (all seven classes)
  meta_admit_causal(e, keys, values, mut nested)  the admitted plan: this library's route of the CAUSAL family and
                                                  e's kind (core/member_route_resolve.mojo `member_route`), its NEW
                                                  words; `nested` stays empty (the door runs no nested estimator's own
                                                  fit-stage checks: it reads five of its fields and admits a fresh
                                                  member from a default template)
and, for the causal function entry (causal/fn_entry.mojo, compute_propensity_score):
  causal_logit_admit(spec, c, penalty, who)       the LogisticRegression member of `spec` on this column
  causal_logit_own(spec, handle, who)             a LogisticRegression state as itself
  causal_propensity_settings(handle)              a LogisticRegressionPropensityModel state's admitted settings

THE DOOR'S ORDER IS KEPT. The doors read each field at FIT, after the data, and refuse there. Here nothing a Python
constructor accepts is refused: each field's refusal (Python's own conversion words: float(), int(), len(); then the
door's) is kept in `CausalNested.refusals` under its field code (CAUSAL_R_*), and the member raises it at the point
of the fit where the door reads that field (causal/causal_member.mojo). A nested model given by state handle is read
from the state's named values (the C state table, core/member_state_table.mojo `member_state_find`: its given values,
else its schema defaults) when the causal estimator is made: the caller may free the nested handle at once (spec
3.3: the META clones the nested specification); Python reads the object at each fit (a later set_params of the
nested state is not seen: make the causal estimator again, or set_params on it, which admits again).

THE NUISANCE MEMBERS are made as fn_entry's default model was (one body now: `causal_logit_admit`): the leaf
schema's words for the door's overrides (core/member_schema.mojo `schema_words_staged_on`), this library's route, the
family's capability union and the kind's mask asked once; the leaf schema's construct- and fit-stage checks of
those values run here (the door's leaf admission, `logistic_member_admit` / `linear_member_admit`, checks them) and
their refusal is kept as the CAUSAL_R_ADMIT refusal.

SECOND BINARY: compiled into the C library (and the Mojo API) only: it imports the route resolver and the C state
table. No state of its own (the hand-off store is core/handoff_store.mojo's, typed by causal/causal_plans.mojo).
Cost (AGENTS.md "Care"): once per construction (and once per compute_propensity_score call for its default model):
a handful of value reads, one route and one capability probe per nuisance model. Nothing per call or row.
Serial by nature.
"""
from core.seed_u64 import seed_word_of
from core.member_abi import (
    MemberPlan, MemberCall, member_call, member_kind_capabilities, MEMBER_OP_CAPABILITIES, MEMBER_CAN_FIT,
    MEMBER_CAN_EXPORT, MEMBER_CAN_PREDICT, MEMBER_CAN_TRANSFORM, MEMBER_GIL_FREE, MEMBER_GIL_DOOR,
)
from core.device_route import DEVICE_CPU
from core.member_families import MEMBER_FAMILY_CAUSAL, MEMBER_FAMILY_ENSEMBLE
from core.member_schema import schema_words_staged_on, schema_check_on, schema_repr, schema_str
from core.member_schema_cache import schema_estimator_ref
# (lane w55-schema-tables, 2026-12-13: the indexes are the index module's, not the table's: this file no longer
# compiles the schema hash. The three estimators are the linear unit's; their rows are asked of it at first use.)
# (lane w622-untangle-hubs: compile-time constants still, from their generated leaf; no scan, no name search)
from core.member_schema_index_names import (
    SCHEMA_INDEX_LOGISTICREGRESSION, SCHEMA_INDEX_LINEARREGRESSION, SCHEMA_INDEX_RIDGE,
)
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR,
    SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_STAGE_CONSTRUCT, SCHEMA_STAGE_FIT, SCHEMA_ESTIMATOR_CLASSIFIER,
)
from core.member_schema_text import schema_param_index, schema_parse_float, schema_parse_int, schema_float_repr
from core.member_own_word import logistic_owl_qn_solver
from core.member_lent import lent_len, lent_f64_ptr
from core.member_route_resolve import member_route, member_route_words
from core.member_route_rule import MEMBER_ROUTE_MODE_DEFAULT
from core.member_state_entry import member_state_find
from core.member_plan_cw import member_plan_cw_dict, member_plan_cw_table
from core.nested_regressor import nested_regressor_open
from core.nested_start import NESTED_LINEAR_LOGISTIC, NESTED_LINEAR_OLS, nested_start_linear, nested_start_open
from core.member_abi import MEMBER_CAN_PREDICT_PROBA
from causal.causal_plans import CAUSAL_GIVEN_PROPENSITY, given_at
from core.meta_words import MetaNested  # lane untangle2-meta: its definition (ensemble/meta_admit.mojo re-exported it)
from ensemble.meta_admit import meta_nested_of_handle  # a nested estimator fitted as itself (lane w1061)
# lane layer-rest (2026-12-10): this module moved unchanged from causal/ to ensemble/, beside the meta admission that
# calls it (ensemble/meta_admit_named.mojo) and the meta unit that answers its seam; it reads the causal family only
# through two leaves, the words (causal/causal_words.mojo) and the hand-off's words and types (causal/causal_plans.mojo;
# lane seams: its store is core/handoff_store.mojo's, shared code)
from causal.causal_words import (
    LogitSpec, LinearSpec, REG_OLS, REG_RIDGE, TRIM_NONE, TRIM_BOUNDS, TRIM_CRUMP, EST_ATE, EST_ATT,
    W_HORVITZ_THOMPSON, W_HAJEK, W_STABILIZED,
)
from causal.causal_plans import (
    CausalNested, CausalPlans, causal_reg_of, CAUSAL_REG_MODEL0, CAUSAL_REG_FINAL, CAUSAL_R_SPEC, CAUSAL_R_ADMIT, CAUSAL_R_CLIP, CAUSAL_R_ESTIMAND,
    CAUSAL_R_WEIGHTING, CAUSAL_R_ALPHA, CAUSAL_R_TRIM, CAUSAL_R_CV, CAUSAL_R_FINAL, CAUSAL_R_FEATURIZER, CAUSAL_R_MC,
    CAUSAL_R_CATEGORIES, CAUSAL_R_MINP, CAUSAL_R_SEED, CAUSAL_R_MISSING, CAUSAL_R_CALIPER, CAUSAL_R_RATIO,
    CAUSAL_R_JOBS, CAUSAL_KIND_PROPENSITY, CAUSAL_KIND_IPW, CAUSAL_KIND_DR, CAUSAL_KIND_MATCH, CAUSAL_KIND_S,
    CAUSAL_KIND_T, CAUSAL_KIND_X, CAUSAL_W_KIND, CAUSAL_W_STORE, CAUSAL_WORDS_PROPENSITY, CAUSAL_WORDS_IPW,
    CAUSAL_WORDS_DR, CAUSAL_WORDS_MATCH, CAUSAL_WORDS_META, CAUSAL_W_P_INTERCEPT, CAUSAL_W_P_CLIP,
    CAUSAL_W_IPW_ESTIMAND, CAUSAL_W_IPW_WEIGHTING, CAUSAL_W_IPW_ALPHA, CAUSAL_W_IPW_CLIP, CAUSAL_W_IPW_TRIM,
    CAUSAL_W_DR_ITERATIONS, CAUSAL_W_DR_MEDIAN, CAUSAL_W_DR_CATEGORIES, CAUSAL_W_META_CATEGORIES,
    CAUSAL_W_DR_CV, CAUSAL_W_DR_MINP, CAUSAL_W_DR_SEED, CAUSAL_W_M_HAS_CALIPER, CAUSAL_W_M_CALIPER,
    CAUSAL_W_M_REPLACE, CAUSAL_W_M_RATIO, CAUSAL_W_M_SHUFFLE, CAUSAL_W_M_SEED, causal_kind_name,
)


def meta_admit_causal_serves(e: SchemaEstimator) -> Bool:
    """Whether this admission serves schema estimator `e`: every class of the CAUSAL family. One compare."""
    return e.family == MEMBER_FAMILY_CAUSAL


# ------------------------------------------------------------------ Python's conversions of a named value


def _type_name(v: SchemaValue) -> String:
    """Python's type(v).__name__ of a named value (the doors print it: "(got int)"); a nested estimator's class name."""
    if v.kind == SCHEMA_VALUE_INT:
        return "int"
    if v.kind == SCHEMA_VALUE_FLOAT:
        return "float"
    if v.kind == SCHEMA_VALUE_BOOL:
        return "bool"
    if v.kind == SCHEMA_VALUE_TEXT:
        return "str"
    if v.kind == SCHEMA_VALUE_NONE:
        return "NoneType"
    if v.kind == SCHEMA_VALUE_NUMBERS:
        return "tuple"
    if v.kind == SCHEMA_VALUE_ARRAY:
        return "ndarray"
    if v.kind == SCHEMA_VALUE_DICT:
        return "dict"
    if v.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
        return "list"
    if v.kind == SCHEMA_VALUE_ESTIMATOR:
        try:
            return member_state_find(_handle(v))[].record.name.copy()
        except:
            return "object"
    return "object"


def _handle(v: SchemaValue) -> Int:
    """The state handle of an ESTIMATOR value (0: none)."""
    if len(v.handles) > 0:
        return Int(v.handles[0])
    return Int(v.integer)


def _count(v: SchemaValue) -> Int:
    """len() of a sequence value (-1: Python's len() refuses it)."""
    if v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY:
        if len(v.numbers) == 0 and v.lent_count > 0:
            return lent_len(v) if v.cols <= 0 else lent_len(v) // v.cols
        return len(v.numbers) if v.cols <= 0 else len(v.numbers) // v.cols
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.byte_length()
    if v.kind == SCHEMA_VALUE_DICT:
        return len(v.keys) if len(v.keys) > 0 else len(v.numbers) // 2
    if v.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
        return len(v.handles)
    return -1


def _element(v: SchemaValue, k: Int) -> Float64:
    """Element k of a NUMBERS / ARRAY value (a vector's)."""
    if len(v.numbers) == 0 and v.lent_count > 0:
        return lent_f64_ptr(v)[unsafe_offset=k]
    return v.numbers[k]


def _float_of_text(text: String) raises -> Float64:
    var parsed = schema_parse_float(text)
    if not parsed.ok:
        raise Error("ValueError: could not convert string to float: " + schema_repr(SchemaValue(SCHEMA_VALUE_TEXT, 0.0,
            text.copy())))
    return parsed.number


def _float(v: SchemaValue) raises -> Float64:
    """Python's float(v), in its words."""
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL:
        return v.number
    if v.kind == SCHEMA_VALUE_TEXT:
        return _float_of_text(v.text)
    raise Error("TypeError: float() argument must be a string or a real number, not '" + _type_name(v) + "'")


def _int(v: SchemaValue) raises -> Int:
    """Python's int(v), in its words (a float truncates toward zero)."""
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_BOOL:
        return Int(v.integer)
    if v.kind == SCHEMA_VALUE_FLOAT:
        var x = v.number
        if x != x:
            raise Error("ValueError: cannot convert float NaN to integer")
        if x > 9.2e18 or x < -9.2e18:
            raise Error("OverflowError: cannot convert float infinity to integer")
        return Int(x)
    if v.kind == SCHEMA_VALUE_TEXT:
        var parsed = schema_parse_int(v.text)
        if not parsed.ok:
            raise Error("ValueError: invalid literal for int() with base 10: " + schema_repr(v))
        return Int(parsed.integer)
    raise Error("TypeError: int() argument must be a string, a bytes-like object or a real number, not '"
        + _type_name(v) + "'")


def _truthy(v: SchemaValue) -> Bool:
    """Python's bool(v)."""
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL:
        return v.number != 0.0
    if v.kind == SCHEMA_VALUE_NONE:
        return False
    if v.kind == SCHEMA_VALUE_ESTIMATOR:
        return True
    return _count(v) > 0


def _is_text(v: SchemaValue, word: String) -> Bool:
    return v.kind == SCHEMA_VALUE_TEXT and v.text == word


def _pair(v: SchemaValue, who: String, name: String) raises -> Tuple[Float64, Float64]:
    """The door's `float_pair`: len() == 2, then float() of each element."""
    var n = _count(v)
    if n < 0:
        raise Error("TypeError: object of type '" + _type_name(v) + "' has no len()")
    if n != 2:
        raise Error("ValueError: " + who + ": " + name + " must be a pair of numbers")
    if v.kind == SCHEMA_VALUE_TEXT:
        var bytes = v.text.as_bytes()
        return (_float_of_text(chr(Int(bytes[0]))), _float_of_text(chr(Int(bytes[1]))))
    if v.kind == SCHEMA_VALUE_DICT:
        raise Error("KeyError: 0")
    if v.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
        raise Error("TypeError: float() argument must be a string or a real number, not '" + _nested_name(
            Int(v.handles[0])) + "'")
    return (_element(v, 0), _element(v, 1))


def _nested_name(handle: Int) -> String:
    try:
        return member_state_find(handle)[].record.name.copy()
    except:
        return "object"


def _final(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], name: String) -> SchemaValue:
    """Parameter `name`'s final value: the one given, else its schema default (what the Python attribute holds)."""
    for k in range(len(keys)):  # small-loop(the named values of one construction)
        if keys[k] == name:
            return values[k].copy()
    var j = schema_param_index(e, name)
    if j >= 0:
        return e.params[j].default_value.copy()
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("None"))


def _nested_final(handle: Int, name: String) raises -> SchemaValue:
    """A nested state's parameter `name` (its given value, else its schema default): the Python attribute the door
    reads (`py_attr(model, name)`)."""
    var entry = member_state_find(handle)
    ref record = entry[].record
    for k in range(len(record.keys)):  # small-loop(the nested state's named values)
        if record.keys[k] == name:
            return record.values[k].copy()
    if record.index >= 0:
        ref e = schema_estimator_ref(record.index)[]
        var j = schema_param_index(e, name)
        if j >= 0:
            return e.params[j].default_value.copy()
    raise Error("AttributeError: '" + record.name + "' object has no attribute '" + name + "'")


# ------------------------------------------------------------------ the nuisance models (the door's logit_spec / linear_spec)


struct _Logit(Copyable, Movable):
    """The door's `logit_spec` result and what its `logit_member` writes into the template: C and penalty. `handle`: the
    LogisticRegression state that is fitted as itself (`causal_logit_own`), 0 for the template's."""
    var spec: LogitSpec
    var c: Float64
    var penalty: SchemaValue
    var handle: Int

    def __init__(out self):
        self.spec = LogitSpec(1.0, 1.0e-4, 1000, True)
        self.c = 1.0
        self.penalty = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("l2"))
        self.handle = 0


def _logit_fields(c_v: SchemaValue, pen_v: SchemaValue, own: Bool, tol_v: SchemaValue, it_v: SchemaValue,
                  fi_v: SchemaValue, who: String, name: String) raises -> _Logit:
    """`logit_spec`'s reads of a model's fields, in its order and words (bindings/causal_unpack.mojo:215-232). `own`: a
    LogisticRegression, whose penalty and other parameters its own admission reads; a LogisticRegressionPropensityModel's
    penalty is 'l1', 'l2' or None."""
    var out = _Logit()
    var c = _float(c_v)
    if not (c > 0.0):
        raise Error("ValueError: " + who + ": " + name + ".C must be positive")
    var l2 = 1.0 / c
    if not own:
        if pen_v.kind == SCHEMA_VALUE_NONE:
            l2 = 0.0
        elif not (_is_text(pen_v, "l1") or _is_text(pen_v, "l2")):
            raise Error("ValueError: " + who + ": " + name + ".penalty must be 'l1', 'l2' or None (an elastic-net propensity "
                        + "takes a LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=...))")
        out.penalty = pen_v.copy()
    var tol = _float(tol_v)
    if not (tol > 0.0):
        raise Error("ValueError: " + who + ": " + name + ".tol must be positive")
    var max_iter = _int(it_v)
    if max_iter < 1:
        raise Error("ValueError: " + who + ": " + name + ".max_iter must be at least 1")
    out.spec = LogitSpec(l2, tol, max_iter, _truthy(fi_v))
    out.c = c
    return out^


def _logit_of(v: SchemaValue, who: String, name: String) raises -> _Logit:
    """`logit_spec(model)`: None or 'auto' is LogisticRegression(); a LogisticRegression is fitted as itself
    (`causal_logit_own`); a LogisticRegressionPropensityModel state is read for C, penalty, tol, max_iter and
    fit_intercept; anything else is refused in the door's words."""
    if v.kind == SCHEMA_VALUE_NONE or _is_text(v, "auto"):
        return _Logit()
    var cls = _type_name(v)
    if v.kind != SCHEMA_VALUE_ESTIMATOR or (cls != "LogisticRegression" and cls != "LogisticRegressionPropensityModel"):
        raise _model_refusal(who, name, cls, True)
    var h = _handle(v)
    var lr = cls == "LogisticRegression"
    var out = _logit_fields(_nested_final(h, "C"), _nested_final(h, "penalty"), lr, _nested_final(h, "tol"),
                            _nested_final(h, "max_iter"), _nested_final(h, "fit_intercept"), who, name)
    if lr:
        out.handle = h
    return out^


def _linear_of_handle(h: Int, kind: Int, cls: String, who: String, name: String) raises -> LinearSpec:
    if kind != SCHEMA_VALUE_ESTIMATOR or (cls != "LinearRegression" and cls != "Ridge"):
        raise _model_refusal(who, name, cls, False)
    var intercept = _truthy(_nested_final(h, "fit_intercept"))
    if cls == "Ridge":
        var alpha = _float(_nested_final(h, "alpha"))
        if not (alpha >= 0.0):
            raise Error("ValueError: " + who + ": " + name + ".alpha must be non-negative")
        return LinearSpec(REG_RIDGE, alpha, intercept)
    return LinearSpec(REG_OLS, 0.0, intercept)


def _linear_of(v: SchemaValue, who: String, name: String) raises -> LinearSpec:
    """`linear_spec(model)`: None or 'auto' is LinearRegression(); a LinearRegression (its fit_intercept) or Ridge
    (alpha >= 0, fit_intercept) state; anything else refused in the door's words."""
    if v.kind == SCHEMA_VALUE_NONE or _is_text(v, "auto"):
        return LinearSpec(REG_OLS, 0.0, True)
    return _linear_of_handle(_handle(v) if v.kind == SCHEMA_VALUE_ESTIMATOR else 0, v.kind, _type_name(v), who, name)


struct _ArmModel(Copyable, Movable):
    """One arm's model as given, and what a refusal calls it."""
    var model: SchemaValue
    var name: String

    def __init__(out self, var model: SchemaValue, var name: String):
        self.model = model^
        self.name = name^


def _estimator_value(handle: Int) -> SchemaValue:
    var one = SchemaValue(SCHEMA_VALUE_ESTIMATOR, 0.0, String(""))
    one.handles.append(Int64(handle))
    return one^


def _arm_models(v: SchemaValue, arms: Int, who: String, name: String, mut listed: Int) raises -> List[_ArmModel]:
    """econml's `models` (the door's `_pair`): one estimator for every arm (two copies, the control's and the treatments'), or
    one an arm, the control's first. `arms`: how many `categories` names, 0 when the fit counts them; `listed`: how many
    estimators another list of the learner gave (0: none), and this one's after."""
    var models = List[_ArmModel]()
    if v.kind == SCHEMA_VALUE_ESTIMATOR_LIST or v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY:
        var count = _count(v)
        if count < 2 or (arms > 0 and count != arms) or (listed > 0 and count != listed):
            var told = "ValueError: " + who + ": " + name + (" must be one estimator or one for each treatment, the control's "
                                                             + "first: got ") + String(count)
            if arms > 0 or listed > 0:
                told += " for " + String(arms if arms > 0 else listed)
            raise Error(told)
        listed = count
        if v.kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            # a tuple of numbers: each element's class is float
            raise _model_refusal(who, name + "[0]", String("float"), False)
        for a in range(count):  # small-loop(the arms' models)
            var h = Int(v.handles[a])
            models.append(_ArmModel(_estimator_value(h) if h > 0 else SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("")),
                                    name + "[" + String(a) + "]"))
        return models^
    models.append(_ArmModel(v.copy(), name.copy()))
    models.append(_ArmModel(v.copy(), name.copy()))
    return models^


def _linear_arms(v: SchemaValue, arms: Int, who: String, name: String, mut listed: Int) raises -> List[LinearSpec]:
    """`_arm_models` over the linear family's own."""
    var models = _arm_models(v, arms, who, name, listed)
    var specs = List[LinearSpec]()
    for a in range(len(models)):  # small-loop(the arms' models)
        specs.append(_linear_of(models[a].model, who, models[a].name))
    return specs^


# ------------------------------------------------------------------ models of any class (causal/given_models.mojo)


def _model_refusal(who: String, name: String, cls: String, propensity: Bool) -> Error:
    return Error("TypeError: " + who + ": " + name + " must be None or a " + ("classifier with predict_proba" if propensity
                 else "regressor") + " (got " + cls + ")")


def _linear_model(v: SchemaValue, propensity: Bool) raises -> Bool:
    """Whether a model is fitted as the linear family's own member, from the settings that `_logit_of` / `_linear_of` read: a
    LogisticRegression or its propensity model; a LinearRegression or a Ridge given no other setting. A value that is no
    estimator is theirs to read or refuse."""
    if v.kind != SCHEMA_VALUE_ESTIMATOR:
        return True
    var cls = _type_name(v)
    if propensity:
        return cls == "LogisticRegression" or cls == "LogisticRegressionPropensityModel"
    if cls != "LinearRegression" and cls != "Ridge":
        return False
    ref record = member_state_find(_handle(v))[].record
    ref e = schema_estimator_ref(record.index)[]
    for k in range(len(record.keys)):  # small-loop(the model's named values)
        if (record.keys[k] == "fit_intercept" or record.keys[k] == "alpha" or record.keys[k] == "copy_X"
                or record.keys[k] == "n_jobs" or record.keys[k] == "device"):
            continue
        var j = schema_param_index(e, record.keys[k])
        if j < 0 or schema_str(record.values[k]) != schema_str(e.params[j].default_value):
            return False  # (positive=True, a Ridge's solver: such a model is fitted as itself)
    return True


def _open_model(v: SchemaValue, who: String, name: String, propensity: Bool) raises -> Int:
    """The learner's own unfitted copy of one model (core/nested_start.mojo), which it lets go (`CausalNested.let_go`): any
    classifier with predict_proba, or any regressor, its construct- and fit-stage checks run here in its own words; for None,
    'auto' or a LogisticRegressionPropensityModel, the linear model they stand for."""
    var cls = _type_name(v)
    if v.kind != SCHEMA_VALUE_ESTIMATOR or cls == "LogisticRegressionPropensityModel":
        if not propensity:
            var spec = _linear_of(v, who, name)
            return nested_start_linear(NESTED_LINEAR_OLS, [1.0 if spec.intercept else 0.0])
        var lg = _logit_of(v, who, name)
        var penalty = 0.0
        if lg.penalty.kind != SCHEMA_VALUE_NONE:
            penalty = 1.0 if _is_text(lg.penalty, "l1") else 2.0
        return nested_start_linear(NESTED_LINEAR_LOGISTIC, [lg.c, lg.spec.tol, Float64(lg.spec.max_iter),
                                                            1.0 if lg.spec.intercept else 0.0, penalty])
    ref record = member_state_find(_handle(v))[].record
    var asks = MEMBER_CAN_FIT | (MEMBER_CAN_PREDICT_PROBA if propensity else MEMBER_CAN_PREDICT)
    var classifier = record.role == SCHEMA_ESTIMATOR_CLASSIFIER
    if (record.mask & asks) != asks or classifier != propensity or record.index < 0:
        raise _model_refusal(who, name, cls, propensity)
    ref e = schema_estimator_ref(record.index)[]
    if e.family != MEMBER_FAMILY_ENSEMBLE:  # (a meta-estimator's own were made at its construction)
        schema_check_on(e, record.keys, record.values, SCHEMA_STAGE_CONSTRUCT, True)
        schema_check_on(e, record.keys, record.values, SCHEMA_STAGE_FIT, True)
    return nested_start_open(_handle(v))


def _open_propensity(mut settings: CausalNested, v: SchemaValue, who: String, name: String) raises:
    settings.given[CAUSAL_GIVEN_PROPENSITY] = _open_model(v, who, name, True)


def _meta_opened(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], who: String, named: Int,
                 mut settings: CausalNested) raises -> Bool:
    """Whether one of a meta-learner's models is not the linear family's own; then every one of them is opened."""
    var kind = e.kind
    var listed = 0
    var outcome = List[_ArmModel]()
    var effect = List[_ArmModel]()
    var share = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("None"))
    if kind == CAUSAL_KIND_S:
        outcome.append(_ArmModel(_final(e, keys, values, "overall_model"), String("overall_model")))
    else:
        outcome = _arm_models(_final(e, keys, values, "models"), named, who, "models", listed)
    if kind == CAUSAL_KIND_X:
        share = _final(e, keys, values, "propensity_model")
        effect = outcome.copy()
        var cm = _final(e, keys, values, "cate_models")
        if cm.kind != SCHEMA_VALUE_NONE:
            effect = _arm_models(cm, named, who, "cate_models", listed)
    var linear = _linear_model(share, True)
    for a in range(len(outcome)):  # small-loop(the arms' models)
        linear = linear and _linear_model(outcome[a].model, False)
    for a in range(len(effect)):  # small-loop(the arms' models)
        linear = linear and _linear_model(effect[a].model, False)
    if linear:
        return False
    settings.listed = listed
    var arms = max(len(outcome), len(effect))
    while len(settings.regs) <= causal_reg_of(max(arms, 2) - 1, True):  # small-loop(two slots more an arm past the second)
        settings.regs.append(LinearSpec(REG_OLS, 0.0, True))
    settings.given = List[Int](length=given_at(len(settings.regs)), fill=0)
    for a in range(arms):  # small-loop(the arms' models; one estimator is every later arm's)
        ref own = outcome[min(a, len(outcome) - 1)]
        settings.given[given_at(causal_reg_of(a, False))] = _open_model(own.model, who, own.name, False)
        if kind == CAUSAL_KIND_X:
            ref of_effect = effect[min(a, len(effect) - 1)]
            settings.given[given_at(causal_reg_of(a, True))] = _open_model(of_effect.model, who, of_effect.name, False)
    if kind == CAUSAL_KIND_X:
        _open_propensity(settings, share, who, "propensity_model")
    return True


# ------------------------------------------------------------------ the nuisance members (the door's logit_member / linear_member)


def _admitted_flags(mut plan: MemberPlan, who: String, cls: String) raises -> Int:
    """The family's capability union (MEMBER_OP_CAPABILITIES with no state) and the kind's mask; the door's
    ImportError when the member cannot fit and export (bindings/causal_members_unpack.mojo:87-90)."""
    var probe = MemberCall(plan.route)
    plan.member.capabilities = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)
    var mask = member_kind_capabilities(plan)
    if (mask & (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT)) != (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT):
        raise Error("ImportError: " + who + ": the " + cls + " member cannot fit and export its coefficients")
    return mask


def _leaf_plan(index: Int, keys: List[String], values: List[SchemaValue]) raises -> MemberPlan:
    """A leaf estimator's member on this library's column from its named values: the leaf schema's construct- and
    fit-stage checks (its admission's), its words, its route (what `mojolearn_estimator_new_named` makes)."""
    ref e = schema_estimator_ref(index)[]
    schema_check_on(e, keys, values, SCHEMA_STAGE_CONSTRUCT, True)
    schema_check_on(e, keys, values, SCHEMA_STAGE_FIT, True)
    var packed = schema_words_staged_on(e, keys, values)
    var plan = member_route(e.family, e.kind, packed.device, MEMBER_ROUTE_MODE_DEFAULT, -1)
    member_route_words(e.family, e.kind, plan, packed.words)
    plan.params = packed.words.copy()
    return plan^


def _bool_value(b: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if b else 0.0, Int64(1 if b else 0), String("True") if b else String("False"))


def causal_logit_own(mut spec: LogitSpec, handle: Int, who: String, arms: Int = 2) raises:
    """A LogisticRegression state as the propensity model, fitted as itself (lane w1061; econml takes any classifier): its
    own words, fit options (the solver, intercept_scaling) and class weights, on the library it was made by. Its
    construct- and fit-stage checks run here, in its own words. The treatment is the classes 0 and 1 of every fit, so a
    class_weight dict's table is made once, here; with `arms` 0 the fit counts the treatments and makes it."""
    var nested = meta_nested_of_handle(handle)
    ref e = schema_estimator_ref(nested.index)[]
    schema_check_on(e, nested.keys, nested.values, SCHEMA_STAGE_CONSTRUCT, True)
    schema_check_on(e, nested.keys, nested.values, SCHEMA_STAGE_FIT, True)
    if (nested.mask & (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT)) != (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT):
        raise Error("ImportError: " + who + ": the LogisticRegression member cannot fit and export its coefficients")
    var plan = nested.plan.copy()
    plan.classes = 2
    if arms > 0 and member_plan_cw_dict(plan):
        member_plan_cw_table(plan, arms)
    spec.parallel = (nested.mask & MEMBER_GIL_FREE) != 0 and plan.route.device == DEVICE_CPU
    spec.release = (nested.mask & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) != 0
    spec.plan = plan^


def causal_logit_admit(mut spec: LogitSpec, c: Float64, penalty: SchemaValue, who: String) raises:
    """The door's `logit_member`: LogisticRegression with the door's overrides (C, penalty, tol, max_iter,
    fit_intercept, class_weight None; every other parameter its default, but for an l1 penalty's solver, OWL-QN) as the
    linear family's member on this library's column; `spec.plan`, `spec.parallel` (MEMBER_GIL_FREE on the CPU route) and
    `spec.release` (bindings/causal_members_unpack.mojo `_on_workers` and its release rule)."""
    var keys: List[String] = ["C", "penalty", "tol", "max_iter", "fit_intercept", "class_weight"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, c, schema_float_repr(c)))
    values.append(penalty.copy())
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, spec.tol, schema_float_repr(spec.tol)))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(spec.max_iter), Int64(spec.max_iter), String(spec.max_iter)))
    values.append(_bool_value(spec.intercept))
    values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("None")))
    if _is_text(penalty, "l1"):
        keys.append("solver")
        values.append(logistic_owl_qn_solver())  # (its code is 0, the solver word of a plan without fit options)
    var plan = _leaf_plan(SCHEMA_INDEX_LOGISTICREGRESSION, keys, values)
    plan.classes = 2
    var mask = _admitted_flags(plan, who, "LogisticRegression")
    spec.parallel = (mask & MEMBER_GIL_FREE) != 0 and plan.route.device == DEVICE_CPU
    spec.release = (mask & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) != 0
    spec.plan = plan^


def causal_linear_admit(mut spec: LinearSpec, who: String) raises:
    """The door's `linear_member`: LinearRegression (fit_intercept) or Ridge (alpha, fit_intercept), every other
    parameter its default, as the linear family's member on this library's column."""
    var keys: List[String] = ["fit_intercept"]
    var values = List[SchemaValue]()
    values.append(_bool_value(spec.intercept))
    var index = SCHEMA_INDEX_LINEARREGRESSION
    var cls = String("LinearRegression")
    if spec.kind == REG_RIDGE:
        keys.append("alpha")
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, spec.alpha, schema_float_repr(spec.alpha)))
        index = SCHEMA_INDEX_RIDGE
        cls = "Ridge"
    var plan = _leaf_plan(index, keys, values)
    plan.classes = 0
    var mask = _admitted_flags(plan, who, cls)
    spec.parallel = (mask & MEMBER_GIL_FREE) != 0 and plan.route.device == DEVICE_CPU
    spec.release = (mask & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) != 0
    spec.plan = plan^


# ------------------------------------------------------------------ the fields of each class, in its door's order


def _keep(mut settings: CausalNested, field: Int, error: Error):
    if settings.refusals[field].byte_length() == 0:
        settings.refusals[field] = String(error)


def _clip(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], who: String,
          mut words: List[Float64], at: Int, mut settings: CausalNested):
    """`clip_pair(clip_bounds)`: 0 < lower <= upper < 1."""
    try:
        var lh = _pair(_final(e, keys, values, "clip_bounds"), who, "clip_bounds")
        if not (lh[0] > 0.0 and lh[0] <= lh[1] and lh[1] < 1.0):
            raise Error("ValueError: " + who + ": clip_bounds must satisfy 0 < lower <= upper < 1")
        words[at] = lh[0]
        words[at + 1] = lh[1]
    except error:
        _keep(settings, CAUSAL_R_CLIP, error)


def _seed(v: SchemaValue, who: String) raises -> Int:
    """random_state: None is 0 (an identical fit needs one stream); an integer >= 0 otherwise."""
    if v.kind == SCHEMA_VALUE_NONE:
        return 0
    var s = _int(v)
    if s < 0:
        raise Error("ValueError: " + who + ": random_state must be None or a non-negative integer")
    return s


def _admit_logit(mut settings: CausalNested, lg: _Logit, who: String, arms: Int = 2):
    try:
        if lg.handle != 0:
            causal_logit_own(settings.logit, lg.handle, who, arms)
        else:
            causal_logit_admit(settings.logit, lg.c, lg.penalty, who)
    except error:
        _keep(settings, CAUSAL_R_ADMIT, error)


def _admit_reg(mut settings: CausalNested, which: Int, who: String):
    try:
        causal_linear_admit(settings.regs[which], who)
    except error:
        _keep(settings, CAUSAL_R_ADMIT, error)


def _propensity(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], who: String,
                mut words: List[Float64], mut settings: CausalNested):
    """LogisticRegressionPropensityModel.fit (bindings/causal_ipw_door.mojo `causal_propensity_fit`): logit_spec of
    the model itself, its member, clip_pair; predict reads fit_intercept and clip_bounds."""
    var lg = _Logit()
    var spec_ok = True
    try:
        lg = _logit_fields(_final(e, keys, values, "C"), _final(e, keys, values, "penalty"), False,
                           _final(e, keys, values, "tol"),
                           _final(e, keys, values, "max_iter"), _final(e, keys, values, "fit_intercept"), who, "model")
        settings.logit = lg.spec.copy()
    except error:
        spec_ok = False
        _keep(settings, CAUSAL_R_SPEC, error)
    if spec_ok:
        _admit_logit(settings, lg, who)
    words[CAUSAL_W_P_INTERCEPT] = 1.0 if _truthy(_final(e, keys, values, "fit_intercept")) else 0.0
    _clip(e, keys, values, who, words, CAUSAL_W_P_CLIP, settings)


def _ipw(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], who: String, mut words: List[Float64],
         mut settings: CausalNested):
    """IPWEstimator.fit (bindings/causal_ipw_door.mojo `causal_ipw_fit` :456-462): estimand, weighting, alpha,
    clip_bounds, trim, then logit_spec(propensity_model); its member when no scores are given."""
    var v = _final(e, keys, values, "estimand")
    if _is_text(v, "ate"):
        words[CAUSAL_W_IPW_ESTIMAND] = Float64(EST_ATE)
    elif _is_text(v, "att"):
        words[CAUSAL_W_IPW_ESTIMAND] = Float64(EST_ATT)
    else:
        settings.refusals[CAUSAL_R_ESTIMAND] = "ValueError: " + who + ": estimand must be 'ate' or 'att'"
    v = _final(e, keys, values, "weighting")
    if _is_text(v, "horvitz_thompson"):
        words[CAUSAL_W_IPW_WEIGHTING] = Float64(W_HORVITZ_THOMPSON)
    elif _is_text(v, "hajek"):
        words[CAUSAL_W_IPW_WEIGHTING] = Float64(W_HAJEK)
    elif _is_text(v, "stabilized"):
        words[CAUSAL_W_IPW_WEIGHTING] = Float64(W_STABILIZED)
    else:
        settings.refusals[CAUSAL_R_WEIGHTING] = ("ValueError: " + who
            + ": weighting must be 'horvitz_thompson', 'hajek' or 'stabilized'")
    try:
        var alpha = _float(_final(e, keys, values, "alpha"))
        if not (alpha > 0.0 and alpha < 1.0):
            raise Error("ValueError: " + who + ": alpha must be in (0, 1)")
        words[CAUSAL_W_IPW_ALPHA] = alpha
    except error:
        _keep(settings, CAUSAL_R_ALPHA, error)
    _clip(e, keys, values, who, words, CAUSAL_W_IPW_CLIP, settings)
    # trim_rule: None, 'crump', or a (lower, upper) pair with 0 <= lower <= upper <= 1
    words[CAUSAL_W_IPW_TRIM] = Float64(TRIM_NONE)
    words[CAUSAL_W_IPW_TRIM + 1] = 0.0
    words[CAUSAL_W_IPW_TRIM + 2] = 1.0
    try:
        var t = _final(e, keys, values, "trim")
        if t.kind == SCHEMA_VALUE_NONE:
            pass
        elif t.kind == SCHEMA_VALUE_TEXT:
            if t.text != "crump":
                raise Error("ValueError: " + who + ": trim must be None, 'crump' or a (lower, upper) pair")
            words[CAUSAL_W_IPW_TRIM] = Float64(TRIM_CRUMP)
        else:
            var lh = _pair(t, who, "trim")
            if not (lh[0] >= 0.0 and lh[0] <= lh[1] and lh[1] <= 1.0):
                raise Error("ValueError: " + who + ": trim bounds must satisfy 0 <= lower <= upper <= 1")
            words[CAUSAL_W_IPW_TRIM] = Float64(TRIM_BOUNDS)
            words[CAUSAL_W_IPW_TRIM + 1] = lh[0]
            words[CAUSAL_W_IPW_TRIM + 2] = lh[1]
    except error:
        _keep(settings, CAUSAL_R_TRIM, error)
    try:
        var share = _final(e, keys, values, "propensity_model")
        if not _linear_model(share, True):  # (causal/given_models.mojo)
            settings.given = [0]
            _open_propensity(settings, share, who, "propensity_model")
            return
        var lg = _logit_of(share, who, "propensity_model")
        settings.logit = lg.spec.copy()
        _admit_logit(settings, lg, who)
    except error:
        _keep(settings, CAUSAL_R_SPEC, error)


def _categories(v: SchemaValue, who: String, mut words: List[Float64], at: Int, mut settings: CausalNested):
    """`categories` into the class's last NEW words: their count at `at` (0: 'auto', the sorted values of the fit's T), then
    their values, the first the control's."""
    words[at] = 0.0
    if _is_text(v, "auto"):
        return
    try:
        if v.kind != SCHEMA_VALUE_NUMBERS and v.kind != SCHEMA_VALUE_ARRAY:
            raise Error("TypeError: " + who + ": categories must be 'auto' or the treatment's values, numbers, the control's "
                        + "first (got " + _type_name(v) + ")")
        var count = _count(v)
        if count < 2:
            raise Error("ValueError: " + who + ": categories must hold at least two treatments, got " + String(count))
        for c in range(count):  # small-loop(the treatments)
            var value = _element(v, c)
            if value != value:
                raise Error("ValueError: " + who + ": categories holds a NaN")
            for b in range(c):  # small-loop(the treatments before it)
                if words[at + 1 + b] == value:
                    raise Error("ValueError: " + who + ": categories holds a treatment twice")
            words.append(value)
        words[at] = Float64(count)
    except error:
        _keep(settings, CAUSAL_R_CATEGORIES, error)


def _nested_clone(v: SchemaValue, who: String, name: String, needs: Int, noun: String) raises -> Int:
    """The learner's own clone of a nested estimator it fits as itself (causal/final_model.mojo), 0 for None: `noun`, whose
    class answers `needs`, its construct- and fit-stage checks run here in its own words. Closed with the learner."""
    if v.kind == SCHEMA_VALUE_NONE:
        return 0
    if v.kind != SCHEMA_VALUE_ESTIMATOR or _handle(v) <= 0:
        raise Error("TypeError: " + who + ": " + name + " must be None or " + noun + " (got " + _type_name(v) + ")")
    var h = _handle(v)
    ref record = member_state_find(h)[].record
    var asks = MEMBER_CAN_FIT | needs
    if (record.mask & asks) != asks or record.role == SCHEMA_ESTIMATOR_CLASSIFIER or record.index < 0:
        raise Error("TypeError: " + who + ": " + name + " must be None or " + noun + " (got " + record.name + ")")
    ref nested = schema_estimator_ref(record.index)[]
    if nested.family != MEMBER_FAMILY_ENSEMBLE:  # (a meta-estimator's own were made at its construction)
        schema_check_on(nested, record.keys, record.values, SCHEMA_STAGE_CONSTRUCT, True)
        schema_check_on(nested, record.keys, record.values, SCHEMA_STAGE_FIT, True)
    return nested_regressor_open(h, -1)


def _dr(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], who: String, mut words: List[Float64],
        mut settings: CausalNested):
    """DRLearner.fit (bindings/causal_dr_door.mojo `causal_dr_fit` :128-160): cv, model_final, featurizer, mc_iters,
    categories, min_propensity, random_state, then logit_spec(model_propensity), linear_spec(model_regression), and
    the three members (propensity, regression, the final least-squares model)."""
    try:
        var k = _int(_final(e, keys, values, "cv"))
        if k < 2:
            raise Error("ValueError: DRLearner: cv must be an integer >= 2")
        words[CAUSAL_W_DR_CV] = Float64(k)
    except error:
        _keep(settings, CAUSAL_R_CV, error)
    try:
        settings.final = _nested_clone(_final(e, keys, values, "model_final"), who, "model_final", MEMBER_CAN_PREDICT,
                                       "a regressor")
    except error:
        _keep(settings, CAUSAL_R_FINAL, error)
    try:
        settings.featurizer = _nested_clone(_final(e, keys, values, "featurizer"), who, "featurizer", MEMBER_CAN_TRANSFORM,
                                            "a transformer")
    except error:
        _keep(settings, CAUSAL_R_FEATURIZER, error)
    try:
        var iterations = _final(e, keys, values, "mc_iters")
        words[CAUSAL_W_DR_ITERATIONS] = 1.0
        if iterations.kind != SCHEMA_VALUE_NONE:
            var m = _int(iterations)
            if m < 0:
                raise Error("ValueError: DRLearner: mc_iters must be None or an integer >= 0, got " + String(m))
            words[CAUSAL_W_DR_ITERATIONS] = Float64(max(m, 1))  # (econml's `self.mc_iters or 1`: 0 is None)
        var how = _final(e, keys, values, "mc_agg")
        if not (_is_text(how, "mean") or _is_text(how, "median")):
            raise Error("ValueError: Parameter `mc_agg` must be one of {'mean', 'median'}. Got " + schema_str(how))
        words[CAUSAL_W_DR_MEDIAN] = 1.0 if how.text == "median" else 0.0
    except error:
        _keep(settings, CAUSAL_R_MC, error)
    _categories(_final(e, keys, values, "categories"), who, words, CAUSAL_W_DR_CATEGORIES, settings)
    try:
        var mp = _float(_final(e, keys, values, "min_propensity"))
        if not (mp > 0.0 and mp < 0.5):
            raise Error("ValueError: DRLearner: min_propensity must be in (0, 0.5)")
        words[CAUSAL_W_DR_MINP] = mp
    except error:
        _keep(settings, CAUSAL_R_MINP, error)
    try:
        words[CAUSAL_W_DR_SEED] = seed_word_of(_seed(_final(e, keys, values, "random_state"), who))  # exact bits
    except error:
        _keep(settings, CAUSAL_R_SEED, error)
    var lg = _Logit()
    var specs_ok = True
    try:
        var share = _final(e, keys, values, "model_propensity")
        var outcome = _final(e, keys, values, "model_regression")
        if not (_linear_model(share, True) and _linear_model(outcome, False)):  # (causal/given_models.mojo)
            settings.given = [0, 0]
            _open_propensity(settings, share, who, "model_propensity")
            settings.given[given_at(CAUSAL_REG_MODEL0)] = _open_model(outcome, who, "model_regression", False)
            _admit_reg(settings, CAUSAL_REG_FINAL, who)
            return
        lg = _logit_of(share, who, "model_propensity")
        settings.logit = lg.spec.copy()
        settings.regs[CAUSAL_REG_MODEL0] = _linear_of(outcome, who, "model_regression")
    except error:
        specs_ok = False
        _keep(settings, CAUSAL_R_SPEC, error)
    if specs_ok:
        _admit_logit(settings, lg, who, 0)
        _admit_reg(settings, CAUSAL_REG_MODEL0, who)
        _admit_reg(settings, CAUSAL_REG_FINAL, who)


def _match(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], who: String, mut words: List[Float64],
           mut settings: CausalNested):
    """NearestNeighborMatch.match / estimate_att (bindings/causal_match_door.mojo :43-64): caliper, replace, ratio,
    shuffle, random_state, n_jobs."""
    try:
        var c = _final(e, keys, values, "caliper")
        if c.kind != SCHEMA_VALUE_NONE:
            var caliper = _float(c)
            if not (caliper >= 0.0):
                raise Error("ValueError: NearestNeighborMatch: caliper must be None or a non-negative number")
            words[CAUSAL_W_M_HAS_CALIPER] = 1.0
            words[CAUSAL_W_M_CALIPER] = caliper
    except error:
        _keep(settings, CAUSAL_R_CALIPER, error)
    words[CAUSAL_W_M_REPLACE] = 1.0 if _truthy(_final(e, keys, values, "replace")) else 0.0
    try:
        var ratio = _int(_final(e, keys, values, "ratio"))
        if ratio < 1:
            raise Error("ValueError: NearestNeighborMatch: ratio must be an integer >= 1")
        words[CAUSAL_W_M_RATIO] = Float64(ratio)
    except error:
        _keep(settings, CAUSAL_R_RATIO, error)
    words[CAUSAL_W_M_SHUFFLE] = 1.0 if _truthy(_final(e, keys, values, "shuffle")) else 0.0
    try:
        words[CAUSAL_W_M_SEED] = seed_word_of(_seed(_final(e, keys, values, "random_state"), who))  # exact bits
    except error:
        _keep(settings, CAUSAL_R_SEED, error)
    try:
        var jobs = _final(e, keys, values, "n_jobs")
        if jobs.kind != SCHEMA_VALUE_NONE and _int(jobs) != -1:
            raise Error("ValueError: NearestNeighborMatch: n_jobs must be -1 (the host's cores are always used)")
    except error:
        _keep(settings, CAUSAL_R_JOBS, error)


def _meta(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], who: String, mut words: List[Float64],
          mut settings: CausalNested):
    """The S-, T- and X-learner's fit (bindings/causal_uplift_door.mojo `causal_meta_fit` :61-66, :131-164):
    categories and allow_missing first, then the models in the door's order and their members."""
    _categories(_final(e, keys, values, "categories"), who, words, CAUSAL_W_META_CATEGORIES, settings)
    var named = Int(words[CAUSAL_W_META_CATEGORIES])  # 0: the fit counts the treatments
    var arms = 2  # how many outcome models are kept: the control's and the treatments', or one for each of a list
    if _truthy(_final(e, keys, values, "allow_missing")):
        settings.refusals[CAUSAL_R_MISSING] = "NotImplementedError: " + who + ": allow_missing must be False (X must be finite)"
    var kind = e.kind
    var lg = _Logit()
    var specs_ok = True
    try:
        if _meta_opened(e, keys, values, who, named, settings):  # (causal/given_models.mojo)
            return
        if kind == CAUSAL_KIND_S:
            settings.regs[CAUSAL_REG_MODEL0] = _linear_of(_final(e, keys, values, "overall_model"), who, "overall_model")
        else:
            var ms = _linear_arms(_final(e, keys, values, "models"), named, who, "models", settings.listed)
            var cs = ms.copy()  # the effect models': the outcome models' estimators by default
            if kind == CAUSAL_KIND_X:
                var cm = _final(e, keys, values, "cate_models")
                if cm.kind != SCHEMA_VALUE_NONE:
                    cs = _linear_arms(cm, named, who, "cate_models", settings.listed)
            arms = max(len(ms), len(cs))
            while len(settings.regs) <= causal_reg_of(arms - 1, True):  # small-loop(two slots more an arm past the second)
                settings.regs.append(LinearSpec(REG_OLS, 0.0, True))
            for a in range(arms):  # small-loop(the arms' models; one estimator is every later arm's)
                settings.regs[causal_reg_of(a, False)] = ms[min(a, len(ms) - 1)].copy()
                if kind == CAUSAL_KIND_X:
                    settings.regs[causal_reg_of(a, True)] = cs[min(a, len(cs) - 1)].copy()
            if kind == CAUSAL_KIND_X:
                lg = _logit_of(_final(e, keys, values, "propensity_model"), who, "propensity_model")
                settings.logit = lg.spec.copy()
    except error:
        specs_ok = False
        _keep(settings, CAUSAL_R_SPEC, error)
    if not specs_ok:
        return
    _admit_reg(settings, CAUSAL_REG_MODEL0, who)
    for a in range(1, arms if kind != CAUSAL_KIND_S else 1):  # small-loop(the arms' outcome models)
        _admit_reg(settings, causal_reg_of(a, False), who)
    if kind == CAUSAL_KIND_X:
        for a in range(arms):  # small-loop(the arms' effect models)
            _admit_reg(settings, causal_reg_of(a, True), who)
        _admit_logit(settings, lg, who)


def _words_of(kind: Int) -> Int:
    if kind == CAUSAL_KIND_PROPENSITY:
        return CAUSAL_WORDS_PROPENSITY
    if kind == CAUSAL_KIND_IPW:
        return CAUSAL_WORDS_IPW
    if kind == CAUSAL_KIND_DR:
        return CAUSAL_WORDS_DR
    if kind == CAUSAL_KIND_MATCH:
        return CAUSAL_WORDS_MATCH
    return CAUSAL_WORDS_META


def meta_admit_causal(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                      mut nested: List[MetaNested]) raises -> MemberPlan:
    """The admitted plan of causal estimator `e` from its checked named values (module note). Once per construction;
    `nested` is left empty (module note). Refuses only what Python refuses at construction (the construct stage ran
    before; here: an unknown class kind, a route this library cannot make, a nested handle that is no live state)."""
    var kind = e.kind
    if kind < CAUSAL_KIND_PROPENSITY or kind > CAUSAL_KIND_X:
        raise Error("RuntimeError: mojolearn core: unknown causal estimator kind " + String(kind))
    var who = causal_kind_name(kind)
    var packed = schema_words_staged_on(e, keys, values)
    var plan = member_route(e.family, kind, packed.device, MEMBER_ROUTE_MODE_DEFAULT, -1)
    member_route_words(e.family, kind, plan, packed.words)
    var words = List[Float64]()
    swap(words, packed.words)
    while len(words) < _words_of(kind):  # small-loop(the class's few NEW words)
        words.append(0.0)
    words[CAUSAL_W_KIND] = Float64(kind)
    var settings = CausalNested()
    if kind == CAUSAL_KIND_PROPENSITY:
        _propensity(e, keys, values, who, words, settings)
    elif kind == CAUSAL_KIND_IPW:
        _ipw(e, keys, values, who, words, settings)
    elif kind == CAUSAL_KIND_DR:
        _dr(e, keys, values, who, words, settings)
    elif kind == CAUSAL_KIND_MATCH:
        _match(e, keys, values, who, words, settings)
    else:
        _meta(e, keys, values, who, words, settings)
    var handle = CausalPlans.mint(settings^)  # lane seams: the shared hand-off store (core/handoff_store.mojo)
    words[CAUSAL_W_STORE] = Float64(handle)
    plan.params = words^
    return plan^


def meta_admit_causal_release(plan: MemberPlan):
    """A construction that failed after `meta_admit_causal` and before the member's NEW took the settings: they go
    (never raises; a plan of another family, or settings already taken, are left alone)."""
    if plan.family != MEMBER_FAMILY_CAUSAL or len(plan.params) <= CAUSAL_W_STORE:
        return
    try:
        var settings = CausalPlans.take(Int(plan.params[CAUSAL_W_STORE]))
        settings.let_go()
    except:
        pass  # taken by a state, whose FREE closes them
