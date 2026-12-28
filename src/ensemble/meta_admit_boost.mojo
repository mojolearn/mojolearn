# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BAGGING AND ADABOOST KINDS' ADMISSION WITHOUT PYTHON (lane p3-e1b META-BOOST, pass 3 wave 1, 2026-12-06;
docs/plans/C_LIBRARY_PASS3_SPEC.md 3.5 rows "bagging 6 / 7" and "AdaBoost 8 / 9", 7.1 row E1b): BaggingClassifier,
BaggingRegressor (with THE BATCHED ROUTE), AdaBoostClassifier and AdaBoostRegressor made by name through the C library,
their plan built from the schema's named values (core/schema/ensemble_boost.json) and the nested estimator's STATE
HANDLE (core/meta_admit.mojo `meta_nested_of_handle`), with the words, in the order and with the refusal texts the
Python admission writes (bindings/member_ensemble_boundary_door.mojo `_admit_unit` :2044 (its Bagging branch),
`_may_be_batched` :1846, `_bag_template` :1887, `_batched_forest` :1905, `_admit_ada` :2700, `_ada_base` :2681,
`_ada_template` :2693, `_ada_switches` :2659; the checks of bindings/trees_meta_validate_unpack.mojo
`meta_bagging_validate` :198, `meta_ada_validate` :210, `meta_seed` :188, `meta_count_reading` :244,
`meta_require_tree` :272, `boost_member_device` :281 and bindings/native_unit_threads_unpack.mojo `native_unit_jobs`
:55). The member (core/ensemble_member.mojo, THE UNIT KINDS / THE ADABOOST KIND) decodes the words unchanged: the C
fit and the Python fit of one estimator on one column run the same member with the same words, the same bits.

THE CONTRACT (core/meta_admit_named.mojo, the wiring lane adds the two dispatch lines):

  meta_admit_boost_serves(e) -> Bool       schema estimator `e` is one of the four (family ENSEMBLE, kinds 6 .. 9)
  meta_admit_boost(e, keys, values, nested) -> MemberPlan
                                            the admitted plan (six NEW words in `plan.params`); `nested` gets every
                                            clone in the plan's order (the base, then a Bagging's batched forest)

ONE BODY FOR THE CHECKS. The checks the Python admission runs before it reads the base call core bodies that both
paths share (xtrees/trees_boost_run.mojo `boost_bagging_validate`, `boost_check_n_estimators`,
`boost_check_learning_rate`, `boost_count_fraction_ok`); the readings
that live only in Python UNPACK today (`meta_seed`, `meta_count_reading`, `native_unit_jobs`' refusals,
`meta_require_tree`, `boost_member_device`, Python's int() / float() of a parameter) are written here once, over typed
values, in the same words: THE PYTHON PASS (spec 7.4) switches the door to `boost_seed`, `boost_count_reading`,
`boost_jobs`, `boost_py_int`, `boost_py_float` and deletes its copies. As in the Python admission (lane mf-refuse5,
THE DOOR'S REFUSAL), a value these checks refuse is NOT refused at construction: the plan entry carries the words
(core/ensemble_member.mojo `meta_plan_refuse`, `late` False) and the state's FIT raises them before it reads X,
where scikit-learn and the Python class raise them (they validate in fit).

THE NESTED ESTIMATOR. A handle is cloned first (`meta_nested_of_handle`: its C-only construction refusals: another
library, a state not made by name, fit- or call-stage option words, lent arrays). None is the Python class's
default member, made here from its schema (`DecisionTreeClassifier()` / `DecisionTreeRegressor()` for Bagging,
`max_depth=1` / `max_depth=3` for AdaBoost: `_new_tree`, `_ada_base`), cloned by `meta_nested_of_plan`. THE BATCHED
ROUTE's forest (a Bagging of best-splitter decision trees over every feature, without row weights or out-of-bag
scoring: `_may_be_batched`) is a RandomForestClassifier / RandomForestRegressor plan made from the tree's values as
`_batched_forest` makes it (the RF words come from the RF schema on both paths: bindings/
forest_member_common_boundary_door.mojo `_rf_schema_words`); it is the entry's SECOND plan. Its MetaNested and the
default tree's carry `index` -1: no user value to check at the META's fit (WIRING: the C owner keeps the nested
fit-stage checks only for `index >= 0`).

THE GENERAL BAGGING ROUTE (lane w22-meta, 2026-12-12; was refused by `meta_require_tree` unless the base was a tree,
forest or extra-trees estimator): a Bagging over ANY estimator that fits and predicts as the bag's type. Its members
are the member's units (core/ensemble_member.mojo `_fit_bag`: one member-set fit of the base per member on its rows
and features, run across the host's workers by the set, each on its own column), seeded as scikit-learn seeds each
clone (`_unit_params`: random_state = `_sub_seed(seed, u)`, the value estimators_ hands out), averaged as
probabilities or values, and a classifier without predict_proba votes with its predictions (`_bag_votes`). Such a
base keeps its own class_weight and every option word (the trees' class-weight tail and target codes are a tree
base's only); the draws are the same `bag_draw_units` on every column (host draws from the bag's seed: the same rows
on every column).

ADABOOST OVER ANY ESTIMATOR: the same for AdaBoost (`_admit_boosted_units`; core/ensemble_member.mojo THE UNIT ROUNDS):
any regressor, and any classifier whose fit has sample_weight, is boosted, each round's copy seeded as a Bagging's member.

C_PENDING (refused in words at construction, never silently different; in Python each falls back to the class's own
door, "the caller takes its own path", which C does not have: spec 3.2 item 4):
  * a base whose kind-exact capabilities do not answer what the kind needs of it, or whose class type is not the
    META's (a regressor tree under BaggingClassifier): `meta_nested_serves` False (`_admit_nested` False);
  * (SERVED by lane p3-e0b, was c_pending) a DecisionTree* with splitter='random': lane M-TREES makes such a tree by
    name with the inner forest's ET-layout words (word 1 = 2) on the Tree route's second entry; AdaBoost writes
    META_ADA_DT_RANDOM 1 (`_ada_config` reads word 1 != 0 as the ET layout, `_fit_ada` sets tree_base for the TREE
    family), Bagging fits its units on it (`_may_be_batched` answers False). RUN OWED: one smoke run each against the
    Python fit's bits (audit p3-e1b);
  * (SERVED by lane p3-e0b, was c_pending) a BaggingRegressor whose base has a deviance criterion (poisson, gamma,
    inverse_gaussian): its target codes go to the plan entry (core/ensemble_member.mojo `meta_plan_bag_targets`, not
    META_BAG words: the Python admission's word count stays) and the FIT checks the members' targets as the forest
    door's `_target_check` does (`_bag_target_check`);
  * a class_weight DICT on the base: its K weights are read over the fit's labels, which a construction does not
    have; the words carry K = -1 and the member's FIT refuses in its own words (core/ensemble_member.mojo
    `_tree_class_rows`: "a member whose tree has a class_weight dict is fitted only by a caller that hands over its
    labels"), as a Python admission without labels does (`_tree_cw_words`); the tree's own reader refuses a dict
    on the C path first (lane M-TREES, core/schema/tree.json), at the META's fit (the nested fit-stage checks).
    OWED: the reader's dict value (R1, C5: a tree by name takes {label: weight}) and the dict's (label, weight)
    pairs in the class-weight tail, matched to the fit's labels in core/ensemble_member.mojo `_tree_class_rows`
    (lane E0's file, wave 2; audit p3-e1b).
A class_weight='balanced' base IS served: the tree's fit option word 1 (lane M-TREES) is the one option word these
kinds take over (`_SERVED_FIT_WORDS`), as the class-weight tail the member applies as caller rows.

Cost (AGENTS.md "Care"): everything here runs once per META construction: a handful of value reads and compares, one
clone per nested estimator (core/meta_admit.mojo), for a default or batched plan one schema pack and one route
(compile-time names), for AdaBoost in a fast library one call of the glue's switch word. Nothing per call, per fit,
per round or per row. Serial by nature: one estimator's settings.

SECOND BINARY: compiled into the C library only (core/meta_admit.mojo reads the C state table); no state of its own.
"""
from std.math import isnan, isinf
from std.memory import bitcast
from checks.numerics import NUMERIC_FAST
from core.seed_u64 import seed_word_of
from core.member_abi import (
    MemberPlan, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_CLASSIFIER,
    MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT,
)
from core.member_families import (
    MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_TREE, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_EXTRA_TREES,
)
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_MODE_DEFAULT, member_route_device_refusal
from core.member_route_resolve import member_route, member_route_words
from model_selection.msel_route_entries import meta_route_glue  # lane untangle2-meta: moved with the store entries
from core.member_schema import schema_find, schema_words_staged_on, schema_repr, schema_str, schema_type_name, schema_format
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_text import schema_parse_int, schema_parse_float, schema_repr_text
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
)
from ensemble.meta_admit import (
    MetaNested, meta_nested_of_handle, meta_nested_of_plan, meta_nested_serves, meta_nested_release, meta_admit_cap,
    meta_nested_keep_settings,
    meta_admit_plan, meta_admit_handle, meta_admit_release,
)
from ensemble.ensemble_member import (
    META_BAG_CLASSIFIER, META_BAG_REGRESSOR, META_ADA_CLASSIFIER, META_ADA_REGRESSOR, META_BAG_WORDS, META_ADA_WORDS,
    META_BAG_ROWS_INT, META_BAG_ROWS, META_BAG_COLS_INT, META_BAG_COLS, META_BAG_BOOTSTRAP,
    META_BAG_BOOTSTRAP_FEATURES, META_BAG_OOB, meta_plan_refuse, meta_plan_bag_targets,
    META_ADA_COUNT, META_ADA_SEED, META_ADA_RATE, META_ADA_LOSS,  # `_admit_boosted_units`
    meta_plan_parts,
)
from core.meta_words import meta_numbered_plan
from ensemble.meta_admit import meta_numbered
from ensemble.meta_admit_vote import _of_type
from core.native_unit_os_threads_run import native_unit_cores
from core.member_state_entry import member_state_find  # lane w22-meta: a nested handle's family before its clone
from core.member_schema_types import SCHEMA_PACK_NONE  # lane w22-meta: a random_state that packs no word
from ensemble.ensemble_member import meta_plan_bag_params  # lane w22-meta: THE GENERAL BAGGING ROUTE's member seeds
from xtrees.trees_boost_run import (
    boost_bagging_validate, boost_check_n_estimators, boost_check_learning_rate, boost_count_fraction_ok,
    boost_ada_session_choice, _sub_seed,
)
from xtrees.trees_ada_plan import ADA_MEMBER_SEED_WORD  # lane untangle3: the leaf, not the RUN
from xtrees.glue_calls import xt_fast_switches

#: The META classes this file serves (core/meta_admit_named.mojo META_ADMIT_SERVED, kept by the wiring lane).
comptime META_BOOST_SERVED = "BaggingClassifier, BaggingRegressor, AdaBoostClassifier, AdaBoostRegressor"

#: `meta_seed`'s words (bindings/trees_meta_validate_unpack.mojo:193), a Python Error with no class prefix.
comptime _SEED_WORDS = (
    "random_state must be None or a nonnegative int (a RandomState object is refused:"
    " draws come from the library's own counter-based generator)"
)
#: AdaBoostRegressor._LOSSES (bindings/mojolearn/_trees_adaboost.py:248), its order and codes.
comptime _LOSS_WORDS = "loss must be one of ('linear', 'square', 'exponential'), got "
#: the C library's own words for a base the C path does not serve (C27: a C-only refusal, at construction)
comptime _UNSERVED = "NotImplementedError: mojolearn: "
#: The base's fit option words these kinds serve themselves (core/meta_admit.mojo `meta_nested_of_handle`'s
#: `served_fit_words`, lane p3-e1b SHARED NEED 1): word 1, a tree's, forest's or extra-trees' class_weight
#: (core/forest_member_run.mojo FM_OPTION_CLASS_WEIGHT, lane M-TREES: core/schema/tree.json "pack": {"fit_option": 1}),
#: which Bagging and AdaBoost turn into their class-weight tail and hand the member as caller rows
#: (core/ensemble_member.mojo `_tree_class_rows`), as the Python admission does (`caller_rows=True`).
comptime _SERVED_FIT_WORDS = 1 << 1


# ---------------------------------------------------------------- Python's readings of one value, typed


def _none() -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _final(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], name: String) -> SchemaValue:
    """The META's parameter `name` as the Python class holds it: the given value, else the schema default."""
    for k in range(len(keys)):  # small-loop(the named values of one construction)
        if keys[k] == name:
            return values[k].copy()
    for j in range(len(e.params)):  # small-loop(the estimator's parameters)
        if e.params[j].name == name:
            return e.params[j].default_value.copy()
    return _none()


def _nested_value(n: MetaNested, name: String) raises -> SchemaValue:
    """The nested estimator's parameter `name` as its Python object holds it: its given value, else its schema
    default (None when the class has no such parameter)."""
    for k in range(len(n.keys)):  # small-loop(the nested estimator's named values)
        if n.keys[k] == name:
            return n.values[k].copy()
    if n.index >= 0:
        ref ne = schema_estimator_ref(n.index)[]  # read in place (lane LOOP-SPINE)
        for j in range(len(ne.params)):  # small-loop(the nested estimator's parameters)
            if ne.params[j].name == name:
                return ne.params[j].default_value.copy()
    return _none()


@always_inline
def _is_none(v: SchemaValue) -> Bool:
    return v.kind == SCHEMA_VALUE_NONE


@always_inline
def _is_text(v: SchemaValue, word: String) -> Bool:
    return v.kind == SCHEMA_VALUE_TEXT and v.text == word


def _truthy(v: SchemaValue) -> Bool:
    """Python's bool(v)."""
    if v.kind == SCHEMA_VALUE_INT:
        return v.integer != 0
    if v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL:
        return v.number != 0.0  # NaN is truthy (NaN != 0)
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.byte_length() > 0
    if v.kind == SCHEMA_VALUE_NONE:
        return False
    if v.kind == SCHEMA_VALUE_ESTIMATOR:
        return True
    if v.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
        return v.integer > 0
    return len(v.numbers) > 0 or len(v.keys) > 0


def _type_words(function: String, accepted: String, v: SchemaValue) -> String:
    return "TypeError: " + function + "() argument must be " + accepted + ", not '" + schema_type_name(v) + "'"


def boost_py_int(v: SchemaValue) raises -> Int:
    """Python's int(v) of a parameter, with its refusals in Python's words (the door's `_int`, `py_call_typed`'s
    "<Class>: <message>"). A bool is 0 / 1; a float is truncated toward zero."""
    if v.kind == SCHEMA_VALUE_INT:
        return Int(v.integer)
    if v.kind == SCHEMA_VALUE_BOOL:
        return 1 if v.number != 0.0 else 0
    if v.kind == SCHEMA_VALUE_FLOAT:
        if isnan(v.number):
            raise Error("ValueError: cannot convert float NaN to integer")
        if isinf(v.number):
            raise Error("OverflowError: cannot convert float infinity to integer")
        if v.number >= 9.2e18 or v.number <= -9.2e18:
            # Python makes an int beyond int64 here; every caller's count then fails its own range check, which
            # this reading cannot reach without a big int: refused in the C library's words (C27)
            raise Error("OverflowError: mojolearn core C API: int(" + schema_repr(v) + ") does not fit in 64 bits")
        return Int(v.number)
    if v.kind == SCHEMA_VALUE_TEXT:
        var parsed = schema_parse_int(v.text)
        if not parsed.ok:
            raise Error("ValueError: invalid literal for int() with base 10: " + schema_repr_text(v.text))
        if parsed.overflow:
            raise Error("OverflowError: mojolearn core C API: int(" + schema_repr_text(v.text)
                + ") does not fit in 64 bits")
        return Int(parsed.integer)
    raise Error(_type_words("int", "a string, a bytes-like object or a real number", v))


def boost_py_float(v: SchemaValue) raises -> Float64:
    """Python's float(v) of a parameter, with its refusals in Python's words (the door's `_float`)."""
    if v.kind == SCHEMA_VALUE_INT:
        return Float64(Int(v.integer))
    if v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL:
        return v.number
    if v.kind == SCHEMA_VALUE_TEXT:
        var parsed = schema_parse_float(v.text)
        if not parsed.ok:
            raise Error("ValueError: could not convert string to float: " + schema_repr_text(v.text))
        return parsed.number
    raise Error(_type_words("float", "a string or a real number", v))


def boost_seed(v: SchemaValue) raises -> Int:
    """`meta_seed` (`_trees_seed`): None is 0; a bool, a non-integral value or a negative int is refused."""
    if _is_none(v):
        return 0
    if v.kind != SCHEMA_VALUE_INT or v.integer < 0:
        raise Error(_SEED_WORDS)
    return Int(v.integer)


def boost_jobs(v: SchemaValue, caller: String) raises -> Int:
    """`native_unit_jobs`: the worker bound from `n_jobs` (None every core; an exact int k > 0 at most k; -k every
    core but k - 1), its refusals in its words: anything but None or an exact int (a bool too), and 0."""
    if _is_none(v):
        return native_unit_cores()
    if v.kind != SCHEMA_VALUE_INT:
        raise Error("TypeError: " + caller + ": n_jobs must be None or an int")
    var k = Int(v.integer)
    if k == 0:
        raise Error("ValueError: n_jobs == 0 in Parallel has no meaning")
    if k < 0:
        return max(native_unit_cores() + 1 + k, 1)
    return k


struct BoostCount(Copyable, Movable):
    """`meta_count_reading` (`_BaggingBase._count` before the total is known): an integral count, a fraction in
    (0, 1], or `every` (max_samples=None)."""
    var integral: Bool
    var count: Int
    var fraction: Float64
    var every: Bool

    def __init__(out self):
        self.integral = True
        self.count = 0
        self.fraction = 0.0
        self.every = True


def boost_count_reading(v: SchemaValue, name: String) raises -> BoostCount:
    """`meta_count_reading` in its order and words: max_samples=None every row; an int (not a bool) a count; a real
    (a float or a bool) a fraction in (0, 1]; anything else refused."""
    var reading = BoostCount()
    if _is_none(v) and name == "max_samples":
        return reading^
    reading.every = False
    if v.kind == SCHEMA_VALUE_INT:
        reading.count = Int(v.integer)
        return reading^
    if v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL:
        if not boost_count_fraction_ok(v.number):
            raise Error(name + "=" + schema_str(v) + " is outside (0, 1]")
        reading.integral = False
        reading.fraction = v.number
        return reading^
    raise Error(name + " must be an int or a float")


def _count_words(reading: BoostCount, mut words: List[Float64]):
    """The door's `_count_words`: (2.0, 0.0) every row, (1.0, count), (0.0, fraction)."""
    if reading.every:
        words.append(2.0)
        words.append(0.0)
    elif reading.integral:
        words.append(1.0)
        words.append(Float64(reading.count))
    else:
        words.append(0.0)
        words.append(reading.fraction)


# ---------------------------------------------------------------- the nested estimator


def _differs(a: SchemaValue, b: SchemaValue) -> Bool:
    if a.kind != b.kind:
        return True
    if a.kind == SCHEMA_VALUE_TEXT:
        return a.text != b.text
    if a.kind == SCHEMA_VALUE_INT:
        return a.integer != b.integer
    if a.kind == SCHEMA_VALUE_FLOAT or a.kind == SCHEMA_VALUE_BOOL:
        return a.number != b.number
    return a.kind != SCHEMA_VALUE_NONE


def _nested_repr(n: MetaNested) raises -> String:
    """scikit-learn's repr of the nested estimator (`meta_require_tree`'s {repr}): its class and the parameters it
    was given that differ from their defaults, in name order (BaseEstimator's changed-only repr)."""
    var order = List[Int]()
    for k in range(len(n.keys)):  # small-loop(the nested estimator's named values, once per refusal)
        var default = _none()
        if n.index >= 0:
            ref ne = schema_estimator_ref(n.index)[]
            for j in range(len(ne.params)):  # small-loop(the nested estimator's parameters)
                if ne.params[j].name == n.keys[k]:
                    default = ne.params[j].default_value.copy()
        if not _differs(n.values[k], default):
            continue
        var at = len(order)
        order.append(k)
        while at > 0 and n.keys[order[at]] < n.keys[order[at - 1]]:  # small-loop(insertion in name order)
            var held = order[at]
            order[at] = order[at - 1]
            order[at - 1] = held
            at -= 1
    var shown = n.name + "("
    for i in range(len(order)):  # small-loop(the changed parameters)
        if i > 0:
            shown += ", "
        shown += n.keys[order[i]] + "=" + schema_repr(n.values[order[i]])
    return shown + ")"


def _clone_base(given: SchemaValue, default_name: String, default_depth: Int, mut nested: List[MetaNested]) raises:
    """The base into `nested` (its first entry): a handle's clone, or for None the class's default member made from
    its schema (`default_depth` > 0: its max_depth). A value of another kind adds nothing (the settings checks then
    refuse it in `meta_require_tree`'s words). Lane w22-meta: the trees' class_weight option word is served by the
    kind (`_SERVED_FIT_WORDS`) only for a tree, forest or extra-trees base; any other base (THE GENERAL BAGGING
    ROUTE) keeps every option word of its own (its fit option word 1 is not a class_weight: it was zeroed). One state
    table read per construction (the handle's family); a 0 or stale handle is refused by `meta_nested_of_handle`."""
    if given.kind == SCHEMA_VALUE_ESTIMATOR:
        var handle = Int(given.integer)
        var served = 0
        if handle != 0 and _tree_family(member_state_find(handle)[].family):
            served = _SERVED_FIT_WORDS
        # search_ok (lane w22-meta, THE NESTED SEARCH RENEW): both renew a nested search at each fit
        nested.append(meta_nested_of_handle(handle, served, True, True))  # lane w24-audit: carriers deep too
    elif _is_none(given):
        var keys = List[String]()
        var values = List[SchemaValue]()
        if default_depth > 0:
            keys.append(String("max_depth"))
            values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(default_depth), Int64(default_depth), String("")))
        var plan = _plan_by_name(default_name, keys, values)
        var made = meta_nested_of_plan(plan^)
        # its class and values, read by the batched route's test and the forest it builds (`_nested_value`), and by
        # the META's fit-stage checks of its nested estimators (the default's values pass them: Python checks none)
        made.name = default_name.copy()
        made.index = schema_find(default_name)
        made.keys = keys^
        made.values = values^
        nested.append(made^)


def _plan_by_name(name: String, keys: List[String], values: List[SchemaValue]) raises -> MemberPlan:
    """A leaf member's plan made in core from its schema estimator and named values, as core/member_host_door.mojo
    `member_host_new_named` makes a state's (the staged pack, this library's route of its family and kind, the
    route words), without the state: the default member of a META and THE BATCHED ROUTE's forest. Values the
    Python admission never checks are not checked here either (a later stage's value packs its default)."""
    var index = schema_find(name)
    if index < 0:
        raise Error("mojolearn core: no schema estimator " + name + " in this library")
    ref e = schema_estimator_ref(index)[]  # read in place (lane LOOP-SPINE)
    var packed = schema_words_staged_on(e, keys, values)
    var plan = member_route(e.family, e.kind, packed.device, MEMBER_ROUTE_MODE_DEFAULT, -1)
    member_route_words(e.family, e.kind, plan, packed.words)
    var words = List[Float64]()
    swap(words, packed.words)  # moved, not copied
    plan.params = words^
    return plan^


def _tree_family(family: Int) -> Bool:
    return family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_EXTRA_TREES


def _require_boosted(given: SchemaValue, nested: List[MetaNested], owner: String) raises:
    """What scikit-learn's AdaBoost asks of its estimator, raised by the fit in its words (ensemble/_weight_boosting.py: the
    parameter's constraint, AdaBoostClassifier's `_validate_estimator`, and `len(self.classes_)` of an estimator that has
    none). Any estimator that passes is boosted; a tree, forest or extra-trees one passes by its family."""
    if len(nested) > 0 and _tree_family(nested[0].plan.family):
        return
    if len(nested) == 0 or not nested[0].has(MEMBER_CAN_FIT | MEMBER_CAN_PREDICT):
        raise Error("InvalidParameterError: The 'estimator' parameter of " + owner + " must be an object implementing "
                    + "'fit' and 'predict' or None. Got " + (_nested_repr(nested[0]) if len(nested) > 0 else schema_repr(given))
                    + " instead.")
    if owner == "AdaBoostClassifier" and not nested[0].has(MEMBER_CAN_SAMPLE_WEIGHT):
        raise Error("ValueError: " + nested[0].name + " doesn't support sample_weight.")
    if owner == "AdaBoostClassifier" and not _of_type(nested[0], True):
        raise Error("TypeError: object of type 'NoneType' has no len()")


def _numbered_base(given: SchemaValue, mut nested: List[MetaNested]) raises:
    """A classifier given to BaggingRegressor or AdaBoostRegressor, which scikit-learn hands y's numbers as it does any
    estimator, is held as one that answers numbers (`meta_numbered`). It applies its own class_weight, so a tree, forest or
    extra-trees one is cloned again with the option word `_clone_base` took for a classifier ensemble's own."""
    if not _of_type(nested[0], True):
        return
    if _tree_family(nested[0].plan.family) and given.kind == SCHEMA_VALUE_ESTIMATOR:
        meta_nested_release(nested[0])
        nested[0].owned = List[Int]()
        nested[0] = meta_nested_of_handle(Int(given.integer), 0, True, True)
    var refusal = meta_numbered(nested, 0)
    if refusal.byte_length() > 0:
        raise Error(refusal)


def _device_check(device: SchemaValue, nested: List[MetaNested], owner: String) raises:
    """`boost_member_device`: a base given with its own device that is not the ensemble's is refused in words."""
    if len(nested) == 0:
        return
    var own = _nested_value(nested[0], "device")
    if _is_none(own):
        return
    if not _is_none(device) and schema_str(own) == schema_str(device):
        return
    raise Error(owner + ": estimator has device=" + schema_repr(own) + " but the ensemble has device="
        + schema_repr(device) + "; the members run on the ensemble's device. Set device on the ensemble and leave "
        + "the member's device None.")


def _release_all(mut nested: List[MetaNested]):
    for u in range(len(nested)):  # small-loop(the clones of one admission, error path)
        meta_nested_release(nested[u])
    nested = List[MetaNested]()


def _unserved(mut nested: List[MetaNested], e: SchemaEstimator, why: String) raises:
    """A base the C path does not serve (module note C_PENDING): the clones go and the construction is refused."""
    var base = nested[0].name.copy() if len(nested) > 0 else String("estimator")
    _release_all(nested)
    raise Error(_UNSERVED + e.name + " over " + base + " is not supported (" + why + ")")


def _refused_first(kind: Int, cap: Int, var words: String, mut nested: List[MetaNested]) raises -> MemberPlan:
    """THE DOOR'S REFUSAL first (the Python `_refuse_first`, lane mf-refuse5): a plan entry with no members whose
    FIT raises `words` before it reads anything. The clones made so far go (no nested check may run before the
    words: the Python door checks the META's settings first). `cap`: the worker bound word the Python
    `_refuse_first` writes too (its `_finish` reads `_cap_of(fields)` for every plan, bindings/
    member_ensemble_boundary_door.mojo:962, :1089; audit p3-e1b: this wrote 0 for a Bagging whose n_jobs is an
    exact int, so the refused plan's NEW words differed from the Python plan's).
    native-fix3 (2026-12-09): the clones go but their SETTINGS stay in `nested`, marked settings_only
    (core/meta_admit.mojo `meta_nested_keep_settings`), so the META's record keeps a copy of each nested estimator's
    settings (it was emptied: a clone or save after the caller freed the handle was refused); the plan still holds no
    member and its fit runs no nested stage check before the words."""
    meta_nested_keep_settings(nested)
    var none = List[MetaNested]()
    var plan = meta_admit_plan(kind, 0.0, 0, cap, False, none, List[Float64](), List[Int](), List[Float64](),
                               List[List[Int32]](), List[List[Int32]]())
    try:
        meta_plan_refuse(meta_admit_handle(plan), words^, False)
    except error:
        meta_admit_release(plan)
        raise error^
    return plan^


def _spelling_code(index: Int, param: String, spelling: String, missing: Int) raises -> Int:
    """The code schema estimator `index` packs for `param` spelled `spelling` (`missing` when it has none)."""
    if index < 0:
        return missing
    ref e = schema_estimator_ref(index)[]
    for j in range(len(e.params)):  # small-loop(the estimator's parameters)
        if e.params[j].name == param:
            for k in range(len(e.params[j].spellings)):  # small-loop(the parameter's spellings)
                if e.params[j].spellings[k] == spelling:
                    return Int(e.params[j].codes[k])
    return missing


def _criterion_code(n: MetaNested, criterion: SchemaValue) raises -> Int:
    """The forest configuration's criterion code (`config.criterion`) of the nested estimator's criterion."""
    if criterion.kind == SCHEMA_VALUE_TEXT:
        return _spelling_code(n.index, "criterion", criterion.text, -1)
    if criterion.kind == SCHEMA_VALUE_INT:
        return Int(criterion.integer)
    return -1


def _deviance(n: MetaNested) raises -> Bool:
    """A regressor base whose criterion's fit reads a target check (poisson, gamma, inverse_gaussian:
    core/forest_config_run.mojo `forest_target_need` != FOREST_TARGET_ANY)."""
    var c = _nested_value(n, "criterion")
    return _is_text(c, "poisson") or _is_text(c, "gamma") or _is_text(c, "inverse_gaussian")


def _cw_tail(n: MetaNested, value: SchemaValue, mut words: List[Float64]) raises:
    """THE CLASS-WEIGHT TAIL (core/ensemble_member.mojo META_CW_*; the door's `_tree_cw_words` with no labels):
    None [0, 0, 0]; 'balanced' [1, 0, 0]; a dict [2, -1, 0] (its weights are read over the fit's labels: C_PENDING,
    the FIT refuses). Anything else is the base's own refusal (its schema's class_weight text)."""
    if _is_none(value):
        words.append(0.0)
        words.append(0.0)
        words.append(0.0)
        return
    if _is_text(value, "balanced"):
        words.append(1.0)
        words.append(0.0)
        words.append(0.0)
        return
    if value.kind == SCHEMA_VALUE_DICT:
        words.append(2.0)
        words.append(-1.0)
        words.append(0.0)
        return
    var text = String("class_weight must be None, a dict, or 'balanced'; balanced_subsample is unsupported")
    if n.index >= 0:
        ref ne = schema_estimator_ref(n.index)[]
        for j in range(len(ne.params)):  # small-loop(the base's parameters)
            if ne.params[j].name == "class_weight" and ne.params[j].enum_text.byte_length() > 0:
                text = schema_format(ne.params[j].enum_text, value, n.name)
    raise Error(text)


def _cap_word(v: SchemaValue) -> Int:
    """`_cap_of`'s reading of n_jobs: an exact int, else -1 (core/meta_admit.mojo `meta_admit_cap`)."""
    if v.kind == SCHEMA_VALUE_INT:
        return Int(v.integer)
    return -1


# ---------------------------------------------------------------- the contract


def meta_admit_boost_serves(e: SchemaEstimator) -> Bool:
    """Schema estimator `e` is BaggingClassifier, BaggingRegressor, AdaBoostClassifier or AdaBoostRegressor."""
    return e.family == MEMBER_FAMILY_ENSEMBLE and (e.kind == META_BAG_CLASSIFIER or e.kind == META_BAG_REGRESSOR
                                                   or e.kind == META_ADA_CLASSIFIER or e.kind == META_ADA_REGRESSOR)


def meta_admit_boost(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                     mut nested: List[MetaNested]) raises -> MemberPlan:
    """The admitted plan of a Bagging or AdaBoost estimator made by name (module note). Once per construction."""
    # THE ENSEMBLE'S OWN DEVICE (lane w73-parity-b-device, GPU job nvc1-0003 parity_b_devices2): this library's column,
    # a device of another column refused as `member_host_new_named` and ensemble/meta_admit_vote.mojo refuse it, before
    # anything is cloned or admitted. Was not asked here (the plan is routed with the default device): on a GPU library
    # BaggingClassifier(device='cpu') was made and fitted on the GPU, with its members, so the C root never forwarded
    # it (it forwards a construction, a set_params remake and a load on the refusal's MEMBER_ROUTE_CPU_FORWARD_MARK,
    # capi `_new_named_forward`, `_set_params_moved`); the members run on the ensemble's device (`_device_check`).
    # On the CPU column device='gpu' gets the same DEVICE_GPU_ABSENT_TEXT core/member_host_door.mojo
    # `member_host_new_admitted` gave it after the admission, now before it. One pack and one compare, once per
    # construction
    var device_refusal = member_route_device_refusal(schema_words_staged_on(e, keys, values).device)
    if device_refusal.byte_length() > 0:
        raise Error(device_refusal)
    if e.kind == META_BAG_CLASSIFIER or e.kind == META_BAG_REGRESSOR:
        return _admit_bagging(e, keys, values, nested)
    if e.kind == META_ADA_CLASSIFIER or e.kind == META_ADA_REGRESSOR:
        return _admit_ada(e, keys, values, nested)
    raise Error("mojolearn core: internal error: " + e.name + " reached the Bagging and AdaBoost admission; "
        + "please report it")


# ---------------------------------------------------------------- Bagging (kinds 6 / 7)


def _may_be_batched(n: MetaNested, words: List[Float64]) raises -> Bool:
    """`_may_be_batched`: a bag of best-splitter decision trees (the exact classes) over every feature, with no
    out-of-bag score and no feature bootstrap, and every row when there is no bootstrap, MAY be one forest fit
    (the kind decides per fit from the weights and X's shape: THE BATCHED ROUTE, a measured winner kept as it is)."""
    if (n.name != "DecisionTreeClassifier" and n.name != "DecisionTreeRegressor") or meta_numbered_plan(n.plan):
        return False  # (a tree classifier bagged as a regressor answers labels, not one forest's probabilities)
    if not _is_text(_nested_value(n, "splitter"), "best"):
        return False
    if not _is_none(_nested_value(n, "max_leaf_nodes")):
        return False
    if _nested_value(n, "ccp_alpha").number != 0.0:
        # (lane w848) a pruned base is fitted member by member: the one forest was built without the tree's ccp_alpha,
        # so the bag's trees came back unpruned, and its per-tree importances are taken before any pruning
        return False
    if words[META_BAG_OOB] != 0.0 or words[META_BAG_BOOTSTRAP_FEATURES] != 0.0:
        return False
    if words[META_BAG_COLS_INT] == 0.0 and words[META_BAG_COLS] < 1.0:
        return False  # a fraction of the features below 1 never resolves to every column
    if words[META_BAG_BOOTSTRAP] == 0.0 and words[META_BAG_ROWS_INT] == 0.0 and words[META_BAG_ROWS] < 1.0:
        return False  # without bootstrap a fraction of the rows below 1 never resolves to every row
    return True


def _batched_forest(n: MetaNested, classifier: Bool, count: Int, seed: Int, bootstrap: Bool,
                    image_bins: Bool) raises -> MetaNested:
    """`_batched_forest`: the RandomForest the door builds from the decision-tree base (its tree parameters,
    max_features None as 1.0, the bag's count, bootstrap and seed, max_samples 1.0 when bootstrap (the admission's
    placeholder: the kind writes the fit's n_rows / n) else None, a regressor's n_bins the tree's or, left at None,
    the placeholder 0 (the kind writes the image's count: META_BAG_IMAGE_BINS)). class_weight is not handed to it:
    the kind weights the forest's rows itself (the Python admission's caller rows: its words carry none either)."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    keys.append(String("n_estimators"))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(count), Int64(count), String("")))
    # numeric_mode is NOT copied (lane sfix-meta, smoke p3boost:148 / :393): the Python door sets it as a FIELD of
    # the forest (bindings/member_ensemble_boundary_door.mojo:1932), but the C forest schema has no numeric_mode
    # keyword (core/schema/forest.json "stages": the decorator appends it in Python only), so naming it here was
    # refused as "RandomForestClassifier.__init__() got an unexpected keyword argument 'numeric_mode'" and every
    # batched bag failed construction. In C the forest's mode is this library's route (MEMBER_ROUTE_MODE_DEFAULT in
    # `_plan_by_name`), and the tree's own numeric_mode is checked at the META's fit by its nested fit-stage checks.
    # (audit w652a) monotonic_cst rides too: the forest serves it with the trees' rule (was dropped, so a batched bag
    # of constrained trees grew unconstrained)
    # (lane w848) so does min_weight_fraction_leaf (dropped before): the forest's rule over its draw is the tree's own
    # over the draw's row counts, a leaf of at least that share of the drawn rows
    var copied: List[String] = ["criterion", "max_depth", "min_samples_split", "min_samples_leaf",
                                "min_weight_fraction_leaf", "min_impurity_decrease", "device", "monotonic_cst"]
    for i in range(len(copied)):  # small-loop(the tree parameters the forest takes, once per construction)
        keys.append(copied[i])
        values.append(_nested_value(n, copied[i]))
    var features = _nested_value(n, "max_features")
    keys.append(String("max_features"))
    if _is_none(features):
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 1.0, String("")))
    else:
        values.append(features^)
    keys.append(String("bootstrap"))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if bootstrap else 0.0, String("")))
    keys.append(String("max_samples"))
    if bootstrap:
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 1.0, String("")))
    else:
        values.append(_none())
    keys.append(String("random_state"))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(seed), Int64(seed), String("")))
    keys.append(String("n_bins"))
    if image_bins:
        values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(0), String("")))
    else:
        values.append(_nested_value(n, "n_bins"))
    var name = String("RandomForestClassifier") if classifier else String("RandomForestRegressor")
    var made = meta_nested_of_plan(_plan_by_name(name, keys, values))
    made.name = name^
    return made^


def _same_words(a: List[Float64], b: List[Float64]) -> Bool:
    """Two word lists bit for bit (a NaN word equals itself)."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(one member's NEW words, once per member per construction)
        if bitcast[DType.uint64](a[i]) != bitcast[DType.uint64](b[i]):
            return False
    return True


def _unit_params(n: MetaNested, count: Int, seed: Int) raises -> List[List[Float64]]:
    """THE GENERAL BAGGING ROUTE's member seeds (lane w22-meta; scikit-learn 1.9.1 sklearn/ensemble/_bagging.py
    `_parallel_build_estimators` -> `_make_estimator(random_state=seeds[i])` -> `_set_random_states`): member u's NEW
    words with random_state = `_sub_seed(seed, u)`, the sub-seed a tree member takes in its seed slot and the value
    estimators_ hands out (ensemble/meta_admit_result.mojo `_member_keys`). The base's named values are packed by its
    schema (the staged pack its construction ran) once as given and once per member with that seed, and only the
    words the seed changed are written over a copy of the base's own words, so its route words and lent addresses
    stay as its construction made them. Empty when the base's schema has no random_state, packs none (accepted and
    ignored) or the seed changes no word (a random_state read only under a setting the base does not have): the
    members then take the base's words, as scikit-learn's clones of an estimator that draws nothing. Once per
    construction: count + 1 schema packs, a handful of words each."""
    var out = List[List[Float64]]()
    if n.index < 0 or n.settings_only or count < 1:
        return out^
    var own = n.plan.params.copy()
    if meta_numbered_plan(n.plan):
        own = meta_plan_parts(meta_admit_handle(n.plan)).plans[0].params.copy()  # (its classifier's: `_member_seeded`)
    if schema_estimator_ref(n.index)[].family == MEMBER_FAMILY_ENSEMBLE:
        # a nested meta-estimator's words are its six META words, not its schema's: its members keep their own
        # seeds (scikit-learn's `_set_random_states` would reach into them: open doubt, lane w22-meta)
        return out^
    ref e = schema_estimator_ref(n.index)[]
    var packs = False
    for j in range(len(e.params)):  # small-loop(the base's parameters, once per construction)
        if e.params[j].name == "random_state":
            packs = e.params[j].pack != SCHEMA_PACK_NONE
            break
    if not packs:
        return out^
    var keys = n.keys.copy()
    var vals = n.values.copy()
    var at = -1
    for i in range(len(keys)):  # small-loop(the base's named values)
        if keys[i] == "random_state":
            at = i
    if at < 0:
        keys.append(String("random_state"))
        vals.append(_none())
        at = len(keys) - 1
    var base = schema_words_staged_on(e, n.keys, n.values)
    var changed = False
    out = List[List[Float64]](capacity=count)
    for u in range(count):  # driver-loop: over the members (one schema pack each, once per construction)
        var s = _sub_seed(seed, u)
        vals[at] = SchemaValue(SCHEMA_VALUE_INT, Float64(s), Int64(s), String(""))
        var packed = schema_words_staged_on(e, keys, vals)
        var words = own.copy()
        if len(packed.words) != len(base.words) or len(base.words) > len(words):
            raise Error("mojolearn: internal error (please report it): " + n.name + "'s seeded words do not line up with its construction words")
        for i in range(len(base.words)):  # small-loop(one member's NEW words)
            if bitcast[DType.uint64](packed.words[i]) != bitcast[DType.uint64](base.words[i]):
                words[i] = packed.words[i]
        if not _same_words(words, own):
            changed = True
        out.append(words^)
    if not changed:
        return List[List[Float64]]()
    return out^


def _admit_bagging(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                   mut nested: List[MetaNested]) raises -> MemberPlan:
    """`_admit_unit`'s Bagging branch (module note), in its order."""
    var classifier = e.kind == META_BAG_CLASSIFIER
    var owner = String("BaggingClassifier") if classifier else String("BaggingRegressor")
    # the nested sets' worker bound (`_cap_of`, never raises), on the refused plan too (`_refused_first`)
    var cap = meta_admit_cap(_cap_word(_final(e, keys, values, "n_jobs")))
    var given = _final(e, keys, values, "estimator")
    _clone_base(given, String("DecisionTreeClassifier") if classifier else String("DecisionTreeRegressor"), 0, nested)
    # THE DOOR'S REFUSAL: `meta_bagging_validate`, the readings, `meta_require_tree`, `boost_member_device`, in order
    var count = 0
    var seed = 0
    var samples = BoostCount()
    var features = BoostCount()
    var refusal = String("")
    try:
        var oob = _truthy(_final(e, keys, values, "oob_score"))
        boost_bagging_validate(oob, oob and _truthy(_final(e, keys, values, "bootstrap")))
        if oob and _truthy(_final(e, keys, values, "warm_start")):
            # (lane w1001) scikit-learn's `_fit`, after the bootstrap check above, in its words
            raise Error("ValueError: Out of bag estimate only available if warm_start=False")
        _ = boost_jobs(_final(e, keys, values, "n_jobs"), "Bagging")
        count = boost_py_int(_final(e, keys, values, "n_estimators"))
        boost_check_n_estimators(count)
        seed = boost_seed(_final(e, keys, values, "random_state"))
        samples = boost_count_reading(_final(e, keys, values, "max_samples"), "max_samples")
        features = boost_count_reading(_final(e, keys, values, "max_features"), "max_features")
        # THE GENERAL BAGGING ROUTE (lane w22-meta; was `_require_tree`, "the native ensemble fits only those
        # members"): scikit-learn bags any estimator, and so does the member (its units are member-set fits of the
        # base, whatever its family); a value that is no estimator is refused in scikit-learn's parameter words
        if len(nested) == 0:
            raise Error("InvalidParameterError: The 'estimator' parameter of " + owner + " must be an object "
                        + "implementing 'fit' and 'predict' or None. Got " + schema_repr(given) + " instead.")
        if not nested[0].has(MEMBER_CAN_FIT | MEMBER_CAN_PREDICT):
            # a transformer or a clusterer without predict (scikit-learn 1.9's `HasMethods(["fit", "predict"])`
            # constraint, raised by its fit's parameter validation): at the FIT, as there
            raise Error("InvalidParameterError: The 'estimator' parameter of " + owner + " must be an object "
                        + "implementing 'fit' and 'predict' or None. Got " + _nested_repr(nested[0]) + " instead.")
        if not classifier:
            _numbered_base(given, nested)
        _device_check(_final(e, keys, values, "device"), nested, owner)
    except error:
        refusal = String(error)
    if refusal.byte_length() > 0:
        return _refused_first(e.kind, cap, refusal^, nested)
    try:
        var bootstrap = _truthy(_final(e, keys, values, "bootstrap"))
        var words = List[Float64](capacity=META_BAG_WORDS + 3)
        words.append(Float64(count))  # META_BAG_COUNT
        words.append(seed_word_of(seed))  # META_BAG_SEED (exact bits: core/seed_u64.mojo)
        _count_words(samples, words)  # META_BAG_ROWS_INT, META_BAG_ROWS
        _count_words(features, words)  # META_BAG_COLS_INT, META_BAG_COLS
        words.append(1.0 if bootstrap else 0.0)  # META_BAG_BOOTSTRAP
        words.append(1.0 if _truthy(_final(e, keys, values, "bootstrap_features")) else 0.0)
        words.append(1.0 if _truthy(_final(e, keys, values, "oob_score")) else 0.0)  # META_BAG_OOB
        # THE GENERAL BAGGING ROUTE (lane w22-meta): a classifier base needs fit and predict as a classifier; one
        # without predict_proba votes with its predictions (core/ensemble_member.mojo `_bag_votes`, scikit-learn's
        # `_parallel_predict_proba`), so predict_proba is not asked of it
        var needs = MEMBER_CAN_FIT | MEMBER_CAN_PREDICT
        if classifier:
            needs |= MEMBER_CAN_CLASSIFIER
        var tree_base = _tree_family(nested[0].plan.family)
        # a splitter='random' tree (lane p3-e0b, after lane M-TREES: a random tree by name runs its inner
        # one-tree ExtraTrees words on route.second, as the Python door's member does; `_may_be_batched` is False for
        # it): served. A deviance criterion (lane p3-e0b): its target codes go to the plan entry below and the FIT
        # checks each member's targets (core/ensemble_member.mojo `_bag_target_check`). A base of another family
        # keeps its own class_weight and target checks (its own fit applies them to the rows it is handed: lane
        # w22-meta), so the tail is none and no target codes are read
        var cw = _none()
        if classifier and tree_base:
            cw = _nested_value(nested[0], "class_weight")  # the door's `weighted` when not None (caller rows)
        var targets = List[Int]()
        if not classifier and tree_base and _deviance(nested[0]):
            var criterion = _nested_value(nested[0], "criterion")
            var target = _criterion_code(nested[0], criterion)
            var poisson = _spelling_code(nested[0].index, "criterion", "poisson", -2)
            var gamma = -2
            var inverse_gaussian = -2
            if target != poisson:
                gamma = _spelling_code(nested[0].index, "criterion", "gamma", -2)
                inverse_gaussian = _spelling_code(nested[0].index, "criterion", "inverse_gaussian", -2)
            targets = [target, poisson, gamma, inverse_gaussian]
        if not meta_nested_serves(nested[0], needs, classifier):
            var asked = String("fit and predict as a classifier")
            if not classifier:
                asked = String("fit and predict as a regressor")
            _unserved(nested, e, "it does not " + asked)
        var batched = _may_be_batched(nested[0], words)
        var image_bins = False
        if batched:
            image_bins = not classifier and _is_none(_nested_value(nested[0], "n_bins"))
            var forest = _batched_forest(nested[0], classifier, count, seed, bootstrap, image_bins)
            if not meta_nested_serves(forest, needs, classifier):
                meta_nested_release(forest)
                _unserved(nested, e, "it does not answer what a bag needs")
            nested.append(forest^)
        words.append(1.0 if batched else 0.0)  # META_BAG_BATCHED
        words.append(1.0 if image_bins else 0.0)  # META_BAG_IMAGE_BINS
        words.append(1.0 if _truthy(_final(e, keys, values, "warm_start")) else 0.0)  # META_BAG_WARM
        # META_CW_*: the base's (the batched forest's, the same value) class_weight, or none
        try:
            _cw_tail(nested[0], cw, words)  # None when the base has none or for a regressor
        except error:
            return _refused_first(e.kind, cap, String(error), nested)
        # THE GENERAL BAGGING ROUTE's member seeds (lane w22-meta): packed before the plan takes the clones
        var unit_params = List[List[Float64]]()
        if not tree_base:
            unit_params = _unit_params(nested[0], count, seed)
        var plan = meta_admit_plan(e.kind, 0.0, 0, cap, False, nested, List[Float64](), List[Int](), words^,
                                   List[List[Int32]](), List[List[Int32]]())
        if len(targets) == 4 or len(unit_params) > 0:
            try:
                if len(targets) == 4:
                    meta_plan_bag_targets(meta_admit_handle(plan), targets^)
                if len(unit_params) > 0:
                    meta_plan_bag_params(meta_admit_handle(plan), unit_params^)
            except error:
                meta_admit_release(plan)
                raise error^
        return plan^
    except error:
        _release_all(nested)  # `meta_admit_plan` released them itself when it raised; nothing is left to release then
        raise error^


# ---------------------------------------------------------------- AdaBoost (kinds 8 / 9)


def _loss_code(v: SchemaValue) -> Int:
    """AdaBoostRegressor._LOSSES' code of `loss`, -1 for a value it does not hold."""
    if _is_text(v, "linear"):
        return 0
    if _is_text(v, "square"):
        return 1
    if _is_text(v, "exponential"):
        return 2
    return -1


def _seed_slot(mut plan: MemberPlan, seed: Int) raises:
    """The base's seed slot words (the door admits the first round's clone, `_sub_seed(seed, 0)` in its
    random_state: an exact nonnegative int, both readings, no flag)."""
    if len(plan.params) < ADA_MEMBER_SEED_WORD + 3:
        raise Error("mojolearn: internal error (please report it): an AdaBoost member's base has no seed slot")
    plan.params[ADA_MEMBER_SEED_WORD] = bitcast[DType.float64](Int64(seed))
    plan.params[ADA_MEMBER_SEED_WORD + 1] = Float64(seed)
    plan.params[ADA_MEMBER_SEED_WORD + 2] = 0.0


def _admit_boosted_units(kind: Int, count: Int, seed: Int, rate: Float64, loss_code: Int,
                         mut nested: List[MetaNested]) raises -> MemberPlan:
    """AdaBoost over an estimator that is no tree (ensemble/ensemble_member.mojo THE UNIT ROUNDS): the settings words with
    none of a tree's (no session, no target codes, no class-weight tail: the estimator's own fit applies its class_weight
    and checks its targets), and round u's words with the random_state `_sub_seed(seed, u)`, packed by the estimator's own
    schema as a Bagging's member u's (`_unit_params`). Once per construction."""
    var words = List[Float64](length=META_ADA_WORDS + 3, fill=0.0)  # (the tail: no class_weight of AdaBoost's own to apply)
    words[META_ADA_COUNT] = Float64(count)
    words[META_ADA_SEED] = seed_word_of(seed)  # exact bits: core/seed_u64.mojo
    words[META_ADA_RATE] = rate
    words[META_ADA_LOSS] = Float64(loss_code)
    var unit_params = _unit_params(nested[0], count, seed)
    var plan = meta_admit_plan(kind, 0.0, 0, 0, False, nested, List[Float64](), List[Int](), words^, List[List[Int32]](),
                               List[List[Int32]]())
    if len(unit_params) > 0:
        try:
            meta_plan_bag_params(meta_admit_handle(plan), unit_params^)
        except error:
            meta_admit_release(plan)
            raise error^
    return plan^


def _admit_ada(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
               mut nested: List[MetaNested]) raises -> MemberPlan:
    """`_admit_ada` (module note), in its order."""
    var classifier = e.kind == META_ADA_CLASSIFIER
    var owner = String("AdaBoostClassifier") if classifier else String("AdaBoostRegressor")
    var given = _final(e, keys, values, "estimator")
    _clone_base(given, String("DecisionTreeClassifier") if classifier else String("DecisionTreeRegressor"),
                1 if classifier else 3, nested)
    # THE DOOR'S REFUSAL: `meta_ada_validate`, the readings, `meta_require_tree`, `boost_member_device`, in order
    var loss_code = 0
    var count = 0
    var rate = 0.0
    var seed = 0
    var refusal = String("")
    try:
        # (lane w520-s4: AdaBoostClassifier's `algorithm` is gone, as from scikit-learn 1.8: SAMME is the algorithm)
        if not classifier:
            var loss = _final(e, keys, values, "loss")
            loss_code = _loss_code(loss)
            if loss_code < 0:
                raise Error(String(_LOSS_WORDS) + schema_repr(loss))
        count = boost_py_int(_final(e, keys, values, "n_estimators"))
        boost_check_n_estimators(count)
        rate = boost_py_float(_final(e, keys, values, "learning_rate"))
        boost_check_learning_rate(rate)
        seed = boost_seed(_final(e, keys, values, "random_state"))
        _require_boosted(given, nested, owner)
        if not classifier:
            _numbered_base(given, nested)
        _device_check(_final(e, keys, values, "device"), nested, owner)
    except error:
        refusal = String(error)
    if refusal.byte_length() > 0:
        return _refused_first(e.kind, 0, refusal^, nested)  # no n_jobs: `_cap_of` answers 0
    try:
        # a splitter='random' tree (lane p3-e0b, after lane M-TREES: a random tree by name carries its inner one-tree
        # ExtraTrees words, word 1 = 2, fitted and predicted on route.second): its rounds fit that inner forest as the
        # Python admission's `forest_dt_random_inner` base does, META_ADA_DT_RANDOM 1 (`_fit_ada`'s tree_base word)
        var dt_random = nested[0].plan.family == MEMBER_FAMILY_TREE and _is_text(_nested_value(nested[0], "splitter"),
                                                                                 "random")
        var needs = MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
        if classifier:
            needs |= MEMBER_CAN_CLASSIFIER | MEMBER_CAN_SAMPLE_WEIGHT
        if not meta_nested_serves(nested[0], needs, classifier):
            var asked = String("fit with sample_weight, predict, export and import as a classifier")
            if not classifier:
                asked = String("fit, predict, export and import as a regressor")
            _unserved(nested, e, "it does not " + asked)
        if not _tree_family(nested[0].plan.family):
            return _admit_boosted_units(e.kind, count, seed, rate, loss_code, nested)
        # the first round's clone (`_validated_clone(base, template, _sub_seed(seed, 0))`): its seed in the words
        _seed_slot(nested[0].plan, _sub_seed(seed, 0))
        # `_ada_native_base`: an exact best-splitter DecisionTree (squared error for the regressor) fits through
        # the data session rounds
        var best = _is_text(_nested_value(nested[0], "splitter"), "best")
        var criterion = _nested_value(nested[0], "criterion")
        var native = False
        # (audit w652a) a base given monotonic_cst fits through the member rounds (the forest member serves the
        # constraint, ensemble/forest_member_run.mojo `_monotonic_words`): the session rounds' forest config has no
        # constraint word and would grow it unconstrained
        var unconstrained = _is_none(_nested_value(nested[0], "monotonic_cst"))
        # (lane w848) a base given ccp_alpha too: the pruning is a fit option of the forest member (`_ccp_prune`), which
        # the session rounds do not run: their trees came back unpruned
        var unpruned = _nested_value(nested[0], "ccp_alpha").number == 0.0
        if classifier:
            native = nested[0].name == "DecisionTreeClassifier" and best and unconstrained and unpruned
        else:
            native = (nested[0].name == "DecisionTreeRegressor" and best and unconstrained and unpruned
                      and _is_text(criterion, "squared_error"))  # (audit w1048a) 'mse' is no spelling any more
        # the regression criteria's codes (the forest tables' `reg_criteria`, the schema's spellings)
        var squared = _spelling_code(schema_find("DecisionTreeRegressor"), "criterion", "squared_error", -1)
        # the target check codes the rounds read (`forest_config(..., targets = not classifier)`)
        var target = -1
        var poisson = -2
        var gamma = -2
        var inverse_gaussian = -2
        if not classifier:
            target = _criterion_code(nested[0], criterion)
            poisson = _spelling_code(nested[0].index, "criterion", "poisson", -2)
            if target != poisson:
                gamma = _spelling_code(nested[0].index, "criterion", "gamma", -2)
                inverse_gaussian = _spelling_code(nested[0].index, "criterion", "inverse_gaussian", -2)
        # the data session's share word (`_ada_session_choice` with the x_trees image's switches, in a fast run
        # whose member is fast): this library's mode is both (one mode per library)
        var share = False
        comptime if MEMBER_ROUTE_MODE == NUMERIC_FAST:
            share = boost_ada_session_choice(String("fast"), xt_fast_switches(meta_route_glue())) == "share"
        var words = List[Float64](capacity=META_ADA_WORDS + 3)
        words.append(Float64(count))  # META_ADA_COUNT
        words.append(seed_word_of(seed))  # META_ADA_SEED (exact bits: core/seed_u64.mojo)
        words.append(rate)  # META_ADA_RATE
        words.append(Float64(loss_code))  # META_ADA_LOSS
        words.append(1.0 if native else 0.0)  # META_ADA_NATIVE
        words.append(1.0 if share else 0.0)  # META_ADA_SHARE
        words.append(Float64(squared))  # META_ADA_SQUARED
        words.append(Float64(target))  # META_ADA_TARGET
        words.append(Float64(poisson))  # META_ADA_POISSON
        words.append(Float64(gamma))  # META_ADA_GAMMA
        words.append(Float64(inverse_gaussian))  # META_ADA_INVERSE_GAUSSIAN
        words.append(1.0 if dt_random else 0.0)  # META_ADA_DT_RANDOM
        var cw = _none()
        if classifier:
            cw = _nested_value(nested[0], "class_weight")
        try:
            _cw_tail(nested[0], cw, words)
        except error:
            return _refused_first(e.kind, 0, String(error), nested)
        return meta_admit_plan(e.kind, 0.0, 0, 0, False, nested, List[Float64](), List[Int](), words^,
                               List[List[Int32]](), List[List[Int32]]())
    except error:
        _release_all(nested)
        raise error^
