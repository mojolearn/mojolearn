# SPDX-License-Identifier: Apache-2.0
"""The member boundary shared by the Tree (13), Forest (14) and ExtraTrees
(15) families (UNPACK / PACK of core/forest_member_run.mojo). Each family's
boundary file (providers/python/member_<family>_boundary_door.mojo) calls
these with the kind prefix its classes connect under ("dt_", "rf_", "et_").

  * `forest_member_admit_common` (UNPACK, once per member): the estimator's
    own constructor checks and derived configuration (`forest_get_params`,
    the RF / ET derive, `forest_config`) on a SCRATCH dictionary, so the
    template estimator a meta-estimator holds is never mutated; the fit
    mode and predict engine the estimator's own fit and predict would read;
    its route (the run context of its device, `trees_route_context`, and the
    forest entry of that context's image in `route.entry`); the parameter
    words of core/forest_member_run.mojo (word 10, the importance fit, left
    at 0: a caller that reads importances sets it; word 11, the out-of-bag
    fit, from the estimator's `oob_score`: lane mf-oob3). Returns False, so
    the caller keeps the estimator's own doors, for what the member does not
    publish: DecisionTree splitter='random' (its inner Extra Trees forest),
    `class_weight`, and the deviance criteria of a regressor (poisson, gamma, inverse_gaussian:
    their target check reads y).
    `caller_rows` (lane mf-ada2, AdaBoost's member rounds): the caller
    multiplies the class_weight row weights into the fit's row weights
    itself and runs the deviance criteria's target check on each fit's
    targets itself (xtrees/trees_ada_fit_run.mojo), so those two are
    admitted; splitter='random' still is not (the caller admits a
    random-splitter tree's inner forest itself).
  * `forest_member_pack_common` (PACK): the fitted attributes and model
    arrays the estimator's own fit writes, from the state's blocks, and
    `feature_importances_` when the state holds them (else removed, as the
    estimator's fit removes it), the out-of-bag outputs of a state fitted
    with word 11 (`oob_decision_function_` or `oob_prediction_`, float64,
    and `oob_score_`, as the estimator's oob fit writes them), and
    `classes_` / `n_classes_` of a
    classifier: the caller's labels (`member_pack_labeled`) are TAKEN before
    the refresh (which clears the instance dictionary, the held key with it)
    and written after it, as the estimator's own fit writes them.
  * `forest_member_state_common` (UNPACK): a member state from a fitted
    estimator's five model arrays and, when it has them, its
    `feature_importances_`.
  * `forest_member_host_admit` (UNPACK, lane mf-hostent5): a saved
    `HostForest` as the PREDICT-ONLY kind (core/forest_member_run.mojo word
    [0] 2 / 3): the family its file names (an extra-trees file is the
    ExtraTrees family's state: `owner.plan.family`), the host image of the
    identical tier whatever device the file recorded (HostForest predicts on
    the CPU binding), its saved engine as word [9]; its state is imported by
    `forest_member_state_common` from the same five arrays and dimensions a
    RandomForest / ExtraTrees state is.

SERIAL BY NATURE: one member's admission or publication (a few record reads
and five block copies); a caller runs its members in parallel.
"""
from std.memory import unsafe_memcpy, bitcast
from std.python import Python, PythonObject
from bindings.member_owner_unpack import MemberOwner, member_labels_take
from bindings.py_balanced import py_call, py_get, py_item, py_setitem, py_fields, py_type
from bindings.admitted_input_unpack import admitted_vector, admitted_array, classical_view, admitted_dtype
from bindings.classical_arrays_door import classical_address, classical_c_order
from bindings.trees_public_inputs_door import trees_builtins, trees_table, trees_freeze, trees_address
from bindings.trees_route_boundary_door import trees_route_context, trees_cpu_context, _process_cpu_only
from bindings.trees_keys_unpack import trees_keys
from core.member_families import MEMBER_FAMILY_EXTRA_TREES
from bindings.trees_public_forest_door import (
    forest_kind, forest_get_params, forest_config, forest_capture_mode, forest_prediction_engine, forest_key,
    forest_refresh, _rf_derive, _et_derive,
)
from core.forest_config_run import (
    ForestConfig, forest_target_need, FOREST_TARGET_ANY, FOREST_FEATURES_REFUSED, FOREST_FEATURES_SQRT,
    FOREST_FEATURES_LOG2, FOREST_FEATURES_COUNT, FOREST_FEATURES_FRACTION, FOREST_RF_SLOT_MAX_SAMPLES,
    FOREST_RF_SLOT_BINS, FOREST_RF_SLOT_BOOTSTRAP,
)
from core.member_schema import schema_words
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE
from core.member_schema_table import SCHEMA_INDEX_RANDOMFORESTCLASSIFIER, SCHEMA_INDEX_RANDOMFORESTREGRESSOR
from core.device_route import DeviceRoute
from core.member_route_rows import forest_route_row
from core.forest_member_run import FM_WORD_OOB, FM_HEAD, FM_BLOCK_OOB, FM_BLOCK_OOB_SCORE, FM_FLAG_BORROW
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE,
    MEMBER_BLOCK_FEATURE_IMPORTANCES, MEMBER_F32, MEMBER_F64, MEMBER_I32,
)

comptime _NAMES = 5


def _model_names() raises -> PythonObject:
    return Python.tuple("_offsets", "_colid", "_quesval", "_left_child", "_leaves")


def _dtype(index: Int) -> Int:
    return MEMBER_F32 if index == 2 or index == 4 else MEMBER_I32


def _family_of(kind: String) -> String:
    return String("et") if kind.startswith("et_") else String("rf")


def forest_member_admit_common(model: PythonObject, kind_word: Int, prefix: String, context: PythonObject,
    mut owner: MemberOwner, caller_rows: Bool = False) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator (see the module docstring)."""
    var run = trees_route_context(model, context)
    var kind = forest_kind(model, run)
    var classifier = kind.endswith("_classifier")
    if not kind.startswith(prefix) or classifier != (kind_word == 0):
        return False
    var et = _family_of(kind) == "et"
    var params = forest_get_params(model, run)
    # The estimator's own constructor checks and derived state, on a scratch
    # dictionary (what `forest_refresh` would leave in the instance).
    var derived = _et_derive(model, params, kind, run) if et else _rf_derive(model, params, kind, run)
    var b = trees_builtins()
    var scratch = py_call(b.dict, params)
    _ = py_call(scratch.update, derived)
    if kind.startswith("dt_"):
        var splitter = py_get(scratch, PythonObject("splitter"))
        if splitter is not None and Bool(py=splitter == PythonObject("random")):
            return False
    if classifier and not caller_rows and py_get(scratch, PythonObject("class_weight")) is not None:
        return False
    var mode = forest_capture_mode(scratch, run)
    var engine = forest_prediction_engine(scratch, run)
    var config = forest_config(scratch, py_item(scratch, PythonObject("_cfg")), kind, not classifier, run)
    # `oob_score` (lane mf-oob3): word 11 below. Only the RF configuration
    # reads it (`_rf_config`); an ExtraTrees `oob_score=True` reaches its own
    # fit, which refuses it in its words, as before.
    if config.class_weighted and not caller_rows:
        return False
    if not classifier and not caller_rows and forest_target_need(config) != FOREST_TARGET_ANY:
        return False
    # The conversions the estimator's fit would refuse: refused now, in its words.
    if config.refusal != "":
        raise Error(config.refusal)
    if config.refusal_late != "":
        raise Error(config.refusal_late)
    if config.features.form == FOREST_FEATURES_REFUSED:
        raise Error(config.features.refusal)
    var native = trees_table(run, mode, "_mojolearn_trees" if et else "_mojolearn_rf")
    owner.plan.route = forest_member_route(native, et)
    var words = forest_member_words(config, classifier, et, mode, engine, kind)
    owner.plan.params = words^
    owner.pins = Python.tuple(native, run)
    return True


def _fitted_config(fields: PythonObject, cfg: PythonObject, kind: String, classifier: Bool, run: PythonObject,
    who: String) raises -> ForestConfig:
    """`forest_config` of a fitted forest's `_cfg`; a read that raises (a key removed, a value of the wrong type)
    is refused in words naming `_cfg` (`forest_member_fitted_words`)."""
    try:
        return forest_config(fields, cfg, kind, not classifier, run)
    except error:
        raise Error("RuntimeError: mojolearn: this fitted " + who + "'s stored fitted configuration (_cfg) was"
                    + " edited by hand and cannot be read (" + String(error) + "); fit it again")


def forest_member_fitted_words(model: PythonObject, kind: String, mode: String, groves: Bool,
    context: PythonObject) raises -> List[Float64]:
    """The MEMBER_OP_NEW words of a FITTED forest's predict state from its STORED FITTED CONFIGURATION (Andrew
    2026-12-06: as scikit-learn, whose predict reads no constructor parameter): the `_cfg` (and an Extra Trees'
    `_criterion_code`) the fit's refresh stored, through the same `forest_config` and `forest_member_words` the
    admission uses, with the predict's mode and engine. A hold miss (`_tree_hold`: a deep copy, an unpickle, an
    edited field) used `forest_member_admit_common`, which re-reads every constructor parameter
    (`forest_get_params`): a parameter deleted (or reassigned) by hand after the fit made the copy refuse while the
    recorded model (a hold hit) predicted. Every constructed forest holds `_cfg` (the constructor derives it; a
    pickle and a deep copy carry the whole instance dictionary), so a fitted one without it, or with one no fit
    would accept, had it deleted or edited by hand: refused here in words that name it (audit-decisions,
    orchestrator's decision 2026-12-06; the lane fell back to the constructor parameters). Once per hold miss;
    nothing on a hit."""
    var fields = py_fields(model)
    var cfg = py_get(fields, trees_keys()[].k__cfg)
    var who = String(py_type(model).__name__)
    if cfg is None or not Bool(py=py_call(trees_builtins().isinstance, cfg, trees_builtins().dict)):
        raise Error("RuntimeError: mojolearn: this fitted " + who + " has lost its stored fitted configuration"
                    + " (_cfg, deleted or replaced by hand); fit it again")
    var run = trees_route_context(model, context)
    var classifier = kind.endswith("_classifier")
    var et = _family_of(kind) == "et"
    var config = _fitted_config(fields, cfg, kind, classifier, run, who)
    var refused = config.refusal if config.refusal != "" else config.refusal_late
    if refused == "" and config.features.form == FOREST_FEATURES_REFUSED:
        refused = config.features.refusal
    if refused != "":
        raise Error("RuntimeError: mojolearn: this fitted " + who + "'s stored fitted configuration (_cfg) was"
                    + " edited by hand into one no fit accepts (" + refused + "); fit it again")
    return forest_member_words(config, classifier, et, mode, "parallel_groves" if groves else "sequential", kind)


def forest_member_route(native: PythonObject, et: Bool) raises -> DeviceRoute:
    """The member route over the forest image `native` (its native key and entry): one dictionary read."""
    var key_words = py_get(native, PythonObject("trees_native_key" if et else "rf_native_key"))
    if key_words is None:
        raise Error("ImportError: mojolearn: the forest binding publishes no native entry table")
    # the family's one route row (core/member_route_rows.mojo; the C library's too, lane CAPI-DEVICES); the words
    # are read into locals first (AGENTS.md part 6: no Python subscript inside a return)
    var mode = Int(py=key_words[0])
    var vendor = Int(py=key_words[1])
    var entry = forest_key(native)
    return forest_route_row(mode, vendor, entry)


def forest_member_words(config: ForestConfig, classifier: Bool, et: Bool, mode: String,
    engine: String, kind: String) raises -> List[Float64]:
    """MEMBER_OP_NEW words of core/forest_member_run.mojo from a resolved configuration, fit mode and predict
    engine (word 10 0: no importance fit unless the caller asks; word 11 the estimator's oob_score).

    RandomForestClassifier / RandomForestRegressor (kind rf_*): PACKED BY THE CORE SCHEMA (core/schema/forest.json
    through core/member_schema.mojo `schema_words`, the C path's packing; lane CAPI, staged schema) from the
    configuration the constructor admitted (`_cfg` as `forest_config` read it); word 8 is this door's fit mode (the
    C library is identical-only). DecisionTree* (the RF layout with fixed single-tree arguments and a regressor's
    image bin count) and ExtraTrees* (the ET layout) keep the per-slot copy below until their own schema entries
    exist (their family lanes)."""
    if kind == "rf_classifier" or kind == "rf_regressor":
        var words = _rf_schema_words(config, classifier, engine)
        words[8] = 1.0 if mode == "fast" else 0.0
        return words^
    var slots = len(config.ints)
    var words = List[Float64](capacity=FM_HEAD + 3 * slots)
    words.append(0.0 if classifier else 1.0)
    words.append(1.0 if et else 0.0)
    words.append(Float64(config.criterion))
    words.append(Float64(config.features.form))
    words.append(Float64(config.features.count))
    words.append(config.features.fraction)
    words.append(1.0 if config.bins_image else 0.0)
    words.append(config.rows_fraction)
    words.append(1.0 if mode == "fast" else 0.0)
    words.append(1.0 if engine == "parallel_groves" else 0.0)
    words.append(0.0)  # word 10 (FM_WORD_IMPORTANCES): no importance fit unless the caller asks
    words.append(1.0 if config.oob_score else 0.0)  # word 11 (FM_WORD_OOB): the estimator's oob_score
    words.append(Float64(slots))  # word 12 (FM_WORD_SLOTS)
    for k in range(slots):  # driver-loop: over the configuration's parameter slots (about twenty)
        words.append(bitcast[DType.float64](Int64(config.ints[k])))
        words.append(config.floats[k])
        words.append(1.0 if config.bad[k] != 0 else 0.0)
    return words^


def _int_slot(mut keys: List[String], mut values: List[SchemaValue], name: String, value: Int):
    """An int slot's admitted value, exact (core/member_schema_types.mojo SchemaValue.integer: a random_state above
    2**53 keeps every bit, as the door's own int64 slot word did before the schema; lane ADAPTER-GEN item 2)."""
    keys.append(name)
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String("")))


def _float_slot(mut keys: List[String], mut values: List[SchemaValue], name: String, value: Float64):
    keys.append(name)
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, value, String("")))


def _rf_schema_words(config: ForestConfig, classifier: Bool, engine: String) raises -> List[Float64]:
    """The RF words from the core schema: each slot's admitted value (the cfg's int / float reading: the float
    view where the parameter is a float, the int view where it is an int) named as the schema names it; the
    feature form as its spelling; the criterion as its code. Once per fit / plan."""
    var keys = List[String]()
    var values = List[SchemaValue]()

    # the criterion's spelling of its code (randomforest.py _CLS_CRITERIA / _REG_CRITERIA; the schema's spellings)
    keys.append(String("criterion"))
    var spelling = String("gini")
    if config.criterion == 1:
        spelling = "entropy"
    elif config.criterion == 2:
        spelling = "squared_error"
    elif config.criterion == 4:
        spelling = "poisson"
    elif config.criterion == 5:
        spelling = "gamma"
    elif config.criterion == 6:
        spelling = "inverse_gaussian"
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, spelling^))
    if len(config.ints) > 16:
        _float_slot(keys, values, "min_weight_fraction_leaf", config.floats[16])
    keys.append(String("oob_score"))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if config.oob_score else 0.0, String("")))
    _float_slot(keys, values, "max_samples", config.floats[FOREST_RF_SLOT_MAX_SAMPLES])
    _int_slot(keys, values, "n_estimators", config.ints[3])
    _int_slot(keys, values, "max_depth", config.ints[4])
    _int_slot(keys, values, "max_leaves", config.ints[5])
    keys.append(String("max_features"))
    if config.features.form == FOREST_FEATURES_SQRT:
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("sqrt")))
    elif config.features.form == FOREST_FEATURES_LOG2:
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("log2")))
    elif config.features.form == FOREST_FEATURES_COUNT:
        values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(config.features.count), Int64(config.features.count),
                                  String("")))
    elif config.features.form == FOREST_FEATURES_FRACTION:
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, config.features.fraction, String("")))
    else:
        values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
    _int_slot(keys, values, "n_bins", config.ints[FOREST_RF_SLOT_BINS])
    _int_slot(keys, values, "min_samples_leaf", config.ints[8])
    _int_slot(keys, values, "min_samples_split", config.ints[9])
    _float_slot(keys, values, "min_impurity_decrease", config.floats[10])
    keys.append(String("bootstrap"))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if config.ints[FOREST_RF_SLOT_BOOTSTRAP] != 0 else 0.0, String("")))
    _int_slot(keys, values, "random_state", config.ints[13])
    _int_slot(keys, values, "n_streams", config.ints[14])
    _int_slot(keys, values, "max_batch_size", config.ints[15])
    keys.append(String("inference_engine"))
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, engine.copy()))
    var packed = schema_words(SCHEMA_INDEX_RANDOMFORESTCLASSIFIER if classifier else SCHEMA_INDEX_RANDOMFORESTREGRESSOR,
                              keys, values)
    return packed.words.copy()


def forest_member_saved_words(kind_word: Float64, et: Bool, groves: Bool) -> List[Float64]:
    """MEMBER_OP_NEW words of a state that only IMPORTS a saved forest and predicts (core/forest_member_run.mojo:
    a state reads its parameter slots only at FIT): `kind_word` (0 / 1 a public classifier / regressor, 2 / 3 a
    HostForest's), the layout, unread fit settings, the identical tier (word 8 = 0; the caller sets the fast
    tier), the engine (word 9), no importance or out-of-bag fit, three empty parameter slots. Once per hold
    miss. One body for HostForest's admission (kinds 2 / 3) and an inference-only public archive's hold
    (bindings/member_tree_boundary_door.mojo `_tree_hold`, kinds 0 / 1; lane TFIX2-TREES)."""
    var slots = 3
    var words = List[Float64](capacity=FM_HEAD + 3 * slots)
    words.append(kind_word)
    words.append(1.0 if et else 0.0)
    words.append(-1.0)
    words.append(0.0)
    words.append(0.0)
    words.append(0.0)
    words.append(0.0)
    words.append(0.0)
    words.append(0.0)
    words.append(1.0 if groves else 0.0)
    words.append(0.0)  # word 10 (FM_WORD_IMPORTANCES)
    words.append(0.0)  # word 11 (FM_WORD_OOB)
    words.append(Float64(slots))  # word 12 (FM_WORD_SLOTS)
    for _ in range(slots):  # small-loop(slots): the three unread parameter slots
        words.append(0.0)
        words.append(0.0)
        words.append(1.0)
    return words^


def forest_member_host_admit(model: PythonObject, context: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK of a saved HostForest (kind 2 of the mark; see the module docstring). False (the caller keeps
    its old path) for an instance that carries no saved forest."""
    var fields = py_fields(model)
    var family = py_get(fields, PythonObject("family"))
    var is_classifier = py_get(fields, PythonObject("is_classifier"))
    var engine = py_get(fields, PythonObject("_inference_engine"))
    if family is None or is_classifier is None or engine is None or py_get(fields, PythonObject("_offsets")) is None:
        return False
    var et = String(py=family) == "et"
    var classifier = Bool(py=is_classifier)
    var run = context if _process_cpu_only(context) else trees_cpu_context(context)
    var native = trees_table(run, "identical", "_mojolearn_trees" if et else "_mojolearn_rf")
    var key_words = py_get(native, PythonObject("trees_native_key" if et else "rf_native_key"))
    if key_words is None:
        raise Error("ImportError: mojolearn: the forest binding publishes no native entry table")
    # the family's one route row (core/member_route_rows.mojo; `forest_member_route` above reads the same)
    owner.plan.route = forest_route_row(Int(py=key_words[0]), Int(py=key_words[1]), forest_key(native))
    if et:
        owner.plan.family = MEMBER_FAMILY_EXTRA_TREES
    # The predict-only words: kind, layout, then unread fit settings, the identical tier (word 8 = 0), the
    # saved engine (word 9), no importance or out-of-bag fit, three empty parameter slots.
    owner.plan.params = forest_member_saved_words(2.0 if classifier else 3.0, et, String(py=engine) == "parallel_groves")
    owner.pins = Python.tuple(native, run)
    return True


def forest_member_pack_common(model: PythonObject, context: PythonObject, b: PythonObject, plan: MemberPlan,
    state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the estimator's own fit does (the refreshed configuration, the fit mode,
    the five frozen model arrays, the dimensions and a classifier's
    `classes_`). A RandomForest / DecisionTree fit's notices are the
    state's fit notices, raised by the caller (core/member_notices.mojo),
    never here."""
    var run = trees_route_context(model, context)
    var kind = forest_kind(model, run)
    # Taken before `forest_refresh` clears the instance dictionary.
    var labels = member_labels_take(py_fields(model), b)
    var fields = forest_refresh(model, kind, run)
    _ = forest_capture_mode(fields, run)
    var names = _model_names()
    var call = MemberCall(plan.route, state)
    for i in range(_NAMES):  # driver-loop: over the five model arrays
        call.block = MEMBER_BLOCK_FAMILY + i
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var count = call.dst.rows * call.dst.cols
        var array = admitted_vector(count, "<f4" if _dtype(i) == MEMBER_F32 else "<i4", run)
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=trees_address(array)),
            src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=call.dst.data), count=4 * count)
        trees_freeze(array)
        py_setitem(fields, names[i], array)
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var features = Int(scalars[0])
    var classes = Int(scalars[4])
    var meta = List[Int]()
    for k in range(Int(scalars[5])):  # small-loop(meta): at most XF_META_MAX export metadata words
        meta.append(Int(scalars[6 + k]))
    py_setitem(fields, "n_features_in_", PythonObject(features))
    py_setitem(fields, "_n_trees", PythonObject(Int(scalars[1])))
    py_setitem(fields, "_num_outputs", PythonObject(Int(scalars[3])))
    py_setitem(fields, "_resident_holder", Python.dict())
    if classes > 0:
        py_setitem(fields, "n_classes_", PythonObject(classes))
        if labels is not None:
            py_setitem(fields, "classes_", labels)
    # ET's third metadata word is its depth cap (the RF / DT layout's is the
    # fit notice mask, carried by the state: core/member_notices.mojo).
    if _family_of(kind) == "et" and len(meta) >= 6:
        py_setitem(fields, "depth_cap_bound_", PythonObject(meta[2] != 0))
        py_setitem(fields, "max_depth_resolved_", PythonObject(meta[3]))
        py_setitem(fields, "max_features_", PythonObject(meta[4]))
        py_setitem(fields, "_n_samples_bootstrap", PythonObject(meta[5]) if meta[5] != 0 else PythonObject(None))
    # The block count (6, or 7 with importances) of the last export.
    if call.out_cols > 6:
        call.block = MEMBER_BLOCK_FEATURE_IMPORTANCES
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var width = call.dst.rows * call.dst.cols
        var importance = admitted_vector(width, "<f4", run)
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=trees_address(importance)),
            src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=call.dst.data), count=4 * width)
        py_setitem(fields, "feature_importances_", importance)
    else:
        _ = py_call(fields.pop, PythonObject("feature_importances_"), PythonObject(None))
    # The out-of-bag outputs (word 11), as `_rf_fit_classifier` /
    # `_rf_fit_regressor` write them: a new float64 Array and the score as a
    # Python float.
    if len(plan.params) > FM_WORD_OOB and plan.params[FM_WORD_OOB] != 0.0:
        call.block = FM_BLOCK_OOB
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var rows = call.dst.rows
        var cols = call.dst.cols
        var oob = admitted_array(Python.tuple(rows, cols), "<f8", run) if classes > 0 else admitted_vector(
            rows, "<f8", run)
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=trees_address(oob)),
            src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=call.dst.data), count=8 * rows * cols)
        call.block = FM_BLOCK_OOB_SCORE
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var score = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)[0]
        py_setitem(fields, "oob_decision_function_" if classes > 0 else "oob_prediction_", oob)
        py_setitem(fields, "oob_score_", PythonObject(score))
    py_setitem(fields, "_mojolearn_fitted", True)


def forest_member_state_common(model: PythonObject, context: PythonObject, plan: MemberPlan,
    query: Bool = False) raises -> Int:
    """UNPACK: `_forest_state` with the five model arrays copied into the state (meta callers, the leaf door, a
    hold miss of a model that already holds a state)."""
    return _forest_state(model, context, plan, query, PythonObject(None))


def forest_member_state_lent(model: PythonObject, context: PythonObject, plan: MemberPlan,
    lent_pins: PythonObject) raises -> Int:
    """UNPACK of a public hold miss (`query`) whose owner pins `lent_pins` for the state's whole life: THE BORROWED
    BLOCKS (wave 7b TREE-D D4; core/forest_member_run.mojo FM_FLAG_BORROW): the state reads the five model arrays
    where they are (no copy) and every admitted array object is appended to `lent_pins` for the owner to pin."""
    return _forest_state(model, context, plan, True, lent_pins)


def _forest_state(model: PythonObject, context: PythonObject, plan: MemberPlan, query: Bool,
    lent_pins: PythonObject) raises -> Int:
    """UNPACK: a new member state holding the five model arrays of the
    fitted `model`. The caller frees it (`member_free`). `query` True (the
    public predicts' hold misses: HostForest's `_forest_hold`, the forest
    classes' `_tree_hold`): only what the old predict doors read is
    imported (see the note at `importance_source`). `lent_pins` a Python
    list: the arrays are borrowed (FM_FLAG_BORROW) and pinned there; None:
    copied."""
    var fields = py_fields(model)
    var names = _model_names()
    var views = List[PythonObject]()
    var addresses = List[Int]()
    var counts = List[Int]()
    for i in range(_NAMES):  # driver-loop: over the five model arrays
        var source = py_get(fields, names[i])
        if source is None:
            raise Error("NotFittedError: this member is not fitted yet")
        var view = classical_view(source, context, "forest model")
        # The estimator's own admission of a model array before it reads its words (the forest door's sequential
        # vote and snapshot, edge-hunt-trees round 2): the flat export dtype, one dimension, contiguous. Before
        # (wave 5 audit A3), a restored or reassigned array of another dtype (int64 `_colid`, float64 `_quesval`)
        # or a strided view was copied in as int32 / float32 words: wrong votes. Once per import, not per row.
        if (admitted_dtype(view, context) != ("<f4" if _dtype(i) == MEMBER_F32 else "<i4")
                or Int(py=view.ndim) != 1 or not classical_c_order(view, context)):
            raise Error("forest model arrays must have their original flat dtypes")
        addresses.append(Int(py=classical_address(view)))
        counts.append(Int(py=view.size))
        views.append(view)
    var trees = Int(py=py_item(fields, PythonObject("_n_trees")))
    var outputs = Int(py=py_item(fields, PythonObject("_num_outputs")))
    var classes = 0
    if query:
        # wave 6 lane ANB (the public predicts' hold misses): the old votes (f2ed0dbf1e
        # bindings/host_tree_native_door.mojo `host_tree_vote` :129-186; bindings/trees_public_forest_door.mojo
        # `_state` :1652-1664 and `_snapshot`) never read n_classes_ (their vote width is `_num_outputs`) nor
        # feature_importances_. Before, a classifier whose n_classes_ was absent or differed from `_num_outputs`
        # was refused by the member's import ("class count differs from its outputs"), and a non-float32 (or, for
        # ExtraTrees, any) feature_importances_ refused the predict. Now a classifier's class word is its output
        # count (the vote width the old door used; nothing publishes it: neither caller re-points n_classes_),
        # and the importances are not imported (neither caller re-points them). Once per miss.
        var head = plan.params[0] if len(plan.params) > 0 else 1.0
        if head == 0.0 or head == 2.0:
            classes = outputs
    else:
        var classes_source = py_get(fields, PythonObject("n_classes_"))
        classes = 0 if classes_source is None else Int(py=classes_source)
    var scalars: List[Float64] = [Float64(py=py_item(fields, PythonObject("n_features_in_"))), Float64(trees),
        Float64(counts[1]), Float64(outputs), Float64(classes), 2.0, Float64(trees), Float64(outputs)]
    var importance_source = PythonObject(None) if query else py_get(fields, PythonObject("feature_importances_"))
    var importance = PythonObject(None)
    if importance_source is not None:
        importance = classical_view(importance_source, context, "forest feature importances")
        if admitted_dtype(importance, context) != "<f4":
            raise Error("TypeError: mojolearn: a forest's feature_importances_ is float32")
    var call = member_new(plan)
    try:
        var borrow = lent_pins is not None
        if borrow:
            call.flags = FM_FLAG_BORROW
            for i in range(_NAMES):  # driver-loop: over the five model arrays (the owner pins each)
                # The admitted view the state reads, and its source (a view keeps its base, but a foreign
                # storage's view may not say so: both are pinned, two references each).
                _ = py_call(lent_pins.append, views[i])
                _ = py_call(lent_pins.append, py_get(fields, names[i]))
        for i in range(_NAMES):  # driver-loop: over the five model arrays
            call.block = MEMBER_BLOCK_FAMILY + i
            call.x = MemberMatrix(addresses[i], 1, counts[i], _dtype(i))
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.flags = 0
        if importance is not None:
            call.block = MEMBER_BLOCK_FEATURE_IMPORTANCES
            call.x = MemberMatrix(Int(py=classical_address(importance)), 1, Int(py=importance.size), MEMBER_F32)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = views^
    _ = importance
    _ = len(scalars)
    return call.state
