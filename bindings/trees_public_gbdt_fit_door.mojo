# SPDX-License-Identifier: Apache-2.0
# `GradientBoosting.fit` in one native call (python/mojolearn/ensemble.py):
# the input layout choice (row-major for a FAST Apple binding with the device
# quantizer, else column-major), the target and class checks with their
# wording, the feature flags, the sample weights, the eval set, the
# 36-slot parameter list (the resolved learning rate, leaf iterations and
# random strength, the class weights and the optional tail), the multi-target
# and query/pair tails, the option strings (loss, bootstrap, detector, NaN
# mode, border type, the Ordered fold settings), the `gbdt_fit` /
# `gbdt_fit_rowmajor` launch, and the fitted state read from its outputs.
# The entry, its arguments and their order are the Python path's, so the
# fitted model text keeps its bytes.
#
# Round trips removed against the Python path: X, y, the weights and the eval
# set are staged and handed to the fit entry in the same call (Python
# returned between each conversion, scan and the launch); the output
# dimension is read from the fitted text in the same call.
from gbdt.targets.ranking_options import check_eval_at, check_query_softmax_inputs
from core.mode_answer import MODE_FAMILY_GBDT, answer_mode_word
from std.math import isfinite
from std.memory import bitcast
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_fields
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.params_metadata_native_door import _read, _resolved
from bindings.classical_pandas_door import classical_admit_value
from bindings.trees_public_state_unpack import _release_tree_values
from bindings.py_typed_call import py_call_typed
from bindings.boundary_read_door import read_int, read_float, exact_ndarray_view, view_kind_fits_i64, view_kind_real
from bindings.cpython_borrowed_unpack import borrowed_type_word
from bindings.classical_arrays_door import classical_wrap_array
from bindings.native_buffer_owner_pack import native_buffer_view
from bindings.trees_public_inputs_door import (
    TreesLabels,
    trees_builtins,
    trees_entry,
    trees_need,
    trees_helper,
    trees_address,
    trees_forest_x,
    trees_call,
    trees_encode_labels,
    trees_table,
)
from bindings.trees_public_inputs_run import trees_finite_f32
from bindings.admitted_input_run import AdmittedXView
from bindings.admitted_input_unpack import (
    AdmittedX, admit_f32, admit_weight_words, admitted_vector, admitted_array, classical_view, admitted_dtype,
)
from bindings.classical_arrays_door import classical_address, classical_c_order
# TOMBSTONE: TreesView / trees_view / trees_check_rank / trees_f32 / trees_f32_view / trees_forest_layout / trees_all_finite / trees_check_sample_weight / trees_vector uses (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
from bindings.member_held_view_door import member_held_drop
from bindings.trees_public_gbdt_door import gbdt_table, gbdt_entry_of, _field, _int, _repr, ordered_option_values
from bindings.gbdt_config_run import (
    GbdtConfig, GbdtWords, GBDT_UNSET, GBDT_RATE_AUTO, gbdt_fit_words, gbdt_pad_tail, gbdt_push_int,
    gbdt_fit_options, gbdt_resolved_rate, gbdt_resolved_boosting, gbdt_slot_is_float,
    gbdt_apply_constraints, gbdt_apply_scale_pos_weight,
)
from gbdt.options.split_constraints_request import SplitConstraintsRequest
from std.memory import unsafe_memcpy
from gbdt.fit_request import GbdtFitArgs
from core.fit_loop_clock import FitLoop
from core.entry_table import EntryRef, entry_ref_mode
from core.device_route import device_mode_word
from gbdt.fit_calls import xg_row_major, xg_numeric_mode, xg_fit_addresses
from gbdt.gbdt_member import GB_FLAG_FIT_REQUEST
from bindings.trees_public_gbdt_door import gbdt_public_plan, gbdt_public_route, gbdt_public_keep
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_new, member_call, member_free, MEMBER_OP_FIT, MEMBER_OP_EXPORT,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_FEATURE_IMPORTANCES, MEMBER_F32, MEMBER_I64,
    MEMBER_EXPORT_BYTES,
)
from bindings.gbdt_importances_pack import gbdt_importances_store, GBDT_IMPORTANCES_FIELD
from bindings.trees_boost_constructor_native_unpack import tree_constructor_storage
from bindings.label_input_sources_unpack import labels_list_scalar_kind, LABELS_LIST_INT
from bindings.p3_labels_metrics_native_door import p3_text_codes, P3_TEXT_OK
from bindings.label_list_words_unpack import label_store_address
from bindings.label_list_words_pack import label_list_store
from core.label_words_impl import id_words_coded, group_runs_scan, group_sizes_store_u32, label_codes_i32_to_int
from bindings.gbdt_category_unpack import (
    gbdt_category_columns, gbdt_category_admit, gbdt_category_fit, gbdt_category_apply,
)
from gbdt.trees_gbdt_fit_run import (
    _sabotaged, _pair_end_range,
    GbdtOrderedFacts, GbdtSearchFacts, GBDT_F32_MAX, gbdt_nan, gbdt_auto_rate, gbdt_check_ordered_options,
    gbdt_validate_search_options, gbdt_id_code, gbdt_id_typestr_supported, gbdt_check_group_rows,
)
from gbdt.gbdt_auto_rate_table import gbdt_auto_rate_row
from bindings.trees_keys_unpack import trees_keys
from bindings.base_helpers_key_unpack import base_helpers_key
from core.base_helpers_calls import base_gather_i32
from bindings.operation_names_trees import TREES_OPN_TREES_GBDT_BOOSTING_TYPE, TREES_OPN_TREES_GBDT_LEARNING_RATE
from bindings.py_balanced import py_item
from bindings.trees_route_boundary_door import trees_device_admit
from providers.python.device_route_boundary_door import device_route_clear

def _b() raises -> PythonObject:
    return trees_builtins()


def _str(value: PythonObject) raises -> String:
    return String(py_call(_b().str, value))


def _in(value: PythonObject, table: PythonObject) raises -> Bool:
    return py_contains(table, value)


def _eq(value: PythonObject, text: String) raises -> Bool:
    return Bool(py=value == PythonObject(text))


def _truthy(value: PythonObject) raises -> Bool:
    return Bool(py=py_call(_b().bool, value))


def _is_bool(value: PythonObject) raises -> Bool:
    var t = py_type(value)
    return t is _b().bool or String(t.__name__) == "bool_"


def _float(value: PythonObject) raises -> Float64:
    return Float64(py=py_call_typed(_b().float, value))


def _tables(context: PythonObject) raises -> PythonObject:
    var nk = trees_keys()
    return py_item(context, nk[].k_trees_gbdt_tables)


# ------------------------------------------------------------ resolution


def gbdt_auto_learning_rate(loss: PythonObject, n_rows: Float64, iterations: Float64, use_best: Bool, bfa: Bool,
                            table: PythonObject, context: PythonObject) raises -> PythonObject:
    """`ensemble.catboost_auto_learning_rate`: CatBoost's GPU automatic
    rate, or None where their table has no row. `exp` and `log` are the
    package's portable binary64 routines (the ones `_portable_math`
    loads)."""
    var target = String("")
    if _eq(loss, "Logloss") or _eq(loss, "MultiClass") or _eq(loss, "RMSE"):
        target = String(loss)
    if target == "":
        return PythonObject(None)
    if table is None:
        # The GPU rows are the core's (gbdt/gbdt_auto_rate_table.mojo; lane PYW moved them out of the Python
        # adapter's option tables, same 80 values): the same key, the same row or none.
        var row = gbdt_auto_rate_row(False, target, use_best, bfa)
        if not row.found:
            return PythonObject(None)
        return PythonObject(gbdt_auto_rate(row.a, row.b, row.c, row.d, n_rows, iterations))
    # A caller's own `table=` mapping: looked up as before.
    var coeffs = py_get(table, Python.tuple(PythonObject(target), PythonObject(use_best), PythonObject(bfa)))
    if coeffs is None:
        return PythonObject(None)
    var a = _float(coeffs[0])
    var bb = _float(coeffs[1])
    var c = _float(coeffs[2])
    var d = _float(coeffs[3])
    return PythonObject(gbdt_auto_rate(a, bb, c, d, n_rows, iterations))


def catboost_auto_learning_rate_op(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The public `ensemble.catboost_auto_learning_rate(loss, n_rows,
    iterations, use_best_model, boost_from_average, table=None)`."""
    return gbdt_auto_learning_rate(args[0], _float(args[1]), _float(args[2]), _truthy(args[3]),
                                   _truthy(args[4]), args[5] if _truthy(args[5]) else PythonObject(None), context)


def _check_ordered_options(boosting: String, fields: PythonObject, model: PythonObject, context: PythonObject) raises:
    """`ensemble._check_ordered_options`: UNPACK of its facts (read only
    for an Ordered fit, as before), then the RUN check
    (gbdt/trees_gbdt_fit_run.mojo)."""
    if boosting != "Ordered":
        return
    var t = _tables(context)
    var nk = trees_keys()
    var loss = _field(fields, model, nk[].k_loss, "loss")
    # grow_policy and score_function may be stored as None ("choose for
    # me"): resolved as the fit resolves them (`gbdt_config`). The kind is
    # read only when one of them is None, and only for an Ordered fit.
    var grow_given = _field(fields, model, nk[].k_grow_policy, "grow_policy")
    var score_given = _field(fields, model, nk[].k_score_function, "score_function")
    var kind = 0
    if grow_given is None or score_given is None:
        kind = gbdt_constraint_kind(fields, context)
    var grow = _grow_resolved(grow_given, kind)
    var score = _score_resolved(score_given, loss, grow, kind)
    var facts = GbdtOrderedFacts(
        _eq(grow, "SymmetricTree"),
        _in(loss, py_item(t, nk[].k_multi_output_losses)),
        _in(loss, py_item(t, nk[].k_multi_regression_losses)),
        _in(loss, py_item(t, nk[].k_querywise_losses)),
        _eq(score, "Cosine") or _eq(score, "NewtonCosine"),
        _eq(_field(fields, model, nk[].k_leaf_estimation_method, "leaf_estimation_method"), "Exact"),
        _truthy(_field(fields, model, nk[].k_use_pointwise_searcher, "use_pointwise_searcher")),
        Bool(py=py_get(fields, nk[].k_feature_fraction, PythonObject(1.0)) < PythonObject(1.0)),
        _str(loss), _repr(loss), _str(score))
    gbdt_check_ordered_options(boosting, facts)


def _validate_search_options(grow: PythonObject, score: PythonObject, fields: PythonObject, model: PythonObject,
                             context: PythonObject) raises -> Float64:
    """`ensemble._validate_search_options`: UNPACK of its facts, then the
    RUN check (gbdt/trees_gbdt_fit_run.mojo) that returns the strength the
    fit uses. `grow` and `score` are the RESOLVED grow policy and score
    function (the caller resolved a stored None once: `gbdt_config` per fit,
    the constructor per construction)."""
    var t = _tables(context)
    var nk = trees_keys()
    var rs = _field(fields, model, nk[].k_random_strength, "random_strength")
    var strength = gbdt_nan()
    var real = False
    if rs is not None and not _is_bool(rs) and Bool(py=py_call(_b().isinstance, rs, py_item(context, nk[].k_trees_real_type))):
        real = True
        try:
            strength = _float(rs)
        except:
            strength = gbdt_nan()
    # The texts (two reprs and one str) are only a refusal's: they are built
    # when the check refuses, then the check runs again to raise its own
    # sentence (round2-fixes; perf audit 2 A pattern 9: the door split built
    # them on every fit, the old code only on the refusing branch).
    var facts = GbdtSearchFacts(
        _truthy(_field(fields, model, nk[].k_use_pointwise_searcher, "use_pointwise_searcher")),
        _eq(grow, "SymmetricTree"), String(""),
        _eq(score, "L2") or _eq(score, "NewtonL2"), String(""),
        rs is None, strength, String(""),
        _float(py_item(t, nk[].k_catboost_random_strength)), _float(py_item(t, nk[].k_legacy_random_strength)))
    try:
        return gbdt_validate_search_options(facts)
    except:
        facts.grow_repr = _repr(grow)
        facts.score_repr = _repr(score)
        if real:
            facts.strength_str = _str(PythonObject(strength))
        return gbdt_validate_search_options(facts)


# ------------------------------------------------- the split constraints
#
# UNPACK of `monotone_constraints`, `interaction_constraints`, `reg_alpha`,
# `max_delta_step` and `monotone_penalty` (lane gbdt-constraints-4,
# 2026-11-29): the estimator's stored objects read into the plain request
# (gbdt/options/split_constraints_request.mojo). The constructor runs it to
# refuse a malformed value where it is given; a fit that sets a constraint
# runs it once to build the request string. A fit that sets none never calls
# anything here. Each loop is over the user's own short parameter (features,
# groups or the characters of its text form), once per fit.


def _scan_int_text(text: String, name: String, mut values: List[Int], mut offsets: List[Int]) raises:
    """The integers of a constraint given as text, in order, into `values`:
    XGBoost's `"(1,0,-1)"` for monotone_constraints, and for
    interaction_constraints XGBoost's `"[[0, 1], [2, 3]]"` or LightGBM's
    `"[0,1],[2,3]"`. `offsets` takes the index in `values` at which each
    bracketed group starts (an outer bracket that only holds groups starts
    none of its own). Anything but digits, signs, spaces, commas, parentheses
    and square brackets is refused."""
    var bytes = text.as_bytes()
    var n = len(bytes)
    var k = 0
    var in_group = False
    while k < n:  # driver-loop: over the characters of one parameter string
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
                raise Error("mojolearn: " + name + " given as text must hold integers, got " + text)
            var v = 0
            while k < n and Int(bytes[k]) >= 48 and Int(bytes[k]) <= 57:  # driver-loop: over the digits of one integer
                v = v * 10 + (Int(bytes[k]) - 48)
                if v > 1000000000:
                    raise Error("mojolearn: " + name + " holds an integer that is too large")
                k += 1
            values.append(-v if negative else v)
        else:
            raise Error("mojolearn: " + name + " given as text must hold integers, got " + text)


def _constraint_feature(key: PythonObject, names: PythonObject, resolve: Bool, what: String,
                        context: PythonObject) raises -> Int:
    """A feature a constraint names, as its column index: an integer is the
    index; a string is a column name, looked up in `names` (the column names
    of the X being fitted, None when X has none). With `resolve` False (the
    constructor, which has no X) a name is only type-checked and stands as
    column 0: the constructor reads whether a constraint is set, not where."""
    var b = _b()
    var nk = trees_keys()
    if Bool(py=py_call(b.isinstance, key, b.str)):
        if not resolve:
            return 0
        if names is None:
            raise Error("mojolearn: " + what + " names feature " + _repr(key) + ", but X has no column names; "
                        + "fit a pandas DataFrame with string column names or give column indices")
        for i in range(len(names)):  # driver-loop: over X's column names (a constraint given by name)
            if Bool(py=names[i] == key):
                return i
        raise Error("mojolearn: " + what + " names feature " + _repr(key) + ", which is not a column of X")
    if _is_bool(key) or not Bool(py=py_call(b.isinstance, key, py_item(context, nk[].k_trees_integral_type))):
        raise Error("TypeError: " + what + " takes column indices or column names, got " + _repr(key))
    var index = Int(py=py_call_typed(b.int, key))
    if index < 0:
        raise Error("mojolearn: " + what + " column indices must be nonnegative, got " + _repr(key))
    return index


def _constraint_sign(value: PythonObject, context: PythonObject) raises -> Int:
    """A monotone constraint: 1 (the prediction never decreases in the
    feature), -1 (never increases) or 0 (free)."""
    var v = _parsed_real(value, context)
    if v == 1.0:
        return 1
    if v == -1.0:
        return -1
    if v == 0.0:
        return 0
    raise Error("mojolearn: monotone_constraints entries must be -1, 0 or 1, got " + _repr(value))


def gbdt_constraint_request(mono: PythonObject, inter: PythonObject, reg_alpha: Float64, max_delta_step: Float64,
                            monotone_penalty: Float64, names: PythonObject, resolve: Bool,
                            context: PythonObject) raises -> SplitConstraintsRequest:
    """The request of one estimator's constraint parameters.

    `mono`: None; a list or tuple of one sign per feature, by position;
    XGBoost's text form `"(1,0,-1)"`; or a dict from a column index or a
    column name to a sign. `inter`: None; a list of groups, each a list of
    column indices or column names; or the text form of such a list with
    column indices. Zero signs and empty groups are not sent. `names` and
    `resolve`: see `_constraint_feature`."""
    var b = _b()
    var r = SplitConstraintsRequest()
    r.reg_alpha = reg_alpha
    r.max_delta_step = max_delta_step
    r.monotone_penalty = monotone_penalty
    if mono is not None:
        if Bool(py=py_call(b.isinstance, mono, b.str)):
            var signs = List[Int]()
            var unused = List[Int]()
            _scan_int_text(String(py=mono), "monotone_constraints", signs, unused)
            r.monotone_length = len(signs)
            for i in range(len(signs)):  # driver-loop: over the signs of the text form
                if signs[i] < -1 or signs[i] > 1:
                    raise Error("mojolearn: monotone_constraints entries must be -1, 0 or 1, got "
                                + String(signs[i]))
                if signs[i] != 0:
                    r.monotone_features.append(i)
                    r.monotone_signs.append(signs[i])
        elif Bool(py=py_call(b.isinstance, mono, b.dict)):
            var keys = py_call(b.list, mono)
            for i in range(len(keys)):  # driver-loop: over the constrained features of the dict form
                var sign = _constraint_sign(py_item(mono, keys[i]), context)
                var feature = _constraint_feature(keys[i], names, resolve, "monotone_constraints", context)
                if sign != 0:
                    r.monotone_features.append(feature)
                    r.monotone_signs.append(sign)
        else:
            var listed = py_call(b.list, mono)
            r.monotone_length = len(listed)
            for i in range(len(listed)):  # driver-loop: over the signs given by position
                var sign = _constraint_sign(listed[i], context)
                if sign != 0:
                    r.monotone_features.append(i)
                    r.monotone_signs.append(sign)
    if inter is not None:
        if Bool(py=py_call(b.isinstance, inter, b.str)):
            var text_members = List[Int]()
            var starts = List[Int]()
            _scan_int_text(String(py=inter), "interaction_constraints", text_members, starts)
            for g in range(len(starts)):  # driver-loop: over the groups of the text form
                var first = starts[g]
                var last = starts[g + 1] if g + 1 < len(starts) else len(text_members)
                if last == first:
                    continue
                if len(r.group_offsets) == 0:
                    r.group_offsets.append(0)
                for m in range(first, last):  # driver-loop: over one group's features
                    if text_members[m] < 0:
                        raise Error("mojolearn: interaction_constraints column indices must be nonnegative")
                    r.group_features.append(text_members[m])
                r.group_offsets.append(len(r.group_features))
        else:
            var groups = py_call(b.list, inter)
            for g in range(len(groups)):  # driver-loop: over the interaction groups
                var group = groups[g]
                if Bool(py=py_call(b.isinstance, group, b.str)) or Bool(py=py_call(b.isinstance, group, b.dict)):
                    raise Error("TypeError: interaction_constraints takes a list of groups, each a list of "
                                + "column indices or column names, got the group " + _repr(group))
                var members = py_call(b.list, group)
                if len(members) == 0:
                    continue
                if len(r.group_offsets) == 0:
                    r.group_offsets.append(0)
                for m in range(len(members)):  # driver-loop: over one group's features
                    r.group_features.append(
                        _constraint_feature(members[m], names, resolve, "interaction_constraints", context))
                r.group_offsets.append(len(r.group_features))
    return r^


def _constraint_scalar(value: PythonObject, name: String, context: PythonObject) raises -> Float64:
    """`reg_alpha` or `monotone_penalty` as given to the constructor: None
    is 0 (the default of XGBoost's scikit-learn wrapper is None, its native
    default 0), otherwise a finite nonnegative real that a float32 holds
    (LightGBM: `lambda_l1 >= 0.0`, `monotone_penalty >= 0.0`)."""
    if value is None:
        return 0.0
    var parsed = _parsed_real(value, context)
    if not isfinite(parsed) or not (parsed >= 0.0 and parsed <= GBDT_F32_MAX):
        raise Error("mojolearn: " + name + " must be a finite nonnegative number or None, got " + _repr(value))
    return parsed


def _constraint_real(value: PythonObject, name: String, context: PythonObject) raises -> Float64:
    """`max_delta_step` as given to the constructor: None is 0, otherwise
    any finite real that a float32 holds. A value at or below 0 is accepted
    and means no limit (`_step_limit`), as LightGBM documents."""
    if value is None:
        return 0.0
    var parsed = _parsed_real(value, context)
    if not isfinite(parsed) or not (parsed >= -GBDT_F32_MAX and parsed <= GBDT_F32_MAX):
        raise Error("mojolearn: " + name + " must be a finite number or None, got " + _repr(value))
    return parsed


def _stored_scalar(value: PythonObject) raises -> Float64:
    """A stored `reg_alpha` / `max_delta_step` / `monotone_penalty` at fit
    (checked by the constructor; stored as given): None, the default, is 0."""
    if value is None:
        return 0.0
    return _float(value)


def gbdt_constraint_names_wanted(fields: PythonObject) raises -> Bool:
    """Whether this estimator's fit may name features by column name
    (monotone_constraints or interaction_constraints is set): the public fit
    then leaves X's column names in `_constraint_names` for the duration of
    the fit (bindings/trees_gbdt_adapter_lifecycle_door.mojo). Two reads of
    the instance dictionary with held keys, once per fit."""
    var nk = trees_keys()
    return (py_get(fields, nk[].k_monotone_constraints) is not None
            or py_get(fields, nk[].k_interaction_constraints) is not None)


# ---------------------------------------- None means "choose for me"
#
# `grow_policy` and `score_function` default to None and are stored as given
# (lane gbdt-constraints-5; `leaf_estimation_method` and
# `leaf_estimation_iterations` already were). With no split constraint None
# resolves to exactly what the constructor resolved before: SymmetricTree,
# and CatBoost's score for the policy. With one, None resolves to what the
# constrained learner needs: 'Depthwise' (XGBoost's own default policy) and,
# under monotone constraints, 'NewtonL2'. An explicit value is never
# changed; a conflicting one is refused by name (`_gbdt_check_constraints`).
# Resolved once per construction and once per fit, outside every loop.

#: no split constraint; one that needs the non-symmetric learner; one that
#: also holds a monotone sign (and so needs a Newton score)
comptime GBDT_CONSTRAINT_NONE = 0
comptime GBDT_CONSTRAINT_SHAPED = 1
comptime GBDT_CONSTRAINT_MONOTONE = 2


def _request_kind(request: SplitConstraintsRequest) -> Int:
    if len(request.monotone_features) > 0:
        return GBDT_CONSTRAINT_MONOTONE
    if request.active():
        return GBDT_CONSTRAINT_SHAPED
    return GBDT_CONSTRAINT_NONE


def _step_limit(max_delta_step: Float64) -> Float64:
    """`max_delta_step` as the learner takes it: 0 or any value below it is
    no limit (LightGBM documents "<= 0 means no constraint"; XGBoost's 0 is
    the same), sent as 0."""
    if max_delta_step > 0.0:
        return max_delta_step
    return 0.0


def gbdt_constraint_kind(fields: PythonObject, context: PythonObject) raises -> Int:
    """Which kind of split constraint the estimator's stored parameters
    set, for a reader that does not build the fit's request (the Ordered
    check). Four reads of the instance dictionary with held keys; the
    constraint objects are parsed only when one is set."""
    var nk = trees_keys()
    var mono = py_get(fields, nk[].k_monotone_constraints)
    var inter = py_get(fields, nk[].k_interaction_constraints)
    var reg_alpha = _stored_scalar(py_get(fields, nk[].k_reg_alpha))
    var max_delta_step = _step_limit(_stored_scalar(py_get(fields, nk[].k_max_delta_step)))
    if mono is None and inter is None and not (reg_alpha > 0.0) and not (max_delta_step > 0.0):
        return GBDT_CONSTRAINT_NONE
    var request = gbdt_constraint_request(mono, inter, reg_alpha, max_delta_step, 0.0, PythonObject(None), False,
                                          context)
    return _request_kind(request)


def _grow_resolved(grow: PythonObject, kind: Int) raises -> PythonObject:
    """The grow policy a fit runs: the given one, or for None 'Depthwise'
    with a split constraint and 'SymmetricTree' without."""
    if grow is not None:
        return grow
    if kind != GBDT_CONSTRAINT_NONE:
        return PythonObject("Depthwise")
    return PythonObject("SymmetricTree")


def _score_resolved(score: PythonObject, loss: PythonObject, grow: PythonObject, kind: Int) raises -> PythonObject:
    """The score function a fit runs: the given one, or for None 'NewtonL2'
    under monotone constraints (the value bounds are Newton steps), under
    Lossguide and for a LightGBM ranking loss, else 'Cosine' (CatBoost's
    defaults). `grow` is the resolved grow policy."""
    if score is not None:
        return score
    if (kind == GBDT_CONSTRAINT_MONOTONE or _eq(loss, "lambdarank") or _eq(loss, "rank_xendcg")
            or _eq(grow, "Lossguide")):
        return PythonObject("NewtonL2")
    return PythonObject("Cosine")


def gbdt_config(fields: PythonObject, model: PythonObject, texts: Bool, context: PythonObject) raises -> GbdtConfig:
    """UNPACK of the fit's settings (bindings/gbdt_config_run.mojo): every
    field and option-table value the former `_params`,
    `_resolved_learning_rate` and `_resolved_boosting_type` read, read once,
    in `_params`' order (the search-option check first). The parts that
    depend on the rows are resolved in RUN (`gbdt_fit_words`,
    `gbdt_fit_options`). `texts`: also take the Ordered checks' texts (the
    member's admit, once per member; the fit door builds them only for an
    Ordered fit, `_check_ordered_options`)."""
    var b = _b()
    var t = _tables(context)
    var nk = trees_keys()
    var c = GbdtConfig()
    # The split constraints (lanes gbdt-constraints-4 and -5): four reads of
    # the instance dictionary with held keys, once per fit, read first
    # because a stored None grow policy or score function resolves by them.
    # A fit that sets none of them parses nothing and sends the request it
    # sent before. One that does builds its request ONCE here: the names
    # are X's column names, left by the public fit for this call when the
    # estimator names features.
    var mono = py_get(fields, nk[].k_monotone_constraints)
    var inter = py_get(fields, nk[].k_interaction_constraints)
    var reg_alpha = _stored_scalar(py_get(fields, nk[].k_reg_alpha))
    var max_delta_step = _step_limit(_stored_scalar(py_get(fields, nk[].k_max_delta_step)))
    var constrained = mono is not None or inter is not None or reg_alpha > 0.0 or max_delta_step > 0.0
    var request = SplitConstraintsRequest()
    if constrained:
        request = gbdt_constraint_request(
            mono, inter, reg_alpha, max_delta_step, _stored_scalar(py_get(fields, nk[].k_monotone_penalty)),
            py_get(fields, nk[].k__constraint_names), True, context)
    var kind = _request_kind(request)
    var loss = _field(fields, model, nk[].k_loss, "loss")
    c.loss = String(py=loss)
    var grow = _grow_resolved(_field(fields, model, nk[].k_grow_policy, "grow_policy"), kind)
    var score = _score_resolved(_field(fields, model, nk[].k_score_function, "score_function"), loss, grow, kind)
    c.strength = _validate_search_options(grow, score, fields, model, context)
    c.grow_symmetric = _eq(grow, "SymmetricTree")
    var cw = _field(fields, model, nk[].k_class_weights, "class_weights")
    if cw is not None and _truthy(cw):
        var listed = py_call(b.list, cw)
        for k in range(len(listed)):  # small-loop(class weights): one per class, once per fit
            c.class_weights.append(Float64(py=listed[k]))
    var method = _field(fields, model, nk[].k_leaf_estimation_method, "leaf_estimation_method")
    c.method_code = -1 if method is None else Int(py=py_item(t, nk[].k_leaf_estimation_names)[method])
    var iters = _field(fields, model, nk[].k_leaf_estimation_iterations, "leaf_estimation_iterations")
    c.leaf_iters = -1 if iters is None else Int(py=py_call_typed(b.int, iters))
    # n_estimators None ("choose for me", stored as given since audit-api, like grow_policy): CatBoost's 1000
    # under the resolved SymmetricTree, else 100 -- what the constructor resolved before, once per fit
    var n_est = _field(fields, model, nk[].k_n_estimators, "n_estimators")
    if n_est is None:
        n_est = py_item(t, nk[].k_catboost_iterations) if c.grow_symmetric else py_item(t, nk[].k_legacy_iterations)
    c.n_estimators = Int(py=py_call_typed(b.int, n_est))
    var l2 = _field(fields, model, nk[].k_l2_leaf_reg, "l2_leaf_reg")
    # The learning rate (`_resolved_learning_rate`): fixed, or the automatic
    # table rows for both use_best_model answers (the rows decide which).
    var lr = _field(fields, model, nk[].k_learning_rate, "learning_rate")
    if lr is not None:
        c.rate = _float(lr)
    elif not c.grow_symmetric:
        c.rate = _float(py_item(t, nk[].k_legacy_learning_rate))
    elif l2 is not None or method is not None or iters is not None:
        c.rate = _float(py_item(t, nk[].k_catboost_learning_rate))
    else:
        c.rate_form = GBDT_RATE_AUTO
        c.catboost_rate = _float(py_item(t, nk[].k_catboost_learning_rate))
        if _eq(loss, "Logloss") or _eq(loss, "MultiClass") or _eq(loss, "RMSE"):
            var bfa_obj = _field(fields, model, nk[].k_boost_from_average, "boost_from_average")
            var bfa = _in(loss, py_item(t, nk[].k_boost_from_average_losses)) if bfa_obj is None else _truthy(bfa_obj)
            # The rows are the core's (gbdt/gbdt_auto_rate_table.mojo; lane PYW): the CPU rows under the
            # negative control, else the GPU rows, the same keys and values the option tables held.
            var cpu_rows = _sabotaged()
            for u in range(2):  # small-loop(use_best_model): the two table rows
                var row = gbdt_auto_rate_row(cpu_rows, String(py=loss), u == 1, bfa)
                if row.found:
                    c.auto_have[u] = True
                    c.auto_coef[4 * u] = row.a
                    c.auto_coef[4 * u + 1] = row.b
                    c.auto_coef[4 * u + 2] = row.c
                    c.auto_coef[4 * u + 3] = row.d
    var fraction = py_get(fields, nk[].k_feature_fraction, PythonObject(1.0))
    var gain = _field(fields, model, nk[].k_min_split_gain, "min_split_gain")
    var hessian = _field(fields, model, nk[].k_min_child_hessian, "min_child_hessian")
    if not Bool(py=fraction == PythonObject(1.0)):
        c.tail.append(GBDT_UNSET if gain is None else _float(gain))
        c.tail.append(GBDT_UNSET if hessian is None else _float(hessian))
        c.tail.append(_float(fraction))
    elif hessian is not None:
        c.tail.append(GBDT_UNSET if gain is None else _float(gain))
        c.tail.append(_float(hessian))
    elif gain is not None:
        c.tail.append(_float(gain))
    c.l2 = (0.0 if _eq(loss, "YetiRank") else 3.0) if l2 is None else _float(l2)
    c.border_count = Int(py=py_call_typed(b.int, _field(fields, model, nk[].k_border_count, "border_count")))
    c.max_depth = Int(py=py_call_typed(b.int, _field(fields, model, nk[].k_max_depth, "max_depth")))
    c.random_state = Int(py=py_call_typed(b.int, _field(fields, model, nk[].k_random_state, "random_state")))
    c.score_code = Int(py=py_item(t, nk[].k_score_function_names)[score])
    c.loss_alpha = _unset_or(_field(fields, model, nk[].k_loss_alpha, "loss_alpha"))
    c.loss_q = _unset_or(_field(fields, model, nk[].k_loss_q, "loss_q"))
    c.loss_delta = _unset_or(_field(fields, model, nk[].k_loss_delta, "loss_delta"))
    c.loss_variance_power = _unset_or(_field(fields, model, nk[].k_loss_variance_power, "loss_variance_power"))
    c.loss_border = _unset_or(_field(fields, model, nk[].k_loss_border, "loss_border"))
    c.bagging_temperature = _float(_field(fields, model, nk[].k_bagging_temperature, "bagging_temperature"))
    c.subsample = _unset_or(_field(fields, model, nk[].k_subsample, "subsample"))
    c.od_pvalue = _unset_or(_field(fields, model, nk[].k_od_pvalue, "od_pvalue"))
    c.od_wait = _int_unset(_field(fields, model, nk[].k_od_wait, "od_wait"))
    c.use_best = _tri_word(_field(fields, model, nk[].k_use_best_model, "use_best_model"))
    c.best_model_min_trees = Int(py=py_call_typed(b.int, _field(fields, model, nk[].k_best_model_min_trees, "best_model_min_trees")))
    c.pointwise = _truthy(_field(fields, model, nk[].k_use_pointwise_searcher, "use_pointwise_searcher"))
    c.border_build_max_samples = Int(py=py_call_typed(b.int, _field(fields, model, nk[].k_border_build_max_samples, "border_build_max_samples")))
    var permutation = _field(fields, model, nk[].k_permutation_count, "permutation_count")
    c.permutation_set = permutation is not None
    c.permutation_count = _int_unset(permutation)
    c.ctr_permutation_id = _int_unset(_field(fields, model, nk[].k_ctr_estimation_permutation_id, "ctr_estimation_permutation_id"))
    c.boost_from_average = _tri_word(_field(fields, model, nk[].k_boost_from_average, "boost_from_average"))
    c.grow_code = Int(py=py_item(t, nk[].k_grow_policy_codes)[grow])
    c.max_leaves = _int_unset(_field(fields, model, nk[].k_max_leaves, "max_leaves"))
    c.min_data_in_leaf = Int(py=py_call_typed(b.int, _field(fields, model, nk[].k_min_data_in_leaf, "min_data_in_leaf")))
    # The boosting type (`_resolved_boosting_type`) and the Plain-only checks.
    var multi_output = _in(loss, py_item(t, nk[].k_multi_output_losses))
    var multi_regression = _in(loss, py_item(t, nk[].k_multi_regression_losses))
    var cosine = _eq(score, "Cosine") or _eq(score, "NewtonCosine")
    var below_one = Bool(py=fraction < PythonObject(1.0))
    var explicit = _field(fields, model, nk[].k_boosting_type, "boosting_type")
    if explicit is not None:
        c.explicit = _str(explicit)
    c.plain_forced = (not c.grow_symmetric or multi_output or multi_regression or not cosine or c.pointwise
                      or below_one or _eq(loss, "QuerySoftMax") or _eq(loss, "lambdarank") or _eq(loss, "rank_xendcg"))
    c.ordered_max_rows = Int(py=py_item(t, nk[].k_ordered_max_rows))
    c.ordered_min_iterations = Int(py=py_item(t, nk[].k_ordered_min_iterations))
    c.fold_len = _float(py_get(fields, nk[].k_fold_len_multiplier, PythonObject(2.0)))
    var fold_block = py_get(fields, nk[].k_fold_permutation_block, PythonObject(None))
    c.fold_block_set = fold_block is not None
    if c.fold_block_set:
        c.fold_block = Int(py=py_call_typed(b.int, fold_block))
    c.has_cat = _truthy(_field(fields, model, nk[].k_cat_features, "cat_features"))
    # max_ctr_complexity, resolved once per fit for the device and the host
    # run alike (both read this config's slot 34). An explicit value is
    # taken as stored (the constructor refused what cannot be grown). Unset
    # (None) is CatBoost's default 4 (`cat_feature_options.cpp:231`) where
    # combinations can be grown: categorical columns, SymmetricTree, the
    # greedy searcher, feature_fraction 1. Elsewhere unset is 1 (no
    # combinations; nothing refused): no cat_features (the option has no
    # effect there, the fused per-tree fit runs), Depthwise / Lossguide,
    # use_pointwise_searcher, feature_fraction below 1.
    var complexity = py_get(fields, nk[].k_max_ctr_complexity, PythonObject(None))
    if complexity is not None:
        c.max_ctr_complexity = Int(py=py_call_typed(b.int, complexity))
    elif (c.has_cat and c.grow_symmetric and not c.pointwise and not below_one
          and not _in(loss, py_item(t, nk[].k_querywise_losses))):
        c.max_ctr_complexity = 4
    else:
        c.max_ctr_complexity = 1
    # The option strings.
    var bootstrap = _field(fields, model, nk[].k_bootstrap_type, "bootstrap_type")
    # bootstrap_type None (stored as given since audit-api): under the resolved SymmetricTree CatBoost's GPU
    # default (or 'No' for a LightGBM ranking loss), as the constructor resolved it before; else unset
    if bootstrap is None and c.grow_symmetric:
        bootstrap = (PythonObject("No") if _eq(loss, "lambdarank") or _eq(loss, "rank_xendcg")
                     else py_item(t, nk[].k_catboost_bootstrap))
    c.bootstrap = String("") if not _truthy(bootstrap) else String(py=bootstrap)
    var od = _field(fields, model, nk[].k_od_type, "od_type")
    c.od = String("") if not _truthy(od) else String(py=od)
    c.nan_mode = String(py=_field(fields, model, nk[].k_nan_mode, "nan_mode"))
    c.border = String(py=py_get(fields, nk[].k_feature_border_type, PythonObject("GreedyLogSum")))
    c.ordered_texts = texts
    c.ordered = GbdtOrderedFacts(
        c.grow_symmetric, multi_output, multi_regression, _in(loss, py_item(t, nk[].k_querywise_losses)), cosine,
        _eq(method, "Exact"), c.pointwise, below_one,
        _str(loss) if texts else String(""), _repr(loss) if texts else String(""),
        _str(score) if texts else String(""))
    # The split constraints' request (built at the top of this function): the
    # request string and the leaf settings the fit left unset
    # (`gbdt_apply_constraints`).
    if constrained:
        var newton = py_item(py_item(t, nk[].k_leaf_estimation_names), PythonObject("Newton"))
        gbdt_apply_constraints(c, request, Int(py=newton))
    var pos_weight = py_get(fields, nk[].k_scale_pos_weight)
    if pos_weight is not None:
        gbdt_apply_scale_pos_weight(c, _float(pos_weight))
    return c^


def _unset_or(value: PythonObject) raises -> Float64:
    """`_params`' `f`: the unset sentinel, else `float(value)`."""
    if value is None:
        return GBDT_UNSET
    return _float(value)


def _tri_word(value: PythonObject) raises -> Int:
    """`ensemble._tri`."""
    if value is None:
        return -1
    return 1 if _truthy(value) else 0


def _int_unset(value: PythonObject) raises -> Int:
    if value is None:
        return -1
    return Int(py=py_call_typed(_b().int, value))


def gbdt_check_option_tables(fields: PythonObject, model: PythonObject, context: PythonObject) raises:
    """The od_type and feature_border_type table checks of the fit, in its
    words (the fit door at its place in the fit's order; the member's admit)."""
    var t = _tables(context)
    var nk = trees_keys()
    var od = _field(fields, model, nk[].k_od_type, "od_type")
    if od is not None and not _in(od, py_item(t, nk[].k_od_types)):
        raise Error("mojolearn: od_type must be one of " + _repr(py_item(t, nk[].k_od_types)) + ", got " + _repr(od))
    var border = py_get(fields, nk[].k_feature_border_type, PythonObject("GreedyLogSum"))
    if not _in(border, py_item(t, nk[].k_border_types)):
        raise Error("mojolearn: feature_border_type must be one of " + _repr(py_item(t, nk[].k_border_types)) + ", got " + _repr(border))


# ---------------------------------------------------------- labels/codes


def _codes(addr: Int, n: Int, context: PythonObject) raises -> PythonObject:
    """The finite integer class codes of a float32 vector, as `(k, dense,
    top)`: the number of distinct values, whether they are exactly
    0..k-1, and the largest; None where a label is not a code
    (a value that is not a finite nonnegative integer)."""
    var classes = admitted_vector(n, "<f8", context)
    var codes = admitted_vector(n, "<i4", context)
    var k = 0
    try:
        # call-table: base helper (`_buffer._native`, sibling lane); left as a py_call
        k = Int(py=py_call_typed(trees_helper(context, "prepare_targets"), PythonObject(addr), PythonObject(0),
                                PythonObject(n), PythonObject(trees_address(classes)), PythonObject(trees_address(codes)),
                                PythonObject(0), PythonObject(0), PythonObject(0)))
        _ = codes  # keep the Python object alive through the native call above
        _ = classes  # keep the Python object alive through the native call above
    except error:
        if "NaN" in String(error):
            return PythonObject(None)
        raise error^
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=trees_address(classes))
    _ = classes  # keep the Python object alive through the native call above
    var lo = p[0]
    _ = classes  # keep the Python object alive through the native call above
    var hi = p[k - 1]
    _ = classes  # keep the Python object alive through the native call above
    if lo < 0 or not isfinite(hi):
        return PythonObject(None)
    # call-table: base helper (`_buffer._native`, sibling lane); left as a py_call
    var integral = Int(py=py_call_typed(trees_helper(context, "reduce_stat"), PythonObject(trees_address(classes)),
                                       PythonObject(1), PythonObject(k), PythonObject(4)))
    _ = classes  # keep the Python object alive through the native call above
    if integral == 0:
        return PythonObject(None)
    _ = classes  # keep the Python object alive through the native calls above
    # Sorted distinct nonnegative integers are 0..k-1 exactly when the
    # largest is k - 1.
    return Python.tuple(PythonObject(k), PythonObject(Int(hi) == k - 1), PythonObject(Int(hi)))


# ------------------------------------------------------------ groups/pairs


def _group_key(value: PythonObject, index: Int, context: PythonObject) raises -> PythonObject:
    """`ensemble._group_id_key`: the bytes CatBoost hashes for a group id."""
    # P1: exact types only. A str/bytes/int subclass or another Integral
    # could run its own encode/__int__/__index__ (Python code) here; such an
    # id is refused before any of its methods runs. NumPy's integer scalars
    # (C types of the numpy module) keep their native int conversion.
    var b = _b()
    var cls = py_type(value)
    if cls is b.bytes:
        return value
    if cls is b.str:
        return py_call(b.str.encode, value, "utf-8")
    var nk = trees_keys()
    var numpy_int = (cls is not b.bool and String(py_call(b.getattr, cls, "__module__", "")) == "numpy"
                     and Bool(py=py_call(b.isinstance, value, py_item(context, nk[].k_trees_integral_type))))
    if cls is b.int or numpy_int:
        return py_call(b.str.encode, py_call(b.str, py_call_typed(b.int, value)), "ascii")
    raise Error("mojolearn: group_id[" + String(index) + "] object (" + _repr(value) + ") is unsuitable "
                + "(should be string or integral type)")


def _listed(value: PythonObject, context: PythonObject) raises -> PythonObject:
    """`value.tolist()` for an exact ndarray or `array.array`, a list as
    is, else `list(value)`."""
    var b = _b()
    var cls = py_type(value)
    var nk = trees_keys()
    var ndarray = py_get(context, nk[].k_ndarray)
    if ndarray is not None and cls is ndarray:
        return py_call(ndarray.tolist, value)
    if cls is py_item(context, nk[].k_array_type):
        return py_call(py_item(context, nk[].k_array_type).tolist, value)
    if cls is b.list:
        return value
    if cls is b.tuple:
        return py_call(b.list, value)
    # P1: list() of any other object would run its own __iter__ (Python
    # code); it is refused before that.
    raise Error("TypeError: mojolearn: group_id, pairs and pairs_weight must be a list, tuple, array.array or NumPy array")


# Lane i3-move-data-loops (2026-11-09): the id word reads (`id_word_coded`,
# moved word for word), the run scan and the run-length store run in
# core/label_words_impl.mojo; an exact int list is unpacked by one
# array.array('q') construction (bindings/label_list_words.mojo). This file
# keeps the unpack, the refusal wording and the pack.


def _group_sizes_native(group_id: PythonObject, n_rows: Int, context: PythonObject) raises -> PythonObject:
    """`_group_sizes` of an integer ndarray or Array id vector read from its
    buffer in one native pass (lane perf-trees-owed, 2026-11-06: before, the
    ids were listed, then each one type-checked, formatted to its decimal
    bytes and looked up in a Python set). Two integer ids have equal keys
    exactly when their values are equal, so the runs and the refusal are the
    same. None when the ids are not such a vector (the general path below)."""
    var cls = py_type(group_id)
    var nk = trees_keys()
    var ndarray = py_get(context, nk[].k_ndarray)
    if not ((ndarray is not None and cls is ndarray) or cls is py_item(context, nk[].k_array_class)):
        return PythonObject(None)
    var view = PythonObject(None)
    var t = String("")
    try:
        view = classical_view(group_id, context, "group_id")
        t = admitted_dtype(view, context)
    except:
        return PythonObject(None)
    if Int(py=view.ndim) != 1 or not classical_c_order(view, context) or not gbdt_id_typestr_supported(t):
        return PythonObject(None)
    var n = Int(py=view.size)
    var view_address = Int(py=classical_address(view))
    gbdt_check_group_rows(n, n_rows)
    var words = id_words_coded(view_address, gbdt_id_code(t), n)
    _ = view  # keep the id buffer alive through the reads above
    return _group_runs(words, PythonObject(None), context)


def _group_runs(words: List[Int], labels: PythonObject, context: PythonObject) raises -> PythonObject:
    """The uint32 run lengths of consecutive equal group words, a repeated
    word (a split group) refused (`group_runs_scan`). `labels` is the exact
    list the words were coded from (its item names a refused group), or None
    for numeric ids."""
    var sizes = List[Int]()
    var split = group_runs_scan(words, sizes)
    if split >= 0:
        var name = String(words[split]) if labels is None else _repr(labels[split])
        raise Error("mojolearn: group Ids are not consecutive: the rows of group "
                    + name + " are split into more than one run (row " + String(split) + "); "
                    + "CatBoost requires every group's rows to be contiguous")
    var out = admitted_vector(len(sizes), "<u4", context)
    group_sizes_store_u32(sizes, trees_address(out))
    _ = out  # keep the Python object alive through the writes above
    return out


def _group_sizes_list(ids: PythonObject, n_rows: Int, context: PythonObject) raises -> PythonObject:
    """`_group_sizes` of an exact list or tuple of n_rows group ids that are
    all exact ints (within int64, unpacked by one array.array('q')) or all
    exact strs (coded by their UTF-8 bytes, p3_text_codes): equal ids have
    equal words, so the runs and refusals are those of the keyed object path.
    None for anything else (that path then decides)."""
    var b = _b()
    if (py_type(ids) is not b.list and py_type(ids) is not b.tuple) or len(ids) != n_rows or n_rows == 0:
        return PythonObject(None)
    var listed = ids if py_type(ids) is b.list else py_call(b.list, ids)
    var kind = labels_list_scalar_kind(listed)
    if kind == LABELS_LIST_INT:
        var store = label_list_store(listed, "q")
        if store is None:
            return PythonObject(None)  # an int outside int64: the keyed path keeps it
        var words = id_words_coded(label_store_address(store), 0, n_rows)
        _ = store  # keep the unpacked words alive through the reads above
        return _group_runs(words, listed, context)
    var text = p3_text_codes(listed, False)
    if text.status != P3_TEXT_OK:
        return PythonObject(None)
    return _group_runs(label_codes_i32_to_int(text.codes), listed, context)


def _group_sizes(group_id: PythonObject, n_rows: Int, context: PythonObject) raises -> PythonObject:
    """`ensemble._group_sizes`: the run lengths of consecutive equal ids, a
    repeated id refused (their `adjacent_find`)."""
    var fast = _group_sizes_native(group_id, n_rows, context)
    if fast is not None:
        return fast
    var b = _b()
    var ids = PythonObject(None)
    try:
        ids = _listed(group_id, context)
    except error:
        if String(error).startswith("TypeError"):
            raise Error("mojolearn: Invalid group_id type=" + _str(py_type(group_id)) + ": must be "
                        + "array like.")
        raise error^
    gbdt_check_group_rows(len(ids), n_rows)
    # Lane p2-labels-lists-arrays: exact int or str ids from C storage.
    var coded = _group_sizes_list(ids, n_rows, context)
    if coded is not None:
        return coded
    var sizes = List[Int]()
    var seen = py_call(b.set)
    # Optional, not a PythonObject read and reassigned in a loop (modular/modular#7546 pattern; runtime-fix-save-forest sweep).
    # Both are set at row 0 before any later row reads them.
    var last = Optional[PythonObject]()
    # Keyed once per run, as 0.8.55's `itertools.groupby` keyed it (lane
    # perf2-trees, 2026-11-06): an id that is the previous id's object, or an
    # exact int/str/bytes equal to a previous id of the same exact type, has
    # the previous id's key (`_group_key` is a function of the value for
    # these exact types) and was already admitted, so it extends the run
    # without the per-row isinstance checks, formatting and encoding. Any
    # other id is keyed and checked as before; same runs, same refusals.
    var last_value = Optional[PythonObject]()
    var int_t = b.int
    var str_t = b.str
    var bytes_t = b.bytes
    # The ids reaching this loop are label objects other than exact int /
    # str lists (bytes, mixed, subclasses): main's recorded object-path
    # debt (tools/hooks/compute_in_shells_baseline.txt), Python objects a
    # kernel file cannot read.
    for i in range(n_rows):  # cpu-route: group_id label objects (int/str/bytes) checked for contiguous runs [py-data-loop]
        var value = ids[i]
        if i > 0:
            var previous = last_value.value()
            var same = value is previous
            if not same:
                var t = py_type(value)
                same = (t is py_type(previous) and (t is int_t or t is str_t or t is bytes_t)
                        and Bool(py=value == previous))
            if same:
                sizes[len(sizes) - 1] += 1
                continue
        var key = _group_key(value, i, context)
        last_value = value
        if i > 0 and Bool(py=key == last.value()):
            sizes[len(sizes) - 1] += 1
            continue
        if py_contains(seen, key):
            raise Error("mojolearn: group Ids are not consecutive: the rows of group "
                        + _repr(value) + " are split into more than one run (row " + String(i) + "); "
                        + "CatBoost requires every group's rows to be contiguous")
        _ = py_call(seen.add, key)
        sizes.append(1)
        last = key
    var out = admitted_vector(len(sizes), "<u4", context)
    group_sizes_store_u32(sizes, trees_address(out))
    _ = out  # keep the Python object alive through the native writes above
    return out


struct _PairAdmit(Movable):
    """The builtins and connected number types the non-exact pair and weight
    admissions call, read ONCE per `_pairs_arrays` call (as the per-pair
    loop before lane loops-trees-ab hoisted them; perf audit 2-b: the helper
    split re-read `trees_builtins()`, `context[...]` and four builtin
    attributes per element on this branch)."""
    var isinstance_: PythonObject
    var integral_t: PythonObject
    var real_t: PythonObject
    var bool_t: PythonObject
    var int_t: PythonObject
    var float_t: PythonObject

    def __init__(out self, context: PythonObject) raises:
        var b = _b()
        self.isinstance_ = b.isinstance
        var nk = trees_keys()
        self.integral_t = py_item(context, nk[].k_trees_integral_type)
        self.real_t = py_item(context, nk[].k_trees_real_type)
        self.bool_t = b.bool
        self.int_t = b.int
        self.float_t = b.float


def _pair_end_checked(index: PythonObject, i: Int, j: Int, n_rows: Int, int_word: Int,
                      admit: _PairAdmit) raises -> Int:
    """One end of `pairs[i]`: an exact Python int is read with one
    PyLong_AsLongLong (it is Integral and not bool); any other object takes
    the `isinstance(numbers.Integral)` / not-bool admission and `int()` of
    `ensemble._pairs_arrays`, with its refusal text. Then the row range."""
    var v: Int
    if borrowed_type_word(index._obj_ptr) == int_word:
        v = read_int(index)
    else:
        if (not Bool(py=py_call(admit.isinstance_, index, admit.integral_t))
                or Bool(py=py_call(admit.isinstance_, index, admit.bool_t))):
            raise Error("mojolearn: Invalid pairs[" + String(i) + "][" + String(j) + "] = '" + _str(index) + "' value "
                        + "type=" + _str(py_type(index)) + ": must be an integer.")
        v = Int(py=py_call_typed(admit.int_t, index))
    _pair_end_range(v, i, j, n_rows)
    return v


def _pair_weight_checked(w: PythonObject, i: Int, float_word: Int, admit: _PairAdmit) raises -> Float32:
    """One `pairs_weight[i]`: an exact Python float is read with one
    PyFloat_AsDouble; any other object takes the `isinstance(numbers.Real)`
    admission and `float()`. Finite and nonnegative, else the refusal."""
    var ok: Bool
    var f = Float64(0.0)
    if borrowed_type_word(w._obj_ptr) == float_word:
        ok = True
        f = read_float(w)
    else:
        ok = Bool(py=py_call(admit.isinstance_, w, admit.real_t))
        if ok:
            f = Float64(py=py_call_typed(admit.float_t, w))
    if ok:
        ok = isfinite(f) and f >= 0
    if not ok:
        raise Error("mojolearn: pairs_weight[" + String(i) + "] must be a finite nonnegative number")
    return Float32(f)


def _pairs_arrays(pairs: PythonObject, pairs_weight: PythonObject, n_rows: Int,
                  context: PythonObject) raises -> PythonObject:
    """`ensemble._pairs_arrays`: (uint32 winner/loser pairs, float32 pair
    weights) with its refusals, in the same order.

    Lane loops-trees-ab (2026-11-11): an exact ndarray of integer pairs
    (shape (m, 2)) and an exact ndarray of real weights are read through ONE
    buffer view each (bindings/boundary_read.mojo `exact_ndarray_view`), not
    `tolist()` plus an `isinstance` and an `int()`/`float()` call per value.
    A Python list is read by exact-type slot reads (one C-API read per end,
    no Python-level call); only a non-exact element takes the old
    admission. Any other ndarray (bool, float or object pairs, other
    shapes) keeps the `tolist()` route, so its refusal is unchanged."""
    var nk = trees_keys()
    var ndarray = py_get(context, nk[].k_ndarray)
    var pair_view = exact_ndarray_view(pairs, ndarray)
    var fast_pairs = False
    if pair_view:
        ref view = pair_view.value()
        fast_pairs = view.ndim == 2 and view.shape[1] == 2 and view_kind_fits_i64(view.layout, view.kind)
    var m: Int
    var rows = PythonObject(None)
    if fast_pairs:
        m = pair_view.value().shape[0]
    else:
        pair_view = None  # release the export: the tolist() route reads it as Python values
        rows = _listed(pairs, context)
        m = len(rows)
    if m == 0:
        raise Error("mojolearn: pairs is empty")
    var flat = admitted_vector(2 * m, "<u4", context)
    var fp = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=trees_address(flat))
    if fast_pairs:
        var ends = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=pair_view.value().as_i64_c())
        for i in range(m):  # boundary-read: native int64 words of the one pairs view (no CPython call)
            var w0 = Int(ends[2 * i])
            _pair_end_range(w0, i, 0, n_rows)
            var w1 = Int(ends[2 * i + 1])
            _pair_end_range(w1, i, 1, n_rows)
            if w0 == w1:
                raise Error("mojolearn: pairs[" + String(i) + "] pairs row " + String(w0) + " with itself")
            fp[2 * i] = UInt32(w0)
            fp[2 * i + 1] = UInt32(w1)
        pair_view.value().release()
    else:
        var int_word = borrowed_type_word(PythonObject(1)._obj_ptr)
        var admit = _PairAdmit(context)
        for i in range(m):  # boundary-read: one exact-type slot read per pair end of a user list (no buffer to view)
            var pair = rows[i]
            if len(pair) != 2:
                raise Error("mojolearn: Length of pairs[" + String(i) + "] isn't equal to 2.")
            var w0 = _pair_end_checked(pair[0], i, 0, n_rows, int_word, admit)
            var w1 = _pair_end_checked(pair[1], i, 1, n_rows, int_word, admit)
            if w0 == w1:
                raise Error("mojolearn: pairs[" + String(i) + "] pairs row " + String(w0) + " with itself")
            fp[2 * i] = UInt32(w0)
            fp[2 * i + 1] = UInt32(w1)
    _ = pair_view^
    _ = flat  # keep the Python object alive through the native writes above
    var weights = admitted_vector(m, "<f4", context)
    var wp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=trees_address(weights))
    if pairs_weight is None:
        for i in range(m):  # boundary-read: native fill of the weight Array (no CPython call)
            wp[i] = 1.0
        _ = weights  # keep the Python object alive through the native writes above
        return Python.tuple(flat, weights)
    var weight_view = exact_ndarray_view(pairs_weight, ndarray)
    var fast_weights = False
    if weight_view:
        ref view = weight_view.value()
        fast_weights = view.ndim == 1 and view_kind_real(view.layout, view.kind)
    if fast_weights:
        var count = weight_view.value().shape[0]
        if count != m:
            raise Error("mojolearn: len(pairs_weight) = " + String(count) + " is not equal to "
                        + "len(pairs) = " + String(m) + " ")
        var values = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=weight_view.value().as_f64_c())
        for i in range(m):  # boundary-read: native float64 words of the one weight view (no CPython call)
            var f = values[i]
            if not (isfinite(f) and f >= 0):
                raise Error("mojolearn: pairs_weight[" + String(i) + "] must be a finite nonnegative number")
            wp[i] = Float32(f)
        weight_view.value().release()
    else:
        weight_view = None
        var listed = _listed(pairs_weight, context)
        if len(listed) != m:
            raise Error("mojolearn: len(pairs_weight) = " + String(len(listed)) + " is not equal to "
                        + "len(pairs) = " + String(m) + " ")
        var float_word = borrowed_type_word(PythonObject(1.5)._obj_ptr)
        var admit = _PairAdmit(context)
        for i in range(m):  # boundary-read: one exact-type slot read per weight of a user list (no buffer to view)
            wp[i] = _pair_weight_checked(listed[i], i, float_word, admit)
    _ = weight_view^
    _ = weights  # keep the Python object alive through the native writes above
    return Python.tuple(flat, weights)


# ----------------------------------------------------------------- inputs


def _flags(fields: PythonObject, model: PythonObject, n_features: Int, context: PythonObject) raises -> PythonObject:
    """`GradientBoosting._flags`: one packed word per feature (bit 0
    categorical, bit 1 one-hot), or None."""
    var b = _b()
    var nk = trees_keys()
    var cat = _field(fields, model, nk[].k_cat_features, "cat_features")
    var hot = _field(fields, model, nk[].k_one_hot_features, "one_hot_features")
    if not _truthy(cat) and not _truthy(hot):
        return PythonObject(None)
    var out = admitted_vector(n_features, "<u4", context)
    var p = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=trees_address(out))
    _ = out  # keep the Python object alive through the native call above
    var lists = Python.tuple(cat, hot)
    var names: List[String] = ["cat_features", "one_hot_features"]
    for which in range(2):  # driver-loop: over fixed call structure, small-loop(lists): the two feature-list arguments
        var values = lists[which]
        if not _truthy(values):
            continue
        var listed = py_call(b.list, values)
        for k in range(len(listed)):  # driver-loop: over the feature-list argument indices
            var i = listed[k]
            if not (Bool(py=PythonObject(0) <= i) and Bool(py=i < PythonObject(n_features))):
                raise Error("mojolearn: " + names[which] + " index " + _str(i) + " out of range for "
                            + String(n_features) + " features")
            var at = Int(py=py_call_typed(b.int, i))
            p[at] = p[at] | UInt32(1 if which == 0 else 2)
            _ = out  # keep the Python object alive through the native call above
    return out


def _eval_set(eval_set: PythonObject, fields: PythonObject, model: PythonObject, n_features: Int,
              cat_columns: List[Int], category_map: PythonObject,
              context: PythonObject) raises -> PythonObject:
    """`GradientBoosting._eval_arrays`: (X_eval column-major, y_eval, rows)
    as (keep_x, x_addr, keep_y, y_addr, rows, held-out group sizes), or None. With a category map
    (a fit with `cat_features`), the held-out categorical columns are
    admitted like the fit's and encoded through the fit's map; a value the
    fit did not see takes the unseen code."""
    var b = _b()
    if eval_set is None:
        return PythonObject(None)
    var items = eval_set
    if py_type(eval_set) is b.list:
        if len(eval_set) != 1:
            raise Error("mojolearn: eval_set takes ONE (X, y) pair or grouped (X, y, group_id) tuple; received " + String(len(eval_set)))
        items = eval_set[0]
    if py_type(items) is not b.tuple and py_type(items) is not b.list:
        raise Error("mojolearn: eval_set must be a tuple of held-out arrays or a list containing one tuple")
    var nk = trees_keys()
    var loss = _field(fields, model, nk[].k_loss, "loss")
    var grouped = (_eq(loss, "QueryRMSE") or _eq(loss, "PairLogit") or _eq(loss, "YetiRank")
                   or _eq(loss, "lambdarank") or _eq(loss, "rank_xendcg"))
    if grouped and len(items) != 3:
        raise Error("mojolearn: grouped validation needs eval_set=(X_eval, y_eval, eval_group_id)")
    if not grouped and len(items) != 2:
        raise Error("mojolearn: eval_set must be (X_eval, y_eval)")
    var xe: AdmittedX
    var eval_keys = List[UInt64]()
    if category_map is None:
        xe = admit_f32(items[0], 2, "eval_set X", context, order="F", finite=False)
    else:
        xe = gbdt_category_admit(items[0], "eval_set X", cat_columns, eval_keys, context)
    if xe.cols != n_features:
        raise Error("mojolearn: eval_set X has " + String(xe.cols) + " features "
                    + "for a fit on " + String(n_features))
    if xe.rows == 0:
        raise Error("mojolearn: eval_set X has no rows")
    if category_map is not None:
        gbdt_category_apply(xe, eval_keys, category_map, n_features, context)
    var ye = admit_f32(items[1], 1, "eval_set y", context, finite=False)
    if ye.rows != xe.rows:
        raise Error("mojolearn: eval_set y has " + String(ye.rows) + " values for "
                    + String(xe.rows) + " rows")
    if not trees_finite_f32(ye.address, ye.rows):
        var multi = _in(loss, py_item(_tables(context), nk[].k_multi_output_losses))
        raise Error("mojolearn: " + ("eval_set y (the eval_set labels)" if multi else "eval_set y")
                    + " must be finite (no NaN or infinity)")
    _ = ye  # keep the Python object alive through the native calls above
    var eval_groups = PythonObject(None)
    if grouped:
        if items[2] is None:
            raise Error("mojolearn: eval_group_id must name the query of each held-out row")
        eval_groups = _group_sizes(items[2], xe.rows, context)
    var _keep_ret_xe = Python.tuple(xe.array, PythonObject(xe.address), ye.array, PythonObject(ye.address), PythonObject(xe.rows), eval_groups)
    _ = ye  # keep the Python object alive through the native call above
    _ = xe  # keep the Python object alive through the native call above
    _ = xe  # keep the Python object alive through the native call above
    return _keep_ret_xe^


def _has_nan(x: AdmittedXView, context: PythonObject) raises -> Bool:
    """Whether a float32 X holds a NaN (an infinity is not one): the label
    encoder refuses a NaN by name and accepts an infinity. Reached only when
    the finite scan already failed."""
    var n = x.rows * x.cols
    var classes = admitted_vector(n, "<f8", context)
    var codes = admitted_vector(n, "<i4", context)
    try:
        # call-table: base helper (`_buffer._native`, sibling lane); left as a py_call
        _ = py_call_typed(trees_helper(context, "prepare_targets"), PythonObject(x.address), PythonObject(0), PythonObject(n),
                          PythonObject(trees_address(classes)), PythonObject(trees_address(codes)),
                          PythonObject(0), PythonObject(0), PythonObject(0))
        _ = codes  # keep the Python object alive through the native call above
        _ = classes  # keep the Python object alive through the native call above
    except error:
        if "NaN" in String(error):
            return True
        raise error^
    return False


def _f64_array(values: PythonObject, context: PythonObject) raises -> PythonObject:
    """`Array.from_list(values, "<f8")` of a binding's list of floats."""
    var nk = trees_keys()
    var store = py_call(py_item(context, nk[].k_array_type), "d", values)
    return classical_wrap_array(store, Python.tuple(len(store)), "<f8", "C", context)


def _f64_curve(values: List[Float64], context: PythonObject) raises -> PythonObject:
    """`_f64_array` of a native curve (PACK): one array, one copy."""
    if len(values) == 0:
        return _f64_array(Python.list(), context)
    var out = admitted_vector(len(values), "<f8", context)
    unsafe_memcpy(dest=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=trees_address(out)),
                  src=values.unsafe_ptr(), count=len(values))
    return out


# -------------------------------------------------------------------- fit


struct GbdtFitCall(Movable):
    """One fit as UNPACK leaves it. RUN reads `entry`, `row_major` and
    `args` only (plain words: gbdt/fit_request.mojo); PACK reads the counts.
    The admitted arrays and the holders of every address in `args` stay
    alive here until PACK returns.

    Fields:
        entry: the native entry of the gbdt image of the estimator's run
            context (resolved from the table the context names).
        row_major: X is C-order, so the image's row-major fit runs.
        args: the fit request (six addresses, the parameter views, the
            option strings).
        n_features, n_eval_rows: the fitted width and the held-out rows.
        classes: how `n_classes_` follows the model dimension (the
            `GBDT_CLASSES_*` words below).
        x, y, weights: the admitted arrays `args` addresses.
        pins: the other holders `args` addresses (cat flags, the eval set,
            group sizes, pairs), as one tuple.
        table: the gbdt table of the estimator's mode (the held member
            state's key, wave 4f).
    """
    var entry: EntryRef
    var row_major: Bool
    var args: GbdtFitArgs
    var n_features: Int
    var n_eval_rows: Int
    var classes: Int
    var x: AdmittedX
    var y: AdmittedX
    var weights: Optional[AdmittedX]
    var pins: PythonObject
    var table: PythonObject

    def __init__(out self, entry: EntryRef, row_major: Bool, var args: GbdtFitArgs, n_features: Int,
                 n_eval_rows: Int, classes: Int, var x: AdmittedX, var y: AdmittedX,
                 var weights: Optional[AdmittedX], pins: PythonObject, table: PythonObject):
        self.table = table
        self.entry = entry
        self.row_major = row_major
        self.args = args^
        self.n_features = n_features
        self.n_eval_rows = n_eval_rows
        self.classes = classes
        self.x = x^
        self.y = y^
        self.weights = weights^
        self.pins = pins


# `n_classes_` of a fitted model: None, the model dimension plus one
# (MultiClass) or the model dimension (MultiClassOneVsAll).
comptime GBDT_CLASSES_NONE = 0
comptime GBDT_CLASSES_DIM_PLUS_ONE = 1
comptime GBDT_CLASSES_DIM = 2
# The words of the member's fit request (gbdt/gbdt_member.mojo GB_FLAG_FIT_REQUEST).
comptime GBDT_FIT_REQUEST_WORDS = 14


def gbdt_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`GradientBoosting.fit(X, y, sample_weight, eval_set, group_id,
    subgroup_id, pairs, pairs_weight)`: UNPACK (every check, in the order
    and words of the former single body, into one typed request), RUN (the
    Gbdt member, wave 4f: the fit, the model dimension and the importances in
    the gbdt image of the estimator's run context, the request's plain words
    unchanged; `gbdt_fit_member`), PACK (the fitted attributes from the held
    state, which the public predicts then read with no import)."""
    var call = gbdt_fit_unpack(model, args, context)
    gbdt_fit_member(model, call, context)
    return model


def gbdt_fit_member(model: PythonObject, call: GbdtFitCall, context: PythonObject) raises:
    """RUN and PACK of a GradientBoosting fit (or an adapter's learner fit) on the Gbdt member (wave 4f): NEW
    (the public plan: bindings/trees_public_gbdt_door.mojo `gbdt_public_plan`), FIT with GB_FLAG_FIT_REQUEST
    (the member runs the door's former `gbdt_fit_run` + `gbdt_fit_importances` on this request's words:
    `xg_fit`, the model dimension, `xg_importances`; gbdt/gbdt_member.mojo `_fit_request`), then PACK
    (`gbdt_fit_pack`, from the state's blocks) and the state handed to the model's held owner (keyed by the
    new `model_` str and the fitted map), so the next predict is a hit. Per fit, against the door: one member
    NEW and FIT call, the request's words copied once into the member (tens of words), the scalar and curve
    blocks read back (the door read its outcome); the model text is copied once into Python, as before."""
    var fields = py_fields(model)
    var nk = trees_keys()
    var plan = gbdt_public_plan(model, fields, call.entry)
    var mcall = member_new(plan)
    var state = mcall.state
    var addrs = xg_fit_addresses(call.args)
    var words = List[Int64](length=GBDT_FIT_REQUEST_WORDS, fill=0)
    words[0] = 1 if call.row_major else 0
    words[1] = Int64(Int(call.args.ints.unsafe_ptr()))
    words[2] = Int64(len(call.args.ints))
    words[3] = Int64(Int(call.args.floats.unsafe_ptr()))
    words[4] = Int64(len(call.args.floats))
    words[5] = Int64(len(addrs))
    words[6] = Int64(Int(addrs.unsafe_ptr()))
    words[7] = Int64(call.n_eval_rows)
    words[8] = 1 if _eq(py_item(fields, nk[].k_boosting_type_), "Ordered") else 0
    var category_map = call.pins[4]
    if category_map is not None:
        words[9] = Int64(trees_address(category_map))
        words[10] = Int64(Int(py=category_map.size))
    mcall.x = MemberMatrix(call.x.address, call.x.rows, call.n_features, MEMBER_F32)
    if call.weights:
        mcall.weights = MemberMatrix(call.args.weights, call.x.rows, 1, MEMBER_F32)
    mcall.dst = MemberMatrix(Int(words.unsafe_ptr()), 1, GBDT_FIT_REQUEST_WORDS, MEMBER_I64)
    mcall.value = Float64(py=py_item(fields, nk[].k_learning_rate_))
    mcall.flags = GB_FLAG_FIT_REQUEST
    try:
        with GILReleased(Python()):  # the door released the GIL around its fit; the member is GIL-free
            _ = member_call(plan.member, MEMBER_OP_FIT, mcall)
    except error:
        member_free(plan, mcall)
        raise error^
    _ = len(addrs)  # the request's address words, read by the fit above (`call` keeps the request alive)
    var text: PythonObject
    var pins: PythonObject
    try:
        text = gbdt_fit_pack(model, call, plan, state, words, context)
        pins = gbdt_public_route(plan, text, category_map, call.table)
    except error:
        member_free(plan, mcall)
        raise error^
    _ = gbdt_public_keep(model, plan, state, text, category_map, pins, call.table)


def gbdt_fit_unpack(model: PythonObject, args: PythonObject, context: PythonObject) raises -> GbdtFitCall:
    """UNPACK of `GradientBoosting.fit`: the inputs admitted, every refusal
    in the fit's order and wording, the resolved settings stored
    (`learning_rate_`, `boosting_type_`), the parameter and option lists
    read once into the request's plain views."""
    var b = _b()
    var t = _tables(context)
    var fields = py_fields(model)
    var X = args[0]
    var y = args[1]
    var sample_weight = args[2]
    var eval_set = args[3]
    var group_id = args[4]
    var subgroup_id = args[5]
    var pairs = args[6]
    var pairs_weight = args[7]
    # A refit drops the previous model's device copy here, not at the next
    # call: the held Gbdt member state (providers/python/member_gbdt_public_door.mojo,
    # wave 4f) is released with its resident model.
    member_held_drop(model)
    var table = gbdt_table(fields, context)
    var nk = trees_keys()
    var cat = _field(fields, model, nk[].k_cat_features, "cat_features")
    var hot = _field(fields, model, nk[].k_one_hot_features, "one_hot_features")
    var loss = _field(fields, model, nk[].k_loss, "loss")
    if _eq(loss, "QuerySoftMax"):
        check_query_softmax_inputs(_truthy(cat) or _truthy(hot), eval_set is not None)
    var gkey = gbdt_entry_of(table)
    var row_major_ok = False
    try:
        row_major_ok = xg_row_major(gkey)
    except:
        row_major_ok = False
    var x: AdmittedX
    # lane cat-ctr: the cat_features columns may hold any values (numbers
    # that are not dense codes, text, None); they are admitted here and
    # encoded to dense codes below, once `_flags` has checked the indices.
    var cat_columns = List[Int]()
    var cat_keys = List[UInt64]()
    if not _truthy(cat) and not _truthy(hot) and row_major_ok:
        x = trees_forest_x(X, "X", context)
    elif _truthy(cat):
        cat_columns = gbdt_category_columns(cat)
        x = gbdt_category_admit(X, "X", cat_columns, cat_keys, context)
    else:
        # 0.8.66 regression C3 (gbdt-rank-pairlogit fit 1.24x): this fit
        # reads only x's address during the call and drops x at its end, so
        # a converted (transposed) X goes into an uninitialized store.
        x = admit_f32(X, 2, "X", context, order="F", finite=False)
    var n_rows = x.rows
    var n_features = x.cols
    if n_rows == 0 or n_features == 0:
        raise Error("mojolearn: fit requires at least one row and one feature")
    var target_dim = 1
    var ya: AdmittedX
    if _in(loss, py_item(t, nk[].k_multi_regression_losses)):
        ya = admit_f32(y, 2, "y", context, order="F", finite=False)
        target_dim = ya.cols
        if target_dim < 2:
            raise Error("mojolearn: " + _str(loss) + " needs y of shape (n_samples, "
                        + "n_targets) with n_targets >= 2, got " + String(target_dim) + " "
                        + "(CatBoost: \"Only one class found, can't learn "
                        + "multiclass objective\", multiclass_targets.h:167)")
        if eval_set is not None:
            raise Error("NotImplementedError: mojolearn: loss=" + _repr(loss) + " with eval_set is not "
                        + "carried: the held-out arm's target is one value per row")
        if group_id is not None or pairs is not None:
            raise Error("mojolearn: loss=" + _repr(loss) + " does not read group_id "
                        + "or pairs")
        if _field(fields, model, nk[].k_class_weights, "class_weights") is not None:
            raise Error("mojolearn: class_weights do not apply to loss=" + _repr(loss))
        if _truthy(cat) or _truthy(hot):
            raise Error("NotImplementedError: mojolearn: loss=" + _repr(loss) + " with cat_features or "
                        + "one_hot_features is not carried: the CTR target "
                        + "binarization reads one target per row")
        if _truthy(_field(fields, model, nk[].k_boost_from_average, "boost_from_average")):
            raise Error("NotImplementedError: mojolearn: boost_from_average=True with loss="
                        + _repr(loss) + " is not carried: its StartingPoint is "
                        + "per-dimension (optimal_const_for_loss.h:230-239) and "
                        + "this model's bias is one value (DEVIATION 5951)")
    else:
        ya = admit_f32(y, 1, "y", context, finite=False)
    if ya.rows != n_rows:
        raise Error("mojolearn: y has " + String(ya.rows) + " values for " + String(n_rows) + " rows")
    var multi_output = _in(loss, py_item(t, nk[].k_multi_output_losses))
    if not trees_finite_f32(ya.address, ya.rows * ya.cols):
        # scikit-learn's wording, as the former fit and the other families
        # raise it (bindings/classical_validate.mojo).
        raise Error("Input y contains NaN or infinity" + (" (the class labels)" if multi_output else "")
                    + " (GradientBoosting).")
    if _eq(_field(fields, model, nk[].k_nan_mode, "nan_mode"), "Forbidden") and not trees_finite_f32(x.address, n_rows * n_features):
        if _has_nan(x.view(), context):
            raise Error("mojolearn: nan_mode='Forbidden' but X contains NaN. "
                        + "CatBoost refuses this pair; this implementation would otherwise "
                        + "bin the NaNs silently with no NaN bin. Use "
                        + "nan_mode='Min' or 'Max', or clean the column.")
    var n_classes = 0
    if multi_output:
        var found = _codes(ya.address, n_rows, context)
        if found is None:
            raise Error("mojolearn: " + _str(loss) + " labels must be finite "
                        + "nonnegative integer class codes")
        n_classes = Int(py=found[0])
        if n_classes < 2:
            raise Error("mojolearn: " + _str(loss) + " needs at least two classes")
        if not Bool(py=found[1]):
            raise Error("mojolearn: " + _str(loss) + " labels must be dense class "
                        + "codes 0..k-1; encode labels before fitting")
        var cw = _field(fields, model, nk[].k_class_weights, "class_weights")
        if cw is not None and len(cw) != n_classes:
            raise Error("mojolearn: class_weights needs " + String(n_classes) + " entries "
                        + "for " + _str(loss))
    var flags = _flags(fields, model, n_features, context)
    var n_flags = 0 if flags is None else n_features
    var flags_holder = flags if flags is not None else admitted_vector(1, "<u4", context)
    # The category map of this fit (None with no cat_features): the dense
    # codes replace the categorical columns of the block the fit reads. The
    # caller's own array is never written (a borrowed X is copied once).
    var category_map = PythonObject(None)
    if len(cat_columns) != 0:
        category_map = gbdt_category_fit(x, cat_columns, cat_keys, context)
    var w_addr = x.address
    var n_weights = 0
    var weights: Optional[AdmittedX] = None
    if sample_weight is not None:
        weights = admit_weight_words(sample_weight, n_rows, context)
        w_addr = weights.value().address
        n_weights = n_rows
    var held = _eval_set(eval_set, fields, model, n_features, cat_columns, category_map, context)
    var n_eval_rows = 0 if held is None else Int(py=held[4])
    if n_eval_rows and multi_output:
        var found = _codes(Int(py=held[3]), n_eval_rows, context)
        if found is None or Int(py=found[2]) >= n_classes:
            raise Error("mojolearn: eval_set labels must be integer class codes "
                        + "within the training class range")
    var eval_constant = False
    if n_eval_rows:
        # call-table: base helper (`_buffer._native`, sibling lane); left as a py_call
        var helper = trees_helper(context, "reduce_stat")
        var lo = py_call_typed(helper, held[3], PythonObject(0), PythonObject(n_eval_rows), PythonObject(0))
        var hi = py_call_typed(helper, held[3], PythonObject(0), PythonObject(n_eval_rows), PythonObject(1))
        eval_constant = Bool(py=lo == hi)
    # The settings read once into the typed config (bindings/gbdt_config_run.mojo),
    # the request slots resolved from the rows there (RUN): the same words the
    # Gbdt member builds (gbdt/gbdt_member.mojo).
    var config = gbdt_config(fields, model, False, context)
    var words = gbdt_fit_words(config, n_rows, n_features, n_flags, n_weights, n_eval_rows, eval_constant)
    py_setitem(fields, nk[].k_learning_rate_, PythonObject(words.rate))
    if target_dim != 1:
        gbdt_pad_tail(words)
        gbdt_push_int(words, target_dim)
    if subgroup_id is not None:
        raise Error("NotImplementedError: mojolearn: subgroup_id is read by no loss this implementation "
                    + "trains; the ranking losses that read CatBoost's subgroup ids "
                    + "are not implemented")
    if pairs_weight is not None and pairs is None:
        raise Error("mojolearn: pairs_weight needs pairs")
    if pairs is not None:
        if not _eq(loss, "PairLogit"):
            raise Error("NotImplementedError: mojolearn: pairs are read by loss='PairLogit' only; "
                        + "loss=" + _repr(loss) + " does not use them")
        if group_id is None:
            raise Error("NotImplementedError: mojolearn: pairs without group_id are not implemented: "
                        + "the CatBoost reference then regroups and reorders the "
                        + "whole pool by the pairs' connected components; pass "
                        + "group_id")
    var group_holder = PythonObject(None)
    var pair_holders = PythonObject(None)
    if group_id is not None:
        group_holder = _group_sizes(group_id, n_rows, context)
        gbdt_pad_tail(words)
        gbdt_push_int(words, trees_address(group_holder))
        gbdt_push_int(words, Int(py=group_holder.size))
        if _eq(loss, "PairLogit"):
            if pairs is None:
                gbdt_push_int(words, trees_address(group_holder))
                gbdt_push_int(words, -1)
                gbdt_push_int(words, trees_address(group_holder))
            else:
                pair_holders = _pairs_arrays(pairs, pairs_weight, n_rows, context)
                gbdt_push_int(words, trees_address(pair_holders[0]))
                gbdt_push_int(words, Int(py=pair_holders[1].size))
                gbdt_push_int(words, trees_address(pair_holders[1]))
        # (group_holder and pair_holders stay alive in `pins` until PACK.)
    var eval_at = args[8] if len(args) > 8 else PythonObject(None)
    if eval_at is not None:
        if held is None or not (_eq(loss, "lambdarank") or _eq(loss, "rank_xendcg")):
            raise Error("eval_at requires a held-out lambdarank or rank_xendcg pool")
        if py_type(eval_at) is not b.int:
            raise Error("eval_at must be a positive 32-bit integer")
        check_eval_at(Int(py=eval_at))
    if held is not None and held[5] is not None:
        if group_holder is None:
            raise Error("mojolearn: a grouped eval_set needs training group_id")
        var eg = held[5]
        if eval_at is not None:
            gbdt_push_int(words, Int(py=eval_at))
        gbdt_push_int(words, trees_address(eg))
        gbdt_push_int(words, Int(py=eg.size))
    gbdt_check_option_tables(fields, model, context)
    var options = gbdt_fit_options(config, n_rows)
    _check_ordered_options(options.boosting, fields, model, context)
    py_setitem(fields, nk[].k_boosting_type_, PythonObject(options.boosting))
    var ex_addr = x.address if held is None else Int(py=held[1])
    var ey_addr = ya.address if held is None else Int(py=held[3])
    # The word lists move into the request by swap: moving the fields would leave
    # `words` and `options` partly destroyed.
    var fit_ints = List[Int]()
    swap(fit_ints, words.ints)
    var fit_floats = List[Float64]()
    swap(fit_floats, words.floats)
    var fit_bad = List[UInt8]()
    swap(fit_bad, words.bad)
    var fit_strs = List[String]()
    swap(fit_strs, options.strs)
    var fit_args = GbdtFitArgs(x.address, ya.address, w_addr, trees_address(flags_holder), ex_addr, ey_addr,
                               fit_ints^, fit_floats^, fit_bad^, fit_strs^)
    var classes = GBDT_CLASSES_NONE
    if _eq(loss, "MultiClass"):
        classes = GBDT_CLASSES_DIM_PLUS_ONE
    elif _eq(loss, "MultiClassOneVsAll"):
        classes = GBDT_CLASSES_DIM
    # One row or one column has the same bytes in either order, and admit_f32 marks it c_order even when this door
    # asked for Fortran order (admitted_input_unpack.mojo: `rows == 1 or cols == 1`). The row-major entry is asked for
    # only when the image has it (row_major_ok); otherwise the column-major fit reads the same bytes. 0.9.0 sent every
    # one-column fit to `gbdt_fit_rowmajor` on images without it ("this gbdt binding has no gbdt_fit_rowmajor"). A
    # true C-order block of several rows and columns comes only from trees_forest_x, which runs only when row_major_ok.
    var row_major = x.c_order and (row_major_ok or (x.rows > 1 and x.cols > 1))
    var pins = Python.tuple(flags_holder, held, group_holder, pair_holders, category_map)
    return GbdtFitCall(gkey, row_major, fit_args^, n_features, n_eval_rows, classes, x^, ya^, weights^, pins, table)


def _export(plan: MemberPlan, state: Int, block: Int, flags: Int = 0) raises -> MemberMatrix:
    var call = MemberCall(plan.route, state)
    call.block = block
    call.flags = flags
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _export_curve(plan: MemberPlan, state: Int, block: Int, context: PythonObject) raises -> PythonObject:
    """A loss curve block of the state as the door's float64 Array (`_f64_curve`)."""
    var view = _export(plan, state, block)
    var count = view.rows * view.cols
    var values = List[Float64](length=count, fill=0.0)
    if count > 0:
        unsafe_memcpy(dest=values.unsafe_ptr(), src=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=view.data),
                      count=count)
    return _f64_curve(values, context)


def gbdt_fit_pack(model: PythonObject, call: GbdtFitCall, plan: MemberPlan, state: Int, words: List[Int64],
                  context: PythonObject) raises -> PythonObject:
    """PACK of `GradientBoosting.fit` from the fitted member state: the
    fitted attributes in the door's order and forms (the model text, its
    bias, the best iteration, early stop, `fit_loop_` from the fit's three
    loop words, the curves, the width, the category map the fit admitted, the
    model dimension and `n_classes_`), then `feature_importances_`. Returns
    the `model_` str (the held owner's key)."""
    var nk = trees_keys()
    var fields = py_fields(model)
    var scalars = _export(plan, state, MEMBER_BLOCK_SCALARS)
    var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars.data)
    var dim = Int(s[1])
    var bias = s[3]
    var best = Int(s[4])
    var stopped = s[5] != 0.0
    var nbytes = Int(s[7])
    # The text's own bytes (MEMBER_EXPORT_BYTES: no int32 copy of the text in the state; one copy into the str).
    var block = _export(plan, state, MEMBER_BLOCK_FAMILY, MEMBER_EXPORT_BYTES)
    var view = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=block.data), length=nbytes)
    var text = PythonObject(StringSlice(unsafe_from_utf8=view))
    py_setitem(fields, nk[].k_model_, text)
    py_setitem(fields, nk[].k_bias_, PythonObject(bias))
    py_setitem(fields, nk[].k_best_iteration_, PythonObject(best))
    py_setitem(fields, nk[].k_stopped_early_, PythonObject(stopped))
    # `fit_loop_` (lane ab-loop-mode): (rounds executed, loop milliseconds)
    # from the fit's own two clock reads; unset before a fit and on a loaded
    # model (the archive does not carry it), so either raises AttributeError
    if words[13] != 0:
        var loop = FitLoop(Int(words[11]), Int(words[12]), True)
        py_setitem(fields, nk[].k_fit_loop_, Python.tuple(PythonObject(loop.iterations),
                                                          PythonObject(loop.milliseconds())))
    py_setitem(fields, nk[].k_loss_curve_, _export_curve(plan, state, MEMBER_BLOCK_FAMILY + 1, context))
    py_setitem(fields, nk[].k_test_loss_curve_,
               _export_curve(plan, state, MEMBER_BLOCK_FAMILY + 3, context) if call.n_eval_rows else PythonObject(None))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(call.n_features))
    py_setitem(fields, nk[].k_category_map_, call.pins[4])
    var width = PythonObject(dim)
    py_setitem(fields, nk[].k_approx_dim_, width)
    if call.classes == GBDT_CLASSES_DIM_PLUS_ONE:
        py_setitem(fields, nk[].k_n_classes_, width + PythonObject(1))
    elif call.classes == GBDT_CLASSES_DIM:
        py_setitem(fields, nk[].k_n_classes_, width)
    else:
        py_setitem(fields, nk[].k_n_classes_, PythonObject(None))
    # `feature_importances_` (lane mf-imp6), as the door stored its RUN's list.
    var imp = _export(plan, state, MEMBER_BLOCK_FEATURE_IMPORTANCES)
    var n = imp.rows * imp.cols
    var importances = List[Float32](length=n, fill=Float32(0.0))
    if n > 0:
        unsafe_memcpy(dest=importances.unsafe_ptr(), src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=imp.data),
                      count=n)
    gbdt_importances_store(fields, importances, context)
    return text


def gbdt_inspect(model: PythonObject, operation: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The fit's resolved settings, for inspection, from the same typed
    config and RUN resolution the fit uses (bindings/gbdt_config_run.mojo):
    the parameter slots (the former `_params` list: integers and floats by
    slot), the learning rate and the boosting type, by the leaf code of
    `trees_gbdt_params` / `_learning_rate` / `_boosting_type`."""
    var fields = py_fields(model)
    var config = gbdt_config(fields, model, False, context)
    if operation == TREES_OPN_TREES_GBDT_BOOSTING_TYPE:
        return PythonObject(gbdt_resolved_boosting(config, _int(args[0])))
    if operation == TREES_OPN_TREES_GBDT_LEARNING_RATE:
        return PythonObject(gbdt_resolved_rate(config, _int(args[0]), _int(args[1]), _truthy(args[2])))
    var words = gbdt_fit_words(config, _int(args[0]), _int(args[1]), _int(args[2]), _int(args[3]), _int(args[4]),
                               _truthy(args[5]))
    var out = Python.list()
    for k in range(len(words.ints)):  # small-loop(params): the fixed slots, class weights and tail, PACK of an inspection
        _ = py_call(out.append, PythonObject(words.floats[k]) if gbdt_slot_is_float(k) else PythonObject(words.ints[k]))
    return out


# ------------------------------------------------------------ constructor


def _real(value: PythonObject, context: PythonObject) raises -> Bool:
    var nk = trees_keys()
    return not _is_bool(value) and Bool(py=py_call(_b().isinstance, value, py_item(context, nk[].k_trees_real_type)))


def _parsed_real(value: PythonObject, context: PythonObject) raises -> Float64:
    """`float(value)` of a real non-bool, NaN for anything else or a
    refused conversion (the constructor's `parsed_*` pattern)."""
    if not _real(value, context):
        return gbdt_nan()
    try:
        return _float(value)
    except:
        return gbdt_nan()


def _gbdt_check_constraints(kw: PythonObject, constraints: SplitConstraintsRequest, monotone: Bool,
                            loss: PythonObject, symmetric: Bool, method: PythonObject, score: PythonObject,
                            class_weights: PythonObject, context: PythonObject) raises:
    """The constructor's refusals for the split constraints
    (`monotone_constraints`, `interaction_constraints`, `reg_alpha`,
    `max_delta_step`, `monotone_constraints_method`, `monotone_penalty`) and
    for `scale_pos_weight`.

    `constraints` is the request the constructor read, `monotone` whether it
    holds a monotone sign, `score` the score function after its default
    resolved (NewtonL2 when monotone constraints were given without one).
    `symmetric` is of the RESOLVED grow policy, so it is True only for an
    explicit 'SymmetricTree' (None resolved to 'Depthwise'). The loss check
    of the constraints ran before that resolution (`_gbdt_store`).
    A setting the constrained learner cannot run is refused by name with
    the value that works; the fit's native admission
    (`TSplitConstraints.check_fit`) refuses it again for a caller that does
    not come through this constructor."""
    var b = _b()
    var nk = trees_keys()
    var how = py_item(kw, nk[].k_monotone_constraints_method)
    if how is not None and not _eq(how, "basic"):
        if _eq(how, "intermediate") or _eq(how, "advanced"):
            raise Error("NotImplementedError: mojolearn: monotone_constraints_method=" + _repr(how)
                        + " is not implemented; use 'basic' (each split's two sides are bounded by "
                        + "their mid-point, XGBoost's method and LightGBM's 'basic')")
        raise Error("mojolearn: monotone_constraints_method must be 'basic', got " + _repr(how))
    if constraints.monotone_penalty > 0.0 and not monotone:
        raise Error("mojolearn: monotone_penalty is read only with monotone_constraints; without "
                    + "them it would be accepted and ignored")
    var pos_weight = py_item(kw, nk[].k_scale_pos_weight)
    if pos_weight is not None:
        var w = _parsed_real(pos_weight, context)
        # (LightGBM: "constraints: scale_pos_weight > 0.0"; a weight of 0
        # would remove the positive class from the fit)
        if not isfinite(w) or not (w > 0.0 and w <= GBDT_F32_MAX):
            raise Error("mojolearn: scale_pos_weight must be a finite number above 0 or None, got "
                        + _repr(pos_weight))
        if not _eq(loss, "Logloss"):
            raise Error("mojolearn: scale_pos_weight weights the positive class of a binary "
                        + "classification and requires loss='Logloss', got loss=" + _repr(loss))
        if class_weights is not None:
            raise Error("mojolearn: scale_pos_weight and class_weights are two spellings of the class "
                        + "weights; give one of them (class_weights=[1.0, scale_pos_weight])")
    if not constraints.active():
        return
    if symmetric:
        raise Error("mojolearn: monotone_constraints, interaction_constraints, reg_alpha and "
                    + "max_delta_step require grow_policy='Depthwise' or 'Lossguide' (the constrained "
                    + "learner chooses one split per leaf); got grow_policy='SymmetricTree'. Leave "
                    + "grow_policy unset (None resolves to 'Depthwise' with these parameters)")
    if method is not None and not (_eq(method, "Newton") or _eq(method, "Gradient")):
        raise Error("mojolearn: monotone_constraints, interaction_constraints, reg_alpha and "
                    + "max_delta_step require leaf_estimation_method 'Newton' or 'Gradient' (None "
                    + "resolves to 'Newton'), got " + _repr(method))
    if monotone:
        if not (_eq(score, "NewtonL2") or _eq(score, "NewtonCosine")):
            raise Error("mojolearn: monotone_constraints requires score_function 'NewtonL2' or "
                        + "'NewtonCosine' (the value bounds are Newton steps), got " + _repr(score)
                        + "; leave score_function unset (it resolves to 'NewtonL2') or pass one of the two")
        if method is not None and not _eq(method, "Newton"):
            raise Error("mojolearn: monotone_constraints requires leaf_estimation_method 'Newton' "
                        + "(None resolves to it), got " + _repr(method))
    if constraints.reg_alpha > 0.0:
        var iters = py_item(kw, nk[].k_leaf_estimation_iterations)
        if iters is not None and Int(py=py_call_typed(b.int, iters)) != 1:
            raise Error("mojolearn: reg_alpha requires leaf_estimation_iterations=1 (the one-step soft "
                        + "threshold; None resolves to 1), got " + _repr(iters))


def gbdt_initialize(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`GradientBoosting.__init__` (and, through the two subclass
    constructors, `OrderedRMSE` / `ExperimentalTwoLevelFeatureFreq`):
    `device` is the last constructor parameter name, checked here, where it
    is given, in the shared words before any field is published (None is one
    identity compare); then every refusal in the constructor's order and
    wording and the stored parameters; the estimator's device route is
    dropped once they are stored (this constructor is also `set_params`'
    rebuild), so the next operation resolves it once."""
    var nk = trees_keys()
    var count = len(py_item(_tables(context), nk[].k_init_names))
    if len(args) < count:
        raise Error("TypeError: the GradientBoosting constructor takes its " + String(count) + " parameters")
    trees_device_admit(args[count - 1], context)
    var done = _gbdt_store(model, args, context)
    device_route_clear(model)
    return done


def _gbdt_store(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The constructor's refusals, in its order and wording, then the stored
    parameters (normalized as it normalized them) and the unfitted state.
    `device` is stored as given: its check is the caller's (the public
    constructor above; the adapter's learner takes the adapter's value,
    checked when the adapter was constructed, so a fit checks nothing)."""
    var b = _b()
    var t = _tables(context)
    var nk = trees_keys()
    var names = py_item(t, nk[].k_init_names)
    if len(args) < len(names):
        raise Error("TypeError: the GradientBoosting constructor takes its " + String(len(names)) + " parameters")
    var kw = Python.dict()
    for i in range(len(names)):  # driver-loop: over the constructor parameter names
        py_setitem(kw, names[i], args[i])
    var loss = py_item(kw, nk[].k_loss)
    if not _in(loss, py_item(t, nk[].k_losses)):
        raise Error("mojolearn: loss must be one of " + _repr(py_item(t, nk[].k_losses)) + ", got " + _repr(loss))
    var required = py_get(py_item(t, nk[].k_required_param), loss)
    if required is not None:
        if kw[required[1]] is None:
            raise Error("mojolearn: " + _str(loss) + " requires " + _str(required[1]) + "= "
                        + "(CatBoost's " + _repr(required[0]) + ", which it makes mandatory)")
    # The split constraints, read where they are given and read FIRST: a
    # grow policy or score function left at None resolves by them (a
    # malformed value is refused here; a column name stands as column 0
    # until a fit has X). With none set this parses nothing.
    var reg_alpha = _constraint_scalar(py_item(kw, nk[].k_reg_alpha), "reg_alpha", context)
    var max_delta_step = _step_limit(_constraint_real(py_item(kw, nk[].k_max_delta_step), "max_delta_step", context))
    var monotone_penalty = _constraint_scalar(py_item(kw, nk[].k_monotone_penalty), "monotone_penalty", context)
    var constraints = gbdt_constraint_request(
        py_item(kw, nk[].k_monotone_constraints), py_item(kw, nk[].k_interaction_constraints), reg_alpha,
        max_delta_step, monotone_penalty, PythonObject(None), False, context)
    var monotone = len(constraints.monotone_features) > 0
    var kind = _request_kind(constraints)
    if kind != GBDT_CONSTRAINT_NONE and not (_eq(loss, "RMSE") or _eq(loss, "Logloss") or _eq(loss, "CrossEntropy")):
        # (before the grow policy resolves, so the refusal names the
        # constraints and not a policy the caller did not ask for)
        raise Error("mojolearn: monotone_constraints, interaction_constraints, reg_alpha and "
                    + "max_delta_step support loss 'RMSE', 'Logloss' and 'CrossEntropy', got loss=" + _repr(loss))
    # grow_policy None ("choose for me"): SymmetricTree, or Depthwise when a
    # split constraint is set. Stored as given; every check below reads the
    # resolved policy, as the fit does (`gbdt_config`).
    var grow_given = py_item(kw, nk[].k_grow_policy)
    var grow = _grow_resolved(grow_given, kind)
    var symmetric = _eq(grow, "SymmetricTree")
    var lightgbm_rank = _eq(loss, "lambdarank") or _eq(loss, "rank_xendcg")
    var bootstrap = py_item(kw, nk[].k_bootstrap_type)
    var bootstrap_defaulted = bootstrap is None and symmetric
    var n_estimators = py_item(kw, nk[].k_n_estimators)
    if n_estimators is None:
        n_estimators = py_item(t, nk[].k_catboost_iterations) if symmetric else py_item(t, nk[].k_legacy_iterations)
    if bootstrap is None and symmetric:
        bootstrap = PythonObject("No") if lightgbm_rank else py_item(t, nk[].k_catboost_bootstrap)
    if bootstrap is not None and not _in(bootstrap, py_item(t, nk[].k_bootstrap_types)):
        raise Error("mojolearn: bootstrap_type must be one of " + _repr(py_item(t, nk[].k_bootstrap_types)) + ", got " + _repr(bootstrap))
    var subsample = py_item(kw, nk[].k_subsample)
    if _eq(bootstrap, "Bayesian") and subsample is not None:
        if bootstrap_defaulted:
            raise Error("mojolearn: the default bootstrap_type='Bayesian' "
                        + "(CatBoost's GPU default, bootstrap_options.h:18) does "
                        + "not support subsample; pass bootstrap_type='Bernoulli' "
                        + "or 'Poisson' with it")
        raise Error("mojolearn: bootstrap_type='Bayesian' does not support "
                    + "subsample; it takes bagging_temperature")
    if not Bool(py=py_item(kw, nk[].k_bagging_temperature) == PythonObject(1.0)) and not _eq(bootstrap, "Bayesian"):
        raise Error("mojolearn: bagging_temperature is read only by "
                    + "bootstrap_type='Bayesian'; with bootstrap_type="
                    + _repr(bootstrap) + " it would be ignored, so it is refused")
    if subsample is not None and not (_eq(bootstrap, "Bernoulli") or _eq(bootstrap, "Poisson")):
        raise Error("mojolearn: subsample is read only by bootstrap_type="
                    + "'Bernoulli' or 'Poisson'; with bootstrap_type="
                    + _repr(bootstrap) + " it would be ignored, so it is refused")
    var method = py_item(kw, nk[].k_leaf_estimation_method)
    if method is not None and not _in(method, py_item(t, nk[].k_leaf_estimation_names)):
        raise Error("mojolearn: leaf_estimation_method must be one of "
                    + _repr(py_call(b.tuple, py_item(t, nk[].k_leaf_estimation_names))) + ", got " + _repr(method))
    if _eq(grow, "Region"):
        raise Error("NotImplementedError: mojolearn: grow_policy='Region' is EGrowPolicy::Region, "
                    + "which no lane implements (greedy_search_helper.cpp:325-350); "
                    + "reachable values are " + _repr(py_item(t, nk[].k_grow_policies)))
    if not _in(grow, py_item(t, nk[].k_grow_policy_codes)):
        raise Error("mojolearn: grow_policy must be one of " + _repr(py_item(t, nk[].k_grow_policies)) + ", "
                    + "got " + _repr(grow))
    var fraction = _parsed_real(py_item(kw, nk[].k_feature_fraction), context)
    if not isfinite(fraction) or not (fraction > 0.0 and fraction <= 1.0):
        raise Error("mojolearn: feature_fraction must be finite and in (0, 1]")
    var cat = py_item(kw, nk[].k_cat_features)
    var hot = py_item(kw, nk[].k_one_hot_features)
    if fraction < 1.0 and ((cat is not None and len(cat) > 0) or (hot is not None and len(hot) > 0)):
        raise Error("NotImplementedError: mojolearn: feature_fraction < 1 requires numeric features; "
                    + "categorical, one-hot and CTR features are unsupported")
    var gain_obj = py_item(kw, nk[].k_min_split_gain)
    var gain = PythonObject(None)
    if gain_obj is not None:
        var parsed = _parsed_real(gain_obj, context)
        if not isfinite(parsed) or parsed < 0:
            raise Error("mojolearn: min_split_gain must be finite and nonnegative or None")
        if symmetric:
            raise Error("mojolearn: min_split_gain is only supported for Depthwise and Lossguide")
        gain = PythonObject(parsed)
    var non_symmetric = not symmetric
    if non_symmetric and not _in(loss, py_item(t, nk[].k_non_symmetric_losses)):
        if _eq(loss, "QuerySoftMax"):
            raise Error("QuerySoftMax requires grow_policy='SymmetricTree'")
        raise Error("NotImplementedError: mojolearn: Error: optimization scheme is not supported for "
                    + "GPU learning Loss=" + _str(loss) + ";OptimizationScheme=" + _str(grow) + " "
                    + "supported non-symmetric objectives: " + _repr(py_call(b.sorted, py_item(t, nk[].k_non_symmetric_losses))))
    var max_leaves = py_item(kw, nk[].k_max_leaves)
    var depth = py_item(kw, nk[].k_max_depth)
    if depth is not None:
        # The device trainer sizes its leaf tables from 2 ** max_depth and
        # reads a negative depth out of bounds (a segfault on CUDA); CatBoost
        # caps oblivious and depthwise trees at 16. Below the door both
        # columns apply `train`'s limits through one body
        # (gbdt/options/catboost_options.mojo::check_tree_limits).
        var depth_int = Int(py=py_call_typed(b.int, depth))
        if depth_int < 0 or depth_int > 16:
            raise Error("mojolearn: max_depth must be in 0..16 (CatBoost's maximum tree depth), got " + _str(depth))
    if max_leaves is not None:
        var leaves = Int(py=py_call_typed(b.int, max_leaves))
        if leaves < 2:
            raise Error("mojolearn: max_leaves must be at least 2, got " + _str(max_leaves))
        var pinned = 1 << Int(py=py_call_typed(b.int, depth))
        if not _eq(grow, "Lossguide") and leaves != pinned:
            raise Error("mojolearn: max_leaves option works only with lossguide "
                        + "tree growing (catboost_options.cpp:998); under "
                        + "grow_policy=" + _repr(grow) + " CatBoost pins it to "
                        + "2 ** max_depth == " + String(pinned) + ", got " + _str(max_leaves))
        if _eq(grow, "Lossguide") and leaves > 65536:
            raise Error("mojolearn: Maximum leaves count for Lossguide grow "
                        + "policy is 65536, got " + _str(max_leaves))
    var min_data = py_item(kw, nk[].k_min_data_in_leaf)
    var min_data_int = Int(py=py_call_typed(b.int, min_data))
    if min_data_int < 0:
        raise Error("mojolearn: min_data_in_leaf must be >= 0, got " + _str(min_data))
    if not non_symmetric and min_data_int != 1:
        raise Error("mojolearn: min_data_in_leaf=" + _str(min_data) + " does "
                    + "nothing under grow_policy='SymmetricTree' -- CatBoost's "
                    + "IsTerminalLeaf tests the leaf size only for Depthwise and "
                    + "Lossguide (greedy_search_helper.cpp:685) and discards the "
                    + "value on oblivious trees. Use a non-symmetric grow_policy "
                    + "or leave it at 1.")
    # score_function None ("choose for me"), stored as given: CatBoost's
    # score for the policy, or NewtonL2 under monotone constraints (the
    # value bounds are Newton steps; an explicit non-Newton score is refused
    # below, by name). The checks read the resolved score, as the fit does.
    var score_given = py_item(kw, nk[].k_score_function)
    var score = _score_resolved(score_given, loss, grow, kind)
    var unsupported = py_get(py_item(t, nk[].k_unsupported_score_functions), score)
    if unsupported is not None:
        raise Error("NotImplementedError: mojolearn: score_function=" + _repr(score) + " is not "
                    + "honored here -- " + _str(unsupported) + ". Reachable values are " + _repr(py_item(t, nk[].k_score_functions)) + ".")
    if not _in(score, py_item(t, nk[].k_score_function_names)):
        raise Error("mojolearn: score_function must be one of " + _repr(py_item(t, nk[].k_score_functions)) + ", got " + _repr(score))
    var hessian_obj = py_item(kw, nk[].k_min_child_hessian)
    var hessian = PythonObject(None)
    if hessian_obj is not None:
        var parsed = _parsed_real(hessian_obj, context)
        if not isfinite(parsed) or not (parsed >= 0 and parsed <= GBDT_F32_MAX):
            raise Error("mojolearn: min_child_hessian must be finite nonnegative and <= Float32.MAX_FINITE or None")
        if symmetric:
            raise Error("mojolearn: min_child_hessian requires Depthwise or Lossguide")
        if not (_eq(score, "NewtonL2") or _eq(score, "NewtonCosine")):
            raise Error("mojolearn: min_child_hessian requires NewtonL2 or NewtonCosine")
        if not (_eq(loss, "RMSE") or _eq(loss, "Logloss") or _eq(loss, "CrossEntropy") or lightgbm_rank):
            raise Error("mojolearn: min_child_hessian supports RMSE, Logloss, CrossEntropy, lambdarank and rank_xendcg")
        hessian = PythonObject(parsed)
    var nan_mode = py_item(kw, nk[].k_nan_mode)
    if not _in(nan_mode, py_item(t, nk[].k_nan_modes)):
        raise Error("mojolearn: nan_mode must be one of " + _repr(py_item(t, nk[].k_nan_modes)) + ", got " + _repr(nan_mode))
    var border = py_item(kw, nk[].k_feature_border_type)
    if not _in(border, py_item(t, nk[].k_border_types)):
        raise Error("mojolearn: feature_border_type must be one of " + _repr(py_item(t, nk[].k_border_types)) + ", got " + _repr(border))
    # `_validate_search_options` over the arguments.
    var probe = Python.dict()
    py_setitem(probe, nk[].k_use_pointwise_searcher, py_item(kw, nk[].k_use_pointwise_searcher))
    py_setitem(probe, nk[].k_random_strength, py_item(kw, nk[].k_random_strength))
    _ = _validate_search_options(grow, score, probe, model, context)
    # Stored as given (smoke2-trees-neighbors, 2026-11-30): a new float of the validated strength made
    # sklearn.base.clone refuse "the constructor ... modifies parameter random_strength"; each fit validates the
    # stored value again and uses the strength that returns (`_validate_search_options` in `gbdt_config`).
    var random_strength = py_item(kw, nk[].k_random_strength)
    var border_rows = py_item(kw, nk[].k_border_build_max_samples)
    if Bool(py=border_rows < PythonObject(0)):
        raise Error("mojolearn: border_build_max_samples must be >= 0 (0 means "
                    + "every row), got " + _str(border_rows))
    var class_weights = py_item(kw, nk[].k_class_weights)
    var stored_weights = PythonObject(None)
    if class_weights is not None:
        if len(class_weights) == 0:
            raise Error("mojolearn: class_weights is empty; pass None for none")
        var listed = py_call(b.list, class_weights)
        stored_weights = Python.list()
        for i in range(len(listed)):  # driver-loop: over the class_weights argument
            var w = _float(listed[i])
            if not isfinite(w) or w < 0:
                raise Error("mojolearn: class_weights must have finite nonnegative entries")
        if _eq(loss, "RMSE"):
            raise Error("mojolearn: class_weights is not accepted with "
                        + "loss='RMSE', which has no class structure to weight")
        for i in range(len(listed)):  # driver-loop: over the class_weights argument
            _ = py_call(stored_weights.append, py_call_typed(b.float, listed[i]))
    var boosting = py_item(kw, nk[].k_boosting_type)
    if boosting is not None and not _in(boosting, py_item(t, nk[].k_boosting_types)):
        raise Error("mojolearn: boosting_type must be one of " + _repr(py_item(t, nk[].k_boosting_types)) + " or "
                    + "None, got " + _repr(boosting))
    var ordered_probe = Python.dict()
    py_setitem(ordered_probe, nk[].k_loss, loss)
    py_setitem(ordered_probe, nk[].k_grow_policy, grow)
    py_setitem(ordered_probe, nk[].k_score_function, score)
    py_setitem(ordered_probe, nk[].k_leaf_estimation_method, method)
    py_setitem(ordered_probe, nk[].k_use_pointwise_searcher, py_item(kw, nk[].k_use_pointwise_searcher))
    py_setitem(ordered_probe, nk[].k_feature_fraction, PythonObject(fraction))
    _check_ordered_options(_str(boosting) if boosting is not None else String(""), ordered_probe, model, context)
    var fold_len = py_item(kw, nk[].k_fold_len_multiplier)
    var fold_ok = _real(fold_len, context)
    if fold_ok:
        var f = _float(fold_len)
        fold_ok = isfinite(f) and f > 1.0
    if not fold_ok:
        raise Error("mojolearn: fold len multiplier should be greater than 1, got " + _repr(fold_len))
    var block = py_item(kw, nk[].k_fold_permutation_block)
    if block is not None:
        var ok = not _is_bool(block) and Bool(py=py_call(b.isinstance, block, py_item(context, nk[].k_trees_integral_type)))
        if ok:
            var v = Int(py=py_call_typed(b.int, block))
            ok = 0 <= v and v <= 256
        if not ok:
            raise Error("mojolearn: fold_permutation_block must be an integer in "
                        + "0..256 or None, got " + _repr(block))
    if _eq(boosting, "Plain") and (_float(fold_len) != 2.0 or block is not None):
        raise Error("mojolearn: fold_len_multiplier and fold_permutation_block are "
                    + "read only by Ordered boosting (dynamic_boosting.h:115-223); "
                    + "with boosting_type='Plain' they would be accepted and ignored")
    var perm_names: List[String] = ["permutation_count", "ctr_estimation_permutation_id"]
    for i in range(2):  # driver-loop: over fixed call structure, small-loop(perm_names): the two permutation arguments
        var value = kw[perm_names[i]]
        if value is None:
            continue
        if Int(py=py_call_typed(b.int, value)) < 0:
            raise Error("mojolearn: " + perm_names[i] + " must be >= 0 when given, got " + _str(value))
        var may_be_ordered = i == 0 and not _eq(boosting, "Plain") and symmetric
        if not _truthy(cat) and not may_be_ordered:
            raise Error("mojolearn: " + perm_names[i] + " is read only by the categorical "
                        + "path (doc_parallel_dataset_builder.cpp:190-262)"
                        + (" and by Ordered boosting" if i == 0 else "")
                        + "; with no cat_features it would be accepted and "
                        + "ignored. Pass cat_features= or leave it unset.")
    # max_ctr_complexity: None (unset) is stored as None and resolved at fit
    # (`gbdt_config`): CatBoost's 4 where combinations can be grown, 1 where
    # they cannot. Only an EXPLICIT value is checked here.
    var complexity = py_item(kw, nk[].k_max_ctr_complexity)
    var complexity_int = 0
    if complexity is not None:
        complexity_int = Int(py=py_call_typed(b.int, complexity))
        if complexity_int < 1:
            raise Error("mojolearn: max_ctr_complexity must be >= 1 or None, got " + _str(complexity))
    if complexity_int > 1:
        if not _truthy(cat):
            raise Error("mojolearn: max_ctr_complexity is read only by the categorical "
                        + "path (it combines categorical features); with no cat_features "
                        + "it would be accepted and ignored. Pass cat_features= or leave it unset.")
        if not symmetric:
            raise Error("mojolearn: max_ctr_complexity above 1 requires "
                        + "grow_policy='SymmetricTree', got " + _repr(grow))
        if _truthy(py_item(kw, nk[].k_use_pointwise_searcher)):
            raise Error("mojolearn: max_ctr_complexity above 1 is not available with "
                        + "use_pointwise_searcher=True")
        if fraction < 1.0:
            raise Error("mojolearn: max_ctr_complexity above 1 is not available with "
                        + "feature_fraction below 1")
    _gbdt_check_constraints(kw, constraints, monotone, loss, symmetric, method, score, class_weights, context)
    var fields = py_fields(model)
    var stored = Python.list(
        # n_estimators and bootstrap_type stored as given (audit-api): None stays None in get_params and
        # resolves per fit by the resolved grow policy (`gbdt_config`); the checks above read the resolved values
        Python.tuple("loss", loss), Python.tuple("n_estimators", py_item(kw, nk[].k_n_estimators)),
        Python.tuple("max_depth", depth),
        Python.tuple("learning_rate", py_item(kw, nk[].k_learning_rate)), Python.tuple("l2_leaf_reg", py_item(kw, nk[].k_l2_leaf_reg)),
        Python.tuple("border_count", py_item(kw, nk[].k_border_count)), Python.tuple("random_state", py_item(kw, nk[].k_random_state)),
        Python.tuple("loss_alpha", py_item(kw, nk[].k_loss_alpha)), Python.tuple("loss_q", py_item(kw, nk[].k_loss_q)),
        Python.tuple("loss_delta", py_item(kw, nk[].k_loss_delta)), Python.tuple("loss_variance_power", py_item(kw, nk[].k_loss_variance_power)),
        Python.tuple("loss_border", py_item(kw, nk[].k_loss_border)), Python.tuple("leaf_estimation_method", method),
        Python.tuple("leaf_estimation_iterations", py_item(kw, nk[].k_leaf_estimation_iterations)),
        Python.tuple("bootstrap_type", py_item(kw, nk[].k_bootstrap_type)), Python.tuple("bagging_temperature", py_item(kw, nk[].k_bagging_temperature)),
        Python.tuple("subsample", subsample), Python.tuple("cat_features", cat), Python.tuple("one_hot_features", hot),
        Python.tuple("od_type", py_item(kw, nk[].k_od_type)), Python.tuple("od_pvalue", py_item(kw, nk[].k_od_pvalue)),
        Python.tuple("od_wait", py_item(kw, nk[].k_od_wait)), Python.tuple("use_best_model", py_item(kw, nk[].k_use_best_model)),
        Python.tuple("best_model_min_trees", py_call_typed(b.int, py_item(kw, nk[].k_best_model_min_trees))),
        # (stored as given: None stays None in get_params and resolves per fit)
        Python.tuple("score_function", score_given), Python.tuple("nan_mode", nan_mode),
        Python.tuple("random_strength", random_strength),
        Python.tuple("use_pointwise_searcher", PythonObject(_truthy(py_item(kw, nk[].k_use_pointwise_searcher)))),
        Python.tuple("boost_from_average", py_item(kw, nk[].k_boost_from_average)),
        Python.tuple("border_build_max_samples", py_call_typed(b.int, border_rows)),
        Python.tuple("class_weights", stored_weights),
        Python.tuple("permutation_count", py_item(kw, nk[].k_permutation_count)),
        Python.tuple("ctr_estimation_permutation_id", py_item(kw, nk[].k_ctr_estimation_permutation_id)),
        Python.tuple("grow_policy", grow_given),
        Python.tuple("max_leaves", PythonObject(None) if max_leaves is None else py_call_typed(b.int, max_leaves)),
        Python.tuple("min_data_in_leaf", PythonObject(min_data_int)),
        Python.tuple("min_split_gain", gain), Python.tuple("min_child_hessian", hessian),
        Python.tuple("feature_fraction", py_item(kw, nk[].k_feature_fraction)), Python.tuple("feature_border_type", border),
        Python.tuple("boosting_type", boosting), Python.tuple("fold_len_multiplier", py_call_typed(b.float, fold_len)),
        Python.tuple("fold_permutation_block", PythonObject(None) if block is None else py_call_typed(b.int, block)),
        Python.tuple("max_ctr_complexity", PythonObject(None) if complexity is None else PythonObject(complexity_int)),
        Python.tuple("monotone_constraints", py_item(kw, nk[].k_monotone_constraints)),
        Python.tuple("interaction_constraints", py_item(kw, nk[].k_interaction_constraints)),
        # (stored as given, so get_params returns the caller's own objects;
        # the fit reads None as 0 or unset)
        Python.tuple("reg_alpha", py_item(kw, nk[].k_reg_alpha)),
        Python.tuple("max_delta_step", py_item(kw, nk[].k_max_delta_step)),
        Python.tuple("scale_pos_weight", py_item(kw, nk[].k_scale_pos_weight)),
        Python.tuple("monotone_constraints_method", py_item(kw, nk[].k_monotone_constraints_method)),
        Python.tuple("monotone_penalty", py_item(kw, nk[].k_monotone_penalty)),
        Python.tuple("device", py_item(kw, nk[].k_device)),
        Python.tuple("model_", PythonObject(None)), Python.tuple("loss_curve_", PythonObject(None)),
        Python.tuple("test_loss_curve_", PythonObject(None)), Python.tuple("best_iteration_", PythonObject(None)),
        Python.tuple("stopped_early_", PythonObject(None)), Python.tuple("learning_rate_", PythonObject(None)),
        Python.tuple("boosting_type_", PythonObject(None)), Python.tuple("n_features_in_", PythonObject(None)),
        Python.tuple("approx_dim_", PythonObject(None)), Python.tuple("n_classes_", PythonObject(None)),
        Python.tuple("category_map_", PythonObject(None)),
        # lane mf-imp6: `feature_importances_` (bindings/gbdt_importances_pack.mojo), unfitted
        Python.tuple(GBDT_IMPORTANCES_FIELD, PythonObject(None)),
    )
    for i in range(len(stored)):  # driver-loop: over the constructor's stored fields
        py_setitem(fields, stored[i][0], stored[i][1])
    if len(args) > len(names):
        # GradientBoosting.__init__'s own numeric_mode= (the class is
        # _mojolearn_native_public, so no _mode wrapper stores it)
        _gbdt_store_mode(model, args[len(names)])
    return PythonObject(None)


# ------------------------------------------- OrderedRMSE / FeatureFreq constructors


def _gbdt_base_args(model: PythonObject, overrides: PythonObject, context: PythonObject) raises -> PythonObject:
    """The argument tuple a GradientBoosting subclass's constructor hands
    `GradientBoosting.__init__`: the connected base's defaults, with
    `overrides` for the parameters the subclass passes."""
    var b = _b()
    var nk = trees_keys()
    var classes = py_item(context, nk[].k_trees_classes)
    var ancestry = py_call(py_item(b.type.__dict__, nk[].k___mro__).__get__, py_type(model))
    # Optional, not a PythonObject read and reassigned in a loop (modular/modular#7546 pattern; runtime-fix-save-forest sweep).
    var found = Optional[PythonObject]()
    for i in range(len(ancestry)):  # driver-loop: over the model's class ancestry, to its connected GBDT base
        if not found:
            var kind = py_get(classes, ancestry[i])
            if kind is not None and String(kind) == "gbdt":
                var candidate = py_item(context, nk[].k_trees_defaults)[ancestry[i]]
                if candidate is not None:
                    found = candidate
    if not found:
        raise Error("TypeError: native GBDT constructors require the connected GradientBoosting base")
    var defaults = found.value()
    var names = py_item(_tables(context), nk[].k_init_names)
    var args = Python.list()
    for i in range(len(names)):  # driver-loop: over the constructor parameter names
        _ = py_call(args.append, py_get(overrides, names[i], defaults[names[i]]))
    return py_call(b.tuple, args)


def _gbdt_subclass_storage(model: PythonObject, extra: PythonObject, context: PythonObject) raises:
    """Storage admission before the subclass constructor writes any field."""
    var nk = trees_keys()
    var names = py_call(_b().list, py_item(_tables(context), nk[].k_init_names))
    _ = py_call(names.extend, extra)
    tree_constructor_storage(model, names)


def _gbdt_default_mode(model: PythonObject) raises:
    """What `GradientBoosting.__init__`'s numeric-mode wrapper does after the
    constructor: `numeric_mode = None` unless the model already has one."""
    var missing = Python.tuple()
    var fields = py_fields(model)
    var nk = trees_keys()
    if not py_contains(fields, nk[].k_numeric_mode) and _resolved(py_type(model), "numeric_mode", missing) is missing:
        py_setitem(fields, nk[].k_numeric_mode, PythonObject(None))


def _gbdt_store_mode(model: PythonObject, mode: PythonObject) raises:
    """The former numeric-mode wrapper's rule: a given mode is stored; None
    stores None unless the model already has a numeric_mode."""
    if mode is not None:
        var nk = trees_keys()
        py_setitem(py_fields(model), nk[].k_numeric_mode, mode)
    else:
        _gbdt_default_mode(model)


def gbdt_ordered_construct(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`OrderedRMSE.__init__(n_estimators, max_depth, learning_rate,
    l2_leaf_reg, border_count)`: the ordered settings' checks, then the
    GradientBoosting constructor with loss RMSE, no boost-from-average and
    nan_mode Forbidden."""
    if py_type(args) is not _b().tuple or len(args) < 5 or len(args) > 7:
        raise Error("TypeError: the OrderedRMSE constructor takes its five parameters, numeric_mode and device")
    ordered_option_values(Python.tuple(args[0], args[1], args[4], args[2], args[3]), context)
    _gbdt_subclass_storage(model, Python.tuple("numeric_mode"), context)
    var overrides = Python.dict()
    var nk = trees_keys()
    py_setitem(overrides, nk[].k_loss, PythonObject("RMSE"))
    py_setitem(overrides, nk[].k_n_estimators, args[0])
    py_setitem(overrides, nk[].k_max_depth, args[1])
    py_setitem(overrides, nk[].k_learning_rate, args[2])
    py_setitem(overrides, nk[].k_l2_leaf_reg, args[3])
    py_setitem(overrides, nk[].k_border_count, args[4])
    py_setitem(overrides, nk[].k_boost_from_average, PythonObject(False))
    py_setitem(overrides, nk[].k_nan_mode, PythonObject("Forbidden"))
    if len(args) == 7:
        # Checked and stored by the GradientBoosting constructor below.
        py_setitem(overrides, nk[].k_device, args[6])
    _ = gbdt_initialize(model, _gbdt_base_args(model, overrides, context), context)
    _gbdt_store_mode(model, args[5] if len(args) >= 6 else PythonObject(None))
    return PythonObject(None)


def gbdt_feature_freq_construct(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`ExperimentalTwoLevelFeatureFreq.__init__(sources, learning_rate,
    l2_leaf_reg, random_state)`: the GradientBoosting constructor (one
    depth-two RMSE tree), then the sources: at least two distinct integers."""
    var b = _b()
    if py_type(args) is not b.tuple or len(args) < 4 or len(args) > 6:
        raise Error("TypeError: the FeatureFreq constructor takes its four parameters, numeric_mode and device")
    _gbdt_subclass_storage(model, Python.tuple("numeric_mode", "sources"), context)
    var overrides = Python.dict()
    var nk = trees_keys()
    py_setitem(overrides, nk[].k_loss, PythonObject("RMSE"))
    py_setitem(overrides, nk[].k_n_estimators, PythonObject(1))
    py_setitem(overrides, nk[].k_max_depth, PythonObject(2))
    py_setitem(overrides, nk[].k_learning_rate, args[1])
    py_setitem(overrides, nk[].k_l2_leaf_reg, args[2])
    py_setitem(overrides, nk[].k_random_state, args[3])
    if len(args) == 6:
        # Checked and stored by the GradientBoosting constructor below.
        py_setitem(overrides, nk[].k_device, args[5])
    _ = gbdt_initialize(model, _gbdt_base_args(model, overrides, context), context)
    _gbdt_store_mode(model, args[4] if len(args) >= 5 else PythonObject(None))
    var parsed = Python.list()
    try:
        var items = py_call_typed(b.tuple, args[0])
        for i in range(len(items)):  # driver-loop: over the sources argument's column indices
            _ = py_call(parsed.append, py_call_typed(b.int, items[i]))
    except error:
        var message = String(error)
        if message.startswith("TypeError:") or message.startswith("ValueError:"):
            raise Error("mojolearn: sources must be integer indices")
        raise error^
    if len(parsed) < 2 or len(py_call(b.set, parsed)) != len(parsed):
        raise Error("mojolearn: sources need at least two unique indices")
    py_setitem(py_fields(model), nk[].k_sources, py_call(b.tuple, parsed))
    return PythonObject(None)


# --------------------------------------------------------------- adapters


def _adapter_tables(context: PythonObject) raises -> PythonObject:
    var nk = trees_keys()
    return py_item(context, nk[].k_trees_gbdt_adapter_tables)


def _adapter_params(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_GBDTAdapter.get_params()`."""
    var nk = trees_keys()
    return _read(model, False, py_item(context, nk[].k_trees_gbdt_parameter_metadata), Python.list())


def _check_learner_mode(mode: PythonObject) raises:
    """`_GBDTAdapter._new_learner`'s numeric_mode refusal."""
    var b = _b()
    if mode is not None:
        var ok = Bool(py=py_call(b.isinstance, mode, b.str))
        if ok:
            var clean = String(py_call(py_call(mode.strip).lower))
            ok = clean == "fast" or clean == "identical"
        if not ok:
            raise Error("numeric_mode must be fast, identical or None")


def _new_learner(model: PythonObject, mode: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_GBDTAdapter._new_learner(mode)`: the GradientBoosting learner the
    adapter fits, built by the native constructor (its refusals are the
    learner's)."""
    var b = _b()
    _check_learner_mode(mode)
    var loss = _resolved(py_type(model), "_loss", PythonObject(None))
    classical_admit_value(loss, context)
    var nk = trees_keys()
    if _eq(loss, "RMSE") and _field(py_fields(model), model, nk[].k_class_weights, "class_weights") is not None:
        raise Error("NotImplementedError: GradientBoostingRegressor does not support class_weights")
    var params = _adapter_params(model, context)
    py_setitem(params, nk[].k_numeric_mode, mode)
    var t = _tables(context)
    var names = py_item(t, nk[].k_init_names)
    var learner_cls = py_item(_adapter_tables(context), nk[].k_learner)
    var learner = py_call(b.object.__new__, learner_cls)
    var args = Python.list()
    for i in range(len(names)):  # driver-loop: over the learner's constructor parameter names
        var name = names[i]
        if String(name) == "loss":
            _ = py_call(args.append, loss)
        else:
            _ = py_call(args.append, py_get(params, name, py_item(context, nk[].k_trees_defaults)[learner_cls][name]))
    # The learner is a new object (no route to drop) and its `device` is the
    # adapter's own stored value (the learner's parameter names end with it),
    # checked when the adapter was constructed: nothing is checked per fit.
    _ = _gbdt_store(learner, py_call(b.tuple, args), context)
    py_setitem(py_fields(learner), nk[].k_numeric_mode, mode)
    return learner


def adapter_new_learner(model: PythonObject, mode: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_GBDTAdapter._new_learner(mode)` and (with the stored `numeric_mode`)
    `_GBDTAdapter._validate_params()`, one native call each from Python
    (lane py-trees, 2026-11-14): the numeric_mode refusal, the regressor's
    class_weights refusal, then the learner the native constructor builds."""
    return _new_learner(model, mode, context)


def adapter_resolved_mode(model: PythonObject, context: PythonObject) raises -> String:
    """The numeric mode an adapter's fit runs in: its stored `numeric_mode`
    or the process default, checked (`_check_learner_mode`), lower case and
    answered for the gbdt family (`answer_mode_word`). Read once per fit
    (`_fit_native`) and once per member admission or pack."""
    var fields = py_fields(model)
    var nk = trees_keys()
    var raw = _field(fields, model, nk[].k_numeric_mode, "numeric_mode")
    if raw is None:
        raw = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    _check_learner_mode(raw)
    var mode = String(py_call(py_call(raw.strip).lower))
    answer_mode_word(mode, MODE_FAMILY_GBDT)
    return mode


def adapter_numeric_mode_used(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """`numeric_mode_used()` of a GBDT adapter (lane smoke-fix-attrs): the
    compiled tier (`entry_ref_mode`, checked against the image's publication
    when the entry is resolved) of the gbdt image its fit runs on: the table
    of `adapter_resolved_mode` (the stored mode or the process default, the
    answered word) in `context`, the adapter's run context (the CPU table set
    for `device="cpu"`). Metadata: no lifecycle step, no input, in no loop."""
    var entry = gbdt_entry_of(trees_table(context, adapter_resolved_mode(model, context), "_mojolearn_gbdt"))
    return PythonObject(device_mode_word(entry_ref_mode(entry)))


def adapter_member_learner(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """The learner an adapter's fit builds and runs, for the adapter's member
    admission and pack (providers/python/member_gbdt_boundary_door.mojo):
    `_new_learner` with the stored `numeric_mode` (the parameter check's
    learner of `adapter_classifier_fit` / `adapter_regressor_fit`), then the
    resolved mode written into it, as `_fit_native` writes it. A new object;
    the adapter is only read. `context` is the adapter's typed run context
    (the one `gbdt_adapter_public_operation` hands its fit)."""
    var nk = trees_keys()
    var learner = _new_learner(model, _field(py_fields(model), model, nk[].k_numeric_mode, "numeric_mode"), context)
    var mode = adapter_resolved_mode(model, context)
    py_setitem(py_fields(learner), nk[].k_numeric_mode, PythonObject(mode))
    return learner


def adapter_label_kind(labels: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """`_label_kind` over class labels a member caller encoded (code c is
    `labels[c]`): ("string" | "integer", the classes as `str` / `int`), with
    its type refusal (in `name`'s words). The fit's `_label_kind` and the
    member's PACK of GradientBoostingClassifier."""
    var b = _b()
    var nk = trees_keys()
    var k = len(labels)
    var all_str = True
    var all_int = True
    for i in range(k):  # driver-loop: over the distinct class labels
        var c = labels[i]
        all_str = all_str and Bool(py=py_call(b.isinstance, c, b.str))
        all_int = all_int and (Bool(py=py_call(b.isinstance, c, py_item(context, nk[].k_trees_integral_type))) or _is_bool(c))
    var out = Python.list()
    if all_str and k > 0:
        for i in range(k):  # driver-loop: over the distinct class labels
            _ = py_call(out.append, py_call(b.str, labels[i]))
        return Python.tuple("string", out)
    if all_int and k > 0:
        for i in range(k):  # driver-loop: over the distinct class labels
            _ = py_call(out.append, py_call_typed(b.int, labels[i]))
        return Python.tuple("integer", out)
    raise Error("TypeError: " + name + " must contain only strings or only integers; "
                + "floating labels, missing labels and mixed types are unsupported")


def adapter_validate_params(model: PythonObject, context: PythonObject) raises:
    """`_GBDTAdapter._validate_params()`: `_new_learner(self.numeric_mode)`."""
    var nk = trees_keys()
    _ = _new_learner(model, _field(py_fields(model), model, nk[].k_numeric_mode, "numeric_mode"), context)


def _clear_fit(fields: PythonObject, context: PythonObject) raises:
    """`_GBDTAdapter._clear_fit`: drop every fitted attribute."""
    var keys = py_call(_b().list, fields)
    var removed = Python.list()
    var retained = Python.list()
    for i in range(len(keys)):  # driver-loop: admit displaced fitted owners before dropping references
        if String(keys[i]).endswith("_"):
            _ = py_call(removed.append, fields[keys[i]])
        else:
            _ = py_call(retained.append, fields[keys[i]])
    _release_tree_values(removed, retained, context)
    for i in range(len(keys)):  # driver-loop: over the instance's attribute names
        if String(keys[i]).endswith("_"):
            _ = py_call(fields.pop, keys[i], PythonObject(None))


def _label_kind(labels: TreesLabels, values: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """`_metrics_impl._classification_encoded`'s kind and class values over
    labels the ORDER RULE already encoded: (kind, the sorted classes as
    `str` or `int`), with its one-dimensional and type refusals."""
    var b = _b()
    var shape_ok = True
    var cls = py_type(values)
    var nk = trees_keys()
    if cls is b.list or cls is b.tuple:
        shape_ok = not (len(values) > 0 and Bool(py=py_call(b.isinstance, values[0], Python.tuple(b.list, b.tuple))))
    elif cls is py_item(context, nk[].k_array_class):
        shape_ok = Int(py=values.ndim) == 1
    else:
        try:
            shape_ok = Int(py=native_buffer_view(values).ndim) == 1
        except:
            shape_ok = True
    if not shape_ok:
        raise Error(name + " must be one-dimensional single-label data")
    return adapter_label_kind(labels.classes, name, context)


def _codes_f32(labels: TreesLabels, context: PythonObject) raises -> PythonObject:
    """The class codes as float32 (`_label_map(...).astype('<f4')`)."""
    var out = admitted_vector(labels.n, "<f4", context)
    # call-table: base helper (`_buffer._native`, sibling lane); left as a py_call
    _ = py_call_typed(trees_helper(context, "cast_elements"), PythonObject(trees_address(labels.codes)), PythonObject(2),
                      PythonObject(trees_address(out)), PythonObject(0), PythonObject(labels.n))
    _ = out  # keep the Python object alive through the native call above
    return out


def _adapter_eval(eval_set: PythonObject) raises -> PythonObject:
    """The adapters' eval_set shape: one (X, y) pair."""
    var b = _b()
    var pair = eval_set
    if Bool(py=py_call(b.isinstance, eval_set, b.list)):
        if len(eval_set) != 1:
            raise Error("eval_set accepts one (X, y) pair")
        pair = eval_set[0]
    if not Bool(py=py_call(b.isinstance, pair, b.tuple)) or len(pair) != 2:
        raise Error("eval_set must be (X_eval, y_eval) or a one-pair list")
    return pair


def _fit_native(model: PythonObject, validated: PythonObject, X: PythonObject, y: PythonObject,
                sample_weight: PythonObject, eval_set: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_GBDTAdapter._fit_native`: UNPACK (the learner in the resolved
    mode, the image's compiled tier checked, then the learner's own
    `gbdt_fit_unpack`), RUN (`gbdt_fit_run`: the learner's typed request,
    no Python object), PACK (the learner's fitted attributes, then the
    adapter's copies of them).

    `validated` is the learner the fit's parameter check already built
    (`_validate_params`: `_new_learner(self.numeric_mode)`). The 0.8.55
    adapter built a second one here with the resolved mode; the two differ
    only in the `numeric_mode` field (the constructor's `init_names` do not
    include it, so gbdt_initialize reads and stores the same parameters,
    which nothing between the two builds changes: `_clear_fit` drops only
    fitted `_` names), and that field is overwritten below. So the checked
    learner is reused and one full constructor admission per fit is saved
    (lane perf2-trees, 2026-11-06). The resolved mode keeps its refusal."""
    var fields = py_fields(model)
    var nk = trees_keys()
    var learner = validated
    var mode = adapter_resolved_mode(model, context)
    var learner_fields = py_fields(learner)
    py_setitem(learner_fields, nk[].k_numeric_mode, PythonObject(mode))
    var table = gbdt_table(learner_fields, context)
    var code = xg_numeric_mode(gbdt_entry_of(table))
    if code != (0 if mode == "fast" else 1):
        raise Error("RuntimeError: GBDT adapter native numeric mode disagrees with requested mode")
    # X's column names, left on the adapter by its public fit when the
    # estimator names features in a constraint, lent to the learner for the
    # one unpack that reads them (one dictionary read per adapter fit).
    var constraint_names = py_get(fields, nk[].k__constraint_names)
    if constraint_names is not None:
        py_setitem(learner_fields, nk[].k__constraint_names, constraint_names)
    var call = gbdt_fit_unpack(learner, Python.tuple(X, y, sample_weight, eval_set, PythonObject(None),
                                                     PythonObject(None), PythonObject(None), PythonObject(None)),
                               context)
    if constraint_names is not None:
        _ = py_call(learner_fields.pop, "_constraint_names", PythonObject(None))
    # RUN and the learner's PACK on the Gbdt member (wave 4f: the learner holds the state its predicts read),
    # then the adapter's fields.
    gbdt_fit_member(learner, call, context)
    py_setitem(fields, nk[].k__learner_, learner)
    py_setitem(fields, nk[].k_numeric_mode_, PythonObject(mode))
    py_setitem(fields, nk[].k_n_features_in_, py_item(learner_fields, nk[].k_n_features_in_))
    py_setitem(fields, nk[].k_model_, py_item(learner_fields, nk[].k_model_))
    var copied = Python.tuple("loss_curve_", "test_loss_curve_", "best_iteration_", "stopped_early_", "learning_rate_",
                              GBDT_IMPORTANCES_FIELD, "fit_loop_")
    for i in range(len(copied)):  # driver-loop: over fixed call structure, small-loop(copied): the seven learner attributes
        py_setitem(fields, copied[i], learner_fields[copied[i]])
    return model


def adapter_classifier_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`GradientBoostingClassifier.fit(X, y, sample_weight, eval_set)`.
    Everything before `_fit_native` is UNPACK (the parameter check's
    learner, the labels encoded to float32 class codes, the eval set's
    labels mapped onto the training classes); the three stores after it are
    PACK. RUN is the learner's (`gbdt_fit_run`)."""
    var fields = py_fields(model)
    var nk = trees_keys()
    var learner = _new_learner(model, _field(fields, model, nk[].k_numeric_mode, "numeric_mode"), context)
    _clear_fit(fields, context)
    var y = args[1]
    # The label scope, read once per fit (the eval_set encode uses it too).
    var label_scope = labels_scope(model, context)
    var labels = trees_encode_labels(y, label_scope)
    var seen = len(labels.classes)
    if seen < 2:
        raise Error("Classifier can't train when only one class is present.")
    if seen > 2:
        raise Error("Only binary classification is supported. The type of the target "
                    + "is multiclass.")
    var kind = _label_kind(labels, y, "y", context)
    var classes = kind[1]
    var encoded = _codes_f32(labels, context)
    var eval_set = args[3]
    if eval_set is not None:
        var pair = _adapter_eval(eval_set)
        var eval_labels = trees_encode_labels(pair[1], label_scope)
        var eval_kind = _label_kind(eval_labels, pair[1], "eval_set y", context)
        if not Bool(py=eval_kind[0] == kind[0]):
            raise Error("eval_set contains labels outside the training vocabulary")
        var table = admitted_vector(len(eval_kind[1]), "<i4", context)
        var tp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=trees_address(table))
        _ = table  # keep the Python object alive through the native call above
        for i in range(len(eval_kind[1])):  # driver-loop: over the eval set's distinct labels
            var at = -1
            for j in range(len(classes)):  # driver-loop: over fixed call structure, small-loop(classes): the two training classes
                if Bool(py=classes[j] == eval_kind[1][i]):
                    at = j
            if at < 0:
                raise Error("eval_set contains labels outside the training vocabulary")
            tp[i] = Int32(at)
            _ = table  # keep the Python object alive through the native call above
        var mapped = admitted_vector(eval_labels.n, "<i4", context)
        # THE BASE BINDING'S `gather_i32`, typed (audit lane ATB second run): base helper table BH_GATHER_I32, the
        # function the export `trees_helper(context, "gather_i32")` ran on the same base binding (host gather with
        # its sabotage arm / device gather), the GIL released as the export released it. Once per fit with eval_set.
        var bkey = base_helpers_key(py_item(context, nk[].k_trees_helpers))
        var table_at = trees_address(table)
        var codes_at = trees_address(eval_labels.codes)
        var mapped_at = trees_address(mapped)
        var n_table = len(eval_kind[1])
        var n_eval = eval_labels.n
        try:
            with GILReleased(Python()):
                _ = base_gather_i32(bkey, table_at, n_table, codes_at, n_eval, mapped_at)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = mapped
            _ = fields
            _ = eval_labels
            _ = kind
            _ = learner
            _ = pair
            _ = eval_set
            _ = encoded
            _ = table
            raise released_error^
        _ = eval_labels  # the encoded codes' owner outlives its raw-address read
        _ = table  # keep the Python object alive through the native call above
        _ = mapped  # keep the Python object alive through the native call above
        var eval_y = admitted_vector(eval_labels.n, "<f4", context)
        # call-table: base helper (`_buffer._native`, sibling lane); left as a py_call
        _ = py_call_typed(trees_helper(context, "cast_elements"), PythonObject(trees_address(mapped)), PythonObject(2),
                          PythonObject(trees_address(eval_y)), PythonObject(0), PythonObject(eval_labels.n))
        _ = mapped  # keep the Python object alive through the native call above
        _ = eval_y  # keep the Python object alive through the native call above
        eval_set = Python.tuple(pair[0], eval_y)
    _ = _fit_native(model, learner, args[0], encoded, args[2], eval_set, context)
    py_setitem(fields, nk[].k_classes_, classes)
    py_setitem(fields, nk[].k_n_classes_, PythonObject(2))
    py_setitem(fields, nk[].k__label_kind_, kind[0])
    return model


def _regression_target(source: PythonObject, name: String, context: PythonObject) raises -> AdmittedX:
    """`as_f32_c(y, ndim=None)` and `_regression_target`'s checks."""
    var view = classical_view(source, context, name)
    if Int(py=view.ndim) != 1 or Int(py=view.size) == 0:
        raise Error(name + " must be nonempty one-dimensional targets")
    var target = admit_f32(view, 1, name, context, finite=False, admitted=True)
    _ = view^
    if not trees_finite_f32(target.address, target.rows):
        raise Error(name + " must be finite")
    _ = target  # keep the Python object alive through the native calls above
    return target^


def adapter_regressor_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`GradientBoostingRegressor.fit(X, y, sample_weight, eval_set)`:
    UNPACK (the parameter check's learner, the finite float32 targets),
    then `_fit_native` (the learner's UNPACK, RUN and PACK)."""
    var fields = py_fields(model)
    var nk = trees_keys()
    var learner = _new_learner(model, _field(fields, model, nk[].k_numeric_mode, "numeric_mode"), context)
    _clear_fit(fields, context)
    var target = _regression_target(args[1], "y", context)
    var eval_set = args[3]
    var eval_target: Optional[AdmittedX] = None
    if eval_set is not None:
        var pair = _adapter_eval(eval_set)
        eval_target = _regression_target(pair[1], "eval_set y", context)
        eval_set = Python.tuple(pair[0], _as_array(eval_target.value(), context))
    return _fit_native(model, learner, args[0], _as_array(target, context), args[2], eval_set, context)


def _as_array(m: AdmittedX, context: PythonObject) raises -> PythonObject:
    """A float32 vector as the Array the learner's fit reads (the checked
    copy itself, or the caller's own Array/buffer owner)."""
    return m.array
