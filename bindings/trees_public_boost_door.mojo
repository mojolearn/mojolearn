# SPDX-License-Identifier: Apache-2.0
# The boosted and bagged tree ensembles' public operations in one native
# call each: BaggingClassifier/BaggingRegressor, AdaBoostClassifier/
# AdaBoostRegressor, DARTRegressor/DARTClassifier and RandomTreesEmbedding
# (python/mojolearn/_expansion_trees.py). This is the Python orchestration
# those methods ran, step for step: the parameter checks with their wording,
# the member draws, the member trees assembled with their constructors'
# stored state and fitted by the forest owner (bindings/trees_public_forest_door.mojo:
# the same fit entries, sessions and exports the members' own Python
# methods launched), the x_trees glue kernels in the same order with the
# same arguments, and the fitted state. Every kernel and its arguments are
# the ones the Python path launched, so the fitted ensembles and their
# predictions keep their bits.
#
# Members are mojolearn tree estimators (DecisionTree*, RandomForest*,
# ExtraTrees*): a member of any other class is a Python object whose
# methods native code may not call, and is refused by name.
#
# Round trips removed against the Python path: the per-member Python
# `fit` / `predict` calls (each a Python argument conversion, parameter
# refresh and label pass) run in this one native call; X is converted to
# float32 once per operation and handed to every member (AdaBoost's members
# reuse its one column-major copy, a session's members its one device
# copy); DART no longer opens (and uploads X into) a forest data session its
# round never reads (the round's own `x_trees_dart_open` holds X and tests
# it on the device); RandomTreesEmbedding's `fit_transform`
# converts X once for the fit and the transform.
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_fields, py_item
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.native_f32_view_pack import native_f32_view_array
from bindings.py_attr import py_attr
from bindings.trees_staged_input_door import trees_stage_members, trees_unstage
from bindings.classifier_public_lifecycle_door import classifier_label_list
from bindings.trees_side_records_unpack import trees_side_get, trees_side_put, trees_side_drop, trees_key_same
from bindings.classical_arrays_door import classical_wrap_array, _store_code
from bindings.trees_public_inputs_door import (
    TreesLabels,
    trees_builtins,
    trees_table,
    trees_reshape,
    trees_address,
    trees_freeze,
    trees_encode_labels,
    trees_decode_labels,
    trees_cast,
    trees_call,
    trees_class_rows_only,
)
from bindings.trees_public_inputs_run import TREES_NONFINITE, trees_finite_f32
from core.member_notices import member_notice_add, MEMBER_NOTICE_BAG_NO_BOOTSTRAP
from core.bag_draws import BagWeights, bag_weights, bag_rows_count, bag_draw_units, bag_counts_units
from core.admitted_refusals import admitted_finite_refuse
from bindings.admitted_input_unpack import (
    AdmittedX, admit_f32, admit_weight_words, admitted_words, admitted_array, admitted_vector,
)
from bindings.admitted_input_run import AdmittedXView
from bindings.member_given_y_unpack import member_given_y
from bindings.member_set_door import (
    MemberSet, member_set_admit_or_raise, member_set_width, member_set_run, member_set_pack, member_set_release,
    member_set_notices, member_set_resident, member_set_resident_inputs, member_set_reads_given, member_set_given,
    member_set_tests, member_set_host, member_marked, member_set_reads_weights, member_held_open, member_held_run, member_held_close,
    MemberHeldCall,
)
from core.member_abi import MemberMatrix, MEMBER_F32, MEMBER_I32, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA
from xtrees.trees_meta_vote_run import (
    VoteMember, VOTE_ALL_ANSWERED, bag_predict_run, bag_oob_run, bag_oob_classifier_finish, bag_oob_r2_run,
    ada_classifier_run, ada_regressor_run, ADA_DECISION, ADA_PROBA, ADA_CODES,
    bag_oob_accuracy, bag_oob_r2_score, bag_columns_all,
)
from std.python._cpython import GILReleased
# TOMBSTONE: TreesView / _view_of_array / trees_f32 / trees_all_finite / trees_check_sample_weight / trees_vector / trees_empty uses (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
from xtrees.trees_forest_run import trees_check_features, forest_export_dtype
from core.forest_fit_request import ForestFitArgs
from bindings.native_unit_threads_unpack import native_unit_jobs
# Lane mf-refuse5: the constructor refusals, ONE body with the META kind's admission.
from bindings.trees_meta_validate_unpack import (
    meta_seed as _seed,
    meta_bagging_validate as _bagging_validate,
    meta_ada_validate as _ada_validate,
    meta_count_reading,
    meta_connected as _connected,
    meta_require_tree as _require_tree,
    boost_member_device,
)
from xtrees.trees_boost_run import (
    _sub_seed,
    boost_ada_session_choice, boost_bagging_validate, boost_check_n_estimators, boost_check_learning_rate,
    boost_count_fraction_ok, boost_count_check, boost_weight_flags_check,
    rte_fit_run, rte_numbering_run, rte_transform_run,
    boost_count_resolve, boost_bag_fraction, boost_uniform_weight, boost_weight_flags_words,
)
from providers.python.member_tree_boundary_door import tree_public_fit, tree_args_predict
from bindings.trees_public_forest_door import (
    forest_get_params,
    forest_refresh,
    forest_capture_mode,
    forest_effective_mode,
    forest_export_handle,
    forest_key,
    forest_kind,
    _check_mode,
    _store_model,
    _int,
    _float,
    _repr,
    _str,
    _truthy,
    _is_bool,
    _is_integral,
    _dt_tier_bins,
    forest_config,
    forest_et_store_fit,
    _x_for,
    _finite_or_refuse,
    _model_list,
    _report_engine,
    _engine,
)
from xtrees.trees_ada_fit_run import AdaFitPlan, AdaFitResult, ada_fit_run, ada_release_handles, ada_release_members
from bindings.forest_fit_loop_pack import forest_fit_loop_store
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.member_abi import MemberPlan, member_resolve_family
from core.member_families import MEMBER_FAMILY_TREE, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_EXTRA_TREES
from bindings.member_owner_unpack import MemberOwner
from bindings.member_fit_notices_pack import member_fit_notices_raise
from providers.python.forest_member_common_boundary_door import forest_member_admit_common, forest_member_pack_common
from bindings.forest_config_run import forest_target_need
from bindings.trees_public_forest_door import forest_dt_random_inner, forest_dt_random_adopt
from bindings.trees_staged_input_door import trees_stage_native
from bindings.label_weights_boundary_unpack import label_weights_provider, label_weights_driver
from core.forest_fit_request import XF_CAP_DEVICE_SCAN
from xtrees.trees_forest_run import forest_export_selection
from bindings.trees_keys_unpack import trees_keys
from bindings.base_helpers_key_unpack import base_helpers_key
from core.base_helpers_calls import base_gather_i32
from core.forest_calls import (
    xf_caps, xf_session_open, xf_session_close,
)
from core.forest_fit_request import XF_CAP_SESSION, XF_CAP_ADA
from xtrees.trees_forest_run import (
    _refuse,
    _classifier,
    _y_rows_check,
)
from core.entry_table import EntryRef, entry_ref_unresolved, entry_ref_gil_free
# Lane family-host-split-1 (2026-11-28): this file held four estimators' doors. The DART and RandomTreesEmbedding
# doors (tree estimators that hold no member of another family) moved WHOLE to bindings/trees_public_dart_door.mojo,
# and the helpers both files use (the x_trees table and glue entry, the scalar boxes, the tree member assembly)
# moved WHOLE to bindings/trees_public_boost_common_door.mojo. They are imported back here under the same names for
# Bagging, AdaBoost, the kind dispatch below and this file's importers.
from bindings.trees_public_boost_common_door import (
    _mode, _xt, _xr, _xk, _x, _P, _F, _A, _i32_word, _x_f32, _copy_i32, _argmax,
    _new_member, _member_like, _fitted, _member_store,
)
from bindings.trees_public_dart_door import rte_fit, rte_transform, rte_fit_transform
# DART's public operations are the Dart member's adapter (lane typed-core-L3, wave 4).
from providers.python.member_dart_boundary_door import (
    dart_public_fit, dart_public_codes, dart_public_predict, dart_public_decision, dart_public_proba,
)
from xtrees.glue_calls import (
    xt_ref, xt_fast_switches,
    xt_accumulate, xt_accumulate_cols, xt_accumulate_onehot, xt_accumulate_rows, xt_apply, xt_argmax_rows,
    xt_class_counts, xt_class_priors, xt_count_equal, xt_count_rows,
    xt_exact_sum, xt_fill_class_major_f64, xt_gather_f32, xt_iota_i32,
    xt_leaf_numbering, xt_log64, xt_margin2, xt_normalize_rows, xt_onehot_leaves, xt_oob_r2, xt_positive_codes,
    xt_put_f32,
    xt_softmax_rows, xt_stack_w64, xt_transpose_f32, xt_uniform, xt_unseen_rows, xt_weighted_median,
)


# ------------------------------------------------------------- utilities


# The MOJOLEARN_DART_ROUND_REF_OFF A/B define moved with the round loop to
# bindings/trees_dart_rounds_run.mojo (lane py-trees, 2026-11-14).


def _as_array(m: AdmittedX, shape: PythonObject, context: PythonObject) raises -> PythonObject:
    """The admitted C-order float32 matrix or vector `m` (of `shape`, rank 1
    or 2) as the Array a member's fit or predict reads, with no copy: the
    matrix's own Array, or a zero-copy Array view pinning the foreign buffer
    (an ndarray, a cast's fresh storage), as 0.8.55's `as_f32_c` gave (a
    borrowed buffer was wrapped, never copied). Every caller and member only
    reads it; a read-only buffer keeps its `_readonly` flag. A strided or
    wrong-dtype input was already cast into fresh C-order float32 storage by
    `admit_f32`, so `m.array` is always C-contiguous float32 words."""
    # fb-boost-copy (2026-11-17): this copied every borrowed X (and y, and
    # the meta door's weights and member outputs) into a new ZERO-FILLED
    # Array (`admitted_array`: a serial fill of the whole buffer and its page
    # faults, then a cast copy) on every Bagging/AdaBoost fit, predict and
    # predict_proba, and every meta-estimator call (fb-infer measured the
    # same copy at +480..984 ms on a 1M x 220 float32 X, ~1.5 GB/s). Cost is
    # per element, so it holds for every shape (500k x 64, 1M x 16, any
    # non-board float32 table). The view's `_pin` and `_store` hold the
    # buffer for as long as the Array lives (bindings/native_f32_view_pack.mojo).
    if py_type(m.array) is context["array_class"]:
        if Int(py=m.array._addr) == m.address:
            return m.array
        # An Array whose words do not start at its own address (not produced
        # by admit_f32 today): its buffer export would not start at
        # `m.address`, so it keeps the one copy.
        var out = admitted_array(shape, "<f4", context)
        trees_cast(m.address, "<f4", trees_address(out), "<f4", m.rows * m.cols, context)
        _ = out  # keep the Python object alive through the native call above
        return out
    return native_f32_view_array(m.array, m.address, shape, m.rows, m.cols, context["array_class"])


def _f32_vector(value: PythonObject, context: PythonObject) raises -> AdmittedX:
    """`as_f32_c(value, ndim=1, ...)` of a member's output."""
    return admit_f32(value, 1, "prediction", context, finite=False)


def _i32_codes(value: PythonObject, context: PythonObject) raises -> PythonObject:
    """`as_i32_c(value, ndim=1, name="predicted codes")` of a member's
    decoded int64 labels (its classes are the ensemble's codes)."""
    var n = Int(py=value.size)
    var out = admitted_vector(n, "<i4", context)
    trees_cast(trees_address(value), String(value.dtype), trees_address(out), "<i4", n, context)
    _ = out  # keep the Python object alive through the native call above
    return out


# ------------------------------------------------------------- x_trees glue


def _arange(xt: PythonObject, n: Int, context: PythonObject) raises -> PythonObject:
    var out = admitted_vector(n, "<i4", context)
    var glue = _xr(xt)
    if n > 0:
        _ = xt_iota_i32(glue, trees_address(out), n)
        _ = out  # keep the Python object alive through the native call above
    return out


def _class_major(xt: PythonObject, inits: PythonObject, n: Int, context: PythonObject) raises -> PythonObject:
    var k = len(inits)
    var vals = py_call(context["array_type"], PythonObject("d"), inits)
    var vals_array = classical_wrap_array(vals, Python.tuple(k), "<f8", "C", context)
    var out = admitted_vector(k * n, "<f8", context)
    var glue = _xr(xt)
    if k * n > 0:
        _ = xt_fill_class_major_f64(glue, trees_address(vals_array), trees_address(out), n, k)
        _ = out  # keep the Python object alive through the native call above
        _ = vals_array  # keep the Python object alive through the native call above
    return out


# TOMBSTONE: _indices (one member's draw through the x_trees glue, serial in the admission loop) deleted 2026-11-24
# by lane/w3f3-h: a wave's draws run on the host cores (core/bag_draws.mojo `bag_draw_units`, the same
# `sample_indices` law); code recoverable at a5b8bf2008.


# The gathers read trusted internal mojolearn Arrays (their `_addr` slot and
# shape), never arbitrary user objects; each Array must survive the
# raw-address call.
# TOMBSTONE: _gather_view / _gather_codes_view / _gather_vec_view (TreesView forms of the gathers) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
def _gather(xt: PythonObject, x_addr: Int, n_src: Int, d_src: Int, rows: PythonObject, cols: PythonObject,
            context: PythonObject) raises -> PythonObject:
    var r = Int(py=rows.shape[0])
    var c = Int(py=cols.shape[0])
    var out = admitted_array(Python.tuple(r, c), "<f4", context)
    var glue = _xr(xt)
    _ = xt_gather_f32(glue, x_addr, trees_address(rows), trees_address(cols), trees_address(out),
                      n_src, d_src, r, c)
    _ = rows
    _ = cols
    _ = out  # keep the owners alive through the native call above
    return out


comptime _SUB_COLS_SLOT = "trees_boost_sub_cols_v1"


def _sub_cols(member: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_trees_sub_cols`: a member's classes (the ensemble's codes) as int32.

    Built once per member classes (p3-trees): every predict rebuilt it per
    member (k `int` calls and a new Array). The record holds the classes
    object, its length and items by identity; any assignment or in-place
    edit of an exact list/tuple `classes_` changes the key and rebuilds.
    Other `classes_` types (an ndarray) are rebuilt on every call as before."""
    var b = trees_builtins()
    var classes = py_fields(member)["classes_"]
    var exact = py_type(classes) is b.list or py_type(classes) is b.tuple
    var key = Python.list(classes)
    if exact:
        _ = py_call(key.append, PythonObject(len(classes)))
        for i in range(len(classes)):  # driver-loop: over the member's k classes (identity record)
            _ = py_call(key.append, classes[i])
        var held = trees_side_get(_SUB_COLS_SLOT, member)
        if held is not None and trees_key_same(held[0], key):
            return held[1]
    var store = py_call(context["array_type"], PythonObject("i"), py_call(b.map, b.int, classes))
    var cols = classical_wrap_array(store, Python.tuple(len(classes)), "<i4", "C", context)
    if exact:
        _ = trees_side_put(_SUB_COLS_SLOT, member, Python.tuple(key, cols))
    return cols


# ---------------------------------------------------------------- members


def _clone(base: PythonObject, seed: Int, context: PythonObject) raises -> PythonObject:
    """`_trees_clone(base, random_state=seed)`."""
    return _clone_from(base, forest_get_params(base, context), seed, context)


def _clone_from(base: PythonObject, template: PythonObject, seed: Int, context: PythonObject) raises -> PythonObject:
    """`_clone` from `template`, the base's `forest_get_params` read once
    before a member loop (lane perf-sweep-trees, 2026-11-05: every round
    re-read the unchanged base's parameters). get_params maps names to the
    stored values by identity, so a shallow copy is the same dictionary."""
    var params = py_call(py_attr(template, "copy"))
    if py_contains(params, "random_state"):
        py_setitem(params, "random_state", _P(seed))
    return _new_member(py_type(base), params, context)


def _validated_clone(base: PythonObject, template: PythonObject, member_seed: Int, kind: String, memo: PythonObject,
                     context: PythonObject) raises -> PythonObject:
    """`_clone_from(base, template, member_seed)` already through
    `forest_refresh(kind)` and `forest_capture_mode`: the constructor checks
    run for the first member of a fit loop only (`memo`, an empty list the
    loop owns, keeps that member's validated fields); every later member
    copies them with its own seed (`_member_like`). A member fit that
    receives such a member skips its own refresh. Same fields, same values:
    no fit or predict changes."""
    if len(memo) == 0:
        var member = _clone_from(base, template, member_seed, context)
        var fields = forest_refresh(member, kind, context)
        _ = forest_capture_mode(fields, context)
        _ = py_call(memo.append, py_call(trees_builtins().dict, fields))
        return member
    return _member_like(py_type(base), memo[0], member_seed)


def _member_fit(member: PythonObject, X: PythonObject, y: PythonObject, sample_weight: PythonObject,
                context: PythonObject) raises:
    """`member.fit(X, y[, sample_weight=...])`."""
    _ = tree_public_fit(member, Python.tuple(X, y, sample_weight, PythonObject(False), PythonObject(None)), context)
    _fitted(member)


def _member_predict(member: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    return tree_args_predict(member, X, False, False, context)


def _member_codes(member: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`as_i32_c(member.predict(X))` of an AdaBoost member, whose classes are
    the ensemble's codes, without decoding and re-encoding (lane
    perf-trees-owed, 2026-11-06): the member's own class codes (int32, or
    int64 from the vote argmax) mapped through its classes. Classes 0..k-1
    in order (the usual case: every round sees every class) map to
    themselves: the codes are the answer (int64 narrowed once). Other exact
    int classes in int32 range go through one int32 gather. Anything else
    decodes as before. The int32 values are the decoded labels' in every case."""
    var pair = tree_args_predict(member, X, False, True, context)
    var codes = pair[1]
    var labels = classifier_label_list(pair[0], context)
    var k = len(labels)
    var int_t = trees_builtins().int
    var identity = k > 0
    var table = admitted_vector(max(k, 1), "<i4", context)
    var t = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=trees_address(table))
    for c in range(k):  # driver-loop: over the member's k classes
        var v = labels[c]
        if py_type(v) is not int_t or Bool(py=v < PythonObject(0)) or Bool(py=v > PythonObject(2147483647)):
            _ = table
            return _i32_codes(trees_decode_labels(pair[0], codes, context), context)
        var code = Int(py=v)
        t[c] = Int32(code)
        identity = identity and code == c
    _ = table  # keep the table alive through the writes above
    var n = Int(py=codes.size)
    var narrow = codes
    if String(codes.dtype) != "<i4":
        narrow = admitted_vector(n, "<i4", context)
        trees_cast(trees_address(codes), String(codes.dtype), trees_address(narrow), "<i4", n, context)
        # `codes` is the only owner of the argmax result here (`pair` ended
        # above): without this use it is released before the cast reads it.
        _ = codes  # keep the Python object alive through the native call above
        _ = narrow  # keep the Python object alive through the native call above
    if identity:
        return narrow
    var out = admitted_vector(n, "<i4", context)
    # THE BASE BINDING'S `gather_i32`, typed (audit lane ATB, wave 6): the base helper table's BH_GATHER_I32
    # (core/base_entry_table.mojo) runs the function the export `trees_helper(context, "gather_i32")` ran on the
    # same base binding (the device gather on the GPU one, the host gather with its sabotage arm on the host one),
    # with the GIL released as the export released it; the key is the one the bridge recorded at import, the entry
    # held per process (`base_helpers_key`). Was one boxed call by name with five Python ints.
    var nk = trees_keys()
    var bkey = base_helpers_key(py_item(context, nk[].k_trees_helpers))
    var table_at = trees_address(table)
    var narrow_at = trees_address(narrow)
    var out_at = trees_address(out)
    try:
        with GILReleased(Python()):
            _ = base_gather_i32(bkey, table_at, k, narrow_at, n, out_at)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = table
        _ = narrow
        raise released_error^
    _ = table  # keep the Python object alive through the native call above
    _ = narrow  # keep the Python object alive through the native call above
    _ = out  # keep the Python object alive through the native call above
    return out


def _member_proba(member: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    return tree_args_predict(member, X, True, False, context)


def _member_mode(member: PythonObject, context: PythonObject) raises -> String:
    """The tier a clone of `member` fits under (`_capture_fit_mode`)."""
    var mode = py_get(py_fields(member), "numeric_mode")
    if mode is None:
        mode = context["backend_fields"]["_DEFAULT_MODE"]
    return String(_check_mode(mode))


def _is_class(member: PythonObject, key: String, context: PythonObject) raises -> Bool:
    """`type(member) is <the connected class>` (exactly, no subclass)."""
    return py_type(member) is context[key]


struct Session(Movable):
    """An open forest data session (`ForestDataSession`) as plain values:
    the forest entry of the image that holds it (resolved once per ensemble
    fit), that image's capability bits and the handle (0: none). Every
    session operation is a typed call of that entry (core/forest_calls.mojo
    XF_SESSION_* / XF_FIT_SESSION / XF_ADA_OPEN / XF_FIT_ADA_ROUND)."""
    var key: EntryRef
    var caps: Int
    var handle: Int

    def __init__(out self, key: EntryRef, caps: Int, handle: Int):
        self.key = key.copy()
        self.caps = caps
        self.handle = handle

    def close(mut self) raises:
        if self.handle > 0:
            var handle = self.handle
            self.handle = 0
            xf_session_close(self.key, handle)


def _no_session() -> Session:
    return Session(entry_ref_unresolved(), 0, 0)


# TOMBSTONE: MOJOLEARN_TE_ADA_SESSION_OFF / MOJOLEARN_IDN_ADA_SESSION_OFF and the MOJOLEARN_FOREST_SESSION run-time
# choice (escapes from the AdaBoost data session: off sent a GPU tree member back to the per-round host path) deleted
# 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ADA_SESSION_OFF.patch


def _member_session(member: PythonObject, x: AdmittedXView, row_major: Bool, choice: String,
                    context: PythonObject) raises -> Session:
    """`_trees_member_session`: the data session for the member fits of one
    ensemble on the forest binding a clone of `member` resolves (handle 0:
    the binary has no session entry). It stands in for every member's finite
    scan of X: the session open tests the words it uploads (NaN and
    infinity, on the device; the host column in its parallel scan) and is
    refused with TREES_NONFINITE. `choice` is 'exact' or 'share'
    (`_ada_session_choice`)."""
    # TOMBSTONE: A8C_BOOST_HOST_FINITE_SCAN (removed: superseded by the session open's device test) deleted 2026-11-09 by aef0ae764d; code recoverable at aef0ae764d^.
    # Restore: git apply experiments/removed/A8C_BOOST_HOST_FINITE_SCAN.patch
    # (the host scan of X before the open, an O(n d) pass the session's own
    # device scan repeats; `x_finite` went with it. A binary without a
    # session entry leaves each member fit to test X, its forest door.)
    var mode = _member_mode(member, context)
    var key = forest_key(trees_table(context, mode, "_mojolearn_rf"))
    var caps = xf_caps(key)
    if (caps & XF_CAP_SESSION) == 0:
        return Session(key, caps, 0)
    var share = choice == "share" and mode == "fast"
    var handle = 0
    try:
        handle = xf_session_open(key, x.address, x.rows, x.cols, row_major, share)
    except error:
        if TREES_NONFINITE in String(error):
            raise Error(TREES_NONFINITE)
        raise error^
    return Session(key, caps, handle)


def _switches(xt: PythonObject) raises -> Int:
    """The x_trees image's compile-time fast switch word, typed (audit lane ATB, wave 6): the glue operation
    XT_FAST_SWITCHES of the image's own glue entry, which answers the `XTREES_FAST_SWITCHES` the by-name export
    `x_trees_fast_switches` returned (every x_trees build registers it, so its "None: 0" arm never ran). Once per
    AdaBoost fit; the fit resolved the same glue entry before (`_normalized_weights`), so a binary without a native
    entry table is refused there first, as before."""
    return xt_fast_switches(_xr(xt))


def _ada_session_choice(fields: PythonObject, xt: PythonObject, context: PythonObject) raises -> String:
    """The AdaBoost members' forest data session: 'share' (later members
    reuse the first member's quantile tables) in a FAST + Apple build with
    MOJOLEARN_TE_ADA_SESSION_SHARE, else 'exact'. Every best-splitter tree
    member fits through it, so a GPU binary runs every round on the device
    and the CPU column keeps its per-round steps."""
    return boost_ada_session_choice(_mode(fields, context), _switches(xt))


# ---------------------------------------------------------------- Bagging


def _count(v: PythonObject, total: Int, name: String, context: PythonObject) raises -> Int:
    """`_BaggingBase._count`."""
    # The reading and its refusals: one body with the META kind's admission (lane mf-refuse5).
    var reading = meta_count_reading(v, name, context)
    if reading.every:
        return total
    # RUN `boost_count_resolve` (lane w6-FW-TB): the truncated fraction and the refusal, typed.
    return boost_count_resolve(name, reading.integral, reading.count, reading.fraction, total)


def _bagging_batched_ok(fields: PythonObject, base: PythonObject, n_rows: Int, n: Int, n_feat: Int, d: Int,
                        sample_weight: PythonObject, context: PythonObject) raises -> Bool:
    """`_BaggingBase._batched_ok`: a bag of best-splitter decision trees over
    every feature, without weights or out-of-bag scoring, is one forest fit."""
    # TOMBSTONE: MOJOLEARN_TREES_FAST_HR2_BAGGING_MEMBERS (B arm loses: the per-member fit loop for a bag the forest fit admits; A/B abn9 NVIDIA L40S, 8 cells 3.84-13.71 arm/base, 0 faster) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
    # Restore: git apply experiments/removed/MOJOLEARN_TREES_FAST_HR2_BAGGING_MEMBERS.patch; record in docs/TOMBSTONES.md.
    if not _is_class(base, "trees_dt_classifier", context) and not _is_class(base, "trees_dt_regressor", context):
        return False
    var bf = py_fields(base)
    if not Bool(py=bf["splitter"] == PythonObject("best")) or py_get(bf, "max_leaf_nodes") is not None:
        return False
    if sample_weight is not None or _truthy(fields["oob_score"]) or _truthy(fields["bootstrap_features"]) or n_feat != d:
        return False
    if not _truthy(fields["bootstrap"]) and n_rows != n:
        return False
    if n_rows > n:
        return False  # the forest's max_samples is a fraction in (0, 1]: more rows than X has is the members' route
    return True


def _bagging_fit_batched(model: PythonObject, fields: PythonObject, xa: PythonObject, d: Int, y: PythonObject,
                         base: PythonObject, n_rows: Int, n: Int, seed: Int, device: PythonObject,
                         context: PythonObject) raises:
    """`_BaggingBase._fit_batched`: the members as one forest fit."""
    var bf = py_fields(base)
    var classifier = _is_class(base, "trees_dt_classifier", context)
    var bootstrap = _truthy(fields["bootstrap"])
    var common = Python.dict()
    py_setitem(common, "n_estimators", _int(fields["n_estimators"]))
    py_setitem(common, "criterion", bf["criterion"])
    py_setitem(common, "max_depth", bf["max_depth"])
    py_setitem(common, "min_samples_split", bf["min_samples_split"])
    py_setitem(common, "min_samples_leaf", bf["min_samples_leaf"])
    py_setitem(common, "max_features", PythonObject(1.0) if bf["max_features"] is None else bf["max_features"])
    py_setitem(common, "min_impurity_decrease", bf["min_impurity_decrease"])
    py_setitem(common, "bootstrap", PythonObject(bootstrap))
    py_setitem(common, "max_samples", _F(boost_bag_fraction(n_rows, n)) if bootstrap else PythonObject(None))
    py_setitem(common, "random_state", _P(seed))
    if classifier:
        py_setitem(common, "n_bins", bf["n_bins"])
    else:
        py_setitem(common, "n_bins", _dt_tier_bins(bf, trees_table(context, _member_mode(base, context), "_mojolearn_rf")))
    py_setitem(common, "numeric_mode", py_get(bf, "numeric_mode"))
    py_setitem(common, "device", device)
    var forest = PythonObject(None)
    if classifier:
        py_setitem(common, "class_weight", bf["class_weight"])
        forest = _new_member(context["trees_rf_classifier"], common, context)
    else:
        forest = _new_member(context["trees_rf_regressor"], common, context)
    _member_fit(forest, xa, y, PythonObject(None), context)
    # The bag's loop record (lane alm-left): the one forest fit IS the loop
    # over the members (one tree each), so the bag reports the forest's own
    # `fit_loop_` (trees, ms), which its door stored from the image's words.
    # One dictionary read and one store per fit.
    var forest_loop = py_get(py_fields(forest), PythonObject("fit_loop_"))
    if forest_loop is None:
        _ = py_call(fields.pop, "fit_loop_", PythonObject(None))
    else:
        py_setitem(fields, PythonObject("fit_loop_"), forest_loop)
    py_setitem(fields, "_batched", Python.tuple(forest, base))
    py_setitem(fields, "_estimators", PythonObject(None))
    var xt = _xt(fields, context)
    var cols = _arange(xt, d, context)
    var trees = Int(py=_int(py_fields(forest)["_n_trees"]))
    var features = Python.list()
    for i in range(trees):  # driver-loop: over the member trees (one shared all-columns array)
        _ = py_call(features.append, cols)
    py_setitem(fields, "estimators_features_", features)
    py_setitem(fields, "_oob_rows", Python.list())
    py_setitem(fields, "n_features_in_", _P(d))


def _unseen_rows(xt: PythonObject, rows: PythonObject, n: Int, context: PythonObject) raises -> PythonObject:
    """`_BaggingBase._oob_of`: the rows a member never drew, ascending."""
    var out = admitted_vector(max(1, n), "<i4", context)
    var glue = _xr(xt)
    var k = xt_unseen_rows(glue, trees_address(rows), trees_address(out), len(rows), n)
    _ = rows
    _ = out  # keep the Python object alive through the native call above
    return _copy_i32(out, 0, k, context)


def _bagging_fit_bags(model: PythonObject, fields: PythonObject, X: PythonObject, y_all: PythonObject,
                      classifier: Bool, sample_weight: PythonObject, y_given: PythonObject,
                      context: PythonObject) raises -> Int:
    """`_BaggingBase._fit_bags`. Answers what the fit's out-of-bag outputs
    may rely on (_BAG_X_PROVEN | _BAG_STATES_HELD; 0: nothing). `y_given` (a
    regressor's y as the door was given it, None: none) is THE GIVEN y of a
    member whose kind reads it (lane mf-tail5), drawn with its rows."""
    var x = _x_f32(X, context)
    var n = x.rows
    var d = x.cols
    var xa = _as_array(x, Python.tuple(n, d), context)
    var seed = _seed(fields["random_state"], context)
    var bootstrap = _truthy(fields["bootstrap"])
    # max_samples as scikit-learn 1.9.1 resolves it (core/bag_draws.mojo
    # `bag_rows_count`): a float of a weighted fit is a fraction of
    # sum(sample_weight), resolved once the weights are admitted, below (the
    # batched route takes no weights).
    var rows_reading = meta_count_reading(fields["max_samples"], "max_samples", context)
    var weighted_fraction = sample_weight is not None and not rows_reading.integral and not rows_reading.every
    var n_rows = 0
    if not weighted_fraction:
        n_rows = bag_rows_count(rows_reading.every, rows_reading.integral, rows_reading.count, rows_reading.fraction,
                                n, Float64(n), bootstrap)
    var n_feat = _count(fields["max_features"], d, "max_features", context)
    var base = fields["estimator"]
    if base is None:
        base = _new_member(context["trees_dt_classifier" if classifier else "trees_dt_regressor"], Python.dict(), context)
    var owner = "BaggingClassifier" if classifier else "BaggingRegressor"
    _require_tree(base, owner, context)
    var device = boost_member_device(fields, base, owner)
    if _bagging_batched_ok(fields, base, n_rows, n, n_feat, d, sample_weight, context):
        _bagging_fit_batched(model, fields, xa, d, y_all, base, n_rows, n, seed, device, context)
        return 0
    var sw: Optional[AdmittedX] = None
    if sample_weight is not None:
        sw = admit_weight_words(sample_weight, n, context)
    var xt = _xt(fields, context)
    # THE DRAW WEIGHTS (core/bag_draws.mojo): the caller's sample_weight only
    # drives the row draw (scikit-learn 1.9.1 _bagging.py:82-93); a member
    # that takes sample_weight is handed the draw's counts, never it.
    var bw = BagWeights()
    if sw:
        bw = bag_weights(sw.value().address, n)
        if weighted_fraction:
            n_rows = bag_rows_count(False, False, 0, rows_reading.fraction, n, bw.total, bootstrap)
    var members = Python.list()
    var features = Python.list()
    var oob_rows = Python.list()
    py_setitem(fields, "_estimators", members)
    py_setitem(fields, "_batched", PythonObject(None))
    py_setitem(fields, "estimators_features_", features)
    py_setitem(fields, "_oob_rows", oob_rows)
    var bootstrap_features = _truthy(fields["bootstrap_features"])
    var oob = _truthy(fields["oob_score"])
    var all_rows = n_rows == n and not bootstrap
    var all_cols = n_feat == d and not bootstrap_features
    var count = Int(py=_int(fields["n_estimators"]))
    var template = forest_get_params(base, context) if count > 0 else Python.dict()
    py_setitem(template, "device", device)
    # NATIVE MEMBERS (core/member_abi.mojo, bindings/member_set_door.mojo):
    # every member is fitted without its fit door, in waves of independent
    # members run in parallel with the GIL released (wave width: the host
    # cores for a CPU route, one on a GPU). A wave holds its own draws; each
    # worker gathers its drawn block (or hands the draw over as an index view
    # when the family reads one); a member over every row and column reads X
    # by view. NO FIT DOOR IS LEFT (lane mf-del8, 2026-11-23: the loop that
    # fitted a member the set did not take, and every member after it,
    # through its fit door (`_member_fit`, which now serves only the batched
    # route's one forest) is deleted): a member the set does not take is
    # refused before any fit of its wave in its refuser's words
    # (`member_set_admit_or_raise`), a member's refused fit or publication
    # raises its own words. Same seeds, same member order.
    # THE MEMBER'S ROWS (lane w3f3-h, scikit-learn 1.9.1 _bagging.py:164-178):
    # a member whose kind takes sample_weight (every tree member but the
    # RandomForestRegressor with oob_score) is fitted on EVERY row and the
    # whole y with the draw's counts as its weights (`bag_counts_units`), so its
    # classes_ is every class, as the batched route's trees; a member that
    # takes none is fitted on the gathered draw, unweighted.
    var done = 0
    var b = trees_builtins()
    var n_classes = len(fields["classes_"]) if classifier else 0
    var codes = py_call(b.list, py_call(b.range, PythonObject(n_classes))) if classifier else PythonObject(None)
    var jobs = native_unit_jobs(fields["n_jobs"], "Bagging")
    # WHO REFUSES A NON-FINITE X OR y. X (and a regressor's targets) reach
    # this door untested. A member whose kind tests its rows
    # (`member_set_tests`, MEMBER_CAN_TEST_ROWS) refuses them in its own fit,
    # from the pass its kernel already makes: no host scan here. Any other
    # member (the tree families today) reads admitted words: X and a
    # regressor's targets are proven by one host scan when the first such
    # member is admitted, and refused before any fit in the forest door's
    # own words (TREES_NONFINITE for X; scikit-learn's check_array words for
    # y), which its fit door raised before (lane mf-del8).
    var proven = False
    # Whether `xa` is the object that owns the set's X words (read once per fit:
    # the resident scope's pin, below).
    var xa_owns = trees_address(xa) == x.address
    # Every member so far was fitted natively on the CPU route and kept its
    # fitted state (the out-of-bag outputs then read held states: all hits).
    var kept = True
    # THE GIVEN y (lane mf-tail5): a view of a regressor's y as given, read once.
    var given = MemberMatrix()
    if not classifier:
        given = member_given_y(y_given, n, 1, context["array_class"])
    var y_address = trees_address(y_all)
    # Whether the members' kind takes sample_weight: asked ONCE per fit of a
    # probe clone (`member_set_reads_weights`), never per member.
    var by_weight = True
    # The wave width: the host cores for a CPU route, else one (the probe's
    # answer; every member is a clone of the same base on the same route).
    var wave_width = 1
    if count > 0:
        var probe = MemberSet(x.address, n, d, MEMBER_I32 if classifier else MEMBER_F32, MEMBER_I32)
        var probe_w = List[Float32](length=1, fill=1.0)
        try:
            member_set_admit_or_raise(probe, _clone_from(base, template, _sub_seed(seed, 0), context), y_address,
                                      Int(probe_w.unsafe_ptr()), 0, 0, 0, 0, n_classes, context, b)
            by_weight = member_set_reads_weights(probe, 0)
            wave_width = max(1, member_set_width(probe))
        finally:
            member_set_release(probe)
        _ = len(probe_w)
    # The bag's loop record (lane alm-left, 2026-11-24; core/fit_loop_clock.mojo):
    # read once immediately before the first wave and once after the last
    # wave is published; the iterations are the members the waves fitted
    # (`done`, the sets' own counts). Nothing is read inside the loop; every
    # member's fit has returned (and a device member has read its results
    # back) before its wave is published. Measurement only: no bit changes.
    var loop_start = fit_loop_start()
    while done < count:  # driver-loop: over the waves of member estimators
        var set = MemberSet(x.address, n, d, MEMBER_I32 if classifier else MEMBER_F32, MEMBER_I32)
        set.run.cap = jobs
        # A member on a CPU route keeps its fitted state: this door's
        # predicts read it there (`_bagging_held`), so the first predict
        # imports nothing. On a GPU route the members predict from the staged
        # device copy of X through their doors and the states are freed.
        set.adopt = True
        set.adopt_trees = True
        # Every member that takes weights reads the whole y, which holds every
        # class: the set's class-cover pass would find nothing to refuse. A
        # gathered classifier draw keeps the pass (a draw lacking a class is
        # refused in the set's words).
        set.run.skip_lacking = classifier and by_weight
        # The members' count weights (n words each), read through the fits
        # and kept to the wave's end (THE LIFETIME RULE, below).
        var unit_counts = List[List[Float32]]()
        var counts_at = List[Int]()
        var counts_draw = List[Int]()
        var counts_n = List[Int]()
        var wave_labels = Python.list()
        var wave_rows = Python.list()
        var wave_cols = Python.list()
        var end = min(count, done + wave_width)
        # THE WAVE'S DRAWS (core/bag_draws.mojo `bag_draw_units`): each
        # member's row and feature arrays, then every member's draws on the
        # host cores (independent units; member k: streams 2k and 2k + 1).
        var rows_at = List[Int](capacity=end - done)
        var cols_at = List[Int](capacity=end - done)
        for k in range(done, end):  # driver-loop: over this wave's members (their draw arrays)
            var rows = _arange(xt, n, context) if all_rows else admitted_vector(max(n_rows, 1), "<i4", context)
            var cols = _arange(xt, d, context) if all_cols else admitted_vector(max(n_feat, 1), "<i4", context)
            rows_at.append(0 if all_rows else trees_address(rows))
            cols_at.append(0 if all_cols else trees_address(cols))
            _ = py_call(wave_rows.append, rows)
            _ = py_call(wave_cols.append, cols)
        bag_draw_units(rows_at, cols_at, done, bw, Bool(sw), n, n_rows, bootstrap, d, n_feat, bootstrap_features,
                       seed)
        _ = wave_rows  # the draws were written into these arrays above
        _ = wave_cols
        var k = done
        while k < end:  # driver-loop: over this wave's members (admission)
            var rows = wave_rows[k - done]
            var cols = wave_cols[k - done]
            var member = _clone_from(base, template, _sub_seed(seed, k), context)
            var unit_w = 0
            var row_draw = 0 if all_rows else trees_address(rows)
            var row_count = 0 if all_rows else n_rows
            if by_weight and not all_rows:
                # every row, weighted by the draw's counts (a draw of every
                # row without replacement: all ones, no weights)
                unit_counts.append(List[Float32](length=max(n, 1), fill=0.0))
                unit_w = Int(unit_counts[len(unit_counts) - 1].unsafe_ptr())
                counts_at.append(unit_w)
                counts_draw.append(row_draw)
                counts_n.append(n_rows)
                row_draw = 0
                row_count = 0
            member_set_admit_or_raise(set, member, y_address, unit_w, row_draw, row_count,
                                      0 if all_cols else trees_address(cols), 0 if all_cols else n_feat,
                                      n_classes, context, b)
            _ = rows  # the draw arrays whose addresses the admission recorded (also held by wave_rows)
            _ = cols
            _ = py_call(wave_labels.append, codes)
            if given.given() and member_set_reads_given(set):
                member_set_given(set, given.data, given.dtype)
            # Inside `resident()` a member that reads a scope keeps X on the
            # device across the bags (bindings/member_set_door.mojo, THE
            # RESIDENT SCOPE). Only when `xa` is the object that owns the
            # set's X words; a scope read that raises raises its own doors'
            # words (nothing of the wave is fitted).
            if xa_owns:
                member_set_resident(set, xa, context)
            # THE PER-INPUT PINS (bindings/member_set_door.mojo
            # `member_set_resident_inputs`): `y_all` owns the words every
            # member reads as y; a member's weights are its own draw counts
            # (a native list, nothing to pin).
            member_set_resident_inputs(set, y_all, PythonObject(None), context)
            if not proven and not member_set_tests(set, k - done):
                if not trees_finite_f32(x.address, n * d):
                    raise Error(TREES_NONFINITE)
                if not classifier and not trees_finite_f32(y_address, n):
                    admitted_finite_refuse(1, owner, "y")
                _ = y_all  # keep the Python object alive through the scans above
                proven = True
            k += 1
        # The wave's count weights, its units on the host cores (the draws
        # are this wave's `wave_rows`, alive to the wave's end).
        if len(counts_at) > 0:
            bag_counts_units(counts_at, counts_draw, counts_n, n, 0)
        # A member that refuses its fit publishes nothing: every state of the
        # wave is released and its own words are raised.
        member_set_run(set)
        _ = x  # keep the admitted X alive through the member fits above
        _ = y_all
        _ = len(unit_counts)  # the members read their count weights through the fits above
        _ = wave_rows
        _ = wave_cols
        try:
            for i in range(set.count()):  # driver-loop: over this wave's fitted members (publication)
                _ = py_call(members.append, member_set_pack(set, i, wave_labels[i], b))
                _ = py_call(features.append, wave_cols[i])
                if oob:
                    _ = py_call(oob_rows.append, _unseen_rows(xt, wave_rows[i], n, context))
            # This wave's fit notices, once the whole wave is published.
            member_set_notices(set)
        finally:
            member_set_release(set)  # a failing publication leaves no state behind
            # THE LIFETIME RULE (core/member_abi.mojo): X, the targets, the
            # weights and this wave's draws were handed to the members' fits
            # and live until every state of the wave was packed (exported,
            # and made to own its rows when adopted) or released: to here. A
            # borrowing member read its count weights again at its pack.
            _ = x
            _ = y_all
            _ = wave_rows
            _ = wave_cols
            _ = len(unit_counts)
        kept = kept and set.kept_all and member_set_host(set)
        done += set.count()
        _ = set.count()
    var loop = fit_loop_stop(loop_start, done)
    forest_fit_loop_store(fields, loop.iterations, loop.loop_ns)
    py_setitem(fields, "n_features_in_", _P(d))
    _ = x^
    if sample_weight is not None and not bootstrap:
        # scikit-learn 1.9.1's UserWarning (_bagging.py:380-384), the PACK's notice
        var notice = List[Float64]()
        member_notice_add(notice, MEMBER_NOTICE_BAG_NO_BOOTSTRAP, 1.0 if classifier else 0.0)
        member_fit_notices_raise(notice, context)
    var word = 0
    if count > 0:
        if proven:
            word |= _BAG_X_PROVEN
        if kept:
            word |= _BAG_STATES_HELD
    return word


#: `_bagging_fit_bags`' answer, for the out-of-bag outputs of the same fit:
#: the fit's host scan found X finite; every member holds its fitted state
#: on the CPU route (it was fitted natively and kept it).
comptime _BAG_X_PROVEN = 1
comptime _BAG_STATES_HELD = 2


def _bagging_fitted(fields: PythonObject) raises -> Bool:
    return py_get(fields, "_batched") is not None or py_get(fields, "_estimators") is not None


def _bagging_x(fields: PythonObject, X: PythonObject, context: PythonObject) raises -> AdmittedX:
    """`_BaggingBase._check_X`."""
    if not _bagging_fitted(fields):
        raise Error("RuntimeError: this estimator is not fitted yet")
    var x = _x_f32(X, context)
    var fitted = Int(py=_int(fields["n_features_in_"]))
    trees_check_features(x.cols, fitted)
    return x^


def _all_columns(cols: PythonObject, d: Int) raises -> Bool:
    """`cols.tolist() == list(range(d))`: UNPACK (the length, the address read
    once), then the Python-free compare (xtrees/trees_meta_vote_run.mojo
    `bag_columns_all`, lane w6-FW-TB: the loop that was here, unchanged)."""
    var count = len(cols)
    if count != d:
        return False
    var every = bag_columns_all(trees_address(cols), count, d)
    _ = cols  # keep the Python object alive through the reads above
    return every


def _sub_x(xt: PythonObject, x: AdmittedXView, xa: PythonObject, cols: PythonObject, rows_all: PythonObject,
           context: PythonObject) raises -> PythonObject:
    """`_BaggingBase._sub_X`."""
    if _all_columns(cols, x.cols):
        return xa
    return _gather(xt, x.address, x.rows, x.cols, rows_all, cols, context)


def _members(fields: PythonObject) raises -> PythonObject:
    """The fitted member list (`estimators_`) of the per-member path."""
    return fields["_estimators"]


def _bagging_held(members: PythonObject, staged: PythonObject, context: PythonObject) -> Bool:
    """True when this prediction's members may predict through the member
    states they hold (`_bag_unpack`) and not through their doors: no
    device copy of X is staged for them (`staged` empty: a CPU route, or a
    binary that cannot stage; with one staged the doors read it and a member
    call would upload X once per member) and the member class carries a
    member mark. One class-plan read per public prediction."""
    try:
        if len(staged) != 0 or len(members) == 0:
            return False
        return member_marked(members[0], context)
    except:
        return False


struct _BagUnpack(Movable):
    """What `_bag_unpack` read for one Bagging operation (lane bm-meta-3,
    2026-11-23): the typed members (a native member's plan by address into
    `opened`, else its door's float32 block), each member's rows (`xs`,
    `ns` x `ds`; `oobs`: its out-of-bag row numbers, OOB only), and the
    Python owners of the row blocks, class columns and door blocks."""
    var members: List[VoteMember]
    var opened: List[MemberHeldCall]
    var keep: PythonObject
    var rows: PythonObject
    var subs: PythonObject
    var xs: List[Int]
    var ns: List[Int]
    var ds: List[Int]
    var oobs: List[Int]
    var native: Int

    def __init__(out self) raises:
        self.members = List[VoteMember]()
        self.opened = List[MemberHeldCall]()
        self.keep = Python.list()
        self.rows = Python.list()
        self.subs = Python.list()
        self.xs = List[Int]()
        self.ns = List[Int]()
        self.ds = List[Int]()
        self.oobs = List[Int]()
        self.native = 0


def _bag_close(mut got: _BagUnpack):
    for i in range(len(got.opened)):  # driver-loop: over the opened native members
        member_held_close(got.opened[i])


def _bag_door(member: PythonObject, xs: PythonObject, classifier: Bool, sub: PythonObject, name: String,
              keep: PythonObject, answer: PythonObject, context: PythonObject) raises -> VoteMember:
    """One member's float32 block from its own door (`_member_proba` /
    `_member_predict`, which raise the estimator's own words), or from the
    Array its held state already wrote (`answer`), admitted as before; its
    owners kept in `keep`."""
    if classifier:
        var p = admit_f32(answer if answer is not None else _member_proba(member, xs, context), 2,
                          "sub-estimator output", context, finite=False)
        _ = py_call(keep.append, p.array)
        var got = VoteMember(p.address, Int(py=sub.shape[0]), trees_address(sub), 1.0)
        _ = p^
        return got
    var p = admit_f32(answer if answer is not None else _member_predict(member, xs, context), 1, name, context,
                      finite=False)
    _ = py_call(keep.append, p.array)
    var got = VoteMember(p.address, 1, 0, 1.0)
    _ = p^
    return got


def bag_member_open(member: PythonObject, sub: PythonObject, operation: Int, classifier: Bool,
                    context: PythonObject) raises -> MemberHeldCall:
    """THE X-FREE MEMBER UNPACK of one Bagging member (lane mf-shap3, 2026-11-23; `_bag_unpack` and Kernel /
    Permutation SHAP): its `operation` opened on the state it holds, at the width the ensemble reads (a
    classifier: its class count, `sub` its class codes; a regressor: one column). Reads no rows: the caller
    proves them and closes it with `member_held_close`."""
    var width = Int(py=sub.shape[0]) if classifier else 1
    return member_held_open(member, operation, classifier, width, False, context, trees_builtins())


def bag_member_columns(cols: PythonObject, d: Int) raises -> Int:
    """X-FREE UNPACK of one Bagging member's feature subset (lane mf-shap3, 2026-11-23; `_BaggingBase._sub_X`'s
    rule): 0 when it takes every one of the `d` columns in order (it reads the rows themselves), else the
    address of its int32 column numbers (the caller keeps `cols` alive)."""
    if _all_columns(cols, d):
        return 0
    return trees_address(cols)


def _bag_unpack(members: PythonObject, blocks: PythonObject, oob_rows: PythonObject, classifier: Bool,
                operation: Int, var held: Bool, var proven: Int, host_only: Bool, name: String, x_address: Int,
                x_words: Int, context: PythonObject) raises -> _BagUnpack:
    """UNPACK of a Bagging predict or OOB pass. `blocks[i]`: member i's rows
    (float32 C-order Array; None for a member with no out-of-bag rows,
    which is skipped). While `held`, each member is opened on the state it
    holds (`member_held_open`); THE OLD ROUTE RULE, kept: the first member
    not served (not of a published family, a GPU route under `host_only`,
    rows not proven) ends the native route, and it and every member after
    it take their doors. WHO PROVES THE ROWS: a kind that tests its rows
    refuses a non-finite one itself; for any other the whole admitted X
    (`x_address`, `x_words`) is scanned ONCE, at the first such member
    (`proven`: 0 not known, 1 finite, -1 not). A served member whose kind
    needs the GIL answers here, with the GIL held, as before."""
    var got = _BagUnpack()
    got.rows = blocks
    try:
        for i in range(len(members)):  # driver-loop: over the member estimators (admission, once each)
            var member = members[i]
            var xs = blocks[i]
            if xs is None:
                _ = py_call(got.subs.append, PythonObject(None))
                got.xs.append(0)
                got.ns.append(0)
                got.ds.append(0)
                got.oobs.append(0 if oob_rows is None else trees_address(oob_rows[i]))
                got.members.append(VoteMember(0, 0, 0, 1.0))
                continue
            var sub = _sub_cols(member, context) if classifier else PythonObject(None)
            _ = py_call(got.subs.append, sub)
            var m = Int(py=xs.shape[0])
            var d = Int(py=xs.shape[1])
            got.xs.append(trees_address(xs))
            got.ns.append(m)
            got.ds.append(d)
            got.oobs.append(0 if oob_rows is None else trees_address(oob_rows[i]))
            if held:
                var opened = bag_member_open(member, sub, operation, classifier, context)
                var served = opened.served and (opened.host or not host_only)
                if served and not opened.tests and proven == 0:
                    try:
                        proven = 1 if trees_finite_f32(x_address, x_words) else -1
                    except:
                        served = False
                served = served and (opened.tests or proven == 1)
                if served and opened.gil_free:
                    got.members.append(VoteMember(len(got.opened), opened.held.state, operation, opened.cols,
                                                  opened.dtype, trees_address(sub) if classifier else 0, 1.0))
                    got.native += 1
                    got.opened.append(opened^)
                    continue
                var answer = PythonObject(None)
                if served:
                    try:
                        answer = member_held_run(opened, trees_address(xs), m, d, context)
                    except:
                        answer = PythonObject(None)
                member_held_close(opened)
                held = answer is not None
                got.members.append(_bag_door(member, xs, classifier, sub, name, got.keep, answer, context))
                continue
            got.members.append(_bag_door(member, xs, classifier, sub, name, got.keep, PythonObject(None), context))
        # The native members' plans by address, now that `got.opened` is final.
        for i in range(len(got.members)):  # driver-loop: over members
            if got.members[i].native:
                got.members[i].plan = Int(UnsafePointer(to=got.opened[got.members[i].plan].held.plan))
    except e:
        _bag_close(got)
        raise e^
    return got^


def _bag_refused(mut got: _BagUnpack, refused: Int, members: PythonObject, classifier: Bool, name: String,
                 context: PythonObject) raises:
    """The fallback rule after a native member refused in RUN: it and every
    native member after it take their doors (the old route ended at the
    first member not served), which raise the estimator's own words."""
    for j in range(refused, len(got.members)):  # driver-loop: over the members from the refusing one
        if got.members[j].native:
            got.members[j] = _bag_door(members[j], got.rows[j], classifier, got.subs[j], name, got.keep,
                                       PythonObject(None), context)
            got.native -= 1


def _bag_predict(members: PythonObject, blocks: PythonObject, classifier: Bool, held: Bool, x: AdmittedXView,
                 glue: EntryRef, k: Int, acc: Int, context: PythonObject) raises:
    """UNPACK `_bag_unpack`, RUN `bag_predict_run` (the GIL released when a
    member is native), the fallback rule on a refusal."""
    var name = String("sub-estimator output")
    var got = _bag_unpack(members, blocks, PythonObject(None), classifier,
                          MEMBER_OP_PREDICT_PROBA if classifier else MEMBER_OP_PREDICT, held, 0, False, name,
                          x.address, x.rows * x.cols, context)
    try:
        var start = 0
        while True:  # driver-loop: over refusals (at most one round per native member)
            var refused = VOTE_ALL_ANSWERED
            if got.native > 0:
                with GILReleased(Python()):
                    refused = bag_predict_run(glue, got.members, got.xs, got.ds, x.rows, k, classifier, acc, start)
            else:
                refused = bag_predict_run(glue, got.members, got.xs, got.ds, x.rows, k, classifier, acc, start)
            if refused == VOTE_ALL_ANSWERED:
                break
            _bag_refused(got, refused, members, classifier, name, context)
            start = refused
    except e:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = got
        _bag_close(got)
        raise e^
    _bag_close(got)
    _ = got.keep  # the door blocks are read through RUN
    _ = got.rows  # the row blocks are read through RUN
    _ = got.subs


def _bagging_oob_outputs(xt: PythonObject, fields: PythonObject, x: AdmittedXView, k: Int, classifier: Bool,
                         fit_word: Int, context: PythonObject) raises -> PythonObject:
    """`_BaggingBase._oob_outputs`: each member's output on its out-of-bag
    rows, added in member order; (sums, counts).

    `fit_word`: `_bagging_fit_bags`' answer for this fit. When every member
    holds its fitted state on the CPU route (_BAG_STATES_HELD) each member
    predicts its out-of-bag rows through that state (one member call in
    RUN) and not through its predict door; the first member not served ends
    the native route for the rest. X's finite proof is the fit's own
    (_BAG_X_PROVEN: no second scan); a member kind that tests its rows needs
    none. Any other fit (a door-fitted member, a GPU route, a state not
    kept) keeps the doors: a held call there would import every member's
    state first. Lane bm-meta-3 (2026-11-23): UNPACK (the gathers, the
    member opens) `_bag_unpack`, RUN `bag_oob_run`, no Python."""
    var n = x.rows
    var acc = admitted_vector(n * k, "<f8", context)  # zero-filled: `_class_major([0.0])` without its fill program
    var counts = admitted_vector(n, "<i4", context)
    var members = _members(fields)
    var features = fields["estimators_features_"]
    var oob_rows = fields["_oob_rows"]
    var held = (fit_word & _BAG_STATES_HELD) != 0 and _bagging_held(members, Python.list(), context)
    var proven = 1 if (fit_word & _BAG_X_PROVEN) != 0 else 0
    var blocks = Python.list()
    for i in range(len(members)):  # driver-loop: over the member estimators (their out-of-bag rows)
        var oob = oob_rows[i]
        if len(oob) == 0:
            _ = py_call(blocks.append, PythonObject(None))
        else:
            _ = py_call(blocks.append, _gather(xt, x.address, n, x.cols, oob, features[i], context))
    var name = String("prediction")
    var got = _bag_unpack(members, blocks, oob_rows, classifier,
                          MEMBER_OP_PREDICT_PROBA if classifier else MEMBER_OP_PREDICT, held, proven, True, name,
                          x.address, n * x.cols, context)
    var glue = _xr(xt)
    # the addresses are read here, with the GIL held: inside GILReleased the trees_address calls ran Python
    # without the GIL (_PyMem_DebugMalloc in Bagging OOB fit; nn-integrate, lane bm-meta-3's RUN)
    var acc_at = trees_address(acc)
    var counts_at = trees_address(counts)
    try:
        var start = 0
        while True:  # driver-loop: over refusals (at most one round per native member)
            var refused = VOTE_ALL_ANSWERED
            if got.native > 0:
                with GILReleased(Python()):
                    refused = bag_oob_run(glue, got.members, got.xs, got.ns, got.ds, got.oobs, n, k, classifier,
                                          acc_at, counts_at, start)
            else:
                refused = bag_oob_run(glue, got.members, got.xs, got.ns, got.ds, got.oobs, n, k, classifier,
                                      acc_at, counts_at, start)
            if refused == VOTE_ALL_ANSWERED:
                break
            _bag_refused(got, refused, members, classifier, name, context)
            start = refused
    except e:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = acc
        _ = blocks
        _ = members
        _ = got
        _ = oob_rows
        _ = counts
        _bag_close(got)
        raise e^
    _bag_close(got)
    _ = got.keep  # the door blocks are read through RUN
    _ = got.rows  # the row blocks are read through RUN
    _ = got.subs
    _ = oob_rows  # the out-of-bag row numbers are read through RUN
    _ = acc
    _ = counts
    return Python.tuple(acc, counts)


# NOT ON THE META MEMBER YET (lane w6-FW-TB, 2026-12-04): the META kind (core/ensemble_member.mojo `_fit_bag`) runs
# this fit's draws, waves and out-of-bag pass in core, but a public fit switched to it would pay more: its PACK lists
# no unit for THE NESTED ADOPTION (providers/python/member_ensemble_boundary_door.mojo `_unit_pack`, Bagging's
# `_pack_member(...)` with no index), so on a CPU route every member would import its state again at the first
# predict (this fit's member sets adopt them: `set.adopt_trees`), and it writes no `fit_loop_`. The draws, the
# out-of-bag sums and scores and the members' combination are Python-free RUNs (core/bag_draws.mojo,
# xtrees/trees_meta_vote_run.mojo); this door drives the members.
def bagging_fit(model: PythonObject, args: PythonObject, classifier: Bool, context: PythonObject) raises -> PythonObject:
    """BaggingClassifier/BaggingRegressor `fit`."""
    var fields = py_fields(model)
    _bagging_validate(fields, context)
    var X = args[0]
    var sample_weight = args[2]
    if classifier:
        var labels = trees_encode_labels(args[1], labels_scope(model, context))
        py_setitem(fields, "classes_", labels.classes)
        var k = len(labels.classes)
        py_setitem(fields, "n_classes_", _P(k))
        if k < 2:
            raise Error("y has fewer than 2 classes")
        var fit_word = _bagging_fit_bags(model, fields, X, labels.codes, True, sample_weight, PythonObject(None), context)
        if _truthy(fields["oob_score"]):
            # `BaggingClassifier._set_oob_score`
            var xt = _xt(fields, context)
            var glue = _xr(xt)
            var x = _x_f32(X, context)
            var n = x.rows
            var pair = _bagging_oob_outputs(xt, fields, x.view(), k, True, fit_word, context)
            var acc = pair[0]
            # RUN `bag_oob_classifier_finish`: normalize, argmax, hits.
            var pred = admitted_vector(n, "<i4", context)
            var hits = bag_oob_classifier_finish(glue, trees_address(acc), trees_address(labels.codes),
                                                 trees_address(pred), n, k)
            _ = acc  # keep the Python object alive through the native call above
            _ = pred  # keep the Python object alive through the native call above
            _ = labels  # the encoded-label owner outlives its raw-address read
            py_setitem(fields, "oob_decision_function_", trees_reshape(acc, Python.tuple(n, k), context))
            py_setitem(fields, "oob_score_", _F(bag_oob_accuracy(hits, n)))
        return model
    var y32 = admit_f32(args[1], 1, "y", context, finite=False)
    var y_array = _as_array(y32, Python.tuple(y32.rows), context)
    var fit_word = _bagging_fit_bags(model, fields, X, y_array, False, sample_weight, args[1], context)
    if _truthy(fields["oob_score"]):
        # `BaggingRegressor._set_oob_score`
        var xt = _xt(fields, context)
        var glue = _xr(xt)
        var x = _x_f32(X, context)
        var n = x.rows
        var pair = _bagging_oob_outputs(xt, fields, x.view(), 1, False, fit_word, context)
        _ = x  # owner pin: the view above reads its words
        var pred = admitted_vector(n, "<f8", context)
        # RUN `bag_oob_r2_run`: oob_prediction_ and the R2 sums.
        var r2 = bag_oob_r2_run(glue, trees_address(pair[0]), trees_address(pair[1]), trees_address(y_array),
                                trees_address(pred), n)
        # The tuple owns the accumulated predictions and counts. Extracting
        # their integer addresses does not retain either array through the
        # native call; releasing the tuple early corrupts its first rows.
        _ = pair
        _ = pred  # keep the Python object alive through the native call above
        _ = y_array  # keep the Python object alive through the native call above
        # RUN `bag_oob_r2_score`: the non-finite refusal (before any attribute is written, as before) and R2.
        var score = bag_oob_r2_score(r2)
        py_setitem(fields, "oob_prediction_", pred)
        py_setitem(fields, "oob_score_", _F(score))
    return model


def _bagging_proba(model: PythonObject, fields: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`BaggingClassifier.predict_proba`."""
    var x = _bagging_x(fields, X, context)
    var n = x.rows
    var k = Int(py=_int(fields["n_classes_"]))
    var xa = _as_array(x, Python.tuple(n, x.cols), context)
    var batched = py_get(fields, "_batched")
    if batched is not None:
        var proba = _member_proba(batched[0], xa, context)
        var out = admitted_array(Python.tuple(n, k), "<f8", context)
        trees_cast(trees_address(proba), "<f4", trees_address(out), "<f8", n * k, context)
        _ = out  # keep the Python object alive through the native call above
        _ = proba  # keep the Python object alive through the native call above
        return out
    var xt = _xt(fields, context)
    var acc = admitted_vector(n * k, "<f8", context)  # zero-filled: `_class_major([0.0])` without its fill program
    var rows_all = _arange(xt, n, context)
    var members = _members(fields)
    var features = fields["estimators_features_"]
    # One device copy of X for the full-width members (trees_staged_input).
    var staged = trees_stage_members(members, trees_address(xa), n, x.cols, context)
    # Members of a published family predict through the states they hold
    # when nothing is staged (`_bagging_held`, `_bag_unpack`). A
    # member that is not served ends the native route for this call: its
    # door, and the doors of the members after it, answer as before.
    var held = _bagging_held(members, staged, context)
    try:
        var blocks = Python.list()
        for i in range(len(members)):  # driver-loop: over the member estimators (their feature subsets)
            _ = py_call(blocks.append, _sub_x(xt, x.view(), xa, features[i], rows_all, context))
        # Lane bm-meta-3: UNPACK + RUN `bag_predict_run` (sums, then / m).
        _bag_predict(members, blocks, True, held, x.view(), _xr(xt), k, trees_address(acc), context)
    finally:
        trees_unstage(staged)
    _ = xa  # the rows are read through RUN
    _ = x
    return trees_reshape(acc, Python.tuple(n, k), context)


def bagging_predict_proba(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    return _bagging_proba(model, py_fields(model), args[0], context)


def bagging_codes(model: PythonObject, fields: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """BaggingClassifier's predicted class codes (int32), undecoded."""
    var p = _bagging_proba(model, fields, X, context)
    var n = Int(py=p.shape[0])
    var k = Int(py=_int(fields["n_classes_"]))
    return _argmax(_xt(fields, context), p, n, k, context)


def bagging_predict(model: PythonObject, args: PythonObject, classifier: Bool, context: PythonObject) raises -> PythonObject:
    """BaggingClassifier/BaggingRegressor `predict`."""
    var fields = py_fields(model)
    if classifier:
        return trees_decode_labels(fields["classes_"], bagging_codes(model, fields, args[0], context), context)
    var x = _bagging_x(fields, args[0], context)
    var n = x.rows
    var xa = _as_array(x, Python.tuple(n, x.cols), context)
    var batched = py_get(fields, "_batched")
    if batched is not None:
        var p = _f32_vector(_member_predict(batched[0], xa, context), context)
        var out = admitted_vector(n, "<f8", context)
        trees_cast(p.address, "<f4", trees_address(out), "<f8", n, context)
        _ = out  # keep the Python object alive through the native call above
        _ = p  # keep the Python object alive through the native call above
        return out
    var xt = _xt(fields, context)
    var acc = admitted_vector(n, "<f8", context)
    var rows_all = _arange(xt, n, context)
    var members = _members(fields)
    var features = fields["estimators_features_"]
    var staged = trees_stage_members(members, trees_address(xa), n, x.cols, context)
    # As `_bagging_proba`: members of a published family predict through the
    # states they hold when nothing is staged.
    var held = _bagging_held(members, staged, context)
    try:
        var blocks = Python.list()
        for i in range(len(members)):  # driver-loop: over the member estimators (their feature subsets)
            _ = py_call(blocks.append, _sub_x(xt, x.view(), xa, features[i], rows_all, context))
        # Lane bm-meta-3: UNPACK + RUN `bag_predict_run` (sums, then / m).
        _bag_predict(members, blocks, False, held, x.view(), _xr(xt), 1, trees_address(acc), context)
    finally:
        trees_unstage(staged)
    _ = xa  # the rows are read through RUN
    _ = x
    return acc


# --------------------------------------------------------------- AdaBoost


def _normalized_weights(xt: PythonObject, sample_weight: PythonObject, n: Int, context: PythonObject) raises -> PythonObject:
    """`_trees_normalized_weights_native`: uniform 1 / n, or the checked
    weights over their exactly rounded total (`x_trees_exact_sum`)."""
    if sample_weight is None:
        return _class_major(xt, Python.list(_F(boost_uniform_weight(n))), n, context)
    var sw = admit_weight_words(sample_weight, n, context)
    var out = admitted_vector(n + 1, "<f8", context)
    var flags = admitted_vector(8, "<i4", context)
    var glue = _xr(xt)
    var flags_at = trees_address(flags)
    _ = xt_exact_sum(glue, sw.address, trees_address(out), flags_at, n, 1)
    _ = out  # keep the Python object alive through the native call above
    _ = sw  # keep the Python object alive through the native call above
    # RUN `boost_weight_flags_words` (audit lane ATB): the refusals from the kernel's flag words, typed.
    boost_weight_flags_words(flags_at)
    _ = flags  # keep the Python object alive through the native call and the flag reads above
    var w = admitted_vector(n, "<f8", context)
    trees_cast(trees_address(out) + 8, "<f8", trees_address(w), "<f8", n, context)
    _ = w  # keep the Python object alive through the native call above
    _ = out  # keep the Python object alive through the native call above
    _ = sw^
    return w


def _colmajor(xt: PythonObject, x: AdmittedXView, context: PythonObject) raises -> AdmittedX:
    """`_trees_colmajor` of a C-order float32 X: the lane's transpose."""
    var out = admitted_array(Python.tuple(x.rows, x.cols), "<f4", context, "F")
    var glue = _xr(xt)
    _ = xt_transpose_f32(glue, x.address, trees_address(out), x.rows, x.cols)
    _ = out  # keep the Python object alive through the native call above
    var _keep_ret_out = admitted_words(out, trees_address(out), x.rows, x.cols, False)
    _ = out  # keep the Python object alive through the native call above
    return _keep_ret_out^


# ------------------------------------------------------------ AdaBoost fit
# Lane mf-ada (2026-11-23): `ada_fit` is UNPACK / RUN / PACK for a
# DecisionTreeClassifier (splitter='best') base and a squared-error
# DecisionTreeRegressor (splitter='best') base on an image with a data
# session: UNPACK `_ada_native` reads the base's configuration ONCE (the
# first member's validated fields: `forest_config`), the session, the
# class_weight rows and the predict route words into `AdaFitPlan`; RUN
# `ada_fit_run` (xtrees/trees_ada_fit_run.mojo) runs every round on typed
# values (the device rounds or the host rounds, the routes this door ran);
# PACK `_ada_pack` builds one member per kept round from its export handle.
# Before, every round built its request from the member's Python fields
# (`forest_fit_request`), stored its export into Python Arrays, predicted
# through the member's door and stepped on Python Arrays.
# Lane mf-ada2 (2026-11-23): every other tree base (RandomForest*,
# ExtraTrees*, a DecisionTree* with splitter='random' or another regression
# criterion) is UNPACK `_ada_members` (the base's native member admitted ONCE,
# with the caller's class rows and target checks; a random-splitter tree's
# inner forest), RUN `ada_fit_run`'s member rounds, PACK `_ada_member_pack`
# (`forest_member_pack_common` per kept round). The GIL is released around
# the whole RUN on both routes. Lane mf-oob3 (2026-11-23): a RandomForest*
# base with oob_score=True fits through the same member rounds (the forest
# member computes the out-of-bag outputs in each fit, parameter word 11, and
# `forest_member_pack_common` writes them).
# TOMBSTONE: _ada_door_rounds (the per-round member fit doors, Python Array
# steps and door predicts of the oob_score=True RandomForest base) and the
# helpers only it used (_w32, _f64_word, _scale; trees_stage_rounds in
# bindings/trees_staged_input_door.mojo) deleted 2026-11-23 by lane
# mf-oob3. Not an experiment arm: git revert of that commit restores them.
# TOMBSTONE: _ada_open / _ada_member_round / _ada_member_round_r2 / _member_fit_weighted /
# _member_fit_session_rows (the per-round Python requests, Python Array stores and member-door predicts of the
# DecisionTree* rounds) deleted 2026-11-23 by lane mf-ada: `ada_fit_run` runs those rounds on typed values. Not an
# experiment arm: git revert of that commit restores them.


def _ada_native_base(base: PythonObject, classifier: Bool, context: PythonObject) raises -> Bool:
    """The bases `ada_fit_run` fits: an exact DecisionTreeClassifier with
    splitter='best', or an exact DecisionTreeRegressor with splitter='best'
    and criterion 'squared_error' (or 'mse'), as the door's routes chose
    them before."""
    if classifier:
        return _is_class(base, "trees_dt_classifier", context) and Bool(
            py=py_fields(base)["splitter"] == PythonObject("best"))
    if not _is_class(base, "trees_dt_regressor", context):
        return False
    var bf = py_fields(base)
    var crit = bf["criterion"]
    return Bool(py=bf["splitter"] == PythonObject("best")) and (Bool(py=crit == PythonObject("squared_error"))
                                                                 or Bool(py=crit == PythonObject("mse")))


def _ada_loop_store(fields: PythonObject, result: AdaFitResult) raises:
    """PACK of the rounds' loop record as `fit_loop_ = (rounds, ms)` (lane
    alm-left): the rounds `ada_fit_run`'s loop ran and its time, Mojo values
    stored once per fit; no record removes the attribute."""
    var iterations = result.loop.iterations if result.loop.recorded else -1
    forest_fit_loop_store(fields, iterations, result.loop.loop_ns)


def _ada_pack(fields: PythonObject, base: PythonObject, template: PythonObject, kind: String, seed: Int,
              mut result: AdaFitResult, forest: EntryRef, d: Int, classes: PythonObject, k: Int, first: PythonObject,
              memo: PythonObject, context: PythonObject) raises:
    """PACK: one member per kept round, in round order (member j: a
    validated clone with `_sub_seed(seed, j)`, its export copied into the
    model Arrays, its classes for a classifier), and the three lists. Every
    handle is released, the ones not reached on a refusal too."""
    _ada_loop_store(fields, result)
    var members = fields["estimators_"]
    var alphas = fields["estimator_weights_"]
    var errors = fields["estimator_errors_"]
    var selection = forest_export_selection() if result.launched else String("into")
    var j = 0
    try:
        # No fit notices: a DecisionTree* (splitter='best') round's only notice
        # was the n_bins clamp, no longer raised (lane w3-fix-h, 2026-11-24).
        while j < len(result.handles):  # driver-loop: over the kept boosting rounds (one member each)
            var member = first if j == 0 else _validated_clone(base, template, _sub_seed(seed, j), kind, memo,
                                                               context)
            var handle = result.handles[j]
            result.handles[j] = 0
            j += 1
            # always releases the handle
            var arrays = forest_export_handle(forest, handle, selection, context)
            if k > 0:
                var mf = py_fields(member)
                py_setitem(mf, "classes_", classes)
                py_setitem(mf, "n_classes_", _P(k))
            _member_store(member, arrays, d)
            _report_engine(member, context)
            _fitted(member)
            _ = py_call(members.append, member)
            _ = py_call(alphas.append, _F(result.alphas[j - 1]))
            _ = py_call(errors.append, _F(result.errors[j - 1]))
    except error:
        var rest = List[Int]()
        for i in range(j, len(result.handles)):  # small-loop(the kept rounds not packed, error path only)
            rest.append(result.handles[i])
        ada_release_handles(forest, rest)
        raise error^


def _ada_native(fields: PythonObject, base: PythonObject, classifier: Bool, x: AdmittedX, xt: PythonObject,
                session: Session, xcm: Int, w: PythonObject, labels: Optional[TreesLabels], y: Int,
                device: PythonObject, seed: Int, m: Int, lr: Float64, context: PythonObject) raises:
    """UNPACK, RUN `ada_fit_run`, PACK of the DecisionTree* rounds. The
    caller owns `session` (closes it) and keeps X, the column-major X at
    `xcm` (classifier: the session's upload source, which the fit without a
    session reads), the labels or targets and `w` alive until this
    returns."""
    var n = x.rows
    var d = x.cols
    var kind = String("dt_classifier") if classifier else forest_kind(base, context)
    var template = forest_get_params(base, context)
    py_setitem(template, "device", device)
    var memo = Python.list()
    # The first round's member, validated once (lane ne2-b-members, N064):
    # its configuration is every round's (they differ only in the seed).
    var first = _validated_clone(base, template, _sub_seed(seed, 0), kind, memo, context)
    var f0 = py_fields(first)
    var config = forest_config(f0, f0["_cfg"], kind, False, context)
    var mode = forest_effective_mode(f0, context)
    var plan = AdaFitPlan(classifier, n, d, len(labels.value().classes) if classifier else 0, m, lr, seed, config^,
                          _xr(xt), session.key, session.caps, session.handle)
    plan.device_rounds = _ada_device_rounds(session)
    plan.fast = mode == "fast"
    plan.groves = _engine(f0, mode) == "parallel_groves"
    plan.squared = Int(py=context["trees_rf_tables"]["reg_criteria"]["squared_error"])
    plan.x = x.address
    plan.weights = trees_address(w)
    var provider = PythonObject(None)
    var cw_rows: Optional[AdmittedX] = None
    var classes = PythonObject(None)
    if classifier:
        ref encoded = labels.value()
        classes = encoded.classes
        plan.codes = trees_address(encoded.codes)
        var xtrees = trees_table(context, String(f0["_fit_numeric_mode"]), "_mojolearn_x_trees")
        cw_rows = trees_class_rows_only(py_get(f0, "class_weight"), encoded, xtrees, context)
        if cw_rows:
            plan.class_rows = cw_rows.value().address
            if not plan.device_rounds:
                provider = label_weights_provider(xtrees)
                plan.multiply = label_weights_driver(provider)
    else:
        plan.loss = Int(py=context["trees_ada_losses"][fields["loss"]])
        plan.y = y
    plan.xcm = xcm
    # THE GIL (lane mf-ada2): released ONCE around the whole RUN; every
    # value it reads is typed above and its forest entry is marked GIL-free
    # (the session ops, fits and walks run bare; ensemble/forest_entry.mojo).
    plan.forest = entry_ref_gil_free(session.key)
    var result = AdaFitResult()
    try:
        with GILReleased(Python()):
            result = ada_fit_run(plan)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = cw_rows
        _ = template
        _ = provider
        _ = memo
        _ = classes
        _ = first
        _ = plan
        raise released_error^
    _ = x  # RUN read X, the weights and the class rows through their addresses
    _ = w
    _ = cw_rows^
    _ = provider
    _ada_pack(fields, base, template, kind, seed, result, session.key, d, classes, plan.k, first, memo, context)


struct _AdaMembers(Movable):
    """UNPACK of the member rounds (lane mf-ada2): the admitted base's member
    plan and pins, the model the admission read (the base's clone, or a
    random-splitter tree's inner forest), its kind and refreshed fields."""
    var owner: MemberOwner
    var dt_random: Bool
    var admitted: PythonObject
    var kind: String
    var fields: PythonObject

    def __init__(out self):
        self.owner = MemberOwner()
        self.dt_random = False
        self.admitted = PythonObject(None)
        self.kind = String("")
        self.fields = PythonObject(None)


def _ada_member_admit(base: PythonObject, template: PythonObject, classifier: Bool, seed: Int,
                      context: PythonObject) raises -> _AdaMembers:
    """The base's native member, admitted ONCE per fit
    (`forest_member_admit_common` with the caller's class rows and target
    checks) from its first round's clone: the base itself for a
    RandomForest*, ExtraTrees* or DecisionTree* with splitter='best', the
    inner one-tree ExtraTrees forest (`forest_dt_random_inner`) for a
    splitter='random' tree (an `oob_score=True` RandomForest base included:
    its member computes the out-of-bag outputs). The admission's own
    refusals raise in the estimator's words; an admission that keeps the
    estimator's doors (none of the tree bases `_require_tree` admits) is
    refused here, never fitted another way."""
    var got = _AdaMembers()
    var probe = _clone_from(base, template, _sub_seed(seed, 0), context)
    var kind = forest_kind(probe, context)
    var admitted = probe
    if kind.startswith("dt_"):
        var splitter = py_get(py_fields(probe), "splitter")
        if splitter is not None and Bool(py=splitter == PythonObject("random")):
            got.dt_random = True
            admitted = forest_dt_random_inner(probe, kind, context)
            kind = String("et_classifier") if classifier else String("et_regressor")
    var prefix = String("et_") if kind.startswith("et_") else (String("rf_") if kind.startswith("rf_") else String("dt_"))
    got.owner.plan.family = MEMBER_FAMILY_EXTRA_TREES if prefix == "et_" else (
        MEMBER_FAMILY_FOREST if prefix == "rf_" else MEMBER_FAMILY_TREE)
    var kind_word = 0 if classifier else 1
    got.owner.plan.kind = kind_word
    if not forest_member_admit_common(admitted, kind_word, prefix, context, got.owner, True):
        raise Error("NotImplementedError: mojolearn: AdaBoost has no native member for this "
                    + String(py_type(base).__name__) + " configuration")
    var family = got.owner.plan.family
    var route = got.owner.plan.route
    got.owner.plan.member = member_resolve_family(family, route)
    got.owner.published = True
    got.admitted = admitted
    got.kind = kind
    # The admitted model's refreshed fields: its class_weight and the
    # configuration the regressor's target check reads (scratch: the clone
    # is never a member).
    got.fields = forest_refresh(admitted, kind, context)
    _ = forest_capture_mode(got.fields, context)
    return got^


def _ada_member_pack(fields: PythonObject, base: PythonObject, template: PythonObject, kind: String, seed: Int,
                     mut result: AdaFitResult, plan: MemberPlan, dt_random: Bool, classes: PythonObject,
                     context: PythonObject) raises:
    """PACK of the member rounds: the fit notices of every fitted round,
    then one member per kept round, in round order (member j: a clone with
    `_sub_seed(seed, j)`, its fitted attributes written from state j as its
    own fit writes them: `forest_member_pack_common`, into the inner forest
    of a random-splitter tree, which then adopts it), and the three lists.
    Every state is freed, the ones not reached on a refusal too."""
    _ada_loop_store(fields, result)
    var b = trees_builtins()
    var members = fields["estimators_"]
    var alphas = fields["estimator_weights_"]
    var errors = fields["estimator_errors_"]
    try:
        member_fit_notices_raise(result.notices, context)
        for j in range(len(result.handles)):  # driver-loop: over the kept boosting rounds (one member each)
            var member = _clone_from(base, template, _sub_seed(seed, j), context)
            var target = member
            if dt_random:
                target = forest_dt_random_inner(member, kind, context)
            if classes is not None:
                # the ensemble's codes (the member's class labels, as its fit on
                # the codes stored them): written by the pack after its refresh
                py_setitem(py_fields(target), "_mojolearn_member_labels", classes)
            forest_member_pack_common(target, context, b, plan, result.handles[j])
            if dt_random:
                forest_dt_random_adopt(member, target)
            _report_engine(member, context)
            _fitted(member)
            _ = py_call(members.append, member)
            _ = py_call(alphas.append, _F(result.alphas[j]))
            _ = py_call(errors.append, _F(result.errors[j]))
    finally:
        ada_release_members(plan, result.handles)


def _ada_members(fields: PythonObject, base: PythonObject, classifier: Bool, x: AdmittedX, xt: PythonObject,
                 w: PythonObject, labels: Optional[TreesLabels], y: Int, device: PythonObject, seed: Int, m: Int,
                 lr: Float64, context: PythonObject) raises:
    """UNPACK, RUN `ada_fit_run` (member rounds, GIL released around the
    whole RUN), PACK of every tree base the data session does not fit
    (module section note)."""
    var n = x.rows
    var d = x.cols
    var kind = forest_kind(base, context)
    var template = forest_get_params(base, context)
    py_setitem(template, "device", device)
    var got = _ada_member_admit(base, template, classifier, seed, context)
    # The member reads X as given (its caller's admission scans): X is
    # tested ONCE here, where every member fit door tested it before.
    _finite_or_refuse(x, False, context)
    var config = forest_config(got.fields, got.fields["_cfg"], got.kind, not classifier, context)
    var k = len(labels.value().classes) if classifier else 0
    var plan = AdaFitPlan(classifier, n, d, k, m, lr, seed, config^, _xr(xt), entry_ref_unresolved(), 0, 0)
    plan.member_route = True
    plan.member_plan = got.owner.plan.copy()
    plan.tree_base = 1 if kind.startswith("dt_") else 0
    plan.x = x.address
    plan.weights = trees_address(w)
    var provider = PythonObject(None)
    var cw_rows: Optional[AdmittedX] = None
    var classes = PythonObject(None)
    if classifier:
        ref encoded = labels.value()
        classes = encoded.classes
        plan.codes = trees_address(encoded.codes)
        var xtrees = trees_table(context, String(got.fields["_fit_numeric_mode"]), "_mojolearn_x_trees")
        # the class_weight the member's own fit door reads: ExtraTrees' from
        # its derived configuration, RandomForest's / DecisionTree's field
        var class_weight = py_get(py_get(got.fields, "_cfg"), "class_weight") if got.kind.startswith(
            "et_") else py_get(got.fields, "class_weight")
        cw_rows = trees_class_rows_only(class_weight, encoded, xtrees, context)
        if cw_rows:
            plan.class_rows = cw_rows.value().address
            provider = label_weights_provider(xtrees)
            plan.multiply = label_weights_driver(provider)
    else:
        plan.loss = Int(py=context["trees_ada_losses"][fields["loss"]])
        plan.y = y
        plan.target_need = forest_target_need(plan.config)
    # Every round's member predicts the same training X: staged once in the
    # members' binary (a binary without staging stages nothing).
    var staged = Python.list()
    if m > 1:
        staged = trees_stage_native(got.owner.pins[0], x.address, n, d)
    var result = AdaFitResult()
    try:
        # THE GIL: released ONCE around the whole RUN (no Python inside; the
        # forest member is MEMBER_GIL_FREE).
        try:
            with GILReleased(Python()):
                result = ada_fit_run(plan)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = cw_rows
            _ = template
            _ = provider
            _ = classes
            _ = got
            _ = staged
            _ = plan
            raise released_error^
    finally:
        trees_unstage(staged)
    _ = x  # RUN read X, the weights, the labels and the class rows through their addresses
    _ = w
    _ = cw_rows^
    _ = provider
    _ada_member_pack(fields, base, template, kind, seed, result, plan.member_plan, got.dt_random, classes, context)
    _ = got.owner.pins  # the members' images stay loaded until every state is freed


def _ada_device_rounds(session: Session) -> Bool:
    """The session's image runs AdaBoost's rounds on the device (lane
    n5-prophet-adaboost-loops, XF_CAP_ADA: `bindings/_mojolearn_rf.mojo`):
    the weights stay there for the whole fit. An image without the
    capability (the host image `_mojolearn_rf_host`) keeps the per-round
    steps."""
    return session.handle > 0 and (session.caps & XF_CAP_ADA) != 0


# NOT ON THE META MEMBER YET (lane w6-FW-TB, 2026-12-04): the META kind (core/ensemble_member.mojo `_fit_ada`) runs
# the same `ada_fit_run`, but its session rounds import each kept round's export into a new tree member state
# (`_ada_import_round`) that its PACK then copies into the member's Arrays: one more copy of every round than this
# door's PACK (`forest_export_handle` copies the export once), and it keeps no `fit_loop_` (the rounds run). The
# boosting arithmetic is the Python-free RUN `ada_fit_run` (xtrees/trees_ada_fit_run.mojo); this door is UNPACK / RUN
# / PACK around it.
def ada_fit(model: PythonObject, args: PythonObject, classifier: Bool, context: PythonObject) raises -> PythonObject:
    """AdaBoostClassifier (SAMME) / AdaBoostRegressor (AdaBoost.R2) `fit`."""
    var fields = py_fields(model)
    _ada_validate(fields, classifier, context)
    var x = _x_f32(args[0], context)
    var n = x.rows
    var d = x.cols
    var xt = _xt(fields, context)
    var seed = _seed(fields["random_state"], context)
    var m = Int(py=_int(fields["n_estimators"]))
    var lr = Float64(py=_float(fields["learning_rate"]))
    if classifier:
        # The label scope, read once per fit (both encodes below use it).
        var label_scope = labels_scope(model, context)
        var labels = trees_encode_labels(args[1], label_scope)
        py_setitem(fields, "classes_", labels.classes)
        var k = len(labels.classes)
        py_setitem(fields, "n_classes_", _P(k))
        if k < 2:
            raise Error("y has fewer than 2 classes")
        var base = fields["estimator"]
        if base is None:
            var settings = Python.dict()
            py_setitem(settings, "max_depth", _P(1))
            base = _new_member(context["trees_dt_classifier"], settings, context)
        _require_tree(base, "AdaBoostClassifier", context)
        var device = boost_member_device(fields, base, "AdaBoostClassifier")
        var w = _normalized_weights(xt, args[2], n, context)
        py_setitem(fields, "estimators_", Python.list())
        py_setitem(fields, "estimator_weights_", Python.list())
        py_setitem(fields, "estimator_errors_", Python.list())
        if _ada_native_base(base, classifier, context):
            # A best-splitter DecisionTreeClassifier member fits column-major X
            # with weights: X is transposed and scanned ONCE for every member,
            # and the labels are encoded ONCE for every member and round.
            # TOMBSTONE: MOJOLEARN_TREES_FAST_ADABOOST_REENCODE (NOISE: B re-encoded the labels per member; A/B abn9 NVIDIA L40S, 4 cells 0.98-1.04 arm/base) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
            # Restore: git apply experiments/removed/MOJOLEARN_TREES_FAST_ADABOOST_REENCODE.patch; record in docs/TOMBSTONES.md.
            var cm = _colmajor(xt, x.view(), context)
            var encoded: Optional[TreesLabels] = trees_encode_labels(labels.codes, label_scope)
            # the session open tests the column-major words it uploads
            # (lane a8c: the host scan of cm before it is deleted)
            var session = _member_session(base, cm.view(), False, _ada_session_choice(fields, xt, context), context)
            try:
                _ada_native(fields, base, True, x, xt, session, cm.address, w, encoded, 0, device, seed, m, lr,
                            context)
            finally:
                session.close()
            _ = cm  # the session's upload source and the fit without a session read it
            _ = encoded^
        else:
            # Every other tree base: the member rounds (lane mf-ada2); the
            # labels encoded ONCE as above.
            var encoded: Optional[TreesLabels] = trees_encode_labels(labels.codes, label_scope)
            _ada_members(fields, base, True, x, xt, w, encoded, 0, device, seed, m, lr, context)
            _ = encoded^
        _ = w
        py_setitem(fields, "n_features_in_", _P(d))
        return model
    var y32 = admit_f32(args[1], 1, "y", context, finite=False)
    _y_rows_check(y32.rows, n)
    var base = fields["estimator"]
    if base is None:
        var settings = Python.dict()
        py_setitem(settings, "max_depth", _P(3))
        base = _new_member(context["trees_dt_regressor"], settings, context)
    _require_tree(base, "AdaBoostRegressor", context)
    var device = boost_member_device(fields, base, "AdaBoostRegressor")
    var w = _normalized_weights(xt, args[2], n, context)
    py_setitem(fields, "estimators_", Python.list())
    py_setitem(fields, "estimator_weights_", Python.list())
    py_setitem(fields, "estimator_errors_", Python.list())
    # A best-splitter squared-error DecisionTreeRegressor member fits rows
    # of the SAME X staged in the session once (the member's rows gathered
    # there). An image without XF_CAP_SESSION answers handle 0: RUN gathers
    # the rows itself, and X is tested here once (the session open tests the
    # words it uploads).
    var native = _ada_native_base(base, False, context)
    var session = _no_session()
    if native:
        session = _member_session(base, x.view(), True, _ada_session_choice(fields, xt, context), context)
    try:
        if native:
            if session.handle == 0:
                _finite_or_refuse(x, False, context)
            _ada_native(fields, base, False, x, xt, session, 0, w, None, y32.address, device, seed, m, lr, context)
        else:
            _ada_members(fields, base, False, x, xt, w, None, y32.address, device, seed, m, lr, context)
    finally:
        session.close()
    _ = y32  # RUN read the targets through their address
    _ = w
    py_setitem(fields, "n_features_in_", _P(d))
    return model


def _ada_x(fields: PythonObject, X: PythonObject, context: PythonObject) raises -> AdmittedX:
    """`_AdaBoostBase._check_X`."""
    if not py_contains(fields, "estimators_"):
        raise Error("RuntimeError: this estimator is not fitted yet")
    var x = _x_f32(X, context)
    var fitted = Int(py=_int(fields["n_features_in_"]))
    trees_check_features(x.cols, fitted)
    return x^


def _ada_weights(alphas: PythonObject, context: PythonObject) raises -> List[Float64]:
    """The member weights as float64, read once: `array('d', alphas)` (one
    C conversion, as before) copied into native words."""
    var store = py_call(context["array_type"], PythonObject("d"), alphas)
    var count = len(store)
    var words = List[Float64](length=count, fill=0.0)
    var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=py_call(store.buffer_info)[0]))
    for i in range(count):  # small-loop(one copy of the m member weights)
        words[i] = src[unsafe_offset=i]
    _ = store  # keep the store alive through the reads above
    return words^


def _ada_classify(fields: PythonObject, x: AdmittedX, xt: PythonObject, finish: Int, dst: Int,
                  context: PythonObject) raises -> PythonObject:
    """`AdaBoostClassifier._decision` and its finish (lane bm-meta-3,
    2026-11-23): UNPACK the members' int32 codes (each one-tree member's
    door over the one staged device copy of X, `_member_codes`) and their
    weights read once as float64 (`array('d', alphas)`'s conversion), RUN
    `ada_classifier_run`. Answers the float64 n x k decision block."""
    var n = x.rows
    var k = Int(py=_int(fields["n_classes_"]))
    var xa = _as_array(x, Python.tuple(n, x.cols), context)
    var acc = admitted_vector(n * k, "<f8", context)  # zero-filled: `_class_major([0.0])` without its fill program
    var members = fields["estimators_"]
    var alphas = fields["estimator_weights_"]
    var weights = _ada_weights(alphas, context)
    if len(weights) < len(members):
        raise Error("IndexError: list index out of range")
    # One device copy of X for every one-tree member (trees_staged_input).
    var staged = trees_stage_members(members, trees_address(xa), n, x.cols, context)
    var keep = Python.list()
    var codes = List[Int](capacity=len(members))
    try:
        for i in range(len(members)):  # driver-loop: over the member estimators (their codes)
            var pred = _member_codes(members[i], xa, context)
            _ = py_call(keep.append, pred)
            codes.append(trees_address(pred))
    finally:
        trees_unstage(staged)
    ada_classifier_run(_xr(xt), codes, weights, n, k, trees_address(acc), finish, dst)
    _ = keep  # the members' codes are read through RUN
    _ = acc
    return acc


def ada_decision_function(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    var x = _ada_x(fields, args[0], context)
    var xt = _xt(fields, context)
    var n = x.rows
    var k = Int(py=_int(fields["n_classes_"]))
    if k == 2:
        var d = admitted_vector(n, "<f8", context)
        _ = _ada_classify(fields, x, xt, ADA_DECISION, trees_address(d), context)
        _ = d  # written through RUN
        return d
    return trees_reshape(_ada_classify(fields, x, xt, ADA_DECISION, 0, context), Python.tuple(n, k), context)


def ada_predict_proba(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    var x = _ada_x(fields, args[0], context)
    var xt = _xt(fields, context)
    var n = x.rows
    var k = Int(py=_int(fields["n_classes_"]))
    if k == 2:
        var pairs = admitted_vector(n * 2, "<f8", context)
        _ = _ada_classify(fields, x, xt, ADA_PROBA, trees_address(pairs), context)
        _ = pairs  # written through RUN
        return trees_reshape(pairs, Python.tuple(n, k), context)
    return trees_reshape(_ada_classify(fields, x, xt, ADA_PROBA, 0, context), Python.tuple(n, k), context)


def _ada_codes_of(fields: PythonObject, x: AdmittedX, xt: PythonObject, context: PythonObject) raises -> PythonObject:
    """AdaBoostClassifier's predicted class codes (int32), undecoded."""
    var codes = admitted_vector(x.rows, "<i4", context)
    _ = _ada_classify(fields, x, xt, ADA_CODES, trees_address(codes), context)
    _ = codes  # written through RUN
    return codes


def ada_codes(model: PythonObject, fields: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """AdaBoostClassifier's predicted class codes for X."""
    var x = _ada_x(fields, X, context)
    return _ada_codes_of(fields, x, _xt(fields, context), context)


def ada_predict(model: PythonObject, args: PythonObject, classifier: Bool, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    var x = _ada_x(fields, args[0], context)
    var xt = _xt(fields, context)
    var n = x.rows
    if classifier:
        return trees_decode_labels(fields["classes_"], _ada_codes_of(fields, x, xt, context), context)
    # `AdaBoostRegressor.predict`: the weighted median of the members.
    var members = fields["estimators_"]
    var m = len(members)
    var xa = _as_array(x, Python.tuple(n, x.cols), context)
    var staged = trees_stage_members(members, trees_address(xa), n, x.cols, context)
    # Lane bm-meta-3: UNPACK (the members' float32 predictions from their
    # doors, the weights read once as float64), RUN `ada_regressor_run`.
    var keep = Python.list()
    var blocks = List[Int](capacity=m)
    try:
        for j in range(m):  # driver-loop: over the member estimators (their predictions)
            var p = _f32_vector(_member_predict(members[j], xa, context), context)
            _ = py_call(keep.append, p.array)
            blocks.append(p.address)
            _ = p^
    finally:
        trees_unstage(staged)
    var weights = _ada_weights(fields["estimator_weights_"], context)
    if len(weights) < m:
        raise Error("IndexError: list index out of range")
    var out = admitted_vector(n, "<f4", context)
    ada_regressor_run(_xr(xt), blocks, weights, n, trees_address(out))
    _ = out  # keep the Python object alive through the native call above
    _ = keep  # the members' predictions are read through RUN
    return out


def boost_predict_codes(model: PythonObject, kind: String, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """A Bagging / AdaBoost / DART classifier's `(classes_, codes)`: the
    prediction before its label decode (N043, ne1-a-trees). `predict`
    decodes exactly these codes."""
    var fields = py_fields(model)
    if kind.startswith("bagging_"):
        return Python.tuple(fields["classes_"], bagging_codes(model, fields, X, context))
    if kind.startswith("ada_"):
        return Python.tuple(fields["classes_"], ada_codes(model, fields, X, context))
    if kind.startswith("dart_"):
        return Python.tuple(fields["classes_"], dart_public_codes(model, fields, X, context))
    raise Error("unknown tree ensemble classifier " + kind)


# --------------------------------------------------------------- dispatch


def boost_kind(model: PythonObject, context: PythonObject) raises -> String:
    """The connected schema of a boosted/bagged ensemble's class."""
    var b = trees_builtins()
    var mro = py_call(b.type.__dict__["__mro__"].__get__, py_type(model))
    var table = context["trees_boost_classes"]
    for i in range(len(mro)):  # driver-loop: over the class ancestry metadata
        var kind = py_get(table, mro[i])
        if kind is not None:
            return String(kind)
    raise Error("TypeError: " + String(py_type(model).__name__) + " is not a connected tree ensemble")


def boost_operation(model: PythonObject, operation: String, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`trees_boost_<op>` of a connected Bagging*, AdaBoost*, DART* or
    RandomTreesEmbedding."""
    return boost_operation_of(model, boost_kind(model, context), operation, args, context)


def boost_operation_of(model: PythonObject, kind: String, operation: String, args: PythonObject,
                       context: PythonObject) raises -> PythonObject:
    """`boost_operation` with the schema `kind` its caller already resolved
    (the public door reads it once; lane perf-sweep-trees, 2026-11-05)."""
    var classifier = kind.endswith("_classifier")
    if kind.startswith("bagging_"):
        if operation == "trees_boost_fit":
            return bagging_fit(model, args, classifier, context)
        if operation == "trees_boost_predict":
            return bagging_predict(model, args, classifier, context)
        if operation == "trees_boost_predict_proba":
            return bagging_predict_proba(model, args, context)
    elif kind.startswith("ada_"):
        if operation == "trees_boost_fit":
            return ada_fit(model, args, classifier, context)
        if operation == "trees_boost_predict":
            return ada_predict(model, args, classifier, context)
        if operation == "trees_boost_predict_proba":
            return ada_predict_proba(model, args, context)
        if operation == "trees_boost_decision_function":
            return ada_decision_function(model, args, context)
    elif kind.startswith("dart_"):
        if operation == "trees_boost_fit":
            return dart_public_fit(model, args, classifier, context)
        if operation == "trees_boost_predict":
            return dart_public_predict(model, args, classifier, context)
        if operation == "trees_boost_predict_proba":
            return dart_public_proba(model, args, context)
        if operation == "trees_boost_decision_function":
            return dart_public_decision(model, args, classifier, context)
    elif kind == "rte":
        if operation == "trees_boost_fit":
            return rte_fit(model, args, context)
        if operation == "trees_boost_transform":
            return rte_transform(model, args, context)
        if operation == "trees_boost_fit_transform":
            return rte_fit_transform(model, args, context)
    raise Error("unknown tree ensemble operation " + operation + " for " + kind)
