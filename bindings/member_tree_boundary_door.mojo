# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Tree family (DecisionTreeClassifier DecisionTreeRegressor, splitter='best'): its place in
`bindings/member_boundary_door.mojo` (recipe: MEMBER-ABI-V2.md). Kind 0 is
the classifier, kind 1 the regressor (`_mojolearn_member = (MEMBER_FAMILY_TREE, kind)`
on each class). The UNPACK / PACK bodies are the shared forest ones
(providers/python/forest_member_common_boundary_door.mojo), for the classes
that connect under the kind prefix "dt_"; the RUN is core/tree_member.mojo.

It also holds THE PUBLIC DOOR of every forest class (DecisionTree*, RandomForest*, ExtraTrees*) on the forest
members: see the section below.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_call, py_get, py_item, py_setitem, py_fields, py_contains, py_type
from bindings.p3nc_fitted_freeze_unpack import fitted_is_freezable_any
from bindings.trees_keys_unpack import trees_keys
from bindings.trees_public_inputs_door import (
    trees_table, trees_address, trees_encode_labels, trees_decode_labels,
    trees_class_rows_only, trees_weighted_rows, trees_forest_x,
)
from core.trees_public_inputs_run import TREES_NONFINITE, trees_finite_f32
from bindings.admitted_input_unpack import (
    AdmittedX, admit_f32, admit_weight_words, admitted_array, admitted_vector, admitted_finite_refuse,
)
from bindings.admitted_input_run import admitted_finite_entry_refuse
from bindings.classical_arrays_door import classical_address
from bindings.classical_validate_unpack import classical_estimator_name
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.trees_side_records_unpack import trees_finite_known
from bindings.forest_fit_loop_pack import forest_fit_loop_store
from bindings.member_fit_notices_pack import member_fit_notices_raise
from bindings.member_held_view_door import (
    MemberHeldView, member_held_key, member_held_object_keep, member_held_view_identify, member_held_object_view,
    member_held_route_plan, member_held_drop, member_held_refit_view,
)
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.admitted_input_unpack import admitted_raw_view
from bindings.classical_keys_unpack import classical_keys
from bindings.native_array_storage_admission_door import array_storage_admit
from bindings.native_buffer_owner_pack import native_storage_allocate
from bindings.py_balanced import py_setattr
from bindings.trees_public_forest_door import (
    forest_kind, forest_refresh, forest_capture_mode, forest_config, forest_prediction_engine,
    forest_effective_mode, forest_dt_random_inner, forest_dt_random_adopt, _target_check, _report_engine, _engine,
    _is_bool, _truthy, _widen, forest_key, forest_has_constructor_parameters,
)
from bindings.trees_public_score_door import trees_shape_of, _score_codes, _score_values
from core.forest_config_run import FOREST_FEATURES_REFUSED, _bootstrap_rows
from xtrees.trees_forest_run import _y_rows_check, trees_check_features, forest_export_selection
from core.forest_predict_run import (
    ForestState, FOREST_ROUTE_RESIDENT, FOREST_ROUTE_SEQUENTIAL, forest_labels_route, forest_route,
)
from core.forest_calls import xf_caps
from core.forest_fit_request import XF_CAP_DEVICE_SCAN, XF_CAP_ORDERED_RESIDENT
from core.forest_member_run import (
    FM_FLAG_FIT_LOOP, FM_FLAG_ONE_CLASS, FM_FLAG_FIT_DST, FM_FLAG_TREE_START, FM_BLOCK_FIT_LOOP, FM_BLOCK_OOB_SCORE, FM_WORD_IMPORTANCES,
    FM_BLOCK_SNAPSHOT, FM_FLAG_EXPORT_VERIFY,
)
from core.member_families import MEMBER_FAMILY_TREE, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_EXTRA_TREES
from core.member_notices import member_notices_take
from core.member_abi import (
    MemberCall, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_EXPORT, MEMBER_BLOCK_FAMILY,
    MEMBER_BLOCK_SCALARS, MEMBER_F32, MEMBER_I32, MEMBER_I64, MEMBER_X_F_ORDER,
)
from bindings.forest_member_common_boundary_door import forest_member_route, forest_member_words, forest_member_saved_words

from bindings.member_owner_unpack import MemberOwner
from core.member_abi import MemberPlan
from bindings.forest_member_common_boundary_door import (
    forest_member_admit_common, forest_member_pack_common, forest_member_state_common, forest_member_state_lent,
    forest_member_fitted_words,
)


def tree_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator. False: this configuration keeps the
    estimator's own doors."""
    return forest_member_admit_common(model, kind, "dt_", context, owner)


def tree_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`."""
    forest_member_pack_common(model, context, b, plan, state)


def tree_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of `model`."""
    return forest_member_state_common(model, context, plan)


# ===========================================================================
# THE PUBLIC DOOR on the forest members (Python out of the core, lane typed-core-L3: DecisionTree splitter='best'
# wave 4c; RandomForest*, ExtraTrees* and the random-splitter DecisionTree wave 4d): fit, predict, predict_proba
# and score of DecisionTree* (MEMBER_FAMILY_TREE), RandomForest* (MEMBER_FAMILY_FOREST) and ExtraTrees*
# (MEMBER_FAMILY_EXTRA_TREES) run THESE members. They were `rf_fit` / `et_fit` / `dt_random_fit` and
# `forest_public_predict` / `forest_predict*` / `forest_score*` of bindings/trees_public_forest_door.mojo and
# bindings/trees_public_score_door.mojo (recoverable at 980643ae25). A tree-ID shard fit (`tree_start`) runs the
# same member fit with FM_FLAG_TREE_START (wave 4h: the door's `forest_fit` / `rf_fit` / `et_fit` shard refusals
# moved in their order; the door is deleted).
#
# FIT: the door's own UNPACK, moved, in its order per family (refresh, captured mode, configuration, label
# encoding, the class_weight / sample_weight rows: `trees_weighted_rows`, `trees_class_rows_only`,
# `admit_weight_words`; the deviance target check `_target_check`; the y length check; the host finite scan
# where the image has no device scan; the configuration's refusals at the request's place), then NEW + FIT of
# the member (the same `forest_request` and `forest_fit_core` on the same entry; the fit loop words by
# FM_FLAG_FIT_LOOP; an ExtraTrees classifier's class count as its door by FM_FLAG_ONE_CLASS), the fit notices,
# and the PACK AS VIEWS: the five model arrays are read-only VIEWS of the state's EXPORT blocks, pinned by the
# model's held owner (the door stored the arrays its export wrote: one copy per word either way); a requested
# `feature_importances_` and the out-of-bag outputs are fresh writable Arrays the fit writes directly
# (FM_FLAG_FIT_DST), as the door's: no copy, and a user write never reaches the state;
# ExtraTrees' four fitted fields come from the export metadata words, as `forest_et_store_fit`.
# A random-splitter tree fits its inner one-tree ExtraTrees estimator (`forest_dt_random_inner`) on the
# ExtraTrees member and adopts its arrays (`forest_dt_random_adopt`), as `dt_random_fit`.
# THE VIEW HOLD: plan_key = the forest image of the fitted mode (`_mojolearn_rf`, ExtraTrees `_mojolearn_trees`);
# keys = THE OBJECT FORM (wave 5 lane L3d; bindings/member_held_view_door.mojo "THE OBJECT KEY"): the data
# address and the identity of each of the five model arrays (the published Arrays are the roots of their view
# chains); words = [the parallel_groves engine word] (`inference_engine` is read per call, as the door's predict
# read it). A miss (load, unpickle, clone, a replaced array, a same-start slice or reshape of one, a changed
# engine): one IMPORT of the five arrays (`forest_member_state_common`), then the fields are re-pointed to the
# new state's views (keyed the same way). The old door's snapshot routes keyed the arrays' identities too
# (f2ed0dbf1e bindings/trees_public_forest_door.mojo `_snapshot`, the table's mirrors).
# PREDICT: the member's route (sequential walk, strict snapshot or resident snapshot, built at its first
# predict and kept in its slot, where the door kept it in the tree resident table), the door's deferred
# finite scan on the non-resident routes, the door's refusal wording; ExtraTrees' predict_proba widened to
# float64 as the door's (`_widen`). A random-splitter tree predicts through its inner forest's state.
# ===========================================================================
comptime _TREE_NAMES = 5


def _forest_family(kind: String) -> Int:
    if kind.startswith("et_"):
        return MEMBER_FAMILY_EXTRA_TREES
    if kind.startswith("rf_"):
        return MEMBER_FAMILY_FOREST
    return MEMBER_FAMILY_TREE


def _forest_prefix(kind: String) -> String:
    if kind.startswith("et_"):
        return String("et_")
    if kind.startswith("rf_"):
        return String("rf_")
    return String("dt_")


def _forest_table(context: PythonObject, mode: String, et: Bool) raises -> PythonObject:
    """The forest image of `mode`: ExtraTrees' `_mojolearn_trees`, every other family's `_mojolearn_rf`."""
    return trees_table(context, mode, "_mojolearn_trees" if et else "_mojolearn_rf")


def _random_splitter(model: PythonObject, kind: String) raises -> Bool:
    """A DecisionTree with splitter='random' (the door's `forest_fit` test): it grows its inner ExtraTrees forest."""
    if not kind.startswith("dt_"):
        return False
    var splitter = py_get(py_fields(model), trees_keys()[].k_splitter)
    return splitter is not None and Bool(py=splitter == PythonObject("random"))


def _tree_dtype(index: Int) -> String:
    return "<f4" if index == 2 or index == 4 else "<i4"


def _tree_view(pin: PythonObject, address: Int, rows: Int, cols: Int, typestr: String, readonly: Bool,
    context: PythonObject) raises -> PythonObject:
    """A mojolearn Array over `rows` (x `cols`; 0: 1-D) words at `address` (a state's EXPORT block), kept alive
    by `pin` (the held owner): the fitted form the door stored (an Array). `readonly`: the raw view refuses
    writes (PyBUF_READ) and `_readonly` is set, the flag the Array's writers and its NumPy interface read (the
    door's `trees_freeze`). `member_view_array` (bindings/member_view_array_pack.mojo) is not used here: with
    NumPy connected it returns an ndarray, which `trees_freeze` cannot mark (no `_readonly` slot) and whose
    missing `_addr` the forest readers (`trees_address`: get_depth, explainers, save, the shard and meta doors)
    need. SERIAL BY NATURE: one Array per fitted block, once per fit or miss."""
    var itemsize = 8 if typestr == "<f8" else 4
    var count = rows * (1 if cols == 0 else cols)
    var nbytes = count * itemsize
    if address == 0 and nbytes != 0:
        raise Error("RuntimeError: mojolearn: a fitted block has no words")
    var view = admitted_raw_view(address, nbytes, readonly, typestr)
    var nk = classical_keys()
    var cls = py_item(context, nk[].k_array_class)
    _ = array_storage_admit(cls, cls, py_item(context, nk[].k_array_storage_slots), "Array native output")
    var array = native_storage_allocate(cls)
    py_setattr(array, "_store", PythonObject(None))
    py_setattr(array, "_base", PythonObject(None))
    py_setattr(array, "_pin", pin)
    py_setattr(array, "_mv", view)
    py_setattr(array, "_addr", PythonObject(address))
    py_setattr(array, "_readonly", PythonObject(readonly))
    py_setattr(array, "shape", Python.tuple(rows) if cols == 0 else Python.tuple(rows, cols))
    py_setattr(array, "dtype", PythonObject(typestr))
    py_setattr(array, "ndim", PythonObject(1 if cols == 0 else 2))
    py_setattr(array, "size", PythonObject(count))
    py_setattr(array, "nbytes", PythonObject(nbytes))
    py_setattr(array, "itemsize", PythonObject(itemsize))
    py_setattr(array, "strides", Python.tuple(itemsize) if cols == 0 else Python.tuple(cols * itemsize, itemsize))
    py_setattr(array, "order", PythonObject("C"))
    return array


def _tree_address(value: PythonObject) -> Int:
    """The data address of a fitted model field, -1 for anything without one (a miss, never a refusal here)."""
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def _tree_keep(model: PythonObject, native: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    groves: Bool, lent_pins: PythonObject) raises -> PythonObject:
    """STEP 1 of THE OBJECT FORM, `member_held_object_keep` (pins: the image, the context and `lent_pins`, the
    arrays a borrowing state reads (None: nothing borrowed); no key until the caller publishes the views and
    identifies them); frees `state` only when no owner was made."""
    var words: List[Float64] = [1.0 if groves else 0.0]
    try:
        return member_held_object_keep(model, native, context, Python.tuple(native, context, lent_pins), plan, state,
                                       words^)
    except error:
        if not member_held_type_ready():
            var call = MemberCall(plan.route, state)
            member_free(plan, call)
        raise error^


def _tree_prior_readonly(fields: PythonObject, name: PythonObject, fit: Bool) raises -> Bool:
    """The read-only flag of a model array view: True at a fit (the door's `_store_model` froze the five arrays);
    at the hold's re-point the replaced field's own flag (lane LEFTOVERS' rule, 32bd64b0c6; lane R2-SAVE
    c54203e38c): an exact mojolearn Array marked read-only (a fitted or unpickled model's arrays) stays read-only, a
    field the user assigned writable stays writable, as the old door read it as it was."""
    if fit:
        return True
    var prior = py_get(fields, name)
    return fitted_is_freezable_any(prior) and Bool(py=prior._readonly)


def _tree_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, native: PythonObject,
    plan: MemberPlan, state: Int, groves: Bool, importance: PythonObject, et_fields: Bool, oob: Int,
    oob_array: PythonObject, lent_pins: PythonObject, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS (fit and the hold's re-point): hand `state` to the model's held owner (one record write)
    and point the five model arrays at views of its blocks; the dimensions and the empty resident holder as
    the door's `_store_model`. A fit also writes, as the door: `et_fields`, ExtraTrees' four fields from the
    export metadata words (`forest_et_store_fit`); `oob` 1 (a classifier: `oob_decision_function_`) or 2 (a
    regressor: `oob_prediction_`), the fresh Array `oob_array` the fit wrote, with `oob_score_`; and
    `importance` (None: not asked), the fresh `feature_importances_` Array the fit wrote. The hold's re-point
    passes neither: those fields are the model's own Arrays, never views of the state. `lent_pins`: the arrays a
    borrowing state reads (the hold's miss, THE BORROWED BLOCKS), pinned by the owner; None at a fit. Frees `state`
    when no owner could be made. Returns the owner. `fit`: the five views are read-only, as the door's
    `_store_model` froze them; at the hold's re-point each keeps the replaced field's read-only flag (lane LEFTOVERS'
    rule, 32bd64b0c6: a field the user assigned writable stays writable; one field read per miss)."""
    var call = MemberCall(plan.route, state)
    var addresses = List[Int](capacity=_TREE_NAMES)
    var counts = List[Int](capacity=_TREE_NAMES)
    var features = 0
    var trees = 0
    var outputs = 0
    var meta = List[Float64]()
    var oob_score = 0.0
    try:
        for i in range(_TREE_NAMES):  # driver-loop: over the five model arrays
            call.block = MEMBER_BLOCK_FAMILY + i
            call.flags = 0
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            addresses.append(call.dst.data)
            counts.append(call.dst.rows * call.dst.cols)
        call.block = MEMBER_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        features = Int(scalars[0])
        trees = Int(scalars[1])
        outputs = Int(scalars[3])
        if et_fields:
            # The export metadata words [2..5] after the six head scalars (core/forest_member_run.mojo `_scalars`).
            var count = call.dst.rows * call.dst.cols
            for k in range(8, 12):  # small-loop(meta): ExtraTrees' four fitted metadata words
                meta.append(scalars[k] if k < count else 0.0)
        if oob != 0:
            call.block = FM_BLOCK_OOB_SCORE
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            oob_score = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)[0]
    except error:
        member_free(plan, call)
        raise error^
    var owner = _tree_keep(model, native, context, plan, state, groves, lent_pins)
    var nk = trees_keys()
    var names = Python.tuple("_offsets", "_colid", "_quesval", "_left_child", "_leaves")
    # THE OBJECT KEY (STEP 2): each published Array (the root of its view chain: `_tree_view` makes the Array
    # itself, `_base` None) keyed by its data address and its identity, in the hold's field order.
    var keys = List[Int](capacity=2 * _TREE_NAMES)
    for i in range(_TREE_NAMES):  # driver-loop: over the five model arrays
        var view = _tree_view(owner, addresses[i], counts[i], 0, _tree_dtype(i),
                               _tree_prior_readonly(fields, names[i], fit), context)
        py_setitem(fields, names[i], view)
        member_held_key(keys, view, addresses[i])
    member_held_view_identify(owner, keys, List[Int]())
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(features))
    py_setitem(fields, nk[].k__n_trees, PythonObject(trees))
    py_setitem(fields, nk[].k__num_outputs, PythonObject(outputs))
    py_setitem(fields, nk[].k__resident_holder, Python.dict())
    if et_fields:
        py_setitem(fields, nk[].k_depth_cap_bound_, PythonObject(meta[0] != 0.0))
        py_setitem(fields, nk[].k_max_depth_resolved_, PythonObject(Int(meta[1])))
        py_setitem(fields, nk[].k_max_features_, PythonObject(Int(meta[2])))
        var bootstrap_rows = Int(meta[3])
        py_setitem(fields, nk[].k__n_samples_bootstrap,
                   PythonObject(bootstrap_rows) if bootstrap_rows != 0 else PythonObject(None))
    # The door's order: the model and the loop words (the caller stored those), then the out-of-bag outputs,
    # then the importances.
    if oob == 1:
        py_setitem(fields, nk[].k_oob_decision_function_, oob_array)
        py_setitem(fields, nk[].k_oob_score_, PythonObject(oob_score))
    elif oob == 2:
        py_setitem(fields, nk[].k_oob_prediction_, oob_array)
        py_setitem(fields, nk[].k_oob_score_, PythonObject(oob_score))
    if importance is not None:
        py_setitem(fields, nk[].k_feature_importances_, importance)
    return owner


def tree_public_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`fit` / `_fit_with_tree_start` of a connected forest class (the door's `forest_fit` order): a
    random-splitter tree fits its inner ExtraTrees estimator on the member; every other fit, a tree-ID shard
    (`tree_start`, args[4]) of a RandomForest / ExtraTrees / splitter='best' tree included (wave 4h), runs the
    class's forest member."""
    var kind = forest_kind(model, context)
    var random = _random_splitter(model, kind)
    # No tree-resident-table release here any more (wave 5 audit A3b): nothing keeps a forest snapshot there
    # (predict and the explainers' gate use the member slot's, released with the old state when its owner goes:
    # the refit's `member_held_drop`, then the last view of it).
    if random:
        # `dt_random_fit`: the inner one-tree ExtraTrees estimator, fitted (no importance request, no shard,
        # as the door's inner args), adopted.
        var inner = forest_dt_random_inner(model, kind, context)
        var inner_kind = String("et_classifier") if kind.endswith("_classifier") else String("et_regressor")
        _forest_member_fit(inner, inner_kind, args[0], args[1], args[2], PythonObject(False), PythonObject(None),
                           context)
        forest_dt_random_adopt(model, inner)
    else:
        _forest_member_fit(model, kind, args[0], args[1], args[2], args[3], args[4], context)
    _report_engine(model, context)
    return model


def _forest_member_fit(model: PythonObject, kind: String, X: PythonObject, y: PythonObject,
    sample_weight: PythonObject, importances_request: PythonObject, tree_start: PythonObject,
    context: PythonObject) raises:
    """One fit of `model` on its forest member: `rf_fit` / `et_fit`'s UNPACK in their order, NEW + FIT, the
    PACK AS VIEWS (see above). `tree_start` not None: a tree-ID shard (FM_FLAG_TREE_START), with the shard
    door's refusals where it raised them (the RandomForest auxiliary outputs, a weighted RF regressor)."""
    var shard = tree_start is not None
    var et = kind.startswith("et_")
    var classifier = kind.endswith("_classifier")
    var importances = False
    if not et:
        # `rf_fit` checks the request first; `et_fit` reads none (ExtraTrees computes no importances).
        if not _is_bool(importances_request):
            raise Error("feature_importances must be a boolean fit-output request")
        importances = _truthy(importances_request)
    var nk = trees_keys()
    var fields = forest_refresh(model, kind, context)
    var mode = forest_capture_mode(fields, context)
    var native = _forest_table(context, mode, et)
    var cfg = py_item(fields, nk[].k__cfg)
    var config = forest_config(fields, cfg, kind, not classifier, context)
    var engine = forest_prediction_engine(fields, context)
    # The member plan of the fitted mode's image: the held one (a refit resolves nothing), else resolved once.
    var family = _forest_family(kind)
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, native, context)
    if prior.published and prior.plan.family == family:
        swap(plan, prior.plan)
    else:
        plan.family = family
        plan.kind = 0 if classifier else 1
        plan.route = forest_member_route(native, et)
        plan.member = member_resolve_family(family, plan.route)
    plan.params = forest_member_words(config, classifier, et, mode, engine, kind)
    if importances:
        plan.params[FM_WORD_IMPORTANCES] = 1.0
    # The door's UNPACK, in its order.
    var y_matrix = MemberMatrix()
    var classes = 0
    var labels_codes = PythonObject(None)
    var target = Optional[AdmittedX]()
    var weights = Optional[AdmittedX]()
    var flags = FM_FLAG_FIT_LOOP
    if classifier:
        var labels = trees_encode_labels(y, labels_scope(model, context))
        py_setitem(fields, nk[].k_classes_, labels.classes)
        classes = len(labels.classes)
        py_setitem(fields, nk[].k_n_classes_, PythonObject(classes))
        if et:
            # `et_fit`: no class-count check (the member's by FM_FLAG_ONE_CLASS); the class weights from the
            # configuration dictionary, with or without row weights through `trees_weighted_rows`.
            flags |= FM_FLAG_ONE_CLASS
            var class_weight = py_item(cfg, nk[].k_class_weight)
            if sample_weight is not None or class_weight is not None:
                var xtrees = trees_table(context, mode, "_mojolearn_x_trees")
                weights = trees_weighted_rows(sample_weight, class_weight, labels, xtrees, context)
        else:
            if classes < 2:
                raise Error("y has fewer than 2 classes")
            var class_weight = py_get(fields, nk[].k_class_weight)
            if sample_weight is not None or class_weight is not None:
                var xtrees = trees_table(context, mode, "_mojolearn_x_trees")
                if sample_weight is not None:
                    weights = trees_weighted_rows(sample_weight, class_weight, labels, xtrees, context)
                else:
                    weights = trees_class_rows_only(class_weight, labels, xtrees, context)
            var names = Python.tuple("oob_decision_function_", "oob_score_", "feature_importances_")
            for i in range(3):  # driver-loop: over fixed call structure, small-loop(names): the three requested-output attribute names
                _ = py_call(fields.pop, names[i], PythonObject(None))
            if shard and (config.oob_score or importances):
                raise Error("auxiliary outputs require a complete forest, not a tree-ID shard")
        labels_codes = labels.codes
        y_matrix = MemberMatrix(trees_address(labels_codes), labels.n, 1, MEMBER_I32)
    else:
        var y32 = admit_f32(y, 1, "y", context, finite=False)
        _target_check(y32.view(), config, context)
        if not et:
            var names = Python.tuple("oob_prediction_", "oob_score_", "feature_importances_")
            for i in range(3):  # driver-loop: over fixed call structure, small-loop(names): the three requested-output attribute names
                _ = py_call(fields.pop, names[i], PythonObject(None))
            if shard and sample_weight is not None:
                raise Error("NotImplementedError: sample_weight is not implemented together with oob_score "
                            + "or a tree-ID shard")
            if shard and (config.oob_score or importances):
                raise Error("auxiliary outputs require a complete forest, not a tree-ID shard")
        if sample_weight is not None:
            if not et and config.oob_score:
                raise Error("NotImplementedError: sample_weight is not implemented together with oob_score "
                            + "or a tree-ID shard")
            weights = admit_weight_words(sample_weight, y32.rows, context)
        y_matrix = MemberMatrix(y32.address, y32.rows, 1, MEMBER_F32)
        target = y32^
    # The shard's first tree ID, read where the shard door built its ForestFit (before X).
    var start = 0
    if shard:
        start = Int(py=tree_start)
        flags |= FM_FLAG_TREE_START
    # X in the layout the door's `_x_for` picked, with its one admission (wave 5 audit A3: the member's own rule
    # sent a tree-ID shard and an X that is not C-order float32 to the row-major entry, where the door took the
    # column-major one, and a float64 X paid a C-order cast plus the member's transpose): a fit the door ran
    # row-major (an RF fit with no weights, importances, out-of-bag outputs or shard; an ExtraTrees fit that is
    # not a shard) takes `trees_forest_x` (a C-order float32 matrix of more than one row and column borrowed,
    # anything else ONE column-major float32 copy), every other fit ONE column-major float32 copy; a column-major
    # X goes to the member as MEMBER_X_F_ORDER (no second copy there). Then the y length check, then the finite
    # test where the image has no device scan and the public door did not test it (`_finite_or_refuse`).
    var rowmajor = not shard and (et or (not weights and not importances and not config.oob_score))
    var x = trees_forest_x(X, "X", context) if rowmajor else admit_f32(X, 2, "X", context, order="F", finite=False)
    if not x.c_order:
        flags |= MEMBER_X_F_ORDER
    _y_rows_check(y_matrix.rows, x.rows)
    var device_scan = (xf_caps(plan.route.entry) & XF_CAP_DEVICE_SCAN) != 0
    if not device_scan and not trees_finite_known(X) and not trees_finite_f32(x.address, x.rows * x.cols):
        raise Error(TREES_NONFINITE)
    # The configuration's refusals, where the door's request raised them (`forest_request`).
    if et:
        if config.refusal != "":
            raise Error(config.refusal)
        if config.rows_fraction != 0.0:
            _ = _bootstrap_rows(config.rows_fraction, x.rows)
        if config.refusal_late != "":
            raise Error(config.refusal_late)
    else:
        if config.features.form == FOREST_FEATURES_REFUSED:
            raise Error(config.features.refusal)
        if config.refusal != "":
            raise Error(config.refusal)
    # THE FIT OUTPUTS (FM_FLAG_FIT_DST): fresh zero-filled Arrays the fit writes directly, as the door's
    # `admitted_array` / `admitted_vector` destinations (no copy after the fit; the model owns them).
    var oob = 0
    if not et and config.oob_score:
        oob = 1 if classifier else 2
    var oob_array = PythonObject(None)
    var importance = PythonObject(None)
    var destinations: List[Int64] = [0, 0]
    if oob == 1:
        oob_array = admitted_array(Python.tuple(x.rows, classes), "<f8", context)
        destinations[1] = Int64(trees_address(oob_array))
    elif oob == 2:
        oob_array = admitted_vector(x.rows, "<f8", context)
        destinations[1] = Int64(trees_address(oob_array))
    if importances:
        importance = admitted_vector(x.cols, "<f4", context)
        destinations[0] = Int64(trees_address(importance))
    if oob != 0 or importances:
        flags |= FM_FLAG_FIT_DST
    # `MOJOLEARN_FOREST_EXPORT` ('into', the default, or the diagnostic 'verify'; anything else refused), read once
    # per fit where the door read it, after its UNPACK and before the fit (7b019d6288^ trees_public_forest_door.mojo
    # `_launch_on`): wave 4d dropped it, so a bad value fitted silently and 'verify' compared nothing (lane
    # TFIX2-TREES). The member compares the export under FM_FLAG_EXPORT_VERIFY.
    if forest_export_selection() == "verify":
        flags |= FM_FLAG_EXPORT_VERIFY
    # RUN: NEW + FIT (the previous fit's state goes first: one fitted state per model).
    member_held_drop(model)
    var call = member_new(plan)
    call.x = MemberMatrix(x.address, x.rows, x.cols, MEMBER_F32)
    call.y = y_matrix
    call.classes = classes
    if weights:
        call.weights = MemberMatrix(weights.value().address, x.rows, 1, MEMBER_F32)
    call.flags = flags
    if shard:
        call.value = Float64(start)
    if (flags & FM_FLAG_FIT_DST) != 0:
        call.dst = MemberMatrix(Int(destinations.unsafe_ptr()), 1, 2, MEMBER_I64)
    var notices = List[Float64]()
    try:
        # THE GIL (audit w7 R1-TREE): the door's fit released the GIL around the image's fit body (the GPU
        # images' `params.gil_free` branch, the host images' `forest_host_entry_releases`); the member marks its
        # entry GIL-free (core/forest_member_run.mojo `_fit`), so the release is here, around the whole
        # GIL-free member call (MEMBER_GIL_FREE), as the GBDT door does.
        with GILReleased(Python()):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
        # The fit's notices (the door's `_rf_fit_notices`; none on ExtraTrees), raised before the model is
        # stored, as the door.
        member_notices_take(plan, call.state, notices)
        member_fit_notices_raise(notices, context)
        call.block = FM_BLOCK_FIT_LOOP
        call.flags = 0
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var loop = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        forest_fit_loop_store(fields, Int(loop[0]), Int(loop[1]))
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = native
        _ = x
        _ = labels_codes
        _ = oob_array
        _ = importance
        member_free(plan, call)
        raise error^
    _ = x  # the borrowed training words stay alive through the fit above
    _ = labels_codes  # the class codes the fit read
    _ = target^  # the float32 targets the fit read
    _ = weights^  # the row weights the fit read
    _ = len(destinations)  # the fit read the destination words through their address
    _ = _tree_pack_views(model, fields, context, native, plan, call.state, engine == "parallel_groves", importance,
                         et, oob, oob_array, PythonObject(None), True)


def _tree_hold(model: PythonObject, fields: PythonObject, kind: String, context: PythonObject,
    native: PythonObject, mode: String, groves: Bool) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD (above): the held state, or one IMPORTED once from the fitted arrays and kept,
    with the fields re-pointed to its views."""
    var nk = trees_keys()
    # THE OBJECT KEY: each field's data address and its identity (the object the address is read from).
    var keys = List[Int](capacity=2 * _TREE_NAMES)
    var offsets = py_item(fields, nk[].k__offsets)
    member_held_key(keys, offsets, _tree_address(offsets))
    var colid = py_item(fields, nk[].k__colid)
    member_held_key(keys, colid, _tree_address(colid))
    var quesval = py_item(fields, nk[].k__quesval)
    member_held_key(keys, quesval, _tree_address(quesval))
    var left = py_item(fields, nk[].k__left_child)
    member_held_key(keys, left, _tree_address(left))
    var leaves = py_item(fields, nk[].k__leaves)
    member_held_key(keys, leaves, _tree_address(leaves))
    var words: List[Float64] = [1.0 if groves else 0.0]
    var held = member_held_object_view(model, native, context, keys, words)
    if held.published:
        return held^
    # A miss: the plan of this mode's image and engine (the fitted configuration's words; an imported state
    # reads only the head words), one IMPORT, the re-point.
    var classifier = kind.endswith("_classifier")
    var et = kind.startswith("et_")
    var family = _forest_family(kind)
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, native, context)
    if prior.published and prior.plan.family == family:
        swap(plan, prior.plan)
    else:
        plan.family = family
        plan.kind = 0 if classifier else 1
        plan.route = forest_member_route(native, et)
        plan.member = member_resolve_family(family, plan.route)
    # The door's snapshot routes (resident, strict) took only exact mojolearn Arrays (`_snapshot`: "forest model
    # arrays must have their original flat dtypes"); its sequential walk viewed any buffer. Kept here, once per
    # miss (wave 5 audit A3); the flat dtypes are checked by the import for every route.
    if forest_route(groves, xf_caps(plan.route.entry)) != FOREST_ROUTE_SEQUENTIAL:
        var array_class = py_item(context, classical_keys()[].k_array_class)
        var names = Python.tuple("_offsets", "_colid", "_quesval", "_left_child", "_leaves")
        for i in range(_TREE_NAMES):  # driver-loop: over the five model arrays
            if py_type(py_item(fields, names[i])) is not array_class:
                raise Error("forest model arrays must have their original flat dtypes")
    # A FITTED forest (Andrew 2026-12-06): the words come from its stored fitted configuration (`_cfg`,
    # `forest_member_fitted_words`), never from its constructor parameters, so a deep copy, an unpickle or a model
    # with a parameter deleted or reassigned by hand predicts as the recorded model does, as scikit-learn's
    # predict reads no constructor parameter. Before, this miss re-ran `forest_member_admit_common`
    # (`forest_get_params`: a deleted parameter raised AttributeError on the copy only). Without `_cfg` the
    # admission is kept.
    if forest_has_constructor_parameters(fields, py_type(model)):
        var fitted = forest_member_fitted_words(model, kind, mode, groves, context)
        if fitted:
            plan.params = fitted.take()
        else:
            var owner = MemberOwner()
            if not forest_member_admit_common(model, plan.kind, _forest_prefix(kind), context, owner,
                                              caller_rows=True):
                raise Error("RuntimeError: mojolearn: this forest has no member configuration")
            plan.params = owner.plan.params.copy()
    else:
        # An inference-only archive (a loaded model: no constructor parameters) predicts on an IMPORTED state,
        # which reads only the head words (kind, layout, tier, engine), as the old door's predict read only the
        # fitted fields (7b019d6288^ trees_public_forest_door.mojo `_stage`). Its admission asked for the
        # constructor parameters and refused every predict of a loaded forest (wave 4d, 7b019d6288; lane
        # TFIX2-TREES). Fit, get_params and cloning still refuse it in their own words.
        plan.params = forest_member_saved_words(0.0 if classifier else 1.0, et, groves)
    plan.params[8] = 1.0 if mode == "fast" else 0.0
    plan.params[9] = 1.0 if groves else 0.0
    # THE BORROWED BLOCKS (wave 7b TREE-D D4; core/forest_member_run.mojo FM_FLAG_BORROW): a model that holds no
    # state (a load, an unpickle, a ParallelForestPredictor snapshot whose fields are the user's model's views)
    # is not copied: the state reads the five arrays where they are and the new owner pins them, so the forest
    # lives once on the host, as with the old door (it read the fields by address per call). A model that holds
    # a state already (an assigned field, a device or engine change) imports a copy, as before: borrowing there
    # from its own previous owner's views would keep that owner (and its device snapshot) alive, one more per
    # such miss.
    var lent_pins = PythonObject(None)
    var state: Int
    if member_held_refit_view(model).published:
        state = forest_member_state_common(model, context, plan, query=True)
    else:
        lent_pins = Python.list()
        state = forest_member_state_lent(model, context, plan, lent_pins)
    # `feature_importances_` and the out-of-bag outputs are the model's own Arrays: never re-pointed (nor
    # imported: `query`, wave 6 lane ANB).
    held.keeper = _tree_pack_views(model, fields, context, native, plan, state, groves, PythonObject(None), False,
                                   0, PythonObject(None), lent_pins, False)
    held.plan = plan^
    held.state = state
    held.published = True
    return held^


def tree_public_snapshot(model: PythonObject, kind: String, context: PythonObject, native: PythonObject,
    mode: String, groves: Bool) raises -> Int:
    """The forest explainers' device-model gate (bindings/trees_agnostic_native_door.mojo `_device_forest`; wave
    5 audit A3b). It was the forest door's `_resident`, which prepared a device snapshot of the five model arrays
    in the tree resident table: the door's predict read that same snapshot, so a model both explained and
    predicted uploaded its forest once. Since predict runs on the member (its snapshot in the member slot), that
    table entry was a second upload no predict read. Now: the model's held state (`_tree_hold`: a hit, or one
    IMPORT with the five fields re-pointed to its read-only views, as a predict's first call) and its predict
    snapshot, built once in the slot and the same one every predict reads (FM_BLOCK_SNAPSHOT; the build
    validates the forest as `_resident`'s did). Returns the snapshot handle (0: none kept). Raises where
    `_resident` raised: the engine has no resident route on this image, the model is not fitted, or its arrays
    are refused (the hold's miss refusals, the snapshot routes' exact-Array rule included)."""
    var caps = xf_caps(forest_key(native))
    if not groves and (caps & XF_CAP_ORDERED_RESIDENT) == 0:
        raise Error("resident forest preparation requires parallel_groves")
    var fields = py_fields(model)
    if not py_contains(fields, trees_keys()[].k__offsets):
        raise Error("RuntimeError: this estimator is not fitted yet")
    var held = _tree_hold(model, fields, kind, context, native, mode, groves)
    var call = MemberCall(held.plan.route, held.state)
    call.block = FM_BLOCK_SNAPSHOT
    call.flags = 0
    _ = member_call(held.plan.member, MEMBER_OP_EXPORT, call)
    var handle = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)[0])
    _ = held.keeper  # the owner (and the state) stay alive through the call above
    return handle


def tree_public_predict(model: PythonObject, kind: String, x: AdmittedX, proba: Bool, codes: Bool,
    context: PythonObject, public: Bool = True) raises -> PythonObject:
    """The public door's predict / predict_proba / codes for every forest class on its held member state
    (`forest_public_predict`'s contract): `x` is the public door's admitted, width-checked X (its finite test
    deferred). A random-splitter tree predicts through its inner forest, whose own fitted state and width are
    checked as the door did. Refusals name the public estimator. `public` False (`tree_args_predict`, the
    internal operations): the door's internal predict (`_predict_input` -> `_predict_staged`), which tested no
    word of X for finiteness and passed the entries' own refusals through: no deferred scan, no rewording."""
    var fields = py_fields(model)
    var nk = trees_keys()
    var target = model
    var target_kind = kind
    if kind.startswith("dt_"):
        var inner = py_get(fields, nk[].k__random_inner)
        if inner is not None:
            target = inner
            fields = py_fields(inner)
            target_kind = forest_kind(inner, context)
            if not py_contains(fields, nk[].k__offsets):
                raise Error("RuntimeError: this estimator is not fitted yet")
            trees_check_features(x.cols, Int(py=py_item(fields, nk[].k_n_features_in_)))
    if not py_contains(fields, nk[].k__offsets):
        raise Error("RuntimeError: this estimator is not fitted yet")
    var mode = forest_effective_mode(fields, context)
    var native = _forest_table(context, mode, target_kind.startswith("et_"))
    var groves = _engine(fields, mode) == "parallel_groves"
    var held = _tree_hold(target, fields, target_kind, context, native, mode, groves)
    var est = classical_estimator_name(model)
    var rows = x.rows
    var classifier = target_kind.endswith("_classifier")
    var outputs = Int(py=py_item(fields, nk[].k__num_outputs))
    # A decoded public predict: the codes in the door's dtype (below). The internal codes pair (AdaBoost's
    # members, the score) takes int32 codes, the dtype both readers narrow to (`_member_codes`,
    # `labels_score_from_codes`): no narrowing pass there.
    var label_codes = classifier and not proba and not codes
    # The door's stage (`_stage`: caps and the route state, read per call as here), only where it is read: the
    # deferred finite test and a decoded predict's code dtype.
    var labels_route = False
    # THE GIL (audit w7 R1-TREE), read where the door read it: the host image's binding entry released the GIL
    # around its sequential walk (XF_PREDICT) and its strict walk (XF_STRICT_PREDICT) only
    # (`forest_host_entry_releases`); the GPU images and the host resident (groves) route held it. The member
    # marks its entry GIL-free, so the release is decided here, once per call: the host image (vendor word 0)
    # off the resident route. The caps word is read only where the door's `_stage` needed it or for this test.
    var host_image = held.plan.route.vendor == 0
    var caps = 0
    if host_image or not x.finite or label_codes:
        caps = xf_caps(held.plan.route.entry)
    var release = host_image and forest_route(groves, caps) != FOREST_ROUTE_RESIDENT
    if not x.finite or label_codes:
        var trees = Int(py=py_item(fields, nk[].k__n_trees))
        var state = ForestState(held.plan.route.entry, 0, caps, mode == "fast", groves, x.cols, trees, outputs)
        # The door's deferred finite test (`_public_deferred`): the resident route tests the words it uploads,
        # the sequential and strict routes test nothing, so the host scan runs before them.
        # The internal operations (`public` False) never ran it (audit w7 R1-TREE: 7b019d6288 made every AdaBoost
        # member predict and every CV fold score pay this O(n d) scan of the same X).
        if (public and not x.finite and state.route != FOREST_ROUTE_RESIDENT
                and not trees_finite_f32(x.address, rows * x.cols)):
            admitted_finite_refuse(1, est)
        labels_route = label_codes and forest_labels_route(state)
    var result: PythonObject
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(x.address, rows, x.cols, MEMBER_F32)
    var op = MEMBER_OP_PREDICT
    if proba:
        result = admitted_array(Python.tuple(rows, outputs), "<f4", context)
        call.dst = MemberMatrix(trees_address(result), rows, outputs, MEMBER_F32)
        op = MEMBER_OP_PREDICT_PROBA
    elif classifier:
        # Decoded predict: the door's code dtype (`_codes_staged`), the fused labels int32, else the argmax int64,
        # written by the member in that dtype (no widening pass in `trees_decode_labels` where the door had none).
        if labels_route or codes:
            result = admitted_vector(rows, "<i4", context)
            call.dst = MemberMatrix(trees_address(result), rows, 1, MEMBER_I32)
        else:
            result = admitted_vector(rows, "<i8", context)
            call.dst = MemberMatrix(trees_address(result), rows, 1, MEMBER_I64)
    else:
        result = admitted_vector(rows, "<f4", context)
        call.dst = MemberMatrix(trees_address(result), rows, 1, MEMBER_F32)
    try:
        # THE GIL (`release` above): around the whole GIL-free member call (MEMBER_GIL_FREE) where the door's
        # walk ran released; held where the door held it (a user's X read with the GIL held stays so).
        if release:
            with GILReleased(Python()):
                _ = member_call(held.plan.member, op, call)
        else:
            _ = member_call(held.plan.member, op, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = result
        _ = held.keeper  # OBLIGATION 1: named on the refusal path too, past the released window
        if public and not x.finite:
            admitted_finite_entry_refuse(error, est)
        raise error^
    _ = held.keeper  # the owner (and the state) stay alive through the call above
    if proba:
        # ExtraTrees: the vote widened to float64 (the door's `_proba_staged`); every other family float32.
        if target_kind.startswith("et_"):
            return _widen(result, Python.tuple(rows, outputs), context)
        return result
    if not classifier:
        return result
    var classes = py_item(fields, nk[].k_classes_)
    if codes:
        return Python.tuple(classes, result)
    return trees_decode_labels(classes, result, context)


def tree_args_predict(model: PythonObject, X: PythonObject, proba: Bool, codes: Bool,
    context: PythonObject) raises -> PythonObject:
    """The internal `trees_forest_predict` / `_predict_proba` / codes operations (`forest_predict`,
    `forest_predict_proba`, `forest_predict_codes`: AdaBoost's members and the internal score): the door's
    `_predict_input` (fitted, X as C-order float32 with no finite test, as the door's internal predict, the
    fitted width), then `tree_public_predict` with `public=False`. `codes`: `(classes_, codes)` of a classifier."""
    var kind = forest_kind(model, context)
    if codes and not kind.endswith("_classifier"):
        raise Error("TypeError: forest class codes require a classifier")
    var fields = py_fields(model)
    var nk = trees_keys()
    if not py_contains(fields, nk[].k__offsets):
        raise Error("RuntimeError: this estimator is not fitted yet")
    var x = admit_f32(X, 2, "X", context, finite=False)
    trees_check_features(x.cols, Int(py=py_item(fields, nk[].k_n_features_in_)))
    return tree_public_predict(model, kind, x, proba, codes, context, public=False)


def tree_args_score(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The internal `trees_score_forest` operation (`forest_score`): (X, y, sample_weight) scored through
    `tree_args_predict`, as the door's."""
    var shape = trees_shape_of(args[1], context)
    if len(shape) != 1:
        raise Error("score requires one-dimensional targets")
    if forest_kind(model, context).endswith("_classifier"):
        return _score_codes(model, tree_args_predict(model, args[0], False, True, context), args[1], args[2],
                            shape[0], context)
    return _score_values(model, tree_args_predict(model, args[0], False, False, context), args[1], args[2],
                         shape[0], context)


def tree_public_score(model: PythonObject, kind: String, x: AdmittedX, y: PythonObject,
    sample_weight: PythonObject, context: PythonObject) raises -> PythonObject:
    """`forest_score_public` with the predictions of `tree_public_predict`, for every forest class."""
    var shape = trees_shape_of(y, context)
    if len(shape) != 1:
        raise Error("score requires one-dimensional targets")
    if kind.endswith("_classifier"):
        return _score_codes(model, tree_public_predict(model, kind, x, False, True, context), y, sample_weight,
                            shape[0], context)
    return _score_values(model, tree_public_predict(model, kind, x, False, False, context), y, sample_weight,
                         shape[0], context)
