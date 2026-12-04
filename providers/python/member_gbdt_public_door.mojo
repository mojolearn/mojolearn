# SPDX-License-Identifier: Apache-2.0
"""THE PUBLIC DOOR of GradientBoosting's predicts and of its two scikit-learn adapters' on the Gbdt member
(gbdt/gbdt_member.mojo, kind 1: the booster; an adapter predicts through its `_learner_`, a GradientBoosting),
lane typed-core-L3, wave 4f. It replaces the bodies of bindings/trees_public_gbdt_door.mojo's `gbdt_predict` /
`gbdt_predict_proba` / `gbdt_predict_classes` / `adapter_*` (same names, the same refusals in their order and
words, the same X admission (`_fitted_x`), the same image entries, output dtypes and shapes). UNPACK and PACK
only: every predict route runs in the member.

THE HOLD (bindings/member_held_view_door.mojo, the view hold): the fitted state is the model text `model_` and
its category map. The device copy the door kept in the fields (`_resident`: a tuple whose drop released it) is
the state's resident model now (prepared on its first predict, released when the state is freed). A hit is the
identity of the text object (the door's `cached[2] is text`) and of the map object, compared with the owner's;
both objects are PINNED by the owner, so neither identity can be reused while it lives. (An in-place write into
the map's words is not seen: the state holds a copy; the door re-read the map at every predict.) A new `model_`
(a refit, a load, an assignment) misses and imports ONCE (`gbdt_member_state(predict_only=True)`: the text,
the dimensions, the map; what the door's predict read), an equal new str included (the door also matched an
equal text; one re-import on that edge). The owner is keyed by the gbdt table of the model's mode (the door's
`cached[1] is table`), for the plan key and the context both: the state depends on nothing else.
Per miss, once: the gbdt entry, its resident capability (kept in `route.flags`, so a hit asks the image
nothing the door did not), and, on the host image (vendor 0) for a model with CTR records, the forest host
entry of the CPU tree owner (`route.fourth`: the member's CPU CTR apply, the door's `host_tree_ctr_predict`);
the door connected that owner on the first such predict too.

Per call (a hit), against the door: the door's field reads (model_, loss, approx_dim_ / n_classes_ where it
read them, the map once), one record read and two identity compares (the door: a tuple read and two identity
tests), no gbdt entry resolve (the door: one per call), no resident capability call (the door: one per call),
no UTF-8 span read (the door: one per host predict), no CTR text search (the door: one per CPU predict).
SERIAL BY NATURE: one public operation's UNPACK / PACK.
"""
from std.python import Python, PythonObject
from bindings.py_balanced import py_get, py_item, py_fields, py_type
from bindings.trees_keys_unpack import trees_keys
from bindings.trees_public_gbdt_door import (
    gbdt_table, gbdt_entry_of, gbdt_has_ctr, gbdt_host_tree_context, _field, _int, _repr, _text_span,
    _is_multi_output, _is_binary, _multi_output_symmetric, _adapter_fitted,
)
from bindings.trees_public_inputs_door import trees_reshape, trees_address, trees_decode_labels, trees_forest_x
from bindings.admitted_input_unpack import AdmittedX, admit_f32, admitted_vector, admitted_array
from bindings.gbdt_category_unpack import gbdt_category_block_list, gbdt_category_admit, gbdt_category_apply
from bindings.host_tree_native_door import host_tree_key
from bindings.member_held_view_door import MemberHeldView, member_held_view, member_held_view_keep
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.gbdt_config_run import GbdtConfig, gbdt_config_words
from providers.python.member_gbdt_boundary_door import gbdt_member_state
from gbdt.fit_calls import xg_resident
from gbdt.gbdt_member import (
    GB_FLAG_X_COLUMN_MAJOR, GB_FLAG_X_CODED, GB_FLAG_CLASSES, GB_FLAG_SYMMETRIC, GB_FLAG_BINARY_OUT,
)
from core.entry_table import entry_ref_mode, entry_ref_vendor
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.member_families import MEMBER_FAMILY_GBDT
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_free, member_resolve_family,
    MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64,
)

#: `route.flags` of a held gbdt plan: the image holds resident models (XG_CAP_RESIDENT, read once per miss),
#: so X is admitted in either order (the door's `_fitted_x(layout=handle >= 0)`).
comptime _ROUTE_RESIDENT = 1
#: `route.flags`: the model carries a category map (the hold's key includes the map's identity), so `_gbdt_x`
#: codes its categorical columns and the member is told so (GB_FLAG_X_CODED).
comptime _ROUTE_CODED = 2


def _gbdt_x(fields: PythonObject, X: PythonObject, category_map: PythonObject, layout: Bool,
    context: PythonObject) raises -> AdmittedX:
    """The door's `_fitted_x` (moved; its fitted test is the caller's): a model fitted with cat_features admits
    its categorical columns like the fit's (numbers, text or None) and codes them through the map, searched in
    place; any other X is admitted in the entry's layout (`layout`: a resident image takes either order, else
    column-major), then the fitted width."""
    var nk = trees_keys()
    if category_map is not None:
        var fitted_width = _int(py_item(fields, nk[].k_n_features_in_))
        var cat_columns = gbdt_category_block_list(category_map, fitted_width, context)
        var cat_keys = List[UInt64]()
        var xc = gbdt_category_admit(X, "X", cat_columns, cat_keys, context)
        if xc.cols != fitted_width:
            raise Error("mojolearn: model was fitted on " + String(fitted_width) + " features, got " + String(xc.cols))
        gbdt_category_apply(xc, cat_keys, category_map, fitted_width, context)
        return xc^
    var x = trees_forest_x(X, "X", context) if layout else admit_f32(X, 2, "X", context, order="F", finite=False)
    var fitted = _int(py_item(fields, nk[].k_n_features_in_))
    if x.cols != fitted:
        raise Error("mojolearn: model was fitted on " + String(fitted) + " features, got " + String(x.cols))
    return x^


def _gbdt_hold(model: PythonObject, fields: PythonObject, text: PythonObject, category_map: PythonObject,
    table: PythonObject, context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE HOLD (module note): the held state of `model`, or one imported once from its fields and
    kept. `text` is the fitted `model_` (the caller refused None), `category_map` its `category_map_` (None
    without cat_features), each read once per call by the caller. The keys are the two objects' identities:
    both are pinned by the owner, so a live owner's words name no other object."""
    var views = List[Int](capacity=2)
    views.append(Int(text._obj_ptr))
    views.append(Int(category_map._obj_ptr))
    var held = member_held_view(model, table, table, views, List[Float64]())
    if held.published:
        return held^
    var nk = trees_keys()
    # The door's refusal of a model text that is not a str (`_text_span`, at every predict before).
    var nbytes = 0
    _ = _text_span(text, nbytes)
    # A miss: the route of the model's gbdt image (the door's `gbdt_entry_of`), its resident capability, the
    # CPU CTR owner's entry where the door would have taken that route; then ONE import.
    var entry = gbdt_entry_of(table)
    var vendor = entry_ref_vendor(entry)
    var route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    route.mode = entry_ref_mode(entry)
    route.vendor = vendor
    route.entry = entry
    route.flags = (_ROUTE_RESIDENT if xg_resident(entry) else 0) | (_ROUTE_CODED if category_map is not None else 0)
    var pins = Python.tuple(table, text, category_map)
    if vendor == 0 and gbdt_has_ctr(text):
        # The CPU restatement of a CTR model's apply (`HostGBDT`'s kernels), as the door's predict.
        var host = gbdt_host_tree_context()
        route.fourth = host_tree_key(host)
        route.has_fourth = True
        pins = Python.tuple(table, text, category_map, host)
    var plan = MemberPlan()
    plan.family = MEMBER_FAMILY_GBDT
    plan.kind = 1
    plan.route = route
    plan.member = member_resolve_family(MEMBER_FAMILY_GBDT, plan.route)
    # NEW's words: the booster with a config carrying the fitted loss (the member's predicts read the loss and
    # the model text only, as `_host_admit`'s), no feature lists (the map is the imported block).
    var config = GbdtConfig()
    config.loss = String(py=_field(fields, model, nk[].k_loss, "loss"))
    var words: List[Float64] = [1.0]
    words.extend(gbdt_config_words(config))
    words.append(0.0)
    words.append(0.0)
    plan.params = words^
    var state = gbdt_member_state(model, fields, context, PythonObject(None), plan, predict_only=True)
    try:
        held.keeper = member_held_view_keep(model, table, table, pins, plan, state, views^, List[Float64]())
    except error:
        if not member_held_type_ready():
            var call = MemberCall(plan.route, state)
            member_free(plan, call)
        raise error^
    held.plan = plan^
    held.state = state
    held.published = True
    return held^


def _x_resident(held: MemberHeldView) -> Bool:
    return (held.plan.route.flags & _ROUTE_RESIDENT) != 0


def _gbdt_call(held: MemberHeldView, x: AdmittedX, flags: Int) raises -> MemberCall:
    """The member call over the admitted X: its layout (column-major unless C-order, the door's
    `row_major = c_order`) and, for a model with a category map, X coded already by `_gbdt_x`."""
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(x.address, x.rows, x.cols, MEMBER_F32)
    call.flags = flags
    if not x.c_order:
        call.flags |= GB_FLAG_X_COLUMN_MAJOR
    if (held.plan.route.flags & _ROUTE_CODED) != 0:
        call.flags |= GB_FLAG_X_CODED
    return call^


def gbdt_predict(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`GradientBoosting.predict`: raw float32 scores (rows, or rows x approx_dim)."""
    var fields = py_fields(model)
    var nk = trees_keys()
    var text = _field(fields, model, nk[].k_model_, "model_")
    if text is None:
        raise Error("RuntimeError: mojolearn: predict() before fit()")
    var table = gbdt_table(fields, context)
    var category_map = py_get(fields, nk[].k_category_map_)
    var held = _gbdt_hold(model, fields, text, category_map, table, context)
    var dim = _int(py_item(fields, nk[].k_approx_dim_))
    var x = _gbdt_x(fields, X, category_map, _x_resident(held), context)
    var rows = x.rows
    var out = admitted_vector(rows * dim, "<f4", context)
    var call = _gbdt_call(held, x, 0)
    call.dst = MemberMatrix(trees_address(out), rows, dim, MEMBER_F32)
    _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    _ = held.keeper  # the owner (and the state) stay alive through the call above
    _ = x^
    if dim == 1:
        return out
    return trees_reshape(out, Python.tuple(rows, dim), context)


def gbdt_predict_proba(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`GradientBoosting.predict_proba`: softmax (MultiClass), elementwise sigmoid (MultiClassOneVsAll), float32
    rows x classes; or float64 `[1 - p, p]` (Logloss, CrossEntropy)."""
    var fields = py_fields(model)
    var nk = trees_keys()
    var loss = _field(fields, model, nk[].k_loss, "loss")
    var multi = _is_multi_output(loss)
    if not multi and not _is_binary(loss):
        raise Error("mojolearn: predict_proba is defined for Logloss, "
                    + "CrossEntropy, MultiClass and MultiClassOneVsAll; this model was fitted with "
                    + _repr(loss) + ". Use predict() and apply the link "
                    + "yourself.")
    var text = _field(fields, model, nk[].k_model_, "model_")
    if text is None:
        raise Error("RuntimeError: mojolearn: predict_proba() before fit()")
    var table = gbdt_table(fields, context)
    var category_map = py_get(fields, nk[].k_category_map_)
    var held = _gbdt_hold(model, fields, text, category_map, table, context)
    var width = _int(py_item(fields, nk[].k_n_classes_)) if multi else 2
    var x = _gbdt_x(fields, X, category_map, _x_resident(held), context)
    var rows = x.rows
    var out: PythonObject
    var call = _gbdt_call(held, x, 0)
    if multi:
        out = admitted_vector(rows * width, "<f4", context)
        call.dst = MemberMatrix(trees_address(out), rows, width, MEMBER_F32)
    else:
        out = admitted_array(Python.tuple(rows, 2), "<f8", context)
        call.dst = MemberMatrix(trees_address(out), rows, 2, MEMBER_F64)
    _ = member_call(held.plan.member, MEMBER_OP_PREDICT_PROBA, call)
    _ = held.keeper  # the owner (and the state) stay alive through the call above
    _ = x^
    if multi:
        return trees_reshape(out, Python.tuple(rows, width), context)
    return out


def gbdt_predict_classes(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`GradientBoosting.predict_classes`: int64 class codes; under FAST the resident direct-class kernels where
    they apply, else the argmax of `predict_proba` (the member's `_booster_classes`)."""
    var fields = py_fields(model)
    var nk = trees_keys()
    var loss = _field(fields, model, nk[].k_loss, "loss")
    if not _is_multi_output(loss) and not _is_binary(loss):
        raise Error("mojolearn: predict_classes needs a classification loss; "
                    + "this model was fitted with " + _repr(loss) + ".")
    var text = _field(fields, model, nk[].k_model_, "model_")
    if text is None:
        raise Error("RuntimeError: mojolearn: predict_proba() before fit()")
    var table = gbdt_table(fields, context)
    var category_map = py_get(fields, nk[].k_category_map_)
    var held = _gbdt_hold(model, fields, text, category_map, table, context)
    var flags = GB_FLAG_CLASSES
    # The door's `_multi_output_symmetric`, read where it read it (a fast image, a multi-output loss).
    if held.plan.route.mode == 0 and not _is_binary(loss) and _multi_output_symmetric(fields, model):
        flags |= GB_FLAG_SYMMETRIC
    var x = _gbdt_x(fields, X, category_map, _x_resident(held), context)
    var rows = x.rows
    var out = admitted_vector(rows, "<i8", context)
    var call = _gbdt_call(held, x, flags)
    call.dst = MemberMatrix(trees_address(out), rows, 1, MEMBER_I64)
    _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    _ = held.keeper  # the owner (and the state) stay alive through the call above
    _ = x^
    return out


# ------------------------------------------------------------- adapters


def adapter_decision_function(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`GradientBoostingClassifier.decision_function` and `GradientBoostingRegressor.predict`: the learner's raw
    scores."""
    return gbdt_predict(_adapter_fitted(model, context), X, context)


def _adapter_binary(model: PythonObject, X: PythonObject, probabilities: Bool, context: PythonObject) raises -> PythonObject:
    """`_GBDTAdapter._binary_output`: FAST labels straight from the learner's class kernels; else the learner's
    margins through the image's binary probability or class kernel (the member's GB_FLAG_BINARY_OUT: the
    margins' finiteness refusal and XG_BINARY, in the member)."""
    var fields = py_fields(model)
    var nk = trees_keys()
    var mode = py_get(fields, nk[].k_numeric_mode_)
    if not probabilities and mode is not None and Bool(py=mode == PythonObject("fast")):
        var learner = py_get(fields, nk[].k__learner_)
        if learner is None:
            raise Error("AttributeError: '" + String(py_type(model).__name__) + "' object has no attribute '_learner_'")
        return gbdt_predict_classes(learner, X, context)
    var learner = _adapter_fitted(model, context)
    var own = py_fields(learner)
    var text = _field(own, learner, nk[].k_model_, "model_")
    if text is None:
        raise Error("RuntimeError: mojolearn: predict() before fit()")
    var table = gbdt_table(own, context)
    var category_map = py_get(own, nk[].k_category_map_)
    var held = _gbdt_hold(learner, own, text, category_map, table, context)
    var x = _gbdt_x(own, X, category_map, _x_resident(held), context)
    var rows = x.rows
    var call = _gbdt_call(held, x, GB_FLAG_BINARY_OUT)
    var output: PythonObject
    if probabilities:
        output = admitted_array(Python.tuple(rows, 2), "<f4", context)
        call.dst = MemberMatrix(trees_address(output), rows, 2, MEMBER_F32)
    else:
        output = admitted_vector(rows, "<i4", context)
        call.dst = MemberMatrix(trees_address(output), rows, 1, MEMBER_I32)
    _ = member_call(held.plan.member, MEMBER_OP_PREDICT_PROBA if probabilities else MEMBER_OP_PREDICT, call)
    _ = held.keeper  # the owner (and the state) stay alive through the call above
    _ = x^
    return output


def adapter_predict_proba(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    return _adapter_binary(model, X, True, context)


def adapter_codes(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_binary_output(X, False)`: the class codes `score` compares."""
    return _adapter_binary(model, X, False, context)


def adapter_predict(model: PythonObject, X: PythonObject, context: PythonObject) raises -> PythonObject:
    """`GradientBoostingClassifier.predict`: the class codes decoded through `classes_`."""
    _ = _adapter_fitted(model, context)
    var codes = _adapter_binary(model, X, False, context)
    var nk = trees_keys()
    return trees_decode_labels(py_item(py_fields(model), nk[].k_classes_), codes, context)
