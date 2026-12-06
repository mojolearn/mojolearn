# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Cd family; RUN is core/cd_member.mojo.
Published kinds: 0 ElasticNet, 1 Lasso (`_mojolearn_member =
(MEMBER_FAMILY_CD, kind)` on each class).

  * `cd_member_admit` (UNPACK, once per member): the estimator's own
    refusals (bindings/x_linear_cd_unpack.mojo `_xl_cd_validate`), its own
    route (bindings/x_linear_route_unpack.mojo `xl_route(..., cd=True)`: the
    solver entry; a hit is one record read), the x_metrics program entry of the
    process's tier on the route's device in the route's fifth slot when that
    image is loaded, and the 7 parameter words (core/cd_member.mojo
    docstring). An explicit host inference class (no fit) is not admitted.
  * `cd_member_pack` (PACK): the fitted attributes `xl_cd_fit_pack` writes
    (bindings/x_linear_cd_pack.mojo), in its order; the member borrowed X,
    so `input_copied_` and `fortran_copied_` are False.
  * `cd_member_state` (UNPACK): a member state from a fitted estimator.

SERIAL BY NATURE: one member's admission or publication; a caller runs its
members in parallel.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.admitted_input_unpack import (
    admit_x_unrecorded, admit_f32, admit_weight_words, admitted_vector, classical_view,
)
from bindings.classical_arrays_door import classical_c_order, classical_is_f32
from bindings.classical_labels_door import labels_address, labels_shape_of
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view,
)
from bindings.member_view_array_pack import member_view_native_array
from bindings.py_balanced import py_call, py_type, py_contains, py_fields
from bindings.x_linear_common_unpack import _b, _name, _class_attr
from bindings.x_linear_cd_unpack import _CD_SPARSE
from bindings.x_linear_route_unpack import XLinearOps
from core.member_abi import member_resolve_family, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_X_F_ORDER
from core.member_families import MEMBER_FAMILY_CD
from bindings.admitted_input_unpack import admit_x
from bindings.classical_arrays_door import classical_array, classical_address
from bindings.member_owner_unpack import MemberOwner
from bindings.py_balanced import py_get, py_item, py_setitem
from bindings.x_linear_common_unpack import _truth, _float, _int, _xl_words
from bindings.x_linear_keys_unpack import x_linear_keys
from bindings.x_linear_cd_unpack import _xl_cd_validate, xl_cd_host_fit_words
from bindings.x_linear_route_unpack import xl_route, xl_ops_require, xl_host_only
from core.hostptr import f32_ptr
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_COEF, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE, MEMBER_F64,
)
from core.cd_member import CD_MEMBER_ELASTIC_NET, CD_MEMBER_LASSO, CD_MEMBER_PARAMS
from bindings.metrics_route_boundary_door import member_metrics_program_fifth
from bindings.device_route_boundary_door import device_route_value


def cd_member_words(fields: PythonObject, context: PythonObject, kind: Int) raises -> List[Float64]:
    """The 7 parameter words of core/cd_member.mojo, read as the estimator's
    own fit door read them (after `_xl_cd_validate`)."""
    var nk = x_linear_keys()
    var shuffle = _int(py_item(context, nk[].k_cd_selection)[py_item(fields, nk[].k_selection)]) != 0
    var words: List[Float64] = [Float64(kind), 1.0 if _truth(py_item(fields, nk[].k_fit_intercept)) else 0.0,
        Float64(_int(py_item(fields, nk[].k_max_iter))), _float(py_item(fields, nk[].k_alpha)),
        _float(py_item(fields, nk[].k_l1_ratio)), _float(py_item(fields, nk[].k_tol)), 1.0 if shuffle else 0.0]
    return words^


def cd_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator."""
    var nk = x_linear_keys()
    if kind != CD_MEMBER_ELASTIC_NET and kind != CD_MEMBER_LASSO:
        raise Error("RuntimeError: mojolearn: unknown Cd member kind " + String(kind))
    if not owner.serving and xl_host_only(model):
        # An explicit host class predicts a saved model only: its own fit door's refusal, in its words and
        # first, as `xl_cd_fit_unpack` (lane mf-lin6; a serving caller that only predicts keeps the class's
        # own predict, `member_admit_serving` never raises). Lane w3f2-main (2026-11-24): read from the
        # class word the fit door reads (`xl_host_only`), before any route resolution; the former
        # `ops.host_only` of `xl_route` was never set (only `xl_route_host` sets it), so HostLasso and
        # HostElasticNet were fitted as members where their own fit refuses. A serving admission
        # (`owner.serving`: the caller only predicts on fitted state) is not a fit and is admitted.
        raise Error(xl_cd_host_fit_words(model))
    var ops = xl_route(model, fields, context, True)
    _xl_cd_validate(fields, context)
    xl_ops_require(ops)
    var words = cd_member_words(fields, context, kind)
    var route = device_route_value(ops.owner)
    if not route.has_fifth:
        # The x_metrics program entry of the process tier on the route's
        # device (the program the estimator's own score runs), when that
        # image is loaded.
        var metric_mode = 1 if String(py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)) == "identical" else 0
        member_metrics_program_fifth(route, metric_mode, route.vendor)
    owner.plan.route = route
    owner.plan.params = words^
    owner.pins = Python.tuple(ops.owner, ops.scope)
    return True


def cd_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: `input_copied_`, `fortran_copied_`, `coef_` (d,), `intercept_`
    (a float), `n_iter_` and `n_features_in_`, as `xl_cd_fit_pack`."""
    var nk = x_linear_keys()
    var call = MemberCall(plan.route, state)
    call.block = MEMBER_BLOCK_COEF
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var cols = call.dst.cols
    var coef = classical_array(cols, 0, context)
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(coef))), src=f32_ptr(call.dst.data), count=cols)
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var intercept = scalars[0]
    var n_iter = Int(scalars[1])
    py_setitem(fields, nk[].k_input_copied_, PythonObject(False))
    py_setitem(fields, nk[].k_fortran_copied_, PythonObject(False))
    py_setitem(fields, nk[].k_coef_, coef)
    py_setitem(fields, nk[].k_intercept_, PythonObject(intercept))
    py_setitem(fields, nk[].k_n_iter_, PythonObject(n_iter))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))


def cd_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, query: Bool = False) raises -> Int:
    """UNPACK: a new member state holding `coef_`, `intercept_` and
    `n_iter_`. The caller frees it (`member_free`). `query`: the public
    predict's hold miss, which reads coef_ as the old predict did (f2ed0dbf1e
    bindings/x_linear_cd_unpack.mojo :191, `_xl_words`: its words as they are,
    any rank, no finite scan, a Python number as one word) and n_iter_ (never
    read by predict, never published by the re-point) as 0 when it does not
    convert. META callers are unchanged."""
    var nk = x_linear_keys()
    var coefficient_source = py_get(fields, nk[].k_coef_)
    if coefficient_source is None:
        raise Error("mojolearn ElasticNet: call fit before predict")
    var coef = PythonObject(None)
    var coef_address = 0
    var cols = 0
    if query:
        var words = _xl_words(coefficient_source, "coef_", context)
        coef = words.array
        coef_address = words.address
        cols = words.rows * words.cols
    else:
        coef = admit_x(coefficient_source, 1, "coef_", context)
        coef_address = Int(py=classical_address(coef))
        cols = Int(py=coef.size)
    var intercept = _float(py_item(fields, nk[].k_intercept_))
    var n_iter = py_get(fields, nk[].k_n_iter_)
    var iterations = Float64(0.0)
    if n_iter is not None:
        if query:
            try:
                iterations = Float64(_int(n_iter))
            except:
                iterations = 0.0
        else:
            iterations = Float64(_int(n_iter))
    var scalars: List[Float64] = [intercept, iterations]
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_COEF
        call.x = MemberMatrix(coef_address, 1, cols)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 2, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = coef
    _ = len(scalars)
    return call.state


# ================================================================ THE PUBLIC DOOR
# (lane typed-core-L1, wave 4, 2026-12-04: Python out of the core). The public
# ElasticNet / Lasso fit, predict and score of bindings/x_linear_native_door.mojo
# are UNPACK -> member_call -> PACK over THIS family's member (core/cd_member.mojo),
# with THE VIEW HOLD (bindings/member_held_view_door.mojo): `coef_` IS a view of
# the member state's COEF block (a mojolearn Array, as the old door's
# `admitted_array` was, bindings/member_view_native_array_pack.mojo). UNPACK keeps
# the old door's admissions, refusals and their order and the design's layout (a
# float32 C-order design as it is, any other input one F-order float32 copy:
# MEMBER_X_F_ORDER); RUN is the member (cd_fit / cd_predict on the route's solver
# entry, the same requests); nothing here decides a route or runs a kernel. score
# stays the door's composition: this predict, then the metrics door's R^2
# (`classical_r2_score`, unchanged). Old door deleted (code recoverable at
# a360e990f9): bindings/x_linear_cd_unpack.mojo `XlCdFit`, `XlCdPredict`,
# `xl_cd_fit_unpack`, `xl_cd_predict_unpack`; bindings/x_linear_native_door.mojo
# `xl_cd_fit_pack`, `xl_cd_predict_pack` and the bodies of `xl_cd_fit` / `xl_cd_predict`.


def _cd_public_plan(model: PythonObject, entries: XLinearOps, context: PythonObject,
    fields: PythonObject, fit: Bool) raises -> MemberPlan:
    """The member plan of this estimator's route: the one its held state was
    made with (a refit resolves nothing), else resolved ONCE here (the kind
    from the class's `_mojolearn_member`; an explicit host class that only
    predicts inherits its parent's). `fit` False (the hold's import of a
    fitted model): only the kind word is read; the old predict read no fit
    parameter (a selection, alpha or max_iter changed after fit never
    refused a predict), and the member reads only word 0 outside FIT (lane
    typed-core-L1 audit, 2026-12-04)."""
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, entries.owner, context)
    var kind = CD_MEMBER_ELASTIC_NET
    if prior.published:
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        kind = Int(plan.params[0])
    else:
        # the class constant through getattr on the class: this door's context
        # connects no public class layouts, so the classical attribute door
        # refused and every Lasso was planned as kind ElasticNet (lane TFIX-B).
        # AUDIT-PYE (2026-12-05): no try / except default here any more, as in the sibling `_xl_public_plan`: every
        # class this door serves carries the marker (ElasticNet (4, 0), Lasso (4, 1), their host classes in
        # _host_solver.py, and any subclass through the class's MRO), so a failed read is a defect that must
        # refuse in its own words, not plan an ElasticNet (the silent default that hid the TFIX-B refusal).
        var mark = _class_attr(model, "_mojolearn_member")
        kind = Int(py=mark[1])
        plan.family = MEMBER_FAMILY_CD
        plan.kind = kind
        plan.route = device_route_value(entries.owner)
        plan.member = member_resolve_family(MEMBER_FAMILY_CD, plan.route)
    if fit:
        plan.params = cd_member_words(fields, context, kind)
    else:
        plan.params = List[Float64](length=CD_MEMBER_PARAMS, fill=0.0)
        plan.params[0] = Float64(kind)
    return plan^


def _cd_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int, plan_key: PythonObject, fit: Bool, copied: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write) and point `coef_` at a view of its COEF block; `fit`: also the
    other fitted attributes, in the old `xl_cd_fit_pack` order. Returns the
    owner. Used by fit and by the hold's import fallback (the re-point)."""
    var nk = x_linear_keys()
    var call = MemberCall(plan.route, state)
    var coef_address = 0
    var cols = 0
    var scalars_address = 0
    try:
        call.block = MEMBER_BLOCK_COEF
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        coef_address = call.dst.data
        cols = call.dst.cols
        call.block = MEMBER_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        scalars_address = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_address)
    # THE BLOCK LIST of the Cd family: coef_ -> COEF (a view, compared);
    # intercept_ -> SCALARS[0] (a word, compared: predict reads it); n_iter_
    # -> SCALARS[1] (a word nothing after fit reads). THE OBJECT KEY (lane
    # HK, wave 5): coef_ by its data address AND its identity, given once the
    # view is published.
    var words: List[Float64] = [scalars[0]]
    # THE SAFETY RULES 4 (lane R3-LIN): the keep's one raise before its owner takes the state is its type
    # refusal; the state is still this call's then and is freed here (it leaked)
    var owner = PythonObject(None)
    try:
        owner = member_held_object_keep(model, plan_key, context, plan_key, plan, state, words^)
    except error:
        if not member_held_type_ready():
            member_free(plan, call)
        raise error^
    var coef = member_view_native_array(owner, coef_address, cols, 0, "<f4", context)
    var keys = List[Int](capacity=2)
    member_held_key(keys, coef, coef_address)
    if not fit:
        py_setitem(fields, nk[].k_coef_, coef)
        member_held_view_identify(owner, keys, List[Int]())
        return owner
    py_setitem(fields, nk[].k_input_copied_, PythonObject(copied))
    py_setitem(fields, nk[].k_fortran_copied_, PythonObject(copied))
    py_setitem(fields, nk[].k_coef_, coef)
    member_held_view_identify(owner, keys, List[Int]())
    py_setitem(fields, nk[].k_intercept_, PythonObject(scalars[0]))
    py_setitem(fields, nk[].k_n_iter_, PythonObject(Int(scalars[1])))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
    return owner


def xl_cd_public_fit(model: PythonObject, args: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """ElasticNet.fit / Lasso.fit(X, y, sample_weight): the old door's
    refusals in its order, the design as it admitted it, a NEW member state
    fitted (GIL released), PACK as views. Nothing is published before the
    solver returned."""
    var nk = x_linear_keys()
    var b = _b()
    var fields = py_fields(model)
    if entries.host_only:
        raise Error(xl_cd_host_fit_words(model))
    _xl_cd_validate(fields, context)
    var source = args[0]
    if Bool(py=py_call(b.hasattr, source, PythonObject("toarray"))) or Bool(py=py_call(b.hasattr, source, PythonObject("tocsr"))):
        raise Error("NotImplementedError: " + _CD_SPARSE)
    var listed = py_type(source) is b.list or py_type(source) is b.tuple
    # A float32 C-order design is read as it is (the device transposes it);
    # any other input is one F-order float32 copy (admit_x order "F": one
    # parallel cast-and-transpose pass). cd_fit has no finite test: the
    # words are admitted as they are, as before (finite=False).
    var view = classical_view(source, context, "X")
    var row_major = (Int(py=view.ndim) == 2 and classical_is_f32(view, context) and classical_c_order(view, context)
                     and Int(py=view.shape[0]) > 1 and Int(py=view.shape[1]) > 1)
    var x = admit_x_unrecorded(view, _name(model), context, admitted=True, order="C" if row_major else "F",
                               finite=False)
    _ = view^
    var copied = listed or not x.borrowed
    var n_rows = x.rows
    var n_cols = x.cols
    if n_rows < 2:
        raise Error("Found array with " + String(n_rows) + " sample(s) (shape=(" + String(n_rows) + ", "
                    + String(n_cols) + ")) while a minimum of 2 is required.")
    if len(labels_shape_of(args[1], context)) != 1:
        raise Error("mojolearn ElasticNet currently requires one target")
    var target = admit_f32(args[1], 1, "y", context, finite=False)
    if target.rows != n_rows:
        raise Error("mojolearn ElasticNet X and y lengths differ")
    var sw_keep = PythonObject(None)
    var sw_addr = 0
    if args[2] is not None:
        var w = admit_weight_words(args[2], n_rows, context)
        sw_keep = w.array
        sw_addr = w.address
        _ = w^
    xl_ops_require(entries)
    var plan = _cd_public_plan(model, entries, context, fields, True)
    var call = member_new(plan)
    call.x = MemberMatrix(x.address, n_rows, n_cols)
    call.y = MemberMatrix(target.address, n_rows, 1)
    if sw_addr != 0:
        call.weights = MemberMatrix(sw_addr, n_rows, 1)
    call.flags = 0 if row_major else MEMBER_X_F_ORDER
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (lane R3-LIN): every object named after the window is named on the raise edge too,
        # so none is released inside it, without the GIL
        _ = x
        _ = target
        _ = sw_keep
        _ = fields
        member_free(plan, call)
        raise error^
    _ = x
    _ = target
    _ = sw_keep
    _ = _cd_pack_views(model, fields, context, plan, call.state, entries.owner, True, copied)
    return model


def _cd_hold(model: PythonObject, fields: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state when `coef_` is still its
    view and `intercept_` its word; else (load, unpickle, clone, an assigned
    field) the fields imported ONCE into a new state, kept, and `coef_`
    re-pointed to its view (`_cd_pack_views`, the fit's own PACK)."""
    var nk = x_linear_keys()
    var coef = PythonObject(None)
    var address = -1
    try:
        coef = py_item(fields, nk[].k_coef_)
        address = Int(py=classical_address(coef))
    except:
        address = -1
    # THE OBJECT KEY: the field's data address and its identity
    var keys = List[Int](capacity=2)
    member_held_key(keys, coef, address)
    var words: List[Float64] = [_float(py_item(fields, nk[].k_intercept_))]
    var held = member_held_object_view(model, entries.owner, context, keys, words)
    if held.published:
        return held^
    # THE FALLBACK: the old door read coef_ and intercept_ on every call; the
    # imported state holds the same values, and the re-pointed coef_ is its
    # view, so later in-place writes through the model reach predict.
    var plan = _cd_public_plan(model, entries, context, fields, False)
    var state = cd_member_state(model, fields, context, PythonObject(None), plan, True)
    var owner = _cd_pack_views(model, fields, context, plan, state, entries.owner, False, False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def xl_cd_public_predict(model: PythonObject, source: PythonObject, entries: XLinearOps,
    context: PythonObject) raises -> PythonObject:
    """ElasticNet.predict / Lasso.predict(X): the (n,) float32 prediction,
    RUN by the held member state over the F-order design the old door
    admitted (MEMBER_X_F_ORDER: no transpose in the member)."""
    var nk = x_linear_keys()
    var fields = py_fields(model)
    if not py_contains(fields, nk[].k_coef_):
        raise Error("mojolearn ElasticNet: call fit before predict")
    var x = admit_x_unrecorded(source, "ElasticNet", context, order="F", finite=False)
    if x.cols != _int(py_item(fields, nk[].k_n_features_in_)):
        raise Error("mojolearn ElasticNet feature count differs from fit")
    xl_ops_require(entries)
    var prediction = admitted_vector(x.rows, "<f4", context)
    if x.rows == 0:
        # the old door's cd_predict of no rows wrote nothing (the member
        # reads no empty view)
        return prediction
    var held = _cd_hold(model, fields, entries, context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(x.address, x.rows, x.cols)
    call.dst = MemberMatrix(labels_address(prediction), x.rows, 1)
    call.flags = MEMBER_X_F_ORDER
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except error:
        # THE SAFETY RULES 1 (lane R3-LIN): the keeper and every array named past the window on the raise edge too
        _ = x
        _ = held.keeper
        _ = prediction
        raise error^
    _ = x
    _ = held.keeper
    return prediction
