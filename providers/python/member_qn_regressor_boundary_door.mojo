# SPDX-License-Identifier: Apache-2.0
"""The member boundary of QNRegressor, kind 1 of the Logistic family
(providers/python/member_logistic_boundary_door.mojo hands kind 1 here);
RUN is core/qn_regressor_member.mojo.

  * `qn_regressor_member_admit` (UNPACK, once per member): the estimator's
    own device route (bindings/qn_boundary_unpack.mojo `qn_route`: the SAME
    held DeviceRouteOwner its own fit and predict read, no second resolver;
    a hit is one record read), the x_metrics program entry of the route's
    tier and device in the fifth slot when that image is loaded, and the 11
    parameter words with the own fit's checks (the loss code, the change
    tolerance).
  * `qn_regressor_member_pack` (PACK): the fields `qn_fit_pack` writes, in
    its order; the member borrowed X, so `input_copied_` is False.
  * `qn_regressor_member_state` (UNPACK): a member state from a fitted
    QNRegressor (`_w`, `n_iter_`, `objective_`, `retcode_`).
  * `qn_public_fit` / `qn_public_predict` (lane typed-core-L1 wave 4h): the
    estimator's OWN public fit and predict on this member (the old door's
    bindings/qn_boundary_unpack.mojo `qn_fit_unpack` / `qn_predict_unpack`
    and bindings/qn_boundary_pack.mojo `qn_fit_pack`, deleted), `_w` and
    `coef_` views of the state's W and COEF blocks (THE VIEW HOLD).

SERIAL BY NATURE: one member's admission or publication.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.admitted_input_unpack import admit_x
from bindings.classical_arrays_door import classical_address, classical_typed
from bindings.member_owner_unpack import MemberOwner
from bindings.py_balanced import py_call, py_get, py_item, py_setitem
from bindings.qn_boundary_unpack import qn_route
from bindings.qn_keys_unpack import qn_keys
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_COEF, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE, MEMBER_F64,
)
from providers.python.metrics_route_boundary_door import member_metrics_program_fifth
from core.qn_regressor_member import QN_REGRESSOR_MEMBER_KIND, QN_REGRESSOR_BLOCK_W
from glm.qn_door_run import qn_change_tolerance, qn_check_lengths, qn_check_features, qn_check_coefficients
from std.python._cpython import GILReleased
from bindings.py_balanced import py_fields, py_contains
from bindings.admitted_input_unpack import admit_x_unrecorded
from bindings.device_rows_door import door_is_device_rows
from bindings.classical_validate_unpack import classical_view, classical_check_weights_input
from bindings.classical_arrays_door import classical_dtype_str, classical_c_order
from providers.python.device_route_boundary_door import device_route_refuse
from core.member_abi import (
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_X_FOLD_GIVEN, MEMBER_HOME_DEVICE, MEMBER_I64, member_resolve_family,
)
from core.member_families import MEMBER_FAMILY_LOGISTIC
from core.device_route import DeviceRoute
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view,
)
from bindings.member_view_array_pack import member_view_native_array

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def _int(value: PythonObject) raises -> Int:
    return Int(py=py_call(builtin_types()[].t_int, value))


def _float(value: PythonObject) raises -> Float64:
    return Float64(py=py_call(builtin_types()[].t_float, value))


def qn_regressor_member_admit(model: PythonObject, fields: PythonObject, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted QNRegressor."""
    var call = qn_route(model, fields, context)
    var route = call.route
    if not route.has_fifth:
        # The x_metrics program entry of the route's tier on its device (the
        # program QNRegressor's own score runs), when that image is loaded;
        # without it score is not offered.
        member_metrics_program_fifth(route, route.mode, route.vendor)
    owner.plan.route = route
    owner.plan.params = qn_regressor_member_words(fields, context)
    owner.pins = Python.tuple(call.owner)
    return True


def qn_regressor_member_words(fields: PythonObject, context: PythonObject) raises -> List[Float64]:
    """The 11 NEW words with the own fit's checks (the change tolerance, the
    loss code's refusal), in the old `qn_fit_unpack`'s order; shared by the
    member admission and the public fit."""
    var nk = qn_keys()
    var tol = _float(py_item(fields, nk[].k_tol))
    var delta = py_item(fields, nk[].k_delta)
    var delta_value = Optional[Float64](None)
    if delta is not None:
        delta_value = _float(delta)
    var change_tol = qn_change_tolerance(delta_value, tol)
    var loss = py_get(py_item(context, nk[].k_qn_losses), py_item(fields, nk[].k_loss))
    if loss is None:
        # the old words (`repr` of the value) through str.format's "!r"; failure path only
        raise Error("mojolearn QNRegressor: unknown loss "
            + String(py=py_call(PythonObject("{!r}").format, py_item(fields, nk[].k_loss))))
    return [Float64(QN_REGRESSOR_MEMBER_KIND),
        1.0 if Bool(py=py_item(fields, nk[].k_fit_intercept)) else 0.0,
        Float64(_int(py_item(fields, nk[].k_max_iter))), Float64(_int(py_item(fields, nk[].k_linesearch_max_iter))),
        Float64(_int(py_item(fields, nk[].k_lbfgs_memory))),
        1.0 if Bool(py=py_item(fields, nk[].k_penalty_normalized)) else 0.0, Float64(_int(loss)),
        _float(py_item(fields, nk[].k_l1_strength)), _float(py_item(fields, nk[].k_l2_strength)), tol, change_tol]


def qn_regressor_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: `input_copied_`, `_w`, `coef_`, `intercept_`, `n_iter_`,
    `objective_`, `retcode_`, `n_features_in_`, as `qn_fit_pack`."""
    var nk = qn_keys()
    var output = py_item(context, nk[].k_output_context)
    var intercept = plan.params[1] != 0.0
    var call = MemberCall(plan.route, state)
    call.block = QN_REGRESSOR_BLOCK_W
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var width = call.dst.cols
    var cols = width - (1 if intercept else 0)
    var w = classical_typed(Python.tuple(width), "<f4", output)
    if width > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=Int(py=classical_address(w))),
            src=_F32P(unsafe_from_address=call.dst.data), count=width)
    var bias = Float64(_F32P(unsafe_from_address=call.dst.data)[cols]) if intercept else 0.0
    var coef = classical_typed(Python.tuple(cols), "<f4", output)
    if cols > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=Int(py=classical_address(coef))),
            src=_F32P(unsafe_from_address=call.dst.data), count=cols)
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var scalars = _F64P(unsafe_from_address=call.dst.data)
    var iterations = classical_typed(Python.tuple(1), "<i8", output)
    _I64P(unsafe_from_address=Int(py=classical_address(iterations)))[0] = Int64(Int(scalars[0]))
    py_setitem(fields, nk[].k_input_copied_, PythonObject(False))
    py_setitem(fields, nk[].k__w, w)
    py_setitem(fields, nk[].k_coef_, coef)
    py_setitem(fields, nk[].k_intercept_, PythonObject(bias))
    py_setitem(fields, nk[].k_n_iter_, iterations)
    py_setitem(fields, nk[].k_objective_, PythonObject(scalars[1]))
    py_setitem(fields, nk[].k_retcode_, PythonObject(Int(scalars[2])))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))


def qn_regressor_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, query: Bool = False) raises -> Int:
    """UNPACK: a new member state holding `_w`, `n_iter_`, `objective_` and
    `retcode_`. The caller frees it (`member_free`). `query`: the public
    predict's hold miss, after it ran the old predict's dtype / order / size
    check of `_w` (f2ed0dbf1e bindings/qn_boundary_unpack.mojo :282-285: no
    finite scan, so a NaN / inf `_w` imports unscanned here); the three
    scalars, which that predict never read and the re-point never publishes,
    are 0 when absent or not numbers. META callers are unchanged."""
    var nk = qn_keys()
    var source = py_get(fields, nk[].k__w)
    if source is None:
        raise Error("mojolearn QNRegressor: call fit before predict")
    var w = admit_x(source, 1, "_w", context, finite=not query)
    var count = Int(py=w.size)
    var scalars = List[Float64]()
    if query:
        var iterations = Float64(0.0)
        var objective = Float64(0.0)
        var retcode = Float64(0.0)
        try:
            iterations = Float64(_int(py_item(py_item(fields, nk[].k_n_iter_), PythonObject(0))))
        except:
            iterations = 0.0
        try:
            objective = _float(py_item(fields, nk[].k_objective_))
        except:
            objective = 0.0
        try:
            retcode = Float64(_int(py_item(fields, nk[].k_retcode_)))
        except:
            retcode = 0.0
        scalars = [iterations, objective, retcode]
    else:
        scalars = [Float64(_int(py_item(py_item(fields, nk[].k_n_iter_), PythonObject(0)))),
            _float(py_item(fields, nk[].k_objective_)), Float64(_int(py_item(fields, nk[].k_retcode_)))]
    var call = member_new(plan)
    try:
        call.block = QN_REGRESSOR_BLOCK_W
        call.x = MemberMatrix(Int(py=classical_address(w)), 1, count)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 3, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = w
    _ = len(scalars)
    return call.state


# ================================================================ THE PUBLIC DOOR
# (lane typed-core-L1 wave 4h): QNRegressor's own fit and predict on this
# member (the same QnFitRequest / QnQueryRequest on the route's QN entry; the
# door's resident DeviceRows fold as MEMBER_X_FOLD_GIVEN). The plan is the held
# state's at a refit, else resolved once (family Logistic, kind 1, the route
# of `qn_route`, the plan key its route owner). PACK AS VIEWS: `_w` IS a view
# of the W block and `coef_` of the COEF block; the predict's hold compares
# `_w`'s address and the `fit_intercept` word, the fields the old predict read
# on every call. score stays the door's composition (this predict, then R^2).


def _qn_public_plan(model: PythonObject, plan_key: PythonObject, route: DeviceRoute,
    context: PythonObject) raises -> MemberPlan:
    var prior = member_held_route_plan(model, plan_key, context)
    if prior.published:
        var moved = MemberPlan()
        swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    var plan = MemberPlan()
    plan.family = MEMBER_FAMILY_LOGISTIC
    plan.kind = QN_REGRESSOR_MEMBER_KIND
    plan.route = route
    plan.member = member_resolve_family(plan.family, plan.route)
    return plan^


def _qn_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    plan_key: PythonObject, copied: Bool, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: the state to the held owner, `_w` (and `coef_`) re-pointed
    to views; `fit`: the old `qn_fit_pack`'s fields in its order
    (input_copied_, _w, coef_, intercept_, n_iter_, objective_, retcode_,
    n_features_in_). Returns the owner."""
    var nk = qn_keys()
    var output = py_item(context, nk[].k_output_context)
    var intercept = plan.params[1] != 0.0
    var call = MemberCall(plan.route, state)
    var w_address = 0
    var width = 0
    var coef_address = 0
    var scalars_address = 0
    try:
        call.block = QN_REGRESSOR_BLOCK_W
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        w_address = call.dst.data
        width = call.dst.cols
        call.block = MEMBER_BLOCK_COEF
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        coef_address = call.dst.data
        call.block = MEMBER_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        scalars_address = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    var cols = width - (1 if intercept else 0)
    var words: List[Float64] = [plan.params[1]]
    # THE SAFETY RULES 4 (lane R3-LIN): the keep's one raise before its owner takes the state is its type
    # refusal; the state is still this call's then and is freed here (it leaked)
    var owner = PythonObject(None)
    try:
        owner = member_held_object_keep(model, plan_key, context, plan_key, plan, state, words^)
    except error:
        if not member_held_type_ready():
            member_free(plan, call)
        raise error^
    var w = member_view_native_array(owner, w_address, width, 0, "<f4", output)
    var coef = member_view_native_array(owner, coef_address, cols, 0, "<f4", output)
    # THE OBJECT KEY (lane HK, wave 5): `_w` by its data address AND its
    # identity, given once the view is published.
    var keys = List[Int](capacity=2)
    member_held_key(keys, w, w_address)
    if not fit:
        py_setitem(fields, nk[].k__w, w)
        py_setitem(fields, nk[].k_coef_, coef)
        member_held_view_identify(owner, keys, List[Int]())
        return owner
    var bias = Float64(_F32P(unsafe_from_address=w_address)[cols]) if intercept else 0.0
    var scalars = _F64P(unsafe_from_address=scalars_address)
    var iterations = classical_typed(Python.tuple(1), "<i8", output)
    _I64P(unsafe_from_address=Int(py=classical_address(iterations)))[0] = Int64(Int(scalars[0]))
    py_setitem(fields, nk[].k_input_copied_, PythonObject(copied))
    py_setitem(fields, nk[].k__w, w)
    py_setitem(fields, nk[].k_coef_, coef)
    member_held_view_identify(owner, keys, List[Int]())
    py_setitem(fields, nk[].k_intercept_, PythonObject(bias))
    py_setitem(fields, nk[].k_n_iter_, iterations)
    py_setitem(fields, nk[].k_objective_, PythonObject(scalars[1]))
    py_setitem(fields, nk[].k_retcode_, PythonObject(Int(scalars[2])))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
    return owner


def qn_public_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """QNRegressor.fit(X, y, sample_weight): the old `qn_fit_unpack`'s
    admissions and refusals in its order (the route, X or the resident fold,
    y, the lengths, the weights, the solver words), a NEW member state
    fitted with the GIL released (X's finite test in the fit entry's status
    word, as before), PACK as views. Nothing is published before the fit
    returned."""
    var nk = qn_keys()
    var fields = py_fields(model)
    var routed = qn_route(model, fields, context)
    var route = routed.route
    var fold = False
    var base_id = 0
    var base_rows = 0
    var index_id = 0
    var x = PythonObject(None)
    var rows = 0
    var cols = 0
    if route.has_second and door_is_device_rows(args[0], context):
        var fx = admit_x_unrecorded(args[0], "QNRegressor", context, device_x=True)
        rows = fx.rows
        cols = fx.cols
        if fx.store.active():
            if route.second.word == 0:
                # the fold entry did not resolve: refused in the table's words
                device_route_refuse(routed.owner, "RuntimeError: the resident-fold QN entry is unavailable")
            fold = True
            base_id = fx.store.base_id
            base_rows = fx.store.base_rows
            index_id = fx.store.index_id
        else:
            x = fx.array
    else:
        x = admit_x(args[0], 2, "X", context, defer_finite=True)
        rows = Int(py=x.shape[0])
        cols = Int(py=x.shape[1])
    var view = classical_view(args[1], context, "y")
    if Int(py=view.ndim) != 1:
        raise Error("mojolearn QNRegressor requires a 1-D y")
    var target = admit_x(view, 1, "y", context)
    qn_check_lengths(rows, Int(py=target.shape[0]))
    var weights = classical_check_weights_input(args[2], rows, context)
    var words = qn_regressor_member_words(fields, context)
    var copied = not (x is args[0])
    var plan = _qn_public_plan(model, routed.owner, route, context)
    plan.params = words^
    var call = member_new(plan)
    if fold:
        call.x = MemberMatrix(base_id, base_rows, cols)
        call.x.home = MEMBER_HOME_DEVICE
        call.row_index = MemberMatrix(index_id, rows, 1, MEMBER_I64)
        call.row_index.home = MEMBER_HOME_DEVICE
        call.flags = MEMBER_X_FOLD_GIVEN
    else:
        call.x = MemberMatrix(Int(py=classical_address(x)), rows, cols)
    call.y = MemberMatrix(Int(py=classical_address(target)), rows, 1)
    if weights is not None:
        call.weights = MemberMatrix(Int(py=classical_address(weights)), rows, 1)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (lane R3-LIN): every object named after the window is named on the raise edge too,
        # so none is released inside it, without the GIL
        _ = fields
        _ = routed
        _ = x
        _ = view
        _ = target
        _ = weights
        member_free(plan, call)
        raise error^
    _ = _qn_pack_views(model, fields, context, plan, call.state, routed.owner, copied, True)
    _ = x
    _ = view
    _ = target
    _ = weights
    return model


def qn_public_predict(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    """QNRegressor.predict(X): the old `qn_predict_unpack`'s checks in its
    order (fitted, the route, X admitted finite, the width), then THE VIEW
    HOLD: the held state while `_w` is its view and `fit_intercept` its word;
    else the old coefficient check and the fields imported ONCE (`_w`,
    n_iter_, objective_, retcode_), kept, and `_w` / `coef_` re-pointed.
    RUN the decision with the GIL released into a new (n,) float32 array."""
    var nk = qn_keys()
    var fields = py_fields(model)
    if not py_contains(fields, nk[].k__w):
        raise Error("mojolearn QNRegressor: call fit before predict")
    var routed = qn_route(model, fields, context)
    var x = admit_x(source, 2, "X", context)
    var rows = Int(py=x.shape[0])
    var cols = Int(py=x.shape[1])
    qn_check_features(cols, Int(py=py_item(fields, nk[].k_n_features_in_)))
    var intercept = Bool(py=py_item(fields, nk[].k_fit_intercept))
    var w_source = PythonObject(None)
    var address = -1
    try:
        w_source = py_item(fields, nk[].k__w)
        address = Int(py=classical_address(w_source))
    except:
        address = -1
    # THE OBJECT KEY: the field's data address and its identity
    var keys = List[Int](capacity=2)
    member_held_key(keys, w_source, address)
    var words: List[Float64] = [1.0 if intercept else 0.0]
    var held = member_held_object_view(model, routed.owner, context, keys, words)
    if not held.published:
        # the old predict's check of a `_w` this state did not publish
        var weights = classical_view(py_item(fields, nk[].k__w), context, "fitted coefficients")
        qn_check_coefficients(classical_dtype_str(weights, context) == "<f4" and classical_c_order(weights, context),
            Int(py=weights.size), cols, intercept)
        _ = weights
        var plan = _qn_public_plan(model, routed.owner, routed.route, context)
        # the import reads W and the scalars only (the old predict checked no
        # solver word)
        plan.params = [Float64(QN_REGRESSOR_MEMBER_KIND), 1.0 if intercept else 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0]
        var state = qn_regressor_member_state(model, fields, context, PythonObject(None), plan, True)
        var owner = _qn_pack_views(model, fields, context, plan, state, routed.owner, False, False)
        held.plan = plan^
        held.state = state
        held.keeper = owner
        held.published = True
    var result = classical_typed(Python.tuple(rows), "<f4", py_item(context, nk[].k_output_context))
    if rows > 0:
        var call = MemberCall(held.plan.route, held.state)
        call.x = MemberMatrix(Int(py=classical_address(x)), rows, cols)
        call.dst = MemberMatrix(Int(py=classical_address(result)), rows, 1)
        var py = Python()
        try:
            with GILReleased(py):
                _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
        except error:
            # THE SAFETY RULES 1 (lane R3-LIN): the keeper and the arrays named past the window on the raise edge too
            _ = x
            _ = held.keeper
            _ = result
            raise error^
    _ = x
    _ = held.keeper
    return result
