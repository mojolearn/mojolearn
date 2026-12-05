# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Linear family (LinearRegression, Ridge): the
worked form of a family's place in `bindings/member_boundary_door.mojo`
(recipe: MEMBER-ABI-V2.md). Kind 0 is LinearRegression, kind 1 Ridge
(`_mojolearn_member = (MEMBER_FAMILY_LINEAR, kind)` on each class).

  * `linear_member_admit` (UNPACK, once per member): the estimator's own
    route through the family resolver (the record its own doors read: a hit
    is one record read), the metrics entry its score will call in the
    route's fifth slot, and the three parameter words of
    core/linear_member.mojo. Parameter refusals are the estimator's own.
  * `linear_member_pack` (PACK): the fitted attributes and the native state
    record of the estimator's own fit, from the member state's blocks.
  * `linear_member_state` (UNPACK): a member state from a fitted estimator.

SERIAL BY NATURE: one member's admission or publication (a few record reads
and two block copies of one row); a caller runs its members in parallel.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.admitted_input_run import admitted_finite_entry_refuse
from bindings.admitted_input_unpack import AdmittedX, admit_f32, admit_x_unrecorded, classical_view, admit_c_view, admitted_dtype
from bindings.classical_validate_unpack import (
    classical_check_x_snapshot, classical_check_y, classical_check_weights_input, classical_estimator_name,
)
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_set_route, member_held_key, member_held_object_keep,
    member_held_view_identify, member_held_object_view,
)
from bindings.member_view_array_pack import member_view_array
from bindings.py_scalars import builtin_types
from bindings.sequential_description_unpack import sequential_fields
from core.admitted_refusals import admitted_finite_refuse
from core.host_finite_scan import host_all_finite_f32
from core.linear_ols_run import linear_ols_rows_refuse
from core.linear_score_run import linear_r2_check_target
from core.member_families import MEMBER_FAMILY_LINEAR
from providers.python.linear_metadata_boundary_door import classical_fit_replacements_admit
from bindings.admitted_input_unpack import admit_x
from bindings.classical_arrays_door import classical_array, classical_address
from bindings.member_owner_unpack import MemberOwner
from bindings.py_balanced import py_get, py_type, py_setitem
from core.entry_table import EntryRef, entry_ref_word
from core.hostptr import f32_ptr
from core.linear_entry_table import LINEAR_TABLE_METRICS, linear_table_entry
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_SCORE,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE, MEMBER_F64, MEMBER_X_UNTESTED,
)
from providers.python.linear_entry_boundary_door import linear_entry_connection
from providers.python.linear_parameter_boundary_unpack import linear_ridge_parameters_values
from providers.python.linear_route_boundary_door import linear_route_call, LinearRouteCall, linear_route_decomp_refuse
from x_decomp.descriptor_schema import xd_vendor_code
from core.device_route import DeviceRoute
from x_metrics.descriptor_schema import METRICS_PROGRAM_ABI, MP_OPERATION_COUNT


def linear_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator."""
    var ridge = kind == 1
    var alpha = Float64(0.0)
    if ridge:
        var alpha_source = fields["alpha"]
        var solver_source = fields["solver"]
        var normalize_source = fields["normalize"]
        alpha = linear_ridge_parameters_values(alpha_source, solver_source, normalize_source)
    var intercept_source = fields["fit_intercept"]
    var intercept = Bool(py=intercept_source)
    var held = linear_route_call(model, fields, ridge, context, b)
    var route = held.route
    var metric_pins = linear_member_metrics(route, context, b)
    owner.plan.route = route
    var words: List[Float64] = [1.0 if ridge else 0.0, 1.0 if intercept else 0.0, alpha]
    owner.plan.params = words^
    owner.pins = Python.tuple(held.owner, metric_pins)
    return True


def linear_member_metrics(mut route: DeviceRoute, context: PythonObject, b: PythonObject) raises -> PythonObject:
    """Fill the route's fifth slot with the process's metrics entry, as the
    estimator's own score door selected it (was
    providers/python/linear_score_boundary_unpack.mojo, per score call); a
    CPU route beside a GPU set already holds its CPU metrics entry. Returns
    the pins that keep that entry's images loaded (None when nothing was
    resolved)."""
    if route.has_fifth:
        return PythonObject(None)
    var metric_mode = context["backend_fields"]["_DEFAULT_MODE"]
    var metric_pins = context["classical_metrics"][metric_mode]
    if py_type(metric_pins) is b.str:
        raise Error("ImportError: " + String(metric_pins))
    var metric_connection = linear_entry_connection(metric_pins, LINEAR_TABLE_METRICS)
    var metric_key = metric_connection.key.copy()
    var metric_owner = metric_connection.images
    var vendor = xd_vendor_code(String(py_get(context, "classical_metric_vendor", context["vendor"])))
    var mode = 1 if String(metric_mode) == "identical" else 0
    if metric_key.vendor != vendor:
        raise Error("RuntimeError: native linear score metrics vendor differs from selected execution")
    if metric_key.mode != mode:
        raise Error("RuntimeError: native linear score metrics mode differs from selected execution")
    var entry = linear_table_entry[LINEAR_TABLE_METRICS](metric_key, 0, String(METRICS_PROGRAM_ABI),
        MP_OPERATION_COUNT)
    route.fifth = EntryRef(entry, entry_ref_word(metric_key.mode, metric_key.vendor, MP_OPERATION_COUNT))
    route.has_fifth = True
    return Python.tuple(metric_pins, metric_owner)


def linear_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK (a META caller's state, which the caller frees: so the public
    arrays are COPIES of its blocks): write the fitted attributes of state
    `state` into `model`, as the estimator's own fit does (the same names).
    The estimator's first predict imports them once into its held state
    (THE VIEW HOLD, `_linear_hold`)."""
    var call = MemberCall(plan.route, state)
    call.block = MEMBER_BLOCK_COEF
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var cols = call.dst.cols
    # THE 2-D y (lane w3f3-k): a multi-target Ridge's targets x features.
    var targets = max(call.dst.rows, 1)
    var coef = classical_array(cols, 0, context) if targets == 1 else classical_array(targets, cols, context)
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(coef))), src=f32_ptr(call.dst.data), count=cols * targets)
    call.block = MEMBER_BLOCK_FAMILY
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var mean = classical_array(cols, 0, context)
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(mean))), src=f32_ptr(call.dst.data), count=cols)
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    if targets > 1:
        # the targets' intercepts, then the y mean (glm/linear_member.mojo)
        var intercepts = classical_array(targets, 0, context, True)
        var icpt = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(intercepts)))
        for t in range(targets):  # small-loop(the targets' intercepts)
            icpt[t] = scalars[t]
        py_setitem(fields, "coef_", coef)
        py_setitem(fields, "intercept_", intercepts)
        py_setitem(fields, "_x_mean", mean)
        py_setitem(fields, "_y_mean", scalars[targets])
        py_setitem(fields, "n_features_in_", cols)
        py_setitem(fields, "solver_", "eig")
        py_setitem(fields, "input_copied_", True)
        py_setitem(fields, "_mojolearn_fitted", True)
        _ = intercepts
        return
    var intercept = scalars[0]
    var ymean = scalars[1]
    py_setitem(fields, "coef_", coef)
    py_setitem(fields, "intercept_", intercept)
    py_setitem(fields, "_x_mean", mean)
    py_setitem(fields, "_y_mean", ymean)
    py_setitem(fields, "n_features_in_", cols)
    if plan.kind == 1:
        py_setitem(fields, "solver_", "eig")
    # The member was fitted on the caller's own rows, never on the user's array.
    py_setitem(fields, "input_copied_", True)
    py_setitem(fields, "_mojolearn_fitted", True)


def linear_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of `model`.
    The caller frees it (`member_free`)."""
    var mean_left = False
    return _linear_state(model, fields, context, b, plan, False, mean_left)


def _linear_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, query: Bool, mut mean_left: Bool) raises -> Int:
    """`linear_member_state`; `query`: the public hold's miss (predict / score after unpickle, load, clone or an
    assigned field), which reads coef_ and intercept_ as the old predict / score doors did (7f24405063^
    providers/python/linear_predict_boundary_unpack.mojo :43-67: admit_x with its finite test, the intercept's
    float) and never refuses for what they never read: `_x_mean` imports its own words without a scan when they
    admit as one per feature, else it is not imported and `mean_left` tells the re-point to leave the field as
    the user's; `_y_mean` is 0.0 when it does not convert; a coef_ without `.ndim` (a list the old admit_x
    took) is one target. The META callers (`query` False) are unchanged."""
    mean_left = False
    var coefficient_source = py_get(fields, "coef_")
    if coefficient_source is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var intercept_source = fields["intercept_"]
    var mean_source = py_get(fields, "_x_mean")
    var ymean_source = py_get(fields, "_y_mean")
    # THE 2-D y (lane w3f3-k): a multi-target Ridge's targets x features
    # coef_ and one intercept per target.
    var targets = 1
    var two_d = False
    if query:
        try:
            two_d = Int(py=coefficient_source.ndim) == 2
        except:
            two_d = False
    else:
        two_d = Int(py=coefficient_source.ndim) == 2
    if two_d:
        targets = Int(py=coefficient_source.shape[0])
    var coef = admit_x(coefficient_source, 2 if two_d else 1, "coef_", context)
    var cols = Int(py=coef.size) // max(targets, 1)
    var scalars = List[Float64](length=targets + 1, fill=0.0)
    if two_d:
        # The deleted predict door's admission of a multi-target intercept_
        # (providers/python/linear_predict_boundary_unpack.mojo
        # `linear_intercepts_unpack`, restored by lane typed-core-L8 wave 4):
        # its size refusal and its words (a float64 array's own, else float32).
        var intercepts = _linear_intercepts(intercept_source, targets, context)
        for t in range(targets):  # small-loop(the targets' intercepts)
            scalars[t] = intercepts[t]
    else:
        scalars[0] = Float64(py=intercept_source)
    if ymean_source is not None:
        if query:
            try:
                scalars[targets] = Float64(py=ymean_source)
            except:
                scalars[targets] = 0.0
        else:
            scalars[targets] = Float64(py=ymean_source)
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_COEF
        call.x = MemberMatrix(Int(py=classical_address(coef)), targets, cols)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        if query and mean_source is not None:
            # no predict or score reads `_x_mean`: never refused here
            var mean = PythonObject(None)
            try:
                mean = admit_x(mean_source, 1, "_x_mean", context, finite=False)
                if Int(py=mean.size) != cols:
                    mean = PythonObject(None)
            except:
                mean = PythonObject(None)
            if mean is None:
                mean_left = True
            else:
                call.block = MEMBER_BLOCK_FAMILY
                call.x = MemberMatrix(Int(py=classical_address(mean)), 1, cols)
                _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
                _ = mean
        elif mean_source is not None:
            var mean = admit_x(mean_source, 1, "_x_mean", context)
            if Int(py=mean.size) != cols:
                raise Error("ValueError: the fitted column means and coef_ differ in length")
            call.block = MEMBER_BLOCK_FAMILY
            call.x = MemberMatrix(Int(py=classical_address(mean)), 1, cols)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
            _ = mean
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, targets + 1, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = coef
    _ = len(scalars)
    return call.state


def _linear_intercepts(source: PythonObject, targets: Int, context: PythonObject) raises -> List[Float64]:
    """The public `intercept_` of a multi-target Ridge as `targets` float64
    words, one admission of its array (a float64 view's words copied
    natively; another dtype is admitted as float32 words), with the old
    predict door's size refusal in its words."""
    var view = admit_c_view(source, "intercept_", context)
    if Int(py=view.size) != targets:
        raise Error("ValueError: intercept_ holds " + String(Int(py=view.size)) + " values, but this Ridge has "
                    + String(targets) + " targets")
    var words = List[Float64](length=targets, fill=0.0)
    if admitted_dtype(view, context) == "<f8":
        var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(view)))
        for t in range(targets):  # small-loop(the targets' intercepts)
            words[t] = src[t]
    else:
        var wide = admit_x(source, 1, "intercept_", context)
        var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(wide)))
        for t in range(targets):  # small-loop(the targets' intercepts)
            words[t] = Float64(src[t])
        _ = wide  # read through its address above
    _ = view  # read through its address above
    return words^


# ================================================================ THE PUBLIC DOOR
# (lane typed-core-L1, wave 3, 2026-12-04: Python out of the core). The public
# LinearRegression / Ridge operations of bindings/classical_native_pack.mojo are
# UNPACK -> member_call -> PACK over THIS family's member (glm/linear_member.mojo),
# with THE VIEW HOLD (bindings/member_held_door.mojo): the public fitted arrays ARE
# views of the member state's blocks (bindings/member_view_array_pack.mojo).
# UNPACK keeps the old doors' admissions, refusals and their order (the words
# carry the estimator's class name); RUN is the member; nothing here decides a
# route or runs a kernel. Old doors deleted (code recoverable at fe49734640):
# providers/python/linear_ols_boundary_unpack.mojo, linear_fit_boundary_unpack.mojo,
# linear_predict_boundary_unpack.mojo, linear_score_boundary_unpack.mojo.


def _linear_member_refuse(error: Error, est: String, ridge: Bool, route_owner: PythonObject) raises:
    """The public words of a member refusal (failure path only): an entry's
    or the member's non-finite X / y in scikit-learn's wording, the TSQR
    route's missing entry in the route's own words, a width refusal with the
    estimator's class name. Returns for any other error (the caller re-raises)."""
    admitted_finite_entry_refuse(error, est)
    var text = String(error)
    if "member needs the decomposition entry on its route" in text:
        linear_route_decomp_refuse(route_owner)
    var member_name = String("Ridge") if ridge else String("LinearRegression")
    var head = " features, but " + member_name + " is expecting "
    if est != member_name and text.startswith("X has ") and head in text:
        raise Error(text.replace(head, " features, but " + est + " is expecting "))


def _linear_public_plan(model: PythonObject, routed: LinearRouteCall, context: PythonObject, ridge: Bool,
    intercept: Bool, alpha: Float64) raises -> MemberPlan:
    """The member plan of this estimator's route: the one its held state was
    made with (a refit resolves nothing), else resolved ONCE here."""
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, routed.owner, context)
    if prior.published:
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
    else:
        plan.family = MEMBER_FAMILY_LINEAR
        plan.kind = 1 if ridge else 0
        plan.route = routed.route
        plan.member = member_resolve_family(MEMBER_FAMILY_LINEAR, plan.route)
    var words: List[Float64] = [1.0 if ridge else 0.0, 1.0 if intercept else 0.0, alpha]
    plan.params = words^
    return plan^


def _linear_fit_state(plan: MemberPlan, x: Int, y: Int, weights: Int, rows: Int, cols: Int, targets: Int,
    flags: Int, est: String, ridge: Bool, route_owner: PythonObject) raises -> Int:
    """RUN: a NEW member state fitted on the admitted views (GIL released;
    the member is MEMBER_GIL_FREE). Freed here on any failure."""
    var call = member_new(plan)
    call.x = MemberMatrix(x, rows, cols)
    call.y = MemberMatrix(y, rows, targets)
    if weights != 0:
        call.weights = MemberMatrix(weights, rows, 1)
    call.flags = flags
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        _linear_member_refuse(error, est, ridge, route_owner)
        raise error^
    return call.state


def _linear_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int, plan_key: PythonObject, pins: PythonObject, fit: Bool, ridge: Bool, copied: Bool,
    mean_left: Bool = False) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write) and point `coef_`, `_x_mean` (and a multi-target `intercept_`) at
    views of its blocks; `fit`: also the scalar fitted attributes, in the old
    doors' order. Returns the owner. Used by fit and by the hold's import
    fallback (the re-point), so both write the same views."""
    var call = MemberCall(plan.route, state)
    var coef_address = 0
    var mean_address = 0
    var scalars_address = 0
    var scalar_count = 0
    var targets = 1
    var cols = 0
    try:
        call.block = MEMBER_BLOCK_COEF
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        coef_address = call.dst.data
        cols = call.dst.cols
        targets = max(call.dst.rows, 1)
        call.block = MEMBER_BLOCK_FAMILY
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        mean_address = call.dst.data
        call.block = MEMBER_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        scalars_address = call.dst.data
        scalar_count = call.dst.cols
    except error:
        member_free(plan, call)
        raise error^
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_address)
    # THE BLOCK LIST of the linear family: coef_ -> COEF (a view, compared);
    # a multi-target intercept_ -> SCALARS[0 .. targets) (a view, compared);
    # a one-target intercept_ -> SCALARS[0] (a word, compared); _x_mean ->
    # FAMILY (a view; no predict reads it, so it is not compared); _y_mean ->
    # SCALARS[targets] (a word nothing after fit reads). THE OBJECT KEY (lane
    # HK, wave 5): each compared view by its data address AND its identity
    # (bindings/member_held_view_door.mojo), given after the views exist.
    var words = List[Float64]()
    if targets == 1:
        words.append(scalars[0])
    # THE SAFETY RULES 4 (lane R3-LIN): the keep's one raise before its owner takes the state is its type
    # refusal; the state is still this call's then and is freed here (it leaked)
    var owner = PythonObject(None)
    try:
        owner = member_held_object_keep(model, plan_key, context, pins, plan, state, words^)
    except error:
        if not member_held_type_ready():
            member_free(plan, call)
        raise error^
    var keys = List[Int](capacity=4)
    if targets > 1:
        var coef = member_view_array(owner, coef_address, targets, cols, "<f4", context)
        var intercepts = member_view_array(owner, scalars_address, targets, 0, "<f8", context)
        py_setitem(fields, "coef_", coef)
        py_setitem(fields, "intercept_", intercepts)
        member_held_key(keys, coef, coef_address)
        member_held_key(keys, intercepts, scalars_address)
    else:
        var coef = member_view_array(owner, coef_address, cols, 0, "<f4", context)
        py_setitem(fields, "coef_", coef)
        member_held_key(keys, coef, coef_address)
        if fit:
            py_setitem(fields, "intercept_", scalars[0])
    member_held_view_identify(owner, keys, List[Int]())
    if fit or (py_get(fields, "_x_mean") is not None and not mean_left):
        # a loaded estimator has no `_x_mean`: the re-point adds none; `mean_left` (the import found no `_x_mean`
        # of one value per feature, `_linear_state`): the user's field stays as it is
        py_setitem(fields, "_x_mean", member_view_array(owner, mean_address, cols, 0, "<f4", context))
    if fit:
        py_setitem(fields, "_y_mean", scalars[scalar_count - 1])
        py_setitem(fields, "n_features_in_", cols)
        if ridge:
            py_setitem(fields, "solver_", "eig")
        py_setitem(fields, "input_copied_", copied)
        py_setitem(fields, "_mojolearn_fitted", True)
    return owner


def linear_public_fit(model: PythonObject, args: PythonObject, ridge: Bool, routed: LinearRouteCall,
    context: PythonObject, b: PythonObject) raises -> PythonObject:
    """`LinearRegression.fit(X, y, sample_weight)` / `Ridge.fit(X, y,
    sample_weight)` (a rows x targets y on Ridge): UNPACK as the old doors,
    a NEW member state fitted, PACK as views."""
    var fields = sequential_fields(model)
    classical_fit_replacements_admit(fields, ridge, context)
    if ridge:
        return _ridge_public_fit(model, fields, args, routed, context, b)
    var intercept = Bool(py=fields["fit_intercept"])
    var est = classical_estimator_name(model)
    # X's finite test is deferred to the member (MEMBER_X_UNTESTED): the
    # one-entry centered TSQR tests the words it uploads; every other route
    # scans X once on the host (glm/linear_member.mojo, the door's rule).
    var admitted_x = admit_x_unrecorded(args[0], est, context, admitted=True, defer_finite=True)
    var x = admitted_x.array
    var rows = admitted_x.rows
    var cols = admitted_x.cols
    var y = PythonObject(None)
    try:
        y = classical_check_y(args[1], rows, est, context, admitted=True)
    except error:
        # scikit-learn refuses a non-finite X before a non-finite y. X's scan
        # is deferred, so on this refusal path only, scan it first.
        var message = String(error)
        if (message.startswith("Input y contains NaN or infinity") and not admitted_x.finite
                and not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=admitted_x.address), rows * cols)):
            admitted_finite_refuse(1, est, "X")
        raise Error(message)
    # where the old door's plan refused it: before the weights
    linear_ols_rows_refuse(rows, cols, est)
    var weights = classical_check_weights_input(args[2], rows, context, admitted=True)
    var plan = _linear_public_plan(model, routed, context, False, intercept, 0.0)
    var state = _linear_fit_state(plan, admitted_x.address, Int(py=classical_address(y)),
        0 if weights is None else Int(py=classical_address(weights)), rows, cols, 1,
        0 if admitted_x.finite else MEMBER_X_UNTESTED, est, False, routed.owner)
    _ = x
    _ = admitted_x
    _ = y
    _ = weights
    _ = _linear_pack_views(model, fields, context, plan, state, routed.owner, routed.owner, True, False,
        not (x is args[0]))
    return model


def _ridge_public_fit(model: PythonObject, fields: PythonObject, args: PythonObject, routed: LinearRouteCall,
    context: PythonObject, b: PythonObject) raises -> PythonObject:
    var alpha_source = fields["alpha"]
    var solver_source = fields["solver"]
    var normalize_source = fields["normalize"]
    var intercept_source = fields["fit_intercept"]
    var est = classical_estimator_name(model)
    var admitted_x = classical_check_x_snapshot(args[0], est, context, admitted=True)
    var x = admitted_x.array
    var rows = admitted_x.rows
    var cols = admitted_x.cols
    # THE 2-D y (lane w3f3-k): scikit-learn's Ridge fits every column of a
    # rows x targets y; one column keeps the one-target fit (raveled).
    var multi = False
    if args[1] is not None:
        var y_view = classical_view(args[1], context, "y", True)
        multi = Int(py=y_view.ndim) == 2 and Int(py=y_view.shape[1]) > 1
        _ = y_view
    var y = PythonObject(None)
    var y_address = 0
    var targets = 1
    if multi:
        var admitted_y = _admit_targets(args[1], est, context)
        if admitted_y.rows != rows:
            raise Error("Found input variables with inconsistent numbers of samples: [" + String(rows) + ", "
                        + String(admitted_y.rows) + "]")
        targets = admitted_y.cols
        y = admitted_y.array
        y_address = admitted_y.address
    else:
        y = classical_check_y(args[1], rows, est, context, admitted=True)
        y_address = Int(py=classical_address(y))
    var alpha = linear_ridge_parameters_values(alpha_source, solver_source, normalize_source)
    var intercept = Bool(py=intercept_source)
    var weights = classical_check_weights_input(args[2], rows, context, admitted=True)
    if not routed.route.has_third:
        raise Error("native Ridge weighted execution key differs")
    var plan = _linear_public_plan(model, routed, context, True, intercept, alpha)
    # The Ridge door admits X finite (a snapshot): no deferred test.
    var state = _linear_fit_state(plan, admitted_x.address, y_address,
        0 if weights is None else Int(py=classical_address(weights)), rows, cols, targets, 0, est, True,
        routed.owner)
    _ = admitted_x
    _ = y
    _ = weights
    _ = _linear_pack_views(model, fields, context, plan, state, routed.owner, routed.owner, True, True,
        not (x is args[0]))
    return model


def _admit_targets(source: PythonObject, est: String, context: PythonObject) raises -> AdmittedX:
    """A rows x targets y as float32 words, with the one-target check's NaN
    words (bindings/admitted_input_unpack.mojo `admit_y`)."""
    try:
        var admitted = admit_f32(source, 2, "y", context, admitted=True)
        return admitted^
    except error:
        if String(error) == "Input y contains NaN or infinity":
            raise Error("Input y contains NaN or infinity (" + est + ").")
        raise error^


def _field_address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without one
    (a list, a scalar): a miss, never a refusal here."""
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def _linear_hold(model: PythonObject, fields: PythonObject, coefficient_source: PythonObject,
    intercept_source: PythonObject, ridge: Bool, routed: LinearRouteCall, context: PythonObject,
    b: PythonObject, mut targets: Int) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state when `coef_` (and a
    multi-target `intercept_`) are still its views and a one-target
    `intercept_` its word; else (load, unpickle, clone, an assigned field)
    the fields imported ONCE into a new state, kept, and the fields
    re-pointed to its views (`_linear_pack_views`, the fit's own PACK).
    `targets`: the fitted target count (a multi-target fit's `intercept_` is
    an array; its count is `coef_`'s first axis, read only then)."""
    # THE OBJECT KEY: each field's data address and its identity (the
    # objects this call already read).
    var keys = List[Int](capacity=4)
    member_held_key(keys, coefficient_source, _field_address(coefficient_source))
    var words = List[Float64]()
    targets = 1
    if py_type(intercept_source) is builtin_types()[].t_float:
        words.append(Float64(py=intercept_source))
    else:
        # A multi-target fit's intercept_ is an array view (a key); anything
        # else is one word, as the old predict read it (`Float64(py=...)`).
        # The rule is coef_'s rank, as the old doors' fitted target count and
        # the import's (`_linear_state`): an intercept_ with an address on a
        # 1-D coef_ (a NumPy scalar such as scikit-learn's np.float64, a
        # one-element array) is one target's word (lane R2-LIN: since
        # 7f24405063 it was taken for d targets). coef_'s shape is the one
        # attribute read the multi-target branch already made.
        var address = _field_address(intercept_source)
        var two_d = False
        if address >= 0:
            try:
                var shape = coefficient_source.shape
                two_d = len(shape) == 2
                if two_d:
                    targets = Int(py=shape[0])
            except:
                two_d = False
        if two_d:
            member_held_key(keys, intercept_source, address)
        else:
            words.append(Float64(py=intercept_source))
    var held = member_held_object_view(model, routed.owner, context, keys, words)
    if held.published:
        return held^
    # THE FALLBACK: the old doors read these fields by address on every call;
    # the imported state holds the same values, and the re-pointed fields are
    # its views, so later in-place writes through the model reach predict.
    var plan = _linear_public_plan(model, routed, context, ridge, True, 0.0)
    var mean_left = False
    var state = _linear_state(model, fields, context, b, plan, True, mean_left)
    var owner = _linear_pack_views(model, fields, context, plan, state, routed.owner, routed.owner, False, ridge,
        False, mean_left)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def linear_public_predict(model: PythonObject, value: PythonObject, ridge: Bool, routed: LinearRouteCall,
    context: PythonObject, b: PythonObject) raises -> PythonObject:
    """`predict(X)`: float32 predictions (rows, or rows x targets), RUN by the
    held member state. X's finite test is deferred to the member's
    prediction entry as the old door deferred it."""
    var fields = sequential_fields(model)
    var coefficient_source = py_get(fields, "coef_")
    if coefficient_source is None:
        raise Error("ValueError: call fit before predict")
    var intercept_source = fields["intercept_"]
    var est = classical_estimator_name(model)
    var admitted_x = admit_x_unrecorded(value, est, context, admitted=True, defer_finite=True)
    var x = admitted_x.array
    var rows = admitted_x.rows
    var cols = admitted_x.cols
    var targets = 1
    var held = _linear_hold(model, fields, coefficient_source, intercept_source, ridge, routed, context, b, targets)
    var call = MemberCall(held.plan.route, held.state)
    var dst = classical_array(rows, 0 if targets == 1 else targets, context)
    call.x = MemberMatrix(admitted_x.address, rows, cols)
    call.dst = MemberMatrix(Int(py=classical_address(dst)), rows, targets)
    call.flags = 0 if admitted_x.finite else MEMBER_X_UNTESTED
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except error:
        # THE SAFETY RULES 1 (lane R3-LIN): every object named after the window is named on the raise edge
        # too, so none is released inside it (without the GIL) and the owner pins the state to the end.
        _ = held.keeper
        _ = x
        _ = admitted_x
        _ = dst
        _linear_member_refuse(error, est, ridge, routed.owner)
        raise error^
    _ = x
    _ = admitted_x
    _ = held.keeper
    return dst


def linear_public_score(model: PythonObject, args: PythonObject, ridge: Bool, routed: LinearRouteCall,
    context: PythonObject, b: PythonObject) raises -> PythonObject:
    """`score(X, y)`: R^2 (a multi-target fit: r2_score's uniform average),
    RUN by the held member state; the metrics entry is resolved once per held
    state (the old door resolved it on every score)."""
    var fields = sequential_fields(model)
    var coefficient_source = py_get(fields, "coef_")
    if coefficient_source is None:
        raise Error("ValueError: call fit before predict")
    var feature_source = fields["n_features_in_"]
    var intercept_source = fields["intercept_"]
    var est = classical_estimator_name(model)
    var admitted_x = classical_check_x_snapshot(args[0], est, context, admitted=True)
    var x = admitted_x.array
    var rows = admitted_x.rows
    var cols = admitted_x.cols
    var features = Int(py=feature_source)
    if cols != features:
        raise Error("X has " + String(cols) + " features, but " + est + " is expecting "
            + String(features) + " features as input.")
    var targets = 1
    var held = _linear_hold(model, fields, coefficient_source, intercept_source, ridge, routed, context, b, targets)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(admitted_x.address, rows, cols)
    var target = PythonObject(None)
    var target_address = 0
    if targets > 1:
        var admitted_y = admit_f32(args[1], 2, "y", context)
        linear_r2_check_target(rows, admitted_y.rows)
        if admitted_y.cols != targets:
            raise Error("ValueError: y has " + String(admitted_y.cols) + " targets, but " + est
                        + " was fitted on " + String(targets))
        target = admitted_y.array
        call.y = MemberMatrix(admitted_y.address, rows, targets)
    else:
        target = admit_x(args[1], 1, "y", context)
        linear_r2_check_target(rows, Int(py=target.size))
        call.y = MemberMatrix(Int(py=classical_address(target)), rows, 1)
        if not held.plan.route.has_fifth:
            var route = held.plan.route
            var metric_pins = linear_member_metrics(route, context, b)
            member_held_set_route(held, route, metric_pins)
            held.plan.route = route
            call.route = route
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_SCORE, call)
    except error:
        # THE SAFETY RULES 1 (lane R3-LIN): as predict's raise edge
        _ = held.keeper
        _ = x
        _ = admitted_x
        _ = target
        _linear_member_refuse(error, est, ridge, routed.owner)
        raise error^
    _ = x
    _ = admitted_x
    _ = target
    _ = held.keeper
    return PythonObject(call.value)
