# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Logistic family: LogisticRegression is kind 0
(`_mojolearn_member = (MEMBER_FAMILY_LOGISTIC, 0)` on the class); RUN is
core/logistic_member.mojo.

  * `logistic_member_admit` (UNPACK, once per member): the estimator's own
    route (the owner its own doors resolve and hold: a hit is one record read)
    and the ten parameter words, read with the estimator's OWN checks (penalty,
    C, l1_ratio, tol and their promotion reports; max_iter,
    linesearch_max_iter; the class constants lbfgs_memory and
    penalty_normalized), then the class-weight tail (lane mf-adm3,
    core/member_class_weight.mojo): 'balanced', or a dict's PENDING table
    the caller fills over its labels (bindings/member_class_weight_unpack.mojo
    `member_cw_fill`). A value the estimator's fit refuses takes the INVALID
    tail (lane mf-left4): the FIT caller's UNPACK raises its words. A value
    the fit accepts in another form (a str subclass, a dict subclass) is
    not admitted (False: the estimator's own doors).
  * `logistic_member_pack` (PACK): `_w`, coef_, intercept_, n_iter_,
    objective_, retcode_ and n_features_in_ as the estimator's own fit writes
    them (bindings/logistic_state_boundary_unpack.mojo `logistic_fit_pack`),
    from the state's weight and scalars blocks. classes_ and
    feature_names_in_ are the caller's PACK (labels never cross the ABI).
  * `logistic_member_state` (UNPACK): a member state from a fitted estimator.

QNRegressor is kind 1 (`_mojolearn_member = (MEMBER_FAMILY_LOGISTIC, 1)`):
its admit / pack / state are providers/python/member_qn_regressor_boundary_door.mojo,
over the same held DeviceRoute its own doors read (`qn_route`).

SERIAL BY NATURE: one member's admission or publication (a few record reads
and one block copy); a caller runs its members in parallel.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.admitted_input_unpack import admit_x, admitted_storage_native
from bindings.classical_arrays_door import classical_address
from bindings.classical_attributes_door import classical_connect_numpy, classical_getattribute
from bindings.classical_pandas_door import classical_admit_value
from bindings.classical_labels_door import labels_address
from bindings.logistic_admission_unpack import logistic_fit_replacements_admit
from bindings.logistic_config_boundary_unpack import (
    logistic_integer, logistic_validate_configuration, logistic_configuration_strengths,
    logistic_configuration_tolerance,
)
from bindings.logistic_keys_unpack import logistic_keys
from bindings.logistic_state_boundary_unpack import logistic_fit_pack
from bindings.member_owner_unpack import MemberOwner
from bindings.member_class_weight_unpack import member_cw_kind_accepted
from core.member_families import MEMBER_FAMILY_LOGISTIC
from core.member_class_weight import (
    MEMBER_CW_BALANCED, MEMBER_CW_DICT, MEMBER_CW_INVALID, member_cw_balanced_words, member_cw_pending_words,
    member_cw_invalid_words,
)
from bindings.prep_lda_admission_door import lda_native_context
from bindings.py_balanced import py_get, py_item, py_type, py_setitem
from core.hostptr import f32_ptr
from core.logistic_config import LogisticPromotion
from core.logistic_model_state import LogisticFitLayout, logistic_fit_target_count
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE, MEMBER_F64,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT,
)
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view,
)
from bindings.member_view_array_pack import member_view_native_array
from bindings.device_route_boundary_door import device_route_value
from bindings.member_qn_regressor_boundary_door import (
    qn_regressor_member_admit, qn_regressor_member_pack, qn_regressor_member_state,
)
from bindings.logistic_route_boundary_door import (
    logistic_route_held, logistic_route_context, logistic_route_current, logistic_route_resolve,
)


def _class_constant(model: PythonObject, fields: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """`self.<name>` for LogisticRegression's class constants: the
    instance's own value, else the class attribute (the estimator's door's
    rule, bindings/logistic_native_door.mojo `_class_constant`)."""
    var own = py_get(fields, PythonObject(name))
    if own is not None:
        return own
    var value = classical_getattribute(model, PythonObject(name), context)
    classical_admit_value(value, context)
    return value


def logistic_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator. False for a class_weight the member does
    not read that the estimator's fit accepts (module note)."""
    if kind == 1:
        return qn_regressor_member_admit(model, fields, context, b, owner)
    if kind != 0:
        raise Error("RuntimeError: mojolearn: unknown Logistic member kind " + String(kind))
    var nk = logistic_keys()
    var weighting = member_cw_kind_accepted(MEMBER_FAMILY_LOGISTIC, model, py_item(fields, nk[].k_class_weight), b)
    # A value the estimator's fit door refuses (lane mf-left4): the INVALID
    # tail, whose words the FIT caller's UNPACK raises (`member_cw_fill_plan`);
    # -1 is never a value the door accepts (lane mf-cal5: `member_cw_kind_accepted` admits them all).
    if weighting < 0:
        weighting = MEMBER_CW_INVALID
    # The estimator's route, as its own door finds it: the held owner names
    # the context its class runs in; without one the class hierarchy is
    # walked against the explicit host classes, then the route is resolved.
    var base = context
    var scope = context
    var held = logistic_route_held(model, base)
    if held is not None:
        scope = logistic_route_context(held)
    else:
        var hosts = py_get(context, nk[].k_lr_host_contexts)
        if hosts is not None and len(hosts) > 0:
            var mro = py_type(model).__mro__
            for k in range(len(mro)):  # driver-loop: over the model's class hierarchy (explicit host classes)
                var host = py_get(hosts, mro[k])
                if host is not None:
                    scope = host
                    break
    var route_owner = held
    if not logistic_route_current(held, fields, scope):
        route_owner = logistic_route_resolve(model, fields, base, scope, b)
    classical_connect_numpy(scope)
    var checks = lda_native_context(scope)
    # The estimator's own parameter checks, in its fit's order.
    var penalty = logistic_validate_configuration(fields)
    var promotion = LogisticPromotion()
    var strengths = logistic_configuration_strengths(fields, penalty, promotion, checks)
    var intercept = Bool(py=py_item(fields, nk[].k_fit_intercept))
    var max_iter = logistic_integer(py_item(fields, nk[].k_max_iter))
    var linesearch = logistic_integer(py_item(fields, nk[].k_linesearch_max_iter))
    var memory = logistic_integer(_class_constant(model, fields, "lbfgs_memory", checks))
    var normalized = Bool(py=_class_constant(model, fields, "penalty_normalized", checks))
    var tolerances = logistic_configuration_tolerance(py_item(fields, nk[].k_tol), promotion, checks)
    owner.plan.route = device_route_value(route_owner)
    var words: List[Float64] = [0.0, 1.0 if intercept else 0.0, strengths[0], strengths[1], Float64(max_iter),
        Float64(linesearch), Float64(memory), 1.0 if normalized else 0.0, tolerances[0], tolerances[1]]
    if weighting == MEMBER_CW_BALANCED:
        member_cw_balanced_words(words)
    elif weighting == MEMBER_CW_DICT:
        member_cw_pending_words(words)
    elif weighting == MEMBER_CW_INVALID:
        member_cw_invalid_words(words)
    owner.plan.params = words^
    owner.pins = Python.tuple(route_owner, checks)
    return True


def logistic_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the estimator's own fit does (the same names and buffers its own
    decision_function / predict / predict_proba / score read)."""
    if plan.params[0] == 1.0:
        qn_regressor_member_pack(model, fields, context, b, plan, state)
        return
    var call = MemberCall(plan.route, state)
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var iterations = Int(scalars[0])
    var objective = Float32(scalars[1])
    var retcode = Float32(scalars[2])
    var features = Int(scalars[3])
    var classes = Int(scalars[4])
    call.block = MEMBER_BLOCK_FAMILY
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var count = call.dst.cols
    var layout = LogisticFitLayout(features, logistic_fit_target_count(classes), Bool(plan.params[1] != 0.0))
    if layout.weights != count:
        raise Error("RuntimeError: mojolearn: the logistic member's weight block does not match its layout")
    logistic_fit_replacements_admit(fields, context)
    var w = admitted_storage_native([count], "<f4", context, as_array=True)
    unsafe_memcpy(dest=f32_ptr(labels_address(w)), src=f32_ptr(call.dst.data), count=count)
    # The member was fitted on the caller's own rows, never on the user's array.
    py_setitem(fields, "input_copied_", True)
    logistic_fit_pack(fields, w, layout, iterations, objective, retcode, context)
    py_setitem(fields, "_mojolearn_fitted", True)
    _ = w


def logistic_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of `model`.
    The caller frees it (`member_free`)."""
    if plan.params[0] == 1.0:
        return qn_regressor_member_state(model, fields, context, b, plan)
    return _logistic_state(fields, context, plan, False)


def _logistic_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, query: Bool) raises -> Int:
    """`logistic_member_state`'s LogisticRegression import; `query`: the public hold's miss, where the old queries
    (f2ed0dbf1e bindings/logistic_native_door.mojo :451 / :505 / :537, `LogisticQueryOwners`) read `_w` by
    address with no scan (a NaN / inf `_w` of a diverged fit was served: imported unscanned here) and never read
    n_iter_, objective_ or retcode_ (0 here when they do not convert; the re-point publishes none of them). The
    META callers (`query` False) are unchanged."""
    var weight_source = py_get(fields, "_w")
    var classes_source = py_get(fields, "classes_")
    if weight_source is None or classes_source is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var weights = admit_x(weight_source, 1, "_w", context, finite=not query)
    var count = Int(py=weights.size)
    var iterations = Float64(0.0)
    var objective = Float64(0.0)
    var retcode = Float64(0.0)
    var n_iter = py_get(fields, "n_iter_")
    var objective_source = py_get(fields, "objective_")
    var retcode_source = py_get(fields, "retcode_")
    if query:
        try:
            iterations = Float64(Int(py=n_iter[0])) if n_iter is not None else 0.0
        except:
            iterations = 0.0
        try:
            objective = Float64(py=objective_source) if objective_source is not None else 0.0
        except:
            objective = 0.0
        try:
            retcode = Float64(Int(py=retcode_source)) if retcode_source is not None else 0.0
        except:
            retcode = 0.0
    else:
        if n_iter is not None:
            iterations = Float64(Int(py=n_iter[0]))
        if objective_source is not None:
            objective = Float64(py=objective_source)
        if retcode_source is not None:
            retcode = Float64(Int(py=retcode_source))
    var classes = len(classes_source)
    var features = Float64(0.0)
    if query:
        # The hold's miss imports `_w` as the old queries read it: by address, with its own layout. The old queries
        # compared n_features_in_ to X only through `logistic_query_width_check` (bindings/logistic_native_door.mojo,
        # every query, NumPy's comparison policy on any admitted metadata: a float, a NumPy scalar, a 0-d or
        # one-element array, a native Array) and never converted it to an int; `Int(py=n_features_in_)` here refused
        # those fields with Python's int() errors (lane TFIX2-OWNERS: "invalid literal for int()" on an Array, "cannot
        # convert float infinity to integer" on float16 inf, "only 0-dimensional arrays ..." on a [[2]] array). The
        # member's feature count is the weight block's: (features + intercept) * targets words.
        var targets = logistic_fit_target_count(classes)
        features = Float64(count // targets - (1 if plan.params[1] != 0.0 else 0))
    else:
        features = Float64(Int(py=fields["n_features_in_"]))
    var scalars: List[Float64] = [iterations, objective, retcode, features, Float64(classes)]
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_FAMILY
        call.x = MemberMatrix(Int(py=classical_address(weights)), 1, count)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 5, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = weights
    _ = len(scalars)
    return call.state


# ================================================================ THE PUBLIC DOOR
# (lane typed-core-L1, wave 4b, 2026-12-04: Python out of the core). The public
# LogisticRegression fit, decision_function, predict, predict_proba,
# predict_log_proba and score of bindings/logistic_native_door.mojo are UNPACK ->
# member_call -> PACK over THIS family's member (glm/logistic_member.mojo, kind 0)
# with THE VIEW HOLD (bindings/member_held_view_door.mojo). THE BLOCK LIST:
# `_w` -> FAMILY (a view, compared: every query reads it, as the old door read it
# by address per call); `coef_` -> COEF and `intercept_` -> INTERCEPT (views,
# not compared: no query reads them; they stay arrays independent of `_w`, as the
# old door's copies were); `n_iter_` (an int64 Array), `objective_`, `retcode_`,
# `n_features_in_` are copied from SCALARS. The one fitted word compared is
# `fit_intercept` (each query read it from the fields). The arrays are mojolearn
# Arrays, as the old `admitted_storage_native(..., as_array=True)` ones were.


def logistic_public_plan(model: PythonObject, route_owner: PythonObject, context: PythonObject,
    var words: List[Float64]) raises -> MemberPlan:
    """The member plan of this estimator's route: the plan its held state
    was made with (a refit resolves nothing), else resolved ONCE here."""
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, route_owner, context)
    if prior.published:
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
    else:
        plan.family = MEMBER_FAMILY_LOGISTIC
        plan.kind = 0
        plan.route = device_route_value(route_owner)
        plan.member = member_resolve_family(MEMBER_FAMILY_LOGISTIC, plan.route)
    plan.params = words^
    return plan^


def logistic_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int, route_owner: PythonObject, intercept: Bool, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write) and point `_w` at a view of its FAMILY block; `fit`: also
    `coef_` / `intercept_` (views) and the copied scalars, in the old
    `logistic_fit_pack` order. Returns the owner. Used by fit and by the
    hold's import fallback (the re-point of `_w`)."""
    var nk = logistic_keys()
    var call = MemberCall(plan.route, state)
    var weights_address = 0
    var count = 0
    var scalars_address = 0
    var coef_address = 0
    var intercept_address = 0
    var targets = 0
    var features = 0
    try:
        call.block = MEMBER_BLOCK_FAMILY
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        weights_address = call.dst.data
        count = call.dst.cols
        call.block = MEMBER_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        scalars_address = call.dst.data
        if fit:
            call.block = MEMBER_BLOCK_COEF
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            coef_address = call.dst.data
            targets = call.dst.rows
            features = call.dst.cols
            call.block = MEMBER_BLOCK_INTERCEPT
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            intercept_address = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    var words: List[Float64] = [1.0 if intercept else 0.0]
    # THE SAFETY RULES 4 (lane R3-LIN): the keep's one raise before its owner takes the state is its type
    # refusal; the state is still this call's then and is freed here (it leaked)
    var owner = PythonObject(None)
    try:
        owner = member_held_object_keep(model, route_owner, context, route_owner, plan, state, words^)
    except error:
        if not member_held_type_ready():
            member_free(plan, call)
        raise error^
    var weights = member_view_native_array(owner, weights_address, count, 0, "<f4", context)
    py_setitem(fields, nk[].k__w, weights)
    # THE OBJECT KEY (lane HK, wave 5): `_w` by its data address AND its
    # identity, given once the view exists.
    var keys = List[Int](capacity=2)
    member_held_key(keys, weights, weights_address)
    member_held_view_identify(owner, keys, List[Int]())
    if not fit:
        return owner
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_address)
    var coef = member_view_native_array(owner, coef_address, targets, features, "<f4", context)
    var inter = member_view_native_array(owner, intercept_address, targets, 0, "<f4", context)
    py_setitem(fields, nk[].k_coef_, coef)
    py_setitem(fields, nk[].k_intercept_, inter)
    var iterations = admitted_storage_native([1], "<i8", context, as_array=True)
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=labels_address(iterations))[0] = Int64(Int(scalars[0]))
    _ = iterations  # keep the Python object alive through the native write above
    py_setitem(fields, nk[].k_n_iter_, iterations)
    py_setitem(fields, nk[].k_objective_, PythonObject(Float64(Float32(scalars[1]))))
    py_setitem(fields, nk[].k_retcode_, PythonObject(Int(Float32(scalars[2]))))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(Int(scalars[3])))
    return owner


def logistic_public_hold(model: PythonObject, fields: PythonObject, weights: PythonObject, intercept: Bool,
    route_owner: PythonObject, context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state when `_w` (`weights`, the
    field the query already read) is still its view and `fit_intercept` its
    word; else (load, unpickle, clone, an assigned `_w`, a changed
    fit_intercept) the fields imported ONCE into a new state, kept, and `_w`
    re-pointed to its view. The import's plan words carry only what a
    query state reads (fit_intercept: the weight layout); a fit always
    builds its own."""
    var address = -1
    try:
        address = Int(py=classical_address(weights))
    except:
        address = -1
    var keys = List[Int](capacity=2)
    member_held_key(keys, weights, address)
    var words: List[Float64] = [1.0 if intercept else 0.0]
    var held = member_held_object_view(model, route_owner, context, keys, words)
    if held.published:
        return held^
    # THE FALLBACK: the old door read `_w` on every call; the imported state
    # holds the same words, and the re-pointed `_w` is its view.
    var import_words: List[Float64] = [0.0, 1.0 if intercept else 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var plan = logistic_public_plan(model, route_owner, context, import_words^)
    var state = _logistic_state(fields, context, plan, True)
    var owner = logistic_pack_views(model, fields, context, plan, state, route_owner, intercept, False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^
