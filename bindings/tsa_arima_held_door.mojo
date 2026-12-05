# SPDX-License-Identifier: Apache-2.0
"""THE HOLD of a fitted ARIMA's member state (lane typed-core-L7; moved to this leaf in wave 5 so that
ARIMA's predict, bindings/tsa_arima_native_door.mojo `arima_predict_fields`, and AutoARIMA's group predict,
providers/python/autoarima_lifecycle_pyapi_door.mojo `autoarima_forecast`, share ONE body without an
import cycle: the ARIMA door imports the AutoARIMA door's admission helpers). It imports neither door.

  * `arima_plan`: the member plan of an estimator's route (the held one, else resolved once);
    `arima_route_plan` / `arima_plan_words`: the same resolved once for many fits on one route.
  * `arima_held_keys` / `arima_held_words`: the hold's keys (the identities of `_y`, `params_`, `_exog`,
    THE OBJECT FORM with address 0) and words (the plan words the old resident record compared).
  * `arima_held_plan_key` / `arima_held_view`: the hold's plan key (the route's binding module, shared by
    both predicts, as the old record's entry compare was) and its hit.
  * `arima_held_import`: a miss: the old record's freeze rule, NEW + IMPORT borrowed, keep.
"""
from std.python import Python, PythonObject
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view,
)
from bindings.member_held_owner_unpack import member_held_type_ready
from providers.python.device_route_boundary_door import DeviceRouteOwner
from bindings.p3nc_fitted_freeze_unpack import fitted_is_freezable_any, fitted_freeze_any
from bindings.tsa_hw_route_unpack import TsaHwCall
from core.arima_run import arima_route_resident
from core.member_abi import (
    MemberPlan, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_IMPORT, MEMBER_SERIES_MAJOR, MEMBER_IMPORT_DONE, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_F64,
)
from core.member_families import MEMBER_FAMILY_FORECAST


def arima_held_keys(y_obj: PythonObject, params_obj: PythonObject, ex_obj: PythonObject) raises -> List[Int]:
    """THE HOLD's keys of a fitted ARIMA (lane typed-core-L7, wave 4b; shared with AutoARIMA's group predict,
    wave 5): the IDENTITIES of `_y`, `params_` and `_exog` (the old resident record's `is` checks; the owner
    pins the three objects, so no other object can take their addresses while it is held). THE OBJECT FORM
    (audit A7b, wave 5; bindings/member_held_view_door.mojo, case (b) of the recipe): each key is the pair
    (0, identity): no data address is read on a hit (the old record read none), the address word is 0 on
    both sides."""
    var keys = List[Int](capacity=6)
    member_held_key(keys, y_obj, 0)
    member_held_key(keys, params_obj, 0)
    member_held_key(keys, ex_obj, 0)
    return keys^


def arima_held_plan_key(call: TsaHwCall) raises -> PythonObject:
    """THE HOLD's plan key (audit A7b, wave 5): the extension module of `call`'s route (its DeviceRouteOwner's
    `images`), the same object for every estimator whose route resolves that ARIMA binding. An AutoARIMA's
    group model is predicted through its AutoARIMA's route owner and through its own (two owner objects of the
    same binding: `_new_arima` gives it the AutoARIMA's device and numeric_mode None); keyed on the route
    owner, each switch between the two re-imported the state. The old `tsa_arima_resident_v1` record, shared by
    both predicts, compared the route's ENTRY (`tsa_resident_same_entry`), so it hit on both: this key is that
    entry's module. One field read through the owner, no record read."""
    return call.owner.downcast_value_ptr[DeviceRouteOwner]()[].images


def arima_held_view(model: PythonObject, call: TsaHwCall, context: PythonObject, keys: List[Int],
                    words: List[Float64]) raises -> MemberHeldView:
    """A HIT of THE HOLD (ARIMA's predict and AutoARIMA's group predict): `member_held_object_view` under the
    route's plan key (`arima_held_plan_key`), and only for a state held for `call`'s device (one binding may
    serve two device ordinals; the route owner key separated them, so this compare keeps that: one Int
    compare per call)."""
    var held = member_held_object_view(model, arima_held_plan_key(call), context, keys, words)
    if held.published and held.plan.route.device != call.route.device:
        return MemberHeldView()
    return held^


def arima_held_words(batch: Int, n_obs: Int, n_exog: Int, k: Int, order: List[Int]) -> List[Float64]:
    """THE HOLD's words: the plan words the old resident record compared (batch, observations, n_exog, k,
    the seven order words)."""
    var key: List[Float64] = [
        Float64(batch), Float64(n_obs), Float64(n_exog), Float64(k), Float64(order[0]), Float64(order[1]),
        Float64(order[2]), Float64(order[3]), Float64(order[4]), Float64(order[5]), Float64(order[6]),
    ]
    return key^


def arima_held_import(model: PythonObject, call: TsaHwCall, context: PythonObject, order: List[Int], k: Int,
                      batch: Int, n_obs: Int, n_exog: Int, complexity: Int, y_obj: PythonObject,
                      params_obj: PythonObject, ex_obj: PythonObject, y_address: Int, params_address: Int,
                      ex_address: Int, admitted: PythonObject, var views: List[Int],
                      var key: List[Float64]) raises -> PythonObject:
    """A MISS of THE HOLD (the one body of ARIMA's predict and AutoARIMA's group predict): the caller admitted
    `_y`, `params_` (and `_exog`) at the given addresses (`admitted` keeps their admitted owners); freeze them
    where the old resident record froze them (`arima_resident_mint`: a resident route and freezable arrays),
    NEW + IMPORT them BORROWED (no copy) into an ARIMA member state and keep it in `model`'s hold under
    `views` / `key`. Returns the owner (the state, the route image, the three arrays and their admitted
    owners pinned by it)."""
    var frozen = False
    if arima_route_resident(call.route):
        if fitted_is_freezable_any(y_obj) and fitted_is_freezable_any(params_obj) and (
                n_exog == 0 or fitted_is_freezable_any(ex_obj)):
            _ = fitted_freeze_any(y_obj)
            _ = fitted_freeze_any(params_obj)
            if n_exog > 0:
                _ = fitted_freeze_any(ex_obj)
            frozen = True
    var plan = arima_plan(model, call, context, order, k)
    var st = member_new(plan)
    var scalars: List[Float64] = [0.0, Float64(batch), Float64(n_obs), Float64(n_exog), Float64(complexity)]
    try:
        st.flags = MEMBER_SERIES_MAJOR
        st.block = MEMBER_BLOCK_FAMILY
        st.x = MemberMatrix(y_address, batch, n_obs)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, st)
        if n_exog > 0:
            st.block = MEMBER_BLOCK_FAMILY + 1
            st.x = MemberMatrix(ex_address, batch * n_obs, n_exog)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, st)
        st.block = MEMBER_BLOCK_FAMILY + 2
        st.x = MemberMatrix(params_address, batch, complexity)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, st)
        st.block = MEMBER_BLOCK_SCALARS
        st.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        st.flags = MEMBER_SERIES_MAJOR | MEMBER_IMPORT_DONE
        st.classes = 1 if frozen else 0
        _ = member_call(plan.member, MEMBER_OP_IMPORT, st)
    except error:
        member_free(plan, st)
        raise error^
    _ = len(scalars)
    # R3-NN (safety): the hold's one raise before its owner takes the state is its type refusal; the state is still
    # this call's then and is freed here, as the MLP / RNN / CNN doors' keeps free it (it leaked).
    if not member_held_type_ready():
        member_free(plan, st)
        raise Error("ImportError: mojolearn: the held member state type is not loaded "
            + "(the runtime classical host image registers it)")
    # The owner frees the state from here; it pins the route's image and the three borrowed arrays (and their
    # admitted owners): the pins make their identities safe keys (THE OBJECT FORM, case (b)). Two steps (the
    # keep, then the keys: one list write), as the object form is kept.
    var owner = member_held_object_keep(model, arima_held_plan_key(call), context,
        Python.tuple(call.owner, y_obj, params_obj, ex_obj, admitted), plan, st.state, key^)
    member_held_view_identify(owner, views, List[Int]())
    return owner


def arima_plan(model: PythonObject, call: TsaHwCall, context: PythonObject, order: List[Int], k: Int) raises -> MemberPlan:
    """The member plan of this estimator's route: the held one (a new state
    on a replaced array resolves nothing), else resolved ONCE here. The NEW
    words carry the order and k the predict reads; method and maxiter are
    fit-only words, 0 for an imported state."""
    var prior = member_held_route_plan(model, arima_held_plan_key(call), context)
    if prior.published and prior.plan.route.device == call.route.device:
        return arima_plan_words(prior.plan, order, k)
    return arima_plan_words(arima_route_plan(call), order, k)


def arima_route_plan(call: TsaHwCall) raises -> MemberPlan:
    """The ARIMA member plan of `call`'s route, resolved (one member table lookup and one capability call;
    no words yet): for a caller that fits many models on one route (AutoARIMA's search candidates and
    per-group fits, audit A7b wave 5) to resolve once per operation, not once per model."""
    var plan = MemberPlan()
    plan.family = MEMBER_FAMILY_FORECAST
    plan.kind = 0
    plan.route = call.route
    plan.member = member_resolve_family(MEMBER_FAMILY_FORECAST, plan.route)
    return plan^


def arima_plan_words(base: MemberPlan, order: List[Int], k: Int) raises -> MemberPlan:
    """`base` (a resolved ARIMA member plan) with the NEW words of `order` and `k` (method and maxiter, the
    fit-only words 9 and 10, 0)."""
    var plan = base.copy()
    plan.params = [
        0.0, Float64(order[0]), Float64(order[1]), Float64(order[2]), Float64(order[3]), Float64(order[4]),
        Float64(order[5]), Float64(order[6]), Float64(k), 0.0, 0.0,
    ]
    return plan^
