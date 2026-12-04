# SPDX-License-Identifier: Apache-2.0
"""The PUBLIC adapter of the Prep family (lane pyout-L6, docs/plans/PYTHON_OUT_OF_CORE.md wave 3): a public Prep
estimator's fit, fit_transform and transform as UNPACK -> `member_call` -> PACK over the family's native member
(core/prep_member.mojo), the one implementation. The estimator's door (bindings/robust_native_pack.mojo for
RobustScaler) keeps its parameter and lifecycle operations and calls these for its data operations; it decides and
computes nothing of its own.

  UNPACK  the estimator's image route, resolved once (`scaler_entries`, `scaler_route_held`: the record reads the
          door made), X through the door's own admission (`xprep_values`: dtype conversion, a DeviceRows fold as the
          whole base plus its int64 row numbers), y's check (`_target`), then the family's admission
          (providers/python/member_prep_boundary_door.mojo, the one admit) over that route.
  RUN     one member operation (FIT with `fit_output` = TRANSFORM for fit_transform, or TRANSFORM) on the public
          thread, the GIL released around it when the kind says so (MEMBER_GIL_DOOR: the door released it around
          its transport run), X kept resident in the thread's `resident()` scope with the scope word and one pin,
          as the door's transport did.
  PACK    the family's one pack (`prep_member_pack`: the fitted attributes the door wrote), the output array (the
          door's storage type, `xprep_storage` / `xprep_take`), and the fitted state HELD by the estimator.

THE FITTED STATE BETWEEN CALLS: THE VIEW HOLD (bindings/member_held_view_door.mojo, the recipe of
~/mojolearn-evidence/briefs-20261204/pyout-L1-RESULT.md; lane typed-core-L8 wave 4, replacing the generation hold of
wave 3, which re-admitted and re-imported the fitted state on every transform on Python 3.10 / 3.11). At fit the
public `center_` / `scale_` ARE views of the member state's blocks (`member_view_native_array`: the mojolearn Array the
door's `xprep_take` always returned, never a NumPy view), pinned by the estimator's one `MemberHeldOwner`, keyed by
the image `entries` the fit ran on and the route context. A transform HIT is one record read and three compares
(the two block addresses and `n_features_in_`), the same on every Python version: no admission, no import, no copy.
A MISS (no owner: unpickle, clone, `set_params`, another image; or an assigned field) imports the fields ONCE and
re-points them to views of the new state. A refit on the same image reuses the held plan's member entry and route.

The member boundary of every family (bindings/member_boundary_door.mojo, member_held_door.mojo) is not imported:
it reaches every family's boundary door (over a thousand modules), and the prep host image builds none of them.
This file reaches the Prep family's boundary door, the held-owner type and the record table only.

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member splits its own rows across the cores.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_item
from bindings.classical_arrays_door import classical_address
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    MemberHeldView, member_held_view, member_held_view_keep, member_held_route_plan,
)
from bindings.member_view_array_pack import member_view_native_array
from bindings.member_scope_door import member_pin_take, member_pin_return
from bindings.py_balanced import py_call, py_contains, py_setitem
from bindings.py_scalars import builtin_types, read_int_or
from bindings.robust_keys_unpack import robust_keys, RobustKeys
from x_prep.robust_native_run import robust_check_features
from bindings.scaler_lifecycle_native_door import scaler_entries, scaler_requested_mode
from bindings.scaler_route_unpack import scaler_route_held
from bindings.x_prep_native_inputs_door import _target
from bindings.x_prep_native_owner_door import xprep_values, xprep_storage, xprep_take, _scope_word
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free, member_own,
    member_pin_settle, member_resolve_family,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_CAPABILITIES, MEMBER_OP_EXPORT, MEMBER_GIL_DOOR, MEMBER_GIL_FREE,
    MEMBER_I64, MEMBER_SCOPE_NONE, MEMBER_BORROWS_FIT, MEMBER_BLOCK_SCALARS,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import PREP_KIND_ROBUST, PREP_ROUTE_RANGES, PREP_BLOCK_CENTER, PREP_BLOCK_SCALE
from providers.python.member_prep_boundary_door import (
    prep_member_admit, prep_robust_fill, prep_robust_route, prep_member_pack, prep_member_state,
)

comptime _KEYS = UnsafePointer[RobustKeys, MutUntrackedOrigin]


struct PrepPublicX(Movable):
    """X of one public operation as member views: `record` is the door's x_prep record (it owns X's admitted
    words: keep it named past the RUN), `x` the whole X (a fold's base), `row_index` a fold's int64 row numbers
    (rows 0: X is whole), `rows` x `cols` the rows the operation reads."""
    var record: PythonObject
    var x: MemberMatrix
    var row_index: MemberMatrix
    var rows: Int
    var cols: Int

    def __init__(out self, var record: PythonObject, x: MemberMatrix, row_index: MemberMatrix, rows: Int, cols: Int):
        self.record = record^
        self.x = x
        self.row_index = row_index
        self.rows = rows
        self.cols = cols


def prep_public_x(source: PythonObject, entries: PythonObject, run: PythonObject) raises -> PrepPublicX:
    """UNPACK: X through the door's admission (`xprep_values`, unchanged: the same conversion, refusals and the
    DeviceRows device test). A fold kept on the device (record kind 1) is handed as its whole base and its int64
    row numbers (MEMBER_CAN_ROW_INDEX: the member gathers it on the device where the door's transport did)."""
    var record = xprep_values(source, entries, run)
    var rows = Int(py=record[3])
    var cols = Int(py=record[4])
    var base = record[1]
    var address = Int(py=classical_address(base))
    var index = MemberMatrix()
    var whole = rows
    if Int(py=record[0]) == 1:
        var indices = record[2]
        index = MemberMatrix(Int(py=classical_address(indices)), rows, 1, MEMBER_I64)
        _ = indices  # the record keeps the row numbers alive
        whole = Int(py=base.shape[0])
    _ = base  # the record keeps X's words alive
    return PrepPublicX(record^, MemberMatrix(address, whole, cols), index, rows, cols)


def _prep_public_call(plan: MemberPlan, mut call: MemberCall, operation: Int, x: PrepPublicX,
    run: PythonObject) raises:
    """RUN of one member operation over X. The thread's resident scope is read where the door's transport read it
    (an image with the range runner), and X's object is offered once as the scope cache's pin (THE PIN RULE,
    core/member_abi.mojo; the door's cache pinned the same object). The GIL is released around the call for a kind
    with MEMBER_GIL_DOOR / MEMBER_GIL_FREE: `plan.member.capabilities` is the state's KIND-EXACT mask, asked once
    when the plan was made (`_prep_kind_mask`; wave 3 asked it on every call)."""
    call.x = x.x
    call.row_index = x.row_index
    call.scope = MEMBER_SCOPE_NONE
    call.pin = 0
    var token = 0
    if (plan.route.flags & PREP_ROUTE_RANGES) != 0:
        var scope = _scope_word(run)
        if scope >= 0:
            call.scope = scope
            token = member_pin_take(x.record[1], 1)
            call.pin = token
    try:
        if (plan.member.capabilities & (MEMBER_GIL_DOOR | MEMBER_GIL_FREE)) != 0:
            with GILReleased(Python()):
                _ = member_call(plan.member, operation, call)
        else:
            _ = member_call(plan.member, operation, call)
    finally:
        if token != 0:
            member_pin_return(token, 1 - member_pin_settle(call))


def _prep_kind_mask(mut plan: MemberPlan, state: Int) raises:
    """Once per plan: the state's KIND-EXACT capability mask into `plan.member.capabilities` (the resolver's is
    the family union, which says nothing of one kind's GIL rule). Read by every later call of the plan."""
    var probe = MemberCall(plan.route, state)
    plan.member.capabilities = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)


def _prep_admit_resolved(model: PythonObject, fields: PythonObject, kind: Int, mode: PythonObject,
    entries: PythonObject, run: PythonObject, prior: MemberHeldView, mut owner: MemberOwner) raises:
    """The family's admission over the route the fit already resolved (no second route read). `prior`: the plan
    the estimator holds for this image and context (a refit): its member entry and route are reused, so the
    route, the member table lookup and its capability questions run once per estimator and image."""
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = kind
    if kind != PREP_KIND_ROBUST:
        raise Error("RuntimeError: mojolearn: Prep member kind " + String(kind) + " has no public adapter")
    prep_robust_fill(model, fields, mode, entries, run, owner)
    if prior.published:
        owner.plan.route = prior.plan.route
        owner.plan.member = prior.plan.member
        owner.pins = entries  # the route's pins (`prep_robust_route` pins the image entries, nothing else)
    else:
        prep_robust_route(model, entries, scaler_route_held(model, entries), run, owner)
        owner.plan.member = member_resolve_family(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True


def _field_address(value: PythonObject) -> Int:
    """The data address of a fitted vector field: 0 for None (an absent block), -1 for anything without one (a
    miss, never a refusal here)."""
    if value is None:
        return 0
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def _robust_pack_views(model: PythonObject, fields: PythonObject, run: PythonObject, plan: MemberPlan, state: Int,
    plan_key: PythonObject, pins: PythonObject, mode: PythonObject, fit: Bool, nk: _KEYS) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner and point `center_` / `scale_` at views of its
    blocks (None for an empty block, as the door wrote); `fit`: also the door's other fitted fields in its order
    (numeric_mode_ = `mode`, n_features_in_, the fitted flag, a refit forgets feature names). Returns the owner.
    Used by fit and by the transform's import fallback (the re-point)."""
    var call = MemberCall(plan.route, state)
    var d = 0
    var center = MemberMatrix()
    var scale = MemberMatrix()
    try:
        call.block = MEMBER_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        d = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)[0])
        call.block = PREP_BLOCK_CENTER
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        center = call.dst
        call.block = PREP_BLOCK_SCALE
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        scale = call.dst
    except error:
        member_free(plan, call)
        raise error^
    var center_address = center.data if center.cols > 0 else 0
    var scale_address = scale.data if scale.cols > 0 else 0
    # THE BLOCK LIST of RobustScaler: center_ -> CENTER (a view, compared; None: 0), scale_ -> SCALE (a view,
    # compared; None: 0); n_features_in_ (a word, compared: the door's transform read it per call).
    var views: List[Int] = [center_address, scale_address]
    var words: List[Float64] = [Float64(d)]
    var owner = member_held_view_keep(model, plan_key, run, pins, plan, state, views^, words^)
    var output_context = py_item(run, nk[].k_output_context)
    # (statements, not conditional expressions: a raising call inside one is a compile risk, AGENTS.md part 6)
    var center_view = PythonObject(None)
    if center_address != 0:
        center_view = member_view_native_array(owner, center_address, d, 0, "<f4", output_context)
    var scale_view = PythonObject(None)
    if scale_address != 0:
        scale_view = member_view_native_array(owner, scale_address, d, 0, "<f4", output_context)
    py_setitem(fields, nk[].k_center_, center_view)
    py_setitem(fields, nk[].k_scale_, scale_view)
    if fit:
        py_setitem(fields, nk[].k_numeric_mode_, mode)
        py_setitem(fields, nk[].k_n_features_in_, d)
        py_setitem(fields, nk[].k__mojolearn_fitted, True)
        if py_contains(fields, nk[].k_feature_names_in_):
            _ = py_call(fields.pop, nk[].k_feature_names_in_)
    return owner


def prep_public_fit(model: PythonObject, fields: PythonObject, kind: Int, source: PythonObject,
    target: PythonObject, run: PythonObject, project: Bool) raises -> PythonObject:
    """fit (`project` False: returns `model`) or fit_transform (returns the transformed training rows) of the public
    Prep estimator `model` of member kind `kind` on its route context `run`."""
    var nk = robust_keys()
    # UNPACK, in the door's order: the route, X, y, then the parameters (their refusals after X's).
    var mode = scaler_requested_mode(fields, run)
    var entries = scaler_entries(model, mode, run)
    var x = prep_public_x(source, entries, run)
    _target(target, x.rows, run)
    var prior = member_held_route_plan(model, entries, run)
    var owner = MemberOwner()
    _prep_admit_resolved(model, fields, kind, mode, entries, run, prior, owner)
    var output = PythonObject(None)
    var call = member_new(owner.plan)
    var kept = False
    try:
        if not prior.published:
            _prep_kind_mask(owner.plan, call.state)
        var dst = PythonObject(None)
        if project:
            # fit_transform: the training rows' transform into the output (the member's fused program when the
            # door fused it, else its transform on the same X: X is admitted once, as the door's record path).
            dst = xprep_storage(x.rows * x.cols, run)
            call.dst = MemberMatrix(Int(py=dst[1]), x.rows, x.cols)
            call.fit_output = MEMBER_OP_TRANSFORM
        # RUN
        _prep_public_call(owner.plan, call, MEMBER_OP_FIT, x, run)
        # PACK
        if project:
            output = xprep_take(dst[0], 0, x.rows, x.cols, py_item(run, nk[].k_output_context))
        _ = dst
        if member_held_type_ready():
            # The prep member owns its fitted words: a kind without MEMBER_BORROWS_FIT needs no `member_own`.
            if (owner.plan.member.capabilities & MEMBER_BORROWS_FIT) != 0:
                member_own(owner.plan, call.state)
            kept = True  # from the keep on, the owner object frees the state
            _ = _robust_pack_views(model, fields, run, owner.plan, call.state, entries, owner.pins, mode, True, nk)
        else:
            # No owner type in this interpreter (its registering image is not loaded): the fitted arrays are
            # copies (`prep_member_pack`) and the state is this fit's own, as before the hold.
            prep_member_pack(model, fields, run, PythonObject(None), owner.plan, call.state)
    finally:
        if not kept:
            member_free(owner.plan, call)
    _ = x^
    _ = owner.pins
    _ = prior.keeper
    if project:
        return output
    return model


def _robust_hold(model: PythonObject, fields: PythonObject, kind: Int, entries: PythonObject, run: PythonObject,
    cols: Int, nk: _KEYS) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state when `center_` / `scale_` are still its views (or still None) and
    `n_features_in_` its width; else the fields imported ONCE into a new state on the fitted mode's image (a
    serving admission), kept, and the fields re-pointed to its views. Raises the door's words (another width, a
    malformed fitted attribute), the width first, as the door's transform did."""
    var fitted = read_int_or(py_item(fields, nk[].k_n_features_in_), builtin_types(), -1)
    var views: List[Int] = [_field_address(py_item(fields, nk[].k_center_)),
        _field_address(py_item(fields, nk[].k_scale_))]
    var words: List[Float64] = [Float64(fitted)]
    var held = member_held_view(model, entries, run, views, words)
    if held.published:
        return held^
    # THE FALLBACK (first transform of a loaded / cloned estimator, an assigned field, another image): the door's
    # width refusal before its fitted-vector refusals, then one admission and one import.
    robust_check_features(fitted, cols)
    var b = py_item(run, "prep_builtins")  # the builtins module the scaler context holds (_native_prep_device)
    var owner = MemberOwner()
    owner.serving = True
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = kind
    _ = prep_member_admit(model, fields, kind, run, b, owner)
    owner.plan.member = member_resolve_family(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    var state = prep_member_state(model, fields, run, b, owner.plan)
    try:
        _prep_kind_mask(owner.plan, state)
    except error:
        var call = MemberCall(owner.plan.route, state)
        member_free(owner.plan, call)
        raise error^
    if not member_held_type_ready():
        # No owner type: the state is this operation's own (`loose`), freed by the caller after its RUN.
        held.plan = owner.plan.copy()
        held.state = state
        held.keeper = owner.pins
        held.published = False
        return held^
    var keeper = _robust_pack_views(model, fields, run, owner.plan, state, entries, owner.pins, PythonObject(None),
        False, nk)
    held.plan = owner.plan.copy()
    held.state = state
    held.keeper = keeper
    held.published = True
    return held^


def prep_public_transform(model: PythonObject, fields: PythonObject, kind: Int, source: PythonObject,
    run: PythonObject) raises -> PythonObject:
    """transform of the fitted public Prep estimator `model` (kinds whose output has X's width) on its route
    context `run`. The caller has made the door's fitted-state refusals (not fitted, no n_features_in_)."""
    var nk = robust_keys()
    # UNPACK: the fitted mode's image, as the door's transform read it, for X's admission.
    var entries = scaler_entries(model, py_item(fields, nk[].k_numeric_mode_), run)
    var x = prep_public_x(source, entries, run)
    var held = _robust_hold(model, fields, kind, entries, run, x.cols, nk)
    var output = PythonObject(None)
    try:
        var dst = xprep_storage(x.rows * x.cols, run)
        var call = member_call_of(held.plan, held.state)
        call.dst = MemberMatrix(Int(py=dst[1]), x.rows, x.cols)
        # RUN (the member refuses another feature count in the door's words before it writes dst)
        _prep_public_call(held.plan, call, MEMBER_OP_TRANSFORM, x, run)
        # PACK
        output = xprep_take(dst[0], 0, x.rows, x.cols, py_item(run, nk[].k_output_context))
        _ = dst
    finally:
        if not held.published and held.state != 0:
            # a state no owner keeps (no owner type loaded): this operation's own
            var loose = MemberCall(held.plan.route, held.state)
            member_free(held.plan, loose)
    _ = held.keeper
    _ = x^
    return output
