# SPDX-License-Identifier: Apache-2.0
"""MaxAbsScaler's PUBLIC adapter (lane pyout-w4-L6, docs/plans/PYTHON_OUT_OF_CORE.md wave 4): fit, fit_transform and
transform as UNPACK -> `member_call` -> PACK over the Prep member kind 1 (core/prep_member.mojo), the one
implementation, on THE VIEW HOLD (bindings/member_held_view_door.mojo; recipe: the lane typed-core-L1 RESULT
"Lifetime scheme v2"). The estimator's door (bindings/maxabs_native_door.mojo) keeps its parameter and lifecycle
operations and calls these for its data operations; it decides and computes nothing of its own.

  UNPACK  the estimator's image route, read as the door read it per fit (`scaler_requested_mode`, `scaler_entries`,
          `scaler_route_held`, `scaler_held_flags`), X through the door's own admission for the route (the direct
          fit's host rows `_values(..., True)`, else `xprep_values` with a fold as its base and row numbers), y's
          check (`_target`), then the family's admission over that route (`prep_maxabs_fill`, the one admit) on the
          estimator's FIRST fit only: a refit reuses the held plan (`member_held_route_plan`).
  RUN     one member operation: FIT (with `fit_output` = TRANSFORM for fit_transform) into a NEW state, or
          TRANSFORM on the held state, the GIL released around it (MEMBER_GIL_DOOR: the door released it around its
          transport run and its direct entry). The member runs the door's routes: the direct fit
          (XP_MAXABS_FIT_DIRECT, `maxabs_fit_direct`) where the image ships it, else the x_prep program.
  PACK    `max_abs_` and `scale_` as VIEWS of the state's blocks (`member_view_array`, no copy) pinned by the owner
          `member_held_object_keep` keeps in the estimator's record, keyed by the (data address, identity) of the
          published `scale_` (THE OBJECT FORM, wave 6); the scalar attributes in the door's order; the
          output array (`xprep_storage` / `xprep_take`, the door's type).

THE BLOCK LIST of MaxAbsScaler: `scale_` -> PREP_BLOCK_SCALE (a view, compared: the door's transform read it by
address per call); `n_features_in_` -> SCALARS[0] (a word, compared: the door's transform read it per call);
`max_abs_` -> PREP_BLOCK_MAX_ABS (a view, not compared: no transform reads it); `n_samples_seen_` -> SCALARS[1]
(nothing after fit reads it). A MISS (no owner: unpickle, clone, copy; a reassigned `scale_`; a changed
`n_features_in_`) imports the fields once (`prep_maxabs_serving_state`) and re-points the non-None fitted arrays at the new
state's views. Without the owner type loaded (`member_held_type_ready` False) the fit copies the attributes
(`prep_member_pack`) and each transform imports once and frees (the meta callers' loose rule).

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member splits its own rows across the cores.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_item, py_get, py_call, py_setitem, py_contains
from bindings.py_scalars import builtin_types, read_int_or
from bindings.classical_arrays_door import classical_address
from providers.python.member_held_field_unpack import held_field_address
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    member_held_object_keep, member_held_view_identify, member_held_object_view, member_held_key,
    member_held_route_plan,
)
from bindings.member_view_array_pack import member_view_array
from bindings.member_scope_door import member_pin_take, member_pin_return
from bindings.scaler_lifecycle_native_door import scaler_entries, scaler_requested_mode
from bindings.scaler_route_unpack import scaler_route_held, scaler_held_flags, SCALER_CAP_MAXABS_DIRECT
from bindings.x_prep_native_inputs_door import _target, _values
from bindings.x_prep_native_owner_door import xprep_storage, xprep_take, _scope_word
from providers.python.member_prep_route_unpack import prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free, member_pin_settle,
    member_resolve_family, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS,
    MEMBER_SCOPE_NONE, MEMBER_DST_ARENA,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import (
    PREP_KIND_MAXABS, PREP_BLOCK_MAX_ABS, PREP_BLOCK_SCALE, prep_dst_arena, prep_fit_dst_arena,
)
from core.prep_x_record import PREP_ROUTE_RANGES, PREP_ROUTE_MAXABS_DIRECT
from providers.python.member_prep_boundary_door import (
    prep_maxabs_fill, prep_maxabs_words, prep_member_pack, prep_maxabs_serving_state,
)
from providers.python.prep_public_member_door import PrepPublicX, prep_public_x


def _maxabs_x(source: PythonObject, entries: PythonObject, run: PythonObject, direct: Bool) raises -> PrepPublicX:
    """UNPACK X as the door's `maxabs_x_unpack`: the direct fit owns its upload and reads host rows (the door's
    row materialization, `_values(..., True)`); the program route keeps the established admission (`xprep_values`:
    device rows, resident cache)."""
    if not direct:
        return prep_public_x(source, entries, run)
    var dense = _values(source, run, True)
    var rows = Int(py=dense.shape[0])
    var cols = Int(py=dense.shape[1])
    var address = Int(py=classical_address(dense))
    var record = Python.tuple(0, dense, PythonObject(None), rows, cols)
    var out = PrepPublicX(record^, MemberMatrix(address, rows, cols), MemberMatrix(), rows, cols)
    _ = dense  # named after the result takes the address; the record (in the result) keeps it alive
    return out^


def _maxabs_call(plan: MemberPlan, mut call: MemberCall, operation: Int, x: PrepPublicX, run: PythonObject,
    scoped: Bool) raises:
    """RUN of one member operation over X with the GIL released (kind 1 is MEMBER_GIL_DOOR,
    core/prep_member.mojo capability block). `scoped`: a program route reads the thread's resident scope where the
    door's transport read it (an image with the range runner) and offers X's object once as the cache's pin (THE
    PIN RULE, core/member_abi.mojo); a direct fit alone reads no scope, as the door's direct entry did not."""
    call.x = x.x
    call.row_index = x.row_index
    call.scope = MEMBER_SCOPE_NONE
    call.pin = 0
    var token = 0
    if scoped and (plan.route.flags & PREP_ROUTE_RANGES) != 0:
        var scope = _scope_word(run)
        if scope >= 0:
            call.scope = scope
            token = member_pin_take(x.record[1], 1)
            call.pin = token
    try:
        with GILReleased(Python()):
            _ = member_call(plan.member, operation, call)
    finally:
        if token != 0:
            member_pin_return(token, 1 - member_pin_settle(call))


def _maxabs_pack_views(model: PythonObject, fields: PythonObject, run: PythonObject, plan: MemberPlan, state: Int,
    entries: PythonObject, fit: Bool, mode: PythonObject) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record write, keyed by the image selection
    `entries` and the route context `run`) and point `max_abs_` and `scale_` at views of its blocks; `fit`: also
    the scalar attributes, in the door's `maxabs_fit_pack` order. The import fallback (`fit` False) re-points only
    the fitted arrays that are not None. Returns the owner. The owner frees the state from here, kept or not."""
    var call = MemberCall(plan.route, state)
    var max_address = 0
    var scale_address = 0
    var scale_words = 0
    var max_words = 0
    var d = 0
    var seen = 0
    var repoint_max = False
    var repoint_scale = False
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.flags = 0
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        d = Int(scalars[0])
        seen = Int(scalars[1])
        call.block = PREP_BLOCK_MAX_ABS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        max_address = call.dst.data
        max_words = call.dst.cols
        call.block = PREP_BLOCK_SCALE
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        scale_address = call.dst.data
        scale_words = call.dst.cols
        # The miss import (`prep_maxabs_serving_state`) leaves an unusable max_abs_ out (the transform never reads
        # it): then the field stays as it was. Read before the keep (THE SAFETY RULES 4, wave 7 round 3, R3-PREP).
        repoint_max = fit or (py_get(fields, "max_abs_") is not None and max_words == d and d > 0)
        repoint_scale = fit or py_get(fields, "scale_") is not None
    except error:
        member_free(plan, call)
        raise error^
    # THE OBJECT FORM (wave 6, w5-hold-key-RESULT.md recipe): the held key is the (data address, identity) of the
    # scale_ the next transform reads: the new view, or None (address 0) for a None scale_.
    var words: List[Float64] = [Float64(d)]
    var owner = member_held_object_keep(model, entries, run, entries, plan, state, words^)
    var output_context = py_item(run, "output_context")
    if repoint_max:
        py_setitem(fields, "max_abs_", member_view_array(owner, max_address, d, 0, "<f4", output_context))
    var scale_object = PythonObject(None)
    if repoint_scale:
        scale_object = member_view_array(owner, scale_address, d, 0, "<f4", output_context)
        py_setitem(fields, "scale_", scale_object)
    var keys = List[Int](capacity=2)
    member_held_key(keys, scale_object, scale_address if repoint_scale and scale_words > 0 else 0)
    member_held_view_identify(owner, keys, List[Int]())
    if fit:
        py_setitem(fields, "n_features_in_", d)
        py_setitem(fields, "n_samples_seen_", seen)
        py_setitem(fields, "numeric_mode_", mode)
        py_setitem(fields, "_mojolearn_fitted", True)
        if py_contains(fields, "feature_names_in_"):
            _ = py_call(fields.pop, "feature_names_in_")
    return owner


def _maxabs_plan(model: PythonObject, entries: PythonObject, flags: Int, run: PythonObject,
    serving: Bool) raises -> MemberPlan:
    """The member plan of this estimator's route: the one its held state was made with on this image selection
    and context (a refit resolves nothing; the parameter words are read again, as the door read them per fit),
    else admitted and resolved ONCE here."""
    var prior = member_held_route_plan(model, entries, run)
    if prior.published:
        var plan = MemberPlan()
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        plan.params = prep_maxabs_words()
        return plan^
    var owner = MemberOwner()
    owner.serving = serving
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = PREP_KIND_MAXABS
    prep_maxabs_fill(model, entries, scaler_route_held(model, entries), flags, run, owner)
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def maxabs_public_fit(model: PythonObject, fields: PythonObject, source: PythonObject, target: PythonObject,
    run: PythonObject, project: Bool) raises -> PythonObject:
    """fit (`project` False: returns `model`) or fit_transform (returns the scaled training rows) of the public
    MaxAbsScaler `model` on its route context `run`."""
    # UNPACK, in the door's order: the selection, the route, X, y.
    var mode = scaler_requested_mode(fields, run)
    var entries = scaler_entries(model, mode, run)
    var flags = scaler_held_flags(scaler_route_held(model, entries), entries)
    var direct = (flags & SCALER_CAP_MAXABS_DIRECT) != 0
    var x = _maxabs_x(source, entries, run, direct)
    _target(target, x.rows, run)
    var plan = _maxabs_plan(model, entries, flags, run, False)
    var call = member_new(plan)
    var output = PythonObject(None)
    var dst = PythonObject(None)
    var out_word = 0
    try:
        if project:
            # fit_transform: the training rows' transform into the output (the fused program where the door fused
            # it, else the transform on the same X after the fit: X is admitted once, as the door's record path).
            # The door's own arena handed as `dst` under MEMBER_DST_ARENA (lane pyout-w4f-L6): the fused fit's
            # `xprep_storage(plan.arena)`, else the transform's `xprep_storage(host)`; the member runs there and
            # copies nothing, the output is the door's `xprep_take` at its word. A large output on an image with the
            # output region keeps the door's n x d output store; past the Int32 bound one word (the member refuses).
            var direct = (plan.route.flags & PREP_ROUTE_MAXABS_DIRECT) != 0 and x.row_index.rows == 0
            var layout = prep_fit_dst_arena(PREP_KIND_MAXABS, x.rows, x.cols, plan.params[2] != 0.0,
                                            plan.route.flags, direct)
            out_word = layout.out
            dst = xprep_storage(layout.words if layout.words > 0 else (1 if layout.out < 0 else x.rows * x.cols), run)
            if layout.words > 0:
                call.dst = MemberMatrix(Int(py=dst[1]), 1, layout.words)
                call.flags |= MEMBER_DST_ARENA
            else:
                call.dst = MemberMatrix(Int(py=dst[1]), x.rows, x.cols)
            call.fit_output = MEMBER_OP_TRANSFORM
        # RUN
        _maxabs_call(plan, call, MEMBER_OP_FIT, x, run, project or not direct)
    except error:
        member_free(plan, call)
        raise error^
    # PACK
    if project:
        # A raise here frees the new state (wave 7 round 3, R3-PREP; THE SAFETY RULES 4).
        try:
            output = xprep_take(dst[0], out_word, x.rows, x.cols, py_item(run, "output_context"))
        except error:
            member_free(plan, call)
            raise error^
    _ = dst
    if member_held_type_ready():
        _ = _maxabs_pack_views(model, fields, run, plan, call.state, entries, True, mode)
    else:
        try:
            prep_member_pack(model, fields, run, PythonObject(None), plan, call.state)
        finally:
            member_free(plan, call)
    _ = x^
    _ = entries
    if project:
        return output
    return model


def maxabs_public_transform(model: PythonObject, fields: PythonObject, source: PythonObject,
    run: PythonObject) raises -> PythonObject:
    """transform of the fitted public MaxAbsScaler `model` on its route context `run`. The caller has made the
    door's fitted-state refusals (not fitted, no n_features_in_)."""
    # UNPACK: the fitted mode's image, as the door's transform read it, for X's admission.
    var entries = scaler_entries(model, py_item(fields, "numeric_mode_"), run)
    var x = prep_public_x(source, entries, run)
    var scale = py_item(fields, "scale_")
    var scale_at = held_field_address(scale)
    var keys = List[Int](capacity=2)
    member_held_key(keys, scale, scale_at)
    var words: List[Float64] = [Float64(read_int_or(py_item(fields, "n_features_in_"), builtin_types(), -1))]
    var held = member_held_object_view(model, entries, run, keys, words)
    _ = scale
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
    var state = held.state
    var keeper = held.keeper
    var loose = False
    if not held.published:
        # A MISS: a serving admission on the fitted mode's image, the fields imported ONCE, then held and the
        # fitted arrays re-pointed at the new state's views.
        plan = _maxabs_plan(model, entries, scaler_held_flags(scaler_route_held(model, entries), entries), run, True)
        state = prep_maxabs_serving_state(fields, plan, x.cols, run)
        if member_held_type_ready():
            keeper = _maxabs_pack_views(model, fields, run, plan, state, entries, False, PythonObject(None))
        else:
            loose = True
    var output = PythonObject(None)
    try:
        # The door's `_maxabs_apply` storage (lane pyout-w4e-L6): its arena (`xprep_storage(host)` of
        # maxabs_apply_plan: X, scale_, the output) handed as `dst` under MEMBER_DST_ARENA, so the member runs there
        # and copies nothing; a large output on an image with the output region keeps the door's n x d output store.
        var layout = prep_dst_arena(PREP_KIND_MAXABS, x.rows, x.cols, scale_at != 0, plan.route.flags)
        var call = member_call_of(plan, state)
        # (past the Int32 bound, layout.out -1: the member refuses before it touches dst; one word, nothing written)
        var dst = xprep_storage(layout.words if layout.words > 0 else (1 if layout.out < 0 else x.rows * x.cols), run)
        if layout.words > 0:
            call.dst = MemberMatrix(Int(py=dst[1]), 1, layout.words)
            call.flags |= MEMBER_DST_ARENA
        else:
            call.dst = MemberMatrix(Int(py=dst[1]), x.rows, x.cols)
        # RUN (the member refuses another feature count in the door's words before it writes dst)
        _maxabs_call(plan, call, MEMBER_OP_TRANSFORM, x, run, True)
        # PACK: the door's `xprep_take` at its output word (a view of a large mapped arena, else one copy)
        output = xprep_take(dst[0], layout.out, x.rows, x.cols, py_item(run, "output_context"))
        _ = dst
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    _ = x^
    _ = entries
    return output
