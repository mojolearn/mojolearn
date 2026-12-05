# SPDX-License-Identifier: Apache-2.0
"""PowerTransformer's PUBLIC adapter (lane pyout-w4g-L6, docs/plans/PYTHON_OUT_OF_CORE.md wave 4): fit, fit_transform,
transform and inverse_transform as UNPACK -> `member_call` -> PACK over the Prep member kind 6 (core/prep_member.mojo),
the one implementation, on THE VIEW HOLD (bindings/member_held_view_door.mojo; recipe: the lane typed-core-L1 RESULT
"Lifetime scheme v2"). The estimator's door (bindings/prep_stateless_native_door.mojo `_stateless_kinds`) keeps the
public lifecycle around these and decides and computes nothing of its own.

  UNPACK  the image selection of the door (`stateless_entries` on the process's default mode at fit, on
          `numeric_mode_` at transform), X through the door's admission (`xprep_values`), the door's `_power_fit`
          checks in its order (`prep_power_words`: method, standardize, the binding words), its transform reads and
          refusals in its words and order (not fitted, X's width, standardize, lambdas_, `_mean` / `_scale` when
          standardizing, the anchors when `_pt_anchor` is set, `_method`), `_method` and standardize per transform
          (`call.params` [1], [2]); the route admission on the estimator's FIRST fit only (`member_held_route_plan`).
  RUN     one member operation, the GIL released (kind 6 is MEMBER_GIL_DOOR: the door released it around its
          transport): FIT into a NEW state (the door's `_power_program` and its Box-Cox refusal), then for
          fit_transform the TRANSFORM on that state (the door's fit_transform was its `_power_fit` then its
          `_power_apply`); TRANSFORM / INVERSE_TRANSFORM on the held state, in the door's arena (`xprep_storage` of
          its layout, `prep_power_dst_arena`) handed as `dst` under MEMBER_DST_ARENA: the member runs there and copies
          nothing; a large output goes to the door's output store through the image's output region.
  PACK    the door's `_power_fit` attributes in its order: `lambdas_`, `_pt_anchor`, `_pt_anchor_kind` (None unless
          kept), `_mean`, `_scale` (None without standardize) as VIEWS of the state's blocks EXTRA / ANCHOR /
          ANCHOR_KIND / CENTER / SCALE, `_method`, `numeric_mode_`, `n_features_in_`; the output as the door took it
          (`xprep_take` at the layout's output word).

THE BLOCK LIST of PowerTransformer: `lambdas_` -> EXTRA, `_mean` -> CENTER, `_scale` -> SCALE, `_pt_anchor` -> ANCHOR,
`_pt_anchor_kind` -> ANCHOR_KIND (float32 features each; a None field is the address 0 on both sides), SCALARS
[n_features_in_] (compared). A MISS (no owner: unpickle, clone, copy; a replaced block or a changed width) imports the
fields once (`prep_quantile_power_state`), holds them and re-points the present fields to the new views. Without the
owner type loaded (`member_held_type_ready` False) the fit's blocks are copied out and each transform imports once and
frees (the meta callers' loose rule).

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member's program runs X's words on the image.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_balanced import py_item, py_call, py_type, py_get, py_setitem, py_contains, py_fields
from bindings.py_scalars import builtin_types
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    member_held_object_keep, member_held_view_identify, member_held_object_view, member_held_key,
    member_held_route_plan,
)
from bindings.member_view_array_pack import member_view_array
from bindings.prep_stateless_route_unpack import stateless_entries, stateless_caps
from bindings.p3_prep_fitted_unpack import prep_fitted_vector
from bindings.x_prep_native_owner_door import xprep_take
from bindings.classical_arrays_door import classical_address, classical_typed
from providers.python.member_held_field_unpack import held_field_address
from core.hostptr import f32_ptr
from providers.python.member_prep_route_unpack import prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, member_call, member_call_of, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import (
    PREP_KIND_POWER, PREP_POWER_PARAM_COUNT, PREP_BLOCK_CENTER, PREP_BLOCK_SCALE, PREP_BLOCK_EXTRA,
    PREP_BLOCK_ANCHOR, PREP_BLOCK_ANCHOR_KIND, prep_power_dst_arena,
)
from providers.python.member_prep_route_unpack import prep_route_admit, prep_power_words, prep_quantile_power_state
from providers.python.prep_binarizer_public_door import (
    _BinarizerX, _binarizer_x, prep_stateless_member_call, prep_stateless_dst,
)


def _plan(model: PythonObject, fields: PythonObject, mode: PythonObject, entries: PythonObject, run: PythonObject,
    serving: Bool) raises -> MemberPlan:
    """The member plan of this estimator's route: the one its held state was made with on this image selection and
    context (a refit resolves nothing; the parameter words are read again with the door's checks, as the door's
    `_power_fit` read them per fit), else admitted and resolved ONCE here. A serving admission (a transform's miss)
    reads no fit word: the door's transform read `_method` and standardize (the caller sets words 1 and 2 per call),
    and the held state carries the fitted vectors."""
    var prior = member_held_route_plan(model, entries, run)
    if prior.published:
        var plan = MemberPlan()
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        if not serving:
            plan.params = prep_power_words(fields, mode, entries)
        return plan^
    var owner = MemberOwner()
    owner.serving = serving
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = PREP_KIND_POWER
    var words = List[Float64](length=PREP_POWER_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_POWER)
    if not serving:
        words = prep_power_words(fields, mode, entries)
    prep_route_admit(model, entries, run, owner, stateless_caps(model, entries), False)
    owner.plan.params = words^
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _address(value: PythonObject) raises -> Int:
    # A fitted field's view address; None (not fitted for it) is 0 on both sides of the hold; a field with no data
    # address (the door converted it) misses, and the miss imports it as the door did (held_field_address).
    return held_field_address(value)


def _copy_words(address: Int, count: Int, run: PythonObject) raises -> PythonObject:
    # The loose rule's PACK (no owner type): the door's own float32 array of the words, one copy.
    var out = classical_typed(Python.tuple(count), "<f4", run["output_context"])
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(out))), src=f32_ptr(address), count=count)
    _ = out  # keep the Python object alive through the copy above
    return out


def _pack(model: PythonObject, fields: PythonObject, entries: PythonObject, run: PythonObject, plan: MemberPlan,
    state: Int, mode: PythonObject, fit: Bool, mut keeper: PythonObject) raises -> Int:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record write) and point the fitted fields at
    views of its blocks (a block of no words: None, as the door left it); `fit`: also the door's other `_power_fit`
    attributes, in its order. Without the owner type the blocks are copied out and the caller frees `state`. On a
    failed EXPORT `state` is freed here. Returns X's width. `keeper` receives the owner (THE SAFETY RULES 1, wave 7
    round 3, R3-PREP: the caller's run on `state` names it after its window; the record and the re-pointed fields
    alone may be replaced by another thread meanwhile)."""
    var call = MemberCall(plan.route, state)
    var output_context = PythonObject(None)
    var d = 0
    var blocks: List[Int] = [PREP_BLOCK_EXTRA, PREP_BLOCK_ANCHOR, PREP_BLOCK_ANCHOR_KIND, PREP_BLOCK_CENTER,
                             PREP_BLOCK_SCALE]
    var addresses = List[Int](length=5, fill=0)
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.flags = 0
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        d = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)[0])
        for i in range(5):  # driver-loop: over the kind's five fitted blocks
            call.block = blocks[i]
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            # A block of no words stands for the door's None.
            addresses[i] = call.dst.data if call.dst.rows * call.dst.cols == d else 0
        output_context = py_item(run, "output_context")  # before the keep (THE SAFETY RULES 4)
    except error:
        member_free(plan, call)
        raise error^
    var arrays = List[PythonObject](length=5, fill=PythonObject(None))
    if member_held_type_ready():
        # THE OBJECT FORM (wave 6): the hold's keys in the door's transform read order: lambdas_, _mean, _scale,
        # _pt_anchor, _pt_anchor_kind, each (block address, the published view), or (0, None) for a None field.
        var words: List[Float64] = [Float64(d)]
        var owner = member_held_object_keep(model, entries, run, entries, plan, state, words^)
        keeper = owner
        for i in range(5):  # driver-loop: over the kind's five fitted blocks
            if addresses[i] != 0:
                arrays[i] = member_view_array(owner, addresses[i], d, 0, "<f4", output_context)
        var order: List[Int] = [0, 3, 4, 1, 2]
        var keys = List[Int](capacity=10)
        for i in range(5):  # small-loop(the kind's five fitted blocks)
            member_held_key(keys, arrays[order[i]], addresses[order[i]])
        member_held_view_identify(owner, keys, List[Int]())
    else:
        for i in range(5):  # driver-loop: over the kind's five fitted blocks
            if addresses[i] != 0:
                arrays[i] = _copy_words(addresses[i], d, run)
    # The door's `_power_fit` order: lambdas_, _pt_anchor, _pt_anchor_kind, _mean, _scale.
    py_setitem(fields, "lambdas_", arrays[0])
    py_setitem(fields, "_pt_anchor", arrays[1])
    py_setitem(fields, "_pt_anchor_kind", arrays[2])
    py_setitem(fields, "_mean", arrays[3])
    py_setitem(fields, "_scale", arrays[4])
    if fit:
        py_setitem(fields, "_method", Int(plan.params[1]))
        py_setitem(fields, "numeric_mode_", mode)
        py_setitem(fields, "n_features_in_", d)
    return d


def _apply(plan: MemberPlan, state: Int, x: _BinarizerX, standardize: Bool, anchored: Bool, inverse: Bool,
    run: PythonObject) raises -> PythonObject:
    """RUN of the door's `_power_apply` on `state` in the door's arena, then its output PACK."""
    var layout = prep_power_dst_arena(x.rows, x.cols, standardize, anchored, plan.route.flags)
    var call = member_call_of(plan, state)
    var dst = prep_stateless_dst(call, layout, x.rows, x.cols, run)
    prep_stateless_member_call(plan, call, MEMBER_OP_INVERSE_TRANSFORM if inverse else MEMBER_OP_TRANSFORM, x.x,
                               x.row_index, x.record[1], run)
    var result = xprep_take(dst[0], layout.out, x.rows, x.cols, run["output_context"])
    _ = dst
    return result


def power_public_fit(model: PythonObject, source: PythonObject, run: PythonObject,
    project: Bool) raises -> PythonObject:
    """fit (`project` False: returns `model`) or fit_transform (returns the transformed training rows) of the public
    PowerTransformer `model` on its route context `run`."""
    var fields = py_fields(model)
    # UNPACK, in the door's order: the selection on the default mode, X, then the `_power_fit` checks (in `_plan`).
    var mode = run["backend_fields"]["_DEFAULT_MODE"]
    var entries = stateless_entries(model, mode, run)
    var x = _binarizer_x(source, entries, run)
    var plan = _plan(model, fields, mode, entries, run, False)
    var call = member_new(plan)
    try:
        # RUN: the door's fit program over X (its Box-Cox refusal before any attribute is set).
        prep_stateless_member_call(plan, call, MEMBER_OP_FIT, x.x, x.row_index, x.record[1], run)
    except error:
        member_free(plan, call)
        raise error^
    var loose = not member_held_type_ready()
    var state = call.state
    var keeper = PythonObject(None)
    var output = PythonObject(None)
    try:
        # PACK, in the door's `_power_fit` order (inside the try: a raise of the copying PACK frees the loose state).
        _ = _pack(model, fields, entries, run, plan, state, mode, True, keeper)
        if project:
            # The door's fit_transform: its `_power_apply` on the X converted for the fit (standardize and `_method`,
            # read again there, are the fit's words 2 and 1: nothing runs between the reads).
            output = _apply(plan, state, x, plan.params[2] != 0.0, fields["_pt_anchor"] is not None, False, run)
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper  # THE SAFETY RULES 1: the owner of the state the fit_transform ran on
    _ = x^
    _ = entries
    if project:
        return output
    return model


def power_public_transform(model: PythonObject, source: PythonObject, run: PythonObject,
    inverse: Bool) raises -> PythonObject:
    """transform (`inverse` False) or inverse_transform of the public PowerTransformer `model` on its route context
    `run`, with the door's refusals in its words and order."""
    var fields = py_fields(model)
    if not py_contains(fields, "n_features_in_"):
        raise Error("RuntimeError: mojolearn: this " + String(py_type(model).__name__) + " instance is not fitted yet")
    # UNPACK: the fitted mode's image (X is admitted on it), X, the door's width check, its fitted reads in its order.
    var mode = fields["numeric_mode_"]
    var entries = stateless_entries(model, mode, run)
    var x = _binarizer_x(source, entries, run)
    var fitted = fields["n_features_in_"]
    var bt = builtin_types()
    if py_type(fitted) is not bt[].t_int or Int(py=fitted) != x.cols:
        raise Error("mojolearn: X has " + String(x.cols) + " features, " + String(py_type(model).__name__) + " was fitted with "
                    + String(py_call(bt[].t_str, fitted)))
    var standardize = Bool(py=fields["standardize"])
    var lambdas = fields["lambdas_"]
    if lambdas is None:
        _ = prep_fitted_vector(lambdas, run)  # the door's refusal of an unset fitted vector, in its words
    var mean = PythonObject(None)
    var scale = PythonObject(None)
    if standardize:
        mean = fields["_mean"]
        scale = fields["_scale"]
        if mean is None or scale is None:
            # the door's refusal (it read both before its run), in its words
            _ = prep_fitted_vector(mean, run)
            _ = prep_fitted_vector(scale, run)
    else:
        mean = py_get(fields, "_mean")
        scale = py_get(fields, "_scale")
    var anchor = py_get(fields, "_pt_anchor")
    var anchor_kind = py_get(fields, "_pt_anchor_kind")
    var anchored = anchor is not None
    if anchored and anchor_kind is None:
        _ = prep_fitted_vector(fields["_pt_anchor_kind"], run)
    var method = Int(py=fields["_method"])
    var keys = List[Int](capacity=10)
    member_held_key(keys, lambdas, _address(lambdas))
    member_held_key(keys, mean, _address(mean))
    member_held_key(keys, scale, _address(scale))
    member_held_key(keys, anchor, _address(anchor))
    member_held_key(keys, anchor_kind, _address(anchor_kind))
    var words: List[Float64] = [Float64(x.cols)]
    var held = member_held_object_view(model, entries, run, keys, words)
    _ = lambdas
    _ = mean
    _ = scale
    _ = anchor
    _ = anchor_kind
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
    var state = held.state
    var keeper = held.keeper
    var loose = False
    if not held.published:
        # A MISS: a serving admission on the fitted mode's image, the fields imported ONCE, then held and the
        # present fields re-pointed at the new state's views.
        plan = _plan(model, fields, mode, entries, run, True)
        state = prep_quantile_power_state(fields, run, plan, True, standardize)
        if member_held_type_ready():
            _ = _pack(model, fields, entries, run, plan, state, PythonObject(None), False, keeper)
        else:
            loose = True
    # The door's per-transform `_method` and standardize reads, as call.params [1], [2] (the member reads them
    # there); `plan` is this call's own copy.
    plan.params[1] = Float64(method)
    plan.params[2] = 1.0 if standardize else 0.0
    var output = PythonObject(None)
    try:
        output = _apply(plan, state, x, standardize, anchored, inverse, run)
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    _ = x^
    _ = entries
    return output
