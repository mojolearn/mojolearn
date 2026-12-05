# SPDX-License-Identifier: Apache-2.0
"""Normalizer's PUBLIC RUN (lane pyout-w4e-L6, docs/plans/PYTHON_OUT_OF_CORE.md wave 4): the fit, fit_transform and
transform computation as `member_call` over the Prep member kind 3 (core/prep_member.mojo), the one implementation,
on THE VIEW HOLD (bindings/member_held_view_door.mojo). The estimator's door (bindings/prep_normalizer_fit_pack.mojo
`normalizer_fit`, bindings/prep_normalizer_lifecycle_pack.mojo `normalizer_transform`) keeps its whole UNPACK (the
class settings, tags, hooks, X's snapshot and values, the compiled entries `_native_entries`, the width and the norm
code, read per call as before) and its PACK (fields, `parallel_public_result`); only its `_normalizer_apply` RUN is
replaced here.

  UNPACK  the door's, unchanged. The family's admission (`prep_stateless_admit_on` on the door's entries: the route
          words and the norm code) on the estimator's FIRST fit or a miss only.
  RUN     one member operation, the GIL released (kind 3 is MEMBER_GIL_DOOR: the door's `xprep_run` released it):
          FIT (with `fit_output` = TRANSFORM for fit_transform) into a NEW state, or TRANSFORM on the held state, with
          the door's CURRENT norm code (`call.params` [1]: the door read `norm` per transform).
          The output's storage is the door's (`xprep_storage` of its layout, `prep_dst_arena`): its arena under
          MEMBER_DST_ARENA (the member runs there and copies nothing), or its n x d output store for a large output
          on an image with the output region.
  PACK    the door's `xprep_take` at the layout's output word (a view of a large mapped arena, else one copy).

THE BLOCK LIST of Normalizer: no fitted array; `n_features_in_` -> SCALARS[0] (a word, compared): THE NO-ARRAY FORM
(`member_held_scalars_keep` / `member_held_scalars`, as Binarizer; wave 6). The plan key is the `numeric_mode_` object the
fit stored (the door selected its entries from it on every call, and `_native_entries` returns a fresh copy, so the
copy cannot key the hold); a changed mode object misses once and re-holds. A MISS imports the width once
(`prep_stateless_state`). Without the owner type loaded each transform imports once and frees.

SERIAL BY NATURE: one public operation's RUN handoff; the member's program runs X's words on the image.
"""
from std.python import Python, PythonObject
from bindings.py_balanced import py_item
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import member_held_scalars_keep, member_held_scalars, member_held_route_plan
from bindings.classical_arrays_door import classical_address
from bindings.x_prep_native_owner_door import xprep_take
from providers.python.member_prep_route_unpack import prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call_of, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import PREP_KIND_NORMALIZER, prep_dst_arena
from providers.python.member_prep_route_unpack import prep_stateless_admit_on, prep_stateless_state
from providers.python.prep_binarizer_public_door import prep_stateless_member_call, prep_stateless_dst


def _plan(model: PythonObject, fields: PythonObject, mode: PythonObject, entries: PythonObject,
    context: PythonObject, serving: Bool) raises -> MemberPlan:
    """The plan this estimator's held state was made with on `mode` and `context` (a refit resolves nothing), else
    admitted on the door's `entries` and resolved ONCE here."""
    var prior = member_held_route_plan(model, mode, context)
    if prior.published:
        var moved = MemberPlan()
        swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    var owner = MemberOwner()
    owner.serving = serving
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = PREP_KIND_NORMALIZER
    prep_stateless_admit_on(model, fields, PREP_KIND_NORMALIZER, entries, context, owner)
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _keep(model: PythonObject, mode: PythonObject, entries: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int, d: Int) raises -> PythonObject:
    """Hand `state` to the estimator's held owner (one record write; it pins `entries`); the owner frees it."""
    var words: List[Float64] = [Float64(d)]
    return member_held_scalars_keep(model, mode, context, entries, plan, state, words^)


def normalizer_member_fit(model: PythonObject, fields: PythonObject, mode: PythonObject, values: PythonObject,
    n: Int, d: Int, code: Int, entries: PythonObject, context: PythonObject, project: Bool) raises -> PythonObject:
    """The RUN of the door's fit (`project` False: records the width, returns None) or fit_transform (returns the
    normalized training rows, before the door's `parallel_public_result`). `values` is the door's admitted X (n x d
    host float32 words), `code` its norm code, `entries` its compiled entries for `mode` (the process mode)."""
    var plan = _plan(model, fields, mode, entries, context, False)
    plan.params[1] = Float64(code)
    var x = MemberMatrix(Int(py=classical_address(values)), n, d)
    var layout = prep_dst_arena(PREP_KIND_NORMALIZER, n, d, False, plan.route.flags)
    var call = member_new(plan)
    var dst = PythonObject(None)
    try:
        if project:
            dst = prep_stateless_dst(call, layout, n, d, context)
            call.fit_output = MEMBER_OP_TRANSFORM
        prep_stateless_member_call(plan, call, MEMBER_OP_FIT, x, MemberMatrix(), values, context)
    except error:
        member_free(plan, call)
        raise error^
    var output = PythonObject(None)
    if project:
        # A raise here frees the new state (wave 7 round 3, R3-PREP; THE SAFETY RULES 4).
        try:
            output = xprep_take(dst[0], layout.out, n, d, py_item(context, "output_context"))
        except error:
            member_free(plan, call)
            raise error^
    _ = dst
    if member_held_type_ready():
        _ = _keep(model, mode, entries, context, plan, call.state, d)
    else:
        member_free(plan, call)
    return output


def normalizer_member_transform(model: PythonObject, fields: PythonObject, mode: PythonObject, values: PythonObject,
    n: Int, d: Int, code: Int, entries: PythonObject, context: PythonObject) raises -> PythonObject:
    """The RUN of the door's transform (it has refused an unfitted estimator and another width in its words)."""
    var words: List[Float64] = [Float64(d)]
    var held = member_held_scalars(model, mode, context, words)
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
    var state = held.state
    var keeper = held.keeper
    var loose = False
    if not held.published:
        # A MISS: a serving admission on the door's entries, the width imported ONCE, then held.
        plan = _plan(model, fields, mode, entries, context, True)
        state = prep_stateless_state(fields, plan)
        if member_held_type_ready():
            keeper = _keep(model, mode, entries, context, plan, state, d)
        else:
            loose = True
    plan.params[1] = Float64(code)
    var output = PythonObject(None)
    try:
        var layout = prep_dst_arena(PREP_KIND_NORMALIZER, n, d, False, plan.route.flags)
        var call = member_call_of(plan, state)
        var dst = prep_stateless_dst(call, layout, n, d, context)
        prep_stateless_member_call(plan, call, MEMBER_OP_TRANSFORM, MemberMatrix(Int(py=classical_address(values)), n,
                                   d), MemberMatrix(), values, context)
        output = xprep_take(dst[0], layout.out, n, d, py_item(context, "output_context"))
        _ = dst
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    return output
