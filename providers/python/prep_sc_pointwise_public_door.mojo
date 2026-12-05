# SPDX-License-Identifier: Apache-2.0
"""Log1pTransformer's and ArcsinhTransformer's PUBLIC adapter (lane pyout-w5-L6, wave 5b;
docs/plans/PYTHON_OUT_OF_CORE.md): fit, transform (and ArcsinhTransformer's inverse_transform) as UNPACK ->
`member_call` -> PACK over the Prep member kind 13 (core/prep_member.mojo `_fit_sc_pointwise`,
`_apply_sc_pointwise`), the one implementation. The count-data door (bindings/prep_scprep_native_door.mojo) keeps the
public lifecycle, X's admission (`_SpX`: dense through `xprep_values`, or the caller's CSR buffers with their
structure check) and the parameter reads and refusals (`_log_base`, `_asinh_cofactor`, per call as before), and
decides and computes nothing else.

  UNPACK  the door's admitted X (dense record, or CSR indptr / indices / data and nnz as a four-word request block
          under MEMBER_X_CSR), the parameter words the door read for this call (the member reads them per call, as
          the door's stage did), the estimator's route on its FIRST fit only.
  RUN     FIT records the width (the door's fit ran no program); TRANSFORM / INVERSE_TRANSFORM is the door's one
          stage (`log1p_stage` / `asinh_stage`) in the door's arena (`xprep_storage` of
          `prep_sc_pointwise_dst_words`), the GIL released (kind 13 is MEMBER_GIL_DOOR).
  PACK    the output as the door took it: dense `_take2` (a view of a large mapped arena, else one copy), CSR the
          stored values (`_take1`) with copies of X's structure in the caller's sparse class (`_csr_matrix`).

THE HOLD: no fitted array (the no-array form, bindings/member_held_view_door.mojo `member_held_scalars`): word
n_features_in_ (the door's transform checked it first); key = the per-model record + `entries` (the image selection,
pinned) + `run` (the route context, pinned). A MISS (no owner: unpickle, clone, copy; another width) imports the width
once (`prep_stateless_state`) and holds it; without the owner type each call imports and frees (the loose rule).

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member's program runs X's words on the image.
"""
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_fields
from bindings.classical_arrays_door import classical_address, classical_typed, classical_wrap_array
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import member_held_scalars_keep, member_held_scalars, member_held_route_plan
from bindings.prep_stateless_route_unpack import stateless_caps
from bindings.x_prep_native_owner_door import xprep_storage, xprep_take
from bindings.x_prep_native_owner_run import xprep_r3
from bindings.prep_scprep_pack import _copy_i32, _csr_matrix
from providers.python.member_prep_route_unpack import prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_DST_ARENA,
    MEMBER_X_CSR,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import (
    PREP_KIND_SC_POINTWISE, PREP_SC_POINTWISE_PARAM_COUNT, PREP_SC_ASINH, prep_sc_pointwise_dst_words,
    prep_sc_pointwise_in_region,
)
from providers.python.member_prep_route_unpack import prep_route_admit, prep_stateless_state
from providers.python.prep_binarizer_public_door import prep_record_x, prep_stateless_member_call, prep_csr_member_call


def _words(op: Int, has_base: Bool, value: Float64) raises -> List[Float64]:
    # The kind's five words: the operation, log1p's base switch, the base or the cofactor, the work region word.
    var words = List[Float64](length=PREP_SC_POINTWISE_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_SC_POINTWISE)
    words[1] = Float64(op)
    words[2] = 1.0 if has_base else 0.0
    words[3] = value
    words[4] = 1.0 if xprep_r3("work") else 0.0
    return words^


def _plan(model: PythonObject, entries: PythonObject, run: PythonObject, var words: List[Float64],
    serving: Bool) raises -> MemberPlan:
    """The plan of this estimator's route with `words`: the held state's resolved member and route when it was
    made on this selection and context, else the count-data door's route (the stateless image and its transport
    capabilities, as its `EncProg.run` read them) resolved once here."""
    var prior = member_held_route_plan(model, entries, run)
    if prior.published:
        var plan = MemberPlan()
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        plan.params = words^
        return plan^
    var owner = MemberOwner()
    owner.serving = serving
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = PREP_KIND_SC_POINTWISE
    prep_route_admit(model, entries, run, owner, stateless_caps(model, entries), False)
    owner.plan.params = words^
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def sc_pointwise_public_fit(model: PythonObject, op: Int, has_base: Bool, value: Float64, d: Int,
    entries: PythonObject, run: PythonObject) raises:
    """fit of the public Log1pTransformer (`op` PREP_SC_LOG1P) or ArcsinhTransformer (PREP_SC_ASINH) `model`,
    after the door's parameter check and X's admission (`d` its width, on the stateless selection `entries`): the
    member records the width; the state is held (the door writes n_features_in_ / numeric_mode_ after)."""
    var plan = _plan(model, entries, run, _words(op, has_base, value), False)
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(0, 0, d)
        _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    if member_held_type_ready():
        var words: List[Float64] = [Float64(d)]
        _ = member_held_scalars_keep(model, entries, run, entries, plan, call.state, words^)
    else:
        member_free(plan, call)


def sc_pointwise_public_apply(model: PythonObject, op: Int, has_base: Bool, value: Float64, csr: Bool, n: Int,
    d: Int, nnz: Int, values: PythonObject, indptr: PythonObject, indices: PythonObject, data: PythonObject,
    cls: PythonObject, entries: PythonObject, inverse: Bool, run: PythonObject) raises -> PythonObject:
    """transform (`inverse` False) or ArcsinhTransformer's inverse_transform of the door's admitted X (dense
    record `values`, or CSR `indptr` / `indices` / `data` of `nnz` stored values in the sparse class `cls`), with
    the parameter words the door read for this call (`has_base`, `value`); the door checked fitted and width."""
    var fields = py_fields(model)
    var words: List[Float64] = [Float64(d)]
    var held = member_held_scalars(model, entries, run, words)
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
    var state = held.state
    var keeper = held.keeper
    var loose = False
    if not held.published:
        # A MISS: the route admitted once, the width imported ONCE, then held.
        plan = _plan(model, entries, run, _words(op, has_base, value), True)
        state = prep_stateless_state(fields, plan)
        if member_held_type_ready():
            var hold_words: List[Float64] = [Float64(d)]
            keeper = member_held_scalars_keep(model, entries, run, entries, plan, state, hold_words^)
        else:
            loose = True
    var out = PythonObject(None)
    var output = PythonObject(None)
    try:
        # Inside the try (wave 7 round 3, R3-PREP; THE SAFETY RULES 4): a raise frees a loose state.
        # The door's per-call parameter words (the member reads them in place of its own).
        plan.params = _words(op, has_base, value)
        out = run["output_context"]
        var count = nnz if csr else n * d
        if count == 0:
            # The door's PACK of no words: an empty dense block, or a CSR whose data is empty.
            if csr:
                output = _csr_matrix(cls, classical_typed(Python.tuple(0), "<f4", out), _copy_i32(indices, nnz, run),
                                     _copy_i32(indptr, n + 1, run), n, d)
            else:
                output = classical_wrap_array(py_call(run["array_type"], "f"), Python.tuple(n, d), "<f4", "C", out)
        else:
            var call = member_call_of(plan, state)
            var storage = PythonObject(None)
            var region = prep_sc_pointwise_in_region(n, d, csr, nnz, plan.route.flags)
            if region:
                # The door's separate output store of the image's output region (audit A6): the member runs its
                # own host arena and writes the output there; taken at word 0, as the door's store.
                storage = xprep_storage(count, run)
                call.dst = MemberMatrix(Int(py=storage[1]), 1, count)
            else:
                var arena_words = max(prep_sc_pointwise_dst_words(n, d, csr, nnz, op, has_base, plan.route.flags), 1)
                storage = xprep_storage(arena_words, run)
                call.dst = MemberMatrix(Int(py=storage[1]), 1, arena_words)
                call.flags |= MEMBER_DST_ARENA
            var operation = MEMBER_OP_INVERSE_TRANSFORM if inverse else MEMBER_OP_TRANSFORM
            if csr:
                # X's CSR buffers as the request block (the member reads them in place, owners 1..3; kept resident
                # in a scope with their pins: `prep_csr_member_call`, lane pyout-w6-L6d).
                prep_csr_member_call(plan, call, operation, n, d, nnz, indptr, indices, data, run)
                var stored = xprep_take(storage[0], 0 if region else Int(call.value), nnz, 0, out)
                output = _csr_matrix(cls, stored, _copy_i32(indices, nnz, run), _copy_i32(indptr, n + 1, run), n, d)
            else:
                var x = prep_record_x(values)
                prep_stateless_member_call(plan, call, operation, x.x, x.row_index, x.record[1], run)
                output = xprep_take(storage[0], 0 if region else Int(call.value), n, d, out)
                _ = x^
            _ = storage
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    _ = entries
    return output
