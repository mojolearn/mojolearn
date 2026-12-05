# SPDX-License-Identifier: Apache-2.0
"""ClippedStandardScaler's PUBLIC adapter (lane pyout-w6-L6c; docs/plans/PYTHON_OUT_OF_CORE.md): fit, fit_transform
and transform as UNPACK -> `member_call` -> PACK over the Prep member kind 15 (core/prep_member.mojo `_fit_sc_scale`,
`_transform_sc_scale`), the one implementation. The count-data door (bindings/prep_scprep_native_door.mojo) keeps
the public lifecycle, the option reads and refusals (`_scale_options`, per call as before), X's admission (`_SpX`),
the fewer-than-two-rows refusal and the sparse-with-zero_center refusal, and decides and computes nothing else.

  UNPACK  the option words the door read for this call (zero_center, max_value or none), the door's admitted X
          (dense record, or CSR indptr / indices / data and nnz as a four-word request block under MEMBER_X_CSR),
          the estimator's route on its FIRST fit only; transform: mean_ and scale_ (the hold's keys; on a miss the
          door's `prep_fitted_vector` reads, `prep_sc_scale_state`).
  RUN     fit: the door's one program (column moments, `std_scale`); fit_transform: with `scale_apply_at` chained,
          in the door's arena (`prep_sc_scale_fit_dst_words`); transform: `scale_apply_stage` in the door's arena
          (`prep_sc_scale_dst_words`). An output in the image's output region goes to the door's separate output
          store (`dst` without MEMBER_DST_ARENA). The GIL released.
  PACK    fit: mean_, var_, scale_ and std_ (ONE object, as the door published it), n_samples_seen_,
          n_features_in_, numeric_mode_, in the door's order (the arrays VIEWS of the state's blocks); the result as
          the door took it: dense `_take2`, CSR the stored values with copies of X's structure.

THE HOLD (the object form): key = (data address, identity) of mean_ and scale_ (the published views: the owner's
own blocks) and word n_features_in_; plan key `entries` and context `run`, both pinned by the owner. A MISS (no
owner: unpickle, clone, copy; an assigned mean_ or scale_) imports once and re-points mean_ / scale_ (and var_ when
it was taken) at the new state's views; without the owner type each call imports and frees (the loose rule).

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member's programs run X's words on the image.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_fields, py_setitem, py_item
from bindings.classical_arrays_door import classical_address, classical_typed
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    member_held_object_keep, member_held_view_identify, member_held_object_view, member_held_key,
    member_held_route_plan,
)
from bindings.member_view_array_pack import member_view_array
from bindings.prep_stateless_route_unpack import stateless_caps
from bindings.x_prep_native_owner_door import xprep_storage
from bindings.x_prep_native_owner_run import xprep_r3
from providers.python.member_held_field_unpack import held_field_address
from core.hostptr import f32_ptr
from providers.python.member_prep_route_unpack import prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_DST_ARENA,
    MEMBER_BLOCK_SCALARS,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import (
    PREP_KIND_SC_SCALE, PREP_SC_SCALE_PARAM_COUNT, PREP_BLOCK_CENTER, PREP_BLOCK_SCALE, PREP_BLOCK_EXTRA,
    prep_sc_scale_fit_dst_words, prep_sc_scale_dst_words, prep_sc_pointwise_in_region,
)
from providers.python.member_prep_route_unpack import prep_route_admit, prep_sc_scale_state
from providers.python.prep_sc_rowtotal_public_door import _sp_input, _empty, _run, _result


def _words(zero_center: Bool, clip: Bool, max_value: Float64) -> List[Float64]:
    # The kind's five words: [kind, zero_center, clip (max_value given), max_value, the work region word].
    var words = List[Float64](length=PREP_SC_SCALE_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_SC_SCALE)
    words[1] = 1.0 if zero_center else 0.0
    words[2] = 1.0 if clip else 0.0
    words[3] = max_value
    words[4] = 1.0 if xprep_r3("work") else 0.0
    return words^


def _plan(model: PythonObject, entries: PythonObject, run: PythonObject, var words: List[Float64],
    serving: Bool) raises -> MemberPlan:
    """The plan of this estimator's route with `words`: the held state's resolved member and route when it was
    made on this selection and context, else the count-data door's route resolved once here."""
    var prior = member_held_route_plan(model, entries, run)
    if prior.published:
        var plan = MemberPlan()
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        plan.params = words^
        return plan^
    var owner = MemberOwner()
    owner.serving = serving
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = PREP_KIND_SC_SCALE
    prep_route_admit(model, entries, run, owner, stateless_caps(model, entries), False)
    owner.plan.params = words^
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _copy_words(address: Int, count: Int, run: PythonObject) raises -> PythonObject:
    # The loose rule's PACK of fitted words (the door's `_take1` copied them too below 2^20 words).
    var out = classical_typed(Python.tuple(count), "<f4", run["output_context"])
    if count > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(out))), src=f32_ptr(address), count=count)
    _ = out  # keep the Python object alive through the copy above
    return out


def _pack(model: PythonObject, fields: PythonObject, run: PythonObject, plan: MemberPlan, state: Int,
    entries: PythonObject, fit: Bool, mode: PythonObject, var_kept: Bool) raises -> PythonObject:
    """PACK: hand `state` to the estimator's held owner and point mean_ / scale_ (and var_; std_ the same object as
    scale_ at a fit) at views of its blocks; `fit`: the door's attribute order. A miss (`fit` False) re-points
    mean_, scale_ and, when the import took it (`var_kept`), var_. Without the owner type (loose) the blocks are
    copied and the caller frees `state`; returns the owner or None."""
    var call = MemberCall(plan.route, state)
    var out = PythonObject(None)
    var d = 0
    var seen = 0
    var mean_at = 0
    var scale_at = 0
    var var_at = 0
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.flags = 0
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        d = Int(scalars[0])
        seen = Int(scalars[1])
        call.block = PREP_BLOCK_CENTER
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        mean_at = call.dst.data
        call.block = PREP_BLOCK_SCALE
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        scale_at = call.dst.data
        call.block = PREP_BLOCK_EXTRA
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var_at = call.dst.data
        out = py_item(run, "output_context")  # before the keep (THE SAFETY RULES 4, wave 7 round 3, R3-PREP)
    except error:
        member_free(plan, call)
        raise error^
    var owner = PythonObject(None)
    var mean = PythonObject(None)
    var spread = PythonObject(None)
    var scale = PythonObject(None)
    if member_held_type_ready():
        var words: List[Float64] = [Float64(d)]
        owner = member_held_object_keep(model, entries, run, entries, plan, state, words^)
        mean = member_view_array(owner, mean_at, d, 0, "<f4", out)
        scale = member_view_array(owner, scale_at, d, 0, "<f4", out)
        if fit or var_kept:
            spread = member_view_array(owner, var_at, d, 0, "<f4", out)
        var keys = List[Int](capacity=4)
        member_held_key(keys, mean, mean_at)
        member_held_key(keys, scale, scale_at)
        member_held_view_identify(owner, keys, List[Int]())
    else:
        mean = _copy_words(mean_at, d, run)
        scale = _copy_words(scale_at, d, run)
        if fit or var_kept:
            spread = _copy_words(var_at, d, run)
    py_setitem(fields, "mean_", mean)
    if fit or var_kept:
        py_setitem(fields, "var_", spread)
    py_setitem(fields, "scale_", scale)
    if fit:
        # Scanpy's var['std']: the same object as scale_ (the door published one array for both)
        py_setitem(fields, "std_", scale)
        py_setitem(fields, "n_samples_seen_", seen)
        py_setitem(fields, "n_features_in_", d)
        py_setitem(fields, "numeric_mode_", mode)
    return owner


def sc_scale_public_fit(model: PythonObject, zero_center: Bool, clip: Bool, max_value: Float64, csr: Bool, n: Int,
    d: Int, nnz: Int, values: PythonObject, indptr: PythonObject, indices: PythonObject, data: PythonObject,
    cls: PythonObject, entries: PythonObject, chain: Bool, mode: PythonObject, run: PythonObject) raises -> PythonObject:
    """fit (`chain` False: returns None) or fit_transform (returns the scaled training rows) of the public
    ClippedStandardScaler `model`, after the door's option reads and refusals and X's admission."""
    var fields = py_fields(model)
    var plan = _plan(model, entries, run, _words(zero_center, clip, max_value), False)
    var call = member_new(plan)
    var storage = PythonObject(None)
    var region = False
    var count = nnz if csr else n * d
    try:
        if chain:
            call.fit_output = MEMBER_OP_TRANSFORM
            region = prep_sc_pointwise_in_region(n, d, csr, nnz, plan.route.flags)
            if region:
                # The door's separate output store of the image's output region; the member's own host arena.
                storage = xprep_storage(count, run)
                call.dst = MemberMatrix(Int(py=storage[1]), 1, count)
            else:
                var arena_words = max(prep_sc_scale_fit_dst_words(_sp_input(csr, n, d, nnz), zero_center, clip,
                                                                  max_value, plan.params[4] != 0.0,
                                                                  plan.route.flags), 1)
                storage = xprep_storage(arena_words, run)
                call.dst = MemberMatrix(Int(py=storage[1]), 1, arena_words)
                call.flags |= MEMBER_DST_ARENA
        _run(plan, call, MEMBER_OP_FIT, csr, n, d, nnz, values, indptr, indices, data, run)
    except error:
        member_free(plan, call)
        raise error^
    var owner = PythonObject(None)
    try:
        owner = _pack(model, fields, run, plan, call.state, entries, True, mode, True)
    except error:
        # The copying PACK (no owner type) raised: the state is this fit's to free (THE SAFETY RULES 4, wave 7
        # round 3, R3-PREP; a raise before the keep was freed in `_pack`, after it the owner frees).
        if not member_held_type_ready():
            member_free(plan, call)
        raise error^
    if owner is None:
        member_free(plan, call)
    var result = PythonObject(None)
    if chain:
        if count == 0:
            result = _empty(csr, n, d, indptr, indices, cls, run)
        else:
            result = _result(csr, n, d, nnz, storage[0], 0 if region else Int(call.value), indptr, indices, cls, run)
    _ = storage
    _ = entries
    return result


def sc_scale_public_transform(model: PythonObject, zero_center: Bool, clip: Bool, max_value: Float64, csr: Bool,
    n: Int, d: Int, nnz: Int, values: PythonObject, indptr: PythonObject, indices: PythonObject, data: PythonObject,
    cls: PythonObject, entries: PythonObject, run: PythonObject) raises -> PythonObject:
    """transform of the public ClippedStandardScaler `model` over the door's admitted X (the door checked fitted and
    width and read the options), with the door's `_scale_transform` reads: mean_, then scale_."""
    var fields = py_fields(model)
    var mean = fields["mean_"]
    var scale = fields["scale_"]
    var keys = List[Int](capacity=4)
    member_held_key(keys, mean, held_field_address(mean))
    member_held_key(keys, scale, held_field_address(scale))
    var words: List[Float64] = [Float64(d)]
    var held = member_held_object_view(model, entries, run, keys, words)
    _ = mean
    _ = scale
    if held.published and d == 0:
        # The door's `prep_fitted_vector(mean_)` of a fitted width of 0 (6c18b85d76
        # bindings/prep_scprep_native_door.mojo `_scale_transform` :529) took `_input`'s admission, which refused an
        # empty vector in these words; a miss refuses there too (`prep_sc_scale_state`). Lane pyout-w6-L6e audit,
        # class B: the hit served it.
        raise Error("Scaler requires a nonempty two-dimensional input")
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
    var state = held.state
    var keeper = held.keeper
    var loose = False
    if not held.published:
        # A MISS: the route admitted once, mean_ / scale_ read as the door read them and imported ONCE, then held
        # and re-pointed at the new state's views.
        plan = _plan(model, entries, run, _words(zero_center, clip, max_value), True)
        var var_kept = False
        state = prep_sc_scale_state(fields, plan, d, run, var_kept)
        if member_held_type_ready():
            keeper = _pack(model, fields, run, plan, state, entries, False, PythonObject(None), var_kept)
        else:
            loose = True
    var output = PythonObject(None)
    try:
        # The door's per-call option words.
        plan.params = _words(zero_center, clip, max_value)
        var count = nnz if csr else n * d
        if count == 0:
            output = _empty(csr, n, d, indptr, indices, cls, run)
        else:
            var call = member_call_of(plan, state)
            var storage = PythonObject(None)
            var region = prep_sc_pointwise_in_region(n, d, csr, nnz, plan.route.flags)
            if region:
                storage = xprep_storage(count, run)
                call.dst = MemberMatrix(Int(py=storage[1]), 1, count)
            else:
                var arena_words = max(prep_sc_scale_dst_words(n, d, csr, nnz, clip, plan.route.flags), 1)
                storage = xprep_storage(arena_words, run)
                call.dst = MemberMatrix(Int(py=storage[1]), 1, arena_words)
                call.flags |= MEMBER_DST_ARENA
            _run(plan, call, MEMBER_OP_TRANSFORM, csr, n, d, nnz, values, indptr, indices, data, run)
            output = _result(csr, n, d, nnz, storage[0], 0 if region else Int(call.value), indptr, indices, cls, run)
            _ = storage
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    _ = entries
    return output
