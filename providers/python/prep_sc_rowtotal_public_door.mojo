# SPDX-License-Identifier: Apache-2.0
"""TotalCountNormalizer's PUBLIC adapter (lane pyout-w6-L6c; docs/plans/PYTHON_OUT_OF_CORE.md): fit, fit_transform
and transform as UNPACK -> `member_call` -> PACK over the Prep member kind 14 (core/prep_member.mojo
`_fit_sc_rowtotal`, `_transform_sc_rowtotal`), the one implementation. The count-data door
(bindings/prep_scprep_native_door.mojo) keeps the public lifecycle, the parameter reads and refusals of its
`_rowtotal_fit` (target_sum, max_fraction), X's admission (`_SpX`: dense through `xprep_values`, or the caller's CSR
buffers with their structure check) and `columns` (`_column_indices`), and decides and computes nothing else.

  UNPACK  fit: the words the door read (target_sum or the median switch, the highly-expressed rule and
          max_fraction, the columns form: every column / the mask's d EXCL float32 words / k int32 indices, handed
          as `call.y`), the door's admitted X (dense record, or CSR indptr / indices / data and nnz as a four-word
          request block under MEMBER_X_CSR), the estimator's route on its FIRST fit only. transform: the door's
          `_rowtotal_transform` reads in its order: `excluded_` (the hold's key; on a miss the door's conversion and
          size refusal, `prep_sc_rowtotal_state`), then `target_sum_` (`_float`, per call, as the door).
  RUN     fit: the door's `rowtotal_fit_stage` program; fit_transform: its chained `rowtotal_fit_transform_stage`
          in the door's arena (`xprep_storage` of `prep_sc_rowtotal_fit_dst_words`); transform:
          `rowtotal_apply_stage` in the door's arena (`prep_sc_rowtotal_dst_words`). An output in the image's
          output region goes to the door's separate output store (`dst` without MEMBER_DST_ARENA: the member runs
          its own host arena, as the door ran its `xprep_storage(host)` beside the store). The GIL released.
  PACK    fit: target_sum_ (the median of the positive row totals when target_sum is None, refused in the door's
          words when every total is zero), excluded_ (a VIEW of the state's EXCL block), n_features_in_,
          numeric_mode_, in the door's order; the result as the door took it: dense `_take2` (a view of a large
          mapped arena, else one copy), CSR the stored values (`_take1`) with copies of X's structure in the
          caller's sparse class (`_csr_matrix`).

THE HOLD (the object form, w5-hold-key-RESULT.md "Recipe"): key = (data address, identity) of `excluded_` (the
published view: the owner's own block) and word n_features_in_ (the door's transform checked the width first); plan
key `entries` (the stateless image selection) and context `run`, both pinned by the owner. A MISS (no owner:
unpickle, clone, copy; an assigned `excluded_`) imports once and re-points `excluded_` at the new state's view;
without the owner type each call imports and frees (the loose rule).

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member's programs run X's words on the image.
"""
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_fields, py_setitem, py_item
from bindings.classical_arrays_door import classical_address, classical_typed, classical_wrap_array
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    member_held_object_keep, member_held_view_identify, member_held_object_view, member_held_key,
    member_held_route_plan,
)
from bindings.member_view_array_pack import member_view_array
from bindings.prep_stateless_route_unpack import stateless_caps
from bindings.x_prep_native_owner_door import xprep_storage, xprep_take
from bindings.x_prep_native_owner_run import xprep_r3
from bindings.prep_scprep_pack import _copy_i32, _csr_matrix
from bindings.prep_scprep_unpack import _float
from bindings.prep_scprep_run import SpInput
from providers.python.member_held_field_unpack import held_field_address
from providers.python.member_prep_route_unpack import prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_DST_ARENA, MEMBER_X_CSR,
    MEMBER_BLOCK_SCALARS, MEMBER_F32, MEMBER_I32,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import (
    PREP_KIND_SC_ROWTOTAL, PREP_SC_ROWTOTAL_PARAM_COUNT, PREP_SC_COLUMNS_ALL, PREP_SC_COLUMNS_MASK,
    PREP_BLOCK_CENTER, prep_sc_rowtotal_fit_dst_words, prep_sc_rowtotal_dst_words, prep_sc_pointwise_in_region,
)
from providers.python.member_prep_route_unpack import prep_route_admit, prep_sc_rowtotal_state
from providers.python.prep_binarizer_public_door import (
    prep_record_x, prep_member_call_pinned, prep_csr_member_call_pinned,
)


def _words(median: Bool, target: Float64, rule: Bool, frac: Float64, form: Int) -> List[Float64]:
    # The kind's eight words: [kind, median switch, target_sum (0 with the median, as the door's program took it),
    # the highly-expressed rule, max_fraction, the columns form, the work region word, 0].
    var words = List[Float64](length=PREP_SC_ROWTOTAL_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_SC_ROWTOTAL)
    words[1] = 1.0 if median else 0.0
    words[2] = target
    words[3] = 1.0 if rule else 0.0
    words[4] = frac
    words[5] = Float64(form)
    words[6] = 1.0 if xprep_r3("work") else 0.0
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
    owner.plan.kind = PREP_KIND_SC_ROWTOTAL
    prep_route_admit(model, entries, run, owner, stateless_caps(model, entries), False)
    owner.plan.params = words^
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _pack_views(model: PythonObject, fields: PythonObject, run: PythonObject, plan: MemberPlan, state: Int,
    entries: PythonObject, fit: Bool, mode: PythonObject) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner and point `excluded_` at a view of its EXCL block;
    `fit`: target_sum_, excluded_, n_features_in_, numeric_mode_ in the door's order. Returns the owner, which frees
    the state from here."""
    var call = MemberCall(plan.route, state)
    var d = 0
    var target = 0.0
    var excl_at = 0
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.flags = 0
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        d = Int(scalars[0])
        target = scalars[1]
        call.block = PREP_BLOCK_CENTER
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        excl_at = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    var words: List[Float64] = [Float64(d)]
    var owner = member_held_object_keep(model, entries, run, entries, plan, state, words^)
    var excl = member_view_array(owner, excl_at, d, 0, "<f4", py_item(run, "output_context"))
    var keys = List[Int](capacity=2)
    member_held_key(keys, excl, excl_at)
    member_held_view_identify(owner, keys, List[Int]())
    if fit:
        py_setitem(fields, "target_sum_", target)
    py_setitem(fields, "excluded_", excl)
    if fit:
        py_setitem(fields, "n_features_in_", d)
        py_setitem(fields, "numeric_mode_", mode)
    return owner


def _sp_input(csr: Bool, n: Int, d: Int, nnz: Int) -> SpInput:
    # X as the member's `_ScX` records it: dense owner 0, or the CSR request block's buffers as owners 1..3.
    if csr:
        return SpInput(n, d, True, -1, 1, 2, 3, nnz)
    return SpInput(n, d, False, 0, -1, -1, -1, 0)


def _empty(csr: Bool, n: Int, d: Int, indptr: PythonObject, indices: PythonObject, cls: PythonObject,
    run: PythonObject) raises -> PythonObject:
    # The door's PACK of no output words: an empty dense block (`_take2`), or a CSR whose data is empty.
    var out = run["output_context"]
    if csr:
        return _csr_matrix(cls, classical_typed(Python.tuple(0), "<f4", out), _copy_i32(indices, 0, run),
                           _copy_i32(indptr, n + 1, run), n, d)
    return classical_wrap_array(py_call(run["array_type"], "f"), Python.tuple(n, d), "<f4", "C", out)


def _run(plan: MemberPlan, mut call: MemberCall, operation: Int, csr: Bool, n: Int, d: Int, nnz: Int,
    values: PythonObject, indptr: PythonObject, indices: PythonObject, data: PythonObject, run: PythonObject) raises:
    # RUN one member operation over the door's admitted X (the CSR buffers as the request block, read in place:
    # owners 1..3, kept resident in a scope with their pins: `prep_csr_member_call`, lane pyout-w6-L6d).
    _run_y(plan, call, operation, csr, n, d, nnz, values, indptr, indices, data, PythonObject(None), run)


def _run_y(plan: MemberPlan, mut call: MemberCall, operation: Int, csr: Bool, n: Int, d: Int, nnz: Int,
    values: PythonObject, indptr: PythonObject, indices: PythonObject, data: PythonObject, y_object: PythonObject,
    run: PythonObject) raises:
    # `_run` with `call.y`'s object (None: none) offered as its pin inside a scope: the fit's columns (here) or batch
    # codes (HighlyVariableGenes), which the door's fit owned in its program and its run kept resident (audit lane
    # L6f, orchestrator item 2a).
    if csr:
        prep_csr_member_call_pinned(plan, call, operation, n, d, nnz, indptr, indices, data, y_object, run)
    else:
        var x = prep_record_x(values)
        prep_member_call_pinned(plan, call, operation, x.x, x.row_index, x.record[1], y_object, PythonObject(None), run)
        _ = x^


def _result(csr: Bool, n: Int, d: Int, nnz: Int, storage: PythonObject, at: Int, indptr: PythonObject,
    indices: PythonObject, cls: PythonObject, run: PythonObject) raises -> PythonObject:
    # The door's `_dense_or_csr`: dense `_take2` at `at`, or CSR the stored values `_take1` with X's structure copied.
    var out = run["output_context"]
    if csr:
        var stored = xprep_take(storage, at, nnz, 0, out)
        return _csr_matrix(cls, stored, _copy_i32(indices, nnz, run), _copy_i32(indptr, n + 1, run), n, d)
    return xprep_take(storage, at, n, d, out)


def sc_rowtotal_public_fit(model: PythonObject, median: Bool, target: Float64, rule: Bool, frac: Float64,
    columns: PythonObject, n_columns: Int, csr: Bool, n: Int, d: Int, nnz: Int, values: PythonObject,
    indptr: PythonObject, indices: PythonObject, data: PythonObject, cls: PythonObject, entries: PythonObject,
    chain: Bool, mode: PythonObject, run: PythonObject) raises -> PythonObject:
    """fit (`chain` False: returns None) or fit_transform (returns the normalized training rows) of the public
    TotalCountNormalizer `model`, after the door's parameter refusals (`median`, `target` 0 with the median, `rule`,
    `frac`), X's admission (dense record `values`, or CSR `indptr` / `indices` / `data` of `nnz` stored values in the
    sparse class `cls`, on the stateless selection `entries`) and `columns` (None, the door's `_column_indices` Array:
    `n_columns` -1 the mask's d EXCL words, else that many int32 indices)."""
    var fields = py_fields(model)
    var form = PREP_SC_COLUMNS_ALL if columns is None else (PREP_SC_COLUMNS_MASK if n_columns < 0 else n_columns)
    var plan = _plan(model, entries, run, _words(median, target, rule, frac, form), False)
    var call = member_new(plan)
    var storage = PythonObject(None)
    var region = False
    var count = nnz if csr else n * d
    try:
        if columns is not None:
            var words = d if n_columns < 0 else n_columns
            call.y = MemberMatrix(Int(py=classical_address(columns)), max(words, 1), 1,
                                  MEMBER_F32 if n_columns < 0 else MEMBER_I32)
        if chain:
            call.fit_output = MEMBER_OP_TRANSFORM
            region = prep_sc_pointwise_in_region(n, d, csr, nnz, plan.route.flags)
            if region:
                # The door's separate output store of the image's output region; the member's own host arena.
                storage = xprep_storage(count, run)
                call.dst = MemberMatrix(Int(py=storage[1]), 1, count)
            else:
                var column_owner = -1 if columns is None else (4 if csr else 1)
                var arena_words = max(prep_sc_rowtotal_fit_dst_words(_sp_input(csr, n, d, nnz), column_owner, n_columns
                                      if columns is not None else 0, rule, frac, median, target,
                                      plan.params[6] != 0.0, plan.route.flags), 1)
                storage = xprep_storage(arena_words, run)
                call.dst = MemberMatrix(Int(py=storage[1]), 1, arena_words)
                call.flags |= MEMBER_DST_ARENA
        # RUN: the fit program (the transform's stages chained after it for fit_transform); the median refusal.
        # `columns` offered as `call.y`'s pin: the door's `_rowtotal_fit` owned it (`p.own(idx, ...)`, f2ed0dbf1e
        # prep_scprep_native_door.mojo:364) and its run kept it resident in a scope.
        _run_y(plan, call, MEMBER_OP_FIT, csr, n, d, nnz, values, indptr, indices, data, columns, run)
    except error:
        member_free(plan, call)
        raise error^
    _ = columns  # the columns' words live past the RUN
    # PACK, in the door's order: the fitted attributes, then the chained result.
    if member_held_type_ready():
        _ = _pack_views(model, fields, run, plan, call.state, entries, True, mode)
    else:
        try:
            var probe = MemberCall(plan.route, call.state)
            probe.block = MEMBER_BLOCK_SCALARS
            _ = member_call(plan.member, MEMBER_OP_EXPORT, probe)
            var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=probe.dst.data)
            py_setitem(fields, "target_sum_", scalars[1])
            probe.block = PREP_BLOCK_CENTER
            _ = member_call(plan.member, MEMBER_OP_EXPORT, probe)
            # The loose rule: a copy of the EXCL words (the door's `_take1` copied them too below 2^20 words).
            var excl = classical_typed(Python.tuple(d), "<f4", run["output_context"])
            if d > 0:
                var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(excl)))
                var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=probe.dst.data)
                for j in range(d):  # driver-loop: the loose rule's fitted words (feature count)
                    dst[j] = src[j]
            py_setitem(fields, "excluded_", excl)
            py_setitem(fields, "n_features_in_", d)
            py_setitem(fields, "numeric_mode_", mode)
        finally:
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


def sc_rowtotal_public_transform(model: PythonObject, csr: Bool, n: Int, d: Int, nnz: Int, values: PythonObject,
    indptr: PythonObject, indices: PythonObject, data: PythonObject, cls: PythonObject, entries: PythonObject,
    b: PythonObject, run: PythonObject) raises -> PythonObject:
    """transform of the public TotalCountNormalizer `model` over the door's admitted X (the door checked fitted and
    width), with the door's `_rowtotal_transform` reads in its order: `excluded_`, then `target_sum_`."""
    var fields = py_fields(model)
    var excl = fields["excluded_"]
    var keys = List[Int](capacity=2)
    member_held_key(keys, excl, held_field_address(excl))
    var words: List[Float64] = [Float64(d)]
    var held = member_held_object_view(model, entries, run, keys, words)
    _ = excl
    if held.published and d == 0:
        # The door's `prep_fitted_vector(excluded_)` of a fitted width of 0 (6c18b85d76
        # bindings/prep_scprep_native_door.mojo `_rowtotal_transform` :388) took `_input`'s admission, which refused
        # an empty vector in these words (bindings/scaler_native_door.mojo `_input`); a miss refuses there too
        # (`prep_sc_rowtotal_state`). Lane pyout-w6-L6e audit, class B: the hit served it.
        raise Error("Scaler requires a nonempty two-dimensional input")
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
    var state = held.state
    var keeper = held.keeper
    var loose = False
    if not held.published:
        # A MISS: the route admitted once, `excluded_` converted and checked (the door's words) and imported ONCE,
        # then held and re-pointed at the new state's view.
        plan = _plan(model, entries, run, _words(False, 0.0, False, 0.0, PREP_SC_COLUMNS_ALL), True)
        state = prep_sc_rowtotal_state(fields, plan, d, run)
        if member_held_type_ready():
            keeper = _pack_views(model, fields, run, plan, state, entries, False, PythonObject(None))
        else:
            loose = True
    var output = PythonObject(None)
    try:
        # The door's per-call read of target_sum_ (after the excluded_ check), handed in the kind's words [2].
        plan.params = _words(False, _float(fields["target_sum_"], "target_sum_", b), False, 0.0,
                             PREP_SC_COLUMNS_ALL)
        var count = nnz if csr else n * d
        if count == 0:
            output = _empty(csr, n, d, indptr, indices, cls, run)
        else:
            var call = member_call_of(plan, state)
            var storage = PythonObject(None)
            var region = prep_sc_pointwise_in_region(n, d, csr, nnz, plan.route.flags)
            if region:
                # The door's separate output store of the image's output region; the member's own host arena.
                storage = xprep_storage(count, run)
                call.dst = MemberMatrix(Int(py=storage[1]), 1, count)
            else:
                var arena_words = max(prep_sc_rowtotal_dst_words(n, d, csr, nnz, plan.params[6] != 0.0,
                                                                 plan.route.flags), 1)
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
