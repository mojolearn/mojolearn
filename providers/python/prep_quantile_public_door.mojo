# SPDX-License-Identifier: Apache-2.0
"""QuantileTransformer's PUBLIC adapter (lane pyout-w4g-L6, docs/plans/PYTHON_OUT_OF_CORE.md wave 4): fit,
fit_transform, transform and inverse_transform as UNPACK -> `member_call` -> PACK over the Prep member kind 5
(core/prep_member.mojo), the one implementation, on THE VIEW HOLD (bindings/member_held_view_door.mojo; recipe: the
lane typed-core-L1 RESULT "Lifetime scheme v2"). The estimator's door (bindings/prep_stateless_native_door.mojo
`_stateless_kinds`) keeps the public lifecycle around these and decides and computes nothing of its own.

  UNPACK  the image selection of the door (`stateless_entries` on the process's default mode at fit, on
          `numeric_mode_` at transform), X through the door's admission (`xprep_values`), the door's `_quantile_fit`
          checks in its order (`prep_quantile_words`: output_distribution, subsample, random_state only when the fit
          subsamples, n_quantiles), its transform refusals in its words (not fitted, X's width, the fitted vectors
          against n_quantiles_), output_distribution per transform (`call.params` [1]); the route admission on the
          estimator's FIRST fit only: a refit reuses the held plan (`member_held_route_plan`).
  RUN     one member operation, the GIL released (kind 5 is MEMBER_GIL_DOOR: the door released it around its
          transport): FIT into a NEW state (the door's subsample, grid, sort and quantile program), then for
          fit_transform the TRANSFORM on that state (the door's fit_transform was its `_quantile_fit` then its
          `_quantile_apply`); TRANSFORM / INVERSE_TRANSFORM on the held state. The output's arena is the door's
          (`xprep_storage` of its layout, `prep_quantile_dst_arena`), handed as `dst` under MEMBER_DST_ARENA: the
          member runs in it and copies nothing; a large output goes to the door's output store through the image's
          output region.
  PACK    the door's `_quantile_fit` attributes in its order: `_q`, `quantiles_` (n_quantiles_ x features),
          `references_` (VIEWS of the state's blocks QUANTILES / EXTRA / REFERENCES), `n_quantiles_`, `numeric_mode_`,
          `n_features_in_`; the output as the door took it (`xprep_take` at the layout's output word).

THE BLOCK LIST of QuantileTransformer: `_q` -> QUANTILES (float32 features x n_quantiles_), `references_` ->
REFERENCES (n_quantiles_), `quantiles_` -> EXTRA (n_quantiles_ x features, not read by any operation: the door's
transform never read it), SCALARS [n_features_in_, n_quantiles_] (words, compared: the door's transform read them per
call). A MISS (no owner: unpickle, clone, copy; a replaced `_q` or `references_`, a changed width or n_quantiles_)
imports the fields once (`prep_quantile_power_state`), holds them and re-points `_q` / `references_` to the new views.
Without the owner type loaded (`member_held_type_ready` False) the fit's blocks are copied out and each transform
imports once and frees (the meta callers' loose rule).

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member's program runs X's words on the image.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_balanced import py_item, py_call, py_type, py_setitem, py_contains, py_fields
from bindings.py_scalars import builtin_types
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    member_held_object_keep, member_held_view_identify, member_held_object_view, member_held_key,
    member_held_route_plan,
)
from bindings.member_view_array_pack import member_view_array
from bindings.prep_stateless_route_unpack import stateless_entries, stateless_caps
from bindings.x_prep_native_owner_door import xprep_take
from bindings.classical_arrays_door import classical_address, classical_typed
from bindings.p3_prep_fitted_unpack import prep_fitted_vector
from providers.python.member_held_field_unpack import held_field_address, HELD_FIELD_MISS
from core.hostptr import f32_ptr
from providers.python.member_prep_route_unpack import prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, member_call, member_call_of, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import (
    PREP_KIND_QUANTILE, PREP_QUANTILE_PARAM_COUNT, PREP_BLOCK_QUANTILES, PREP_BLOCK_REFERENCES, PREP_BLOCK_EXTRA,
    prep_quantile_dst_arena,
)
from providers.python.member_prep_route_unpack import prep_route_admit, prep_quantile_words, prep_quantile_power_state
from providers.python.prep_binarizer_public_door import (
    _BinarizerX, _binarizer_x, prep_stateless_member_call, prep_stateless_dst,
)


def _plan(model: PythonObject, fields: PythonObject, mode: PythonObject, entries: PythonObject, run: PythonObject,
    n_all: Int, serving: Bool) raises -> MemberPlan:
    """The member plan of this estimator's route: the one its held state was made with on this image selection and
    context (a refit resolves nothing; the parameter words are read again with the door's checks, as the door's
    `_quantile_fit` read them per fit), else admitted and resolved ONCE here. A serving admission (a transform's miss)
    reads no fit word: the door's transform read only output_distribution (the caller sets word 1 per call), and the
    held state carries the fitted vectors."""
    var prior = member_held_route_plan(model, entries, run)
    if prior.published:
        var plan = MemberPlan()
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        if not serving:
            plan.params = prep_quantile_words(fields, mode, entries, n_all)
        return plan^
    var owner = MemberOwner()
    owner.serving = serving
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = PREP_KIND_QUANTILE
    var words = List[Float64](length=PREP_QUANTILE_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_QUANTILE)
    words[2] = 1.0  # a valid NEW word; a transform reads n_quantiles_ from the state
    words[3] = -1.0
    if not serving:
        words = prep_quantile_words(fields, mode, entries, n_all)
    prep_route_admit(model, entries, run, owner, stateless_caps(model, entries), False)
    owner.plan.params = words^
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


@fieldwise_init
struct _QuantileTable(Copyable, Movable):
    """The fitted shape of one PACK: X's width and n_quantiles_."""
    var d: Int
    var nq: Int


def _copy_words(address: Int, count: Int, run: PythonObject) raises -> PythonObject:
    # The loose rule's PACK (no owner type): the door's own float32 array of the words, one copy.
    var out = classical_typed(Python.tuple(count), "<f4", run["output_context"])
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(out))), src=f32_ptr(address), count=count)
    _ = out  # keep the Python object alive through the copy above
    return out


def _copy_matrix(address: Int, rows: Int, cols: Int, run: PythonObject) raises -> PythonObject:
    # The loose rule's PACK of quantiles_ (n_quantiles_ x features), one copy.
    var out = classical_typed(Python.tuple(rows, cols), "<f4", run["output_context"])
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(out))), src=f32_ptr(address), count=rows * cols)
    _ = out  # keep the Python object alive through the copy above
    return out


def _pack(model: PythonObject, fields: PythonObject, entries: PythonObject, run: PythonObject, plan: MemberPlan,
    state: Int, mode: PythonObject, fit: Bool, mut keeper: PythonObject) raises -> _QuantileTable:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record write) and point `_q` and `references_`
    at views of its blocks; `fit`: also `quantiles_` and the door's other `_quantile_fit` attributes, in its order.
    Without the owner type the blocks are copied out and the caller frees `state`. On a failed EXPORT `state` is
    freed here. `keeper` receives the owner (THE SAFETY RULES 1, wave 7 round 3, R3-PREP: the caller's run on
    `state` names it after its window; the record and the re-pointed fields alone may be replaced by another thread
    meanwhile)."""
    var call = MemberCall(plan.route, state)
    var output_context = PythonObject(None)
    var d = 0
    var nq = 0
    var q_address = 0
    var ref_address = 0
    var extra_address = 0
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.flags = 0
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        d = Int(scalars[0])
        nq = Int(scalars[1])
        call.block = PREP_BLOCK_QUANTILES
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        q_address = call.dst.data
        call.block = PREP_BLOCK_REFERENCES
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        ref_address = call.dst.data
        if fit:
            call.block = PREP_BLOCK_EXTRA
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            extra_address = call.dst.data
        output_context = py_item(run, "output_context")  # before the keep (THE SAFETY RULES 4)
    except error:
        member_free(plan, call)
        raise error^
    var q_array = PythonObject(None)
    var ref_array = PythonObject(None)
    var extra_array = PythonObject(None)
    if member_held_type_ready():
        # THE OBJECT FORM (wave 6): keys `_q` and references_ as (block address, the published view).
        var words: List[Float64] = [Float64(d), Float64(nq)]
        var owner = member_held_object_keep(model, entries, run, entries, plan, state, words^)
        keeper = owner
        q_array = member_view_array(owner, q_address, nq * d, 0, "<f4", output_context)
        ref_array = member_view_array(owner, ref_address, nq, 0, "<f4", output_context)
        var keys = List[Int](capacity=4)
        member_held_key(keys, q_array, q_address)
        member_held_key(keys, ref_array, ref_address)
        member_held_view_identify(owner, keys, List[Int]())
        if fit:
            extra_array = member_view_array(owner, extra_address, nq, d, "<f4", output_context)
    else:
        q_array = _copy_words(q_address, nq * d, run)
        ref_array = _copy_words(ref_address, nq, run)
        if fit:
            extra_array = _copy_matrix(extra_address, nq, d, run)
    py_setitem(fields, "_q", q_array)
    if fit:
        py_setitem(fields, "quantiles_", extra_array)
    py_setitem(fields, "references_", ref_array)
    if fit:
        py_setitem(fields, "n_quantiles_", nq)
        py_setitem(fields, "numeric_mode_", mode)
        py_setitem(fields, "n_features_in_", d)
    return _QuantileTable(d, nq)


def _apply(plan: MemberPlan, state: Int, x: _BinarizerX, table: _QuantileTable, inverse: Bool,
    run: PythonObject) raises -> PythonObject:
    """RUN of the door's `_quantile_apply` on `state` in the door's arena, then its output PACK."""
    var layout = prep_quantile_dst_arena(x.rows, x.cols, table.nq, plan.route.flags)
    var call = member_call_of(plan, state)
    var dst = prep_stateless_dst(call, layout, x.rows, x.cols, run)
    prep_stateless_member_call(plan, call, MEMBER_OP_INVERSE_TRANSFORM if inverse else MEMBER_OP_TRANSFORM, x.x,
                               x.row_index, x.record[1], run)
    var result = xprep_take(dst[0], layout.out, x.rows, x.cols, run["output_context"])
    _ = dst
    return result


def quantile_public_fit(model: PythonObject, source: PythonObject, run: PythonObject,
    project: Bool) raises -> PythonObject:
    """fit (`project` False: returns `model`) or fit_transform (returns the transformed training rows) of the public
    QuantileTransformer `model` on its route context `run`."""
    var fields = py_fields(model)
    # UNPACK, in the door's order: the selection on the default mode, X, then the `_quantile_fit` checks (in `_plan`).
    var mode = run["backend_fields"]["_DEFAULT_MODE"]
    var entries = stateless_entries(model, mode, run)
    var x = _binarizer_x(source, entries, run)
    var plan = _plan(model, fields, mode, entries, run, x.rows, False)
    var call = member_new(plan)
    try:
        # RUN: the door's fit program over X.
        prep_stateless_member_call(plan, call, MEMBER_OP_FIT, x.x, x.row_index, x.record[1], run)
    except error:
        member_free(plan, call)
        raise error^
    var loose = not member_held_type_ready()
    var state = call.state
    var keeper = PythonObject(None)
    var output = PythonObject(None)
    try:
        # PACK, in the door's `_quantile_fit` order (inside the try: a raise of the copying PACK frees the loose state).
        var table = _pack(model, fields, entries, run, plan, state, mode, True, keeper)
        if project:
            # The door's fit_transform: its `_quantile_apply` on the X converted for the fit (output_distribution, read
            # again there, is the fit's word 1: nothing runs between the two reads).
            output = _apply(plan, state, x, table, False, run)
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


def quantile_public_transform(model: PythonObject, source: PythonObject, run: PythonObject,
    inverse: Bool) raises -> PythonObject:
    """transform (`inverse` False) or inverse_transform of the public QuantileTransformer `model` on its route
    context `run`, with the door's refusals in its words and order."""
    var fields = py_fields(model)
    if not py_contains(fields, "n_features_in_"):
        raise Error("RuntimeError: mojolearn: this " + String(py_type(model).__name__) + " instance is not fitted yet")
    # UNPACK: the fitted mode's image (X is admitted on it), X, the door's width check, its fitted vector reads.
    var mode = fields["numeric_mode_"]
    var entries = stateless_entries(model, mode, run)
    var x = _binarizer_x(source, entries, run)
    var fitted = fields["n_features_in_"]
    var bt = builtin_types()
    if py_type(fitted) is not bt[].t_int or Int(py=fitted) != x.cols:
        raise Error("mojolearn: X has " + String(x.cols) + " features, " + String(py_type(model).__name__) + " was fitted with "
                    + String(py_call(bt[].t_str, fitted)))
    var nq = Int(py=fields["n_quantiles_"])
    var quantiles = fields["_q"]
    var references = fields["references_"]
    # The hold's addresses; a field with no data address (the door converted it with prep_fitted_vector) misses,
    # and its size is read on the door's conversion (the miss imports it the same way). An addressable field's
    # size is its own, as the door's no-copy admission of an exact fitted Array read it.
    var q_address = held_field_address(quantiles)
    var r_address = held_field_address(references)
    var q_size = Int(py=(quantiles if q_address != HELD_FIELD_MISS else prep_fitted_vector(quantiles, run)).size)
    var r_size = Int(py=(references if r_address != HELD_FIELD_MISS else prep_fitted_vector(references, run)).size)
    if q_size != nq * x.cols or r_size != nq:
        raise Error("RuntimeError: QuantileTransformer fitted quantiles do not match n_quantiles_")
    var normal = String(fields["output_distribution"]) == "normal"
    var table = _QuantileTable(x.cols, nq)
    var keys = List[Int](capacity=4)
    member_held_key(keys, quantiles, q_address)
    member_held_key(keys, references, r_address)
    var words: List[Float64] = [Float64(x.cols), Float64(nq)]
    var held = member_held_object_view(model, entries, run, keys, words)
    _ = quantiles
    _ = references
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
    var state = held.state
    var keeper = held.keeper
    var loose = False
    if not held.published:
        # A MISS: a serving admission on the fitted mode's image, the fields imported ONCE, then held and `_q` /
        # `references_` re-pointed at the new state's views.
        plan = _plan(model, fields, mode, entries, run, -1, True)
        # serving: quantiles_ is neither required nor read (the door's `_quantile_apply` never read it; lane
        # pyout-w6-L6c: the import had refused an absent or malformed quantiles_ the door served).
        state = prep_quantile_power_state(fields, run, plan, True)
        if member_held_type_ready():
            table = _pack(model, fields, entries, run, plan, state, PythonObject(None), False, keeper)
        else:
            loose = True
    # The door's per-transform output_distribution read, as call.params [1] (the member reads it there); `plan` is
    # this call's own copy.
    plan.params[1] = 1.0 if normal else 0.0
    var output = PythonObject(None)
    try:
        output = _apply(plan, state, x, table, inverse, run)
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    _ = x^
    _ = entries
    return output
