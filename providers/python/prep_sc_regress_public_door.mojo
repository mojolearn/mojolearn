# SPDX-License-Identifier: Apache-2.0
"""RegressOut's PUBLIC adapter (lane pyout-w6-L6d; docs/plans/PYTHON_OUT_OF_CORE.md): fit, fit_transform and
transform as UNPACK -> `member_call` -> PACK over the Prep member kind 16 (core/prep_member.mojo `_fit_sc_regress`,
`_transform_sc_regress`), the one implementation. The count-data door (bindings/prep_scprep_native_door.mojo) keeps
the public lifecycle, X's admission (`_SpX`), the covariates' admission and refusals (`_Cov`: present, dense, X's
row count, at least one column, through `xprep_values`), transform's width check and its n_covariates_ read and
match, and decides and computes nothing else.

  UNPACK  the door's admitted X (dense record, or CSR indptr / indices / data and nnz as a four-word request block
          under MEMBER_X_CSR) and the door's covariates record as the kind's SECOND GATHERED INPUT: `call.y` the
          record's whole base, `call.weights` its fold's row numbers (a DeviceRows record: rows 0 otherwise), and
          inside a resident scope on a range-runner image `call.y_pin` a reference on the base (as `call.pin` on
          X's): the door's run owned the record as it owned X (`EncProg.own_x`), so a resident fold stays on the
          device, read by number, with no upload per call and no host gather. The estimator's route on its FIRST
          fit only. transform: the four fitted arrays the door's `_regress_transform` read (the hold's keys; on a
          miss its `prep_fitted_vector` reads and size refusal, `prep_sc_regress_state`).
  RUN     fit: the door's one program (`regress_fit_stage`); fit_transform: with the residuals, in the door's arena
          (`prep_sc_regress_fit_dst_words`); transform: `regress_apply_stage` in the door's arena
          (`prep_sc_regress_dst_words`). Residuals in the image's output region go to the door's separate output
          store (`dst` without MEMBER_DST_ARENA). The GIL released; the pins settled after every call.
  PACK    fit: covariate_mean_, covariate_scale_, mean_, coef_ (k x d) and `_coef` (k x d words), n_covariates_,
          n_features_in_, numeric_mode_, in the door's order (the arrays VIEWS of the state's blocks; coef_ a
          second view of the coefficient block only at the door's view size, k * d >= 2^20 words, where its two
          takes of one arena were two views, else its own copy as the door's take was); fit returns the estimator, fit_transform the dense n x d residuals as the door took them (`_take2`).

THE HOLD (the object form, w5-hold-key-RESULT.md "Recipe"): keys = (data address, identity) of covariate_mean_,
covariate_scale_, mean_ and `_coef` (the published views: the owner's own blocks; coef_ is never read by a
transform), words [n_features_in_, n_covariates_] (the door checked X's width and read n_covariates_ first); plan key
`entries` and context `run`, both pinned by the owner. A MISS (no owner: unpickle, clone, copy; an assigned array)
imports once and re-points the four arrays at the new state's views; without the owner type each call imports and
frees (the loose rule).

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member's program runs X's words on the image.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_fields, py_setitem, py_item
from bindings.classical_arrays_door import classical_address, classical_typed
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    member_held_object_keep, member_held_view_identify, member_held_object_view, member_held_key,
    member_held_route_plan,
)
from bindings.member_scope_door import member_pin_take, member_pin_return
from bindings.member_view_array_pack import member_view_array
from bindings.prep_stateless_route_unpack import stateless_caps
from bindings.x_prep_native_owner_door import xprep_storage, _scope_word
from bindings.x_prep_native_owner_run import xprep_r3
from providers.python.member_held_field_unpack import held_field_address
from core.hostptr import f32_ptr
from providers.python.member_prep_route_unpack import prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free,
    member_pin_settle, member_y_pin_settle, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM,
    MEMBER_OP_EXPORT, MEMBER_DST_ARENA, MEMBER_X_CSR, MEMBER_BLOCK_SCALARS, MEMBER_SCOPE_NONE,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import (
    PREP_KIND_SC_REGRESS, PREP_SC_REGRESS_PARAM_COUNT, PREP_BLOCK_CENTER, PREP_BLOCK_SCALE, PREP_BLOCK_EXTRA,
    PREP_BLOCK_ANCHOR, PREP_CSR_PINS, prep_sc_regress_fit_dst_words, prep_sc_regress_dst_words,
    prep_sc_pointwise_in_region,
)
from core.prep_x_record import PREP_ROUTE_RANGES
from providers.python.member_prep_route_unpack import prep_route_admit, prep_sc_regress_state
from providers.python.prep_binarizer_public_door import prep_record_x
from providers.python.prep_sc_rowtotal_public_door import _sp_input, _empty, _result


def _words() -> List[Float64]:
    # The kind's two words: [kind, the work region word].
    var words = List[Float64](length=PREP_SC_REGRESS_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_SC_REGRESS)
    words[1] = 1.0 if xprep_r3("work") else 0.0
    return words^


def _plan(model: PythonObject, entries: PythonObject, run: PythonObject, serving: Bool) raises -> MemberPlan:
    """The plan of this estimator's route: the held state's resolved member and route when it was made on this
    selection and context, else the count-data door's route (the stateless image and its transport capabilities, as
    its `EncProg.run` read them) resolved once here."""
    var prior = member_held_route_plan(model, entries, run)
    if prior.published:
        var plan = MemberPlan()
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        plan.params = _words()
        return plan^
    var owner = MemberOwner()
    owner.serving = serving
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = PREP_KIND_SC_REGRESS
    prep_route_admit(model, entries, run, owner, stateless_caps(model, entries), False)
    owner.plan.params = _words()
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _run(plan: MemberPlan, mut call: MemberCall, operation: Int, csr: Bool, n: Int, d: Int, nnz: Int,
    values: PythonObject, indptr: PythonObject, indices: PythonObject, data: PythonObject, covariates: PythonObject,
    run: PythonObject) raises:
    """RUN one member operation with the GIL released over the door's admitted X (dense: its record; CSR: the
    request block of its three buffers, read in place, owners 1..3) and the door's covariates record
    (`xprep_values`: its whole base and fold rows), as the door's run owned them. On a range-runner image inside the
    thread's resident scope (read once) each input offers its references (THE PIN RULE: a dense X's base in
    `call.pin`, a CSR X's three buffers in the block's words 4..6 under PREP_CSR_PINS, the covariates' base in
    `call.y_pin`), as the door's run kept each record resident pinning its object; every reference no cache took is
    returned after the call, returned or raised."""
    var cov = prep_record_x(covariates)
    var block: List[Int] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    var x_pin_object = PythonObject(None)
    var x_record = PythonObject(None)
    if csr:
        block[0] = Int(py=classical_address(indptr))
        block[1] = Int(py=classical_address(indices))
        block[2] = Int(py=classical_address(data))
        block[3] = nnz
        call.flags |= MEMBER_X_CSR
        call.x = MemberMatrix(Int(block.unsafe_ptr()), n, d)
        call.row_index = MemberMatrix()
    else:
        var x = prep_record_x(values)
        call.x = x.x
        call.row_index = x.row_index
        x_pin_object = x.record[1]
        x_record = x.record
        _ = x^
    call.y = cov.x
    call.weights = cov.row_index
    call.scope = MEMBER_SCOPE_NONE
    call.pin = 0
    call.y_pin = 0
    var token = 0
    var y_token = 0
    if (plan.route.flags & PREP_ROUTE_RANGES) != 0:
        var scope = _scope_word(run)
        if scope >= 0:
            call.scope = scope
            if csr:
                block[4] = member_pin_take(indptr, 1)
                block[5] = member_pin_take(indices, 1)
                block[6] = member_pin_take(data, 1)
                call.flags |= PREP_CSR_PINS
            else:
                token = member_pin_take(x_pin_object, 1)
                call.pin = token
            y_token = member_pin_take(cov.record[1], 1)
            call.y_pin = y_token
    try:
        with GILReleased(Python()):
            _ = member_call(plan.member, operation, call)
    finally:
        if token != 0:
            member_pin_return(token, 1 - member_pin_settle(call))
        if y_token != 0:
            member_pin_return(y_token, 1 - member_y_pin_settle(call))
        for i in range(3):  # small-loop(pins: the CSR buffers' three tokens)
            if block[4 + i] != 0:
                member_pin_return(block[4 + i], 0 if block[7 + i] != 0 else 1)
        # THE SAFETY RULES 1 (wave 7 round 3, R3-PREP): named here, on both edges, so a member refusal raised
        # inside the window never releases X's or the covariates' record without the GIL.
        _ = x_record  # X's record (its admitted words and fold rows) lives past the RUN
        _ = cov.record  # the covariates' record (its base and fold rows) lives past the RUN
    _ = len(block)  # the request block lives past the RUN
    _ = cov^


def _copy_words(address: Int, rows: Int, cols: Int, run: PythonObject) raises -> PythonObject:
    # The loose rule's PACK of fitted words (the door's `_take1` / `_take2` copied them too below 2^20 words).
    var count = rows * (1 if cols == 0 else cols)
    var out = classical_typed(Python.tuple(rows) if cols == 0 else Python.tuple(rows, cols), "<f4",
                              run["output_context"])
    if count > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(out))), src=f32_ptr(address), count=count)
    _ = out  # keep the Python object alive through the copy above
    return out


def _pack(model: PythonObject, fields: PythonObject, run: PythonObject, plan: MemberPlan, state: Int,
    entries: PythonObject, fit: Bool, mode: PythonObject) raises -> PythonObject:
    """PACK: hand `state` to the estimator's held owner and point the fitted arrays at views of its blocks; `fit`:
    every attribute in the door's order. A miss (`fit` False) re-points the four arrays a transform reads. Without
    the owner type (loose) the blocks are copied and the caller frees `state`; returns the owner or None."""
    var call = MemberCall(plan.route, state)
    var out = PythonObject(None)
    var d = 0
    var k = 0
    var cm_at = 0
    var cs_at = 0
    var xm_at = 0
    var coef_at = 0
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.flags = 0
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        d = Int(scalars[0])
        k = Int(scalars[1])
        call.block = PREP_BLOCK_CENTER
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        cm_at = call.dst.data
        call.block = PREP_BLOCK_SCALE
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        cs_at = call.dst.data
        call.block = PREP_BLOCK_EXTRA
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        xm_at = call.dst.data
        call.block = PREP_BLOCK_ANCHOR
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        coef_at = call.dst.data
        out = py_item(run, "output_context")  # before the keep (THE SAFETY RULES 4, wave 7 round 3, R3-PREP)
    except error:
        member_free(plan, call)
        raise error^
    var owner = PythonObject(None)
    var cm = PythonObject(None)
    var cs = PythonObject(None)
    var xm = PythonObject(None)
    var coef = PythonObject(None)
    var coef_flat = PythonObject(None)
    if member_held_type_ready():
        var words: List[Float64] = [Float64(d), Float64(k)]
        owner = member_held_object_keep(model, entries, run, entries, plan, state, words^)
        cm = member_view_array(owner, cm_at, k, 0, "<f4", out)
        cs = member_view_array(owner, cs_at, k, 0, "<f4", out)
        xm = member_view_array(owner, xm_at, d, 0, "<f4", out)
        if fit:
            # coef_ is never read by a transform (it reads `_coef`). The door's two takes of one arena
            # (6c18b85d76 bindings/prep_scprep_native_door.mojo `_regress_fit` :791-792, `xprep_take`) were two
            # views of it only at the view size on a mapped arena (k * d >= 2^20 words, R3 "view" and "mapped"),
            # so a write into coef_ reached transform only there; below, coef_ was its own copy (lane pyout-w6-L6e
            # audit, class B: it was always a view of the block `_coef` views, so a write into coef_ changed
            # transform results below 2^20 words).
            if k * d >= 1048576 and xprep_r3("view") and xprep_r3("mapped"):
                coef = member_view_array(owner, coef_at, k, d, "<f4", out)
            else:
                coef = _copy_words(coef_at, k, d, run)
        coef_flat = member_view_array(owner, coef_at, k * d, 0, "<f4", out)
        var keys = List[Int](capacity=8)
        member_held_key(keys, cm, cm_at)
        member_held_key(keys, cs, cs_at)
        member_held_key(keys, xm, xm_at)
        member_held_key(keys, coef_flat, coef_at)
        member_held_view_identify(owner, keys, List[Int]())
    else:
        cm = _copy_words(cm_at, k, 0, run)
        cs = _copy_words(cs_at, k, 0, run)
        xm = _copy_words(xm_at, d, 0, run)
        if fit:
            coef = _copy_words(coef_at, k, d, run)
        coef_flat = _copy_words(coef_at, k * d, 0, run)
    py_setitem(fields, "covariate_mean_", cm)
    py_setitem(fields, "covariate_scale_", cs)
    py_setitem(fields, "mean_", xm)
    if fit:
        py_setitem(fields, "coef_", coef)
    py_setitem(fields, "_coef", coef_flat)
    if fit:
        py_setitem(fields, "n_covariates_", k)
        py_setitem(fields, "n_features_in_", d)
        py_setitem(fields, "numeric_mode_", mode)
    return owner


def sc_regress_public_fit(model: PythonObject, csr: Bool, n: Int, d: Int, nnz: Int, values: PythonObject,
    indptr: PythonObject, indices: PythonObject, data: PythonObject, cls: PythonObject, covariates: PythonObject,
    k: Int, entries: PythonObject, residuals: Bool, mode: PythonObject, run: PythonObject) raises -> PythonObject:
    """fit (`residuals` False: returns `model`) or fit_transform (returns the dense n x d residuals) of the public
    RegressOut `model`, after the door's admission of X and of the covariates (`covariates`, the door's
    `xprep_values` record of `k` columns and X's rows, on the stateless selection `entries`)."""
    var fields = py_fields(model)
    var plan = _plan(model, entries, run, False)
    var call = member_new(plan)
    var storage = PythonObject(None)
    var region = False
    var count = n * d
    try:
        if residuals:
            call.fit_output = MEMBER_OP_TRANSFORM
            # The residuals are dense n x d words (a CSR X densified by the stage).
            region = prep_sc_pointwise_in_region(n, d, False, 0, plan.route.flags)
            if region:
                # The door's separate output store of the image's output region; the member's own host arena.
                storage = xprep_storage(count, run)
                call.dst = MemberMatrix(Int(py=storage[1]), 1, count)
            else:
                var arena_words = max(prep_sc_regress_fit_dst_words(_sp_input(csr, n, d, nnz), k,
                                                                    plan.params[1] != 0.0, plan.route.flags), 1)
                storage = xprep_storage(arena_words, run)
                call.dst = MemberMatrix(Int(py=storage[1]), 1, arena_words)
                call.flags |= MEMBER_DST_ARENA
        # RUN: the one regression program (the residuals chained for fit_transform).
        _run(plan, call, MEMBER_OP_FIT, csr, n, d, nnz, values, indptr, indices, data, covariates, run)
    except error:
        member_free(plan, call)
        raise error^
    # PACK, in the door's order: the fitted attributes, then the residuals.
    var owner = PythonObject(None)
    try:
        owner = _pack(model, fields, run, plan, call.state, entries, True, mode)
    except error:
        # The copying PACK (no owner type) raised: the state is this fit's to free (THE SAFETY RULES 4, wave 7
        # round 3, R3-PREP; a raise before the keep was freed in `_pack`, after it the owner frees).
        if not member_held_type_ready():
            member_free(plan, call)
        raise error^
    if owner is None:
        member_free(plan, call)
    var result = model
    if residuals:
        if count == 0:
            result = _empty(False, n, d, indptr, indices, cls, run)
        else:
            result = _result(False, n, d, nnz, storage[0], 0 if region else Int(call.value), indptr, indices, cls,
                             run)
    _ = storage
    _ = entries
    return result


def sc_regress_public_transform(model: PythonObject, csr: Bool, n: Int, d: Int, nnz: Int, values: PythonObject,
    indptr: PythonObject, indices: PythonObject, data: PythonObject, cls: PythonObject, covariates: PythonObject,
    k: Int, entries: PythonObject, run: PythonObject) raises -> PythonObject:
    """transform of the public RegressOut `model` over the door's admitted X and covariates (the door checked
    fitted, X's width, the covariates and their n_covariates_ `k`), with the door's `_regress_transform` reads of
    the four fitted arrays (the hold's keys; on a miss converted and size-checked in its words, imported once)."""
    var fields = py_fields(model)
    var cm = fields["covariate_mean_"]
    var cs = fields["covariate_scale_"]
    var xm = fields["mean_"]
    var coef = fields["_coef"]
    var keys = List[Int](capacity=8)
    member_held_key(keys, cm, held_field_address(cm))
    member_held_key(keys, cs, held_field_address(cs))
    member_held_key(keys, xm, held_field_address(xm))
    member_held_key(keys, coef, held_field_address(coef))
    var words: List[Float64] = [Float64(d), Float64(k)]
    var held = member_held_object_view(model, entries, run, keys, words)
    _ = cm
    _ = cs
    _ = xm
    _ = coef
    if held.published and d == 0:
        # The door's `prep_fitted_vector(mean_)` of a fitted width of 0 (6c18b85d76
        # bindings/prep_scprep_native_door.mojo `_regress_transform` :835, after covariate_mean_ / covariate_scale_)
        # took `_input`'s admission, which refused an empty vector in these words; a miss refuses there too
        # (`prep_sc_regress_state`). Lane pyout-w6-L6e audit, class B: the hit served it.
        raise Error("Scaler requires a nonempty two-dimensional input")
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
    var state = held.state
    var keeper = held.keeper
    var loose = False
    if not held.published:
        # A MISS: the route admitted once, the four arrays read as the door read them and imported ONCE, then held
        # and re-pointed at the new state's views.
        plan = _plan(model, entries, run, True)
        state = prep_sc_regress_state(fields, plan, d, k, run)
        if member_held_type_ready():
            keeper = _pack(model, fields, run, plan, state, entries, False, PythonObject(None))
        else:
            loose = True
    var output = PythonObject(None)
    try:
        plan.params = _words()
        var count = n * d
        if count == 0:
            output = _empty(False, n, d, indptr, indices, cls, run)
        else:
            var call = member_call_of(plan, state)
            var storage = PythonObject(None)
            var region = prep_sc_pointwise_in_region(n, d, False, 0, plan.route.flags)
            if region:
                storage = xprep_storage(count, run)
                call.dst = MemberMatrix(Int(py=storage[1]), 1, count)
            else:
                var arena_words = max(prep_sc_regress_dst_words(n, d, csr, nnz, k, plan.params[1] != 0.0,
                                                                plan.route.flags), 1)
                storage = xprep_storage(arena_words, run)
                call.dst = MemberMatrix(Int(py=storage[1]), 1, arena_words)
                call.flags |= MEMBER_DST_ARENA
            _run(plan, call, MEMBER_OP_TRANSFORM, csr, n, d, nnz, values, indptr, indices, data, covariates, run)
            output = _result(False, n, d, nnz, storage[0], 0 if region else Int(call.value), indptr, indices, cls,
                             run)
            _ = storage
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    _ = entries
    return output
