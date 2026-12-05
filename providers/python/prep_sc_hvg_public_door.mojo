# SPDX-License-Identifier: Apache-2.0
"""HighlyVariableGenes' PUBLIC adapter (lane pyout-w6-L6d; docs/plans/PYTHON_OUT_OF_CORE.md): fit and transform (the
door's fit_transform is its fit then its transform, inside the door's own resident scope) as UNPACK ->
`member_call` -> PACK over the Prep member kind 17 (core/prep_member.mojo `_fit_sc_hvg`, `_transform_sc_hvg`), the
one implementation. The count-data door (bindings/prep_scprep_native_door.mojo) keeps the public lifecycle, the
parameter reads and refusals of its `_hvg_fit` (flavor, n_top_genes, n_bins, span, the four cutoffs), X's admission
(`_SpX`), the fewer-than-two-rows refusal, fit_transform's scope (`_x_scope_open` / `_x_scope_close`), the batches'
encoding and row count, and its transform's n_highly_variable_ read; it decides and computes nothing else.

  UNPACK  fit: the words the door read (flavor, n_top_genes, n_bins, span, cutoffs, the batch count), the batch
          codes (`call.y`), the door's admitted X (dense record, or the CSR request block under MEMBER_X_CSR), the
          estimator's route on its FIRST fit only. transform: `_keep_idx` / `_keep_inv` (the hold's keys) and the
          door's k; on a miss the table this X reads (raw, as the door's run read the field) and the other when
          usable (`prep_sc_hvg_state`).
  RUN     fit: the door's one program of the flavor; transform: `select_dense_stage` (in the door's arena, an
          output in the image's output region in the door's separate store) or `select_csr_stage` (in the door's
          arena, `prep_sc_hvg_csr_dst_words`). The GIL released.
  PACK    fit: the door's attributes in its order per flavor (seurat / cell_ranger: means_, dispersions_,
          dispersions_norm_, highly_variable_, highly_variable_nbatches_ or None; seurat_v3: means_, variances_,
          variances_norm_, highly_variable_rank_, highly_variable_nbatches_, highly_variable_), then
          n_highly_variable_, `_keep_idx`, `_keep_inv`, n_features_in_, numeric_mode_; the arrays VIEWS of the
          state's blocks (int32 views of the int words). transform: dense as the door's `_take2`; CSR the result's
          data (`_take1` of the arena), indices and indptr (int32 copies, `_take_i32`) in the caller's sparse class.

THE HOLD (the object form): keys = (data address, identity) of `_keep_idx` and `_keep_inv` (the published views:
the owner's own blocks; after a miss each table the state took whole is re-pointed at a view of the new state's
block, as the other kinds' misses re-point; a table it did not take stays the field's own object, PINNED by the
owner: case (b) of w5-hold-key-RESULT.md "Recipe"), words [n_features_in_, n_highly_variable_] (the door's width check and k read);
plan key `entries` and context `run`. A MISS imports once; without the owner type each call imports and frees.

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member's program runs X's words on the image.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_balanced import py_fields, py_setitem, py_item, py_get
from bindings.classical_arrays_door import classical_address, classical_typed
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
from bindings.prep_scprep_pack import _i32_out, _csr_matrix
from providers.python.member_held_field_unpack import held_field_address
from core.hostptr import f32_ptr
from providers.python.member_prep_route_unpack import prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_DST_ARENA,
    MEMBER_BLOCK_SCALARS, MEMBER_I32,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import (
    PREP_KIND_SC_HVG, PREP_SC_HVG_PARAM_COUNT, PREP_BLOCK_CENTER, PREP_BLOCK_SCALE, PREP_BLOCK_EXTRA,
    PREP_BLOCK_ANCHOR, PREP_BLOCK_ANCHOR_KIND, PREP_BLOCK_GROUPS, PREP_BLOCK_INFREQUENT, PREP_BLOCK_DROP_IDX,
    prep_sc_hvg_dense_dst_words, prep_sc_hvg_csr_dst_words, prep_sc_pointwise_in_region,
)
from x_prep.sc_prep import SP_SEURAT_V3
from providers.python.member_prep_route_unpack import prep_route_admit, prep_sc_hvg_state
from providers.python.prep_sc_rowtotal_public_door import _empty, _run, _run_y, _result


def _words(flavor: Int, n_top: Int, n_bins: Int, span: Float64, cuts: List[Float64], batches: Int) -> List[Float64]:
    # The kind's eleven words: [kind, flavor, n_top_genes (-1: none), n_bins, span, min_mean, max_mean, min_disp,
    # max_disp, the batch count, the work region word].
    var words = List[Float64](length=PREP_SC_HVG_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_SC_HVG)
    words[1] = Float64(flavor)
    words[2] = Float64(n_top)
    words[3] = Float64(n_bins)
    words[4] = span
    for i in range(4):  # small-loop(params: the four cutoffs)
        words[5 + i] = cuts[i]
    words[9] = Float64(batches)
    words[10] = 1.0 if xprep_r3("work") else 0.0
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
    owner.plan.kind = PREP_KIND_SC_HVG
    prep_route_admit(model, entries, run, owner, stateless_caps(model, entries), False)
    owner.plan.params = words^
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _block(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    # One EXPORT view of the state's block `block`.
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _copy_words(address: Int, count: Int, typestr: String, run: PythonObject) raises -> PythonObject:
    # The loose rule's PACK of fitted words (the door's `_take1` / `_take_i32` copies).
    var out = classical_typed(Python.tuple(count), typestr, run["output_context"])
    if count > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(out))), src=f32_ptr(address), count=count)
    _ = out  # keep the Python object alive through the copy above
    return out


def _array(owner: PythonObject, address: Int, count: Int, typestr: String, run: PythonObject) raises -> PythonObject:
    # A fitted array: a view of the owner's block (the held form), or a copy (the loose rule: `owner` None).
    if owner is None:
        return _copy_words(address, count, typestr, run)
    return member_view_array(owner, address, count, 0, typestr, py_item(run, "output_context"))


def _pack_fit(model: PythonObject, fields: PythonObject, run: PythonObject, plan: MemberPlan, state: Int,
    entries: PythonObject, flavor: Int, mode: PythonObject) raises -> PythonObject:
    """PACK of a fit: hand `state` to the estimator's held owner and set the door's attributes, in its order, as
    views of the state's blocks; without the owner type (loose) as copies (the caller then frees `state`). Returns
    the owner or None."""
    var call = MemberCall(plan.route, state)
    var d = 0
    var k = 0
    var means = MemberMatrix()
    var spread = MemberMatrix()
    var norm = MemberMatrix()
    var rank = MemberMatrix()
    var hv = MemberMatrix()
    var nbatches = MemberMatrix()
    var idx = MemberMatrix()
    var inv = MemberMatrix()
    try:
        call.flags = 0
        var scalars_view = _block(plan, call, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
        d = Int(scalars[0])
        k = Int(scalars[1])
        means = _block(plan, call, PREP_BLOCK_CENTER)
        spread = _block(plan, call, PREP_BLOCK_SCALE)
        norm = _block(plan, call, PREP_BLOCK_EXTRA)
        rank = _block(plan, call, PREP_BLOCK_ANCHOR)
        hv = _block(plan, call, PREP_BLOCK_ANCHOR_KIND)
        nbatches = _block(plan, call, PREP_BLOCK_GROUPS)
        idx = _block(plan, call, PREP_BLOCK_INFREQUENT)
        inv = _block(plan, call, PREP_BLOCK_DROP_IDX)
    except error:
        member_free(plan, call)
        raise error^
    var owner = PythonObject(None)
    if member_held_type_ready():
        var words: List[Float64] = [Float64(d), Float64(k)]
        owner = member_held_object_keep(model, entries, run, entries, plan, state, words^)
    var means_array = _array(owner, means.data, d, "<f4", run)
    var spread_array = _array(owner, spread.data, d, "<f4", run)
    var norm_array = _array(owner, norm.data, d, "<f4", run)
    var hv_array = _array(owner, hv.data, d, "<i4", run)
    var nbatches_array = _array(owner, nbatches.data, d, "<i4", run) if nbatches.cols > 0 else PythonObject(None)
    if flavor != SP_SEURAT_V3:
        py_setitem(fields, "means_", means_array)
        py_setitem(fields, "dispersions_", spread_array)
        py_setitem(fields, "dispersions_norm_", norm_array)
        py_setitem(fields, "highly_variable_", hv_array)
        py_setitem(fields, "highly_variable_nbatches_", nbatches_array)
    else:
        py_setitem(fields, "means_", means_array)
        py_setitem(fields, "variances_", spread_array)
        py_setitem(fields, "variances_norm_", norm_array)
        py_setitem(fields, "highly_variable_rank_", _array(owner, rank.data, d, "<f4", run))
        py_setitem(fields, "highly_variable_nbatches_", nbatches_array)
        py_setitem(fields, "highly_variable_", hv_array)
    py_setitem(fields, "n_highly_variable_", k)
    var idx_array = _array(owner, idx.data, max(k, 1), "<i4", run)
    var inv_array = _array(owner, inv.data, d, "<i4", run)
    py_setitem(fields, "_keep_idx", idx_array)
    py_setitem(fields, "_keep_inv", inv_array)
    if owner is not None:
        var keys = List[Int](capacity=4)
        member_held_key(keys, idx_array, idx.data)
        member_held_key(keys, inv_array, inv.data)
        member_held_view_identify(owner, keys, List[Int]())
    py_setitem(fields, "n_features_in_", d)
    py_setitem(fields, "numeric_mode_", mode)
    return owner


def sc_hvg_public_fit(model: PythonObject, flavor: Int, n_top: Int, n_bins: Int, span: Float64, cuts: List[Float64],
    batches: Int, codes: PythonObject, csr: Bool, n: Int, d: Int, nnz: Int, values: PythonObject,
    indptr: PythonObject, indices: PythonObject, data: PythonObject, entries: PythonObject, mode: PythonObject,
    run: PythonObject) raises:
    """fit of the public HighlyVariableGenes `model` after the door's parameter refusals (`flavor`, `n_top` -1 for
    none, `n_bins`, `span`, `cuts` = min_mean, max_mean, min_disp, max_disp), X's admission and the batches (`codes`:
    the door's int32 label codes of `batches` classes, one per row, or None for one batch)."""
    var fields = py_fields(model)
    var plan = _plan(model, entries, run, _words(flavor, n_top, n_bins, span, cuts, batches), False)
    var call = member_new(plan)
    try:
        if codes is not None:
            call.y = MemberMatrix(Int(py=classical_address(codes)), n, 1, MEMBER_I32)
        # RUN: the flavor's one program (the moments of every gene block, the selection, the kept-column tables).
        # The batch codes offered as `call.y`'s pin: the door's `_hvg_fit` owned them (`p.own(codes, x.n)`,
        # f2ed0dbf1e prep_scprep_native_door.mojo:693 / :714) and its run kept them resident in a scope (audit lane
        # L6f, orchestrator item 2a).
        _run_y(plan, call, MEMBER_OP_FIT, csr, n, d, nnz, values, indptr, indices, data, codes, run)
    except error:
        member_free(plan, call)
        raise error^
    _ = codes  # the batch codes live past the RUN
    var owner = PythonObject(None)
    try:
        owner = _pack_fit(model, fields, run, plan, call.state, entries, flavor, mode)
    except error:
        # The copying PACK (no owner type) raised: the state is this fit's to free (THE SAFETY RULES 4, wave 7
        # round 3, R3-PREP; a raise before the keep was freed in `_pack_fit`, after it the owner frees).
        if not member_held_type_ready():
            member_free(plan, call)
        raise error^
    if owner is None:
        member_free(plan, call)
    _ = entries


def _arena_i32(address: Int, offset: Int, count: Int, run: PythonObject) raises -> PythonObject:
    # The door's `_take_i32`: `count` int words of a run's host arena as an int32 Array (one copy).
    var result = _i32_out(count, run)
    if count > 0:
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(result))),
                      src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address) + offset, count=count)
    return result


def sc_hvg_public_transform(model: PythonObject, k: Int, csr: Bool, n: Int, d: Int, nnz: Int, values: PythonObject,
    indptr: PythonObject, indices: PythonObject, data: PythonObject, cls: PythonObject, entries: PythonObject,
    run: PythonObject) raises -> PythonObject:
    """transform of the public HighlyVariableGenes `model` over the door's admitted X (the door checked fitted and
    width, and read n_highly_variable_ = `k`): the kept columns, dense or CSR as X is."""
    var fields = py_fields(model)
    var idx_obj = py_get(fields, "_keep_idx")
    var inv_obj = py_get(fields, "_keep_inv")
    var keys = List[Int](capacity=4)
    member_held_key(keys, idx_obj, held_field_address(idx_obj))
    member_held_key(keys, inv_obj, held_field_address(inv_obj))
    var words: List[Float64] = [Float64(d), Float64(k)]
    var held = member_held_object_view(model, entries, run, keys, words)
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
    var state = held.state
    var keeper = held.keeper
    var loose = False
    if not held.published:
        # A MISS: the route admitted once, the table this X reads taken as the door read it (and the other when
        # usable) and imported ONCE; then re-pointed (below).
        plan = _plan(model, entries, run, _words(0, -1, 1, 1.0, [0.0, 0.0, 0.0, 0.0], 1), True)
        state = prep_sc_hvg_state(fields, plan, d, k, csr, run)
        if member_held_type_ready():
            var hold_words: List[Float64] = [Float64(d), Float64(k)]
            keeper = member_held_object_keep(model, entries, run, Python.tuple(entries, idx_obj, inv_obj), plan, state,
                                             hold_words^)
            # THE RE-POINT (the accepted import-once difference: a model with no live owner imports once AND points
            # its fields at the new state's views, so a later in-place write into a field reaches the state, as the
            # door's per-call read saw it; lane pyout-w6-L6e audit, class B: the fields kept the imported objects,
            # so every write into them after the first transform was lost). A table is re-pointed only when the
            # state took it whole (the words the fit publishes: max(k, 1) of `_keep_idx` with k >= 1, d of
            # `_keep_inv`); a table not taken stays the field's own object, keyed and pinned as it is.
            var view_call = MemberCall(plan.route, state)
            view_call.flags = 0
            var idx_view = _block(plan, view_call, PREP_BLOCK_INFREQUENT)
            var inv_view = _block(plan, view_call, PREP_BLOCK_DROP_IDX)
            var out_context = py_item(run, "output_context")
            var repointed = List[Int](capacity=4)
            if k >= 1 and idx_view.rows * idx_view.cols == k:
                var idx_array = member_view_array(keeper, idx_view.data, k, 0, "<i4", out_context)
                py_setitem(fields, "_keep_idx", idx_array)
                member_held_key(repointed, idx_array, idx_view.data)
            else:
                member_held_key(repointed, idx_obj, held_field_address(idx_obj))
            if d >= 1 and inv_view.rows * inv_view.cols == d:
                var inv_array = member_view_array(keeper, inv_view.data, d, 0, "<i4", out_context)
                py_setitem(fields, "_keep_inv", inv_array)
                member_held_key(repointed, inv_array, inv_view.data)
            else:
                member_held_key(repointed, inv_obj, held_field_address(inv_obj))
            member_held_view_identify(keeper, repointed, List[Int]())
        else:
            loose = True
    _ = idx_obj
    _ = inv_obj
    var out = PythonObject(None)
    var output = PythonObject(None)
    try:
        out = run["output_context"]  # inside the try: a raise frees a loose state (R3-PREP, THE SAFETY RULES 4)
        var work_on = xprep_r3("work")
        var call = member_call_of(plan, state)
        if csr:
            var arena_words = max(prep_sc_hvg_csr_dst_words(n, d, nnz, work_on, plan.route.flags), 1)
            var storage = xprep_storage(arena_words, run)
            call.dst = MemberMatrix(Int(py=storage[1]), 1, arena_words)
            call.flags |= MEMBER_DST_ARENA
            _run(plan, call, MEMBER_OP_TRANSFORM, csr, n, d, nnz, values, indptr, indices, data, run)
            # The door's PACK: the result's nnz (its indptr's last word), data (`_take1`), indices and indptr
            # (`_take_i32` copies), in X's sparse class with the k kept columns.
            var at = Int(py=storage[1])
            var optr = Int(call.value)
            var kept = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[optr + n])
            var data_at = optr + n + 1 + max(nnz, 1)
            var kept_data = xprep_take(storage[0], data_at, kept, 0, out) if kept > 0 else classical_typed(
                Python.tuple(0), "<f4", out)
            output = _csr_matrix(cls, kept_data, _arena_i32(at, optr + n + 1, kept, run), _arena_i32(at, optr, n + 1, run),
                                 n, k)
            _ = storage
        else:
            var count = n * k
            if count == 0:
                output = _empty(False, n, k, indptr, indices, cls, run)
            else:
                var storage = PythonObject(None)
                var region = prep_sc_pointwise_in_region(n, k, False, 0, plan.route.flags)
                if region:
                    storage = xprep_storage(count, run)
                    call.dst = MemberMatrix(Int(py=storage[1]), 1, count)
                else:
                    var arena_words = max(prep_sc_hvg_dense_dst_words(n, d, k, plan.route.flags), 1)
                    storage = xprep_storage(arena_words, run)
                    call.dst = MemberMatrix(Int(py=storage[1]), 1, arena_words)
                    call.flags |= MEMBER_DST_ARENA
                _run(plan, call, MEMBER_OP_TRANSFORM, csr, n, d, nnz, values, indptr, indices, data, run)
                output = _result(False, n, k, nnz, storage[0], 0 if region else Int(call.value), indptr, indices, cls,
                                 run)
                _ = storage
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    _ = entries
    return output
