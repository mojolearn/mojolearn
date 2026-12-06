# SPDX-License-Identifier: Apache-2.0
"""TargetEncoder's PUBLIC adapter (lane pyout-w5-L6, wave 5b; docs/plans/PYTHON_OUT_OF_CORE.md): fit, fit_transform
and transform as UNPACK -> `member_call` -> PACK over the Prep member kind 12 (core/prep_member.mojo), the one
implementation. The encode door (bindings/prep_encode_native_door.mojo `_encode_dispatch`) keeps the public lifecycle,
the parameter check (`_target_check`), X's admission (`xprep_values`) and a user cv splitter's folds
(`_target_splitter_folds`: the user's index arrays read at the boundary), and decides and computes nothing else.

  UNPACK  fit / fit_transform: the door's `_target_fit` / `_target_fit_transform` / `_target_run` reads in its
          order: cv, the n < cv refusal, the seed and shuffle (fit_transform with an integer cv), the target
          (bindings/prep_target_unpack.mojo `target_y_admit`: the door's `_target_info` up to its integral test;
          label encoding at the boundary: classes_ are Python objects), the rows check, then the member's words
          (`prep_target_admit_on`: the category route, the C08 word, given categories as DATA, the device-codes
          switch, smooth, the host column word). transform: the door's `_target_transform` reads: the width,
          `numeric_mode_`'s image, `_T`, `_cmax`, the category record, `_enc`, `_meta`.
  RUN     the door's two programs, two member FIT calls, the GIL released (kind 12 is MEMBER_GIL_DOOR):
          PREP_TARGET_CATEGORIES (the category fit; on the C08 route in the door's fit arena,
          `prep_cat_codes_fit_words`, its codes left there; and the door's `_all_integral` over a float target), the
          rest of `_target_info` at the boundary, then PREP_TARGET_RUN (the target program in the door's arena,
          `prep_target_fit_dst_words`: no copy of the fit_transform output). TRANSFORM in the door's arena
          (`prep_target_dst_words`).
  PACK    the door's fit attributes in its order: categories_ (frozen float32 Arrays) with the category record,
          target_type_, numeric_mode_, n_features_in_, classes_, `_T`, `_cmax`, `_enc` and `_meta` (VIEWS of the
          state's EXTRA / ANCHOR blocks), encodings_ (per-column copies, as the door's `_take1`), target_mean_; the
          output as the door took it (`_take2`: a view of a large mapped arena, else one copy; an output in the
          image's output region from its own store, PREP_TARGET_OUT_TABLE).

THE HOLD (the encoders' form (b), bindings/prep_encode_cats_unpack.mojo "THE CATEGORY RECORD HOLD", with the view
hold's words): the door's category record is the validity test of `categories_` (the door's own per-call check),
its eighth word the held owner, whose keys (THE OBJECT FORM, wave 6) are `_enc` / `_meta` as (data address,
identity) of the published views (the owner's own blocks, or with PREP_TARGET_ENC_IN_ARENA the arena it pins) and
words `_T`, `_cmax` (the door read all four per call): a HIT is the record check, two identity compares, four key
and two word compares. A MISS (no owner, a reassigned field, another image or route) imports once
(`prep_target_serving_state`), keeps the owner in the record and the held slot and re-points `_enc` / `_meta` at the
new state's views; a record the door did not keep (an unfreezable column) imports per call and frees.

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member's programs run X's words on the image.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_setitem, py_fields
from bindings.py_typed_call import py_call_typed
from bindings.py_scalars import builtin_types
from bindings.classical_arrays_door import classical_address, classical_typed, classical_wrap_array
from bindings.classical_labels_door import classical_encode_labels
from bindings.admitted_input_unpack import admitted_dtype
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import MemberHeldOwner, member_held_type_ready
from bindings.member_held_view_door import (
    member_held_object_keep, member_held_view_identify, member_held_key, member_held_route_plan,
)
from bindings.member_view_array_pack import member_view_array
from bindings.scaler_lifecycle_native_door import scaler_entries
from bindings.x_prep_native_owner_door import xprep_storage, xprep_take
from core.x_prep_native_owner_run import xprep_r3
from bindings.prep_encode_words_unpack import enc_caps, _seed64, _truth
from bindings.prep_encode_cats_unpack import (
    _category_record, _check_width, encode_record_owner, encode_record_kept, encode_record_hold, encode_held_plan_head,
)
from bindings.prep_encode_cats_pack import encode_categories_of, encode_categories_record, prep_block_export, _f32_array
from core.prep_encode_target_run import TE_FOLDS_NONE, TE_FOLDS_STAGED, TE_FOLDS_GIVEN
from bindings.prep_target_unpack import TargetInfo, TargetY, TARGET_Y_READY, target_y_admit, target_y_finish
from bindings.member_held_field_unpack import held_field_address
from core.hostptr import f32_ptr
from bindings.member_prep_route_unpack import prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call_of, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_BLOCK_SCALARS, MEMBER_DST_ARENA, MEMBER_F32, MEMBER_F64, MEMBER_I32,
    MEMBER_I64,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import (
    PREP_KIND_TARGET, PREP_ENC_TAIL_TARGET, PREP_TARGET_CATEGORIES, PREP_TARGET_RUN, PREP_TARGET_ENC_IN_ARENA,
    PREP_TARGET_OUT_TABLE, PREP_TARGET_OUT_TABLE_WORDS, PREP_EXPORT_REFUSED, PREP_TARGET_PARAM_COUNT,
    PREP_BLOCK_SCALE, PREP_BLOCK_EXTRA, PREP_BLOCK_ANCHOR, prep_cat_codes_fit_words, prep_target_fit_request,
    prep_target_fit_dst_words, prep_target_dst_words, prep_target_in_region,
)
from bindings.member_prep_route_unpack import (
    prep_route_admit, prep_target_admit_on, prep_target_serving_words, prep_target_serving_state,
)
from bindings.prep_binarizer_public_door import (
    _BinarizerX, prep_record_x, prep_stateless_member_call, prep_member_call_pinned,
)

comptime _ROWS = "mojolearn: X and y have different numbers of rows"


@fieldwise_init
struct _TargetHeld(Movable):
    # One transform's state: `keeper` the held owner (or None), named until the RUN joins; `loose`: freed after.
    var plan: MemberPlan
    var state: Int
    var keeper: PythonObject
    var loose: Bool


def _plan(model: PythonObject, fields: PythonObject, mode: PythonObject, entries: PythonObject, run: PythonObject,
    staged: Bool, cv: Int, seed_lo: Int, seed_hi: Int, shuffle: Bool) raises -> MemberPlan:
    """The fit's plan: the door's `_target_run` reads (`prep_target_admit_on`), and the estimator's held state's
    resolved member and route when it was made on this selection and context (a refit resolves nothing)."""
    var owner = MemberOwner()
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = PREP_KIND_TARGET
    prep_target_admit_on(model, fields, mode, entries, run, owner, staged, cv, seed_lo, seed_hi, shuffle)
    var prior = member_held_route_plan(model, entries, run)
    if prior.published:
        var plan = MemberPlan()
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        swap(plan.params, owner.plan.params)  # the admitted words moved, not copied (as the encoders' R1-PREP); `owner` is not read after
        return plan^
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _serving_plan(model: PythonObject, fields: PythonObject, entries: PythonObject,
    run: PythonObject) raises -> MemberPlan:
    """A transform's plan after a MISS: no fit word (the door's transform read none), the fitted mode's
    device-codes switch; the held route when there is one, else admitted and resolved once."""
    var words = prep_target_serving_words(fields["numeric_mode_"], entries)
    var prior = member_held_route_plan(model, entries, run)
    if prior.published:
        var plan = MemberPlan()
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        plan.params = words^
        return plan^
    var owner = MemberOwner()
    owner.serving = True
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = PREP_KIND_TARGET
    prep_route_admit(model, entries, run, owner, enc_caps(model, entries), False)
    owner.plan.params = words^
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _copy_words(address: Int, count: Int, run: PythonObject) raises -> PythonObject:
    # The door's `_take1` of fitted words (an encodings_ column, the loose rule's `_enc` / `_meta`): one copy.
    var out = classical_typed(Python.tuple(count), "<f4", run["output_context"])
    if count > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(out))), src=f32_ptr(address), count=count)
    _ = out  # keep the Python object alive through the copy above
    return out


def _block(plan: MemberPlan, state: Int, block: Int) raises -> MemberMatrix:
    var call = MemberCall(plan.route, state)
    return prep_block_export(plan, call, block)


def _keys(enc: PythonObject, enc_at: Int, meta: PythonObject, meta_at: Int) raises -> List[Int]:
    # THE OBJECT FORM's keys of the two compared views, `_enc` then `_meta`: (data address, identity) each.
    var keys = List[Int](capacity=4)
    member_held_key(keys, enc, enc_at)
    member_held_key(keys, meta, meta_at)
    return keys^


def _identify(owner: PythonObject, enc: PythonObject, enc_at: Int, meta: PythonObject, meta_at: Int) raises:
    # Step 2 of THE OBJECT FORM: the owner's keys are the published `_enc` / `_meta` (wave 6, audit A6).
    member_held_view_identify(owner, _keys(enc, enc_at, meta, meta_at), List[Int]())


def _keep_views(model: PythonObject, fields: PythonObject, entries: PythonObject, run: PythonObject,
    plan: MemberPlan, state: Int, T: Int, cmax: Int, mut owner: PythonObject) raises:
    """Hand `state` to a new held owner (views `_enc` / `_meta`, words `_T` / `_cmax`) and point `_enc` / `_meta` at
    views of its blocks; without the owner type `owner` stays None and they are copies (the caller frees `state`)."""
    var enc = MemberMatrix()
    var meta = MemberMatrix()
    var out = PythonObject(None)
    try:
        enc = _block(plan, state, PREP_BLOCK_EXTRA)
        meta = _block(plan, state, PREP_BLOCK_ANCHOR)
        out = run["output_context"]
    except error:
        # THE SAFETY RULES 4 (wave 7 round 3, R3-PREP): a raise before the keep frees the new state.
        var free_call = MemberCall(plan.route, state)
        member_free(plan, free_call)
        raise error^
    if member_held_type_ready():
        # THE OBJECT FORM (wave 6): keys `_enc` / `_meta` as (block address, the published view).
        var words: List[Float64] = [Float64(T), Float64(cmax)]
        owner = member_held_object_keep(model, entries, run, entries, plan, state, words^)
        var enc_view = member_view_array(owner, enc.data, enc.rows * enc.cols, 0, "<f4", out)
        var meta_view = member_view_array(owner, meta.data, meta.rows * meta.cols, 0, "<f4", out)
        _identify(owner, enc_view, enc.data, meta_view, meta.data)
        py_setitem(fields, "_enc", enc_view)
        py_setitem(fields, "_meta", meta_view)
    else:
        py_setitem(fields, "_enc", _copy_words(enc.data, enc.rows * enc.cols, run))
        py_setitem(fields, "_meta", _copy_words(meta.data, meta.rows * meta.cols, run))


def _pack(model: PythonObject, fields: PythonObject, entries: PythonObject, run: PythonObject, plan: MemberPlan,
    state: Int, info: TargetInfo, mode: PythonObject, mut owner: PythonObject, arena: PythonObject, enc_word: Int,
    in_arena: Bool) raises:
    """PACK, in the door's `_target_run` order: categories_ (with the category record, which keeps the owner),
    target_type_, numeric_mode_, n_features_in_, classes_, `_T`, `_cmax`, `_enc`, `_meta` (views), encodings_,
    target_mean_. `arena` is the target program's storage, its encodings at word `enc_word`: encodings_ (and, with
    `in_arena`, `_enc`) are the door's `_take1` of them there (a view of a large mapped arena, else one copy; audit
    A6), and with `in_arena` the owner pins `arena`, whose words the state reads."""
    var call = MemberCall(plan.route, state)
    var scalars = prep_block_export(plan, call, MEMBER_BLOCK_SCALARS)
    var sw = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars.data)
    var d = Int(sw[0])
    var kmax = Int(sw[1])
    var T = Int(sw[2])
    var cmax = Int(sw[3])
    var cats = encode_categories_of(plan, call, d, kmax)  # block 3 is `_enc` here, not the NaN slots
    var enc = _block(plan, state, PREP_BLOCK_EXTRA)
    var meta = _block(plan, state, PREP_BLOCK_ANCHOR)
    if member_held_type_ready():
        # THE OBJECT FORM (wave 6): the owner first (the category record keeps it), its keys once `_enc` / `_meta`
        # are published below.
        var words: List[Float64] = [Float64(T), Float64(cmax)]
        var pins = Python.tuple(entries, arena) if in_arena else entries
        owner = member_held_object_keep(model, entries, run, pins, plan, state, words^)
    encode_categories_record(model, fields, cats, run, owner)
    py_setitem(fields, "target_type_", PythonObject(info.kind))
    py_setitem(fields, "numeric_mode_", mode)
    py_setitem(fields, "n_features_in_", d)
    py_setitem(fields, "classes_", info.classes)
    py_setitem(fields, "_T", T)
    py_setitem(fields, "_cmax", cmax)
    var out = run["output_context"]
    var enc_object = PythonObject(None)
    if in_arena:
        # The door's `_take1`: a view of the mapped arena (its `_addr` is the state's `extra_at`, the hold's key).
        enc_object = xprep_take(arena, enc_word, d * cmax * T, 0, out)
    elif owner is not None:
        enc_object = member_view_array(owner, enc.data, d * cmax * T, 0, "<f4", out)
    else:
        enc_object = _copy_words(enc.data, d * cmax * T, run)
    py_setitem(fields, "_enc", enc_object)
    var meta_object = PythonObject(None)
    if owner is not None:
        meta_object = member_view_array(owner, meta.data, 2 * T, 0, "<f4", out)
        _identify(owner, enc_object, enc.data, meta_object, meta.data)
    else:
        meta_object = _copy_words(meta.data, 2 * T, run)
    py_setitem(fields, "_meta", meta_object)
    var encodings = Python.list()
    for j in range(d):  # driver-loop: slices the per-column encodings outputs (feature count)
        # The door's `_take1` of each column from its arena (a column of 2^20 words or more of a mapped arena is a
        # view, as the door's; audit A6: it had been copied always).
        _ = py_call(encodings.append, xprep_take(arena, enc_word + (j * cmax) * T, cats.sizes[j] * T, 0, out))
    py_setitem(fields, "encodings_", encodings)
    var mw = f32_ptr(meta.data)
    if T == 1:
        py_setitem(fields, "target_mean_", _copy_words(meta.data, 1, run))
    else:
        var means = List[Float32]()
        for t in range(T):  # driver-loop: over the target's classes
            means.append(mw[2 * t])
        py_setitem(fields, "target_mean_", _f32_array(means, run))


def _target_y(y: PythonObject, tt: String, staged: Bool, n: Int, run: PythonObject) raises -> TargetY:
    """The door's target read up to its integral test, then its rows check: fit_transform with an explicit binary
    target on the te_arrays route reads the codes as they are (`_target_binary_codes`)."""
    if staged and tt == "binary" and xprep_r3("te_arrays"):
        var labels = classical_encode_labels(y, run)
        if labels.n != n:
            raise Error(_ROWS)
        return TargetY(TargetInfo("binary", labels.classes, labels.codes, 1, labels.n))
    var target = target_y_admit(y, tt, run)
    var size = target.info.value().size if target.pending == TARGET_Y_READY else target.size
    if size != n:
        raise Error(_ROWS)
    return target^


def target_public_fit(model: PythonObject, values: PythonObject, y: PythonObject, splits: PythonObject,
    entries: PythonObject, run: PythonObject, project: Bool) raises -> PythonObject:
    """fit (`project` False: returns `model`) or fit_transform (returns the cross-fitted encodings) of the public
    TargetEncoder `model` over the door's admitted X record `values`, the target `y` and, from a user cv splitter,
    `splits` = (the int32 fold of each row, n_splits) or None; on the door's image selection `entries` (the
    process's default mode) and route context `run`."""
    var fields = py_fields(model)
    var bt = builtin_types()
    var mode = run["backend_fields"]["_DEFAULT_MODE"]
    var x = prep_record_x(values)
    var n = x.rows
    var d = x.cols
    var tt = String(fields["target_type"])
    # UNPACK, in the door's order: fit_transform's folds words, the target, the rows check, the member's words.
    var staged = project and splits is None
    var cv = 0
    var seed_lo = 0
    var seed_hi = 0
    var shuffle = False
    if staged:
        cv = 5 if fields["cv"] is None else Int(py=py_call_typed(bt[].t_int, fields["cv"]))
        if n < cv:
            raise Error("mojolearn: cv=" + String(cv) + " folds need at least " + String(cv) + " rows")
        var seed = _seed64(fields["random_state"])
        seed_lo = seed[0]
        seed_hi = seed[1]
        shuffle = _truth(fields["shuffle"])
    var target = _target_y(y, tt, staged, n, run)
    var plan = _plan(model, fields, mode, entries, run, staged, cv, seed_lo, seed_hi, shuffle)
    var capture = plan.params[2] != 0.0 and plan.params[PREP_ENC_TAIL_TARGET + 4] < 0.0
    var call = member_new(plan)
    var owner = PythonObject(None)
    var output = model
    var fit_arena = PythonObject(None)
    var storage = PythonObject(None)
    var out_store = PythonObject(None)
    try:
        # RUN 1: the category fit (the C08 program in the door's fit arena), the target's integral test first.
        if capture:
            var fit_words = max(prep_cat_codes_fit_words(n, d, plan.params[3] != 0.0, plan.route.flags), 1)
            fit_arena = xprep_storage(fit_words, run)
            call.dst = MemberMatrix(Int(py=fit_arena[1]), 1, fit_words)
            call.flags |= MEMBER_DST_ARENA
        call.flags |= PREP_TARGET_CATEGORIES
        # THE PER-INPUT PINS (audit lane L6f, orchestrator item 2a): the door's integral test owned the target's
        # words in its program (`_all_integral`), its run kept them resident in a scope; their view is offered.
        var y_pin = PythonObject(None)
        if target.pending != TARGET_Y_READY:
            var f64 = admitted_dtype(target.view, run) == "<f8"
            call.y = MemberMatrix(Int(py=classical_address(target.view)), target.size, 1,
                                  MEMBER_F64 if f64 else MEMBER_F32)
            y_pin = target.view
            if f64:
                # Audit lane A6g (class B, the GIL rule): the door's `_all_integral` (f2ed0dbf1e :2259-2263) copied a
                # float64 target's n x 2 words into a fresh float32-word Array WITH THE GIL HELD and its GIL-released
                # run read that copy, never the caller's words (a float32 one it read in place, as here). The copy
                # is made here again, as the door made it (one O(n) copy per such fit, the door's), and is the record
                # the run reads and pins.
                var words = classical_typed(Python.tuple(target.size * 2), "<f4", run["output_context"])
                unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(words))),
                              src=f32_ptr(Int(py=classical_address(target.view))), count=target.size * 2)
                call.y = MemberMatrix(Int(py=classical_address(words)), target.size, 1, MEMBER_F64)
                y_pin = words
        prep_member_call_pinned(plan, call, MEMBER_OP_FIT, x.x, x.row_index, x.record[1], y_pin, PythonObject(None),
                                run)
        var codes = Int(py=fit_arena[1]) + 4 * Int(call.value) if capture else 0
        # The rest of the door's `_target_info` (its label encoding at the boundary).
        var info = target_y_finish(y, target, call.out_cols == 1, tt, run)
        var continuous = info.kind == "continuous"
        var T = info.T
        var K = len(info.classes) if info.classes is not None else 0
        var folds_kind = TE_FOLDS_GIVEN if splits is not None else (TE_FOLDS_STAGED if staged else TE_FOLDS_NONE)
        var F = Int(py=splits[1]) if splits is not None else (cv if staged else 0)
        var call_words: List[Float64] = [0.0 if continuous else 1.0, Float64(T), Float64(K), Float64(folds_kind),
                                         Float64(F), 1.0 if project else 0.0, 1.0 if capture else 0.0]
        # The categories the first call kept (an unfitted state: PREP_EXPORT_REFUSED), for the target arena.
        var probe = MemberCall(plan.route, call.state)
        var scalars = prep_block_export(plan, probe, MEMBER_BLOCK_SCALARS, PREP_EXPORT_REFUSED)
        var kmax = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars.data)[1])
        var size_view = prep_block_export(plan, probe, PREP_BLOCK_SCALE, PREP_EXPORT_REFUSED)
        var sizes = List[Int](capacity=d)
        var sp = f32_ptr(size_view.data)
        for j in range(size_view.rows * size_view.cols):  # driver-loop: over the per-column category counts
            sizes.append(Int(sp[j]))
        var target_words = n if continuous else Int(py=info.target.size)
        var folds = splits[0] if splits is not None else PythonObject(None)
        var folds_words = Int(py=folds.size) if splits is not None else 0
        var request = prep_target_fit_request(n, d, plan.params, call_words, sizes, max(d * kmax, 1), target_words,
                                              folds_words)
        var arena_words = max(prep_target_fit_dst_words(request, plan.params[3] != 0.0, plan.route.flags), 1)
        # fit_transform's applied block in the image's output region: the door's separate store of that region
        # (`EncProg.run_caps`: `xprep_storage(host)` and `xprep_storage(out_words)`), handed to the member as the
        # destination's table of store addresses (PREP_TARGET_OUT_TABLE): the returned array keeps only its own words.
        var out_words = n * d * T
        var region = project and out_words > 0 and arena_words > out_words and prep_target_in_region(
            n, d, T, plan.route.flags)
        if region:
            arena_words -= out_words
        storage = xprep_storage(arena_words, run)
        if region:
            out_store = xprep_storage(out_words, run)
        # The door's `_take1` of `_enc` was a view of its mapped arena exactly when xprep_take takes its view path
        # (bindings/x_prep_native_owner_door.mojo:82): there the encodings stay in this arena, which the held owner
        # pins, and nothing is copied (audit A6: the member had copied them into the state, a copy the door never made).
        # The storage is a mapped memoryview exactly when xprep_storage maps it (:68, words >= 262144 and R3 "mapped";
        # the arena holds the encodings, so 2^20 encoding words imply the size).
        var enc_words = d * request.cmax * T
        var in_arena = enc_words >= 1048576 and xprep_r3("mapped") and xprep_r3("view")
        # RUN 2: the target program in the door's arena.
        var run_plan = plan.copy()
        for i in range(len(call_words)):  # small-loop(params: the per-call words)
            run_plan.params.append(call_words[i])
        var run_call = member_call_of(run_plan, call.state)
        var table = List[Int]()
        if region:
            table = [Int(py=storage[1]), arena_words, Int(py=out_store[1]), out_words]
            run_call.dst = MemberMatrix(Int(table.unsafe_ptr()), 1, PREP_TARGET_OUT_TABLE_WORDS, MEMBER_I64)
            run_call.flags |= PREP_TARGET_OUT_TABLE
        else:
            run_call.dst = MemberMatrix(Int(py=storage[1]), 1, arena_words)
        run_call.flags |= MEMBER_DST_ARENA | PREP_TARGET_RUN
        if in_arena:
            run_call.flags |= PREP_TARGET_ENC_IN_ARENA
        run_call.y = MemberMatrix(Int(py=classical_address(info.target)), target_words, 1,
                                  MEMBER_F32 if continuous else MEMBER_I32)
        if splits is not None:
            run_call.weights = MemberMatrix(Int(py=classical_address(folds)), folds_words, 1, MEMBER_I32)
        # The target and the given folds as the door's `_target_run` :2407 / :2415 owned them (its run kept them
        # resident in a scope): offered as their pins (audit lane L6f, orchestrator item 2a).
        var folds_pin = folds if splits is not None else PythonObject(None)
        if capture:
            prep_member_call_pinned(run_plan, run_call, MEMBER_OP_FIT, MemberMatrix(codes, n, d), MemberMatrix(),
                                    fit_arena[0], info.target, folds_pin, run)
        else:
            prep_member_call_pinned(run_plan, run_call, MEMBER_OP_FIT, x.x, x.row_index, x.record[1], info.target,
                                    folds_pin, run)
        _ = table^  # read through its address by the FIT above
        var applied = Int(run_call.value)
        var enc_word = run_call.out_cols
        # PACK, in the door's order; then the fit_transform output as the door took it.
        _pack(model, fields, entries, run, plan, call.state, info, mode, owner, storage[0], enc_word, in_arena)
        if project:
            if n * d * T == 0:
                output = classical_wrap_array(py_call(run["array_type"], "f"), Python.tuple(n, d * T), "<f4", "C",
                                              run["output_context"])
            elif region:
                output = xprep_take(out_store[0], 0, n, d * T, run["output_context"])
            else:
                output = xprep_take(storage[0], applied, n, d * T, run["output_context"])
        _ = folds
    except error:
        if owner is None:
            member_free(plan, call)
        raise error^
    if owner is None:
        member_free(plan, call)
    _ = fit_arena  # the C08 codes the target program read live past it
    _ = storage
    _ = out_store
    _ = x^
    return output


def target_public_transform(model: PythonObject, values: PythonObject, run: PythonObject) raises -> PythonObject:
    """transform of the public TargetEncoder `model` over the door's admitted X record `values` (the door checked
    the model is fitted), with the door's `_target_transform` reads in its order."""
    var fields = py_fields(model)
    var x = prep_record_x(values)
    var n = x.rows
    var d = x.cols
    _check_width(model, d)
    var entries = scaler_entries(model, fields["numeric_mode_"], run)
    var T = Int(py=fields["_T"])
    var cmax = Int(py=fields["_cmax"])
    var record = _category_record(model, fields["categories_"], run)
    var enc_field = fields["_enc"]
    var meta_field = fields["_meta"]
    var held = _hold(model, fields, record, entries, run, T, cmax, d,
                     _keys(enc_field, held_field_address(enc_field), meta_field, held_field_address(meta_field)))
    _ = enc_field
    _ = meta_field
    var output = PythonObject(None)
    try:
        if n * d * T == 0:
            output = classical_wrap_array(py_call(run["array_type"], "f"), Python.tuple(n, d * T), "<f4", "C",
                                          run["output_context"])
        else:
            var call = member_call_of(held.plan, held.state)
            var storage = PythonObject(None)
            var region = prep_target_in_region(n, d, T, held.plan.route.flags)
            if region:
                # The door's separate output store of the image's output region (audit A6): the member runs its own
                # host arena and writes the output there; taken at word 0, as the door's store.
                storage = xprep_storage(n * d * T, run)
                call.dst = MemberMatrix(Int(py=storage[1]), n, d * T)
            else:
                # The size words of every fitted column; the encodings of the columns te_apply reads (X's d, or all
                # of a narrower record's: the state the hold found holds exactly these, see `_hold`).
                var fitted_d = len(record[4])
                var arena_words = max(prep_target_dst_words(n, d, T, Int(py=record[6]), fitted_d,
                                                            min(fitted_d, d) * cmax * T,
                                                            2 * T, held.plan.params[4] != 0.0, held.plan.route.flags), 1)
                storage = xprep_storage(arena_words, run)
                call.dst = MemberMatrix(Int(py=storage[1]), 1, arena_words)
                call.flags |= MEMBER_DST_ARENA
            prep_stateless_member_call(held.plan, call, MEMBER_OP_TRANSFORM, x.x, x.row_index, x.record[1], run)
            output = xprep_take(storage[0], 0 if region else Int(call.value), n, d * T, run["output_context"])
            _ = storage
    finally:
        if held.loose:
            var free_call = MemberCall(held.plan.route, held.state)
            member_free(held.plan, free_call)
    _ = held.keeper
    _ = record
    _ = x^
    _ = entries
    return output


def _hold(model: PythonObject, fields: PythonObject, record: PythonObject, entries: PythonObject, run: PythonObject,
    T: Int, cmax: Int, columns: Int, keys: List[Int]) raises -> _TargetHeld:
    """THE HOLD (module docstring): the record's owner when it was made for `entries` and `run` and its keys (THE
    OBJECT FORM, wave 6: [4, then the (address, identity) pairs of `_enc` and `_meta`]) and words are still `keys`
    and `_T` / `_cmax`; else imported once (kept in the record and the held slot, `_enc` / `_meta` re-pointed), or
    for this call only (`loose`). `columns`: X's width (the import keeps the encodings te_apply reads)."""
    var keeper = encode_record_owner(record)
    if keeper is not None:
        var native = keeper.downcast_value_ptr[MemberHeldOwner]()
        if (native[].plan_key is entries and native[].context is run and len(native[].views) == 5
                and native[].views[0] == 4 and native[].views[1] == keys[0] and native[].views[2] == keys[1]
                and native[].views[3] == keys[2] and native[].views[4] == keys[3] and len(native[].words) == 2
                and native[].words[0] == Float64(T) and native[].words[1] == Float64(cmax)):
            # The kind's fixed words only (lane loop-prep): the transform reads word [4]; the member reads its state's.
            return _TargetHeld(encode_held_plan_head(native[].plan, PREP_TARGET_PARAM_COUNT), native[].state, keeper,
                               False)
    var plan = _serving_plan(model, fields, entries, run)
    var state = prep_target_serving_state(record, fields, run, plan, columns)
    var kept = False
    try:
        if member_held_type_ready():
            kept = encode_record_kept(model, record)
    except error:
        # THE SAFETY RULES 4 (wave 7 round 3, R3-PREP): the registry read sits between the import and the keep.
        var free_call = MemberCall(plan.route, state)
        member_free(plan, free_call)
        raise error^
    if kept:
        var owner = PythonObject(None)
        # `_keep_views` frees the state on a raise before its keep; from the keep on the owner frees it.
        _keep_views(model, fields, entries, run, plan, state, T, cmax, owner)
        encode_record_hold(model, record, owner)
        return _TargetHeld(plan^, state, owner, False)
    return _TargetHeld(plan^, state, PythonObject(None), True)
