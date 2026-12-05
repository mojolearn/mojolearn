# SPDX-License-Identifier: Apache-2.0
"""SimpleImputer's PUBLIC adapter (lane pyout-w4g-L6, docs/plans/PYTHON_OUT_OF_CORE.md wave 4): fit and transform
(fit_transform is the door's fit then transform, as before) as UNPACK -> `member_call` -> PACK over the Prep member
kind 7 (core/prep_member.mojo), the one implementation, on THE VIEW HOLD (bindings/member_held_view_door.mojo; recipe:
the lane typed-core-L1 RESULT "Lifetime scheme v2"). The estimator's door (bindings/prep_encode_native_door.mojo
`_fit` / `_transform`) keeps the public lifecycle and X's admission (`xprep_values`, before these) and decides and
computes nothing of its own.

  UNPACK  the door's image selection (`scaler_entries` on the process's default mode at fit, on `numeric_mode_` at
          transform), the door's admitted X record, the `_imputer_fit` checks and reads in its order
          (`prep_imputer_words`), its transform reads in its order (X's width, `_keep`, `_indicator`,
          `missing_values` per transform as `call.params` [2], [3], `_fill`); the route admission on the estimator's
          FIRST fit only: a refit reuses the held plan (`member_held_route_plan`).
  RUN     one member operation, the GIL released (kind 7 is MEMBER_GIL_DOOR: the door released it around its
          transport): FIT into a NEW state (`imputer_fit_stage`, the kept and indicator columns); TRANSFORM on the
          held state in the door's arena (`xprep_storage` of its layout, `prep_imputer_dst_arena`) handed as `dst`
          under MEMBER_DST_ARENA: the member runs there and copies nothing; a large output goes to the door's output
          store through the image's output region.
  PACK    the door's `_imputer_fit` attributes in its order: `statistics_` (a VIEW of the state's CENTER block),
          `_fill` (the same object when the state shares it, else a view of SCALE), `_keep`, `_indicator` (Python
          int lists of the EXTRA / ANCHOR words, as the door built them), `numeric_mode_`, `n_features_in_`; the
          output as the door took it (`_take2`: `xprep_take` at the layout's output word, an empty block for no
          output words).

THE BLOCK LIST of SimpleImputer: `_fill` -> the buffer address of its block (CENTER when shared, else SCALE);
`_keep`, `_indicator` -> their list objects' identities (the door re-read the lists per transform; a replaced list is
a MISS; a list changed in place is not seen, as an Array's words changed in place are not); SCALARS [n_features_in_]
(compared). A MISS (no owner: unpickle, clone, copy; a replaced field or a changed width) imports the fields once
(`prep_imputer_state`), holds them and re-points `statistics_` / `_fill` to the new views. Without the owner type
loaded (`member_held_type_ready` False) the fit's blocks are copied out and each transform imports once and frees
(the meta callers' loose rule).

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member's program runs X's words on the image.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_balanced import py_item, py_call, py_type, py_setitem, py_fields
from bindings.py_scalars import builtin_types
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    member_held_object_keep, member_held_view_identify, member_held_object_view, member_held_key,
    member_held_route_plan,
)
from bindings.member_view_array_pack import member_view_array
from bindings.scaler_lifecycle_native_door import scaler_entries
from bindings.prep_encode_words_unpack import enc_caps, _missing_mark as enc_missing_mark
from bindings.x_prep_native_owner_door import xprep_take
from bindings.x_prep_native_owner_run import xprep_r3
from bindings.classical_arrays_door import classical_address, classical_typed, classical_wrap_array
from providers.python.member_held_field_unpack import held_field_address
from core.hostptr import f32_ptr
from providers.python.member_prep_route_unpack import prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, member_call, member_call_of, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import (
    PREP_KIND_IMPUTER, PREP_IMPUTER_PARAM_COUNT, PREP_BLOCK_CENTER, PREP_BLOCK_SCALE, PREP_BLOCK_EXTRA,
    PREP_BLOCK_ANCHOR, prep_imputer_dst_arena,
)
from providers.python.member_prep_route_unpack import prep_route_admit, prep_imputer_words, prep_imputer_state
from providers.python.prep_binarizer_public_door import (
    _BinarizerX, prep_record_x, prep_stateless_member_call, prep_stateless_dst,
)


def _plan(model: PythonObject, fields: PythonObject, mode: PythonObject, entries: PythonObject, run: PythonObject,
    serving: Bool) raises -> MemberPlan:
    """The member plan of this estimator's route: the one its held state was made with on this image selection and
    context (a refit resolves nothing; the parameter words are read again with the door's checks, as the door's
    `_imputer_fit` read them per fit), else admitted and resolved ONCE here. A serving admission (a transform's miss)
    reads no fit word: the door's transform read only `missing_values` (the caller sets words 2 and 3 per call)."""
    var prior = member_held_route_plan(model, entries, run)
    if prior.published:
        var plan = MemberPlan()
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        if not serving:
            plan.params = prep_imputer_words(fields, mode, entries, run)
        return plan^
    var owner = MemberOwner()
    owner.serving = serving
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = PREP_KIND_IMPUTER
    var words = List[Float64](length=PREP_IMPUTER_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_IMPUTER)
    words[9] = 1.0 if xprep_r3("work") else 0.0  # the transform program's work region word, as the fit's
    if not serving:
        words = prep_imputer_words(fields, mode, entries, run)
    prep_route_admit(model, entries, run, owner, enc_caps(model, entries), False)
    owner.plan.params = words^
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _int_list(address: Int, count: Int) raises -> PythonObject:
    # The door's `_int_list` of a fitted index block (float32 words of column numbers).
    var out = Python.list()
    var words = f32_ptr(address)
    for i in range(count):  # driver-loop: over fitted per-column metadata
        _ = py_call(out.append, PythonObject(Int(words[i])))
    return out


def _copy_words(address: Int, count: Int, run: PythonObject) raises -> PythonObject:
    # The loose rule's PACK (no owner type): the door's own float32 array of the words, one copy.
    var out = classical_typed(Python.tuple(count), "<f4", run["output_context"])
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(out))), src=f32_ptr(address), count=count)
    _ = out  # keep the Python object alive through the copy above
    return out


def _pack(model: PythonObject, fields: PythonObject, entries: PythonObject, run: PythonObject, plan: MemberPlan,
    state: Int, mode: PythonObject, fit: Bool, mut keeper: PythonObject) raises:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record write) and point `statistics_` and
    `_fill` at views of its blocks; `fit`: also `_keep`, `_indicator` and the door's other `_imputer_fit` attributes,
    in its order (a miss keeps the lists it imported from). Without the owner type the blocks are copied out and the
    caller frees `state`. On a failed EXPORT (or a raise before the keep) `state` is freed here. `keeper` receives
    the owner (THE SAFETY RULES 1, wave 7 round 3, R3-PREP: the caller's run on `state` names it after its window)."""
    var call = MemberCall(plan.route, state)
    var keep = PythonObject(None)
    var indicator = PythonObject(None)
    var output_context = PythonObject(None)
    var d = 0
    var shared = False
    var stats_address = 0
    var stats_kept = False
    var fill_address = 0
    var keep_address = 0
    var keep_count = 0
    var ind_address = 0
    var ind_count = 0
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.flags = 0
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        d = Int(scalars[0])
        shared = scalars[1] != 0.0
        call.block = PREP_BLOCK_CENTER
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        stats_address = call.dst.data
        # An empty statistics_ block: a serving miss imported an unusable statistics_ (the door's transform never
        # read it), and the field is left as it was.
        stats_kept = call.dst.rows * call.dst.cols == 0
        call.block = PREP_BLOCK_SCALE
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        fill_address = stats_address if shared else call.dst.data
        call.block = PREP_BLOCK_EXTRA
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        keep_address = call.dst.data
        keep_count = call.dst.rows * call.dst.cols
        call.block = PREP_BLOCK_ANCHOR
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        ind_address = call.dst.data
        ind_count = call.dst.rows * call.dst.cols
        # before the keep (THE SAFETY RULES 4, wave 7 round 3, R3-PREP)
        keep = fields["_keep"] if not fit else _int_list(keep_address, keep_count)
        indicator = fields["_indicator"] if not fit else _int_list(ind_address, ind_count)
        output_context = py_item(run, "output_context")
    except error:
        member_free(plan, call)
        raise error^
    var statistics = PythonObject(None)
    var fill = PythonObject(None)
    if member_held_type_ready():
        var words: List[Float64] = [Float64(d)]
        # THE OBJECT FORM (wave 6): `_fill` keyed by (block address, the published view); `_keep` / `_indicator` by
        # (0, identity) (recipe case (b): the user-visible lists are kept as they are, so the owner PINS both: while
        # the owner lives no other object can take either identity). The lists hold plain ints, never a view of this
        # owner (no reference cycle).
        var owner = member_held_object_keep(model, entries, run, Python.tuple(entries, keep, indicator), plan, state,
                                            words^)
        keeper = owner
        if not stats_kept:
            statistics = member_view_array(owner, stats_address, d, 0, "<f4", output_context)
        fill = statistics if shared else member_view_array(owner, fill_address, d, 0, "<f4", output_context)
        var keys = List[Int](capacity=6)
        member_held_key(keys, fill, fill_address)
        member_held_key(keys, keep, 0)
        member_held_key(keys, indicator, 0)
        member_held_view_identify(owner, keys, List[Int]())
    else:
        if not stats_kept:
            statistics = _copy_words(stats_address, d, run)
        fill = statistics if shared else _copy_words(fill_address, d, run)
    if not stats_kept:
        py_setitem(fields, "statistics_", statistics)
    py_setitem(fields, "_fill", fill)
    if fit:
        py_setitem(fields, "_keep", keep)
        py_setitem(fields, "_indicator", indicator)
        py_setitem(fields, "numeric_mode_", mode)
        py_setitem(fields, "n_features_in_", d)


def imputer_public_fit(model: PythonObject, values: PythonObject, run: PythonObject) raises:
    """fit of the public SimpleImputer `model` over the door's admitted X record `values` on its route context
    `run` (the door returns the model, and for fit_transform runs `imputer_public_transform` on the same record)."""
    var fields = py_fields(model)
    # UNPACK, in the door's order: the `_imputer_fit` checks and reads (in `_plan`), the selection on the default mode.
    var mode = run["backend_fields"]["_DEFAULT_MODE"]
    var entries = scaler_entries(model, mode, run)
    var x = prep_record_x(values)
    var plan = _plan(model, fields, mode, entries, run, False)
    var call = member_new(plan)
    try:
        # RUN: `imputer_fit_stage` over X.
        prep_stateless_member_call(plan, call, MEMBER_OP_FIT, x.x, x.row_index, x.record[1], run)
    except error:
        member_free(plan, call)
        raise error^
    var state = call.state
    # PACK, in the door's `_imputer_fit` order (a raise of the copying PACK frees the state: R3-PREP, RULES 4).
    var keeper = PythonObject(None)
    try:
        _pack(model, fields, entries, run, plan, state, mode, True, keeper)
    finally:
        if not member_held_type_ready():
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    _ = x^
    _ = entries


def imputer_public_transform(model: PythonObject, values: PythonObject, run: PythonObject) raises -> PythonObject:
    """transform of the public SimpleImputer `model` over the door's admitted X record `values` (the door checked
    the model is fitted), with the door's refusals in its words and order."""
    var fields = py_fields(model)
    var x = prep_record_x(values)
    # UNPACK, in the door's `_imputer_transform` order: X's width, the fitted mode's image, the fitted lists,
    # missing_values, `_fill`. The class name is read in the refusal only, as the door's `_check_width` (R1-PREP).
    var fitted = fields["n_features_in_"]
    var bt = builtin_types()
    if py_type(fitted) is not bt[].t_int or Int(py=fitted) != x.cols:
        raise Error("mojolearn: X has " + String(x.cols) + " features, " + String(py_type(model).__name__)
                    + " was fitted with "
                    + String(py_call(bt[].t_str, fitted)))
    var entries = scaler_entries(model, fields["numeric_mode_"], run)
    var keep = fields["_keep"]
    var indicator = fields["_indicator"]
    var kept = len(keep)
    var indicators = len(indicator)
    var cols = kept + indicators
    var mark = enc_missing_mark(fields["missing_values"])
    var fill = fields["_fill"]
    var keys = List[Int](capacity=6)
    member_held_key(keys, fill, held_field_address(fill))
    member_held_key(keys, keep, 0)
    member_held_key(keys, indicator, 0)
    var words: List[Float64] = [Float64(x.cols)]
    var held = member_held_object_view(model, entries, run, keys, words)
    _ = fill
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
    var state = held.state
    var keeper = held.keeper
    var loose = False
    if not held.published:
        # A MISS: a serving admission on the fitted mode's image, the fields imported ONCE, then held and
        # `statistics_` / `_fill` re-pointed at the new state's views.
        plan = _plan(model, fields, fields["numeric_mode_"], entries, run, True)
        state = prep_imputer_state(fields, run, plan, True)
        if member_held_type_ready():
            _pack(model, fields, entries, run, plan, state, PythonObject(None), False, keeper)
        else:
            loose = True
    # The door's per-transform missing_values read, as call.params [2], [3]; `plan` is this call's own copy.
    plan.params[2] = 1.0 if mark[0] else 0.0
    plan.params[3] = mark[1]
    var output = PythonObject(None)
    try:
        if x.rows * cols == 0:
            # The door's `_take2` of no words: an empty block.
            output = classical_wrap_array(py_call(run["array_type"], "f"), Python.tuple(x.rows, cols), "<f4", "C",
                                          run["output_context"])
        else:
            var layout = prep_imputer_dst_arena(x.rows, x.cols, mark[0], x.cols, kept, indicators, plan.route.flags)
            var call = member_call_of(plan, state)
            var dst = prep_stateless_dst(call, layout, x.rows, cols, run)
            prep_stateless_member_call(plan, call, MEMBER_OP_TRANSFORM, x.x, x.row_index, x.record[1], run)
            output = xprep_take(dst[0], layout.out, x.rows, cols, run["output_context"])
            _ = dst
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    _ = x^
    _ = entries
    return output
