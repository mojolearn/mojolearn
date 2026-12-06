# SPDX-License-Identifier: Apache-2.0
"""KBinsDiscretizer's PUBLIC adapter (lane pyout-w4h-L6, docs/plans/PYTHON_OUT_OF_CORE.md wave 4): fit and transform
(fit_transform is the door's fit then transform, as before) as UNPACK -> `member_call` -> PACK over the Prep member
kind 8 (core/prep_member.mojo), the one implementation, on THE VIEW HOLD (bindings/member_held_view_door.mojo; recipe:
the lane typed-core-L1 RESULT "Lifetime scheme v2"). The estimator's door (bindings/prep_encode_native_door.mojo
`_fit` / `_transform`) keeps the public lifecycle and X's admission (`xprep_values`, before these) and decides and
computes nothing of its own. inverse_transform (lane pyout-w4i-L6) is the door's `_kbins_inverse` on the member in
the same way (`kbins_public_inverse`).

  UNPACK  the door's image selection (`scaler_entries` on the process's default mode at fit, on `numeric_mode_` at
          transform), the door's admitted X record, the `_kbins_fit` reads (`prep_kbins_admit`: encode, strategy,
          subsample / random_state, n_bins, the route's image words), X's finite scan (`_kbins_finite`), the
          weights as the door admitted them (`_input`, its length check); at transform X's width, the finite scan
          and `encode` per transform as `call.params` [1]; one-hot (and every inverse) the current `n_bins_` entries
          (`kbins_i64_values`, the door's `_i64_values`) past the kind's words under PREP_KBINS_WIDTHS_GIVEN; the
          route admission on the estimator's FIRST fit only (a refit reuses the held plan's member,
          `member_held_route_plan`).
  RUN     one member operation, the GIL released (kind 8 is MEMBER_GIL_DOOR): FIT into a NEW state (the weights'
          `enc_weights_stage`, then `kbins_fit_stage`; a fold's weights are its own rows, PREP_WEIGHTS_OF_ROWS);
          TRANSFORM on the held state in the door's arena (`xprep_storage` of `prep_kbins_dst_arena`) handed as
          `dst` under MEMBER_DST_ARENA: the member runs there and copies nothing; a large one-hot output goes to the
          door's output store through the image's output region; INVERSE_TRANSFORM likewise in the door's
          `_kbins_inverse` arena (`prep_kbins_inverse_dst_arena`), its bad-row refusal in the door's words.
  PACK    the door's `_kbins_fit` attributes in its order: `bin_edges_` (one float32 vector per column, copied as
          the door's `_take1` did), `n_bins_` (int64), `_edges` / `_ne` (VIEWS of the state's CENTER / SCALE blocks),
          `_stride`, `numeric_mode_`, `n_features_in_`; the output as the door took it (`_take2`).

THE BLOCK LIST of KBinsDiscretizer: `_edges` -> CENTER, `_ne` -> SCALE (buffer addresses; a field with no data
address is a MISS, never a refusal); SCALARS [n_features_in_, _stride] (compared). A MISS (no owner: unpickle, clone,
copy; a replaced field or a changed width) imports the fields once (`prep_kbins_state`, serving), holds them and
re-points `_edges` / `_ne` to the new views. Without the owner type loaded (`member_held_type_ready` False) the fit's
blocks are copied out and each transform imports once and frees (the meta callers' loose rule).

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member's program runs X's words on the image.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_balanced import py_item, py_call, py_type, py_setitem, py_fields
from bindings.py_scalars import builtin_types
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    member_held_object_keep, member_held_view_identify, member_held_object_view_head, member_held_key,
    member_held_route_plan,
)
from bindings.member_view_array_pack import member_view_array
from bindings.scaler_lifecycle_native_door import scaler_entries
from bindings.scaler_door_unpack import _input as scaler_input
from bindings.prep_encode_words_unpack import enc_caps, _is_str as enc_is_str, _kbins_finite, kbins_i64_values
from bindings.x_prep_native_owner_door import xprep_take
from core.x_prep_native_owner_run import xprep_r3
from bindings.classical_arrays_door import classical_address, classical_typed, classical_wrap_array
from bindings.member_held_field_unpack import held_field_address
from core.hostptr import f32_ptr
from bindings.member_prep_route_unpack import prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_EXPORT,
    MEMBER_BLOCK_SCALARS,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import (
    PREP_KIND_KBINS, PREP_KBINS_HEADER, PREP_KBINS_ONEHOT, PREP_KBINS_ORDINAL, PREP_BLOCK_CENTER, PREP_BLOCK_SCALE,
    PREP_WEIGHTS_OF_ROWS, PREP_KBINS_WIDTHS_GIVEN, prep_kbins_dst_arena, prep_kbins_inverse_dst_arena,
)
from bindings.member_prep_route_unpack import prep_route_admit, prep_kbins_admit, prep_kbins_state
from bindings.prep_binarizer_public_door import (
    _BinarizerX, prep_record_x, prep_stateless_member_call, prep_member_call_pinned, prep_stateless_dst,
)

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def _plan(model: PythonObject, fields: PythonObject, entries: PythonObject, run: PythonObject,
    serving: Bool) raises -> MemberPlan:
    """The member plan of this estimator's route. A fit reads the parameter words with the door's checks
    (`prep_kbins_admit`, as the door's `_kbins_fit` read them and its capabilities per fit) and, when the estimator's
    held state was made on this image selection and context, keeps that state's resolved member (a refit resolves
    nothing). A serving admission (a transform's miss) reads no fit word: the door's transform read only `encode`
    (the caller sets word 1 per call); word 7 is the program's work region word, as the fit's."""
    var owner = MemberOwner()
    owner.serving = serving
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = PREP_KIND_KBINS
    if serving:
        var prior_serving = member_held_route_plan(model, entries, run)
        var words = List[Float64](length=PREP_KBINS_HEADER, fill=0.0)
        words[0] = Float64(PREP_KIND_KBINS)
        words[7] = 1.0 if xprep_r3("work") else 0.0
        if prior_serving.published:
            var plan = MemberPlan()
            swap(plan, prior_serving.plan)  # moved out of the view: no second copy (SHR-B)
            plan.params = words^
            return plan^
        prep_route_admit(model, entries, run, owner, enc_caps(model, entries), False)
        owner.plan.params = words^
    else:
        _ = prep_kbins_admit(model, fields, run, owner)
        var prior = member_held_route_plan(model, entries, run)
        if prior.published:
            var plan = MemberPlan()
            swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
            plan.params = owner.plan.params.copy()
            return plan^
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _copy_words(address: Int, count: Int, run: PythonObject) raises -> PythonObject:
    # The door's `_take1` of a fitted block (and the loose rule's PACK): its own float32 array of the words, one copy.
    var out = classical_typed(Python.tuple(count), "<f4", run["output_context"])
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(out))), src=f32_ptr(address), count=count)
    _ = out  # keep the Python object alive through the copy above
    return out


def _pack(model: PythonObject, fields: PythonObject, entries: PythonObject, run: PythonObject, plan: MemberPlan,
    state: Int, mode: PythonObject, fit: Bool, mut keeper: PythonObject) raises:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record write) and point `_edges` and `_ne` at
    views of its blocks; `fit`: first `bin_edges_` and `n_bins_`, then those, then the door's other `_kbins_fit`
    attributes, in its order. Without the owner type the blocks are copied out and the caller frees `state`. On a
    failed EXPORT, or a raise before the keep, `state` is freed here. `keeper` receives the owner (THE SAFETY RULES 1,
    wave 7 round 3, R3-PREP: the caller's run on `state` names it after its window)."""
    var call = MemberCall(plan.route, state)
    var output_context = PythonObject(None)
    var d = 0
    var stride = 0
    var edges_address = 0
    var counts_address = 0
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.flags = 0
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        d = Int(scalars[0])
        stride = Int(scalars[1])
        call.block = PREP_BLOCK_CENTER
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        edges_address = call.dst.data
        call.block = PREP_BLOCK_SCALE
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        counts_address = call.dst.data
        # Before the keep, so a raise frees the state (THE SAFETY RULES 4, wave 7 round 3, R3-PREP).
        output_context = py_item(run, "output_context")
        if fit:
            # The door's per-column edges (its `_take1` copies) and n_bins_ (int64), in its order.
            var bin_edges = Python.list()
            var n_bins_ = classical_typed(Python.tuple(d), "<i8", output_context)
            var dest = _I64P(unsafe_from_address=Int(py=classical_address(n_bins_)))
            var ne = f32_ptr(counts_address)
            for j in range(d):  # driver-loop: over the per-column edge counts (feature metadata)
                var count = Int(ne[j])
                _ = py_call(bin_edges.append, _copy_words(edges_address + 4 * j * stride, count, run))
                dest[j] = Int64(count - 1)
                _ = n_bins_  # keep the Python object alive through the native write above
            py_setitem(fields, "bin_edges_", bin_edges)
            py_setitem(fields, "n_bins_", n_bins_)
    except error:
        member_free(plan, call)
        raise error^
    var edges = PythonObject(None)
    var counts = PythonObject(None)
    if member_held_type_ready():
        # THE OBJECT FORM (wave 6): keys `_edges` and `_ne` as (block address, the published view).
        var words: List[Float64] = [Float64(d), Float64(stride)]
        var owner = member_held_object_keep(model, entries, run, entries, plan, state, words^)
        keeper = owner
        edges = member_view_array(owner, edges_address, d * stride, 0, "<f4", output_context)
        counts = member_view_array(owner, counts_address, d, 0, "<f4", output_context)
        var keys = List[Int](capacity=4)
        member_held_key(keys, edges, edges_address)
        member_held_key(keys, counts, counts_address)
        member_held_view_identify(owner, keys, List[Int]())
    else:
        edges = _copy_words(edges_address, d * stride, run)
        counts = _copy_words(counts_address, d, run)
    py_setitem(fields, "_edges", edges)
    py_setitem(fields, "_ne", counts)
    if fit:
        py_setitem(fields, "_stride", stride)
        py_setitem(fields, "numeric_mode_", mode)
        py_setitem(fields, "n_features_in_", d)


def kbins_public_fit(model: PythonObject, values: PythonObject, weight_source: PythonObject,
    run: PythonObject) raises:
    """fit of the public KBinsDiscretizer `model` over the door's admitted X record `values` and `sample_weight`
    (`weight_source`, None when not given) on its route context `run` (the door returns the model, and for
    fit_transform runs `kbins_public_transform` on the same record)."""
    var fields = py_fields(model)
    # UNPACK, in the door's order: the `_kbins_fit` reads (in `_plan`), X's finite scan, the selection on the default
    # mode, the weights as the door admitted them (their length here; nonnegative / not all zero in the member's
    # weights program, in the door's words).
    var mode = run["backend_fields"]["_DEFAULT_MODE"]
    var entries = scaler_entries(model, mode, run)
    var plan = _plan(model, fields, entries, run, False)
    _kbins_finite(values)
    var x = prep_record_x(values)
    var weights = PythonObject(None)
    var weight_rows = 0
    if weight_source is not None:
        weights = scaler_input(weight_source, 1, False, run)
        weight_rows = Int(py=weights.size)
        if weight_rows != x.rows:
            raise Error("mojolearn: sample_weight has " + String(weight_rows) + " entries; X has " + String(x.rows)
                        + " rows")
    var call = member_new(plan)
    try:
        if weight_rows > 0:
            call.weights = MemberMatrix(Int(py=classical_address(weights)), weight_rows, 1)
            # The door's weights are the given X's rows: a fold's own rows, never gathered.
            call.flags |= PREP_WEIGHTS_OF_ROWS
        # RUN: the weights' program, then `kbins_fit_stage` over X. The weights object is offered as their pin (the
        # door owned `_check_weights`' `_input` result in both programs, kept resident in a scope; audit lane L6f,
        # orchestrator item 2a).
        prep_member_call_pinned(plan, call, MEMBER_OP_FIT, x.x, x.row_index, x.record[1], PythonObject(None),
                                weights if weight_rows > 0 else PythonObject(None), run)
    except error:
        member_free(plan, call)
        raise error^
    _ = weights  # the weights' words live past the RUN
    var state = call.state
    # PACK, in the door's `_kbins_fit` order (a raise of the copying PACK frees the state: R3-PREP, RULES 4).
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


def kbins_public_transform(model: PythonObject, values: PythonObject, run: PythonObject) raises -> PythonObject:
    """transform of the public KBinsDiscretizer `model` over the door's admitted X record `values` (the door checked
    the model is fitted), with the door's refusals in its words and order."""
    var fields = py_fields(model)
    var x = prep_record_x(values)
    # UNPACK, in the door's `_kbins_transform` order: X's width, its finite scan, the fitted mode's image, `_stride`,
    # `_edges`, `_ne`, `encode`, one-hot `n_bins_` (lane pyout-w4i-L6: read where the door read it, so a user edit
    # behaves as before).
    var fitted = fields["n_features_in_"]
    var bt = builtin_types()
    if py_type(fitted) is not bt[].t_int or Int(py=fitted) != x.cols:
        raise Error("mojolearn: X has " + String(x.cols) + " features, " + String(py_type(model).__name__) + " was fitted with "
                    + String(py_call(bt[].t_str, fitted)))
    _kbins_finite(values)
    var entries = scaler_entries(model, fields["numeric_mode_"], run)
    var stride = Int(py=fields["_stride"])
    var edges_field = fields["_edges"]
    var counts_field = fields["_ne"]
    var keys = List[Int](capacity=4)
    member_held_key(keys, edges_field, held_field_address(edges_field))
    member_held_key(keys, counts_field, held_field_address(counts_field))
    var encode = fields["encode"]
    var onehot = not (enc_is_str(encode) and String(encode) == "ordinal")
    var words: List[Float64] = [Float64(x.cols), Float64(stride)]
    var held = member_held_object_view_head(model, entries, run, keys, words, PREP_KBINS_HEADER)
    _ = edges_field
    _ = counts_field
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
    var state = held.state
    var keeper = held.keeper
    var loose = False
    if not held.published:
        # A MISS: a serving admission on the fitted mode's image, the fields imported ONCE, then held and `_edges` /
        # `_ne` re-pointed at the new state's views.
        plan = _plan(model, fields, entries, run, True)
        state = prep_kbins_state(fields, run, plan, True)
        if member_held_type_ready():
            _pack(model, fields, entries, run, plan, state, PythonObject(None), False, keeper)
        else:
            loose = True
    # The door's per-transform encode read, as call.params [1], and, one-hot, its n_bins_ read (the widths, all of
    # them summed, as its program laid them out; PREP_KBINS_WIDTHS_GIVEN); `plan` is this call's own copy.
    plan.params[1] = Float64(PREP_KBINS_ONEHOT if onehot else PREP_KBINS_ORDINAL)
    var cols = x.cols
    var blocks = -1
    if onehot:
        var widths = kbins_i64_values(fields["n_bins_"], run)
        blocks = len(widths)
        cols = 0
        for j in range(blocks):  # driver-loop: over the fitted per-column bin counts
            cols += widths[j]
        _with_widths(plan, widths)
    var output = PythonObject(None)
    try:
        if x.rows * cols == 0:
            # The door's `_take2` of no words: an empty block.
            output = classical_wrap_array(py_call(run["array_type"], "f"), Python.tuple(x.rows, cols), "<f4", "C",
                                          run["output_context"])
        else:
            var layout = prep_kbins_dst_arena(x.rows, x.cols, x.cols * stride, x.cols, onehot, cols, plan.route.flags,
                                              blocks)
            var call = member_call_of(plan, state)
            if onehot:
                call.flags |= PREP_KBINS_WIDTHS_GIVEN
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


def _with_widths(mut plan: MemberPlan, widths: List[Int]):
    # The kind's words, then words[8] = m and the caller's current m n_bins_ entries (PREP_KBINS_WIDTHS_GIVEN): one
    # list per call, as the door's `widths` list was.
    var words = List[Float64](capacity=PREP_KBINS_HEADER + len(widths))
    for i in range(PREP_KBINS_HEADER):  # small-loop(params: the kind's fixed words)
        words.append(plan.params[i])
    words[8] = Float64(len(widths))
    for j in range(len(widths)):  # driver-loop: over the per-column bin counts (feature metadata)
        words.append(Float64(widths[j]))
    plan.params = words^


def kbins_public_inverse(model: PythonObject, values: PythonObject, run: PythonObject) raises -> PythonObject:
    """inverse_transform of the public KBinsDiscretizer `model` over the door's admitted X record `values` (the door
    checked the model is fitted), with the door's `_kbins_inverse` refusals in its words and order."""
    var fields = py_fields(model)
    var x = prep_record_x(values)
    # UNPACK, in the door's `_kbins_inverse` order: n_bins_ (its columns), the fitted mode's image, `encode`, X's
    # width (ordinal: n_features_in_; one-hot: the n_bins_ sum), `_edges`, `_stride`.
    var widths = kbins_i64_values(fields["n_bins_"], run)
    var m = len(widths)
    var entries = scaler_entries(model, fields["numeric_mode_"], run)
    var encode = fields["encode"]
    var ordinal = enc_is_str(encode) and String(encode) == "ordinal"
    var fitted = fields["n_features_in_"]
    var bt = builtin_types()
    var features = Int(py=fitted) if py_type(fitted) is bt[].t_int else -1
    if ordinal:
        if features < 0 or features != x.cols:
            raise Error("mojolearn: X has " + String(x.cols) + " features, " + String(py_type(model).__name__) + " was fitted with "
                        + String(py_call(bt[].t_str, fitted)))
    else:
        var total = 0
        for j in range(m):  # driver-loop: over the fitted per-column bin counts
            total += widths[j]
        if x.cols != total:
            raise Error("mojolearn: X has " + String(x.cols) + " columns, expected " + String(total))
    var stride = Int(py=fields["_stride"])
    var edges_field = fields["_edges"]
    var counts_field = fields["_ne"]
    var keys = List[Int](capacity=4)
    member_held_key(keys, edges_field, held_field_address(edges_field))
    member_held_key(keys, counts_field, held_field_address(counts_field))
    var words: List[Float64] = [Float64(features), Float64(stride)]
    var held = member_held_object_view_head(model, entries, run, keys, words, PREP_KBINS_HEADER)
    _ = edges_field
    _ = counts_field
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
    var state = held.state
    var keeper = held.keeper
    var loose = False
    if not held.published:
        # A MISS: a serving admission on the fitted mode's image, the fields imported ONCE, then held and `_edges` /
        # `_ne` re-pointed at the new state's views.
        plan = _plan(model, fields, entries, run, True)
        state = prep_kbins_state(fields, run, plan, True)
        if member_held_type_ready():
            _pack(model, fields, entries, run, plan, state, PythonObject(None), False, keeper)
        else:
            loose = True
    # The door's per-call encode and n_bins_ reads; `plan` is this call's own copy.
    plan.params[1] = Float64(PREP_KBINS_ORDINAL if ordinal else PREP_KBINS_ONEHOT)
    _with_widths(plan, widths)
    var output = PythonObject(None)
    try:
        if x.rows * m == 0:
            # The door's `_take2` of no words: an empty block.
            output = classical_wrap_array(py_call(run["array_type"], "f"), Python.tuple(x.rows, m), "<f4", "C",
                                          run["output_context"])
        else:
            var layout = prep_kbins_inverse_dst_arena(x.rows, x.cols, m, features * stride, ordinal,
                                                      plan.route.flags)
            var call = member_call_of(plan, state)
            call.flags |= PREP_KBINS_WIDTHS_GIVEN
            var dst = prep_stateless_dst(call, layout, x.rows, m, run)
            prep_stateless_member_call(plan, call, MEMBER_OP_INVERSE_TRANSFORM, x.x, x.row_index, x.record[1], run)
            output = xprep_take(dst[0], layout.out, x.rows, m, run["output_context"])
            _ = dst
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    _ = x^
    _ = entries
    return output
