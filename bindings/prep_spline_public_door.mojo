# SPDX-License-Identifier: Apache-2.0
"""SplineTransformer's PUBLIC adapter (lane pyout-w4i-L6, docs/plans/PYTHON_OUT_OF_CORE.md wave 4): fit and transform
(fit_transform is the door's fit then transform, as before; on an image that exports `x_prep_spline_fused` the door's
fused fit_transform, lane pyout-w5-L6: ONE member FIT with the apply stage, in the door's arena) as
UNPACK -> `member_call` -> PACK over the Prep
member kind 9 (core/prep_member.mojo), the one implementation, on THE VIEW HOLD (bindings/member_held_view_door.mojo;
recipe: the lane typed-core-L1 RESULT "Lifetime scheme v2"). The estimator's door
(bindings/prep_encode_native_door.mojo `_fit` / `_transform`) keeps the public lifecycle and X's admission
(`xprep_values`, before these) and decides and computes nothing of its own.

  UNPACK  fit: the door's `_spline_fit` reads (`prep_spline_admit_on`: the parameter checks, extrapolation, degree,
          the knots argument, the image words, on the selection of the process's default mode resolved once
          here), the weights as the door admitted them (`_input`, its length check); the route admission on every
          fit (the door's enc_caps per fit), the member resolved on the estimator's FIRST fit only.
          transform: the door's `_spline_transform` reads in its order (X's width, the fitted mode's image,
          n_features_out_, extrapolation, order, handle_missing, `_knots`, `_nk`, `_k`, include_bias), the image
          words when a refusal reads the column statistics, `_lo` / `_hi` for extrapolation='error'
          (PREP_SPLINE_LIMITS_GIVEN), all per call as `call.params`.
  RUN     one member operation, the GIL released (kind 9 is MEMBER_GIL_DOOR): FIT into a NEW state (the weights'
          `enc_weights_stage`, then `spline_fit_stage`; a fold's weights are its own rows, PREP_WEIGHTS_OF_ROWS;
          the fused fit_transform: the apply stage in the same program, in the door's arena of
          `prep_spline_fit_dst_arena` handed as `dst` under MEMBER_DST_ARENA; zero weights move that layout, and
          the member then refuses the arena before its run and answers their positive count, so the arena is
          sized again at it, as the door sized it after its weights check);
          TRANSFORM on the held state in the door's arena (`xprep_storage` of `prep_spline_dst_arena`) handed as
          `dst` under MEMBER_DST_ARENA (order 'F': MEMBER_DST_F_ORDER, the door's transpose stage): the member runs
          there and copies nothing; a large output goes to the door's output store through the output region.
  PACK    the door's `_spline_fit` attributes in its order: `_knots` (a VIEW of the state's CENTER block; the door's
          `_take1` copy), `bsplines_` (one float32 vector per column, copied as the door's `_take1` did), `_lo`,
          `_hi` (Python floats of the knot words), `_nk`, `_k`, `n_features_out_`, `numeric_mode_`,
          `n_features_in_`; the output as the door took it (`_take2` C order, `_take_f` F order).

THE BLOCK LIST of SplineTransformer: `_knots` -> CENTER (a buffer address; a field with no data address is a MISS,
never a refusal); SCALARS [n_features_in_, _nk, _k, n_features_out_] (compared: the door read them per transform). A
MISS (no owner: unpickle, clone, copy; a replaced `_knots`, a changed word) imports the fields once
(`prep_spline_state`), holds them and re-points `_knots` to the new view. Without the owner type loaded
(`member_held_type_ready` False) the fit's block is copied out and each transform imports once and frees.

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
from bindings.prep_encode_words_unpack import (
    IDN_STATS_BLOCKED, enc_caps, _is_str as enc_is_str, _truth as enc_truth, _spline_fused as enc_spline_fused,
    _extrapolation as enc_extrapolation,
)
from bindings.prep_stateless_words_unpack import _fam as stateless_fam, _take_f
from bindings.x_prep_native_owner_door import xprep_take
from core.x_prep_native_owner_run import xprep_r3
from bindings.classical_arrays_door import classical_address, classical_typed, classical_wrap_array
from bindings.member_held_field_unpack import held_field_address
from core.hostptr import f32_ptr
from bindings.member_prep_route_unpack import prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS,
    MEMBER_DST_F_ORDER, MEMBER_DST_ARENA,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import (
    PREP_KIND_SPLINE, PREP_SPLINE_HEADER, PREP_BLOCK_CENTER, PREP_WEIGHTS_OF_ROWS, PREP_SPLINE_LIMITS_GIVEN,
    PrepDstArena, prep_spline_dst_arena, prep_spline_fit_dst_arena, prep_spline_features,
)
from bindings.member_prep_route_unpack import prep_route_admit, prep_spline_admit_on, prep_spline_state
from bindings.prep_binarizer_public_door import (
    prep_record_x, prep_stateless_member_call, prep_member_call_pinned, prep_stateless_dst,
)


def _plan(model: PythonObject, fields: PythonObject, mode: PythonObject, entries: PythonObject, run: PythonObject,
    serving: Bool) raises -> MemberPlan:
    """The member plan of this estimator's route. A fit reads the parameter words with the door's checks
    (`prep_spline_admit_on`, as the door's `_spline_fit` read them and its capabilities per fit) and, when the
    estimator's held state was made on this image selection and context, keeps that state's resolved member (a refit
    resolves nothing). A serving admission (a transform's miss) reads no fit word: the caller sets the transform's
    words per call."""
    var owner = MemberOwner()
    owner.serving = serving
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = PREP_KIND_SPLINE
    if serving:
        var prior_serving = member_held_route_plan(model, entries, run)
        var words = List[Float64](length=PREP_SPLINE_HEADER, fill=0.0)
        words[0] = Float64(PREP_KIND_SPLINE)
        if prior_serving.published:
            var plan = MemberPlan()
            swap(plan, prior_serving.plan)  # moved out of the view: no second copy (SHR-B)
            plan.params = words^
            return plan^
        prep_route_admit(model, entries, run, owner, enc_caps(model, entries), False)
        owner.plan.params = words^
    else:
        prep_spline_admit_on(model, fields, run, owner, mode, entries)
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
    # The door's `_take1` of fitted words (and the loose rule's PACK): its own float32 array of the words, one copy.
    var out = classical_typed(Python.tuple(count), "<f4", run["output_context"])
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(out))), src=f32_ptr(address), count=count)
    _ = out  # keep the Python object alive through the copy above
    return out


def _pack(model: PythonObject, fields: PythonObject, entries: PythonObject, run: PythonObject, plan: MemberPlan,
    state: Int, mode: PythonObject, fit: Bool, mut keeper: PythonObject) raises:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record write) and point `_knots` at a view of
    its CENTER block; `fit`: the door's `_spline_fit` attributes in its order. Without the owner type the block is
    copied out and the caller frees `state`. On a failed EXPORT (or a raise before the keep) `state` is freed here.
    `keeper` receives the owner (THE SAFETY RULES 1, wave 7 round 3, R3-PREP: the caller's run on `state` names it
    after its window)."""
    var call = MemberCall(plan.route, state)
    var output_context = PythonObject(None)
    var d = 0
    var nk = 0
    var k = 0
    var features = 0
    var knots_address = 0
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.flags = 0
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        d = Int(scalars[0])
        nk = Int(scalars[1])
        k = Int(scalars[2])
        features = Int(scalars[3])
        call.block = PREP_BLOCK_CENTER
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        knots_address = call.dst.data
        output_context = py_item(run, "output_context")  # before the keep (THE SAFETY RULES 4)
    except error:
        member_free(plan, call)
        raise error^
    var wd = nk + 2 * k
    var knots = PythonObject(None)
    if member_held_type_ready():
        # THE OBJECT FORM (wave 6): key `_knots` as (block address, the published view).
        var words: List[Float64] = [Float64(d), Float64(nk), Float64(k), Float64(features)]
        var owner = member_held_object_keep(model, entries, run, entries, plan, state, words^)
        keeper = owner
        knots = member_view_array(owner, knots_address, d * wd, 0, "<f4", output_context)
        var keys = List[Int](capacity=2)
        member_held_key(keys, knots, knots_address)
        member_held_view_identify(owner, keys, List[Int]())
    else:
        knots = _copy_words(knots_address, d * wd, run)
    py_setitem(fields, "_knots", knots)
    if not fit:
        return
    # The door's per-column knots (its `_take1` copies) and knot limits (Python floats of the float32 words).
    var bsplines = Python.list()
    var lows = Python.list()
    var highs = Python.list()
    var words = f32_ptr(knots_address)
    for c in range(d):  # driver-loop: per-column fitted spline knots (feature count)
        _ = py_call(bsplines.append, _copy_words(knots_address + 4 * c * wd, wd, run))
        _ = py_call(lows.append, PythonObject(Float64(words[c * wd + k])))
        _ = py_call(highs.append, PythonObject(Float64(words[c * wd + k + nk - 1])))
    py_setitem(fields, "bsplines_", bsplines)
    py_setitem(fields, "_lo", lows)
    py_setitem(fields, "_hi", highs)
    py_setitem(fields, "_nk", nk)
    py_setitem(fields, "_k", k)
    py_setitem(fields, "n_features_out_", features)
    py_setitem(fields, "numeric_mode_", mode)
    py_setitem(fields, "n_features_in_", d)
    _ = knots


def spline_public_fit(model: PythonObject, values: PythonObject, weight_source: PythonObject,
    run: PythonObject, project: Bool) raises -> PythonObject:
    """fit (`project` False: returns None; the door returns the model and, for a fit_transform off the fused route,
    runs `spline_public_transform` on the same record) or the FUSED fit_transform (`project` True: the door's
    `_spline_fit(fuse=True)` on an image with the fused route, extrapolation not 'error', order 'C'; returns the
    applied training rows) of the public SplineTransformer `model` over the door's admitted X record `values` and
    `sample_weight` (`weight_source`, None when not given) on its route context `run`. The fused route is ONE
    program (the knots and the apply) in ONE arena, the door's own storage of its layout
    (`prep_spline_fit_dst_arena`, handed as `dst` under MEMBER_DST_ARENA), taken with the door's `xprep_take`: no
    second copy."""
    var fields = py_fields(model)
    # UNPACK, in the door's order: the parameter reads (in `_plan`), the selection on the default mode, the weights
    # as the door admitted them (their length here; nonnegative / not all zero in the member's weights program).
    var mode = run["backend_fields"]["_DEFAULT_MODE"]
    var entries = scaler_entries(model, mode, run)
    var plan = _plan(model, fields, mode, entries, run, False)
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
    var dst = PythonObject(None)
    var layout = PrepDstArena(0, 0)
    var features = 0
    try:
        if weight_rows > 0:
            call.weights = MemberMatrix(Int(py=classical_address(weights)), weight_rows, 1)
            # The door's weights are the given X's rows: a fold's own rows, never gathered.
            call.flags |= PREP_WEIGHTS_OF_ROWS
        if project:
            # The door's arena of the fused program (or, in the image's output region, its output store), sized as
            # if every weight were positive.
            features = prep_spline_features(plan.params, x.cols)
            layout = prep_spline_fit_dst_arena(plan.params, x.rows, x.cols, weight_rows > 0, x.rows,
                plan.route.flags)
            dst = prep_stateless_dst(call, layout, x.rows, features, run)
            call.fit_output = MEMBER_OP_TRANSFORM
        # RUN: the weights' program, then `spline_fit_stage` over X (with the apply stage when fused; the
        # missing-value refusal in the door's words).
        # The weights object is offered as their pin (the door owned `_check_weights`' `_input` result, kept
        # resident in a scope; audit lane L6f, orchestrator item 2a).
        var weights_pin = weights if weight_rows > 0 else PythonObject(None)
        try:
            prep_member_call_pinned(plan, call, MEMBER_OP_FIT, x.x, x.row_index, x.record[1], PythonObject(None),
                                    weights_pin, run)
        except error:
            # Zero weights move the fused program's layout (uniform knots gather the positive-weight rows first):
            # the member refused the arena before its run and answered the weights' positive count. The door sized
            # its arena after its weights check: the arena is sized at that count and the fit runs once more in it,
            # without the weights program (the refused state keeps the checked count for the same weights; audit
            # A6). Left against the door: the first, unused storage (lazily mapped when large) and a program build.
            var positive = Int(call.value)
            if not (project and layout.words > 0 and positive > 0 and positive < x.rows):
                raise error^
            layout = prep_spline_fit_dst_arena(plan.params, x.rows, x.cols, True, positive, plan.route.flags)
            call.flags &= ~MEMBER_DST_ARENA
            call.value = 0.0
            dst = prep_stateless_dst(call, layout, x.rows, features, run)
            prep_member_call_pinned(plan, call, MEMBER_OP_FIT, x.x, x.row_index, x.record[1], PythonObject(None),
                                    weights_pin, run)
    except error:
        member_free(plan, call)
        raise error^
    _ = weights  # the weights' words live past the RUN
    var state = call.state
    # PACK, in the door's `_spline_fit` order, then (fused) its `_take2` of the applied block. A raise of the
    # copying PACK frees the state (wave 7 round 3, R3-PREP; THE SAFETY RULES 4).
    var keeper = PythonObject(None)
    try:
        _pack(model, fields, entries, run, plan, state, mode, True, keeper)
    finally:
        if not member_held_type_ready():
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    var output = PythonObject(None)
    if project:
        if x.rows * features == 0:
            # The door's `_take2` of no words: an empty C-order block.
            output = classical_wrap_array(py_call(run["array_type"], "f"), Python.tuple(x.rows, features), "<f4", "C",
                                          run["output_context"])
        else:
            output = xprep_take(dst[0], layout.out, x.rows, features, run["output_context"])
    _ = dst
    _ = x^
    _ = entries
    return output


def spline_public_transform(model: PythonObject, values: PythonObject, run: PythonObject) raises -> PythonObject:
    """transform of the public SplineTransformer `model` over the door's admitted X record `values` (the door checked
    the model is fitted), with the door's refusals in its words and order."""
    var fields = py_fields(model)
    var x = prep_record_x(values)
    # UNPACK, in the door's `_spline_transform` order.
    var fitted = fields["n_features_in_"]
    var bt = builtin_types()
    if py_type(fitted) is not bt[].t_int or Int(py=fitted) != x.cols:
        raise Error("mojolearn: X has " + String(x.cols) + " features, " + String(py_type(model).__name__) + " was fitted with "
                    + String(py_call(bt[].t_str, fitted)))
    var mode = fields["numeric_mode_"]
    var entries = scaler_entries(model, mode, run)
    var features = Int(py=fields["n_features_out_"])
    var extrap_field = fields["extrapolation"]
    var extrap = enc_extrapolation(extrap_field)
    var order = fields["order"]
    var fortran = enc_is_str(order) and String(order) == "F"
    var missing = fields["handle_missing"]
    var missing_error = enc_is_str(missing) and String(missing) == "error"
    var extrap_error = enc_is_str(extrap_field) and String(extrap_field) == "error"
    var check = extrap_error or missing_error
    var knots_field = fields["_knots"]
    var knots_address = held_field_address(knots_field)
    var nk = Int(py=fields["_nk"])
    var k = Int(py=fields["_k"])
    var bias = enc_truth(fields["include_bias"])
    var keys = List[Int](capacity=2)
    member_held_key(keys, knots_field, knots_address)
    var words: List[Float64] = [Float64(x.cols), Float64(nk), Float64(k), Float64(features)]
    var held = member_held_object_view_head(model, entries, run, keys, words, 0)  # params rebuilt below
    _ = knots_field
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
    var state = held.state
    var keeper = held.keeper
    var loose = False
    if not held.published:
        # A MISS: a serving admission on the fitted mode's image, the fields imported ONCE, then held and `_knots`
        # re-pointed at the new state's view.
        plan = _plan(model, fields, mode, entries, run, True)
        state = prep_spline_state(fields, run, plan)
        if member_held_type_ready():
            _pack(model, fields, entries, run, plan, state, PythonObject(None), False, keeper)
        else:
            loose = True
    # The door's per-transform reads as the kind's words; `plan` is this call's own copy.
    var params = List[Float64](length=PREP_SPLINE_HEADER, fill=0.0)
    params[0] = Float64(PREP_KIND_SPLINE)
    params[4] = Float64(extrap)
    params[5] = 1.0 if extrap_error else 0.0
    params[6] = 1.0 if missing_error else 0.0
    params[7] = 1.0 if bias else 0.0
    if check:
        # The door's `_spline_fused` / `_fam` reads on the fitted mode's image (only when a refusal reads the
        # column statistics).
        params[8] = 1.0 if enc_spline_fused(mode, entries) else 0.0
        params[9] = 1.0 if (stateless_fam(mode, entries) & IDN_STATS_BLOCKED) != 0 else 0.0
    params[10] = 1.0 if xprep_r3("work") else 0.0
    params[11] = 1.0 if fortran else 0.0
    if extrap_error:
        # The door's `_lo` / `_hi` reads (its extrapolation refusal), as float words past the kind's words.
        var lows = fields["_lo"]
        var highs = fields["_hi"]
        for j in range(x.cols):  # driver-loop: over the per-column knot limits (feature metadata)
            params.append(Float64(py=lows[j]))
        for j in range(x.cols):  # driver-loop: over the per-column knot limits (feature metadata)
            params.append(Float64(py=highs[j]))
    var blocked = params[8] != 0.0 or params[9] != 0.0
    var work_on = params[10] != 0.0
    plan.params = params^
    var output = PythonObject(None)
    try:
        if x.rows * features == 0:
            # The door's empty block (order 'F' or C, as it returned it).
            output = classical_wrap_array(py_call(run["array_type"], "f"), Python.tuple(x.rows, features), "<f4",
                                          "F" if fortran else "C", run["output_context"])
        else:
            var call = member_call_of(plan, state)
            var layout = prep_spline_dst_arena(x.rows, x.cols, x.cols * (nk + 2 * k), features, check,
                blocked, work_on, fortran, plan.route.flags)
            if fortran:
                call.flags |= MEMBER_DST_F_ORDER
            if extrap_error:
                call.flags |= PREP_SPLINE_LIMITS_GIVEN
            var dst = prep_stateless_dst(call, layout, x.rows, features, run)
            prep_stateless_member_call(plan, call, MEMBER_OP_TRANSFORM, x.x, x.row_index, x.record[1], run)
            if fortran:
                output = _take_f(dst[0], layout.out, x.rows, features, run)
            else:
                output = xprep_take(dst[0], layout.out, x.rows, features, run["output_context"])
            _ = dst
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    _ = x^
    _ = entries
    return output
