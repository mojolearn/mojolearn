# SPDX-License-Identifier: Apache-2.0
"""The public door of the recurrent estimators (RNNRegressor, RNNClassifier,
LSTMRegressor, LSTMClassifier, GRURegressor, GRUClassifier) on their
member (sequence/sequence_member.mojo, MEMBER_FIT_OPTIONS): UNPACK -> the
recurrent member -> PACK on the view hold (bindings/member_held_view_door.mojo).

  * fit / partial_fit (`_rnn_fit_op`, the array form): the door's own
    admission, word for word (X, lengths, target, validation data, sample
    and class weights, initial states, warm start, the optimizer block of
    partial_fit), then NEW (+ IMPORT of the start parameters and optimizer
    block) + FIT / PARTIAL_FIT under MEMBER_FIT_OPTIONS, GIL released, as the
    door released it around RNN_FIT. PACK: `params_` is a read-only view of
    the state's parameter block (the state is the model's hold);
    `loss_curve_`, `validation_loss_`, `_optimizer_state_` are writable
    views of the state's blocks (writable as the door's fresh arrays were);
    `fit_loop_` from the loop block.
  * fit(source=) / partial_fit(source=) (`_rnn_public_fit_source`): the
    door's own admission of the BatchSource handle, then the member's
    streamed FIT / PARTIAL_FIT (the source by its native address, read in
    place by the training image), PACK on the same hold.
  * predict / predict_proba / hidden_sequence / step: the held state's
    member PREDICT (regressor) or PREDICT_PROBA (classifier scores, argmaxed
    here as before) with the call's option words; a miss (a loaded, cloned
    or streamed model, an edited params_) imports `params_` once and points
    `params_` at the new state's view.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.memory import unsafe_memcpy
from bindings.py_balanced import py_fields, py_type, py_contains, py_get, py_item, py_setitem, py_call
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.classical_arrays_door import classical_address
from bindings.member_view_array_pack import member_view_array
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view,
)
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_owner_unpack import MemberOwner
from bindings.fit_loop_pack import fit_loop_pack
from bindings.admitted_sequence_door import admit_nd_f32
from bindings.xseq_keys_unpack import (
    xseq_keys, XSEQ_OPN_RNN_FIT, XSEQ_OPN_RNN_HIDDEN_SEQUENCE, XSEQ_OPN_RNN_PREDICT_PROBA,
)
from bindings.xseq_native_common_door import (
    xseq_route, XseqRoute, xseq_input, xseq_zeros, xseq_addr, xseq_f32p, xseq_reshape, xseq_int, xseq_truth,
)
from bindings.xseq_neural_native_door import (
    _attr, _arg, _field, _rnn_x, _rnn_cell, _rnn_lengths, _rnn_lengths_address, _rnn_fit_lengths, _rnn_side,
    _rnn_target, _rnn_f32, _rnn_state_arg, _rnn_c0_check, _rnn_class_weights, _eq,
    _rnn_predict_options_of, rnn_field_options, RnnFieldOptions, xseq_readonly_view, xseq_argmax, xseq_take,
)
from bindings.xseq_native_common_door import xseq_zeros_i64
from autograd.batch_source import (
    BS_FIELD_STEPS, BS_FIELD_TARGETS, SOURCE_PART_WORDS, batch_source_class_scan, RNN_STREAM_BALANCED,
    RNN_STREAM_MONITOR_WORDS, batch_source_fit_words, batch_source_part_of, program_training_source_refuse,
    source_part_load,
)
from providers.python.batch_source_pyapi_door import (
    batch_source_spec, batch_source_position_out, batch_source_hold, BS_DOOR_RECURRENT,
)
from providers.python.autograd_program_arrays_pyapi_door import is_integer_input
from providers.python.xseq_public_lifecycle_pyapi_door import xseq_public_labels, xseq_private_input
from providers.python.member_sequence_boundary_door import (
    sequence_admit_as, sequence_fit_seed, sequence_fit_admit_public, sequence_fit_rates_public,
)
from bindings.classical_attributes_door import classical_connect_numpy
from core.member_families import MEMBER_FAMILY_SEQUENCE
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_EXPORT,
    MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE, MEMBER_F64,
    MEMBER_FIT_OPTIONS,
)
from sequence.xseq_neural_run import (
    xseq_run_rnn_dims_check, xseq_run_rnn_param_count_dirs, RNN_REVIEW_SABOTAGE_LENGTHS_DEVICE,
    RNN_REVIEW_SABOTAGE_LENGTHS_HOST, RNN_REVIEW_SABOTAGE_PADDING_DEVICE, RNN_REVIEW_SABOTAGE_PADDING_HOST,
)

# The member's option blocks (sequence/sequence_member.mojo).
comptime _RNN_CURVE = MEMBER_BLOCK_FAMILY + 1
comptime _RNN_VCURVE = MEMBER_BLOCK_FAMILY + 2
comptime _RNN_OPT = MEMBER_BLOCK_FAMILY + 3
comptime _RNN_STREAM = MEMBER_BLOCK_FAMILY + 4
comptime _RNN_LOOP = MEMBER_BLOCK_FAMILY + 4096
comptime _XI64P = MutPointer[Int64, MutUntrackedOrigin]
# The public predict's option words (sequence/sequence_member.mojo `_PREDICT_WORDS`, the count its
# `_forward_options` / `_predict_options` require).
comptime _RNN_PREDICT_WORDS = 11


def _flag(value: Bool) -> Float64:
    return 1.0 if value else 0.0


def _address(value: PythonObject) raises -> Float64:
    """A lent float32 buffer's address as an option word, 0 for None."""
    if value is None:
        return 0.0
    return Float64(Int(py=xseq_addr(value)))


def _rnn_owner(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    route: XseqRoute) raises -> MemberOwner:
    """UNPACK of the predict's import (a miss): the admission on the route
    the caller resolved, reading only what the old predict read
    (`sequence_admit_as(predict_only=True)`, audit A7 wave 5), and the
    member entry: the held state's when made for this route, else resolved
    once. The fits admit through `_rnn_fit_owner`."""
    var owner = MemberOwner()
    sequence_admit_as(model, fields, kind, context, route, owner, True)
    owner.plan.family = MEMBER_FAMILY_SEQUENCE
    owner.plan.kind = kind
    var prior = member_held_route_plan(model, route.owner, context)
    if prior.published:
        owner.plan.member = prior.plan.member
    else:
        owner.plan.member = member_resolve_family(MEMBER_FAMILY_SEQUENCE, owner.plan.route)
    return owner^


def _rnn_fit_owner(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject, route: XseqRoute,
    cell: Int, hidden: Int, layers: Int, seed: List[Float64], partial: Bool, streamed: Bool) raises -> MemberOwner:
    """UNPACK of a public fit (array or streamed): `sequence_fit_admit_public`
    (the settings after the warm params_, in the old public order; the
    caller read the seed before them and reads the rates after the kept
    optimizer block) and the member entry, as `_rnn_owner`: the held
    state's when made for this route, else resolved once."""
    var owner = MemberOwner()
    sequence_fit_admit_public(fields, kind, context, route, owner, cell, hidden, layers, seed, partial, streamed)
    owner.plan.family = MEMBER_FAMILY_SEQUENCE
    owner.plan.kind = kind
    var prior = member_held_route_plan(model, route.owner, context)
    if prior.published:
        owner.plan.member = prior.plan.member
    else:
        owner.plan.member = member_resolve_family(MEMBER_FAMILY_SEQUENCE, owner.plan.route)
    return owner^


def _rnn_words(fields: PythonObject) raises -> List[Float64]:
    """The fitted fields a held state must still agree with (the door read
    them per predict): hidden_size, num_layers, n_outputs_, n_features_in_.
    predict_chunk is no hold word (lane L7c, wave 6): the public predict
    reads it per call and hands it to the member (predict word [10]), as the
    old door read it per call, so neither the fit nor the publication reads
    it (the old fit never did)."""
    var nk = xseq_keys()
    var words: List[Float64] = [Float64(xseq_int(py_item(fields, nk[].k_hidden_size))),
        Float64(xseq_int(py_item(fields, nk[].k_num_layers))), Float64(xseq_int(py_item(fields, nk[].k_n_outputs_))),
        Float64(xseq_int(py_item(fields, nk[].k_n_features_in_)))]
    return words^


def _rnn_keys(fields: PythonObject) raises -> List[Int]:
    """THE OBJECT KEY (audit A7b, wave 5; bindings/member_held_view_door.mojo):
    `params_`'s data address AND identity; empty (a miss: the import admits,
    or refuses, it) when it is not an array. Before, the address alone: a
    same-start-address array assigned to params_ (`params_[:k]`, a dtype view)
    hit the held state where the old door admitted params_ per call."""
    var keys = List[Int](capacity=2)
    try:
        var params = py_item(fields, xseq_keys()[].k_params_)
        member_held_key(keys, params, Int(py=classical_address(params)))
    except:
        return List[Int]()
    return keys^


def _rnn_keep(model: PythonObject, pins: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    var words: List[Float64]) raises -> PythonObject:
    """`member_held_object_keep` of `state` (THE OBJECT FORM, step 1: no key
    yet; `_rnn_publish` identifies the published params_). The hold's only
    raise before it allocates the owner is its type refusal: then the state
    is still the caller's and is freed here; any later raise is the owner's
    to free."""
    try:
        return member_held_object_keep(model, pins[0], context, pins, plan, state, words^)
    except error:
        if not member_held_type_ready():
            var call = MemberCall(plan.route, state)
            member_free(plan, call)
        raise error^


def _rnn_publish(model: PythonObject, fields: PythonObject, plan: MemberPlan, pins: PythonObject, state: Int,
    var words: List[Float64], context: PythonObject) raises -> PythonObject:
    """PACK: keep `state` in the model's hold and point `params_` at a
    read-only view of its parameter block. A raise before the hold takes
    `state` frees it here; from the hold on, its owner frees it."""
    var nk = xseq_keys()
    var call = MemberCall(plan.route, state)
    var views = List[Int]()
    var count = 0
    try:
        call.block = MEMBER_BLOCK_FAMILY
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        views.append(call.dst.data)
        count = call.dst.cols
    except error:
        member_free(plan, call)
        raise error^
    var keeper = _rnn_keep(model, pins, context, plan, state, words^)
    var lifecycle = py_item(context, nk[].k_xseq_lifecycle_context)
    # The old door's arrays were always ndarrays; `member_view_array` makes one only when NumPy is connected
    # to the NumPy-free shared lifecycle context (audit A7, wave 5): connect it (one dict probe once done).
    # Every later view of this fit (`_rnn_block_view`, `_source_state_`) comes after this.
    classical_connect_numpy(lifecycle)
    var params = xseq_readonly_view(member_view_array(keeper, views[0], count, 0, "<f4", lifecycle))
    py_setitem(fields, nk[].k_params_, params)
    # THE OBJECT FORM (audit A7b, wave 5): the published params_ (an ndarray over a memoryview, the root of
    # its base chain) keyed by address and identity, once it is the field.
    var keys = List[Int](capacity=2)
    member_held_key(keys, params, views[0])
    member_held_view_identify(keeper, keys, List[Int]())
    return keeper


def _rnn_block_view(plan: MemberPlan, state: Int, block: Int, count: Int, keeper: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """A writable float32 view of the first `count` words of a kept block
    (an empty array for none, as the door's empty slice). The old door
    published these (loss_curve_, validation_loss_, _optimizer_state_) as
    fresh writable arrays the kernel wrote in place (133d3a3ae2
    bindings/xseq_neural_native_door.mojo:782,807,849,857-858), no copy
    after the run; this view is the state's own block, also no copy. The
    hold compares params_ only, so an edit here never drops it, and
    partial_fit imports the published _optimizer_state_ on every call (the
    old door's memcpy at :784), so an edited or replaced one is read."""
    if count == 0:
        return xseq_zeros(Python.tuple(0), context)
    var call = MemberCall(plan.route, state)
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var nk = xseq_keys()
    return member_view_array(keeper, call.dst.data, count, 0, "<f4", py_item(context, nk[].k_xseq_lifecycle_context))


def _rnn_public_fit(model: PythonObject, fields: PythonObject, x_source: PythonObject, target_in: PythonObject,
                    route: XseqRoute, context: PythonObject, lengths_in: PythonObject, sw_in: PythonObject,
                    h0_source: PythonObject, c0_source: PythonObject, validation: PythonObject,
                    vtarget_in: PythonObject, restore_best: Bool, partial: Bool) raises -> PythonObject:
    """`_RecurrentBase._fit(X, target)` with every option (the door's
    `_rnn_fit_full` UNPACK, word for word; its RUN is the member's). `target_in`
    is the admitted float32 target, N rows (N T with output="sequence") of
    n_outputs_ values or one class code; `validation` the admitted (X_val,
    lengths_val) pair or None and `vtarget_in` its target likewise. `partial`:
    partial_fit, one epoch from the fitted parameters and optimizer state."""
    var fo = rnn_field_options(fields)
    var sw_source = sw_in
    var x_full = _rnn_x(x_source, fields, True, context)
    var target = target_in
    var lengths_source = lengths_in
    var x = x_full
    var n_all = Int(py=x_full.shape[0])
    var nk = xseq_keys()
    # early_stopping without validation_data: the last validation_fraction of the sequences, in their order
    var vx = PythonObject(None)
    var vlen = PythonObject(None)
    var vy = vtarget_in
    if validation is not None:
        vx = _rnn_x(validation[0], fields, False, context)
        vlen = validation[1]
    elif fo.early_stopping and not partial:
        var nv = max(1, Int(fo.validation_fraction * Float64(n_all)))
        if nv >= n_all:
            raise Error("ValueError: early_stopping needs more sequences than validation_fraction holds out")
        var cut = n_all - nv
        var b = builtin_types()
        var head_s = py_call(b[].t_slice, PythonObject(0), PythonObject(cut))
        var tail_s = py_call(b[].t_slice, PythonObject(cut), PythonObject(None))
        vx = x_full[tail_s]
        x = x_full[head_s]
        # the target holds one row per sequence, or with output="sequence" one per step (n T rows): cut at the
        # held-out sequences' first row
        var rows_per = Int(py=x_full.shape[1]) if fo.seq_out else 1
        var yhead = py_call(b[].t_slice, PythonObject(0), PythonObject(cut * rows_per))
        var ytail = py_call(b[].t_slice, PythonObject(cut * rows_per), PythonObject(None))
        vy = target[ytail]
        target = target[yhead]
        if sw_source is not None:
            # the held-out sequences' weights leave with them (validation is unweighted)
            sw_source = xseq_input(sw_source, context)[head_s]
        if lengths_source is not None:
            # admitted and checked by _rnn_fit_op (_rnn_fit_lengths): float32, C order, one per sequence
            vlen = lengths_source[tail_s]
            lengths_source = lengths_source[head_s]
    var n = Int(py=x.shape[0])
    var steps_t = Int(py=x.shape[1])
    xseq_run_rnn_dims_check(n, steps_t)
    var lengths = lengths_source  # admitted by _rnn_fit_op (_rnn_fit_lengths), cut above when held out
    var cell = _rnn_cell(model, fields)
    var hidden = xseq_int(py_item(fields, nk[].k_hidden_size))
    var layers = xseq_int(py_item(fields, nk[].k_num_layers))
    var d = Int(py=py_item(fields, nk[].k_n_features_in_))
    var outputs = Int(py=py_item(fields, nk[].k_n_outputs_))
    var task = Int(py=_attr(py_type(model), "_TASK"))
    var steps_y = steps_t if fo.seq_out else 1
    var sw = PythonObject(None)
    var sw_steps = False
    if sw_source is not None:
        sw = _rnn_f32(sw_source, "sample_weight", context)
        if Int(py=sw.ndim) == 2 and fo.seq_out and Int(py=sw.shape[0]) == n and Int(py=sw.shape[1]) == steps_t:
            sw_steps = True
        elif not (Int(py=sw.ndim) == 1 and Int(py=sw.shape[0]) == n):
            raise Error("ValueError: sample_weight must have shape (n_samples,)"
                        + String(" or (n_samples, n_timesteps)" if fo.seq_out else ""))
    var cw = PythonObject(None)
    if task == 1:
        cw = _rnn_class_weights(fields, target, n, steps_y, lengths if fo.seq_out else PythonObject(None),
                                outputs, context)
    elif _field(fields, "class_weight", PythonObject(None)) is not None:
        raise Error("ValueError: class_weight is for classifiers")
    var slots = layers * fo.dirs
    var h0 = _rnn_state_arg(h0_source, slots, n, hidden, "h_0", context)
    var c0 = _rnn_state_arg(c0_source, slots, n, hidden, "c_0", context)
    _rnn_c0_check(h0, c0, cell)
    var plain = fo.plain() and sw is None and cw is None and h0 is None and vx is None and not partial
    # The settings in the old public order (`_rnn_start_params`, then `_rnn_fit_full` :769-794): random_state,
    # the warm params_, batch_size / max_epochs / shuffle, the optimizer, the kept optimizer block, the rates.
    var seed = sequence_fit_seed(fields, context)
    # warm_start / partial_fit: start from the fitted parameters when they fit this layout (`_rnn_start_params`)
    var total = xseq_run_rnn_param_count_dirs(cell, d, hidden, layers, outputs, fo.dirs)
    var warm = (fo.warm_start or partial) and py_contains(fields, nk[].k_params_)
    var old = PythonObject(None)
    if warm:
        old = admit_nd_f32(xseq_private_input(py_item(fields, nk[].k_params_), context, "params_"), "params_",
                           False, context)
        if Int(py=old.size) != total:
            warm = False
    var owner = _rnn_fit_owner(model, fields, task, context, route, cell, hidden, layers, seed, partial, False)
    # partial_fit's optimizer state (3 n_params + 4 words), kept on the model between calls
    var kept = PythonObject(None)
    var resume = False
    var t0 = 0
    if partial:
        kept = _field(fields, "_optimizer_state_", PythonObject(None))
        resume = kept is not None and warm and Int(py=kept.size) == 3 * total + 4
        if resume:
            t0 = Int(xseq_f32p(kept)[3 * total + 3])
    sequence_fit_rates_public(fields, context, owner)
    var epochs = 1 if partial else Int(owner.plan.params[5])  # max_epochs, read once by the admission
    var nv = 0
    var vlengths = PythonObject(None)
    if vx is not None:
        nv = Int(py=vx.shape[0])
        if Int(py=vx.shape[1]) != steps_t:
            raise Error("ValueError: the validation sequences must have the training sequences' n_timesteps")
        vlengths = vlen  # admitted by _rnn_fit_op, or cut from the admitted training lengths
    var words: List[Float64] = [
        Float64(fo.dirs), _flag(fo.seq_out), _flag(fo.no_bias), Float64(_rnn_lengths_address(lengths)),
        _address(cw), _address(h0), _address(c0), Float64(nv),
        Float64(fo.n_iter_no_change if (fo.early_stopping and nv > 0) else 0), _flag(restore_best and nv > 0),
        _address(vx), _address(vy), Float64(_rnn_lengths_address(vlengths)), fo.dropout, fo.clip, fo.tol,
        _flag(plain), _flag(sw_steps), _flag(warm), _flag(resume),
    ]
    var call = member_new(owner.plan)
    try:
        if warm:
            call.block = MEMBER_BLOCK_FAMILY
            call.x = MemberMatrix(Int(py=xseq_addr(old)), 1, total)
            _ = member_call(owner.plan.member, MEMBER_OP_IMPORT, call)
        if resume:
            call.block = _RNN_OPT
            call.x = MemberMatrix(Int(py=xseq_addr(kept)), 1, 3 * total + 4)
            _ = member_call(owner.plan.member, MEMBER_OP_IMPORT, call)
        call.block = 0
        var xm = MemberMatrix(Int(py=xseq_addr(x)), n, steps_t * Int(py=x.shape[2]))
        xm.steps = steps_t
        call.x = xm
        var ycols = outputs if task == 0 else 1
        call.y = MemberMatrix(Int(py=xseq_addr(target)), Int(py=target.size) // ycols, ycols)
        if sw is not None:
            call.weights = MemberMatrix(Int(py=xseq_addr(sw)), n, steps_t if sw_steps else 1)
        call.classes = outputs if task == 1 else 0
        call.flags = MEMBER_FIT_OPTIONS
        call.params = Int(words.unsafe_ptr())
        call.param_count = len(words)
        var py = Python()
        with GILReleased(py):
            _ = member_call(owner.plan.member, MEMBER_OP_PARTIAL_FIT if partial else MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = lengths
        _ = vlengths
        _ = target
        _ = owner
        _ = c0
        _ = old
        _ = x
        _ = h0
        _ = vx
        _ = vy
        _ = sw
        _ = kept
        _ = cw
        _ = x_full
        member_free(owner.plan, call)
        raise error^
    _ = lengths  # keep the Python objects alive through the native calls above
    _ = vlengths
    _ = target
    _ = old
    _ = kept
    _ = x
    _ = vx
    _ = vy
    _ = sw
    _ = cw
    _ = h0
    _ = c0
    _ = x_full
    _ = len(words)
    _ = route.owner  # the route's images stay loaded through the calls above
    # PACK, in the door's attribute order (params_ first, as its start parameters were).
    var keeper = _rnn_publish(model, fields, owner.plan, owner.pins, call.state, _rnn_words(fields), context)
    var out = MemberCall(owner.plan.route, call.state)
    out.block = MEMBER_BLOCK_SCALARS
    _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, out)
    var n_iter = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=out.dst.data)[0])
    if nv > 0:
        out.block = _RNN_VCURVE
        _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, out)
        var vp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=out.dst.data)
        var run = Int(vp[epochs])
        var best = Int(vp[epochs + 1])
        py_setitem(fields, PythonObject("validation_loss_"), _rnn_block_view(owner.plan, call.state, _RNN_VCURVE,
            run, keeper, context))
        py_setitem(fields, PythonObject("best_epoch_"), best)
    if partial:
        py_setitem(fields, PythonObject("_optimizer_state_"), _rnn_block_view(owner.plan, call.state, _RNN_OPT,
            3 * total + 4, keeper, context))
    # the curve's run * per steps (the whole curve unless early stopping stopped it)
    py_setitem(fields, nk[].k_loss_curve_, _rnn_block_view(owner.plan, call.state, _RNN_CURVE, n_iter - t0, keeper,
        context))
    py_setitem(fields, nk[].k_n_iter_, n_iter)
    py_setitem(fields, nk[].k_n_timesteps_, steps_t)
    out.block = _RNN_LOOP
    _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, out)
    var loop = List[Int64](length=out.dst.cols, fill=Int64(0))
    unsafe_memcpy(dest=loop.unsafe_ptr(), src=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=out.dst.data),
                  count=out.dst.cols)
    py_setitem(fields, nk[].k_fit_loop_, fit_loop_pack(loop))
    _ = keeper  # the owner keeps the state (and every block read above) alive
    return model


def _rnn_public_fit_source(model: PythonObject, fields: PythonObject, args: PythonObject,
                           context: PythonObject) raises -> PythonObject:
    """fit(source=) and partial_fit(source=, steps=) of the recurrent
    estimators (the door's `_rnn_fit_source`, moved; lane typed-core-L7
    wave 4f). UNPACK, word for word as the door's: the exact BatchSource
    handle's words (batch_source_spec: inputs=("steps",), target="targets"),
    its kept source (batch_source_hold, opened once, reused while it stands
    at the handle's position), the step count, the saved position of a
    continuing partial_fit (`_source_state_`), the class count (scanned once
    on a classifier's first fit), class and sample weights, validation data
    and initial states, the start parameters and optimizer block. RUN: the
    member's streamed FIT / PARTIAL_FIT (thirty-two option words: the source
    by its native address; the training image reads it in place, no Python
    callback), GIL released as the door released it. PACK on the view hold:
    params_ (read-only view), loss_curve_, validation_loss_,
    _optimizer_state_, `_source_state_` (writable views, as the door's fresh
    arrays were writable), `_stream_monitor_` (a fresh copy, as the door's),
    best_epoch_, n_iter_, n_timesteps_, fit_loop_ and the handle's consumed
    position."""
    var nk = xseq_keys()
    var fo = rnn_field_options(fields)
    var route = xseq_route(model, fields, context)
    var partial = xseq_truth(_arg(args, 8))
    if args[0] is not None or args[1] is not None:
        raise Error("TypeError: fit(source=) takes no X or y: the source holds the sequences and their targets")
    if _arg(args, 2) is not None:
        raise Error("TypeError: fit(source=) takes no lengths: they are the source's record lengths")
    var source = args[9]
    var spec = batch_source_spec(source)  # the exact connected BatchSource only (no Python iterable or callback)
    if len(spec.inputs) != 1 or spec.inputs[0] != BS_FIELD_STEPS or spec.target != BS_FIELD_TARGETS:
        raise Error("ValueError: fit(source=) reads a BatchSource opened with inputs=('steps',) and target='targets'")
    # the source the handle's owner keeps: opened here once, reused by every later fit and partial_fit while it
    # stands at the handle's position; the member's training image uses it in place through its address. `hold`
    # keeps the owner object alive through the call.
    var hold = batch_source_hold[False, BS_DOOR_RECURRENT](source, spec.copy())
    var max_steps = 0
    var steps_in = _arg(args, 10)
    if steps_in is not None:
        if not is_integer_input(steps_in) or Int(py=steps_in) < 1:
            raise Error("ValueError: steps must be a positive integer or None")
        max_steps = Int(py=steps_in)
    var task = Int(py=_attr(py_type(model), "_TASK"))
    var width = Int(py=source.n_features)
    var longest = Int(py=source.max_length)
    var n = Int(py=source.n_records)
    var nb = Int(py=source.n_batches)
    var tw = Int(py=source.target_width)
    var rows_per = longest if fo.seq_out else 1
    xseq_run_rnn_dims_check(n, longest)
    var fitted = partial and py_contains(fields, nk[].k_params_) and py_contains(fields, nk[].k_n_outputs_)
    if fitted and width != Int(py=py_item(fields, nk[].k_n_features_in_)):
        raise Error("ValueError: the source's records have " + String(width) + " features; the model was fitted on "
                    + String(py=py_call(builtin_types()[].t_str, py_item(fields, nk[].k_n_features_in_))))
    # partial_fit continues at the position its state saved, on the same sealed data, plan and fields
    if fitted:
        var kept_part = _field(fields, "_source_state_", PythonObject(None))
        if kept_part is not None:
            var part = source_part_load(_XI64P(unsafe_from_address=Int(py=xseq_addr(kept_part))))
            _ = kept_part
            if part.present:
                if not spec.sealed:
                    raise Error("ValueError: partial_fit(source=): the shard index under " + spec.path + " records no "
                                + "content digest, so a resume could not tell these shards from other data of the "
                                + "same shape; call BatchSource.seal(path) once after writing the shards")
                program_training_source_refuse(batch_source_part_of(spec), part, "partial_fit(source=)")
                spec.epoch = part.epoch
                spec.consumed = part.consumed
    # the steps of this call: from the pending batch, max_epochs epochs (fit), the rest of the epoch (partial_fit)
    # or exactly `steps`
    var first = spec.consumed if spec.consumed < nb else 0
    var total = max_steps
    if total == 0:
        total = nb - first
        if not partial:
            total += (xseq_int(py_item(fields, nk[].k_max_epochs)) - 1) * nb
    # the outputs: a regressor's target row is n_outputs_ words a step; a classifier's one class index a step
    var outputs = 0
    if task == 0:
        if tw < 1 or tw % rows_per != 0:
            raise Error("ValueError: fit(source=): each record's target row must hold n_outputs words"
                        + (String(" a step, padded to the longest record") if fo.seq_out else String(""))
                        + "; the source's targets have width " + String(tw))
        outputs = tw // rows_per
        if fitted and outputs != Int(py=py_item(fields, nk[].k_n_outputs_)):
            raise Error("ValueError: the source's targets have another n_outputs_ than the fitted model")
        py_setitem(fields, nk[].k__y_1d, outputs == 1)
    else:
        if tw != rows_per:
            raise Error("ValueError: fit(source=): a classifier reads one class index a record"
                        + (String(" a step, padded to the longest record") if fo.seq_out else String(""))
                        + "; the source's targets have width " + String(tw))
        if fitted:
            outputs = Int(py=py_item(fields, nk[].k_n_outputs_))
        else:
            # the one class admission of this opened source (the training image's check answers from it)
            outputs = batch_source_class_scan(hold.src[], 0, "fit(source=)")
            if outputs < 2:
                raise Error("classification needs at least two classes")
            var classes = xseq_zeros_i64(Python.tuple(outputs), context)
            var cp = _XI64P(unsafe_from_address=Int(py=xseq_addr(classes)))
            for k in range(outputs):  # small-loop(classes: the class labels, PACK)
                cp[k] = Int64(k)
            py_setitem(fields, nk[].k_classes_, classes)
    py_setitem(fields, nk[].k_n_outputs_, outputs)
    py_setitem(fields, nk[].k_n_features_in_, width)
    # CLASS WEIGHTS: a dict {class: weight}, one weight a class in classes_ order, applied batch by batch by the
    # training image; 'balanced' is counted by the training image in its one admission read of the source's
    # targets (RNN_STREAM_BALANCED), valid steps only.
    var cw = PythonObject(None)
    var stream_flags = 0
    var cw_in = _field(fields, "class_weight", PythonObject(None))
    if cw_in is not None:
        if task != 1:
            raise Error("ValueError: class_weight is for classifiers")
        if _eq(cw_in, "balanced"):
            stream_flags = RNN_STREAM_BALANCED
        else:
            cw = _rnn_class_weights(fields, PythonObject(None), n, rows_per, PythonObject(None), outputs, context)
    # SAMPLE WEIGHTS AND INITIAL STATES: one per RECORD, the records numbered over the shards in index order.
    var sw = PythonObject(None)
    var sw_steps = False
    if _arg(args, 3) is not None:
        sw = _rnn_f32(args[3], "sample_weight", context)
        if Int(py=sw.ndim) == 2 and fo.seq_out and Int(py=sw.shape[0]) == n and Int(py=sw.shape[1]) == longest:
            sw_steps = True
        elif not (Int(py=sw.ndim) == 1 and Int(py=sw.shape[0]) == n):
            raise Error("ValueError: fit(source=): sample_weight must have shape (n_records,) = (" + String(n) + ",)"
                        + (String(" or (n_records, max_length) = (" + String(n) + ", " + String(longest) + ")")
                           if fo.seq_out else String("")) + ": one weight a record of the source")
    # VALIDATION PER PASS: validation_data=(X_val, y_val, lengths_val) arrays, padded to the source's max_length;
    # their loss is taken at the end of every pass over the source this call completes. The monitor carries across
    # partial_fit calls (`_stream_monitor_`), so a resumed run stops where the uninterrupted one does.
    var vx = PythonObject(None)
    var vy = PythonObject(None)
    var vlengths = PythonObject(None)
    var nv = 0
    var vd = _arg(args, 6)
    if vd is not None:
        if len(vd) != 2 and len(vd) != 3:
            raise Error("ValueError: validation_data must be (X_val, y_val) or (X_val, y_val, lengths_val)")
        if len(vd) != 3 or vd[2] is None:
            raise Error("ValueError: fit(source=): validation_data needs the validation sequences' lengths, "
                        + "(X_val, y_val, lengths_val): the source's records are masked by theirs")
        vx = _rnn_x(vd[0], fields, False, context)
        nv = Int(py=vx.shape[0])
        if Int(py=vx.shape[1]) != longest:
            raise Error("ValueError: fit(source=): the validation sequences must be padded to the source's "
                        + "max_length (" + String(longest) + " steps)")
        vlengths = _rnn_fit_lengths(vd[2] if len(vd) == 3 else PythonObject(None), nv, longest, "validation",
                                    context, True)
        vy = _rnn_target(model, fields, vd[1], nv, rows_per, fo.seq_out, True, route, context, False, vlengths)
    if fo.early_stopping and nv == 0:
        raise Error("ValueError: fit(source=) with early_stopping needs validation_data=(X_val, y_val, lengths_val): "
                    + "no part of a stream is held out (validation_fraction holds out the end of an array)")
    var restore = (not partial) and nv > 0 and (True if _arg(args, 7) is None else xseq_truth(args[7]))
    var cell = _rnn_cell(model, fields)
    var hidden = xseq_int(py_item(fields, nk[].k_hidden_size))
    var layers = xseq_int(py_item(fields, nk[].k_num_layers))
    var slots = layers * fo.dirs
    var h0 = _rnn_state_arg(_arg(args, 4), slots, n, hidden, "h_0", context)
    var c0 = _rnn_state_arg(_arg(args, 5), slots, n, hidden, "c_0", context)
    _rnn_c0_check(h0, c0, cell)
    # The settings in the old public order (`_rnn_fit_source` :1316-1350): random_state (`_rnn_start_params`),
    # the warm params_, the optimizer, the kept optimizer block, the rates, then the carried monitor.
    var seed = sequence_fit_seed(fields, context)
    # warm_start / partial_fit: start from the fitted parameters when they fit this layout (`_rnn_start_params`)
    var n_params = xseq_run_rnn_param_count_dirs(cell, width, hidden, layers, outputs, fo.dirs)
    var warm = (fo.warm_start or partial) and py_contains(fields, nk[].k_params_)
    var old = PythonObject(None)
    if warm:
        old = admit_nd_f32(xseq_private_input(py_item(fields, nk[].k_params_), context, "params_"), "params_",
                           False, context)
        if Int(py=old.size) != n_params:
            warm = False
    var owner = _rnn_fit_owner(model, fields, task, context, route, cell, hidden, layers, seed, partial, True)
    var kept = PythonObject(None)
    var resume = False
    if partial:
        kept = _field(fields, "_optimizer_state_", PythonObject(None))
        resume = kept is not None and warm and Int(py=kept.size) == 3 * n_params + 4
    sequence_fit_rates_public(fields, context, owner)
    # the passes over the source this call completes (each ends with the validation loss); the request's epochs is
    # the validation curve's length (at least 1: the run side sizes its words by it)
    var v_epochs = max(1, (first + total) // nb)
    var monitor_in = PythonObject(None)
    if nv > 0 and fitted:
        var carried = _field(fields, "_stream_monitor_", PythonObject(None))
        if carried is not None and Int(py=carried.size) == RNN_STREAM_MONITOR_WORDS:
            monitor_in = _rnn_f32(carried, "_stream_monitor_", context)
    # the position to train from (partial_fit continuing its saved one; else the handle's, where the owner stands)
    hold.src[].seek(spec.epoch, spec.consumed)
    var source_words = batch_source_fit_words(hold.src, total)
    var words: List[Float64] = [
        Float64(fo.dirs), _flag(fo.seq_out), _flag(fo.no_bias), 0.0, _address(cw), _address(h0), _address(c0),
        Float64(nv), Float64(fo.n_iter_no_change if (fo.early_stopping and nv > 0) else 0), _flag(restore),
        _address(vx), _address(vy), Float64(_rnn_lengths_address(vlengths)), fo.dropout, fo.clip, fo.tol,
        0.0, _flag(sw_steps), _flag(warm), _flag(resume),
        Float64(source_words[0]), Float64(source_words[1]), Float64(total), Float64(n), Float64(longest),
        Float64(width), Float64(spec.batch), _flag(spec.shuffle), Float64(stream_flags), _address(monitor_in),
        Float64(v_epochs), Float64(outputs),
    ]
    var call = member_new(owner.plan)
    try:
        if warm:
            call.block = MEMBER_BLOCK_FAMILY
            call.x = MemberMatrix(Int(py=xseq_addr(old)), 1, n_params)
            _ = member_call(owner.plan.member, MEMBER_OP_IMPORT, call)
        if resume:
            call.block = _RNN_OPT
            call.x = MemberMatrix(Int(py=xseq_addr(kept)), 1, 3 * n_params + 4)
            _ = member_call(owner.plan.member, MEMBER_OP_IMPORT, call)
        call.block = 0
        call.x = MemberMatrix()
        if sw is not None:
            call.weights = MemberMatrix(Int(py=xseq_addr(sw)), n, longest if sw_steps else 1)
        call.classes = outputs if task == 1 else 0
        call.flags = MEMBER_FIT_OPTIONS
        call.params = Int(words.unsafe_ptr())
        call.param_count = len(words)
        var py = Python()
        with GILReleased(py):
            _ = member_call(owner.plan.member, MEMBER_OP_PARTIAL_FIT if partial else MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = hold
        _ = vlengths
        _ = monitor_in
        _ = owner
        _ = c0
        _ = source
        _ = old
        _ = h0
        _ = vx
        _ = vy
        _ = route
        _ = sw
        _ = kept
        _ = cw
        member_free(owner.plan, call)
        raise error^
    _ = hold^  # keep the source's owner and every buffer alive through the native call above
    _ = sw
    _ = h0
    _ = c0
    _ = cw
    _ = vx
    _ = vy
    _ = vlengths
    _ = old
    _ = kept
    _ = monitor_in
    _ = len(words)
    _ = route.owner  # the route's images stay loaded through the call above
    # PACK, in the door's attribute order (params_ first, as its start parameters were).
    var keeper = _rnn_publish(model, fields, owner.plan, owner.pins, call.state, _rnn_words(fields), context)
    var out = MemberCall(owner.plan.route, call.state)
    if nv > 0:
        out.block = _RNN_VCURVE
        _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, out)
        var vp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=out.dst.data)
        var vran = Int(vp[v_epochs])
        py_setitem(fields, PythonObject("validation_loss_"), _rnn_block_view(owner.plan, call.state, _RNN_VCURVE,
            vran, keeper, context))
        py_setitem(fields, PythonObject("best_epoch_"), Int(vp[v_epochs + 1]))
        # the monitor the next partial_fit(source=) continues (a fresh copy, as the door's)
        var monitor = xseq_zeros(Python.tuple(RNN_STREAM_MONITOR_WORDS), context)
        unsafe_memcpy(dest=xseq_f32p(monitor), src=vp + v_epochs + 2, count=RNN_STREAM_MONITOR_WORDS)
        py_setitem(fields, PythonObject("_stream_monitor_"), monitor)
    else:
        py_setitem(fields, PythonObject("_stream_monitor_"), PythonObject(None))
    out.block = _RNN_STREAM
    _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, out)
    var position = _XI64P(unsafe_from_address=out.dst.data) + SOURCE_PART_WORDS
    batch_source_position_out(source, Int(position[0]), Int(position[1]))
    var ran = Int(position[2])
    var lifecycle = py_item(context, nk[].k_xseq_lifecycle_context)
    # `_source_state_`: the saved part's int64 words, a writable view (the door's fresh int64 array)
    var part_f8 = member_view_array(keeper, out.dst.data, SOURCE_PART_WORDS, 0, "<f8", lifecycle)
    var saved = py_call(part_f8.view, py_item(context, nk[].k_int64))
    if partial:
        py_setitem(fields, PythonObject("_optimizer_state_"), _rnn_block_view(owner.plan, call.state, _RNN_OPT,
            3 * n_params + 4, keeper, context))
    py_setitem(fields, PythonObject("_source_state_"), saved)
    py_setitem(fields, nk[].k_loss_curve_, _rnn_block_view(owner.plan, call.state, _RNN_CURVE, ran, keeper, context))
    out.block = MEMBER_BLOCK_SCALARS
    _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, out)
    py_setitem(fields, nk[].k_n_iter_, Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=out.dst.data)[0]))
    py_setitem(fields, nk[].k_n_timesteps_, longest)
    out.block = _RNN_LOOP
    _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, out)
    var loop = List[Int64](length=out.dst.cols, fill=Int64(0))
    unsafe_memcpy(dest=loop.unsafe_ptr(), src=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=out.dst.data),
                  count=out.dst.cols)
    py_setitem(fields, nk[].k_fit_loop_, fit_loop_pack(loop))
    _ = keeper  # the owner keeps the state (and every block read above) alive
    return model


def _rnn_fit_op(model: PythonObject, fields: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """fit(X, y, lengths, sample_weight, h_0, c_0, validation_data, restore_best, partial) (lane rnn-parity:
    every argument after lengths optional; partial is partial_fit's one epoch). The lengths (training and
    validation) are admitted and checked here once, before the target encoder or the class histogram reads one
    (lane rnn-review-fixes)."""
    if _arg(args, 9) is not None:
        return _rnn_public_fit_source(model, fields, args, context)  # fit(source=) / partial_fit(source=)
    var fo = rnn_field_options(fields)
    var route = xseq_route(model, fields, context)
    var partial = xseq_truth(_arg(args, 8))
    var nk = xseq_keys()
    var x = _rnn_x(args[0], fields, not (partial and py_contains(fields, nk[].k_params_)), context)
    var n = Int(py=x.shape[0])
    var steps_t = Int(py=x.shape[1])
    var steps = steps_t if fo.seq_out else 1
    var lengths = _rnn_fit_lengths(_arg(args, 2), n, steps_t, "fit", context,
                                   not _rnn_side(route, RNN_REVIEW_SABOTAGE_LENGTHS_DEVICE,
                                                 RNN_REVIEW_SABOTAGE_LENGTHS_HOST))
    # the target's labels at valid steps only; a sabotaged side reads every step (RNN_REVIEW_SABOTAGE_PADDING_*)
    var pad_fault = _rnn_side(route, RNN_REVIEW_SABOTAGE_PADDING_DEVICE, RNN_REVIEW_SABOTAGE_PADDING_HOST)
    var keep = partial and py_contains(fields, nk[].k_classes_)
    var target = _rnn_target(model, fields, args[1], n, steps, fo.seq_out, keep, route, context, not partial or
                             not py_contains(fields, nk[].k_n_outputs_),
                             PythonObject(None) if pad_fault else lengths)
    var validation = PythonObject(None)
    var vtarget = PythonObject(None)
    var vd = _arg(args, 6)
    if vd is not None:
        if len(vd) != 2 and len(vd) != 3:
            raise Error("ValueError: validation_data must be (X_val, y_val) or (X_val, y_val, lengths_val)")
        var vx = _rnn_x(vd[0], fields, False, context)
        var nv = Int(py=vx.shape[0])
        var vsteps = Int(py=vx.shape[1])
        var vlengths = _rnn_fit_lengths(vd[2] if len(vd) == 3 else PythonObject(None), nv, vsteps, "validation",
                                        context, True)
        vtarget = _rnn_target(model, fields, vd[1], nv, vsteps if fo.seq_out else 1, fo.seq_out, True,
                              route, context, False, PythonObject(None) if pad_fault else vlengths)
        validation = Python.tuple(vd[0], vlengths)
    var restore = True if _arg(args, 7) is None else xseq_truth(args[7])
    return _rnn_public_fit(model, fields, args[0], target, route, context, lengths, _arg(args, 3), _arg(args, 4),
                           _arg(args, 5), validation, vtarget, restore, partial)


def _rnn_state_from(fields: PythonObject, context: PythonObject, plan: MemberPlan, dirs: Int) raises -> Int:
    """A new member state importing the fitted `params_` of `fields` (one
    copy) and its scalars; the layout is checked with `dirs` directions.
    The caller frees it."""
    var nk = xseq_keys()
    var params = admit_nd_f32(xseq_private_input(py_item(fields, nk[].k_params_), context, "params_"), "params_",
                              False, context)
    var classes = 0
    if plan.kind == 1:
        classes = len(py_item(fields, nk[].k_classes_))
    # n_iter_ / n_timesteps_: read by no query of the old door (f2ed0dbf1e bindings/xseq_neural_native_door.mojo
    # `_rnn_run` :897-925 / `_rnn_run_options`) and never published by the re-point: 0 when absent, None or not an
    # integer (this import runs on the public hold's miss only)
    var iterations = Float64(0.0)
    var timesteps = Float64(0.0)
    try:
        iterations = Float64(xseq_int(py_get(fields, nk[].k_n_iter_, PythonObject(0))))
    except:
        iterations = 0.0
    try:
        timesteps = Float64(xseq_int(py_get(fields, nk[].k_n_timesteps_, PythonObject(0))))
    except:
        timesteps = 0.0
    var scalars: List[Float64] = [
        iterations,
        timesteps,
        Float64(xseq_int(py_item(fields, nk[].k_n_features_in_))),
        Float64(xseq_int(py_item(fields, nk[].k_n_outputs_))), Float64(classes),
    ]
    var layout: List[Float64] = [Float64(dirs)]
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_FAMILY
        call.x = MemberMatrix(Int(py=xseq_addr(params)), 1, Int(py=params.size))
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.classes = classes
        call.flags = MEMBER_IMPORT_DONE | MEMBER_FIT_OPTIONS
        call.params = Int(layout.unsafe_ptr())
        call.param_count = 1
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error^
    _ = params
    _ = len(scalars)
    _ = len(layout)
    return call.state


def _rnn_public_run(model: PythonObject, fields: PythonObject, source: PythonObject, want_seq: Bool,
                    route: XseqRoute, context: PythonObject, lengths_source: PythonObject, fo: RnnFieldOptions,
                    h0_source: PythonObject, c0_source: PythonObject, want_state: Bool,
                    options: Bool) raises -> PythonObject:
    """The door's `_rnn_run` (`options` False: one direction, the last step's
    head, the resident block) and `_rnn_run_options` (two directions, every
    step's head, initial states and, with `want_state`, the final states) on
    the held state: `(out, seq, (h_n, c_n))`."""
    var x = _rnn_x(source, fields, False, context)
    var n = Int(py=x.shape[0])
    var steps_t = Int(py=x.shape[1])
    var lengths = _rnn_lengths(lengths_source, n, context)
    var nk = xseq_keys()
    var hidden = xseq_int(py_item(fields, nk[].k_hidden_size))
    var outputs = Int(py=py_item(fields, nk[].k_n_outputs_))
    var seq_out = options and fo.seq_out
    var out = xseq_zeros(Python.tuple(n, steps_t, outputs) if seq_out else Python.tuple(n, outputs), context)
    var seq = xseq_zeros(Python.tuple(n, steps_t, fo.dirs * hidden) if want_seq else Python.tuple(1), context)
    var h0 = PythonObject(None)
    var c0 = PythonObject(None)
    var hn = PythonObject(None)
    var cn = PythonObject(None)
    if options:
        var layers = xseq_int(py_item(fields, nk[].k_num_layers))
        var slots = layers * fo.dirs
        h0 = _rnn_state_arg(h0_source, slots, n, hidden, "h_0", context)
        c0 = _rnn_state_arg(c0_source, slots, n, hidden, "c_0", context)
        var cell = _rnn_cell(model, fields)
        _rnn_c0_check(h0, c0, cell)
        if want_state:
            hn = xseq_zeros(Python.tuple(slots, n, hidden), context)
            if cell == 2:
                cn = xseq_zeros(Python.tuple(slots, n, hidden), context)
    var words = _rnn_words(fields)
    # predict_chunk, read per call as the old `_rnn_run` / `_rnn_run_options` read it (`int()`), handed to the
    # member's predict word [10] (lane L7c, wave 6); not a hold word, so the fit need not read it.
    var chunk = xseq_int(py_item(fields, nk[].k_predict_chunk))
    var held = member_held_object_view(model, route.owner, context, _rnn_keys(fields), words)
    var plan: MemberPlan
    var state: Int
    var keeper: PythonObject
    if held.published:
        # The hold's own copy of the plan, moved out (lane L10, wave 6): `step` is called once per time step
        # by streaming users, so the second copy per call (`held.plan.copy()`, a heap list) is gone.
        plan = MemberPlan()
        swap(plan, held.plan)
        state = held.state
        keeper = held.keeper
    else:
        var task = Int(py=_attr(py_type(model), "_TASK"))
        var owner = _rnn_owner(model, fields, task, context, route)
        state = _rnn_state_from(fields, context, owner.plan, fo.dirs)
        keeper = _rnn_publish(model, fields, owner.plan, owner.pins, state, words^, context)
        plan = owner.plan.copy()
    # The eleven option words on the stack (lane L10, wave 6; they were a heap list per call): the old door's
    # `XseqRnnPredictOptions` was a stack record too. Same words, same order.
    var predict_words = Array[Float64, _RNN_PREDICT_WORDS](fill=0.0)
    predict_words[0] = Float64(fo.dirs)
    predict_words[1] = _flag(seq_out)
    predict_words[2] = _flag(options)
    predict_words[3] = Float64(_rnn_lengths_address(lengths))
    predict_words[4] = _address(h0)
    predict_words[5] = _address(c0)
    predict_words[6] = _address(hn)
    predict_words[7] = _address(cn)
    predict_words[8] = _address(seq)
    predict_words[9] = _flag(want_seq)
    predict_words[10] = Float64(chunk)
    var call = MemberCall(plan.route, state)
    var xm = MemberMatrix(Int(py=xseq_addr(x)), n, steps_t * Int(py=x.shape[2]))
    xm.steps = steps_t
    call.x = xm
    call.dst = MemberMatrix(Int(py=xseq_addr(out)), n * (steps_t if seq_out else 1), outputs)
    call.flags = MEMBER_FIT_OPTIONS
    call.params = Int(predict_words.unsafe_ptr())
    call.param_count = _RNN_PREDICT_WORDS
    var asked = MEMBER_OP_PREDICT_PROBA if plan.kind == 1 else MEMBER_OP_PREDICT
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, asked, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = seq
        _ = out
        _ = c0
        _ = x
        _ = h0
        _ = cn
        _ = hn
        _ = lengths
        _ = keeper
        raise released_error^
    _ = lengths  # keep the Python objects alive through the native call above
    _ = x
    _ = out
    _ = seq
    _ = h0
    _ = c0
    _ = hn
    _ = cn
    _ = predict_words[0]  # the option words stay alive through the call above
    _ = keeper  # the owner keeps the state alive through the call above
    _ = route.owner  # the route's images stay loaded through the call above
    return Python.tuple(out, seq, Python.tuple(hn, cn))


def xseq_rnn(model: PythonObject, operation: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    # bw2-sequence (2026-11-20): `operation` is the xseq code (bindings/xseq_keys_unpack.mojo); it was
    # the name String, compared per call. A code that is not one of these (an unknown `rnn_` name
    # is -1) predicts, as the name chain did.
    var fields = py_fields(model)
    if operation == XSEQ_OPN_RNN_FIT:
        return _rnn_fit_op(model, fields, args, context)
    # predictions: (X, lengths, h_0, c_0, want_state) (lane rnn-parity: every word after lengths optional)
    var lengths_source = _arg(args, 1)
    var route = xseq_route(model, fields, context)
    # the two words a prediction needs (output, bidirectional), not the fit's whole option set
    var fo = _rnn_predict_options_of(fields)
    var h0 = _arg(args, 2)
    var c0 = _arg(args, 3)
    var want_state = xseq_truth(_arg(args, 4))
    if want_state and h0 is not None:
        # step(X, state): the state is the (h_n, c_n) pair a previous step returned
        var b = native_loaded_module("builtins")
        if not Bool(py=py_call(b.isinstance, h0, b.tuple)) or len(h0) != 2:
            raise Error("TypeError: state must be the (h, c) pair step returned, or None")
        c0 = h0[1]
        h0 = h0[0]
    if c0 is not None and h0 is None:
        raise Error("ValueError: c_0 needs h_0")
    var options = not (fo.seq_out == False and fo.dirs == 1 and h0 is None and not want_state)
    if operation == XSEQ_OPN_RNN_HIDDEN_SEQUENCE:
        return _rnn_public_run(model, fields, args[0], True, route, context, lengths_source, fo, h0, c0, False,
                               options)[1]
    var nk = xseq_keys()
    var result = _rnn_public_run(model, fields, args[0], False, route, context, lengths_source, fo, h0, c0,
                                 want_state, options)
    var out = result[0]
    var task = Int(py=_attr(py_type(model), "_TASK"))
    var n = Int(py=out.shape[0])
    var lead = Python.tuple(n, Int(py=out.shape[1])) if fo.seq_out else Python.tuple(n)
    var value: PythonObject
    if operation == XSEQ_OPN_RNN_PREDICT_PROBA or (want_state and task == 1):
        value = out
    elif task == 0:
        value = out
        if xseq_truth(py_get(fields, nk[].k__y_1d, PythonObject(False))):
            value = xseq_reshape(out, lead)
    else:
        var k = Int(py=out.shape[len(out.shape) - 1])
        var rows = Int(py=out.size) // k
        var codes = xseq_argmax(out, rows, k, route.output, context)
        value = xseq_take(xseq_public_labels(fields, context), codes, context)
        if fo.seq_out:
            value = xseq_reshape(value, lead)
    if want_state:
        return Python.tuple(value, result[2])
    return value
