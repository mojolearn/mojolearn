# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Mlp family (MLPRegressor, MLPClassifier): the
family's place in `bindings/member_boundary_door.mojo` (recipe:
MEMBER-ABI-V2.md; RUN: core/mlp_member.mojo). Kind 0 is MLPRegressor,
kind 1 MLPClassifier (`_mojolearn_member = (MEMBER_FAMILY_MLP, kind)` on
each class). `context` is the sequence family's context (the
`_native_xseq_bridge` context the class's own doors receive).

  * `mlp_member_admit` (UNPACK, once per member): the estimator's own
    parameter checks (`_mlp_check`, `_mlp_hidden`), its route through the
    sequence resolver (`xseq_route`: a hit is one record read), the model and
    output-helper entries with their providers' retained workspaces in the
    route's first two slots, the R^2 entry of the route's metrics image in
    the third, and the NEW words of core/mlp_member.mojo. The seed words are
    the estimator's seeded stream (`XseqStream`) of an integer
    `random_state`; when it is None the fresh-seed word is set and the member
    draws OS entropy at every fit, as the estimator's own fit does.
  * `mlp_member_pack` (PACK): the fitted attributes the estimator's own fit
    writes (`coefs_`, `intercepts_`, the curve and the counters), from the
    member state's blocks; `classes_` is the caller's PACK.
  * `mlp_member_state` (UNPACK): a member state from a fitted estimator.

SERIAL BY NATURE: one member's admission or publication (record reads and
one copy per fitted layer); a caller runs its members in parallel.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.memory import unsafe_memcpy
from bindings.py_balanced import py_fields, py_type, py_contains
from bindings.py_scalars import builtin_types
from bindings.classical_arrays_door import classical_address
from bindings.member_view_array_pack import member_view_array
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view, member_held_object_extra,
)
from bindings.fit_loop_pack import fit_loop_pack
from bindings.sequential_arrays_door import sequential_array
from bindings.xseq_keys_unpack import XSEQ_OPN_MLP_FIT, XSEQ_OPN_MLP_PREDICT_PROBA
from providers.python.xseq_public_lifecycle_pyapi_door import xseq_public_labels
from core.member_families import MEMBER_FAMILY_MLP
from core.member_abi import (
    member_resolve_family, MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_FIT_CHECKPOINT, MEMBER_I32, MEMBER_I64,
)
from bindings.member_owner_unpack import MemberOwner
from bindings.py_balanced import py_get, py_item, py_setitem, py_call
from bindings.xseq_keys_unpack import xseq_keys, XseqKeys
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.xseq_native_common_door import (
    xseq_route, xseq_neural_provider, xseq_zeros, xseq_addr, xseq_curve_list, xseq_int, xseq_float, xseq_truth,
    XseqStream, xseq_input, xseq_reshape,
)
from bindings.xseq_neural_native_door import (
    _mlp_check, _mlp_hidden, _opt_real, _entry, _mlp_pack, _mlp_layer_copy, xseq_readonly_view,
    _attr, _field, _class_keys, _codes_against, xseq_labels, xseq_take, xseq_as_f32_c,
)
from bindings.xseq_score_native_door import _metrics_key
from providers.python.device_route_boundary_door import DeviceRouteOwner
from core.entry_table import EntryRef
from core.seq_member_rows import seq_rows_admit
from core.metrics_entry_table import metrics_r2_entry
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE, MEMBER_F64,
)
from sequence.xseq_neural_run import xseq_run_copy_f32, xseq_run_mlp_out_name, xseq_run_mlp_output_check


def mlp_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator (a meta member: admitted once per member)."""
    _ = _mlp_admit(model, fields, kind, context, owner, False, False, False)
    return True


def _mlp_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    mut owner: MemberOwner, refit: Bool, checked: Bool, predict_only: Bool) raises -> MemberHeldView:
    """The admission of `mlp_member_admit`. `refit`: the public fit; the
    state `model` holds for the same route owner and context is read once
    (`member_held_route_plan`, one record read) and returned, and its
    route's R^2 slot is reused, so only the estimator's first fit on a
    route resolves that entry. `checked` (audit A7, wave 5): the caller ran
    `_mlp_check` already (the public fit runs it before X, the old door's
    order). `predict_only` (audit A7, wave 5): the public predict's import of
    a fitted model (a miss), which reads only what the old predict read
    (the activation and the route): the fit-only settings are not checked or
    read, and the NEW words carry neutral valid fit words (no hidden widths:
    an IMPORT takes the fitted widths), so a setting the old predict ignored
    is not refused there."""
    var nk = xseq_keys()
    if not checked and not predict_only:
        _mlp_check(fields, context)
    var hidden = List[Int]() if predict_only else _mlp_hidden(fields, context)
    var held = xseq_route(model, fields, context)
    var model_provider = xseq_neural_provider(held.entries)
    var output_provider = xseq_neural_provider(held.output)
    var model_entry = _entry(model_provider)
    var output_entry = _entry(output_provider)
    # The device, tier and vendor words of the resolved image, as the route
    # record `xseq_route` keeps them; its glue entry is not a member slot.
    var route = held.owner.downcast_value_ptr[DeviceRouteOwner]()[].route
    route.entry = EntryRef(model_entry.call, model_entry.workspace)
    route.second = EntryRef(output_entry.call, output_entry.workspace)
    route.has_second = True
    var prior = MemberHeldView()
    if refit:
        prior = member_held_route_plan(model, held.owner, context)
    if kind == 0 and prior.published:
        # The R^2 slot the held state's plan already carries for this route
        # owner and context (resolved, or found missing, at an earlier fit):
        # a refit looks nothing up again.
        route.third = prior.plan.route.third
        route.has_third = prior.plan.route.has_third
    elif kind == 0:
        # The R^2 entry of the route's metrics image, read once here (the
        # estimator's own score door reads it per call). An installation
        # without that image leaves the slot empty: the member's score then
        # refuses in words and fit / predict are unaffected.
        try:
            var key = _metrics_key(held)
            route.third = EntryRef(metrics_r2_entry(key), 0)
            route.has_third = True
        except:
            route.has_third = False
    seq_rows_admit(route)
    owner.plan.route = route
    var activation = xseq_int(py_item(context, nk[].k_xseq_mlp_activations)[py_item(fields, nk[].k_activation)])
    if predict_only:
        # kind, activation, adam, constant rate, learning_rate_init 0.001, the five optimizer reals 0,
        # alpha 0, tol 0, no Nesterov, no shuffle, batch "auto", max_iter 1, n_iter_no_change 1, seed 0,
        # no hidden widths, the fresh-seed word: valid for `_checked_words`, read by no import or predict.
        var neutral: List[Float64] = [
            Float64(kind), Float64(activation), 0.0, 0.0, 0.001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0,
        ]
        owner.plan.params = neutral^
        owner.pins = Python.tuple(held.owner, model_provider, output_provider, held.metrics)
        return prior^
    var solver = xseq_int(py_item(context, nk[].k_xseq_mlp_solvers)[py_item(fields, nk[].k_solver)])
    var rate = xseq_int(py_item(context, nk[].k_xseq_mlp_rates)[py_item(fields, nk[].k_learning_rate)])
    var requested = py_item(fields, nk[].k_batch_size)
    var batch = 0
    if not Bool(py=requested == PythonObject("auto")):
        batch = max(1, xseq_int(requested))
    var random_state = py_get(fields, nk[].k_random_state)
    var fresh = random_state is None
    var seed = UInt64(0)
    if not fresh:
        seed = XseqStream(random_state, context).seed
    var words: List[Float64] = [
        Float64(kind), Float64(activation), Float64(solver), Float64(rate),
        _opt_real(py_item(fields, nk[].k_learning_rate_init)), _opt_real(py_item(fields, nk[].k_beta_1)),
        _opt_real(py_item(fields, nk[].k_beta_2)), _opt_real(py_item(fields, nk[].k_epsilon)),
        _opt_real(py_item(fields, nk[].k_momentum)), _opt_real(py_item(fields, nk[].k_power_t)),
        _opt_real(py_item(fields, nk[].k_alpha)), _opt_real(py_item(fields, nk[].k_tol)),
        1.0 if xseq_truth(py_item(fields, nk[].k_nesterovs_momentum)) else 0.0,
        1.0 if xseq_truth(py_item(fields, nk[].k_shuffle)) else 0.0,
        Float64(batch), Float64(xseq_int(py_item(fields, nk[].k_max_iter))),
        Float64(xseq_int(py_item(fields, nk[].k_n_iter_no_change))),
        Float64(Int(seed & 0xFFFFFFFF)), Float64(Int(seed >> 32)), Float64(len(hidden)),
        1.0 if fresh else 0.0,
    ]
    for l in range(len(hidden)):  # driver-loop: over hidden layer widths
        words.append(Float64(hidden[l]))
    owner.plan.params = words^
    # The route owner pins the images; the providers own the workspaces the
    # route's first two slots carry.
    owner.pins = Python.tuple(held.owner, model_provider, output_provider, held.metrics)
    return prior^


def mlp_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the estimator's own fit does (the same names, so its own predict,
    predict_proba and score work on the result)."""
    var nk = xseq_keys()
    var call = MemberCall(plan.route, state)
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var n_iter = Int(scalars[0])
    var loss = scalars[1]
    var best = scalars[2]
    var t = Int(scalars[3])
    var out_act = Int(scalars[4])
    var outputs = Int(scalars[5])
    var features = Int(scalars[7])
    call.block = MEMBER_BLOCK_FAMILY + 1
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var widths = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var sizes = List[Int]()
    for l in range(call.dst.cols):  # driver-loop: over network layers
        sizes.append(Int(widths[l]))
    call.block = MEMBER_BLOCK_FAMILY
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var total = call.dst.cols
    var params = xseq_zeros(Python.tuple(total), context)
    xseq_run_copy_f32(Int(py=xseq_addr(params)), call.dst.data, total)
    var coefs = Python.list()
    var intercepts = Python.list()
    var offset = 0
    for l in range(len(sizes) - 1):  # driver-loop: over network layers
        var fi = sizes[l]
        var fo = sizes[l + 1]
        _ = py_call(coefs.append, xseq_readonly_view(_mlp_layer_copy(params, offset, Python.tuple(fi, fo), fi * fo,
            context)))
        offset += fi * fo
        _ = py_call(intercepts.append, xseq_readonly_view(_mlp_layer_copy(params, offset, Python.tuple(fo), fo,
            context)))
        offset += fo
    _ = params
    call.block = MEMBER_BLOCK_FAMILY + 2
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var curve = xseq_zeros(Python.tuple(max(n_iter, 1)), context)
    xseq_run_copy_f32(Int(py=xseq_addr(curve)), call.dst.data, min(n_iter, call.dst.cols))
    py_setitem(fields, nk[].k_n_outputs_, outputs)
    py_setitem(fields, nk[].k_n_layers_, len(sizes))
    py_setitem(fields, nk[].k_out_activation_, PythonObject(xseq_run_mlp_out_name(out_act)))
    py_setitem(fields, nk[].k_n_features_in_, features)
    if plan.kind == 1:
        py_setitem(fields, nk[].k__LOSS_CODE, 1 if outputs == 1 else 2)
    else:
        # The member's y is a (rows, outputs) view: one output predicts 1-D.
        py_setitem(fields, nk[].k__y_1d, outputs == 1)
    py_setitem(fields, nk[].k_coefs_, coefs)
    py_setitem(fields, nk[].k_intercepts_, intercepts)
    py_setitem(fields, nk[].k_n_iter_, n_iter)
    py_setitem(fields, nk[].k_loss_curve_, xseq_curve_list(curve, n_iter))
    py_setitem(fields, nk[].k_loss_, loss)
    py_setitem(fields, nk[].k_best_loss_, best)
    py_setitem(fields, nk[].k_t_, t)
    _ = curve


def mlp_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of `model`.
    The caller frees it (`member_free`)."""
    var nk = xseq_keys()
    if py_get(fields, nk[].k_coefs_) is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var columns = xseq_int(py_item(fields, nk[].k_n_features_in_))
    var call = member_new(plan)
    try:
        # The estimator's own admission and packing of its fitted layers.
        _mlp_fields_import(fields, context, plan, columns, False, call)
    except error:
        member_free(plan, call)
        raise error
    return call.state


# ---------------------------------------------------------------- the public door (lane typed-core-L7, wave 4c)
#
# MLPRegressor / MLPClassifier `fit`, `partial_fit`, `predict` and
# `predict_proba` are UNPACK -> the MLP member (training/mlp_member.mojo) ->
# PACK on THE VIEW HOLD (bindings/member_held_view_door.mojo), moved here
# from bindings/xseq_neural_native_door.mojo (`_mlp_fit`, `_mlp_forward`,
# `xseq_mlp`; recoverable at the parent of this commit). The kernels are the
# door's: Glorot draws, MLP_FIT (with the checkpoint words), the curve
# minimum, MLP_PREDICT, the threshold / argmax, on the same route entries.
#
# BLOCKS -> public attributes (every array a read-only VIEW of the state,
# pinned by the hold's owner; no copy):
#   coefs_[l], intercepts_[l]  -> slices of the parameter block (compared:
#                                 predict reads them; views in the order
#                                 coefs_[0], intercepts_[0], coefs_[1], ...)
#   _optimizer_state_          -> (moments, progress (int64), order or None,
#                                 solver, activation, numeric mode): views of
#                                 the checkpoint blocks
#   n_iter_, loss_, best_loss_, t_, n_outputs_, n_features_in_, n_layers_,
#   out_activation_, loss_curve_, fit_loop_ -> words
# HOLD WORDS: activation, output activation, n_outputs_, n_features_in_ (the
# fields the old predict read per call); plan key: the route owner.

comptime _MLP_MOMENTS = MEMBER_BLOCK_FAMILY + 3
comptime _MLP_PROGRESS = MEMBER_BLOCK_FAMILY + 4
comptime _MLP_ORDER = MEMBER_BLOCK_FAMILY + 5
comptime _MLP_LOOP = MEMBER_BLOCK_FAMILY + 6


def _mlp_words(fields: PythonObject, context: PythonObject) raises -> List[Float64]:
    """The hold's words: what the old predict read from the fields per call."""
    var nk = xseq_keys()
    var activation = Int(py=py_item(context, nk[].k_xseq_mlp_activations)[py_item(fields, nk[].k_activation)])
    var out_act = Int(py=py_item(context, nk[].k_xseq_mlp_outputs)[py_item(fields, nk[].k_out_activation_)])
    var words: List[Float64] = [Float64(activation), Float64(out_act),
        Float64(xseq_int(py_item(fields, nk[].k_n_outputs_))), Float64(xseq_int(py_item(fields, nk[].k_n_features_in_)))]
    return words^


def _mlp_keys(fields: PythonObject) raises -> List[Int]:
    """THE OBJECT KEY (audit A7b, wave 5; bindings/member_held_view_door.mojo): the data address AND the
    identity of coefs_[0], intercepts_[0], coefs_[1], ... (each the object the address is read from); empty
    (a miss: the import admits, or refuses, them) when they are not arrays. Before, the address alone: a
    same-start-address array (`coefs_[0][:, :1]`, a reshape, a dtype view) hit the held state where the old
    door packed the new array per call."""
    var nk = xseq_keys()
    var coefs = py_item(fields, nk[].k_coefs_)
    var intercepts = py_item(fields, nk[].k_intercepts_)
    var keys = List[Int]()
    try:
        if len(coefs) != len(intercepts):
            return List[Int]()
        for l in range(len(coefs)):  # driver-loop: over fitted layers
            var coef = coefs[l]
            var intercept = intercepts[l]
            member_held_key(keys, coef, Int(py=classical_address(coef)))
            member_held_key(keys, intercept, Int(py=classical_address(intercept)))
    except:
        return List[Int]()
    return keys^


def _mlp_owner(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    predict_only: Bool) raises -> MemberOwner:
    """UNPACK of a fit or an import: the estimator's admission (its settings
    checks, route, providers and NEW words, as the old fit read them per
    call; the caller ran `_mlp_check`) and the member entry: the held
    state's when made for this route, else resolved once (the estimator's
    first fit). `predict_only`: the predict's import (`_mlp_admit`)."""
    var owner = MemberOwner()
    var prior = _mlp_admit(model, fields, kind, context, owner, True, True, predict_only)
    owner.plan.family = MEMBER_FAMILY_MLP
    owner.plan.kind = kind
    if prior.published:
        owner.plan.member = prior.plan.member
    else:
        owner.plan.member = member_resolve_family(MEMBER_FAMILY_MLP, owner.plan.route)
    return owner^


def _mlp_fields_import(fields: PythonObject, context: PythonObject, plan: MemberPlan, columns: Int,
    check_outputs: Bool, mut call: MemberCall, query: Bool = False) raises:
    """IMPORT the fitted layers and counters of `fields` into `call.state`:
    the estimator's own admission and packing of its layers against
    `columns` (`_mlp_pack`, one copy), as the old door's predict and
    partial_fit did per call; `check_outputs`: the predict's output check."""
    var nk = xseq_keys()
    var coefs = py_get(fields, nk[].k_coefs_)
    if coefs is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var packed = _mlp_pack(coefs, py_item(fields, nk[].k_intercepts_), columns, context)
    var params = packed[0]
    var hidden = packed[1]
    var outputs = Int(py=packed[3])
    if check_outputs:
        xseq_run_mlp_output_check(outputs, Int(py=py_item(fields, nk[].k_n_outputs_)))
    var widths: List[Float64] = [Float64(columns)]
    for l in range(len(hidden)):  # driver-loop: over hidden layer widths
        widths.append(Float64(Int(py=hidden[l])))
    widths.append(Float64(outputs))
    var out_act = xseq_int(py_item(context, nk[].k_xseq_mlp_outputs)[py_item(fields, nk[].k_out_activation_)])
    var classes = 0
    if plan.kind == 1:
        var labels = py_get(fields, nk[].k_classes_)
        classes = len(labels) if labels is not None else (2 if outputs == 1 else outputs)
    var counters: List[Float64] = [0.0, 0.0, 0.0, 0.0]
    if query:
        # wave 6 lane ANB (`query`: the predict's hold miss): the old predict (f2ed0dbf1e
        # bindings/xseq_neural_native_door.mojo `xseq_mlp` :1840-1880) never read n_iter_, loss_, best_loss_ or t_.
        # Before, a present None (scikit-learn leaves best_loss_ None under early_stopping) or a non-number refused
        # predict. Now each is an export word only (the miss re-points coefs_ / intercepts_ alone), 0 when absent
        # or not convertible. The partial_fit and META imports keep their conversions.
        try:
            counters[0] = Float64(xseq_int(py_get(fields, nk[].k_n_iter_, PythonObject(0))))
        except:
            counters[0] = 0.0
        try:
            counters[1] = xseq_float(py_get(fields, nk[].k_loss_, PythonObject(0.0)))
        except:
            counters[1] = 0.0
        try:
            counters[2] = xseq_float(py_get(fields, nk[].k_best_loss_, PythonObject(0.0)))
        except:
            counters[2] = 0.0
        try:
            counters[3] = Float64(xseq_int(py_get(fields, nk[].k_t_, PythonObject(0))))
        except:
            counters[3] = 0.0
    else:
        counters[0] = Float64(xseq_int(py_get(fields, nk[].k_n_iter_, PythonObject(0))))
        counters[1] = xseq_float(py_get(fields, nk[].k_loss_, PythonObject(0.0)))
        counters[2] = xseq_float(py_get(fields, nk[].k_best_loss_, PythonObject(0.0)))
        counters[3] = Float64(xseq_int(py_get(fields, nk[].k_t_, PythonObject(0))))
    var scalars: List[Float64] = [
        counters[0], counters[1], counters[2], counters[3], Float64(out_act), Float64(outputs),
        Float64(classes), Float64(columns),
    ]
    call.block = MEMBER_BLOCK_FAMILY
    call.x = MemberMatrix(Int(py=xseq_addr(params)), 1, Int(py=params.size))
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    call.block = MEMBER_BLOCK_FAMILY + 1
    call.x = MemberMatrix(Int(widths.unsafe_ptr()), 1, len(widths), MEMBER_F64)
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    call.block = MEMBER_BLOCK_SCALARS
    call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
    call.classes = classes
    call.flags = MEMBER_IMPORT_DONE
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    call.flags = 0
    _ = params
    _ = packed
    _ = len(widths)
    _ = len(scalars)


def _mlp_state_views(plan: MemberPlan, state: Int, mut views: List[Int]) raises -> List[Int]:
    """The layer widths of `state` and, into `views`, the address of every
    layer's coefs / intercepts in its parameter block (EXPORT). `state` is
    not held yet: on a raise it is freed here (error path only)."""
    var call = MemberCall(plan.route, state)
    try:
        call.block = MEMBER_BLOCK_FAMILY + 1
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var width_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        var sizes = List[Int]()
        for l in range(call.dst.cols):  # driver-loop: over network layers
            sizes.append(Int(width_words[l]))
        call.block = MEMBER_BLOCK_FAMILY
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var base = call.dst.data
        var offset = 0
        for l in range(len(sizes) - 1):  # driver-loop: over network layers
            views.append(base + 4 * offset)
            offset += sizes[l] * sizes[l + 1]
            views.append(base + 4 * offset)
            offset += sizes[l + 1]
        return sizes^
    except error:
        member_free(plan, call)
        raise error^


def _mlp_keep(model: PythonObject, owner: MemberOwner, context: PythonObject, state: Int,
    var words: List[Float64]) raises -> PythonObject:
    """`member_held_object_keep` of `state` (THE OBJECT FORM, step 1: no key
    yet; the caller identifies the published views). The hold's only raise
    before it allocates the owner is its type refusal: then the state is
    still the caller's and is freed here; any later raise is the owner's to
    free."""
    try:
        return member_held_object_keep(model, owner.pins[0], context, owner.pins, owner.plan, state, words^)
    except error:
        if not member_held_type_ready():
            var call = MemberCall(owner.plan.route, state)
            member_free(owner.plan, call)
        raise error^


def _mlp_publish_views(model: PythonObject, fields: PythonObject, owner: MemberOwner, state: Int,
    var words: List[Float64], context: PythonObject, mut keys: List[Int]) raises -> PythonObject:
    """PACK: keep `state` in the hold (its owner frees it from here) and
    point coefs_ / intercepts_ at read-only views of its parameter block.
    A raise before the hold takes `state` frees it here (`_mlp_state_views`,
    `_mlp_keep`); from the hold on, its owner frees it. THE OBJECT FORM
    (audit A7b, wave 5): `keys` gets each published view's (address,
    identity) in `_mlp_keys`'s order; the caller gives them to the owner
    (`member_held_view_identify`, with the checkpoint's extras at a fit).
    Each published object is the root of its base chain (`xseq_readonly_view`:
    an ndarray over a memoryview), the object form's condition."""
    var nk = xseq_keys()
    var views = List[Int]()
    var sizes = _mlp_state_views(owner.plan, state, views)
    var keeper = _mlp_keep(model, owner, context, state, words^)
    var lifecycle = py_item(context, nk[].k_xseq_lifecycle_context)
    # The old door's fitted arrays were always ndarrays (`sequential_array`); `member_view_array` makes one
    # only when NumPy is connected to `lifecycle`, a NumPy-free shared context until someone connects it
    # (audit A7, wave 5). Connect it here: one native dict probe once connected.
    classical_connect_numpy(lifecycle)
    var coefs = Python.list()
    var intercepts = Python.list()
    for l in range(len(sizes) - 1):  # driver-loop: over network layers
        var coef = xseq_readonly_view(member_view_array(keeper, views[2 * l], sizes[l], sizes[l + 1], "<f4",
            lifecycle))
        var intercept = xseq_readonly_view(member_view_array(keeper, views[2 * l + 1], sizes[l + 1], 0, "<f4",
            lifecycle))
        member_held_key(keys, coef, views[2 * l])
        member_held_key(keys, intercept, views[2 * l + 1])
        _ = py_call(coefs.append, coef)
        _ = py_call(intercepts.append, intercept)
    py_setitem(fields, nk[].k_coefs_, coefs)
    py_setitem(fields, nk[].k_intercepts_, intercepts)
    return keeper


def _mlp_checkpoint_vector(value: PythonObject, dtype: PythonObject, context: PythonObject) raises -> PythonObject:
    """Pin the checkpoint's original words. Optimizer state always has a one-dimensional native layout."""
    var nk = xseq_keys()
    var ndarray = py_item(context, nk[].k_xseq_ndarray)
    if py_type(value) is not ndarray:
        raise Error("TypeError: MLP optimizer checkpoint vectors must be native ndarrays")
    var view = py_call(ndarray.view, value)
    if (Int(py=view.ndim) != 1 or not Bool(py=view.dtype == dtype)
            or not Bool(py=view.flags.c_contiguous) or not Bool(py=view.flags.aligned)):
        raise Error("ValueError: invalid MLP optimizer checkpoint vector layout")
    return view


def _mlp_same_checkpoint(held: MemberHeldView, kept: PythonObject, fields: PythonObject) raises -> Bool:
    """The published checkpoint and counters are still the held state's. THE OBJECT FORM (audit A7b, wave 5):
    the moments and progress vectors are the owner's extra keys 0 and 1 (address AND identity of the views
    the fit published, `member_held_object_extra`); before, their addresses alone were compared with the
    exported blocks (two EXPORT calls), so a same-start-address array in `_optimizer_state_` was taken for
    the held checkpoint. An owner kept by a predict's import has no extras: a miss, as before (its state
    held no checkpoint)."""
    var nk = xseq_keys()
    var call = MemberCall(held.plan.route, held.state)
    try:
        var moments = kept[0]
        var progress = kept[1]
        if not member_held_object_extra(held, 0, moments, Int(py=classical_address(moments))):
            return False
        if not member_held_object_extra(held, 1, progress, Int(py=classical_address(progress))):
            return False
        call.block = MEMBER_BLOCK_SCALARS
        _ = member_call(held.plan.member, MEMBER_OP_EXPORT, call)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        return (Bool(py=py_item(fields, nk[].k_n_iter_) == PythonObject(Int(scalars[0])))
            and Bool(py=py_item(fields, nk[].k_t_) == PythonObject(Int(scalars[3])))
            and Bool(py=py_item(fields, nk[].k_best_loss_) == PythonObject(scalars[2])))
    except:
        return False


def _mlp_resume(model: PythonObject, fields: PythonObject, owner: MemberOwner, x: PythonObject, rows: Int, d: Int,
    context: PythonObject, mut call: MemberCall) raises -> PythonObject:
    """UNPACK of a continued partial_fit into the new state `call.state`:
    the door's checkpoint checks, then the held state's parameters (copied,
    as the door packed them) and its checkpoint (moments and order LENT,
    read in place, as the door read the checkpoint), or, on a miss, the
    same from the fields. Returns what pins the lent words."""
    var bt = builtin_types()
    var nk = xseq_keys()
    var kept = _field(fields, "_optimizer_state_", PythonObject(None))
    if kept is None:
        raise Error("ValueError: this fitted MLP has no saved optimizer state; fit it again before partial_fit")
    if py_type(kept) is not bt[].t_tuple or len(kept) != 6:
        raise Error("ValueError: invalid MLP optimizer checkpoint")
    if py_type(kept[3]) is not bt[].t_int or py_type(kept[4]) is not bt[].t_int or py_type(kept[5]) is not bt[].t_int:
        raise Error("TypeError: MLP optimizer checkpoint tags must be exact integers")
    var solver = Int(owner.plan.params[2])
    var activation = Int(owner.plan.params[1])
    var mode = owner.plan.route.mode
    if Int(py=kept[3]) != solver or Int(py=kept[4]) != activation or Int(py=kept[5]) != mode:
        raise Error("ValueError: partial_fit requires the same solver, activation and numerical mode")
    # The loss history's length is checked by the member's counters check
    # (`call.block` at PARTIAL_FIT, `_mlp_public_fit`), after the layout and
    # vector checks, the old door's order (audit A7, wave 5: it was checked here,
    # before them).
    var held = member_held_object_view(model, owner.pins[0], context, _mlp_keys(fields), _mlp_words(fields, context))
    if held.published and _mlp_same_checkpoint(held, kept, fields):
        var src = MemberCall(held.plan.route, held.state)
        var blocks: List[Int] = [MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_FAMILY + 1, _MLP_PROGRESS, _MLP_MOMENTS, _MLP_ORDER,
                                 MEMBER_BLOCK_SCALARS]
        for i in range(len(blocks)):  # driver-loop: over the six fitted blocks a continued state takes
            src.block = blocks[i]
            _ = member_call(held.plan.member, MEMBER_OP_EXPORT, src)
            if blocks[i] == _MLP_ORDER and src.dst.rows == 0:
                continue
            call.block = blocks[i]
            call.x = src.dst
            call.flags = MEMBER_FIT_CHECKPOINT
            if blocks[i] == MEMBER_BLOCK_SCALARS:
                call.classes = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=src.dst.data)[6])
                call.flags = MEMBER_FIT_CHECKPOINT | MEMBER_IMPORT_DONE
            _ = member_call(owner.plan.member, MEMBER_OP_IMPORT, call)
        call.flags = 0
        return held.keeper
    # A miss (a loaded, cloned or edited model): the door's own admission of
    # the fields and of the checkpoint vectors.
    _mlp_fields_import(fields, context, owner.plan, d, False, call)
    var moments = _mlp_checkpoint_vector(kept[0], x.dtype, context)
    var progress = _mlp_checkpoint_vector(kept[1], py_item(context, nk[].k_int64), context)
    var order = PythonObject(None)
    call.flags = MEMBER_FIT_CHECKPOINT
    call.block = _MLP_PROGRESS
    call.x = MemberMatrix(Int(py=xseq_addr(progress)), 1, Int(py=progress.size), MEMBER_I64)
    _ = member_call(owner.plan.member, MEMBER_OP_IMPORT, call)
    call.block = _MLP_MOMENTS
    call.x = MemberMatrix(Int(py=xseq_addr(moments)), 1, Int(py=moments.size))
    _ = member_call(owner.plan.member, MEMBER_OP_IMPORT, call)
    if mode == 0 and xseq_truth(py_item(fields, nk[].k_shuffle)) and kept[2] is not None:
        order = _mlp_checkpoint_vector(kept[2], x.dtype, context)
        call.block = _MLP_ORDER
        call.x = MemberMatrix(Int(py=xseq_addr(order)), 1, Int(py=order.size))
        _ = member_call(owner.plan.member, MEMBER_OP_IMPORT, call)
    call.flags = 0
    return Python.tuple(moments, progress, order)


def _mlp_pack_head(fields: PythonObject, nk: UnsafePointer[XseqKeys, MutUntrackedOrigin], plan: MemberPlan,
    state: Int, o: Int, d: Int) raises -> List[Float64]:
    """PACK before the hold: the fitted state's eight scalar words, and
    n_outputs_, n_layers_, out_activation_, n_features_in_ in the old
    door's order. `state` is not held yet: on a raise it is freed here
    (error path only)."""
    var out = MemberCall(plan.route, state)
    try:
        out.block = MEMBER_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, out)
        var scalars = List[Float64](length=8, fill=0.0)
        unsafe_memcpy(dest=scalars.unsafe_ptr(),
                      src=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=out.dst.data), count=8)
        var out_act = Int(scalars[4])
        out.block = MEMBER_BLOCK_FAMILY + 1
        _ = member_call(plan.member, MEMBER_OP_EXPORT, out)
        var layers = out.dst.cols
        py_setitem(fields, nk[].k_n_outputs_, o)
        py_setitem(fields, nk[].k_n_layers_, layers)
        py_setitem(fields, nk[].k_out_activation_, PythonObject(xseq_run_mlp_out_name(out_act)))
        py_setitem(fields, nk[].k_n_features_in_, d)
        return scalars^
    except error:
        member_free(plan, out)
        raise error^


def _mlp_public_fit(model: PythonObject, fields: PythonObject, x_source: PythonObject, target: PythonObject,
    kind: Int, classes: Int, partial: Bool, context: PythonObject) raises:
    """`_BaseMLP._fit`: NEW (+ the continued state's IMPORT) + FIT or
    PARTIAL_FIT under MEMBER_FIT_CHECKPOINT, then PACK as views. `target`
    is the regressor's float32 rows x outputs or the classifier's int32
    codes; `classes` the classifier's class count."""
    var bt = builtin_types()
    var nk = xseq_keys()
    # The old door's order (audit A7, wave 5): the settings, X, then the hidden sizes and the route
    # (`_mlp_owner`), then the shapes. Wave 4c admitted (hidden sizes included) before X.
    _mlp_check(fields, context)
    var x = xseq_as_f32_c(x_source, 2, "X", context)
    var owner = _mlp_owner(model, fields, kind, context, False)
    var rows = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var o = Int(py=target.shape[1]) if kind == 0 else (1 if classes == 2 else classes)
    if rows == 0 or d == 0 or o == 0 or Int(py=target.shape[0]) != rows:
        raise Error("ValueError: X and y must have the same nonzero sample count and nonempty feature/output axes")
    var continuing = partial and py_contains(fields, nk[].k_coefs_)
    var call = member_new(owner.plan)
    var lent = PythonObject(None)
    try:
        if continuing:
            lent = _mlp_resume(model, fields, owner, x, rows, d, context, call)
        call.x = MemberMatrix(Int(py=xseq_addr(x)), rows, d)
        if kind == 0:
            call.y = MemberMatrix(Int(py=xseq_addr(target)), rows, o)
        else:
            call.y = MemberMatrix(Int(py=xseq_addr(target)), rows, 1, MEMBER_I32)
        call.classes = classes
        call.flags = MEMBER_FIT_CHECKPOINT
        # A continued partial_fit: the loss history's length for the member's
        # counters check (training/mlp_member.mojo, `call.block` at PARTIAL_FIT).
        call.block = len(py_item(fields, nk[].k_loss_curve_)) if continuing else 0
        # The state is NEW with this call's settings: no words to renew.
        call.params = 0
        call.param_count = 0
        var py = Python()
        with GILReleased(py):
            _ = member_call(owner.plan.member, MEMBER_OP_PARTIAL_FIT if partial else MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = lent
        _ = owner
        _ = x
        member_free(owner.plan, call)
        raise error^
    _ = x  # keep the Python object alive through the native call above
    _ = target  # keep the Python object alive through the native call above
    _ = lent  # the lent checkpoint words stay readable through the run above
    # PACK, in the old door's attribute order.
    var scalars = _mlp_pack_head(fields, nk, owner.plan, call.state, o, d)
    var words: List[Float64] = [owner.plan.params[1], scalars[4], scalars[5], scalars[7]]
    var out = MemberCall(owner.plan.route, call.state)
    var keys = List[Int]()
    var keeper = _mlp_publish_views(model, fields, owner, call.state, words^, context, keys)
    var lifecycle = py_item(context, nk[].k_xseq_lifecycle_context)
    py_setitem(fields, nk[].k_n_iter_, Int(scalars[0]))
    out.block = _MLP_LOOP
    _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, out)
    var loop = List[Int64](length=out.dst.cols, fill=Int64(0))
    unsafe_memcpy(dest=loop.unsafe_ptr(), src=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=out.dst.data),
                  count=out.dst.cols)
    py_setitem(fields, nk[].k_fit_loop_, fit_loop_pack(loop))
    var losses: PythonObject
    if continuing:
        losses = py_item(fields, nk[].k_loss_curve_)
        _ = py_call(bt[].t_list.append, losses, PythonObject(scalars[1]))
    else:
        out.block = MEMBER_BLOCK_FAMILY + 2
        _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, out)
        # One view of the curve block (the old door's curve was an array).
        var curve = member_view_array(keeper, out.dst.data, max(out.dst.cols, 1), 0, "<f4", lifecycle)
        losses = xseq_curve_list(curve, out.dst.cols)
        _ = curve
    py_setitem(fields, nk[].k_loss_curve_, losses)
    py_setitem(fields, nk[].k_loss_, scalars[1])
    py_setitem(fields, nk[].k_best_loss_, scalars[2])
    py_setitem(fields, nk[].k_t_, Int(scalars[3]))
    # _optimizer_state_: read-only views of the checkpoint blocks.
    out.block = _MLP_MOMENTS
    _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, out)
    var moments = xseq_readonly_view(member_view_array(keeper, out.dst.data, out.dst.cols, 0, "<f4", lifecycle))
    # THE OBJECT FORM's extras (audit A7b, wave 5): the two vectors `_mlp_same_checkpoint` compares at a
    # continued partial_fit, keyed by address and identity (extras 0 and 1, in that order).
    var extras = List[Int](capacity=4)
    member_held_key(extras, moments, out.dst.data)
    out.block = _MLP_PROGRESS
    _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, out)
    var progress_f8 = member_view_array(keeper, out.dst.data, out.dst.cols, 0, "<f8", lifecycle)
    var progress = xseq_readonly_view(py_call(progress_f8.view, py_item(context, nk[].k_int64)))
    member_held_key(extras, progress, out.dst.data)
    member_held_view_identify(keeper, keys, extras)
    out.block = _MLP_ORDER
    _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, out)
    var order = PythonObject(None)
    if out.dst.rows > 0:
        order = xseq_readonly_view(member_view_array(keeper, out.dst.data, out.dst.cols, 0, "<f4", lifecycle))
    var checkpoint = Python.tuple(moments, progress, order, Int(owner.plan.params[2]), Int(owner.plan.params[1]),
                                  owner.plan.route.mode)
    py_setitem(fields, PythonObject("_optimizer_state_"), checkpoint)
    _ = keeper  # the owner keeps the state (and every block read above) alive


def _mlp_public_forward(model: PythonObject, fields: PythonObject, source: PythonObject, kind: Int, operation: Int,
    context: PythonObject) raises -> PythonObject:
    """predict / predict_proba on the held state; a miss (first call after a
    load or clone, an edited field) imports the fields once and points
    coefs_ / intercepts_ at the new state's views."""
    var bt = builtin_types()
    var nk = xseq_keys()
    var x = xseq_as_f32_c(source, 2, "X", context)
    var rows = Int(py=x.shape[0])
    var columns = Int(py=x.shape[1])
    # The old door's order (f2ed0dbf1e bindings/xseq_neural_native_door.mojo `_mlp_forward`): the width check right
    # after X, before the fitted arrays, the activation codes and the route; a wrong-width X together with an edited
    # setting or route raised the width words first (round 2 R2-NN; de1a84629b checked it after them, and on a hit
    # only in the member). The member's own check stays (same words). Per call: the one field read and compare the
    # old door made per call.
    var n_features = py_item(fields, nk[].k_n_features_in_)
    if not Bool(py=PythonObject(columns) == n_features):
        raise Error("X has " + String(columns) + " features, the model was fitted on "
                    + String(py=py_call(bt[].t_str, n_features)))
    var route = xseq_route(model, fields, context)
    var words = _mlp_words(fields, context)
    var outputs = Int(words[2])
    var held = member_held_object_view(model, route.owner, context, _mlp_keys(fields), words)
    var plan: MemberPlan
    var state: Int
    var keeper: PythonObject
    if held.published:
        # The hold's own copy of the plan, moved out (audit round 1 R1-NN, as lane L10 did for the RNN door): the
        # second copy per predict (`held.plan.copy()`: about 34 words and a heap list) is gone.
        plan = MemberPlan()
        swap(plan, held.plan)
        state = held.state
        keeper = held.keeper
    else:
        # The old door's order: the width check (made above, before the route), then the layers packed
        # against X's width, then the output check.
        # The import reads what the old predict read (audit A7, wave 5: no fit-time settings check).
        var owner = _mlp_owner(model, fields, kind, context, True)
        var fit = member_new(owner.plan)
        try:
            _mlp_fields_import(fields, context, owner.plan, columns, True, fit, query=True)
        except error:
            member_free(owner.plan, fit)
            raise error^
        var keys = List[Int]()
        keeper = _mlp_publish_views(model, fields, owner, fit.state, words^, context, keys)
        member_held_view_identify(keeper, keys, List[Int]())  # an import holds no checkpoint: no extras
        plan = owner.plan.copy()
        state = fit.state
    var call = MemberCall(plan.route, state)
    call.x = MemberMatrix(Int(py=xseq_addr(x)), rows, columns)
    var out: PythonObject
    var asked = MEMBER_OP_PREDICT
    if operation == XSEQ_OPN_MLP_PREDICT_PROBA:
        asked = MEMBER_OP_PREDICT_PROBA
        var width = 2 if outputs == 1 else outputs
        out = xseq_zeros(Python.tuple(rows, width), context)
        call.dst = MemberMatrix(Int(py=xseq_addr(out)), rows, width)
    elif kind == 0:
        out = xseq_zeros(Python.tuple(rows, outputs), context)
        call.dst = MemberMatrix(Int(py=xseq_addr(out)), rows, outputs)
    else:
        out = sequential_array(Python.tuple(rows), py_item(context, nk[].k_int64), context)
        call.dst = MemberMatrix(Int(py=xseq_addr(out)), rows, 1, MEMBER_I64)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, asked, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        _ = route
        _ = out
        _ = keeper
        raise released_error^
    _ = x  # keep the Python object alive through the native call above
    _ = out  # keep the Python object alive through the native call above
    _ = keeper  # the owner keeps the state alive through the call above
    _ = route.owner  # the route's images stay loaded through the call above
    if operation == XSEQ_OPN_MLP_PREDICT_PROBA:
        return out
    if kind == 0:
        if xseq_truth(py_get(fields, nk[].k__y_1d, PythonObject(False))):
            return xseq_reshape(out, Python.tuple(rows))
        return out
    return xseq_take(xseq_public_labels(fields, context), out, context)


def xseq_mlp(model: PythonObject, operation: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    # bw2-sequence (2026-11-20): the xseq code, as `xseq_rnn`. Moved here
    # from bindings/xseq_neural_native_door.mojo (lane typed-core-L7, wave
    # 4c): the label steps are the door's; fit and predict run the member.
    var fields = py_fields(model)
    var classifier = String(py=_attr(py_type(model), "_estimator_type")) == "classifier"
    var kind = 1 if classifier else 0
    var nk = xseq_keys()
    if operation == XSEQ_OPN_MLP_FIT:
        var partial = len(args) == 3
        if not classifier:
            var y = xseq_as_f32_c(args[1], 0, "y", context)
            var rank = Int(py=y.ndim)
            if rank != 1 and rank != 2:
                raise Error("ValueError: MLPRegressor requires one- or two-dimensional targets")
            if Int(py=y.shape[0]) == 0:
                raise Error("ValueError: y must contain at least one sample")
            var target = xseq_reshape(y, Python.tuple(Int(py=y.shape[0]), -1))
            _mlp_public_fit(model, fields, args[0], target, 0, 0, partial, context)
            py_setitem(fields, nk[].k__y_1d, rank == 1)
            return model
        var rank = 1
        try:
            rank = Int(py=xseq_input(args[1], context).ndim)
        except:
            rank = 1  # str labels: the flat list the label input step reads
        if rank != 1:
            raise Error("NotImplementedError: multilabel targets are not implemented")
        var label_route = xseq_route(model, fields, context)
        var classes: PythonObject
        var codes: PythonObject
        if partial:
            var continuing = py_contains(fields, nk[].k_classes_)
            if not continuing and args[2] is None:
                raise Error("ValueError: classes must be provided on the first MLPClassifier.partial_fit call")
            if args[2] is not None:
                classes = xseq_labels(args[2], label_route.entries, context)[0]
                if continuing:
                    var fitted_classes = py_item(fields, nk[].k_classes_)
                    if not Bool(py=_class_keys(classes, context) == _class_keys(fitted_classes, context)):
                        raise Error("ValueError: classes must match the first partial_fit call")
                    classes = fitted_classes
            else:
                classes = py_item(fields, nk[].k_classes_)
            codes = _codes_against[DType.int32](classes, args[1], label_route, len(args[1]), 1, PythonObject(None), context)
        else:
            var encoded = xseq_labels(args[1], label_route.entries, context)
            classes = encoded[0]
            codes = encoded[1]
        var k = len(classes)
        if k < 2:
            raise Error("ValueError: MLPClassifier needs at least two classes")
        _mlp_public_fit(model, fields, args[0], codes, 1, k, partial, context)
        py_setitem(fields, nk[].k_classes_, classes)
        py_setitem(fields, nk[].k__LOSS_CODE, 1 if k == 2 else 2)
        _ = label_route.owner
        return model
    return _mlp_public_forward(model, fields, args[0], kind, operation, context)
