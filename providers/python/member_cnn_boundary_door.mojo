# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Cnn family (CNNClassifier, kind 0).

UNPACK / PACK only (GIL held, once per member estimator, never per fold):
  * `cnn_member_admit`: the estimator's own admission of its settings
    (`_classifier_fields`, the checks `cnnclf_initialize` ran at
    construction), its route through the classifier's resolver
    (`_xcnn_route`: a hit is one record read) and the x_sequence model
    descriptor entry of that route's label provider, with the provider's
    retained workspace, in the route's first slot; the NEW words of
    core/cnn_member.mojo. The layout seed is `random_state` (0 when None,
    as `_build`); the training seed is the estimator's seeded stream
    (`XseqStream`) of an integer `random_state`, and when it is None the
    fresh-seed word is set and the member draws OS entropy at every fit.
  * `cnn_member_pack`: the fitted attributes the estimator's own fit writes
    (`cnnclf_fit`): the layer stack holding the trained arrays (read-only
    after training, as the door publishes them), `losses_`, `loss_curve_`,
    `n_features_in_`; the stale resident predict record is dropped. The
    labels are the caller's (`classes_`, written by the dispatcher).
  * `cnn_member_state`: a state holding a fitted classifier's learned arrays
    (no loss records: a state made this way exports empty loss blocks).

THE PUBLIC CLASS (lane typed-core-L7 wave 4d; it replaced the door
bindings/xcnn_classifier_native_door.mojo `cnnclf_fit` / `_run_predict` and
its resident predict record):
  * `cnn_public_fit`: the door's admission (fields, images, route, labels),
    then NEW + FIT under MEMBER_FIT_CHECKPOINT (the fit loop record kept),
    then PACK: the layer stack holds read-only VIEWS of the state's learned
    blocks (no copy; the door's own arrays were trained in place and
    published read-only), the state kept in the model's hold.
  * `cnn_public_predict`: the held state's member PREDICT / PREDICT_PROBA
    (its resident session, opened at the first predict, as the door's
    record did); a miss (a loaded, cloned, adopted or edited model) imports
    the learned arrays once and points the layers at the new views.
"""
from std.python import Python, PythonObject
from bindings.member_owner_unpack import MemberOwner
from bindings.py_balanced import py_item, py_call, py_setitem
from bindings.xcnn_keys_unpack import xcnn_keys
from bindings.xcnn_common_door import _xcnn_route, xcnn_addr, xcnn_readonly
from bindings.xcnn_classifier_native_door import (
    _b, _classifier_fields, _engine, _empty, _layout, _param_arrays, _params, _images, _contiguous, cnnclf_entry,
    cnnclf_publish_layers,
)
from bindings.mode_metadata_native_door import _fields
from bindings.neural_labels_native_unpack import neural_encode_labels, neural_decode_labels
from bindings.classical_arrays_door import classical_address
from bindings.member_view_array_pack import member_view_array
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_drop, member_held_key, member_held_object_keep,
    member_held_view_identify, member_held_object_view,
)
from bindings.member_held_owner_unpack import member_held_type_ready
from x_cnn.classifier_run import CnnClfLayout
from bindings.fit_loop_pack import fit_loop_pack
from core.member_families import MEMBER_FAMILY_CNN
from core.member_abi import (
    member_resolve_family, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_FIT_CHECKPOINT,
    MEMBER_I32,
)
from std.python._cpython import GILReleased
from std.memory import unsafe_memcpy
from bindings.xseq_native_common_door import XseqStream, xseq_neural_provider
from providers.python.device_route_boundary_door import DeviceRouteOwner
from core.entry_table import EntryRef
from core.seq_member_rows import seq_rows_admit
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE, MEMBER_F64,
)
from sequence.xseq_neural_run import xseq_run_copy_f32
from x_cnn.classifier_run import cnnclf_run_optimizer_word, cnnclf_run_features, cnnclf_run_check_labels

# The CNN member's fit-loop record block (x_cnn/cnn_member.mojo `_BLOCK_LOOP`).
comptime _CNN_LOOP = MEMBER_BLOCK_FAMILY + 4096


def cnn_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator."""
    if kind != 0:
        return False
    var own = _classifier_fields(model, context)
    _ = _cnn_admit(model, _xcnn_route(model, own, context), context, owner, False)
    owner.plan.params = _cnn_fit_words(own, context)
    return True


def _cnn_admit(model: PythonObject, held: PythonObject, context: PythonObject, mut owner: MemberOwner,
    refit: Bool) raises -> MemberHeldView:
    """The route part of `cnn_member_admit`, on the classifier's route owner
    `held` (`_xcnn_route`, which the caller resolved): the label provider,
    the member entry in the route's first slot and the pins. The NEW words
    are the caller's to set (audit A7, wave 5): the fit's
    (`_cnn_fit_words`) after its label checks, as the old door read the fit
    settings after them, or a predict's import (`_cnn_import_words`), which
    reads only what the old predict read. `refit` (the public fit, or a
    predict's import): the held state's plan for the same route owner and
    context is read once and returned, so the member entry is resolved only
    at the estimator's first fit."""
    var labels = _engine(held.downcast_value_ptr[DeviceRouteOwner]()[].cls)
    var provider = xseq_neural_provider(labels)
    var entry = cnnclf_entry(provider)
    var route = held.downcast_value_ptr[DeviceRouteOwner]()[].route
    route.entry = EntryRef(entry.call, entry.workspace)
    # Lane vdf-scope-neural2: the GPU image's member store (THE RESIDENT ROUTE).
    seq_rows_admit(route)
    owner.plan.route = route
    # The route owner pins the images; the provider owns the workspace the
    # route's first slot carries.
    owner.pins = Python.tuple(held, labels, provider)
    owner.plan.family = MEMBER_FAMILY_CNN
    owner.plan.kind = 0
    var prior = MemberHeldView()
    if refit:
        prior = member_held_route_plan(model, held, context)
        if prior.published:
            owner.plan.member = prior.plan.member
        else:
            owner.plan.member = member_resolve_family(MEMBER_FAMILY_CNN, owner.plan.route)
    return prior^


def _cnn_import_words(own: PythonObject) raises -> List[Float64]:
    """The NEW words of a predict's import (audit A7, wave 5): the layout
    the old predict door read (input_shape, kernel_size, pool_size,
    conv_channels); the fit-only words (batch_size 1, max_iter 0, no
    shuffle, sgd, no Nesterov, the optimizer reals 0, the layout seed 0, the
    fresh-seed word) hold neutral values `_new` (x_cnn/cnn_member.mojo)
    accepts. An import draws nothing and fits nothing, so none is read; a
    fit-only setting made invalid after fit is not refused at predict, as
    the old predict did not refuse it."""
    var nk = xcnn_keys()
    var shape = py_item(own, nk[].k_input_shape)
    var channels = py_item(own, nk[].k_conv_channels)
    var words: List[Float64] = [
        0.0, Float64(Int(py=shape[0])), Float64(Int(py=shape[1])), Float64(Int(py=shape[2])),
        Float64(Int(py=py_item(own, nk[].k_kernel_size))), Float64(Int(py=py_item(own, nk[].k_pool_size))),
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
        Float64(len(channels)),
    ]
    for i in range(len(channels)):  # driver-loop: over the conv blocks (model structure)
        words.append(Float64(Int(py=channels[i])))
    return words^


def _cnn_fit_words(own: PythonObject, context: PythonObject) raises -> List[Float64]:
    """The NEW words of a fit: the layout and every fit setting, read as
    the meta admission read them (f2ed0dbf1e `cnn_member_admit`)."""
    var nk = xcnn_keys()
    var shape = py_item(own, nk[].k_input_shape)
    var channels = py_item(own, nk[].k_conv_channels)
    var rs = py_item(own, nk[].k_random_state)
    var fresh = rs is None
    var layout_seed = 0 if fresh else Int(py=py_call(_b().int, rs))
    var fit_seed = UInt64(0)
    if not fresh:
        fit_seed = XseqStream(rs, context).seed
    var betas = py_item(own, nk[].k_betas)
    var layout_bits = UInt64(layout_seed)
    var words: List[Float64] = [
        0.0, Float64(Int(py=shape[0])), Float64(Int(py=shape[1])), Float64(Int(py=shape[2])),
        Float64(Int(py=py_item(own, nk[].k_kernel_size))), Float64(Int(py=py_item(own, nk[].k_pool_size))),
        Float64(Int(py=py_item(own, nk[].k_batch_size))), Float64(Int(py=py_item(own, nk[].k_max_iter))),
        1.0 if Bool(py=py_item(own, nk[].k_shuffle)) else 0.0,
        Float64(cnnclf_run_optimizer_word(String(py=py_item(own, nk[].k_optimizer)))),
        1.0 if Bool(py=py_item(own, nk[].k_nesterov)) else 0.0,
        Float64(py=py_item(own, nk[].k_learning_rate)), Float64(py=py_item(own, nk[].k_momentum)),
        Float64(py=betas[0]), Float64(py=betas[1]), Float64(py=py_item(own, nk[].k_eps)),
        Float64(py=py_item(own, nk[].k_weight_decay)), Float64(py=py_item(own, nk[].k_dampening)),
        Float64(Int(layout_bits & 0xFFFFFFFF)), Float64(Int(layout_bits >> 32)),
        1.0 if fresh else 0.0,
        Float64(Int(fit_seed & 0xFFFFFFFF)), Float64(Int(fit_seed >> 32)), Float64(len(channels)),
    ]
    for i in range(len(channels)):  # driver-loop: over the conv blocks (model structure)
        words.append(Float64(Int(py=channels[i])))
    return words^


def _f32_list(data: Int, count: Int, context: PythonObject) raises -> PythonObject:
    """A Python list of `count` float32 words (as the door's `.tolist()`)."""
    if count == 0:
        return _b().list()
    var buffer = _empty(Python.tuple(count), "float32", context)
    xseq_run_copy_f32(Int(py=xcnn_addr(buffer)), data, count)
    return py_call(buffer.tolist)


def cnn_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the estimator's own fit does (the same names, so its own predict and
    predict_proba work on the result)."""
    var nk = xcnn_keys()
    var call = MemberCall(plan.route, state)
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var k = Int(scalars[0])
    member_held_drop(model)  # a refit publishes new weights: the public hold goes
    var layout = _layout(fields, k, True)
    var trained = Int(py=py_item(fields, nk[].k_max_iter)) > 0
    var arrays = Python.list()
    for i in range(len(layout.shapes)):  # driver-loop: over the learned arrays (model structure)
        var dims = Python.list()
        for j in range(len(layout.shapes[i])):  # small-loop(one array's dimensions)
            _ = py_call(dims.append, layout.shapes[i][j])
        var array = _empty(py_call(_b().tuple, dims), "float32", context)
        call.block = MEMBER_BLOCK_FAMILY + 2 + i
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        if call.dst.cols != layout.counts[i]:
            raise Error("ValueError: the CNN member state does not have this model's layers")
        xseq_run_copy_f32(Int(py=xcnn_addr(array)), call.dst.data, layout.counts[i])
        # Trained words are published read-only (the resident predict
        # session keys on them), as the estimator's own fit publishes them.
        _ = py_call(arrays.append, xcnn_readonly(array, PythonObject(None), context) if trained else array)
    cnnclf_publish_layers(fields, layout, arrays, context)
    call.block = MEMBER_BLOCK_FAMILY + 1
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    py_setitem(fields, nk[].k_losses_, _f32_list(call.dst.data, call.dst.cols, context))
    call.block = MEMBER_BLOCK_FAMILY
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    py_setitem(fields, nk[].k_loss_curve_, _f32_list(call.dst.data, call.dst.cols, context))
    var shape = py_item(fields, nk[].k_input_shape)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(cnnclf_run_features(
        [Int(py=shape[0]), Int(py=shape[1]), Int(py=shape[2])])))


def cnn_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted arrays of `model`.
    The caller frees it (`member_free`)."""
    return _cnn_state_from(_classifier_fields(model, context, True), context, plan)


def _cnn_state_from(given: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    """A new member state importing the learned arrays of the admitted
    fitted fields `given` (one copy each); the caller frees it."""
    var nk = xcnn_keys()
    var classes = py_item(given, nk[].k_classes_)
    var k = len(classes)
    var arrays = _param_arrays(given, context)
    var shape = py_item(given, nk[].k_input_shape)
    var features = cnnclf_run_features([Int(py=shape[0]), Int(py=shape[1]), Int(py=shape[2])])
    var scalars: List[Float64] = [Float64(k), Float64(features), Float64(len(py_item(given, nk[].k_conv_channels))),
        Float64(len(arrays))]
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        for i in range(len(arrays)):  # driver-loop: over the learned arrays (model structure)
            call.block = MEMBER_BLOCK_FAMILY + 2 + i
            call.x = MemberMatrix(Int(py=xcnn_addr(arrays[i])), 1, Int(py=arrays[i].size))
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = 0
        call.x = MemberMatrix()
        call.classes = k
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = arrays
    _ = len(scalars)
    return call.state


# ---------------------------------------------------------------- the public class

def _cnn_keys(fields: PythonObject) raises -> List[Int]:
    """THE OBJECT KEY (audit A7b, wave 5; bindings/member_held_view_door.mojo):
    the data address AND the identity of every learned array of the layer
    stack, in descriptor order (`_params`); empty (a miss: the import admits,
    or refuses, them) when one is not an array. Before, the address alone: a
    same-start-address array assigned to a layer (`weight_[:1]`, a reshape)
    hit the held state where the old door re-read the layer per call."""
    var keys = List[Int]()
    try:
        var params = _params(fields)
        for i in range(len(params)):  # driver-loop: over the learned arrays (model structure)
            var array = _fields(params[i][0])[params[i][1]]
            member_held_key(keys, array, Int(py=classical_address(array)))
    except:
        return List[Int]()
    return keys^


def _cnn_state_views(fields: PythonObject, plan: MemberPlan, state: Int, k: Int, seeded: Bool,
    mut views: List[Int]) raises -> CnnClfLayout:
    """The layer layout and, into `views`, the address of every learned
    block of `state` (EXPORT), checked against the layout. `state` is not
    held yet: on a raise it is freed here (error path only). `seeded`: the
    layout carries the layer seeds (a stack that is built; `_layout`)."""
    var call = MemberCall(plan.route, state)
    try:
        var layout = _layout(fields, k, seeded)
        for i in range(len(layout.shapes)):  # driver-loop: over the learned arrays (model structure)
            call.block = MEMBER_BLOCK_FAMILY + 2 + i
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            if call.dst.cols != layout.counts[i]:
                raise Error("ValueError: the CNN member state does not have this model's layers")
            views.append(call.dst.data)
        return layout^
    except error:
        member_free(plan, call)
        raise error^


def _cnn_keep(model: PythonObject, pins: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    k: Int) raises -> PythonObject:
    """`member_held_object_keep` of `state` (THE OBJECT FORM, step 1: no key
    yet; `_cnn_publish` identifies the published views). The hold's only
    raise before it allocates the owner is its type refusal: then the state
    is still the caller's and is freed here; any later raise is the owner's
    to free."""
    var words: List[Float64] = [Float64(k)]
    try:
        return member_held_object_keep(model, pins[0], context, pins, plan, state, words^)
    except error:
        if not member_held_type_ready():
            var call = MemberCall(plan.route, state)
            member_free(plan, call)
        raise error^


def _cnn_publish(model: PythonObject, fields: PythonObject, plan: MemberPlan, pins: PythonObject, state: Int,
    k: Int, build: Bool, context: PythonObject) raises -> PythonObject:
    """PACK: keep `state` in the model's hold (its owner frees it from here)
    and give the layer stack read-only views of its learned blocks: a new
    stack (`build`, as the door's `_build`) or the present layers' `weight_`
    / `bias_` re-pointed (a predict's import). Returns the hold's owner.
    A raise before the hold takes `state` frees it here (`_cnn_state_views`,
    `_cnn_keep`); from the hold on, its owner frees it."""
    var views = List[Int]()
    var layout = _cnn_state_views(fields, plan, state, k, build, views)
    var keeper = _cnn_keep(model, pins, context, plan, state, k)
    var arrays = Python.list()
    # THE OBJECT FORM (audit A7b, wave 5): each published array's (address, identity), in descriptor order.
    # The published object is `xcnn_readonly`'s ndarray over a memoryview: the root of its base chain.
    var keys = List[Int](capacity=2 * len(layout.shapes))
    for i in range(len(layout.shapes)):  # driver-loop: over the learned arrays (model structure)
        var dims = Python.list()
        for j in range(len(layout.shapes[i])):  # small-loop(one array's dimensions)
            _ = py_call(dims.append, layout.shapes[i][j])
        # The flat view pins the owner; its reshape and the read-only array
        # over it keep that chain (no copy).
        var flat = member_view_array(keeper, views[i], layout.counts[i], 0, "<f4", context)
        var shaped = py_call(flat.reshape, py_call(_b().tuple, dims))
        var published = xcnn_readonly(shaped, PythonObject(None), context)
        member_held_key(keys, published, views[i])
        _ = py_call(arrays.append, published)
    if build:
        cnnclf_publish_layers(fields, layout, arrays, context)
    else:
        var params = _params(fields)
        if len(params) != len(layout.shapes):
            raise Error("ValueError: the CNN member state does not have this model's layers")
        for i in range(len(params)):  # driver-loop: over the layer parameter list (model structure)
            py_setitem(_fields(params[i][0]), params[i][1], arrays[i])
    # The keys, once the layers hold the published arrays (one list write; a raise above leaves the owner
    # unkeyed: every query misses and imports).
    member_held_view_identify(keeper, keys, List[Int]())
    return keeper


def _cnn_f32_view_list(keeper: PythonObject, data: Int, count: Int, context: PythonObject) raises -> PythonObject:
    """A Python list of `count` float32 words of a kept block (the door's
    `.tolist()` of its own array; read through a view, no buffer copy)."""
    if count == 0:
        return _b().list()
    return py_call(member_view_array(keeper, data, count, 0, "<f4", context).tolist)


def cnn_public_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`CNNClassifier.fit(X, y)`: UNPACK (the door's admission and labels),
    NEW + FIT under MEMBER_FIT_CHECKPOINT (GIL released, as the door released
    it around the init draws and CNN_FIT), PACK as views."""
    var nk = xcnn_keys()
    var fields = _classifier_fields(model, context)
    var x = _contiguous(_images(fields, args[0], context), context)
    # The route (the identical-mode profile check and `numeric_mode_`), its
    # label provider and the member entry; then the sorted classes and the
    # inverse codes on that provider, as the door's `xcnn_labels` read them.
    var owner = MemberOwner()
    _ = _cnn_admit(model, _xcnn_route(model, fields, context), context, owner, True)
    var encoded = neural_encode_labels(args[1], owner.pins[1], context)
    py_setitem(fields, nk[].k_classes_, encoded[0])
    var yi = encoded[1]
    var n = Int(py=x.shape[0])
    cnnclf_run_check_labels(Int(py=yi.size), n)
    var k = len(encoded[0])
    # The fit settings after the labels, the old door's order (audit A7, wave 5: they were read before).
    owner.plan.params = _cnn_fit_words(fields, context)
    var features = Int(owner.plan.params[1]) * Int(owner.plan.params[2]) * Int(owner.plan.params[3])
    var call = member_new(owner.plan)
    try:
        call.x = MemberMatrix(Int(py=xcnn_addr(x)), n, features)
        call.y = MemberMatrix(Int(py=xcnn_addr(yi)), n, 1, MEMBER_I32)
        call.classes = k
        call.flags = MEMBER_FIT_CHECKPOINT
        # The state is NEW with this call's settings: no words to renew.
        call.params = 0
        call.param_count = 0
        var py = Python()
        with GILReleased(py):
            _ = member_call(owner.plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = yi
        _ = owner
        _ = x
        member_free(owner.plan, call)
        raise error^
    _ = x  # keep the Python object alive through the native call above
    _ = yi  # keep the Python object alive through the native call above
    var keeper = _cnn_publish(model, fields, owner.plan, owner.pins, call.state, k, True, context)
    var out = MemberCall(owner.plan.route, call.state)
    out.block = MEMBER_BLOCK_FAMILY + 1
    _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, out)
    py_setitem(fields, nk[].k_losses_, _cnn_f32_view_list(keeper, out.dst.data, out.dst.cols, context))
    out.block = MEMBER_BLOCK_FAMILY
    _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, out)
    py_setitem(fields, nk[].k_loss_curve_, _cnn_f32_view_list(keeper, out.dst.data, out.dst.cols, context))
    out.block = _CNN_LOOP
    _ = member_call(owner.plan.member, MEMBER_OP_EXPORT, out)
    var loop = List[Int64](length=out.dst.cols, fill=Int64(0))
    unsafe_memcpy(dest=loop.unsafe_ptr(), src=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=out.dst.data),
                  count=out.dst.cols)
    py_setitem(fields, nk[].k_fit_loop_, fit_loop_pack(loop))
    var ishape = py_item(fields, nk[].k_input_shape)
    py_setitem(fields, nk[].k_n_features_in_, cnnclf_run_features(
        [Int(py=ishape[0]), Int(py=ishape[1]), Int(py=ishape[2])]))
    _ = keeper  # the owner keeps the state (and every block read above) alive
    return model


def cnn_public_predict(model: PythonObject, source: PythonObject, codes: Bool, context: PythonObject) raises -> PythonObject:
    """`_run_predict(X, codes)`: probabilities (n, k) float32, or with
    `codes` each row's class index (int32), from the held state's member
    (its resident session); a miss imports the learned arrays once."""
    var fields = _classifier_fields(model, context, True)
    var x = _contiguous(_images(fields, source, context), context)
    var n = Int(py=x.shape[0])
    var nk = xcnn_keys()
    var k = len(py_item(fields, nk[].k_classes_))
    var route = _xcnn_route(model, fields, context)
    var out = _empty(Python.tuple(n), "int32", context) if codes else _empty(Python.tuple(n, k), "float32", context)
    if n == 0:
        return out
    _ = _engine(route.downcast_value_ptr[DeviceRouteOwner]()[].cls)  # an unconnected image raises its text
    var words: List[Float64] = [Float64(k)]
    var held = member_held_object_view(model, route, context, _cnn_keys(fields), words)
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
        var owner = MemberOwner()
        _ = _cnn_admit(model, route, context, owner, True)
        # The import reads what the old predict read (audit A7, wave 5: no fit setting is read or refused).
        owner.plan.params = _cnn_import_words(fields)
        state = _cnn_state_from(fields, context, owner.plan)
        keeper = _cnn_publish(model, fields, owner.plan, owner.pins, state, k, False, context)
        plan = owner.plan.copy()
    var call = MemberCall(plan.route, state)
    var shape = py_item(fields, nk[].k_input_shape)
    call.x = MemberMatrix(Int(py=xcnn_addr(x)), n, cnnclf_run_features(
        [Int(py=shape[0]), Int(py=shape[1]), Int(py=shape[2])]))
    if codes:
        call.dst = MemberMatrix(Int(py=xcnn_addr(out)), n, 1, MEMBER_I32)
    else:
        call.dst = MemberMatrix(Int(py=xcnn_addr(out)), n, k)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_PREDICT if codes else MEMBER_OP_PREDICT_PROBA, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = x
        _ = route
        _ = keeper
        raise released_error^
    _ = x  # keep the Python object alive through the native call above
    _ = out  # keep the Python object alive through the native call above
    _ = keeper  # the owner keeps the state alive through the call above
    _ = route  # the route's images stay loaded through the call above
    return out


def cnn_public_predict_labels(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`CNNClassifier.predict`: the codes decoded through `classes_`."""
    var codes = cnn_public_predict(model, args[0], True, context)
    var nk = xcnn_keys()
    return neural_decode_labels(py_item(_fields(model), nk[].k_classes_), codes, context)
