# SPDX-License-Identifier: Apache-2.0
# TSNE's public methods, one native call each (python/mojolearn/_expansion_ann.py:
# `fit`, `fit_transform`). The shell hands over input/settings; this native
# owner selects x_ann and estimators bindings from one captured numeric mode;
# this owner makes the Python method's refusals (same wording, same order).
# RUN is the TSNE member (x_ann/tsne_member.mojo, family 42 kind 0; lane
# typed-core-L5, wave 5): the 'pca' start with the call
# `PCA(n_components=k).fit_transform` made (`pca_fit_owned`, the same
# arguments) and `x_ann_tsne_fit` with the words it always took, moved there
# unchanged from this door's `_tsne_pca_start` / `_tsne_fit` (recoverable at
# the parent of the switch commit). Both are native table calls (lane
# calltable-cn-ann): the PCA owned-fit table (core/decomp_entry_table_pca.mojo)
# and the ANN operations table (core/neighbors_entry_table_ann.mojo), each
# image's key read once from its module attribute at UNPACK (the member's
# route), the call made with the GIL released and no CPython in between. PACK
# stores the fitted attributes; embedding_ is a view of the member state's
# block (the held owner pins it). The same bodies on the same operands: the
# bits do not move.
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.memory import bitcast
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_item, py_setitem
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.manifold_settings_native_door import ManifoldSettings, mani_field, mani_route_context
from bindings.operation_names_mani import MANI_OPN_FAMILY_MANI_TSNE_FIT, MANI_OPN_FAMILY_MANI_TSNE_FIT_TRANSFORM
from bindings.manifold_scalar_native_door import manifold_number
from bindings.classical_validate_unpack import classical_view
from bindings.manifold_lifecycle_native_door import _cast
from bindings.native_ops_key_ann_unpack import ann_ops_key, decomp_pca_ops_key
from bindings.family_common_unpack import family_repr, family_str, family_is_str, family_is_int, family_type_name
from bindings.mani_keys_unpack import mani_keys
from bindings.member_held_view_door import (
    member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
)
from bindings.member_view_array_pack import member_view_native_array
from providers.python.array_metadata_pyapi_door import (
    ArrayMetadata, ArrayPin, array_shape_once, array_metadata_once, array_python_shape,
)
from providers.python.estimator_binding_pyapi_door import estimator_binding_routed
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_FIT, MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS,
)
from core.member_families import MEMBER_FAMILY_TSNE
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.entry_table import EntryRef, entry_ref_word
from core.neighbors_entry_table_ann import ann_ops_entry, ANN_OPERATION_COUNT
from core.decomp_entry_table_pca import pca_ops_entry, PCA_OPERATION_COUNT
from core.fit_loop_clock import FitLoop
from x_ann.tsne_member import TSNE_KIND, TSNE_PARAM_COUNT, TSNE_BLOCK_EMBEDDING
from x_ann.mani_tsne_run import (
    TSNE_INIT_ARRAY, TSNE_INIT_PCA, tsne_check_samples, tsne_perplexity_positive, tsne_perplexity_refusal,
    tsne_perplexity_below_samples, tsne_perplexity_samples_refusal, tsne_auto_learning_rate,
    tsne_post_factor_valid, tsne_post_factor_refusal, tsne_exploration_iterations, tsne_init_mode,
    tsne_check_pca_components, tsne_init_shape_matches, tsne_init_shape_refusal, tsne_fit_tests_input,
)


def _tsne_int(name: String, value: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_ann_int("TSNE", name, value)`."""
    if not family_is_int(value):
        raise Error("TypeError: mojolearn TSNE: " + name + " must be an int, got " + family_type_name(value))
    return manifold_number(value, True, context)


def _tsne_is_bool(value: PythonObject) raises -> Bool:
    return Bool(py=py_call(native_loaded_module("builtins").isinstance, value,
                           builtin_types()[].t_bool))


def _tsne_hold(context: PythonObject) raises -> PythonObject:
    """The context a TSNE estimator's held owner is kept and found under: the manifold entry's SHARED context
    (the entry hands each operation a copy, which no later call `is`). One dictionary read per fit."""
    return py_item(context, mani_keys()[].k_family_mani_shared)


def _tsne_public_plan(model: PythonObject, binding: PythonObject, estimators: PythonObject, mode: Int,
    context: PythonObject) raises -> MemberPlan:
    """The member plan of this fit: the route of the x_ann image's ANN operations entry (the old door's
    `ann_ops_entry(ann_ops_key(binding))`), and for init='pca' the decomposition image's PCA owned-fit entry as
    `route.second` (the old `pca_ops_entry(decomp_pca_ops_key(estimators))`): the same two table reads per fit as
    before. The member entry is resolved once per binding (a refit reads the held plan's)."""
    var key = ann_ops_key(binding)
    var route = DeviceRoute(DEVICE_CPU if key.vendor == 0 else DEVICE_GPU)
    route.mode = key.mode
    route.vendor = key.vendor
    route.entry = EntryRef(ann_ops_entry(key), entry_ref_word(key.mode, key.vendor, ANN_OPERATION_COUNT))
    if mode == TSNE_INIT_PCA:
        var pca_key = decomp_pca_ops_key(estimators)
        route.second = EntryRef(pca_ops_entry(pca_key), entry_ref_word(pca_key.mode, pca_key.vendor,
                                                                        PCA_OPERATION_COUNT))
        route.has_second = True
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, binding, _tsne_hold(context))
    if (prior.published and prior.plan.family == MEMBER_FAMILY_TSNE and prior.plan.route.mode == route.mode
            and prior.plan.route.vendor == route.vendor):
        plan.member = prior.plan.member
    else:
        plan.member = member_resolve_family(MEMBER_FAMILY_TSNE, route)
    plan.route = route
    plan.family = MEMBER_FAMILY_TSNE
    plan.kind = TSNE_KIND
    return plan^


def _tsne_export(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _tsne_fit(model: PythonObject, settings: ManifoldSettings, args: PythonObject, snapshot: ArrayMetadata,
              pin: ArrayPin, context: PythonObject) raises -> PythonObject:
    """`TSNE.fit(X)` / fit_transform (the caller returns the model for fit); returns embedding_. args = (x_ann
    binding, decomposition binding, X)."""
    classical_connect_numpy(context)
    var bt = builtin_types()
    var op = native_loaded_module("operator")
    var binding = estimator_binding_routed(model, settings.mode, "_mojolearn_x_ann", mani_route_context(context)) if args[0] is None else args[0]
    # lane binding-split-2: the PCA start's table key is the decomp binding's (out of the estimators binding).
    var estimators = estimator_binding_routed(model, settings.mode, "_mojolearn_decomp", mani_route_context(context)) if args[1] is None else args[1]
    var fields = settings.values
    # TSNE's public input refusal for every init mode, tested on the device (lane a8d): the PCA start's
    # pca_fit_owned returns X's finite status word over its upload, before its eigensolver's result is used; the
    # other starts ask x_ann_tsne_fit for it (params[12]). No host scan. Both in the member now.
    # TOMBSTONE: mani_tsne_native.mojo door host scan of X (host_all_finite_f32) deleted 2026-11-09 by lane a8d-device-x-decomp-manifold; code recoverable at 0ce88411d3.
    # Restore: experiments/removed/A8D_DECOMP_MANIFOLD_HOST_FINITE.patch.
    var x = pin.keep
    var x_address = snapshot.source.addr
    var n = snapshot.source.rows
    var d = snapshot.source.cols
    tsne_check_samples(n, d)
    var nk = mani_keys()
    var components = mani_field(fields, nk[].k_n_components, "n_components")
    if (_tsne_is_bool(components)
            or not Bool(py=py_call(op.contains, Python.tuple(PythonObject(1), PythonObject(2)), components))):
        raise Error("mojolearn TSNE: n_components must be 1 or 2, got " + family_repr(components))
    var k = Int(py=manifold_number(components, True, context))
    var max_iter = _tsne_int("max_iter", mani_field(fields, nk[].k_max_iter, "max_iter"), context)
    var seed = _tsne_int("random_state", mani_field(fields, nk[].k_random_state, "random_state"), context)
    var perplexity_param = mani_field(fields, nk[].k_perplexity, "perplexity")
    var perplexity = Float64(py=manifold_number(perplexity_param, False, context))
    # scikit-learn's rules: perplexity > 0 (its parameter constraint) and
    # perplexity < n_samples (`_check_params_vs_input`), in its words
    if not tsne_perplexity_positive(perplexity):
        var refusal = tsne_perplexity_refusal(family_repr(perplexity_param))
        raise refusal^
    if not tsne_perplexity_below_samples(perplexity, n):
        var refusal = tsne_perplexity_samples_refusal(family_str(perplexity_param), n)
        raise refusal^
    var exag = Float64(py=manifold_number(mani_field(fields, nk[].k_early_exaggeration, "early_exaggeration"), False, context))
    var rate = mani_field(fields, nk[].k_learning_rate, "learning_rate")
    var lr: Float64
    if Bool(py=py_call(bt[].t_bool, py_call(op.eq, rate, PythonObject("auto")))):
        lr = tsne_auto_learning_rate(n, exag)
    else:
        lr = Float64(py=manifold_number(rate, False, context))
    var post_param = mani_field(fields, nk[].k_post_exaggeration_learning_rate_factor, "post_exaggeration_learning_rate_factor")
    var post_factor = Float64(py=manifold_number(post_param, False, context))
    if not tsne_post_factor_valid(post_factor):
        var refusal = tsne_post_factor_refusal(family_repr(post_param))
        raise refusal^
    var exploration = tsne_exploration_iterations(Int(py=max_iter))
    var init = mani_field(fields, nk[].k_init, "init")
    var y0_address = 0
    var initial_snapshot = Optional[ArrayMetadata]()
    var init_pin = ArrayPin()  # the door's pin of a caller-given start array
    var mode = 0
    var low = PythonObject(0)
    var high = PythonObject(0)
    if family_is_str(init):
        mode = tsne_init_mode(String(py=init))
    if mode != TSNE_INIT_ARRAY:
        # the member builds the start's buffer: mode 1 random from random_state (x_ann/tsne_init.mojo), mode 2
        # the PCA embedding scaled; the PCA start's n_components refusal at the old door's point
        if not tsne_fit_tests_input(mode):
            tsne_check_pca_components(k, d)
        var s64 = py_call(op.and_, seed, py_call(op.sub, py_call(op.lshift, PythonObject(1), PythonObject(64)),
                                                 PythonObject(1)))
        low = py_call(op.and_, s64, PythonObject(0xFFFFFFFF))
        high = py_call(op.rshift, s64, PythonObject(32))
    else:
        # the caller's start array (n, k) float32 (`TSNE._init`)
        if family_is_str(init):
            raise Error("mojolearn TSNE: init must be 'pca', 'random' or an array, got " + family_repr(init))
        var view = classical_view(init, context, "init")
        var shape = array_shape_once(view, context)
        var captured = array_metadata_once(view, shape^, "init", context, init_pin,
                                           allow_non_native=True, allow_unsupported=True)
        if not tsne_init_shape_matches(captured.shape, n, k):
            var refusal = tsne_init_shape_refusal(family_repr(array_python_shape(captured)), n, k)
            raise refusal^
        var prepared = _cast(captured^, init_pin, "init", context)
        y0_address = prepared.source.addr
        initial_snapshot = Optional(prepared^)
        _ = view
    var iteration_words = Int(py=max_iter)
    var plan = _tsne_public_plan(model, binding, estimators, mode, context)
    var words = List[Float64](length=TSNE_PARAM_COUNT, fill=0.0)
    words[0] = Float64(TSNE_KIND)
    words[1] = Float64(k)
    words[2] = bitcast[DType.float64](Int64(iteration_words))
    words[3] = bitcast[DType.float64](Int64(exploration))
    words[4] = perplexity
    words[5] = exag
    words[6] = lr
    words[7] = post_factor
    words[8] = Float64(mode)
    words[9] = Float64(Int(py=low))
    words[10] = Float64(Int(py=high))
    plan.params = words^
    var call = member_new(plan)
    call.x = MemberMatrix(x_address, n, d)
    if mode == TSNE_INIT_ARRAY:
        call.y = MemberMatrix(y0_address, n, k)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = max_iter
        _ = init_pin
        _ = x
        member_free(plan, call)
        raise error^
    _ = x  # keep the Python object alive through the native call above
    _ = snapshot
    _ = initial_snapshot
    _ = init_pin^
    _ = x^
    var state = call.state
    var kl = 0.0
    var loop_ns = 0
    var em = MemberMatrix()
    var out = MemberCall(plan.route, state)
    var hold = PythonObject(None)
    var held_pins = PythonObject(None)
    try:
        var scalars_view = _tsne_export(plan, out, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
        kl = scalars[3]
        loop_ns = Int(scalars[4])
        em = _tsne_export(plan, out, TSNE_BLOCK_EMBEDDING)
        # the keep's arguments inside the try (round 3 safety, NEW-TO-KEEP: a raise frees the state)
        hold = _tsne_hold(context)
        held_pins = Python.tuple(binding, estimators)
    except error:
        member_free(plan, out)
        raise error^
    var owner = member_held_object_keep(model, binding, hold, held_pins, plan, state, List[Float64]())
    # a mojolearn Array of this context's Array class, as the old `family_array((n, k))` the fit wrote into
    var embedding = member_view_native_array(owner, em.data, n, k, "<f4", context)
    # THE OBJECT KEY of the published view (audit lane A5, wave 5; no query reads it: a refit's plan reuse finds
    # this owner)
    var keys = List[Int](capacity=2)
    member_held_key(keys, embedding, em.data)
    member_held_view_identify(owner, keys, List[Int]())
    py_setitem(settings.fields, nk[].k_embedding_, embedding)
    py_setitem(settings.fields, nk[].k_kl_divergence_, PythonObject(kl))
    py_setitem(settings.fields, nk[].k_n_iter_, max_iter)
    # `fit_loop_`: (n_iter_, the gradient loop's milliseconds), Mojo values packed once per fit
    var loop = FitLoop(iteration_words, loop_ns, True)
    py_setitem(settings.fields, "fit_loop_", Python.tuple(PythonObject(loop.iterations), PythonObject(loop.milliseconds())))
    py_setitem(settings.fields, nk[].k_learning_rate_, PythonObject(lr))
    py_setitem(settings.fields, nk[].k_n_features_in_, PythonObject(d))
    return embedding


def tsne_operation(model: PythonObject, settings: ManifoldSettings, operation: Int, args: PythonObject,
                   snapshot: ArrayMetadata, pin: ArrayPin, context: PythonObject) raises -> PythonObject:
    """TSNE: args = (x_ann binding, estimators binding, X)."""
    if operation == MANI_OPN_FAMILY_MANI_TSNE_FIT:
        _ = _tsne_fit(model, settings, args, snapshot, pin, context)
        return model
    if operation == MANI_OPN_FAMILY_MANI_TSNE_FIT_TRANSFORM:
        return _tsne_fit(model, settings, args, snapshot, pin, context)
    # Unreachable from the entry (an unknown name is refused there by name).
    raise Error("RuntimeError: unknown TSNE operation code " + String(operation))
