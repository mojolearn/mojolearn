# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Manifold family (UNPACK / PACK of
core/manifold_member.mojo). Published: UMAP (kind 0). TSNE is family 42 and
not a member (no transform of new rows).

  * `manifold_member_admit` (UNPACK): the door's own parameter checks
    (bindings/umap_parameters_native_door.mojo `umap_parameters_fields`, its
    refusals in its order) on an operation-local copy of the context, as
    bindings/manifold_native_pack.mojo builds one; the door's mode word and
    route (`estimator_binding_routed(model, mode, "_mojolearn_umap")`,
    the image the estimator's own fit calls, and `_umap_check_mode`'s key
    and refusal) -> `route.entry` = that image's UMAP operations entry,
    `route.mode` / `route.vendor` = the key's words; the 20 NEW words. The
    target settings are read without raising (the door checks them only
    when y is given): one the door refuses becomes target word -1 and a fit
    with y falls back to the door. Every init is a member (lane mf-nbr6):
    'random' / 'pca' carry the two x_decomp images the door's
    `_umap_initial` runs the start on (`route.second` / `route.third` and
    their words), an array is admitted once and pinned with the plan; the
    integer settings travel as exact int64 bits too (words 30 .. 32).
  * `manifold_member_pack` (PACK): the attributes `_umap_fit` and
    `manifold_finish` write: `embedding_`, `n_features_in_`,
    `input_copied_` (False: the member reads the caller's admitted view),
    `_transform_training`, `_transform_embedding` (its own copy, as the
    door's), `_transform_config` (the 15 validated words as the door's
    tuple), `_transform_mode`, `feature_names_in_` removed (a member's X
    has no names) and `_mojolearn_fitted`.
  * `manifold_member_state` (UNPACK): a state from `_transform_training` and
    `_transform_embedding`, after the door's refit refusal (settings or mode
    changed after fit).

SERIAL BY NATURE: one member's admission or publication (a few record reads
and two block copies); a caller runs its members in parallel.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.admitted_input_unpack import admit_x, admitted_storage_native
from bindings.classical_arrays_door import classical_address
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.member_owner_unpack import MemberOwner, member_host_only
from bindings.mani_umap_native_door import (
    _umap_check_mode, _umap_mode, _umap_target, _umap_concat_tuple, _umap_config_words,
    _umap_state, _UMAP_SUPPLIED_NO_X, _umap_config_words_at, _umap_graph_words,
)
from bindings.manifold_settings_native_door import ManifoldSettings, mani_field, mani_route_context
from bindings.mani_keys_unpack import mani_keys
from bindings.admitted_family_door import admit_family_meta
from bindings.pca_exact_unpack import pca_copied
from bindings.family_common_pack import family_array
from bindings.metrics_native_support_door import metric_warn
from bindings.member_held_view_door import (
    member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify, member_held_object_view,
)
from bindings.member_view_array_pack import member_view_native_array
from bindings.umap_graph_input_unpack import umap_graph_input
from bindings.umap_graph_pack import umap_graph_stores, umap_store_address, umap_graph_pack
from core.operation_names_mani import (
    MANI_OPN_FAMILY_MANI_UMAP_FIT, MANI_OPN_FAMILY_MANI_UMAP_FIT_TRANSFORM, MANI_OPN_FAMILY_MANI_UMAP_TRANSFORM,
)
from bindings.array_metadata_pyapi_door import ArrayMetadata, ArrayPin
from std.python._cpython import GILReleased
from core.member_families import MEMBER_FAMILY_MANIFOLD
from core.neighbors_entry_table import NeighborsEntryKey
from umap.graph_out import umap_graph_capacity
from umap.spectral_init_notice import umap_init_fallback_words, umap_neighbors_kept, umap_neighbors_truncated_words
from core.member_notices import MEMBER_NOTICE_UMAP_INIT, MEMBER_NOTICE_WORDS
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_get, py_item, py_setitem, py_type, py_contains
from bindings.umap_parameters_native_door import (
    umap_parameters_fields, umap_neighbors_code, umap_scalar, umap_integer, umap_is_string, UMAP_I64_MAX,
    umap_neighbors_value_code,
)
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.entry_table import EntryRef, entry_ref_word
from core.manifold_member import (
    MANIFOLD_KIND_UMAP, MF_BLOCK_ROWS, MF_BLOCK_EMBEDDING, MANIFOLD_INIT_SPECTRAL, MANIFOLD_INIT_RANDOM,
    MANIFOLD_INIT_PCA, MANIFOLD_INIT_ARRAY, MANIFOLD_INIT_COMPONENTS, MF_EXACT_WORD,
    MANIFOLD_FIT_IVF, MANIFOLD_FIT_CURVE, MANIFOLD_Y_CODES, MANIFOLD_FIT_GRAPH, MANIFOLD_GRAPH_WORDS,
    MANIFOLD_DST_ZEROED, MF_BLOCK_CURVE, MANIFOLD_GRAPH_OUT, MANIFOLD_GRAPH_OUT_WORDS,
    MANIFOLD_TRANSFORM_CHECK, MANIFOLD_TRANSFORM_CHECKED,
)
# THE GRAPH RECORD (lane LEFT, wave 6): the fit's record for `graph_`, kept by the member state.
from core.manifold_member import MANIFOLD_FIT_GRAPH_KEEP, MF_BLOCK_GRAPH, MF_BLOCK_GRAPH_TARGET, MF_GRAPH_WORDS
from core.member_abi import MEMBER_I64
from core.neighbors_entry_table_umap import UmapTargetWords
from std.memory import bitcast
from core.mani_kit_run import MRun
from bindings.mani_kit_door import mk_image
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_IMPORT_DONE, MEMBER_CAN_NOTICES, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM,
    MEMBER_BLOCK_NOTICES,
)
from core.neighbors_entry_table_umap import (
    umap_ops_entry, UMAP_OPERATION_COUNT, UMAP_METRIC_PRECOMPUTED, UMAP_OP_FIT_KNN, UMAP_OP_FIT_CONN,
)
from bindings.estimator_binding_pyapi_door import estimator_binding_host, estimator_binding_routed
from x_ann.mani_umap_run import umap_mode_code, umap_check_target_weight, umap_target_neighbors
# The old door's fit checks before its target (wave 7 round 2, lane R2-NEI: `_umap_fit_start_checks`)
from x_ann.mani_umap_run import (
    umap_check_input, umap_check_neighbors, umap_check_spectral_samples, umap_check_pca_components,
    umap_init_shape_matches, umap_init_shape_refusal, umap_check_init_finite,
)
from core.manifold_member import MANIFOLD_FIT_CHECKED
from bindings.family_common_unpack import family_repr, family_is_str
from bindings.array_metadata_pyapi_door import array_python_shape

comptime _EXACT = 9007199254740992   # 2**53: the integers a Float64 word holds exactly


def _mode_word(fields: PythonObject, context: PythonObject, b: PythonObject) raises -> Tuple[PythonObject, String]:
    """(the settings' mode object, its word): `ManifoldSettings.mode` and
    the door's `_umap_mode`, in their words."""
    var default_mode = py_item(py_item(context, "backend_fields"), "_DEFAULT_MODE")
    var requested = py_get(fields, "numeric_mode")
    if requested is not None and py_type(requested) is not b.str:
        raise Error("numeric_mode must be fast, identical or None")
    var want = requested
    if not Bool(py=py_call(b.bool, want)):
        want = default_mode
    var word = String(py=py_call(py_call(want.strip).lower))
    var mode = default_mode if requested is None else requested
    return (mode, word)


def _target_words(fields: PythonObject, context: PythonObject, b: PythonObject) raises -> List[Float64]:
    """[target metric code, target_n_neighbors kept, target_weight]; code -1
    for a setting the door's `_target` refuses or a metric it does not
    implement (the fit with y then falls back and the door raises)."""
    var code = -1.0
    var kept = 0
    var weight = 0.5
    try:
        weight = umap_scalar(py_get(fields, "target_weight"), "target_weight", context)
        umap_check_target_weight(weight)
        var neighbors = Int(py=umap_integer(py_get(fields, "target_n_neighbors"), "target_n_neighbors", -1,
            UMAP_I64_MAX, context))
        kept = umap_target_neighbors(neighbors)
        var metric = py_get(fields, "target_metric")
        if kept < _EXACT and py_type(metric) is b.str:
            var name = String(py=metric)
            if name == "categorical":
                code = 0.0
            elif name == "l2" or name == "euclidean":
                code = 1.0
    except:
        code = -1.0
    if code < 0.0:
        kept = 0
        weight = 0.5
    var words: List[Float64] = [code, Float64(kept), weight]
    return words^


def _umap_init_code(init: PythonObject, mut route: DeviceRoute) raises -> Int:
    """The init word (word 20) of the validated `init` (the name chain stood above the route; it has no effect of
    its own and moved below it so that its last arm can mark the route). 'multi_component' (lane umap-optin-1,
    2026-11-28: the spectral start by connected component) is the LAST arm: 'spectral' and 'random' make the
    compares they made, 'pca' one more. Only that arm sets `route.flags`: the capability answer of this plan then
    carries MEMBER_CAN_NOTICES (core/manifold_member.mojo), so only its callers ask for fit notices."""
    if umap_is_string(init):
        var name = String(py=init)
        if name == "spectral":
            return MANIFOLD_INIT_SPECTRAL
        if name == "random":
            return MANIFOLD_INIT_RANDOM
        if name == "pca":
            return MANIFOLD_INIT_PCA
        route.flags = MEMBER_CAN_NOTICES
        return MANIFOLD_INIT_COMPONENTS
    return MANIFOLD_INIT_ARRAY


def _umap_init_images(model: PythonObject, default_mode: PythonObject, context: PythonObject, b: PythonObject,
    mut route: DeviceRoute, mut init_words: List[Float64]) raises -> PythonObject:
    """'random' / 'pca' (codes 1 and 2): `_umap_initial`'s two images, the 'identical' x_decomp binding and the
    default mode's, into `route.second` / `route.third` and init words 4 .. 9. Returns the two bindings (the
    pins that keep the entries loaded)."""
    var identical = estimator_binding_routed(model, PythonObject("identical"), "_mojolearn_x_decomp",
        mani_route_context(context))
    var helper = estimator_binding_routed(model, default_mode, "_mojolearn_x_decomp", mani_route_context(context))
    var run = MRun()
    try:
        var k = mk_image(run, "identical", identical, context)
        var hk = mk_image(run, String(py=py_call(b.str, default_mode)), helper, context)
        init_words[4] = Float64(run.images[k].capabilities())
        init_words[5] = 1.0 if run.images[k].lle_ordered else 0.0
        init_words[6] = Float64(run.images[k].key)
        init_words[7] = Float64(run.images[hk].capabilities())
        init_words[8] = 1.0 if run.images[hk].lle_ordered else 0.0
        init_words[9] = Float64(run.images[hk].key)
        route.second = run.images[k].entry
        route.third = run.images[hk].entry
        route.has_second = True
        route.has_third = True
    finally:
        run.close()
    return Python.tuple(identical, helper)


def _umap_words(config: PythonObject, extras: PythonObject, target: List[Float64], mode: String,
    init_words: List[Float64], b: PythonObject) raises -> List[Float64]:
    """The thirty-three NEW words (core/manifold_member.mojo): kind, the door's validated config and extras, the
    target's three, the mode word, the ten init words, and n_neighbors, n_epochs and the seed as exact int64
    bits (they may exceed 2**53)."""
    var words: List[Float64] = [Float64(MANIFOLD_KIND_UMAP)]
    for i in range(11):  # small-loop(config: the door's eleven validated words)
        words.append(Float64(py=py_call(b.float, config[i])))
    for i in range(4):  # small-loop(extras: the door's four validated words)
        words.append(Float64(py=py_call(b.float, extras[i])))
    words.append(target[0])
    words.append(target[1])
    words.append(target[2])
    words.append(Float64(umap_mode_code(mode)))
    for i in range(10):  # small-loop(init: the ten start words)
        words.append(init_words[i])
    words.append(bitcast[DType.float64](Int64(Int(py=config[0]))))
    words.append(bitcast[DType.float64](Int64(Int(py=config[2]))))
    words.append(bitcast[DType.float64](Int64(Int(py=config[7]))))
    return words^


def manifold_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator. Always True: every setting is a member or a
    refusal in the door's words (lane mf-nbr6)."""
    if kind != MANIFOLD_KIND_UMAP:
        raise Error("ValueError: mojolearn: Manifold member kind " + String(kind) + " is not published")
    # Operation-local, as the door's (bindings/manifold_native_pack.mojo):
    # the NumPy connection and scalar snapshots never write the shared context.
    var local = py_call(b.dict, context)
    classical_connect_numpy(local)
    var validated = umap_parameters_fields(fields, local)
    var config = validated[0]
    var extras = validated[1]
    # the neighbor search refusal, as umap_parameters_fields made it before lane perf-fix-12a moved it out; its
    # code is the fit's (lane typed-core-L5 wave 5: it was discarded, so a meta caller's fit of neighbors='ivf'
    # ran the exact search; the public door passes MANIFOLD_FIT_IVF per fit, a meta caller knows no family flag)
    var neighbors = umap_neighbors_code(fields, Int(py=extras[0]))
    var init = py_get(fields, "init")
    var settings = _mode_word(fields, context, b)
    var mode_object = settings[0]
    var mode = settings[1]
    # An explicit HostUMAP (its own host-only word, lane mf-iterimp3b): the CPU identical metrics image its
    # own methods bind (`estimator_binding_host`, its refusal of a saved non-identical mode first), never the
    # device one; any other class: its binding route for the mode object, as before.
    var binding = (estimator_binding_host(model, "_mojolearn_umap", local, False) if member_host_only(model)
                   else estimator_binding_routed(model, mode_object, "_mojolearn_umap", local, False))
    var key = _umap_check_mode(binding, mode, "UMAP binary numeric mode disagrees with requested mode")
    var route = DeviceRoute(DEVICE_CPU if key.vendor == 0 else DEVICE_GPU)
    route.mode = key.mode
    route.vendor = key.vendor
    route.entry = EntryRef(umap_ops_entry(key), entry_ref_word(key.mode, key.vendor, UMAP_OPERATION_COUNT))
    var init_words = List[Float64](length=10, fill=0.0)
    init_words[0] = Float64(_umap_init_code(init, route))
    if neighbors != 0:
        route.flags |= MANIFOLD_FIT_IVF  # the plan's own word: every FIT of this plan, whatever the caller's flags
    var start = PythonObject(None)
    var images = PythonObject(None)
    if init_words[0] == Float64(MANIFOLD_INIT_ARRAY):
        # The door admits the array at its fit (`_umap_initial`); here once, pinned with the plan.
        start = admit_x(init, 2, "init", local, finite=False)   # finite: the fit's own test, in the door's words
        init_words[1] = Float64(Int(py=classical_address(start)))
        init_words[2] = Float64(Int(py=start.shape[0]))
        init_words[3] = Float64(Int(py=start.shape[1]))
    elif init_words[0] > Float64(MANIFOLD_INIT_SPECTRAL):
        images = _umap_init_images(model, py_item(py_item(context, "backend_fields"), "_DEFAULT_MODE"), local, b,
            route, init_words)
    owner.plan.route = route
    owner.pins = Python.tuple(binding, start, images)
    var target = _target_words(fields, local, b)
    owner.plan.params = _umap_words(config, extras, target, mode, init_words, b)
    _ = local
    return True


def _config_tuple(plan: MemberPlan) raises -> PythonObject:
    """The door's `tuple(config) + tuple(extras)` from the NEW words 1 .. 15
    (ints where the door's are ints: the counts, the seed, the metric code;
    n_neighbors, n_epochs and the seed from their exact words 30 .. 32)."""
    var items = Python.list()
    for i in range(1, 16):  # small-loop(config: the fifteen validated words)
        var word = plan.params[i]
        var exact = 0 if i == 1 else (1 if i == 3 else (2 if i == 8 else -1))
        if exact >= 0:
            _ = py_call(items.append, PythonObject(Int(bitcast[DType.int64](plan.params[MF_EXACT_WORD + exact]))))
        elif i == 2 or i == 11 or i == 12:
            _ = py_call(items.append, PythonObject(Int(word)))
        else:
            _ = py_call(items.append, PythonObject(word))
    return py_call(builtin_types()[].t_tuple, items)


def _mode_name(plan: MemberPlan) -> String:
    return String("identical") if plan.params[19] == 1.0 else String("fast")


def _block_array(call: MemberCall, context: PythonObject) raises -> PythonObject:
    """A new float32 Array holding the exported block (rows x cols)."""
    var shape: List[Int] = [call.dst.rows, call.dst.cols]
    var array = admitted_storage_native(shape, "<f4", context, as_array=True)
    var count = call.dst.rows * call.dst.cols
    if count > 0:
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(array))),
            src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call.dst.data), count=count)
    return array


def manifold_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`."""
    var call = MemberCall(plan.route, state)
    call.block = MF_BLOCK_ROWS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var features = call.dst.cols
    var training = _block_array(call, context)
    call.block = MF_BLOCK_EMBEDDING
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var embedding = _block_array(call, context)
    var frozen = _block_array(call, context)
    py_setitem(fields, "embedding_", embedding)
    py_setitem(fields, "n_features_in_", PythonObject(features))
    py_setitem(fields, "input_copied_", PythonObject(False))
    py_setitem(fields, "_transform_training", training)
    py_setitem(fields, "_transform_embedding", frozen)
    py_setitem(fields, "_transform_config", _config_tuple(plan))
    py_setitem(fields, "_transform_mode", PythonObject(_mode_name(plan)))
    _ = py_call(fields.pop, PythonObject("feature_names_in_"), PythonObject(None))
    py_setitem(fields, "_mojolearn_fitted", PythonObject(True))


def manifold_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of `model`."""
    var training_source = py_get(fields, "_transform_training")
    var embedding_source = py_get(fields, "_transform_embedding")
    if training_source is None or embedding_source is None:
        raise Error("UMAP transform requires a successful fit")
    # The door's refit refusal: the settings and mode of this plan against
    # those the fit recorded.
    var op = native_loaded_module("operator")
    var fitted_config = py_get(fields, "_transform_config")
    var fitted_mode = py_get(fields, "_transform_mode")
    if (Bool(py=py_call(b.bool, py_call(op.ne, _config_tuple(plan), fitted_config)))
            or Bool(py=py_call(b.bool, py_call(op.ne, PythonObject(_mode_name(plan)), fitted_mode)))):
        raise Error("UMAP parameters or numeric mode changed after fit; refit before transform")
    var training = admit_x(training_source, 2, "training", context)
    var embedding = admit_x(embedding_source, 2, "embedding", context)
    var call = member_new(plan)
    try:
        call.block = MF_BLOCK_ROWS
        call.x = MemberMatrix(Int(py=classical_address(training)), Int(py=training.shape[0]),
            Int(py=training.shape[1]))
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MF_BLOCK_EMBEDDING
        call.x = MemberMatrix(Int(py=classical_address(embedding)), Int(py=embedding.shape[0]),
            Int(py=embedding.shape[1]))
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = training
    _ = embedding
    return call.state


# ================================================================ THE PUBLIC DOOR: UMAP
# (lane typed-core-L5, wave 4i, 2026-12-04: Python out of the core.) `UMAP.fit` / `fit_transform` / `transform` are
# UNPACK -> member_call -> PACK over core/manifold_member.mojo (kind 0). The old door
# (bindings/mani_umap_native_door.mojo `_umap_fit`, `_umap_fit_supplied`, `_umap_transform`, recoverable at the
# parent of the switch commit) ran the same entries itself. Here: UNPACK in the old door's order (the binding,
# the validated settings, the neighbor search, the supplied-graph branch, X and its copy provenance, the target
# coded as before, the mode and its key, the init array admitted as before or the start's two images), ONE member
# FIT (the member's checks, start, entry and words are the door's: `_fit_rows` / `_fit_graph`; the 'ivf' bit, the
# curve, the codes and the graph by flag), PACK in the old order with `_transform_training` and
# `_transform_embedding` VIEWS of the held state's blocks (the old door's two copies: the rows are copied once by
# the rows export, the embedding once into `embedding_` by the fit's output, as before). THE VIEW HOLD keyed on
# those two fields' addresses, under the entry's SHARED context (the entry hands each operation a fresh dict):
# transform finds the held state (nothing re-admitted, no key re-read), else imports the two fields ONCE.
# `graph_` (`umap_public_graph`, below) reads `_transform_training` as before and runs the member's
# MANIFOLD_GRAPH_OUT into the old door's three final stores.


def _umap_hold(context: PythonObject) raises -> PythonObject:
    """The shared context the held owner is kept and found under (one dictionary read per operation)."""
    return py_item(context, mani_keys()[].k_family_mani_shared)


def _graph_word_f64(value: Float64) -> Int:
    """A float setting as its exact float64 bits in an Int word (MANIFOLD_GRAPH_OUT)."""
    return Int(bitcast[DType.int64](value))


def umap_public_graph(model: PythonObject, settings: ManifoldSettings, b: PythonObject,
                      context: PythonObject) raises -> PythonObject:
    """`UMAP.graph_` (audit lane A5, wave 5 second run): the old attribute door (bindings/mani_umap_native_door.mojo
    `umap_graph_attribute`, recoverable at the parent of the switch commit) as UNPACK -> the UMAP member
    (MANIFOLD_GRAPH_OUT: its one `umap_fit_graph_call`, moved) -> PACK. The fit's fuzzy simplicial set as the CSR
    tuple, built on first read and kept until the next fit; AttributeError before a fit (and on a loaded model:
    `graph_` is not saved). UNPACK is the old door's reads in its order (the cache, the fit's record (lane LEFT:
    THE GRAPH RECORD's fields), the fitted mode's route and key, the training rows, the record's words, the
    capacity), then the member plan (the held
    one's entry when its mode and vendor match, else resolved once per build). The three final stores are the old
    door's (`umap_graph_stores`, at its capacity), handed to the member as THE DESTINATION AS A TABLE OF STORE
    ADDRESSES and written in place by the same entry; PACK trims and wraps them exactly as before
    (`umap_graph_pack`): no copy, the same owner per array."""
    classical_connect_numpy(context)
    var nk = mani_keys()
    var cached = py_get(settings.fields, nk[].k__umap_graph_cache, PythonObject(None))
    if cached is not None:
        return cached
    # THE GRAPH RECORD (lane LEFT, wave 6): the fit's record is the member state's now (core/manifold_member.mojo
    # MANIFOLD_FIT_GRAPH_KEEP), published at fit beside `_transform_*` as two views of the state: its five words
    # and an l2 target's copy (a categorical target's codes, the door's array); the settings and the fitted mode
    # the record repeated are `_transform_config` / `_transform_mode`, written by the same fit with the same
    # values. An unpickled or copied model carries the same fields (plain arrays), as it carried the record.
    var words_field = py_get(settings.fields, nk[].k__umap_graph_words, PythonObject(None))
    # An object pickled by the old code (f2ed0dbf1e) carries the old record instead, `_umap_graph_record`
    # = (config, extras, neighbors, None or (kind, dims, target_n_neighbors, weight, values), mode), whose
    # config / mode are this fit's `_transform_config` / `_transform_mode` (the old fit wrote both): its
    # neighbors and target words are read from it, as the old `umap_graph_attribute` read them (lane R2-SAVE,
    # round 2: such a pickle answered `graph_`). Read only when the new field is absent.
    var legacy = PythonObject(None)
    if words_field is None:
        legacy = py_get(settings.fields, PythonObject("_umap_graph_record"), PythonObject(None))
        if legacy is None:
            raise Error("AttributeError: 'UMAP' object has no attribute 'graph_'")
    var fitted_mode = mani_field(settings.fields, nk[].k__transform_mode, "_transform_mode")
    var mode = String(py=fitted_mode)
    var binding = estimator_binding_routed(model, fitted_mode, "_mojolearn_umap", mani_route_context(context), False)
    var key = _umap_check_mode(binding, mode, "UMAP binary numeric mode disagrees with fitted mode")
    var training_pin = ArrayPin()
    var training = _umap_state(mani_field(settings.fields, nk[].k__transform_training, "_transform_training"),
                               "training", context, training_pin)
    var n = training.source.rows
    var d = training.source.cols
    var fitted_config = mani_field(settings.fields, nk[].k__transform_config, "_transform_config")
    var cfg = _umap_config_words_at(fitted_config, fitted_config, 11)
    var neighbors = 0
    var target_words = UmapTargetWords.none()
    var target_k = cfg.n_neighbors
    var target_values = PythonObject(None)
    if legacy is None:
        var words_pin = ArrayPin()
        var record = _umap_graph_words(words_field, context, words_pin)
        var gw = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=record.source.addr)
        neighbors = Int(gw[0])
        if Int(gw[1]) != 0:
            target_values = mani_field(settings.fields, nk[].k__umap_graph_target, "_umap_graph_target")
            target_k = Int(gw[3])
            target_words = UmapTargetWords(Int(gw[1]), Int(gw[2]), target_k, gw[4],
                                           Int(py=classical_address(target_values)))
        _ = record^
        _ = words_pin^  # the pin held the words field through the reads above
    else:
        # the old record's reads (f2ed0dbf1e mani_umap_native_door.mojo `umap_graph_attribute` :738-746)
        neighbors = Int(py=legacy[2])
        var target = legacy[3]
        if not (target is None):
            target_values = target[4]
            target_k = Int(py=target[2])
            target_words = UmapTargetWords(Int(py=target[0]), Int(py=target[1]), target_k, Float64(py=target[3]),
                                           Int(py=classical_address(target_values)))
    # the bound at the n_neighbors the fit used over these rows (THE NEIGHBORS USED; the member truncates words[0]
    # the same way, core/manifold_member.mojo `_graph_out`)
    var used = umap_neighbors_kept(cfg.n_neighbors, n)
    var cap = umap_graph_capacity(n, used, target_words.kind, target_k)
    var g_stores = umap_graph_stores(n, cap)
    var table: List[Int] = [umap_store_address(g_stores[0]), umap_store_address(g_stores[1]),
                            umap_store_address(g_stores[2]), cap]
    var words = List[Int](length=MANIFOLD_GRAPH_OUT_WORDS, fill=0)
    words[0] = cfg.n_neighbors
    words[1] = cfg.n_components
    words[2] = cfg.n_epochs
    words[3] = _graph_word_f64(cfg.min_dist)
    words[4] = _graph_word_f64(cfg.spread)
    words[5] = _graph_word_f64(cfg.set_op_mix_ratio)
    words[6] = _graph_word_f64(cfg.local_connectivity)
    words[7] = cfg.seed
    words[8] = _graph_word_f64(cfg.learning_rate)
    words[9] = _graph_word_f64(cfg.repulsion_strength)
    words[10] = cfg.negative_sample_rate
    words[11] = cfg.metric
    words[12] = _graph_word_f64(cfg.metric_arg)
    words[13] = _graph_word_f64(cfg.curve_a)
    words[14] = _graph_word_f64(cfg.curve_b)
    words[15] = target_words.kind
    words[16] = target_words.dims
    words[17] = target_words.n_neighbors
    words[18] = _graph_word_f64(target_words.weight)
    words[19] = target_words.address
    words[20] = neighbors
    # the member plan of the fitted mode's key (the entry the old door called)
    var route = DeviceRoute(DEVICE_CPU if key.vendor == 0 else DEVICE_GPU)
    route.mode = key.mode
    route.vendor = key.vendor
    route.entry = EntryRef(umap_ops_entry(key), entry_ref_word(key.mode, key.vendor, UMAP_OPERATION_COUNT))
    var prior = member_held_route_plan(model, binding, _umap_hold(context))
    var member = prior.plan.member
    if not (prior.published and prior.plan.family == MEMBER_FAMILY_MANIFOLD and prior.plan.route.mode == route.mode
            and prior.plan.route.vendor == route.vendor):
        member = member_resolve_family(MEMBER_FAMILY_MANIFOLD, route)
    var call = MemberCall(route, 0)
    call.x = MemberMatrix(training.source.addr, n, d)
    call.params = Int(words.unsafe_ptr())
    call.param_count = MANIFOLD_GRAPH_OUT_WORDS
    call.dst = MemberMatrix(Int(table.unsafe_ptr()), 1, 4, MEMBER_I64)
    call.flags = MANIFOLD_GRAPH_OUT
    try:
        with GILReleased(Python()):
            _ = member_call(member, MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = g_stores
        _ = target_values
        _ = prior.keeper
        _ = training_pin
        raise released_error^
    _ = words^  # read through their addresses by the call above
    _ = table^
    _ = target_values  # keep the Python object alive through the native call above
    _ = training  # keep the Python object alive through the native call above
    _ = training_pin^  # the pin held the training copy through RUN
    _ = prior.keeper
    # `b`: the builtins manifold_operation admitted for this call (no per-call NativeModules)
    var graph = umap_graph_pack(g_stores, n, cap, b, context)
    _ = call.out_cols  # the pack reads the count from indptr[n] and refuses one past the capacity
    py_setitem(settings.fields, nk[].k__umap_graph_cache, graph)
    return graph


def _umap_copied(source: PythonObject, x: ArrayMetadata, context: PythonObject, b: PythonObject) raises -> Bool:
    """`input_copied_`, as the old door read it: the admission's own flag for a NumPy array or Array, the buffer's
    provenance for a memoryview, array.array or bytearray, True otherwise."""
    var nk = mani_keys()
    var source_type = py_type(source)
    if source_type is py_get(context, nk[].k_ndarray) or source_type is py_item(context, nk[].k_array_class):
        return x.copied
    if source_type is b.memoryview or source_type is py_item(context, nk[].k_array_type) or source_type is b.bytearray:
        return pca_copied(source, context)
    return True


def _umap_public_plan(model: PythonObject, settings: ManifoldSettings, config: PythonObject, extras: PythonObject,
    key: NeighborsEntryKey, mode: String, binding: PythonObject, target: List[Float64], fit: Bool,
    context: PythonObject, b: PythonObject, mut init_pin: ArrayPin, mut init_meta: Optional[ArrayMetadata],
    mut pins: PythonObject) raises -> MemberPlan:
    """The member plan of this operation: the route of the key `_umap_check_mode` answered (the entry the old door
    called), the member entry resolved once per binding (a refit reads the held plan's), the NEW words from the
    validated settings. `fit`: the init word and, for an array, its admission as the old door's `_umap_initial`
    (kept in `init_meta`, pinned by `init_pin`, both held by the caller through FIT), for 'random' / 'pca' the two
    x_decomp images it ran the start on (in `pins`)."""
    var route = DeviceRoute(DEVICE_CPU if key.vendor == 0 else DEVICE_GPU)
    route.mode = key.mode
    route.vendor = key.vendor
    route.entry = EntryRef(umap_ops_entry(key), entry_ref_word(key.mode, key.vendor, UMAP_OPERATION_COUNT))
    var init_words = List[Float64](length=10, fill=0.0)
    var images = PythonObject(None)
    if fit:
        var nk = mani_keys()
        var init = mani_field(settings.values, nk[].k_init, "init")
        init_words[0] = Float64(_umap_init_code(init, route))
        if init_words[0] == Float64(MANIFOLD_INIT_ARRAY):
            if not init_meta:  # the public fits admitted it already (`_umap_fit_start_checks`): never twice
                var a = admit_family_meta(init, 2, "init", context, init_pin)
                init_meta = Optional(a^)
            init_words[1] = Float64(init_meta.value().source.addr)
            init_words[2] = Float64(init_meta.value().source.rows)
            init_words[3] = Float64(init_meta.value().source.cols)
        elif init_words[0] > Float64(MANIFOLD_INIT_SPECTRAL):
            images = _umap_init_images(model, settings.default_mode, context, b, route, init_words)
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, binding, _umap_hold(context))
    if (prior.published and prior.plan.family == MEMBER_FAMILY_MANIFOLD and prior.plan.route.mode == route.mode
            and prior.plan.route.vendor == route.vendor):
        plan.member = prior.plan.member
    else:
        plan.member = member_resolve_family(MEMBER_FAMILY_MANIFOLD, route)
    plan.route = route
    plan.family = MEMBER_FAMILY_MANIFOLD
    plan.kind = MANIFOLD_KIND_UMAP
    plan.params = _umap_words(config, extras, target, mode, init_words, b)
    pins = Python.tuple(binding, images)
    return plan^


def _umap_target_words(target: PythonObject) raises -> List[Float64]:
    """NEW words 16 .. 18 of a coded target (the old door's `_umap_target` tuple: kind 1 categorical, 2 l2): the
    member's codes 0 / 1, target_n_neighbors as kept, the weight; none: the words of no target."""
    if target is None:
        var none: List[Float64] = [-1.0, 0.0, 0.5]
        return none^
    var words: List[Float64] = [0.0 if Int(py=target[0]) == 1 else 1.0, Float64(Int(py=target[3])),
                                Float64(py=target[4])]
    return words^


def _umap_target_view(target: PythonObject, n: Int) raises -> MemberMatrix:
    """`call.y` of a coded target: the codes (n x 1) or the admitted l2 rows (rows x dims)."""
    if Int(py=target[0]) == 1:
        return MemberMatrix(Int(py=target[6]), n, 1)
    return MemberMatrix(Int(py=target[6]), Int(py=target[7]), Int(py=target[8]))


def _umap_notice(plan: MemberPlan, mut call: MemberCall, context: PythonObject, b: PythonObject) raises:
    """init='multi_component' only (the route says so): the fit's notice, raised as the old door raised it, a
    UserWarning before the fit is published (a warnings-as-errors filter leaves the model unfitted)."""
    if (plan.route.flags & MEMBER_CAN_NOTICES) == 0:
        return
    call.block = MEMBER_BLOCK_NOTICES
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    # The block may lead with the truncation notice (MEMBER_NOTICE_UMAP_NEIGHBORS, 2026-12-06), which this door
    # already raised before the fit (`_umap_warn_neighbors`): only the init notice's row is raised here.
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    for r in range(call.dst.rows):  # small-loop(notices: at most two rows)
        if Int(w[r * MEMBER_NOTICE_WORDS]) == MEMBER_NOTICE_UMAP_INIT:
            metric_warn(umap_init_fallback_words(Int(w[r * MEMBER_NOTICE_WORDS + 1]),
                                                 Int(w[r * MEMBER_NOTICE_WORDS + 2])), b.UserWarning, context)


def _umap_warn_neighbors(n_neighbors: Int, n: Int, b: PythonObject, context: PythonObject) raises -> Int:
    """THE NEIGHBORS USED (Andrew 2026-12-06: do what umap-learn does): umap-learn's UserWarning, raised where the
    old door refused (before the fit, GIL held: a warnings-as-errors filter leaves the model unfitted, as
    umap-learn's `warn` before its fit), when the fit truncates n_neighbors; the rule and the words are core's
    (umap/spectral_init_notice.mojo). Returns the value used (`_n_neighbors`). One compare per fit."""
    var kept = umap_neighbors_kept(n_neighbors, n)
    if kept != n_neighbors:
        metric_warn(umap_neighbors_truncated_words(n_neighbors, n), b.UserWarning, context)
    return kept


def _umap_curve(plan: MemberPlan, mut call: MemberCall) raises -> Tuple[Float64, Float64]:
    call.block = MF_BLOCK_CURVE
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var ab = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    return (ab[0], ab[1])


def _umap_keep(model: PythonObject, settings: ManifoldSettings, binding: PythonObject, context: PythonObject,
    plan: MemberPlan, mut call: MemberCall, pins: PythonObject, n: Int, nc: Int,
    graph: Bool) raises -> Tuple[PythonObject, PythonObject, PythonObject, PythonObject, PythonObject]:
    """PACK AS VIEWS: the rows export copies the training rows ONCE into the state (the old door's copy of X), then
    `_transform_training` and `_transform_embedding` are views of the state's two blocks, pinned by the held owner
    (keyed on their addresses). `graph` (lane LEFT, wave 6: a fit that asked MANIFOLD_FIT_GRAPH_KEEP): THE GRAPH
    RECORD's words and, for an l2 target, its words (the one copy of y, made by this export with the GIL held, as
    the old door's `_umap_graph_record` copied it) as two more views of the state, pinned by the same owner.
    Returns (training, embedding, graph words or None, l2 target or None, the held owner); the caller writes the
    first four in the old PACK order. Also the transform's import fallback (`graph` False, lane SAVE-F): the
    imported state published as the fit publishes it."""
    call.flags = 0
    var rows = MemberMatrix()
    var em = MemberMatrix()
    var graph_words = MemberMatrix()
    var graph_target = MemberMatrix()
    # NEW-TO-KEEP (obligation 4; wave 7 round 3, lane R3-NEI): an export that raises (a device rows read, a
    # refused block) frees the state, which nothing holds yet; before, it was left unowned (a leak per failure).
    try:
        call.block = MF_BLOCK_ROWS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        rows = call.dst
        call.block = MF_BLOCK_EMBEDDING
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        em = call.dst
        if graph:
            call.block = MF_BLOCK_GRAPH
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            graph_words = call.dst
            var kind = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=graph_words.data)[1]
            if kind == 2.0:
                call.block = MF_BLOCK_GRAPH_TARGET
                _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
                graph_target = call.dst
    except error:
        member_free(plan, call)
        raise error^
    var owner = member_held_object_keep(model, binding, _umap_hold(context), pins, plan, call.state,
        List[Float64]())
    # mojolearn Arrays, as the old `_umap_copy` made them (`family_array` over THIS context's Array class, never a
    # NumPy array). Lane typed-core-L5 wave 5 fix: this read the context's `output_context`, a key the manifold
    # context does not hold (manifold_input adds it only around a sparse densify), so every UMAP fit raised KeyError
    var training = member_view_native_array(owner, rows.data, rows.rows, rows.cols, "<f4", context)
    var embedding = member_view_native_array(owner, em.data, n, nc, "<f4", context)
    # THE OBJECT KEY of the two published views (audit lane A5, wave 5; lane HK's recipe)
    var keys = List[Int](capacity=4)
    member_held_key(keys, training, rows.data)
    member_held_key(keys, embedding, em.data)
    member_held_view_identify(owner, keys, List[Int]())
    var words_view = PythonObject(None)
    var target_view = PythonObject(None)
    if graph:
        # the record's two views (not hold keys: `graph_` reads them as the old door read its record, per build)
        words_view = member_view_native_array(owner, graph_words.data, MF_GRAPH_WORDS, 0, "<f8", context)
        if graph_target.data != 0:
            target_view = member_view_native_array(owner, graph_target.data, graph_target.rows, graph_target.cols,
                "<f4", context)
    return (training, embedding, words_view, target_view, owner)


def _umap_fit_start_checks(settings: ManifoldSettings, n: Int, d: Int, nc: Int, context: PythonObject,
    mut init_pin: ArrayPin, mut init_meta: Optional[ArrayMetadata]) raises:
    """The old door's start checks, which stood BEFORE its target's (f2ed0dbf1e bindings/mani_umap_native_door.mojo
    `_umap_fit` / `_umap_fit_supplied`: `_umap_initial` (an array start's admission, shape refusal in its words and
    finite test; init='pca''s n_components test, the first test of its start run), then `umap_check_spectral_samples`),
    made here in that order (wave 7 round 2, lane R2-NEI: 1a164acbf2 left them to the member's FIT, after the
    target's refusals, so a fit with a bad start and a bad y raised the y's). The admitted start is the one the
    plan then uses (`init_meta`: admitted once); the member skips the finite scan (MANIFOLD_FIT_CHECKED) and
    repeats only compares. The 'random' / 'pca' start itself still runs in the member's FIT."""
    var nk = mani_keys()
    var init = mani_field(settings.values, nk[].k_init, "init")
    var scratch = DeviceRoute(DEVICE_CPU)  # `_umap_init_code` marks a route; this one is dropped
    var code = _umap_init_code(init, scratch)
    if code == MANIFOLD_INIT_ARRAY:
        var a = admit_family_meta(init, 2, "init", context, init_pin)
        if not umap_init_shape_matches(a.source.rows, a.source.cols, n, nc):
            var refusal = umap_init_shape_refusal(family_repr(array_python_shape(a)), n, nc)
            raise refusal^
        umap_check_init_finite(a.source.addr, a.source.rows * a.source.cols)
        init_meta = Optional(a^)
    if n == 1:
        # ONE ROW (audit-decisions, Andrew 2026-12-06): no start runs (umap-learn answers the zero embedding before
        # its init; core/manifold_member.mojo `_fit_one_row`), so the start's size tests do not apply
        return
    if code == MANIFOLD_INIT_PCA:
        umap_check_pca_components(nc, n, d)
    umap_check_spectral_samples(code == MANIFOLD_INIT_ARRAY or code == MANIFOLD_INIT_RANDOM
                                or code == MANIFOLD_INIT_PCA, n, nc)


def _umap_public_fit(model: PythonObject, settings: ManifoldSettings, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """`UMAP.fit(X, y, graph=None)` / fit_transform; returns the embedding (the caller returns the model for fit)."""
    classical_connect_numpy(context)
    var b = native_loaded_module("builtins")
    var binding = estimator_binding_routed(model, settings.mode, "_mojolearn_umap", mani_route_context(context), False)
    var source = args[0]
    var y = args[1]
    var validated = umap_parameters_fields(settings.values, context)
    var config = validated[0]
    var extras = validated[1]
    var nk = mani_keys()
    # the neighbor search, read and validated once per fit under the interned key (as the old door)
    var neighbors = umap_neighbors_value_code(py_get(settings.values, nk[].k_neighbors, nk[].k_exact),
                                              Int(py=extras[0]), settings.values)
    var supplied = args[2]
    if supplied is not None:
        return _umap_public_fit_graph(model, settings, source, y, supplied, config, extras, binding, context, b)
    var x_pin = ArrayPin()
    var x = admit_family_meta(source, 2, "X", context, x_pin)
    var copied = _umap_copied(source, x, context, b)
    # The old door's checks before its target, in its order (lane R2-NEI): X's finite scan (with the GIL held, as
    # the old door made it; the member skips it under MANIFOLD_FIT_CHECKED), n_neighbors, the start's checks.
    umap_check_input(x.source.addr, x.count)
    var n = x.source.rows
    var d = x.source.cols
    var nc = Int(py=config[1])
    umap_check_neighbors(Int(py=config[0]), n)
    var neighbors_used = _umap_warn_neighbors(Int(py=config[0]), n, b, context)
    var init_pin = ArrayPin()
    var init_meta = Optional[ArrayMetadata]()
    _umap_fit_start_checks(settings, n, d, nc, context, init_pin, init_meta)
    var target = PythonObject(None)
    if not (y is None):
        target = _umap_target(settings, y, n, context)
    var embedding = family_array(Python.tuple(n, nc), "<f4", context)
    var mode = _umap_mode(settings, context)
    var key = _umap_check_mode(binding, mode, "UMAP binary numeric mode disagrees with requested mode")
    # (lane LEFT, wave 6: `_umap_graph_record` was built here, a Python tuple of the settings, the neighbor search,
    # the target words and a copy of an l2 y, kept on the model for `graph_`; THE GRAPH RECORD is the state's now,
    # asked by MANIFOLD_FIT_GRAPH_KEEP below and published as two views by `_umap_keep`)
    var pins = PythonObject(None)
    var plan = _umap_public_plan(model, settings, config, extras, key, mode, binding, _umap_target_words(target),
        True, context, b, init_pin, init_meta, pins)
    var call = member_new(plan)
    call.x = MemberMatrix(x.source.addr, n, d)
    var flags = MANIFOLD_FIT_CURVE | MANIFOLD_FIT_GRAPH_KEEP | MANIFOLD_FIT_CHECKED
    if neighbors != 0:
        flags |= MANIFOLD_FIT_IVF
    if not (target is None):
        call.y = _umap_target_view(target, n)
        if Int(py=target[0]) == 1:
            flags |= MANIFOLD_Y_CODES
    call.flags = flags
    call.fit_output = MEMBER_OP_TRANSFORM
    call.dst = MemberMatrix(Int(py=classical_address(embedding)), n, nc)
    var py = Python()
    var curve = (Float64(0.0), Float64(0.0))
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
        call.fit_output = 0
        _umap_notice(plan, call, context, b)
        curve = _umap_curve(plan, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = binding
        _ = extras
        _ = target
        _ = x_pin
        _ = config
        _ = y
        _ = pins
        _ = init_pin
        _ = embedding
        _ = b
        member_free(plan, call)
        raise error^
    _ = init_meta^
    _ = init_pin^  # the pin held the start array through RUN
    # The member copied the NEW words into its state at NEW and reads its own copy from then on (the exports
    # below read none): the kept plan holds none, so a transform's hold hit copies no parameter list
    # (`member_held_object_view` copies the plan per hit; wave 7 round 1, lane R1-NEI).
    call.params = 0
    call.param_count = 0
    plan.params = List[Float64]()
    var kept = _umap_keep(model, settings, binding, context, plan, call, pins, n, nc, True)
    # THE GRAPH RECORD's target field: an l2 target's view of the state's copy (`kept[3]`), a categorical target's
    # codes array the door made (`target[2]`: the array the old record held, no copy), else None.
    var graph_target = kept[3]
    if not (target is None) and Int(py=target[0]) == 1:
        graph_target = target[2]
    _ = target  # the target (and an l2 y's pin) held through the FIT and the target export
    _ = x^
    _ = x_pin^  # the pin held X through the FIT and the rows export (the state's own copy)
    py_setitem(settings.fields, nk[].k_embedding_, embedding)
    py_setitem(settings.fields, nk[].k_n_features_in_, PythonObject(d))
    py_setitem(settings.fields, nk[].k_input_copied_, PythonObject(copied))
    py_setitem(settings.fields, nk[].k__transform_training, kept[0])
    py_setitem(settings.fields, nk[].k__transform_embedding, kept[1])
    py_setitem(settings.fields, nk[].k__transform_config, _umap_concat_tuple(config, extras))
    py_setitem(settings.fields, nk[].k__transform_mode, PythonObject(mode))
    py_setitem(settings.fields, nk[].k__umap_graph_words, kept[2])
    py_setitem(settings.fields, nk[].k__umap_graph_target, graph_target)
    py_setitem(settings.fields, nk[].k__umap_graph_cache, PythonObject(None))
    py_setitem(settings.fields, nk[].k_a_, PythonObject(curve[0]))
    py_setitem(settings.fields, nk[].k_b_, PythonObject(curve[1]))
    py_setitem(settings.fields, PythonObject("_n_neighbors"), PythonObject(neighbors_used))  # umap-learn's name
    return embedding


def _umap_fit_graph_pack(plan: MemberPlan, mut call: MemberCall, stores: PythonObject, n: Int, cap: Int,
    b: PythonObject, context: PythonObject) raises -> PythonObject:
    """`umap_graph_pack` of the graph fit's stores, between its FIT and the keep (or the no-X free): the pack's
    refusal (a count past the capacity) frees the new state, which nothing holds yet, and re-raises (obligation 4;
    wave 7 round 3, lane R3-NEI: before, that state was left unowned)."""
    var graph = PythonObject(None)
    try:
        graph = umap_graph_pack(stores, n, cap, b, context)
    except error:
        member_free(plan, call)
        raise error^
    return graph


def _umap_public_fit_graph(model: PythonObject, settings: ManifoldSettings, source: PythonObject, y: PythonObject,
    supplied: PythonObject, config: PythonObject, extras: PythonObject, binding: PythonObject,
    context: PythonObject, b: PythonObject) raises -> PythonObject:
    """`UMAP.fit(X, y, graph=G)` (lane sc-umap-graph-1): the old door's refusals and admissions in its order, ONE
    member FIT (MANIFOLD_FIT_GRAPH: the same entry, words and checks), the fitted graph packed from the stores the
    fit wrote; with X the held state as `_umap_public_fit`, without X no transform state and the marker."""
    var nk = mani_keys()
    var cfg = _umap_config_words(config, extras)
    var precomputed = cfg.metric == UMAP_METRIC_PRECOMPUTED
    var has_x = source is not None
    if precomputed and has_x:
        raise Error("ValueError: UMAP metric='precomputed' takes its distances from graph= and no X: "
                    + "call fit(None, graph=D)")
    if not precomputed and not (y is None):
        raise Error("ValueError: UMAP fitted from a connectivities graph takes no target y "
                    + "(a supervised fit needs the k-NN distances: metric='precomputed')")
    var g = umap_graph_input(supplied, context)
    var n = g.n
    var nc = Int(py=config[1])
    # The old door's checks before its target, in its order (lane R2-NEI; the member repeats only the compares and
    # skips X's finite scan under MANIFOLD_FIT_CHECKED): n_neighbors for the graph's n, X's admission, finite scan
    # (with the GIL held, as the old door) and rows, or init='pca' without X, then the start's checks.
    umap_check_neighbors(Int(py=config[0]), n)
    var neighbors_used = _umap_warn_neighbors(Int(py=config[0]), n, b, context)
    var x_pin = ArrayPin()
    var x_meta = Optional[ArrayMetadata]()
    var x_view = MemberMatrix()
    var d = n
    var copied = False
    if has_x:
        var x = admit_family_meta(source, 2, "X", context, x_pin)
        copied = _umap_copied(source, x, context, b)
        umap_check_input(x.source.addr, x.count)
        if x.source.rows != n:
            raise Error("ValueError: UMAP X has " + String(x.source.rows) + " rows but the graph has " + String(n))
        x_view = MemberMatrix(x.source.addr, x.source.rows, x.source.cols)
        d = x.source.cols
        x_meta = Optional(x^)
    else:
        var init_field = mani_field(settings.values, nk[].k_init, "init")
        if family_is_str(init_field) and String(py=init_field) == "pca":
            raise Error("ValueError: UMAP init='pca' needs the rows X; pass fit(X, graph=...) or another init")
    var init_pin = ArrayPin()
    var init_meta = Optional[ArrayMetadata]()
    _umap_fit_start_checks(settings, n, d, nc, context, init_pin, init_meta)
    var target = PythonObject(None)
    if not (y is None):
        target = _umap_target(settings, y, n, context)
    var embedding = family_array(Python.tuple(n, nc), "<f4", context)
    var mode = _umap_mode(settings, context)
    var key = _umap_check_mode(binding, mode, "UMAP binary numeric mode disagrees with requested mode")
    var target_kind = 0
    var target_k = 0
    if not (target is None):
        target_kind = Int(py=target[0])
        target_k = Int(py=target[3])
    # The fitted graph comes out of this fit (the record `graph_` rebuilds from does not exist without X):
    # a distance graph's fuzzy set bounded as a fit's, a supplied fuzzy graph its own size.
    var cap = g.nnz if g.nnz > 0 else 1
    if precomputed:
        var tkp = target_k if target_k > 0 else neighbors_used
        cap = umap_graph_capacity(n, neighbors_used, target_kind, tkp)
    var g_stores = umap_graph_stores(n, cap)
    var pins = PythonObject(None)
    var plan = _umap_public_plan(model, settings, config, extras, key, mode, binding, _umap_target_words(target),
        True, context, b, init_pin, init_meta, pins)
    var words: List[Int] = [UMAP_OP_FIT_KNN if precomputed else UMAP_OP_FIT_CONN, g.indptr.addr, g.indices.addr,
        g.data.addr, g.nnz, n, umap_store_address(g_stores[0]), umap_store_address(g_stores[1]),
        umap_store_address(g_stores[2]), 1 if has_x else 0]
    var call = member_new(plan)
    call.x = x_view
    var flags = MANIFOLD_FIT_GRAPH | MANIFOLD_FIT_CHECKED
    if not (target is None):
        call.y = _umap_target_view(target, n)
        if target_kind == 1:
            flags |= MANIFOLD_Y_CODES
    call.flags = flags
    call.params = Int(words.unsafe_ptr())
    call.param_count = MANIFOLD_GRAPH_WORDS
    call.fit_output = MEMBER_OP_TRANSFORM
    call.dst = MemberMatrix(Int(py=classical_address(embedding)), n, nc)
    var py = Python()
    var curve = (Float64(0.0), Float64(0.0))
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
        call.fit_output = 0
        call.params = 0
        call.param_count = 0
        _umap_notice(plan, call, context, b)
        curve = _umap_curve(plan, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = g_stores
        _ = g
        _ = target
        _ = x_pin
        _ = pins
        _ = init_pin
        _ = embedding
        member_free(plan, call)
        raise error^
    _ = len(words)
    _ = g^  # the admitted graph vectors stay pinned through RUN
    _ = target
    _ = init_meta^
    _ = init_pin^
    var graph = _umap_fit_graph_pack(plan, call, g_stores, n, cap, b, context)
    var kept = (PythonObject(None), PythonObject(None), PythonObject(None), PythonObject(None), PythonObject(None))
    plan.params = List[Float64]()  # read at NEW only (the call's own words were cleared above); see `_umap_public_fit`
    if has_x:
        kept = _umap_keep(model, settings, binding, context, plan, call, pins, n, nc, False)
    py_setitem(settings.fields, nk[].k_embedding_, embedding)
    py_setitem(settings.fields, nk[].k_n_features_in_, PythonObject(d))
    py_setitem(settings.fields, nk[].k_input_copied_, PythonObject(copied))
    if has_x:
        py_setitem(settings.fields, nk[].k__transform_training, kept[0])
        py_setitem(settings.fields, nk[].k__transform_embedding, kept[1])
        py_setitem(settings.fields, nk[].k__transform_config, _umap_concat_tuple(config, extras))
        py_setitem(settings.fields, nk[].k__transform_mode, PythonObject(mode))
    else:
        # no training rows: no state is kept, an earlier fit's transform state goes, and transform names the reason
        member_free(plan, call)
        _ = py_call(settings.fields.pop, nk[].k__transform_training, PythonObject(None))
        _ = py_call(settings.fields.pop, nk[].k__transform_embedding, PythonObject(None))
        _ = py_call(settings.fields.pop, nk[].k__transform_config, PythonObject(None))
        _ = py_call(settings.fields.pop, nk[].k__transform_mode, PythonObject(None))
        py_setitem(settings.fields, PythonObject(_UMAP_SUPPLIED_NO_X), PythonObject(True))
    _ = x_meta^
    _ = x_pin^  # the pin held X through the FIT and the rows export
    # no graph record (lane LEFT: THE GRAPH RECORD's two fields, where the old door stored a None record): `graph_`
    # is this fit's own graph, packed above
    py_setitem(settings.fields, nk[].k__umap_graph_words, PythonObject(None))
    py_setitem(settings.fields, nk[].k__umap_graph_target, PythonObject(None))
    py_setitem(settings.fields, nk[].k__umap_graph_cache, graph)
    py_setitem(settings.fields, nk[].k_a_, PythonObject(curve[0]))
    py_setitem(settings.fields, nk[].k_b_, PythonObject(curve[1]))
    py_setitem(settings.fields, PythonObject("_n_neighbors"), PythonObject(neighbors_used))  # umap-learn's name
    return embedding


def _umap_public_transform(model: PythonObject, settings: ManifoldSettings, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """`UMAP.transform(X)` by the held state, after the old door's refit refusal (made per call, as before)."""
    classical_connect_numpy(context)
    var bt = builtin_types()
    var op = native_loaded_module("operator")
    var nk = mani_keys()
    if not py_contains(settings.values, nk[].k__transform_training):
        # the refusal's own path (lane sc-umap-graph-1): a model fitted from a supplied graph alone has no rows
        if py_contains(settings.values, PythonObject(_UMAP_SUPPLIED_NO_X)):
            raise Error("ValueError: UMAP transform needs the training rows: this model was fitted from a graph "
                        + "without X; fit(X, graph=...) keeps X for transform")
        raise Error("UMAP transform requires a successful fit")
    var validated = umap_parameters_fields(settings.values, context)
    var config = validated[0]
    var extras = validated[1]
    var mode = _umap_mode(settings, context)
    var fitted_config = mani_field(settings.values, nk[].k__transform_config, "_transform_config")
    var fitted_mode = mani_field(settings.values, nk[].k__transform_mode, "_transform_mode")
    if (Bool(py=py_call(bt[].t_bool, py_call(op.ne, _umap_concat_tuple(config, extras), fitted_config)))
            or Bool(py=py_call(bt[].t_bool, py_call(op.ne, PythonObject(mode), fitted_mode)))):
        raise Error("UMAP parameters or numeric mode changed after fit; refit before transform")
    # The fitted route is selected only after the live-mode/refit refusal,
    # so changing a fitted identical model to unavailable fast still says refit.
    var binding = estimator_binding_routed(model, fitted_mode, "_mojolearn_umap", mani_route_context(context), False)
    var x_pin = ArrayPin()
    var x = admit_family_meta(args[0], 2, "X", context, x_pin)
    var training_field = mani_field(settings.values, nk[].k__transform_training, "_transform_training")
    var fitted_field = mani_field(settings.values, nk[].k__transform_embedding, "_transform_embedding")
    # THE OBJECT KEY (audit lane A5, wave 5; lane HK's recipe): (address, identity) of each of the two fields
    var keys = List[Int](capacity=4)
    member_held_key(keys, training_field, _umap_field_address(training_field))
    member_held_key(keys, fitted_field, _umap_field_address(fitted_field))
    var hold = _umap_hold(context)
    var held = member_held_object_view(model, binding, hold, keys, List[Float64]())
    if not held.published:
        # THE VIEW HOLD's import fallback (unpickle, clone, a reassigned field): the two fields imported ONCE
        # (the old door's admission words), the state kept under their addresses.
        var training_pin = ArrayPin()
        var fitted_pin = ArrayPin()
        var training = _umap_state(training_field, "training", context, training_pin)
        var fitted = _umap_state(fitted_field, "embedding", context, fitted_pin)
        var key = _umap_check_mode(binding, mode, "UMAP binary numeric mode disagrees with fitted mode")
        var init_pin = ArrayPin()
        var init_meta = Optional[ArrayMetadata]()
        var pins = PythonObject(None)
        var b = native_loaded_module("builtins")
        var plan = _umap_public_plan(model, settings, config, extras, key, mode, binding,
            _umap_target_words(PythonObject(None)), False, context, b, init_pin, init_meta, pins)
        var call = member_new(plan)
        try:
            call.block = MF_BLOCK_ROWS
            call.x = MemberMatrix(training.source.addr, training.source.rows, training.source.cols)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
            call.block = MF_BLOCK_EMBEDDING
            call.x = MemberMatrix(fitted.source.addr, fitted.source.rows, fitted.source.cols)
            call.flags = MEMBER_IMPORT_DONE
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        except error:
            member_free(plan, call)
            raise error^
        var n_training = training.source.rows
        _ = training^
        _ = fitted^
        _ = training_pin^
        _ = fitted_pin^
        plan.params = List[Float64]()  # read at NEW only: the kept plan holds none (see `_umap_public_fit`)
        # THE OBJECT KEY, case (a) (lane SAVE-F, finding F1 of w7 round 1): the import copied both fields into the
        # state, so the two fields are RE-POINTED to the state's views exactly as the fit publishes them
        # (`_umap_keep`: writable "<f4" C-order mojolearn Arrays of the same shapes; the admission above refused
        # anything else, so dtype, shape and writability are the loaded fields'), keyed on the views. The loaded
        # arrays are then released once nothing else holds them: the training rows and the embedding are held
        # once, as the old door (which kept no state) held them. Replacing two existing keys keeps the dict order.
        # The import's `call.flags` (MEMBER_IMPORT_DONE) is cleared by `_umap_keep` before its exports.
        var kept = _umap_keep(model, settings, binding, context, plan, call, pins, n_training, Int(py=config[1]),
            False)
        py_setitem(settings.fields, nk[].k__transform_training, kept[0])
        py_setitem(settings.fields, nk[].k__transform_embedding, kept[1])
        held.keeper = kept[4]
        held.state = call.state
        held.plan = plan^
        held.published = True
    var nq = x.source.rows
    # n_components from the validated settings, as the old door read it (`config[1]`): the refusal above made them
    # the fitted ones, and the member checks the buffer against its own fitted count.
    var nc = Int(py=config[1])
    var output = family_array(Python.tuple(nq, nc), "<f4", context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(x.source.addr, nq, x.source.cols)
    call.dst = MemberMatrix(Int(py=classical_address(output)), nq, nc)
    # The old door's window (f2ed0dbf1e `_umap_transform` :818-828): the state test, X's finite scan, the
    # same-input compare and the reused embedding's copy with the GIL HELD (MANIFOLD_TRANSFORM_CHECK); only the
    # transform entry with it released (MANIFOLD_TRANSFORM_CHECKED, which skips the two scans made here).
    call.flags = MANIFOLD_DST_ZEROED | MANIFOLD_TRANSFORM_CHECK
    _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM, call)
    if call.out_cols == 0:
        call.flags = MANIFOLD_DST_ZEROED | MANIFOLD_TRANSFORM_CHECKED
        var py = Python()
        try:
            with GILReleased(py):
                _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM, call)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = x_pin
            _ = held.keeper
            _ = output
            raise released_error^
    _ = x^
    _ = x_pin^  # the pin held X through RUN
    _ = held.keeper
    return output


def _umap_field_address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without one: a miss, never a refusal here."""
    if value is None:
        return -1
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def umap_public_operation(model: PythonObject, settings: ManifoldSettings, operation: Int, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """UMAP: fit / fit_transform args = (X, y, graph); transform args = (X,)."""
    if operation == MANI_OPN_FAMILY_MANI_UMAP_FIT:
        _ = _umap_public_fit(model, settings, args, context)
        return model
    if operation == MANI_OPN_FAMILY_MANI_UMAP_FIT_TRANSFORM:
        return _umap_public_fit(model, settings, args, context)
    if operation == MANI_OPN_FAMILY_MANI_UMAP_TRANSFORM:
        return _umap_public_transform(model, settings, args, context)
    # Unreachable from the entry (an unknown name is refused there by name).
    raise Error("RuntimeError: unknown UMAP operation code " + String(operation))
