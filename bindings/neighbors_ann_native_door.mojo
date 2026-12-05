# SPDX-License-Identifier: Apache-2.0
# Native fit/refine boundaries for IVFIndex and the approximate ANN indexes.
# Public wrappers hand over inputs, settings and a binding placeholder; this
# owner admits the live binding, retains input descriptors, validates targets,
# executes the existing algorithms and completes fitted state/results.
# Numerical exports still use the existing packed CPython extension ABI; a
# descriptor-only ANN provider remains explicit migration work. No arithmetic
# or vendor identity lane is introduced by these boundary repairs.
from bindings.function_scope_door import FunctionScope, ScopeBlock
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from core.shared_slot import SharedSlot
from bindings.py_keys import py_key
from x_ann.neighbors_ann_run import (
    ann_check_dimension, ann_shape_size, ann_c_strides, ivf_metric_known, ivf_metric_refusal, ivf_check_n_lists, ivf_fit_plan,
    pq_fit_plan, ann_check_n_lists, sq_check_train_per_list, rabitq_code_words, cagra_degrees,
    cagra_copy_dataset, refine_metric_known, refine_metric_refusal, refine_metric_root, refine_check_features, refine_candidates_refusal,
    refine_candidates_k0, refine_check_candidate_kind, refine_narrow_ids, refine_check_status,
)
from bindings.admitted_family_door import admit_family_meta
from x_ann.knn_graph_plan import knn_graph_check
from core.neighbors_entry_table_umap import umap_ops_entry, umap_neighbors_graph_call
from umap.graph_out import umap_graph_capacity
from bindings.umap_graph_pack import umap_graph_stores, umap_store_address, umap_graph_pack
from bindings.py_balanced import py_fields
from bindings.admitted_finite_wording import admitted_finite_wording
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.native_prepared_owner_unpack import prepared_drop
from bindings.native_buffer_owner_pack import native_storage_allocate, native_buffer_view
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_setattr
from bindings.classical_arrays_door import classical_address, classical_is_array
from bindings.classical_attributes_door import classical_connect_numpy, classical_check_layout
from bindings.classical_validate_unpack import classical_view, classical_refuse_sparse, classical_estimator_name
from providers.python.estimator_binding_pyapi_door import estimator_arguments, estimator_binding_device
from providers.python.function_device_boundary_door import function_device_admit
from core.function_device import function_device_default
from providers.python.array_metadata_pyapi_door import ArrayMetadata, ArrayPin, array_shape_once, array_metadata_once
from core.cast_in import CAST_KIND_SIGNED, CAST_KIND_UNSIGNED
from bindings.family_common_unpack import (
    family_repr,
    family_str,
    family_type_name,
)
from bindings.family_common_pack import (
    family_call,
    family_array,
    family_field,
)
# TOMBSTONE: ann_candidates_i32 / _ann_item (core/neighbors_ann_impl.mojo, a two-pass serial byte walk, merged into admit_ids) deleted 2026-11-08 by lane a3-admit-decomp-prep-metrics; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A3_ADMISSION_HELPERS.patch.
from bindings.parallel_public_result_door import parallel_public_result
from bindings.ivf_ops_native_door import ivf_ops_key, ivf_door_build
from core.ivf_entry_table import IvfIndexSpans, IvfIndexWords
from ivf.ivf_query_run import IvfBuildRequest
# THE IVF STATE (lane IVF, wave 6): the resident index is a neighbors member state (bindings/ivf_held_door.mojo).
from bindings.ivf_held_door import ivf_held_drop, ivf_held_keep, ivf_held_make, ivf_held_pair
from bindings.neighbors_knn_native_door import _knn_member_context, _knn_route, knn_ops_key
from core.member_abi import MemberPlan
from core.neighbors_ivf_words import NB_IVF_BUILD, NB_KIND_IVF, nb_ivf_key_word
from providers.python.estimator_binding_pyapi_door import estimator_binding_routed
from bindings.image_identity_pack import image_identity_mode_of
from bindings.native_ops_key_ann_unpack import ann_ops_key, ann_function_ops_words
from std.python._cpython import GILReleased
from core.native_descriptor_abi import NativeDescriptorCall
from x_ann.neighbors_ann_fit_run import (
    ANN_NO_TICKET, AnnCagraFitRequest, AnnPqFitRequest, AnnRabitqFitRequest, AnnSqFitRequest,
    ann_cagra_fit_run, ann_pq_fit_resident_run, ann_pq_fit_run, ann_pq_register_run, ann_rabitq_fit_run,
    ann_release_run, ann_sq_fit_run,
)
from core.neighbors_entry_table import NeighborsEntryKey
from core.neighbors_entry_table_ann import ann_ops_entry, ann_function_call, ANN_OP_REFINE, ANN_OP_KNN_GRAPH
from x_ann.neighbors_ann_fit_run import (
    AnnPqFitRequest, AnnSqFitRequest, AnnRabitqFitRequest, AnnCagraFitRequest, ann_borrowed, ann_on_device,
)
from bindings.neighbors_ann_query_native_door import neighbors_ann_search, ann_pq_materialize, ann_stored_drop
from bindings.mode_metadata_native_door import _fields
from bindings.p3nc_fitted_freeze_unpack import fitted_freeze
from providers.python.estimator_lifecycle_pyapi_unpack import estimator_outside, estimator_fit_begin
from providers.python.neighbors_public_lifecycle_pyapi_door import (
    NeighborPublicCall, _target, neighbors_public_end, neighbors_public_finish, neighbors_public_refusal,
)


# ---- from bindings/ann_fit_ops_native_door.mojo (inlined: its one importer is this file) ----
# SPDX-License-Identifier: Apache-2.0
# The boundary of the ANN fit operations (lane dw-neighbors, 2026-11-21):
# what the four fit doors of bindings/neighbors_ann_native_door.mojo
# (`IVFPQIndex`, `IVFSQIndex`, `IVFRaBitQIndex`, `CagraIndex`) share to reach
# the x_ann image through its operations table
# (core/neighbors_entry_table_ann.mojo).
#
# UNPACK is `ann_ops_key` (bindings/native_ops_key_ann_unpack.mojo: one exact
# read of the image's module dictionary for the key it recorded when it
# published) and one table lookup for the entry, once per fit. RUN is
# x_ann/neighbors_ann_fit_run.mojo (typed requests, no Python). The
# `ann_door_*` calls here hold the interpreter lock rule of the old exports:
#   - the five builds run with the GIL RELEASED around the whole table call,
#     on a GPU image and on the CPU column alike;
#   - the registration of a resident IVF-PQ build and the release of a
#     resident handle run with the GIL HELD: the resident registry
#     (x_ann/resident.mojo) is guarded by it and has no lock word.
# The resident IVF-PQ fit is therefore two table calls, the two phases its
# export had: the build is never under the GIL and the registry is never
# reached without it.

#: "No resident handle" (the registry mints handles from 1).
comptime ANN_NO_HANDLE = 0


def ann_ops_key_probe(binding: PythonObject) raises -> NeighborsEntryKey:
    """`ann_ops_key`, or a key with vendor -1 when `binding` records none
    (not a compiled module; an image that predates the table). No code of
    `binding` runs."""
    try:
        return ann_ops_key(binding)
    except:
        return NeighborsEntryKey(-1, -1)


def _ann_function_ops(native: PythonObject) raises -> NativeDescriptorCall:
    """The ANN operations entry refine / knn_graph call (lane typed-core-L8 wave 5b): the keyed table's, read with
    `ann_ops_key`'s one key read, or, on a GPU image built with no vendor, the image-lifetime entry it records
    (`x_ann_unkeyed_entry`, bindings/_mojolearn_x_ann.mojo `_publish_ann_ops`): the bodies its by-name exports ran
    before wave 5, so the vendorless image serves both again. One pointer read on that path only."""
    var found = ann_function_ops_words(native)
    if found[1] != 0:
        var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=found[1])[0]
        return call
    return ann_ops_entry(found[0])


def ann_door_pq_fit(entry: NativeDescriptorCall, request: AnnPqFitRequest) raises:
    with GILReleased(Python()):
        ann_pq_fit_run(entry, request)


def ann_door_pq_fit_resident(entry: NativeDescriptorCall, request: AnnPqFitRequest) raises -> Int:
    """The resident IVF-PQ fit: the build with the GIL released, then the
    registration with it held. The handle, or `ANN_NO_HANDLE` when the image
    keeps no resident fit (nothing was built: take `ann_door_pq_fit`)."""
    var ticket = ANN_NO_TICKET
    with GILReleased(Python()):
        ticket = ann_pq_fit_resident_run(entry, request)
    if ticket == ANN_NO_TICKET:
        return ANN_NO_HANDLE
    return ann_pq_register_run(entry, ticket)


def ann_door_sq_fit(entry: NativeDescriptorCall, request: AnnSqFitRequest) raises:
    with GILReleased(Python()):
        ann_sq_fit_run(entry, request)


def ann_door_rabitq_fit(entry: NativeDescriptorCall, request: AnnRabitqFitRequest) raises:
    with GILReleased(Python()):
        ann_rabitq_fit_run(entry, request)


def ann_door_cagra_fit(entry: NativeDescriptorCall, request: AnnCagraFitRequest) raises:
    with GILReleased(Python()):
        ann_cagra_fit_run(entry, request)


def ann_door_release(entry: NativeDescriptorCall, handle: Int) raises:
    # GIL held: a pop of the resident registry.
    ann_release_run(entry, handle)

# ---------------------------------------------------------------- shared steps

# The IVF query admission stamp's slot in the native prepared registry
# (bindings/native_prepared_owner.mojo): weakly keyed by the model, outside
# `__dict__`, never pickled. Written by the first query, dropped by fit/extend.
comptime IVF_QUERY_STATE_SLOT = "neighbor_ivf_query_state_v1"


def _ann_int(owner: String, name: String, value: PythonObject) raises -> PythonObject:
    """`_expansion_ann._ann_int` (and `_ivf_impl._int_param`, the same rule
    under owner "IVFIndex"): an int that is not a bool, as `int(v)`."""
    var b = builtin_types()
    if py_type(value) is not b[].t_int:
        raise Error("TypeError: mojolearn " + owner + ": " + name + " must be an int, got " + family_type_name(value))
    return value


def _ann_param(fields: PythonObject, owner: String, name: String) raises -> PythonObject:
    """`self._p(name)`: the constructor parameter `name` through `_ann_int`."""
    return _ann_int(owner, name, family_field(fields, name))


def _ann_empty(count: Int, typestr: String, context: PythonObject) raises -> PythonObject:
    """`_buffer.empty((count,), typestr)`: a zero-filled C-order Array, with
    `Array`'s refusal of a negative dimension."""
    ann_check_dimension(count)
    return family_array(Python.tuple(count), typestr, context)


def _ann_view(other: PythonObject, shape: PythonObject, context: PythonObject) raises -> PythonObject:
    """`other.reshape(shape)` of a C-order Array (`Array._view_of`): the
    same memory under a new shape, `other` kept alive through `_base`."""
    var b = builtin_types()
    var rank = len(shape)
    var dims = List[Int](capacity=rank)
    for k in range(rank):  # driver-loop: over array rank metadata
        dims.append(Int(py=shape[k]))
    var size = ann_shape_size(dims)
    if size != Int(py=other.size):
        raise Error("mojolearn: cannot reshape size " + String(Int(py=other.size)) + " into " + family_repr(shape))
    var item = Int(py=other.itemsize)
    var steps = ann_c_strides(dims, item)
    var strides = Python.list()
    for k in range(rank):  # driver-loop: over array rank metadata
        _ = py_call(strides.append, PythonObject(steps[k]))
    var view = native_storage_allocate(context["array_class"])
    py_setattr(view, "_store", other._store)
    py_setattr(view, "_base", other)
    py_setattr(view, "_pin", other._pin)
    py_setattr(view, "_mv", other._mv)
    py_setattr(view, "_addr", other._addr)
    py_setattr(view, "_readonly", other._readonly)
    py_setattr(view, "shape", py_call(b[].t_tuple, shape))
    py_setattr(view, "dtype", other.dtype)
    py_setattr(view, "ndim", PythonObject(rank))
    py_setattr(view, "size", PythonObject(size))
    py_setattr(view, "itemsize", PythonObject(item))
    py_setattr(view, "nbytes", PythonObject(size * item))
    py_setattr(view, "order", PythonObject("C"))
    py_setattr(view, "strides", py_call(b[].t_tuple, strides))
    return view


def _ann_as_array(x: PythonObject, context: PythonObject) raises -> PythonObject:
    """The float32 C-order X as the mojolearn Array `as_f32_c` returned: the
    converted copy or the caller's Array as is, or a zero-copy Array view of
    the caller's buffer (`Array.from_buffer`)."""
    if classical_is_array(x, context):
        return x
    return _ann_buffer_array(x, Int(py=x.shape[0]), Int(py=x.shape[1]), Int(py=classical_address(x)), context)


def _ann_buffer_array(x: PythonObject, rows: Int, cols: Int, address: Int,
                      context: PythonObject) raises -> PythonObject:
    # The native buffer export pins storage only; dtype, shape and address
    # come from the operation's captured descriptor rather than Python fields.
    var pin = native_buffer_view(x)
    var array = native_storage_allocate(context["array_class"])
    py_setattr(array, "_store", x)
    py_setattr(array, "_base", PythonObject(None))
    py_setattr(array, "_pin", pin)
    py_setattr(array, "_mv", py_call(py_call(pin.cast, "B").cast, "f"))
    py_setattr(array, "_addr", PythonObject(address))
    py_setattr(array, "_readonly", pin.readonly)
    py_setattr(array, "shape", Python.tuple(rows, cols))
    py_setattr(array, "dtype", PythonObject("<f4"))
    py_setattr(array, "ndim", PythonObject(2))
    py_setattr(array, "size", PythonObject(rows * cols))
    py_setattr(array, "nbytes", PythonObject(rows * cols * 4))
    py_setattr(array, "itemsize", PythonObject(4))
    py_setattr(array, "strides", Python.tuple(cols * 4, 4))
    py_setattr(array, "order", PythonObject("C"))
    return array


# TOMBSTONE: `_ann_entry` (the by-name read of the `x_ann_refine` / `x_ann_knn_graph` exports, its two callers)
# deleted 2026-12-04 by lane typed-core-L8 wave 5; code recoverable at 58cce46b3a. refine and knn_graph call the
# ANN operations table (ANN_OP_REFINE, ANN_OP_KNN_GRAPH).


def _ann_borrowed(minter: NeighborsEntryKey, own: NeighborsEntryKey) -> Bool:
    """Whether a resident handle minted by the image `minter` is BORROWED by
    the estimator whose device image is `own`: the two images are different
    DEVICE columns (one is the CPU host image, the other a GPU image). The
    estimator that minted the handle is then another estimator, on the other
    device, that was handed this fitted state in memory
    (`_check_both.on_device`: `model.check`, `verify --cross-check`) and
    still owns it. The device column is told by the two images' table keys
    (`x_ann_native_key`, vendor word 0 = the CPU column;
    x_ann/neighbors_ann_fit_run.mojo `ann_borrowed`; IVF-Flat told it the same
    way until lane IVF made its index a member state shared by reference). An own image that records no key
    counts as not a GPU image, as it did when the test was the presence of
    the release export (lane dw-neighbors, 2026-11-21: that export is no
    longer read by name).
    Two images of ONE device (identical and fast, or a module and its
    import-time query alias) are never borrowed from each other."""
    return ann_borrowed(minter, own)


# TOMBSTONE (lane IVF, wave 6): `ivf_release_held` (pop the `_resident` tuple `(key, handle, binding)` and
# release its handle through the minting image's table unless a twin on the other device borrowed it) deleted:
# the handle is a neighbors member state's, released once by its FREE when the owner in `_resident` dies
# (bindings/ivf_held_door.mojo `ivf_held_drop` pops it where this released it). Recoverable at d3d5ebf6e1.


def ivf_member_plan(model: PythonObject, base: PythonObject, context: PythonObject) raises -> MemberPlan:
    """THE IVF STATE's member plan: the neighbors member entry of `base`, the estimator's base image on its
    device (`_mojolearn` through its binding route, or a saved CPU class's host route), resolved once per
    estimator and kept in THE ROUTE RECORD under the family's shared context (`_knn_route`, as the k-NN
    estimators' states are), with the IVF kind's NEW words. A later miss reads the record (one record read,
    two compares)."""
    var scope = _knn_member_context(context)
    var plan = _knn_route(model, base, knn_ops_key(base), NB_KIND_IVF, scope)
    var words: List[Float64] = [Float64(NB_KIND_IVF), 0.0, 0.0, 2.0, 0.0, 0.0]
    plan.params = words^
    return plan^


def _ann_release(fields: PythonObject, binding: PythonObject) raises:
    """`_release_resident`: pop the held `(key, handle, binding)`, if any,
    and release the handle through the MINTING image's operations table
    (core/neighbors_entry_table_ann.mojo ANN_OP_INDEX_RELEASE), GIL held.
    Quiet on a minter that records no table key or is the CPU column (which
    keeps no resident index), and on a handle already gone.

    `binding` is the image of the estimator's own device. A handle the other
    device's image minted is borrowed (`_ann_borrowed`): this estimator
    forgets it and builds its own, and never releases it, because its owner
    still searches through it.

    Before (lane dw-neighbors, 2026-11-21): the minter's `x_ann_index_release`
    export read by name from its module dictionary, a second by-name read of
    the estimator's own image for the borrowed test, and a Python call. Now
    two key reads and one table call. Once per fit, never per query."""
    var cached = py_call(fields.pop, PythonObject("_resident"), PythonObject(None))
    if cached is None:
        return
    var b = native_loaded_module("builtins")
    if py_type(cached) is not b.tuple or len(cached) != 3 or py_type(cached[1]) is not b.int:
        raise Error("TypeError: ANN resident state requires its native key, handle and module")
    if py_type(cached[2]) is not py_type(b):
        raise Error("TypeError: ANN resident state requires its compiled module owner")
    # Import-connected query aliases hold the key of the original module.
    # Read only the exact module dictionary, never __getattr__.
    var minter = ann_ops_key_probe(cached[2])
    if not ann_on_device(minter):
        return
    if py_type(binding) is py_type(b) and _ann_borrowed(minter, ann_ops_key_probe(binding)):
        return
    try:
        ann_door_release(ann_ops_entry(minter), Int(py=cached[1]))
    except:
        pass


def _ann_key_entry(fields: PythonObject, name: String) raises -> PythonObject:
    """One element of `_resident_key`: ("device",) for an array not in the
    instance dict, else (id, address, shape) of the stored array."""
    var b = native_loaded_module("builtins")
    var a = py_get(fields, PythonObject(name), PythonObject(None))
    if a is None:
        return Python.tuple(PythonObject("device"))
    return Python.tuple(py_call(b.id, a), a._addr, py_call(b.tuple, a.shape))


# ---------------------------------------------------------------- IVFIndex


def _ivf_metric(fields: PythonObject, context: PythonObject) raises -> PythonObject:
    """`IVFIndex._metric_code`."""
    var b = native_loaded_module("builtins")
    var metric = family_field(fields, "metric")
    var table = context["family_xn_ann_ivf_metrics"]
    if py_type(metric) is b.str:
        if not py_contains(table, metric):
            raise Error("mojolearn IVFIndex: metric must be one of " + family_repr(py_call(b.sorted, table))
                        + ", got " + family_repr(metric))
        return table[metric]
    # A bool is refused as a value, with the former path's wording
    # (`IVFIndex._metric_code`: `isinstance(metric, bool)` -> ValueError).
    if py_type(metric) is b.bool:
        raise Error("mojolearn IVFIndex: the metric codes are 0 (L2Expanded) and 1 (L2SqrtExpanded), got "
                    + family_repr(metric))
    # Exact words before conversion or equality: arbitrary numeric protocols
    # must never execute while admitting mutable estimator parameters.
    if py_type(metric) is not b.int and py_type(metric) is not b.float:
        raise Error("TypeError: mojolearn IVFIndex: metric must be an exact native name or code")
    var code = Float64(py=metric)
    if not ivf_metric_known(code):
        raise ivf_metric_refusal(family_repr(metric))  # the repr is built only on refusal
    return PythonObject(Int(code))


def ann_keep_array(source: PythonObject, x: PythonObject, context: PythonObject) raises -> PythonObject:
    """What `as_f32_c(source)` returned for the converted `x`: the caller's
    own C-order float32 Array itself, else `_ann_as_array(x)`."""
    if (classical_is_array(source, context) and String(source.dtype) == "<f4"
            and String(source.order) == "C"):
        return source
    return _ann_as_array(x, context)


def _ivf_extension(fields: PythonObject, binding: PythonObject, context: PythonObject) raises:
    """`IVFIndex._extension`: the binary's own compile-time mode must be the
    one requested (`int(fn()) != _MODE_CODE.get(want)`)."""
    var b = native_loaded_module("builtins")
    var operator = native_loaded_module("operator")
    var want = py_get(fields, PythonObject("numeric_mode"), PythonObject(None))
    if want is None or not Bool(py=py_call(b.bool, want)):
        want = context["backend_fields"]["_DEFAULT_MODE"]
    # THE IMAGE IDENTITY RECORD (lane AIDR's reader; audit AIVF, wave 6): the binding's own record answers
    # `ivf_numeric_mode` (a registered image exports it, so the record answers exactly where the getter
    # existed); the getattr and the call only for an object with no record (a CPU-only facade, a test double).
    var recorded = image_identity_mode_of(binding, "ivf")
    var getter = PythonObject(None)
    if recorded < 0:
        getter = family_call(b.getattr, binding, PythonObject("ivf_numeric_mode"), PythonObject(None))
    if recorded >= 0 or getter is not None:
        var got = PythonObject(recorded) if recorded >= 0 else family_call(b.int, family_call(getter))
        var wanted = py_get(context["family_xn_ann_ivf_mode_codes"], want, PythonObject(None))
        if Bool(py=family_call(operator.ne, got, wanted)):
            raise Error("RuntimeError: mojolearn IVFIndex: numeric_mode=" + family_repr(want) + " was requested but "
                        + family_str(family_call(b.getattr, binding, PythonObject("__name__")))
                        + " reports another compile-time mode; rebuild it with bash bindings/build_ivf.sh")


def _ivf_fit(model: PythonObject, args: PythonObject, context: PythonObject,
               x_snapshot: ArrayMetadata, x_pin: ArrayPin) raises -> PythonObject:
    """`IVFIndex.fit(X)`: `ivf_flat_build_resident` when the binding has it
    (the list vectors stay in its handle), else `ivf_flat_build`."""
    var b = native_loaded_module("builtins")
    var binding = args[0]
    var fields = _fields(model)
    _ = py_call(fields.pop, PythonObject("_device_list_data"), PythonObject(None))
    # A refit replaces every fitted array: drop the query admission stamp
    # (bindings/neighbor_query_native.mojo `_admit_state`, kept in the native
    # prepared registry outside `__dict__`) and what it holds.
    var stamp_mods = NativeModules()
    prepared_drop(stamp_mods, IVF_QUERY_STATE_SLOT, model)
    # THE IVF STATE (lane IVF): the previous index's owner is dropped here, where `ivf_release_held` released
    # its handle; the state's FREE releases it now, or when a twin or a search in flight that still holds the
    # owner lets it go (bindings/ivf_held_door.mojo).
    ivf_held_drop(fields)
    var n = x_snapshot.shape[0]
    var dim = x_snapshot.shape[1]
    var n_lists_o = _ann_param(fields, "IVFIndex", "n_lists")
    var iters = _ann_param(fields, "IVFIndex", "kmeans_n_iters")
    var seed = _ann_param(fields, "IVFIndex", "random_state")
    var metric = _ivf_metric(fields, context)
    var n_lists = Int(py=n_lists_o)
    ivf_check_n_lists(n_lists)
    var plan = ivf_fit_plan(n, dim, n_lists)
    var centers = _ann_empty(plan.centers, "<f4", context)
    var norms = _ann_empty(plan.norms, "<f4", context)
    var offsets = _ann_empty(plan.offsets, "<i4", context)
    var indices = _ann_empty(plan.indices, "<i4", context)
    _ivf_extension(fields, binding, context)
    # RUN (ivf/ivf_query_run.mojo `ivf_build_run`): one call of the image's
    # IVF-Flat operations table under the key read here, once per fit.
    # Before: two by-name reads of the module dictionary (`ivf_flat_build_resident`,
    # then `ivf_flat_build`), a six-word and a five- or six-word Python list,
    # a Python call and, in the export, eleven or twelve boxed-word reads.
    var ops_key = ivf_ops_key(binding)
    if not ops_key.on_device() and not ops_key.builds():
        raise Error("ImportError: mojolearn IVFIndex: "
                    + family_str(family_call(b.getattr, binding, PythonObject("__name__"), binding))
                    + " exports no ivf_flat_build; this binary predates the build and search split, "
                    + "rebuild it with bash bindings/build_ivf.sh")
    var words = IvfIndexWords(n, dim, n_lists, Int(py=metric))
    var iters_word = Int(py=iters)
    var seed_word = Int(py=seed)
    if ops_key.on_device():
        # THE IVF STATE (lane IVF; bindings/ivf_held_door.mojo): the resident build is the member state's FIT
        # (core/neighbors_member.mojo THE IVF KIND): x, centers_out, center_norms_out, offsets_out, indices_out
        # (the list vectors stay in the state's handle), the same table call with the same words, GIL held as
        # `ivf_door_build` held it on a GPU image. The member entry is the estimator's base image's on this
        # device, resolved once per estimator (THE ROUTE RECORD, `ivf_member_plan`).
        var base = estimator_binding_routed(model, py_get(fields, PythonObject("numeric_mode")), "_mojolearn",
                                            context)
        var plan = ivf_member_plan(model, base, context)
        var key_word = nb_ivf_key_word(ops_key.mode, ops_key.vendor, ops_key.image)
        var state = ivf_held_make(plan, NB_IVF_BUILD, key_word, n_lists, Int(py=metric), iters_word, seed_word,
            x_snapshot.source.addr, n, dim,
            IvfIndexSpans(Int(py=classical_address(centers)), Int(py=classical_address(norms)),
                          Int(py=classical_address(offsets)), Int(py=classical_address(indices)), 0), True)
        _ = words^  # the build's index words are the state's (n, dim, n_lists, metric above)
        _ = x_snapshot  # retain the captured storage owners through native execution
        _ = x_pin
        _ = centers  # keep the Python object alive through the native call above
        _ = norms  # keep the Python object alive through the native call above
        _ = offsets  # keep the Python object alive through the native call above
        _ = indices  # keep the Python object alive through the native call above
        var centers_view = _ann_view(centers, Python.tuple(n_lists, dim), context)
        # THE KEY (bindings/ivf_held_door.mojo): the four fitted arrays as published, no host list vectors,
        # the index words and the image's key word (the old tuple's key: identity, address and shape of each
        # array, the words and the minting module).
        var keys = List[Int](capacity=15)
        ivf_held_pair(keys, centers_view, Int(py=classical_address(centers)))
        ivf_held_pair(keys, norms, Int(py=classical_address(norms)))
        ivf_held_pair(keys, offsets, Int(py=classical_address(offsets)))
        ivf_held_pair(keys, indices, Int(py=classical_address(indices)))
        _ = centers  # the key pair above reads centers' address: named after it
        keys.append(-1)
        keys.append(-1)
        keys.append(n)
        keys.append(dim)
        keys.append(n_lists)
        keys.append(Int(py=metric))
        keys.append(key_word)
        var owner = ivf_held_keep(plan, state, _knn_member_context(context),
                                  Python.tuple(centers_view, norms, offsets, indices, binding, base), keys)
        _ = py_call(fields.pop, PythonObject("list_data_"), PythonObject(None))
        py_setitem(fields, "centers_", centers_view)
        py_setitem(fields, "center_norms_", norms)
        py_setitem(fields, "list_offsets_", offsets)
        py_setitem(fields, "list_indices_", indices)
        py_setitem(fields, "n_features_in_", PythonObject(dim))
        py_setitem(fields, "n_rows_", PythonObject(n))
        py_setitem(fields, "n_lists_", n_lists_o)
        py_setitem(fields, "metric_code_", metric)
        py_setitem(fields, "_device_list_data", PythonObject(True))
        py_setitem(fields, "_resident", owner)
        # p3-neighbors-cluster (hazard class A): the handle's key holds
        # identity, address and shape only, so the fresh fitted Arrays are
        # read-only from here on (bindings/p3nc_fitted_freeze.mojo).
        _ = fitted_freeze(fields["centers_"], context)
        _ = fitted_freeze(fields["center_norms_"], context)
        _ = fitted_freeze(fields["list_offsets_"], context)
        _ = fitted_freeze(fields["list_indices_"], context)
        return model
    var data = _ann_empty(plan.data, "<f4", context)
    # The CPU column's build: x, centers_out, center_norms_out, offsets_out,
    # indices_out, list_data_out.
    _ = ivf_door_build(ops_key, IvfBuildRequest(
        x_snapshot.source.addr,
        IvfIndexSpans(Int(py=classical_address(centers)), Int(py=classical_address(norms)),
                      Int(py=classical_address(offsets)), Int(py=classical_address(indices)),
                      Int(py=classical_address(data))),
        words^, iters_word, seed_word))
    _ = x_snapshot  # retain the captured storage owners through native execution
    _ = x_pin
    _ = centers  # keep the Python object alive through the native call above
    _ = norms  # keep the Python object alive through the native call above
    _ = offsets  # keep the Python object alive through the native call above
    _ = indices  # keep the Python object alive through the native call above
    _ = data  # keep the Python object alive through the native call above
    py_setitem(fields, "centers_", _ann_view(centers, Python.tuple(n_lists, dim), context))
    py_setitem(fields, "center_norms_", norms)
    py_setitem(fields, "list_offsets_", offsets)
    py_setitem(fields, "list_indices_", indices)
    py_setitem(fields, "list_data_", _ann_view(data, Python.tuple(n, dim), context))
    # p3-neighbors-cluster: fitted index arrays are read-only from fit on (the
    # resident device copy is keyed by identity; bindings/p3nc_fitted_freeze.mojo).
    _ = fitted_freeze(fields["centers_"], context)
    _ = fitted_freeze(fields["center_norms_"], context)
    _ = fitted_freeze(fields["list_offsets_"], context)
    _ = fitted_freeze(fields["list_indices_"], context)
    _ = fitted_freeze(fields["list_data_"], context)
    py_setitem(fields, "n_features_in_", PythonObject(dim))
    py_setitem(fields, "n_rows_", PythonObject(n))
    py_setitem(fields, "n_lists_", n_lists_o)
    py_setitem(fields, "metric_code_", metric)
    return model


# ---------------------------------------------------------------- IVFPQIndex


def _pq_fit(model: PythonObject, args: PythonObject, context: PythonObject,
               x_snapshot: ArrayMetadata, x_pin: ArrayPin) raises -> PythonObject:
    """`IVFPQIndex.fit(X)`: the resident build when the image keeps one
    (`codes_` stays in its handle), else the build that writes the codes."""
    var b = native_loaded_module("builtins")
    var binding = args[0]
    var fields = _fields(model)
    # A refit replaces the fitted arrays: drop the search's stored-array
    # stamp (and the arrays it retains) now, not at the next search.
    ann_stored_drop(model)
    # `self._NAME`, the class's name in `_p`'s refusals (read off the class).
    var owner = String("IVFPQIndex")
    _ = py_call(fields.pop, PythonObject("_device_codes"), PythonObject(None))
    _ann_release(fields, binding)
    var x = x_pin.keep
    var n = x_snapshot.shape[0]
    var dim = x_snapshot.shape[1]
    var n_lists_o = _ann_param(fields, owner, "n_lists")
    var pq_dim_o = _ann_param(fields, owner, "pq_dim")
    var pq_bits_o = _ann_param(fields, owner, "pq_bits")
    var n_lists = Int(py=n_lists_o)
    var pq_dim = Int(py=pq_dim_o)
    var pq_bits = Int(py=pq_bits_o)
    var plan = pq_fit_plan(n, dim, n_lists, pq_dim, pq_bits)
    var pq_len = plan.pq_len
    var n_codes = plan.n_codes
    var centers = _ann_empty(plan.centers, "<f4", context)
    var offsets = _ann_empty(plan.offsets, "<i4", context)
    var indices = _ann_empty(plan.indices, "<i4", context)
    var codebooks = _ann_empty(plan.codebooks, "<f4", context)
    # RUN (x_ann/neighbors_ann_fit_run.mojo): the image's ANN operations
    # table under the key read here, once per fit. Before (lane dw-neighbors,
    # 2026-11-21): a by-name probe of `x_ann_ivf_pq_build_resident`, a by-name
    # read of `x_ann_ivf_pq_build`, a five- or six-address and an eight-word
    # Python list, a Python call and, in the export, thirteen or fourteen
    # boxed-word reads.
    var ops_key = ann_ops_key(binding)
    var ops = ann_ops_entry(ops_key)
    var iters = Int(py=_ann_param(fields, owner, "kmeans_n_iters"))
    var seed = Int(py=_ann_param(fields, owner, "random_state"))
    var pq_iters = Int(py=_ann_param(fields, owner, "pq_kmeans_n_iters"))
    # The resident build (a GPU image that keeps a resident fit; the CPU
    # column keeps no resident index and is not asked): x, centers, offsets,
    # list_indices, codebooks; the codes stay in the image's handle. The
    # build runs with the GIL released and the handle is registered with it
    # held (bindings/ann_fit_ops_native_door.mojo). An image without the
    # resident fit answers ANN_NO_HANDLE before any work.
    var resident = ANN_NO_HANDLE
    if ann_on_device(ops_key):
        resident = ann_door_pq_fit_resident(ops, AnnPqFitRequest(
            x_snapshot.source.addr, Int(py=classical_address(centers)), Int(py=classical_address(offsets)),
            Int(py=classical_address(indices)), Int(py=classical_address(codebooks)), 0,
            n, dim, n_lists, iters, seed, pq_dim, pq_bits, pq_iters))
    if resident != ANN_NO_HANDLE:
        var handle = PythonObject(resident)
        _ = x_snapshot  # retain the captured storage owners through native execution
        _ = x_pin
        _ = centers  # keep the Python object alive through the native call above
        _ = offsets  # keep the Python object alive through the native call above
        _ = indices  # keep the Python object alive through the native call above
        _ = codebooks  # keep the Python object alive through the native call above
        _ = py_call(fields.pop, PythonObject("codes_"), PythonObject(None))
        py_setitem(fields, "centers_", _ann_view(centers, Python.tuple(n_lists, dim), context))
        py_setitem(fields, "list_offsets_", offsets)
        py_setitem(fields, "list_indices_", indices)
        py_setitem(fields, "codebooks_", _ann_view(codebooks, Python.tuple(pq_dim, n_codes, pq_len), context))
        py_setitem(fields, "n_features_in_", PythonObject(dim))
        py_setitem(fields, "n_rows_", PythonObject(n))
        py_setitem(fields, "n_lists_", n_lists_o)
        py_setitem(fields, "pq_dim_", pq_dim_o)
        py_setitem(fields, "pq_bits_", pq_bits_o)
        py_setitem(fields, "pq_len_", PythonObject(pq_len))
        py_setitem(fields, "_device_codes", PythonObject(True))
        # `self._resident_key(native)` over `_SAVE_ARRAYS`
        var arrays = Python.tuple(_ann_key_entry(fields, "centers_"), _ann_key_entry(fields, "list_offsets_"),
                                  _ann_key_entry(fields, "list_indices_"), _ann_key_entry(fields, "codebooks_"),
                                  _ann_key_entry(fields, "codes_"))
        var key = Python.tuple(arrays, py_call(b.id, binding))
        py_setitem(fields, "_resident", Python.tuple(key, handle, binding))
        # p3-neighbors-cluster (hazard class A): read-only fitted Arrays.
        _ = fitted_freeze(fields["centers_"], context)
        _ = fitted_freeze(fields["list_offsets_"], context)
        _ = fitted_freeze(fields["list_indices_"], context)
        _ = fitted_freeze(fields["codebooks_"], context)
        return model
    var codes = _ann_empty(plan.codes, "<i4", context)
    # x, centers, offsets, list_indices, codebooks, codes.
    ann_door_pq_fit(ops, AnnPqFitRequest(
        x_snapshot.source.addr, Int(py=classical_address(centers)), Int(py=classical_address(offsets)),
        Int(py=classical_address(indices)), Int(py=classical_address(codebooks)), Int(py=classical_address(codes)),
        n, dim, n_lists, iters, seed, pq_dim, pq_bits, pq_iters))
    _ = x_snapshot  # retain the captured storage owners through native execution
    _ = x_pin
    _ = centers  # keep the Python object alive through the native call above
    _ = offsets  # keep the Python object alive through the native call above
    _ = indices  # keep the Python object alive through the native call above
    _ = codebooks  # keep the Python object alive through the native call above
    _ = codes  # keep the Python object alive through the native call above
    py_setitem(fields, "centers_", _ann_view(centers, Python.tuple(n_lists, dim), context))
    py_setitem(fields, "list_offsets_", offsets)
    py_setitem(fields, "list_indices_", indices)
    py_setitem(fields, "codebooks_", _ann_view(codebooks, Python.tuple(pq_dim, n_codes, pq_len), context))
    py_setitem(fields, "codes_", _ann_view(codes, Python.tuple(n, pq_dim), context))
    # p3-neighbors-cluster: fitted index arrays are read-only from fit on (the
    # resident device copy is keyed by identity; bindings/p3nc_fitted_freeze.mojo).
    _ = fitted_freeze(fields["centers_"], context)
    _ = fitted_freeze(fields["list_offsets_"], context)
    _ = fitted_freeze(fields["list_indices_"], context)
    _ = fitted_freeze(fields["codebooks_"], context)
    _ = fitted_freeze(fields["codes_"], context)
    py_setitem(fields, "n_features_in_", PythonObject(dim))
    py_setitem(fields, "n_rows_", PythonObject(n))
    py_setitem(fields, "n_lists_", n_lists_o)
    py_setitem(fields, "pq_dim_", pq_dim_o)
    py_setitem(fields, "pq_bits_", pq_bits_o)
    py_setitem(fields, "pq_len_", PythonObject(pq_len))
    return model


# ---------------------------------------------------------------- IVFSQIndex


def _sq_fit(model: PythonObject, args: PythonObject, context: PythonObject,
               x_snapshot: ArrayMetadata, x_pin: ArrayPin) raises -> PythonObject:
    """`IVFSQIndex.fit(X)`: the image's IVF-SQ build operation."""
    var binding = args[0]
    var fields = _fields(model)
    # A refit replaces the fitted arrays: drop the search's stored-array
    # stamp (and the arrays it retains) now, not at the next search.
    ann_stored_drop(model)
    var owner = String("IVFSQIndex")
    _ann_release(fields, binding)
    var x = x_pin.keep
    var n = x_snapshot.shape[0]
    var dim = x_snapshot.shape[1]
    var n_lists_o = _ann_param(fields, owner, "n_lists")
    var n_lists = Int(py=n_lists_o)
    ann_check_n_lists(owner, n, n_lists)
    var train_per_list = PythonObject(0)  # 0: the binding's default training rows
    if family_field(fields, "max_train_points_per_cluster") is not None:
        train_per_list = _ann_param(fields, owner, "max_train_points_per_cluster")
        sq_check_train_per_list(Int(py=train_per_list))
    var centers = _ann_empty(n_lists * dim, "<f4", context)
    var offsets = _ann_empty(n_lists + 1, "<i4", context)
    var indices = _ann_empty(n, "<i4", context)
    var vmin = _ann_empty(dim, "<f4", context)
    var delta = _ann_empty(dim, "<f4", context)
    var codes = _ann_empty(n * dim, "<i4", context)
    # RUN: one table call under the key read here, GIL released (before: the
    # export by name, a seven-address and a six-word Python list).
    # x, centers, offsets, list_indices, vmin, delta, codes;
    # n, dim, n_lists, kmeans_n_iters, seed, train_rows_per_list.
    var ops = ann_ops_entry(ann_ops_key(binding))
    var iters = Int(py=_ann_param(fields, owner, "kmeans_n_iters"))
    var seed = Int(py=_ann_param(fields, owner, "random_state"))
    ann_door_sq_fit(ops, AnnSqFitRequest(
        x_snapshot.source.addr, Int(py=classical_address(centers)), Int(py=classical_address(offsets)),
        Int(py=classical_address(indices)), Int(py=classical_address(vmin)), Int(py=classical_address(delta)),
        Int(py=classical_address(codes)), n, dim, n_lists, iters, seed, Int(py=train_per_list)))
    _ = x_snapshot  # retain the captured storage owners through native execution
    _ = x_pin
    _ = centers  # keep the Python object alive through the native call above
    _ = offsets  # keep the Python object alive through the native call above
    _ = indices  # keep the Python object alive through the native call above
    _ = vmin  # keep the Python object alive through the native call above
    _ = delta  # keep the Python object alive through the native call above
    _ = codes  # keep the Python object alive through the native call above
    py_setitem(fields, "centers_", _ann_view(centers, Python.tuple(n_lists, dim), context))
    py_setitem(fields, "list_offsets_", offsets)
    py_setitem(fields, "list_indices_", indices)
    py_setitem(fields, "sq_vmin_", vmin)
    py_setitem(fields, "sq_delta_", delta)
    py_setitem(fields, "codes_", _ann_view(codes, Python.tuple(n, dim), context))
    # p3-neighbors-cluster: fitted index arrays are read-only from fit on (the
    # resident device copy is keyed by identity; bindings/p3nc_fitted_freeze.mojo).
    _ = fitted_freeze(fields["centers_"], context)
    _ = fitted_freeze(fields["list_offsets_"], context)
    _ = fitted_freeze(fields["list_indices_"], context)
    _ = fitted_freeze(fields["sq_vmin_"], context)
    _ = fitted_freeze(fields["sq_delta_"], context)
    _ = fitted_freeze(fields["codes_"], context)
    py_setitem(fields, "n_features_in_", PythonObject(dim))
    py_setitem(fields, "n_rows_", PythonObject(n))
    py_setitem(fields, "n_lists_", n_lists_o)
    return model


# ---------------------------------------------------------------- IVFRaBitQIndex


def _rabitq_fit(model: PythonObject, args: PythonObject, context: PythonObject,
               x_snapshot: ArrayMetadata, x_pin: ArrayPin) raises -> PythonObject:
    """`IVFRaBitQIndex.fit(X)`: the image's IVF-RaBitQ build operation."""
    var binding = args[0]
    var fields = _fields(model)
    # A refit replaces the fitted arrays: drop the search's stored-array
    # stamp (and the arrays it retains) now, not at the next search.
    ann_stored_drop(model)
    var owner = String("IVFRaBitQIndex")
    _ann_release(fields, binding)
    var x = x_pin.keep
    var n = x_snapshot.shape[0]
    var dim = x_snapshot.shape[1]
    var n_lists_o = _ann_param(fields, owner, "n_lists")
    var n_lists = Int(py=n_lists_o)
    ann_check_n_lists(owner, n, n_lists)
    var words = rabitq_code_words(dim)
    var centers = _ann_empty(n_lists * dim, "<f4", context)
    var offsets = _ann_empty(n_lists + 1, "<i4", context)
    var indices = _ann_empty(n, "<i4", context)
    var codes = _ann_empty(n * words, "<i4", context)
    var norms = _ann_empty(n, "<f4", context)
    var ips = _ann_empty(n, "<f4", context)
    # RUN: one table call under the key read here, GIL released (before: the
    # export by name, a seven-address and a five-word Python list).
    # x, centers, offsets, list_indices, codes, norms, ips; n, dim, n_lists, kmeans_n_iters, seed.
    var ops = ann_ops_entry(ann_ops_key(binding))
    var iters = Int(py=_ann_param(fields, owner, "kmeans_n_iters"))
    var seed = Int(py=_ann_param(fields, owner, "random_state"))
    ann_door_rabitq_fit(ops, AnnRabitqFitRequest(
        x_snapshot.source.addr, Int(py=classical_address(centers)), Int(py=classical_address(offsets)),
        Int(py=classical_address(indices)), Int(py=classical_address(codes)), Int(py=classical_address(norms)),
        Int(py=classical_address(ips)), n, dim, n_lists, iters, seed))
    _ = x_snapshot  # retain the captured storage owners through native execution
    _ = x_pin
    _ = centers  # keep the Python object alive through the native call above
    _ = offsets  # keep the Python object alive through the native call above
    _ = indices  # keep the Python object alive through the native call above
    _ = codes  # keep the Python object alive through the native call above
    _ = norms  # keep the Python object alive through the native call above
    _ = ips  # keep the Python object alive through the native call above
    py_setitem(fields, "centers_", _ann_view(centers, Python.tuple(n_lists, dim), context))
    py_setitem(fields, "list_offsets_", offsets)
    py_setitem(fields, "list_indices_", indices)
    py_setitem(fields, "codes_", _ann_view(codes, Python.tuple(n, words), context))
    py_setitem(fields, "norms_", norms)
    py_setitem(fields, "ip_factors_", ips)
    # p3-neighbors-cluster: fitted index arrays are read-only from fit on (the
    # resident device copy is keyed by identity; bindings/p3nc_fitted_freeze.mojo).
    _ = fitted_freeze(fields["centers_"], context)
    _ = fitted_freeze(fields["list_offsets_"], context)
    _ = fitted_freeze(fields["list_indices_"], context)
    _ = fitted_freeze(fields["codes_"], context)
    _ = fitted_freeze(fields["norms_"], context)
    _ = fitted_freeze(fields["ip_factors_"], context)
    py_setitem(fields, "n_features_in_", PythonObject(dim))
    py_setitem(fields, "n_rows_", PythonObject(n))
    py_setitem(fields, "n_lists_", n_lists_o)
    py_setitem(fields, "seed_", _ann_param(fields, owner, "random_state"))
    return model


# ---------------------------------------------------------------- CagraIndex


def _cagra_fit(model: PythonObject, args: PythonObject, context: PythonObject,
               x_snapshot: ArrayMetadata, x_pin: ArrayPin) raises -> PythonObject:
    """`CagraIndex.fit(X)`: the image's CAGRA build operation; the index keeps X."""
    var binding = args[0]
    var fields = _fields(model)
    # A refit replaces the fitted arrays: drop the search's stored-array
    # stamp (and the arrays it retains) now, not at the next search.
    ann_stored_drop(model)
    var owner = String("CagraIndex")
    _ann_release(fields, binding)
    var x = x_pin.keep
    var n = x_snapshot.shape[0]
    var d = x_snapshot.shape[1]
    # `min(self._p("intermediate_graph_degree"), n - 1)`, then
    # `min(self._p("graph_degree"), kdeg)`
    var intermediate = Int(py=_ann_param(fields, owner, "intermediate_graph_degree"))
    var degrees = cagra_degrees(n, intermediate, Int(py=_ann_param(fields, owner, "graph_degree")))
    var kdeg = degrees[0]
    var deg = degrees[1]
    var graph = _ann_empty(n * deg, "<i4", context)
    # RUN: one table call under the key read here, GIL released (before: the
    # export by name, a two-address and a four-word Python list).
    # x, graph_out; n, d, intermediate_graph_degree, graph_degree
    ann_door_cagra_fit(ann_ops_entry(ann_ops_key(binding)), AnnCagraFitRequest(
        x_snapshot.source.addr, Int(py=classical_address(graph)), n, d, kdeg, deg))
    _ = x_snapshot  # retain the captured storage owners through native execution
    _ = x_pin
    _ = graph  # keep the Python object alive through the native call above
    # p3-neighbors-cluster (caller-aliased inputs): the index keeps X, and the
    # resident device copy is keyed by the kept array's identity. Unless the
    # conversion already made an owned copy, fit keeps an owned snapshot, never
    # the caller's own buffer, and it is read-only from here on.
    var dataset: PythonObject
    if x_snapshot.copied and x_snapshot.is_array:
        dataset = x_pin.keep
    else:
        var flat = _ann_empty(n * d, "<f4", context)
        cagra_copy_dataset(Int(py=classical_address(flat)), x_snapshot.source.addr, n * d)
        _ = x_snapshot  # the source storage stays alive through the copy above
        _ = x_pin
        dataset = _ann_view(flat, Python.tuple(n, d), context)
    py_setitem(fields, "dataset_", dataset)
    py_setitem(fields, "graph_", _ann_view(graph, Python.tuple(n, deg), context))
    _ = fitted_freeze(dataset, context)
    _ = fitted_freeze(fields["graph_"], context)
    py_setitem(fields, "n_features_in_", PythonObject(d))
    py_setitem(fields, "n_rows_", PythonObject(n))
    py_setitem(fields, "graph_degree_", PythonObject(deg))
    return model


# ---------------------------------------------------------------- refine


def _ann_bool_sequence(value: PythonObject, b: PythonObject) raises -> Bool:
    # `b`: the builtins module `_refine` admitted for this public call.
    var cls = py_type(value)
    if cls is b.bool:
        return True
    if cls is not b.list and cls is not b.tuple:
        return False
    for i in range(len(value)):  # driver-loop: exact native sequence boolean admission
        if not _ann_bool_sequence(value[i], b):
            return False
    return True


def _refine(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`refine(dataset, queries, candidates, k, numeric_mode, metric)`:
    args are (binding, dataset, queries, candidates, k, metric, numeric_mode,
    device)."""
    var b = native_loaded_module("builtins")
    # args[7] is the call's `device` (lane vdf-misc), admitted first in the
    # shared words. refine has a device image (`_mojolearn_x_ann` of the GPU
    # set) and its CPU identical image connected beside it at import
    # (python/mojolearn/_expansion_ann.py `connect_bindings`). None is one
    # identity compare and keeps the binding selection below unchanged.
    var device = function_device_default()
    if args[0] is None and args[7] is not None:
        device = function_device_admit(args[7], "refine", True, True, context, b)
    classical_connect_numpy(context)
    var metric = args[5]
    if py_type(metric) is not b.str:
        raise Error("TypeError: mojolearn refine: metric must be an exact native string")
    var metric_name = String(metric)
    if not refine_metric_known(metric_name):
        raise refine_metric_refusal(family_repr(metric))  # the repr is built only on refusal
    var root = refine_metric_root(metric_name)
    # Lane a8b-device-x-neighbors-rest: a NaN or an infinity in the dataset or
    # the queries is refused (they were not tested before): a cast by its own
    # verdict, borrowed float32 words by the entry's one status word (behind
    # their uploads on the GPU, one parallel scan on the CPU column).
    var x_pin = ArrayPin()
    var q_pin = ArrayPin()
    var c_pin = ArrayPin()
    var x = admit_family_meta(args[1], 2, "dataset", context, x_pin, False, True,
                              refusal=admitted_finite_wording("refine", "dataset"), defer_finite=True)
    var q = admit_family_meta(args[2], 2, "queries", context, q_pin, False, True,
                              refusal=admitted_finite_wording("refine", "queries"), defer_finite=True)
    var status = List[Int32](length=1, fill=Int32(0))
    var n = x.shape[0]
    var d = x.shape[1]
    var m = q.shape[0]
    refine_check_features(q.shape[1], d)
    # Native admission precedes candidate rank/dtype reads; never invoke
    # NumPy.asarray or an arbitrary candidate object's array protocols.
    var candidate = classical_view(args[3], context, "candidates")
    var shape = array_shape_once(candidate, context)
    var k0 = refine_candidates_k0(shape, m)
    var c = array_metadata_once(candidate, shape^, "candidates", context, c_pin, True)
    refine_check_candidate_kind(c.source.kind == CAST_KIND_SIGNED or c.source.kind == CAST_KIND_UNSIGNED, m)
    # Without NumPy the native sequence owner represents a bool sequence as
    # int8. Retain asarray's boolean refusal while accepting real int8 buffers.
    if (py_type(args[3]) is b.list or py_type(args[3]) is b.tuple) and _ann_bool_sequence(args[3], b):
        raise Error(refine_candidates_refusal(m))
    var k_o = _ann_int("refine", "k", args[4])
    var k = Int(py=k_o)
    var native = estimator_binding_device(device, args[6], "_mojolearn_x_ann", context) if args[0] is None else args[0]
    # The kernel skips every id outside [0, n) (refine_core.refine_cell); an
    # id beyond int32 is refused in RUN, then the ids are narrowed to int32
    # into the one buffer the entry uploads. Candidates that already are
    # C-order native int32 words are read in place (lane vdf-misc2,
    # 2026-11-24: they were copied word for word per call; the same words
    # reach the kernel). `c_pin` holds them through the call.
    var in_place = (c.source.kind == CAST_KIND_SIGNED and c.source.itemsize == 4 and c.native_byte_order
                    and (k0 <= 1 or c.source.s1 == 4) and (m <= 1 or c.source.s0 == 4 * k0))
    var c32 = PythonObject(None)
    var c_address = c.source.addr
    if not in_place:
        c32 = _ann_empty(m * k0, "<i4", context)
        c_address = Int(py=classical_address(c32))
        refine_narrow_ids(c.source.addr, c.source.s0, c.source.s1, m, k0, c.source.itemsize,
                          c.source.kind == CAST_KIND_SIGNED, not c.native_byte_order, c_address)
    _ = c
    _ = c32
    var dist = _ann_empty(m * k, "<f4", context)
    var idx = _ann_empty(m * k, "<i4", context)
    # The request words (lane typed-core-L8 wave 5: native words, no Python list):
    # n, d, m, k0, k, root (the binding takes the euclidean roots)[, status[, scope block]].
    var words: List[Int] = [n, d, m, k0, k, 1 if root else 0]
    # Lane gd-resident-2: inside `resident()` the GPU image reads the
    # caller's dataset, queries and int32 candidates from its own store in
    # place (found, or put once per scope); a cast copy is never kept.
    # Outside a scope: one atomic load, nothing appended.
    var block = ScopeBlock()
    var scope = FunctionScope(context)
    if scope.active():
        if not x.copied:
            block.keep(0, scope, args[1], args[1], n * d)
        if not q.copied:
            block.keep(1, scope, args[2], args[2], m * d)
        if in_place:
            block.keep(2, scope, args[3], args[3], m * k0)
    if not (x.copied and q.copied):
        words.append(Int(status.unsafe_ptr()))
    elif block.address() != 0:
        words.append(0)  # no status word: the slot before the block
    if block.address() != 0:
        words.append(block.address())
    # dataset, queries, candidates, out_d, out_i
    var addresses: List[Int] = [x.source.addr, q.source.addr, c_address, Int(py=classical_address(dist)),
                                Int(py=classical_address(idx))]
    # RUN (lane typed-core-L8 wave 5): ONE call of the image's ANN operations table (ANN_OP_REFINE, the body
    # the `x_ann_refine` export ran: x_ann/ops_entry_device.mojo / ops_entry_host.mojo `ann_refine_*_run`) under
    # the key the image published, GIL released (before: the export by name, a five-address and a six-to-eight
    # word Python list, boxed per call). A GPU image built with no vendor: its unkeyed entry (wave 5b).
    var ops = _ann_function_ops(native)
    try:
        try:
            with GILReleased(Python()):
                _ = ann_function_call(ops, ANN_OP_REFINE, addresses, words)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = x_pin
            _ = q_pin
            _ = c32
            _ = c_pin
            _ = idx
            _ = dist
            raise released_error^
    finally:
        block.settle()  # drop a pin the image's scope cache did not keep
    _ = x  # keep the Python object alive through the native call above
    _ = x_pin
    _ = q  # keep the Python object alive through the native call above
    _ = q_pin
    _ = c32  # keep the Python object alive through the native call above
    _ = c_pin  # the in-place candidates stay pinned through the native call above
    _ = dist  # keep the Python object alive through the native call above
    _ = idx  # keep the Python object alive through the native call above
    # The dataset's and queries' finite status word (one refusal for either).
    refine_check_status(Int(status[0]))
    _ = status^
    return parallel_public_result(Python.tuple(_ann_view(dist, Python.tuple(m, k), context),
                                  _ann_view(idx, Python.tuple(m, k), context)),
                                  "refine", PythonObject(None), context)


# ---------------------------------------------------------------- knn_graph


def _knn_graph_opt_int(owner: String, name: String, value: PythonObject) raises -> Int:
    """None -> -1 (the plan's auto / None), else an exact int (not a bool)."""
    if value is None:
        return -1
    return Int(py=_ann_int(owner, name, value))


def _knn_graph(args: PythonObject, b: PythonObject, context: PythonObject) raises -> PythonObject:
    """`knn_graph(X, n_neighbors, method, n_lists, n_probes, random_state,
    metric, numeric_mode, device)` (lane sc-ann-1): args are (binding, X,
    n_neighbors, method, n_lists, n_probes, random_state, metric,
    numeric_mode, device). UNPACK (admission and the parameter words), one
    binding call (the plan and the build are Mojo: x_ann/knn_graph_plan.mojo,
    x_ann/knn_graph_device.mojo, x_ann/host/knn_graph_host.mojo), PACK (the
    two n x k arrays)."""
    var device = function_device_default()
    if args[0] is None and args[9] is not None:
        device = function_device_admit(args[9], "knn_graph", True, True, context, b)
    classical_connect_numpy(context)
    var method = args[3]
    if py_type(method) is not b.str:
        raise Error("TypeError: mojolearn knn_graph: method must be a string")
    var method_name = String(method)
    var method_code = -1
    if method_name == "exact":
        method_code = 0
    elif method_name == "ivf":
        method_code = 1
    else:
        raise Error("ValueError: mojolearn knn_graph: method must be 'exact' or 'ivf', got "
                    + String(family_repr(method)))
    var metric = args[7]
    if py_type(metric) is not b.str:
        raise Error("TypeError: mojolearn knn_graph: metric must be a string")
    var metric_name = String(metric)
    if metric_name != "sqeuclidean" and metric_name != "euclidean":
        raise Error("ValueError: mojolearn knn_graph: metric must be 'sqeuclidean' or 'euclidean', got "
                    + String(family_repr(metric)))
    var root = metric_name == "euclidean"
    var x_pin = ArrayPin()
    # A SciPy sparse X is densified natively first (admit_family_input `dense`), as Scanpy's pp.neighbors
    # and scikit-learn take a sparse X (lane smoke3-adapters: the AnnData front-end's sparse X was refused).
    var x = admit_family_meta(args[1], 2, "X", context, x_pin, True, True,
                              refusal=admitted_finite_wording("knn_graph", "X"))
    var n = x.shape[0]
    var d = x.shape[1]
    var k = Int(py=_ann_int("knn_graph", "n_neighbors", args[2]))
    var n_lists = _knn_graph_opt_int("knn_graph", "n_lists", args[4])
    var n_probes = _knn_graph_opt_int("knn_graph", "n_probes", args[5])
    var random_state = _knn_graph_opt_int("knn_graph", "random_state", args[6])
    if args[6] is not None and random_state < 0:
        raise Error("ValueError: mojolearn knn_graph: random_state must be None or >= 0")
    # the shape refusals before any allocation (the binding plans again, typed)
    knn_graph_check(n, d, k, method_code, n_lists, n_probes)
    var native = estimator_binding_device(device, args[8], "_mojolearn_x_ann", context) if args[0] is None else args[0]
    var dist = _ann_empty(n * k, "<f4", context)
    var idx = _ann_empty(n * k, "<i4", context)
    # x, out_d, out_i; n, d, k, method, n_lists, n_probes, random_state, root
    var addresses: List[Int] = [x.source.addr, Int(py=classical_address(dist)), Int(py=classical_address(idx))]
    var words: List[Int] = [n, d, k, method_code, n_lists, n_probes, random_state, 1 if root else 0]
    # RUN (lane typed-core-L8 wave 5): ONE call of the image's ANN operations table (ANN_OP_KNN_GRAPH, the body
    # the `x_ann_knn_graph` export ran: x_ann/ops_entry_device.mojo / ops_entry_host.mojo
    # `ann_knn_graph_*_run`) under the key the image published, GIL released (before: the export by name, a
    # three-address and an eight-word Python list, boxed per call). A GPU image built with no vendor: its unkeyed
    # entry (wave 5b).
    var ops = _ann_function_ops(native)
    try:
        with GILReleased(Python()):
            _ = ann_function_call(ops, ANN_OP_KNN_GRAPH, addresses, words)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x_pin
        _ = idx
        _ = dist
        raise released_error^
    _ = x  # keep the Python object alive through the native call above
    _ = x_pin
    _ = dist  # keep the Python object alive through the native call above
    _ = idx  # keep the Python object alive through the native call above
    return parallel_public_result(Python.tuple(_ann_view(dist, Python.tuple(n, k), context),
                                  _ann_view(idx, Python.tuple(n, k), context)),
                                  "knn_graph", PythonObject(None), context)


# ---------------------------------------------------------------- neighbors_graph


struct _GraphKeys(Defaultable, Movable):
    # One immutable interface name: no model, state or user data.
    var ready: Bool
    var k_umap_native_key: PythonObject

    def __init__(out self):
        self.ready = False
        self.k_umap_native_key = PythonObject(None)


comptime _GRAPH_KEYS = SharedSlot[_GraphKeys, "MojolearnNeighborsGraphKeysV1"]


def _umap_native_key_name() raises -> PythonObject:
    """The interned str "umap_native_key": one slot fetch and one flag test per call (lane sc-kernels-fix-1;
    before, `neighbors_graph` built the key string on every call). `ready` is set last, so a fill that raised is
    run again whole by the next call."""
    var keys = _GRAPH_KEYS.get_or_create_ptr()
    if not keys[].ready:
        keys[].k_umap_native_key = py_key("umap_native_key")
        keys[].ready = True
    return keys[].k_umap_native_key


def _ng_float(name: String, value: PythonObject, b: PythonObject) raises -> Float64:
    """An exact int or float (not a bool), finite."""
    var cls = py_type(value)
    if cls is not b.int and cls is not b.float:
        raise Error("TypeError: mojolearn neighbors_graph: " + name + " must be a float, got " + family_type_name(value))
    var v = Float64(py=py_call(b.float, value))
    if not (v - v == 0.0):
        raise Error("ValueError: mojolearn neighbors_graph: " + name + " must be finite")
    return v


def _neighbors_graph(args: PythonObject, b: PythonObject, context: PythonObject) raises -> PythonObject:
    """`neighbors_graph(X, n_neighbors, method, n_lists, n_probes,
    random_state, set_op_mix_ratio, local_connectivity, numeric_mode,
    device)` (lane sc-ann-1-umap): args are (binding, X, n_neighbors, method,
    n_lists, n_probes, random_state, set_op_mix_ratio, local_connectivity,
    numeric_mode, device). UNPACK (admission and the words), one call of the
    UMAP operations table of the metrics image (UMAP_OP_GRAPH: UMAP's own
    k-NN and fuzzy-set body, umap/sparse_estimator.mojo
    `umap_neighbors_graph_device` and its CPU column), PACK (the two CSR
    tuples)."""
    var device = function_device_default()
    if args[0] is None and args[10] is not None:
        device = function_device_admit(args[10], "neighbors_graph", True, True, context, b)
    classical_connect_numpy(context)
    var method = args[3]
    if py_type(method) is not b.str:
        raise Error("TypeError: mojolearn neighbors_graph: method must be a string")
    var method_name = String(method)
    var method_code = -1
    if method_name == "exact":
        method_code = 0
    elif method_name == "ivf":
        method_code = 1
    else:
        raise Error("ValueError: mojolearn neighbors_graph: method must be 'exact' or 'ivf', got "
                    + String(family_repr(method)))
    var x_pin = ArrayPin()
    # A SciPy sparse X is densified natively first (admit_family_input `dense`), as Scanpy's pp.neighbors
    # and scikit-learn take a sparse X (lane smoke3-adapters: the AnnData front-end's sparse X was refused).
    var x = admit_family_meta(args[1], 2, "X", context, x_pin, True, True,
                              refusal=admitted_finite_wording("neighbors_graph", "X"))
    var n = x.shape[0]
    var d = x.shape[1]
    var k = Int(py=_ann_int("neighbors_graph", "n_neighbors", args[2]))
    var n_lists = _knn_graph_opt_int("neighbors_graph", "n_lists", args[4])
    var n_probes = _knn_graph_opt_int("neighbors_graph", "n_probes", args[5])
    var random_state = _knn_graph_opt_int("neighbors_graph", "random_state", args[6])
    var mix = _ng_float("set_op_mix_ratio", args[7], b)
    var connectivity = _ng_float("local_connectivity", args[8], b)
    # the shape refusals before any allocation (the entry checks them again, typed)
    if n < 2 or d < 1:
        raise Error("ValueError: mojolearn neighbors_graph: X needs at least 2 rows and 1 feature")
    if k < 2 or k > n:
        raise Error("ValueError: mojolearn neighbors_graph: n_neighbors must be in [2, n_samples], got " + String(k))
    if args[4] is not None and (n_lists < 1 or n_lists > n):
        raise Error("ValueError: mojolearn neighbors_graph: n_lists must be None or in [1, n_samples], got "
                    + String(n_lists))
    if args[5] is not None and n_probes < 1:
        raise Error("ValueError: mojolearn neighbors_graph: n_probes must be None or >= 1, got " + String(n_probes))
    if args[4] is not None and args[5] is not None and n_probes > n_lists:
        raise Error("ValueError: mojolearn neighbors_graph: n_probes must not exceed n_lists")
    if args[6] is not None and random_state < 0:
        raise Error("ValueError: mojolearn neighbors_graph: random_state must be None or >= 0")
    if not (mix >= 0.0 and mix <= 1.0):
        raise Error("ValueError: mojolearn neighbors_graph: set_op_mix_ratio must be in [0, 1]")
    if connectivity < 0.0:
        raise Error("ValueError: mojolearn neighbors_graph: local_connectivity must be >= 0")
    if n * k >= 2147483647:
        raise Error("ValueError: mojolearn neighbors_graph: n_samples * n_neighbors must be below 2^31")
    var native = estimator_binding_device(device, args[9], "_mojolearn_umap", context) if args[0] is None else args[0]  # the UMAP image (lane binding-split-3 moved the table out of the metrics image)
    # The image's UMAP table key, published as its module attribute (core/neighbors_entry_table_umap.mojo).
    var key_word = py_get(py_fields(native), _umap_native_key_name())
    if key_word is None or py_type(key_word) is not b.tuple or len(key_word) != 2:
        raise Error("ImportError: mojolearn: the UMAP binding publishes no native UMAP table; rebuild it")
    var entry = umap_ops_entry(NeighborsEntryKey(Int(py=key_word[0]), Int(py=key_word[1])))
    var kept = n * (k - 1)
    var dist_ptr = _ann_empty(n + 1, "<i8", context)
    var dist_idx = _ann_empty(kept, "<i4", context)
    var dist_val = _ann_empty(kept, "<f4", context)
    var cap = umap_graph_capacity(n, k, 0, k)
    var stores = umap_graph_stores(n, cap)
    var x_address = x.source.addr
    var a_dp = Int(py=classical_address(dist_ptr))
    var a_di = Int(py=classical_address(dist_idx))
    var a_dv = Int(py=classical_address(dist_val))
    var a_cp = umap_store_address(stores[0])
    var a_ci = umap_store_address(stores[1])
    var a_cv = umap_store_address(stores[2])
    var edges = 0
    try:
        with GILReleased(Python()):
            edges = umap_neighbors_graph_call(entry, x_address, a_dp, a_di, a_dv, a_cp, a_ci, a_cv, n, d, k,
                                              method_code, n_lists, n_probes, random_state, mix, connectivity)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = stores
        _ = x_pin
        _ = dist_val
        _ = dist_idx
        _ = dist_ptr
        raise released_error^
    _ = x  # keep the admitted X alive through the native call above
    _ = x_pin
    _ = edges
    var connectivities = umap_graph_pack(stores, n, cap, b, context)
    var distances = Python.tuple(dist_ptr, dist_idx, dist_val)
    return parallel_public_result(Python.tuple(distances, connectivities), "neighbors_graph", PythonObject(None),
                                  context)


def neighbors_ann_operation(model: PythonObject, operation: String, var args: PythonObject,
                            context: PythonObject) raises -> PythonObject:
    # NumPy's connected types first, so an ndarray input is read as one
    # buffer whichever door ran first in the process.
    classical_connect_numpy(context)
    if operation == "family_xn_ann_getstate":
        var fields = _fields(model)
        if py_contains(fields, "_device_codes"):
            _ = ann_pq_materialize(model, context)
        var state = py_call(builtin_types()[].t_dict, fields)
        _ = py_call(state.pop, "_resident", PythonObject(None))
        _ = py_call(state.pop, "_device_codes", PythonObject(None))
        return state
    if model is not None:
        classical_check_layout(model, context)
        var name = String("_mojolearn_ivf") if operation == "family_xn_ann_ivf_fit" else String("_mojolearn_x_ann")
        args = estimator_arguments(model, name, args, context)
    if operation == "family_xn_ann_refine":
        return _refine(args, context)
    if operation == "family_xn_ann_pq_search":
        return neighbors_ann_search(model, 0, args, context)
    if operation == "family_xn_ann_sq_search":
        return neighbors_ann_search(model, 1, args, context)
    if operation == "family_xn_ann_rabitq_search":
        return neighbors_ann_search(model, 2, args, context)
    if operation == "family_xn_ann_cagra_search":
        return neighbors_ann_search(model, 3, args, context)
    if not operation.endswith("_fit"):
        # The graph operations (lane sc-ann-1) are tested HERE, after every
        # operation this door had (lane sc-hotpath-fix-1: their two string
        # compares ran before each pq / sq / rabitq / cagra search dispatch
        # and each fit). A search or a fit never reaches them.
        if operation == "family_xn_ann_knn_graph" or operation == "family_xn_ann_neighbors_graph":
            # The one builtins admission of a graph call, passed to its helpers
            # (tools/check_admitted_call.py). Other operations do not pay for it.
            var graph_b = native_loaded_module("builtins")
            if operation == "family_xn_ann_knn_graph":
                return _knn_graph(args, graph_b, context)
            return _neighbors_graph(args, graph_b, context)
        raise Error("RuntimeError: unknown neighbors operation " + operation)
    # The fit envelope owns the former _mode fitted/input/output decorators.
    # The original input descriptor and storage owners survive the whole fit;
    # algorithm owners consume that descriptor instead of reading X again.
    var fields = _fields(model)
    var name = classical_estimator_name(model)
    classical_refuse_sparse(args[1], name)
    var snapshot_pin = ArrayPin()
    var snapshot = admit_family_meta(args[1], 2, "X", context, snapshot_pin)
    var rows = snapshot.shape[0]
    var columns = snapshot.shape[1]
    if len(args) > 2:
        _ = _target(args[2], rows, name, False, False, False, context)
    var depth = estimator_fit_begin(fields)
    var call = NeighborPublicCall(args, fields, args[1], "fit", True, estimator_outside(), depth, rows, columns)
    var result = PythonObject(None)
    try:
        if operation == "family_xn_ann_ivf_fit":
            result = _ivf_fit(model, args, context, snapshot, snapshot_pin)
        elif operation == "family_xn_ann_pq_fit":
            result = _pq_fit(model, args, context, snapshot, snapshot_pin)
        elif operation == "family_xn_ann_sq_fit":
            result = _sq_fit(model, args, context, snapshot, snapshot_pin)
        elif operation == "family_xn_ann_rabitq_fit":
            result = _rabitq_fit(model, args, context, snapshot, snapshot_pin)
        elif operation == "family_xn_ann_cagra_fit":
            result = _cagra_fit(model, args, context, snapshot, snapshot_pin)
        else:
            raise Error("RuntimeError: unknown neighbors operation " + operation)
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    _ = snapshot
    _ = snapshot_pin
    return neighbors_public_finish(model, operation, result, call, context)
