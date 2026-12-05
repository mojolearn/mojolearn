# SPDX-License-Identifier: Apache-2.0
# One native call per public method (lane native-neighbors-20261024):
# NearestNeighbors.fit and the k-NN classifier/regressor `fit`, `predict`,
# `predict_proba` and `score` (python/mojolearn/neighbors.py). Each
# `family_xn_knn_*` operation validates, prepares, runs the family's compiled
# kernels and returns, with the former Python methods' refusals (wording,
# class and order), operations and order, so the bits do not move:
#
#   _check_refusals      `NearestNeighbors._check_refusals` and the k-NN
#                        classes' weight resolution (`_resolve_metric`,
#                        `_resolve_rbc_metric`, `_resolve_weights`,
#                        `_refuse_inert_p`)
#   fit                  the float32 index (`as_f32_dense_c`), the
#                        jensenshannon input check (`Array.min`, the core
#                        helper `reduce_stat`), the label columns (int32 for
#                        the classifier, float32 for the regressor; several
#                        outputs transposed by the x_neighbors binding's
#                        `xn_p2m_transpose[_i]`) and the classes (the native
#                        encoder `prepare_targets`)
#   predict              the member state's door route (THE MEMBER below; lane
#                        L4c, wave 6: the resident index, the entry call and
#                        its refusals are core/neighbors_member.mojo's), the
#                        class-set check (POLICY 7) and the label decoding
#   score                `ClassifierScoreMixin.score` (the accuracy owner) and
#                        `RegressorScoreMixin.score` (the metrics owner's R^2)
#                        over that predict
#
# UNPACK / RUN / PACK (lane dw-neighbors, 2026-11-21; lane L4c, wave 6). RUN of
# a k-NN classifier / regressor query is its member state's door route
# (core/neighbors_member.mojo, through neighbors/neighbors_knn_run.mojo
# `knn_classify_run` / `knn_regress_run`); `kneighbors` keeps its typed request
# here (`knn_query_unpack`, searching the member state's resident index for
# these two classes) and `knn_query_refuse`. The resolved distance triple is
# `KnnDistWords` (no list per query). A fit is admission and publication;
# its numeric steps are the typed metric input check and, for several
# outputs, `knn_transpose_targets_run` (the x_neighbors driver). The label
# steps (encode, cast, range) are the label family's doors.
#
# Public methods pass None in the binding slot. The operation owner resolves
# the import-connected provider after entry: `_mojolearn` for prediction and
# x_neighbors for fit. Explicit bindings remain supported for native drivers.
from providers.python.estimator_binding_pyapi_door import estimator_arguments, estimator_binding
from providers.python.neighbors_public_lifecycle_pyapi_door import neighbors_public_begin, neighbors_public_end, neighbors_public_finish, neighbors_public_refusal
from core.hotpath_impl import HpStat
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import PyObjectPtr, GILReleased
from core.neighbors_entry_table import (
    NeighborsEntryKey, NbFold, neighbors_ops_entry, nb_index_prepare_call, nb_index_release_call,
    nb_fold_ready_call,
)
from bindings.admitted_family_door import admit_family, admit_family_meta, admit_family_owned
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.py_cpython_table import cpython_table
from bindings.native_loaded_module_door import native_loaded_module
from bindings.mode_metadata_native_door import _fields
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_fields, py_setitem
from bindings.native_buffer_owner_pack import native_buffer_view
from bindings.optimizer_public_words_unpack import stash_python_error
from bindings.classical_arrays_door import classical_address
from bindings.classical_attributes_door import classical_connect_numpy, classical_check_layout
from bindings.classical_pandas_door import classical_admit_value
from bindings.host_sparse_native_door import host_sparse_format
from bindings.host_inference_scalars_door import host_inference_scalar
from providers.python.array_metadata_pyapi_door import ArrayMetadata, ArrayPin
from providers.python.x_neighbors_descriptor_pyapi_door import xn_admit_arguments
from bindings.lof_provider_unpack import LofConnection
from bindings.family_common_unpack import (
    family_repr,
    family_str,
    family_is_str,
    family_isinstance,
)
from bindings.family_common_pack import (
    family_call,
    family_array,
    family_field,
)
from bindings.classical_labels_door import (
    labels_cast, labels_reduce_stat, labels_prepare_targets,
    classical_encode_labels, labels_shape_of, labels_reshape, classical_decode_labels, classical_accuracy,
    classical_encode_words, labels_decode_i32_codes,
)
from bindings.label_admission_native_pack import classifier_label_list
from bindings.admitted_input_unpack import admit_c_view, admitted_dtype, admitted_finite_refuse
from bindings.admitted_finite_wording import admitted_finite_wording
from bindings.device_rows_door import door_is_device_rows, door_rows_refuse
from bindings.device_rows_store_door import door_rows_store
from bindings.device_rows_door_run import DoorRowsStore
from bindings.mcls_common_unpack import mc_is_integer_labels, mc_dtype_name
from bindings.mcls_cluster_door import mcls_score_r2
from bindings.neighbors_metric_refusals_door import host_archive_rbc_metric_object
from bindings.neighbors_fp_knn_door import knn_fp_fitted, knn_fp_fit, _fp_k, _fp_query, _fp_report, _fp_xn_binding
from neighbors.fp_run import KNN_DIST_FP_TANIMOTO, KNN_DIST_FP_MINMAX, fp_knn_metric_code
from x_neighbors.fp_items import FP_MINMAX
from x_neighbors.descriptor_schema import XN_OPERATION_COUNT
from bindings.parallel_neighbor_worker_run import neighbor_class_sets_admit
from core.shared_slot import SharedSlot
# THE MEMBER (lane L4c, wave 6): KNeighborsClassifier / KNeighborsRegressor run on core/neighbors_member.mojo's
# door route; this file keeps their UNPACK (admission, label steps, checks) and PACK.
from bindings.member_held_view_door import (
    MemberHeldView, member_held_key, member_held_object_keep, member_held_view_identify, member_held_object_view,
    member_held_drop, member_route_keep, member_route_plan,
)
# THE INDEX STAMP's carry (lane LEFT, wave 6): the model's previous held state, read once per new state.
from bindings.member_held_view_door import member_held_refit_view
from core.cluster_member_words import member_words_append_text
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free, member_resolve_family,
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_EXPORT, MEMBER_I32, MEMBER_F32,
    MEMBER_X_UNTESTED, MEMBER_HOME_DEVICE,
)
from std.memory import unsafe_memcpy
from core.member_families import MEMBER_FAMILY_NEIGHBORS
from core.neighbors_entry_table import NB_OPERATION_COUNT
from core.neighbors_member import (
    NB_ROUTE_DOOR, NB_QUERY_FOLD, NB_ROUTE_FP, NB_KN_RBC, NB_QUERY_KNEIGHBORS,
    NB_KIND_RADIUS_CLASSIFIER, NB_KIND_RADIUS_REGRESSOR,
)
from core.member_abi import MEMBER_FAMILY_QUERY, MEMBER_I64
# RUN (typed, no Python): the checks, refusal wording, host scans and copies.
from neighbors.neighbors_knn_run import (
    KNN_DIST_LP, KNN_DIST_JS, KNN_CODE_F32, KNN_CODE_F64, KNN_CODE_I64, KNN_REDUCE_MIN, KNN_REDUCE_MAX,
    KNN_REDUCE_INTEGRAL, knn_refuse_rbc_vote, knn_refuse_distance_inner_product, knn_refuse_algorithm,
    knn_refuse_metric_name, knn_metric_code, knn_metric_resolve, knn_refuse_inert_p,
    knn_minkowski_status, knn_refuse_minkowski, knn_check_metric_input, knn_refuse_metric_status,
    knn_refuse_callable_weights, knn_refuse_weights, knn_weights_code, knn_check_y_rank, knn_check_y_rows,
    knn_check_y_ndim, knn_int32_low_fits, knn_check_int32_labels, knn_labels_already_int32, knn_float_format,
    knn_labels_finite,
    knn_labels_skip_integral, knn_finite_status, knn_check_width, knn_proba_rows, knn_copy_proba_block,
    knn_door_clock_open, knn_door_clock_mark, knn_door_clock_close,
    KnnDistWords, KnnQueryRequest, KnnQueryOutcome,
    knn_transpose_targets_run,
)

#: The metric words, label codes and refusals: neighbors/neighbors_knn_run.mojo.


# ------------------------------------------------------------------ Python glue


# Fitted state is admitted once, not on every query (lane perf-neighbors-
# resident, report item 4: the per-query re-admission of the fitted index and
# its scalars came with the native query owners, e230964ecf and later). The
# stamp is the exact tuple of the admitted objects behind a per-process native
# token: a query whose fitted slots still hold the very same objects (`is`)
# skips their admission; any replaced slot, a refit (a fresh resident holder),
# a pickle or a deepcopy (a different token) admits everything again. The
# stamp holds its objects, so an identity is never reused while it is stored.
struct _AdmittedToken(Defaultable, Movable):
    var token: PythonObject

    def __init__(out self):
        self.token = PythonObject(None)


comptime _ADMITTED_TOKEN = SharedSlot[_AdmittedToken, "MojolearnNeighborAdmittedTokenV2"]


def _admitted_token() raises -> PythonObject:
    var state = _ADMITTED_TOKEN.get_or_create_ptr()
    if state[].token is None:
        state[].token = py_call(_b().object)
    return state[].token


def knn_state_values(fields: PythonObject, names: PythonObject) raises -> PythonObject:
    """The admission stamp of `names` in `fields`: the token, then each slot's
    current object (None where it is absent)."""
    var values = Python.list(_admitted_token())
    for i in range(len(names)):  # driver-loop: over (fixed fitted-state slot names)
        _ = py_call(values.append, py_get(fields, names[i]))
    return py_call(_b().tuple, values)


def knn_state_unchanged(stored: PythonObject, values: PythonObject) raises -> Bool:
    """True when `stored` is a stamp of exactly the objects in `values`."""
    if stored is None or py_type(stored) is not _b().tuple or len(stored) != len(values):
        return False
    for i in range(len(values)):  # small-loop(fixed fitted-state identities)
        if stored[i] is not values[i]:
            return False
    return True


def _knn_list_items_same(value: PythonObject, snapshot: PythonObject) raises -> Bool:
    """True when the exact list `value` holds, slot by slot, the very objects
    of the tuple `snapshot` (pointer comparison, no Python temporaries)."""
    var b = _b()
    if py_type(value) is not b.list or py_type(snapshot) is not b.tuple:
        return False
    var count = len(value)
    if count != len(snapshot):
        return False
    var table = cpython_table()
    for i in range(count):  # driver-loop: over retained class-list item identities
        var live = PythonObject(from_borrowed=table[].PyList_GetItem(value._obj_ptr, i))
        var kept = PythonObject(from_borrowed=table[].PyTuple_GetItem(snapshot._obj_ptr, i))
        if live is not kept:
            return False
    return True


def _knn_scalar_item(b: PythonObject, item: PythonObject) raises -> Bool:
    var cls = py_type(item)
    return cls is b.str or cls is b.int or cls is b.float or cls is b.bool


def _knn_lists_record(fields: PythonObject, lists: PythonObject) raises -> PythonObject:
    """The admitted class lists' record: the token, then (list, tuple of its
    items, tuple of nested item tuples) per name, or None when a list holds
    anything but exact immutable scalars (str, int, float, bool) or exact
    lists of them, whose in-place edits identity cannot see.

    p3-neighbors-cluster: a classifier's `_classes_list` is a list of the
    per-output class lists, so the record now reaches one level down (the
    nested tuple holds, per item, None for a scalar or the tuple of the inner
    list's items); before, it was never stored for a classifier and every
    predict re-admitted the class lists."""
    var b = _b()
    var record = Python.list(_admitted_token())
    for i in range(len(lists)):  # driver-loop: over (fixed neighbor class owners)
        var value = py_get(fields, lists[i])
        if value is None:
            _ = py_call(record.append, PythonObject(None))
            _ = py_call(record.append, PythonObject(None))
            _ = py_call(record.append, PythonObject(None))
            continue
        if py_type(value) is not b.list:
            return PythonObject(None)
        var snapshot = py_call(b.tuple, value)
        var nested = Python.list()
        for j in range(len(snapshot)):  # driver-loop: over class-list items, once per recorded fit state
            var item = snapshot[j]
            if _knn_scalar_item(b, item):
                _ = py_call(nested.append, PythonObject(None))
                continue
            if py_type(item) is not b.list:
                return PythonObject(None)
            var inner = py_call(b.tuple, item)
            for t in range(len(inner)):  # driver-loop: over one output's class items, once per recorded fit state
                if not _knn_scalar_item(b, inner[t]):
                    return PythonObject(None)
            _ = py_call(nested.append, inner)
        _ = py_call(record.append, value)
        _ = py_call(record.append, snapshot)
        _ = py_call(record.append, py_call(b.tuple, nested))
    return py_call(b.tuple, record)


def _knn_lists_unchanged(fields: PythonObject, lists: PythonObject, stored: PythonObject) raises -> Bool:
    """True when `stored` is a record of the class lists `fields` holds now:
    the same list objects holding the same item objects (one level of nested
    lists included)."""
    if stored is None or py_type(stored) is not _b().tuple or len(stored) != 1 + 3 * len(lists):
        return False
    if stored[0] is not _admitted_token():
        return False
    for i in range(len(lists)):  # small-loop(fixed neighbor class owners)
        var value = py_get(fields, lists[i])
        if stored[1 + 3 * i] is not value:
            return False
        if value is None:
            continue
        var snapshot = stored[2 + 3 * i]
        if not _knn_list_items_same(value, snapshot):
            return False
        var nested = stored[3 + 3 * i]
        for j in range(len(nested)):  # driver-loop: over nested class lists (pointer compares only)
            var inner = nested[j]
            if inner is None:
                continue
            if not _knn_list_items_same(snapshot[j], inner):
                return False
    return True


def _admit_knn_state(model: PythonObject, context: PythonObject) raises:
    classical_check_layout(model, context)
    var fields = py_fields(model)
    var holder = PythonObject(None)
    if py_get(fields, "_resident_holder") is not None:
        holder = _holder(fields)
    # Class lists are mutable containers. Perf (perf3-nbr-msel-trees): they
    # are admitted once per state; the holder keeps the admitted list objects
    # and a tuple of their items, and a later call compares item identities
    # natively (O(classes) pointer reads, no per-item admission). Lists of
    # anything but exact str/int/float/bool are admitted on every call.
    var lists = Python.tuple("_classes_list", "_label_names")
    if holder is None or not _knn_lists_unchanged(fields, lists, py_get(holder, "admitted_lists")):
        for i in range(len(lists)):  # small-loop(fixed neighbor class owners)
            var value = py_get(fields, lists[i])
            if value is not None:
                classical_admit_value(value, context)
        if holder is not None:
            py_setitem(holder, "admitted_lists", _knn_lists_record(fields, lists))
    var scalars = Python.tuple("algorithm", "metric", "p", "weights", "n_neighbors", "query_tile",
        "n_features_in_", "n_samples_fit_", "outputs_2d_")
    var buffers = Python.tuple("_index", "_y_cols")
    var stamp = knn_state_values(fields, scalars + buffers)
    if holder is not None and knn_state_unchanged(py_get(holder, "admitted_predict"), stamp):
        return
    for i in range(len(scalars)):  # small-loop(fixed neighbor parameter and fitted scalar schema)
        var value = py_get(fields, scalars[i])
        if value is not None:
            host_inference_scalar(value, context, True)
    for i in range(len(buffers)):  # small-loop(fixed neighbor buffer owners)
        var value = py_get(fields, buffers[i])
        if value is not None:
            classical_admit_value(value, context)
    if holder is not None:
        py_setitem(holder, "admitted_predict", stamp)


def _b() raises -> PythonObject:
    return native_loaded_module("builtins")


def _truth(value: PythonObject) raises -> Bool:
    """`bool(value)`, as an `if` reads a comparison's result."""
    return Bool(py=family_call(_b().bool, value))


def _eq(a: PythonObject, b: PythonObject) raises -> Bool:
    return _truth(family_call(native_loaded_module("operator").eq, a, b))


def _ne(a: PythonObject, b: PythonObject) raises -> Bool:
    return _truth(family_call(native_loaded_module("operator").ne, a, b))


def _lt(a: PythonObject, b: PythonObject) raises -> Bool:
    return _truth(family_call(native_loaded_module("operator").lt, a, b))


def _gt(a: PythonObject, b: PythonObject) raises -> Bool:
    return _truth(family_call(native_loaded_module("operator").gt, a, b))


def _class_name(model: PythonObject) raises -> String:
    """`type(self).__name__`."""
    return String(py_type(model).__name__)


def _reduce(addr: Int, code: Int, count: Int, what: Int, context: PythonObject) raises -> HpStat:
    """`Array.min()` / `max()` / the integral test: the core helper
    `reduce_stat` over a contiguous block of `count` elements."""
    return labels_reduce_stat(context, addr, code, count, what)


def knn_door(binding: PythonObject, name: String) raises -> PythonObject:
    """`NearestNeighbors._resident_door`: the binding's entry `name`, or None
    where the loaded binding has no such door (an absent name is ImportError
    on a host binding, AttributeError on a module); any other exception the
    lookup raises reaches the caller unchanged."""
    # Both real extensions and the import-connected query export tables are
    # exact modules. Read their dictionaries directly: a missing entry never
    # invokes module __getattr__, and replaced Python callables are refused.
    var b = _b()
    if py_type(binding) is not py_type(b):
        raise Error("TypeError: neighbor execution requires its connected native module")
    var entry = py_get(py_fields(binding), name)
    if entry is not None and (py_type(entry) is not py_type(b.len) or py_type(entry.__self__) is not py_type(b)):
        raise Error("TypeError: neighbor execution requires compiled entry " + name)
    return entry


def knn_ops_key(binding: PythonObject) raises -> NeighborsEntryKey:
    """The neighbors operations table key (core/neighbors_entry_table.mojo)
    of the image behind `binding`: the `(mode, vendor)` it recorded as its
    module attribute `neighbors_native_key` when it published. One exact
    dictionary read at UNPACK; the k-NN entries are then called natively.
    Vendor 0 is the CPU column (no resident index)."""
    var b = _b()
    if py_type(binding) is not py_type(b):
        raise Error("TypeError: neighbor execution requires its connected native module")
    var key = py_get(py_fields(binding), "neighbors_native_key")
    if key is None or py_type(key) is not b.tuple or len(key) != 2:
        raise Error("ImportError: mojolearn: the k-NN binding publishes no native neighbors table;"
                    + " rebuild it")
    return NeighborsEntryKey(Int(py=key[0]), Int(py=key[1]))


def _holder(fields: PythonObject) raises -> PythonObject:
    """The instance's `_resident_holder` dict, created in `__dict__` when it
    is missing (the `_resident` / query-report property setters)."""
    var holder = py_get(fields, PythonObject("_resident_holder"), PythonObject(None))
    if holder is None:
        holder = Python.dict()
        py_setitem(fields, "_resident_holder", holder)
    var str_type = _b().str
    if py_type(holder) is not _b().dict:
        raise Error("TypeError: neighbor resident holder must be an exact dictionary")
    # Perf (perf3-nbr-msel-trees): the key check walks the dict natively
    # (PyDict_Next, borrowed keys) instead of building a key tuple per call.
    ref cpy = Python().cpython()
    var pos = Int(0)
    var key = PyObjectPtr()
    var item = PyObjectPtr()
    # p3-neighbors-cluster: the symbol is resolved once per call, not once per
    # holder key (the py_lists.mojo form: a typed function value, then calls).
    var dict_next = cpy.lib.get_function[Int32]("PyDict_Next")
    for _ in range(len(holder)):  # driver-loop: resident metadata keys before dictionary comparisons
        if dict_next(holder._obj_ptr, MutPointer(to=pos), MutPointer(to=key), MutPointer(to=item)) == 0:
            break
        if py_type(PythonObject(from_borrowed=key)) is not str_type:
            raise Error("TypeError: neighbor resident keys must be exact strings")
    return holder


def _report(fields: PythonObject, name: String, value: PythonObject) raises:
    """A query report (`used_query_tile_`, `n_candidate_distances_`): set in
    the holder, never in `__dict__` itself."""
    py_setitem(_holder(fields), PythonObject(name), value)


def knn_release(model: PythonObject) raises:
    """`NearestNeighbors._release_resident_index`: drop the device copy of
    the index, if one is held, through the minting binding's
    `knn_index_release`. Quiet on a binding that cannot be reached any more
    and on a handle already released. Audit lane L4e (wave 6): the device
    copy is the estimator's member state's (THE MEMBER), dropped here with
    the state, at every release point (refit, setstate, a META pack, a shard
    release, `_release_resident_index`): one record drop. The holder handle
    below is no longer minted; its refusals of a malformed holder stay."""
    member_held_drop(model)
    var b = _b()
    var fields = py_fields(model)
    var holder = py_get(fields, PythonObject("_resident_holder"), PythonObject(None))
    if holder is None:
        return
    holder = _holder(fields)
    var held = py_get(holder, PythonObject("index"), PythonObject(None))
    if held is None:
        return
    if py_type(held) is not b.tuple or len(held) != 3 or py_type(held[1]) is not b.int:
        raise Error("TypeError: neighbor resident state must retain its native handle and module")
    py_setitem(holder, "index", PythonObject(None))
    try:
        # The minting image's table entry (its key travels with the handle
        # as the module); the CPU column never minted a handle.
        var key = knn_ops_key(held[2])
        if key.vendor != 0:
            var entry = neighbors_ops_entry(key)
            var handle = Int(py=held[1])
            with GILReleased(Python()):
                nb_index_release_call(entry, handle)
    except:
        pass


# ------------------------------------------------------------------ finite
#
# Lane a7b-device-x-neighbors (plan plan EXECUTOR_CONSOLIDATION_AND_CLEANUP (git history)
# section 3.2 step 3): the k-NN doors admit a borrowed float32 X with NO host
# scan (`defer_finite`). The GPU entries test the words they upload anyway and
# return the status word: the fitted index behind `knn_index_prepare`'s one
# upload at the first query (moved from fit 2026-11-14, see `_nn_fit`), the queries behind the resident search/classify/regress upload,
# and a radius query behind `radius_neighbors_count`'s
# (core/admitted_finite_status.mojo). A radius index is tested once, at fit or
# archive load (lane a8b-device-x-neighbors-rest).
# A cast X is refused by its cast and a model-selection fold by its gather.
# The CPU column (a binding without `knn_index_prepare`) and the RBC search
# (host addresses) keep one parallel host scan (`knn_host_finite`; the
# fitted index's once, at the first query: the member state's THE INDEX STAMP and the RUN scan). Every
# refusal is `admitted_finite_refuse`'s wording. Before this lane the k-NN
# doors did not refuse a NaN X at all (behaviour: now refused, as
# scikit-learn does).


def knn_admit_x(source: PythonObject, model: PythonObject, context: PythonObject,
                mut pin: ArrayPin) raises -> ArrayMetadata:
    """A k-NN door's X (the fit index or the queries): dense float32 C
    order, borrowed when it already is; a cast or a fold refused in
    `admitted_finite_wording`, a borrowed X left to the entry's status word."""
    return admit_family_meta(source, 2, "X", context, pin, True, True, False, False,
                             admitted_finite_wording(_class_name(model), "X"), True)


def knn_x_tested(x: ArrayMetadata, source: PythonObject, context: PythonObject) raises -> Bool:
    """True when admission already tested X: a cast copy or a gathered fold."""
    return x.copied or door_is_device_rows(source, context)


def knn_host_finite(model: PythonObject, x: ArrayMetadata) raises:
    """The CPU column's (and RBC's) finite test of a borrowed X: one
    parallel SIMD scan (core/host_finite_scan.mojo)."""
    admitted_finite_refuse(knn_finite_status(x.source.addr, x.count), _class_name(model))


# TOMBSTONE (lane LEFT, wave 6): `knn_index_scan_due` / `knn_index_scan_done` (the model's record of its fitted
# index's host finite scan, `_resident_holder["index_finite"] = (address, shape)`, read per CPU / ball-cover query and
# written after the scan passed) deleted: the record is the member state's THE INDEX STAMP (core/neighbors_member.mojo
# `index_scanned`; its key, the index's address and shape, is the state's borrowed index; a state made while the
# model's previous one is still held takes that one's stamp for the same index). Recoverable at 7b534421fe.


# TOMBSTONE (audit lane L4e, wave 6): `_resident_handle` (NearestNeighbors' holder index, minted at its first
# query and keyed on the index's address and shape AND the minting binding object, so a predict / kneighbors
# alternation through the family and query doors re-minted it) deleted: every class's one resident index is
# its member state's (core/neighbors_member.mojo `_door_handle`, moved from here). Recoverable at 2ca8738664.


# ------------------------------------------------------------------ THE MEMBER
#
# Lane L4c (wave 6): KNeighborsClassifier and KNeighborsRegressor query through
# their member state (core/neighbors_member.mojo, THE DOOR ROUTE). This file
# keeps their UNPACK (the admissions, label steps and checks, with the
# estimator's objects and name) and PACK (the outputs, the reports, the
# POLICY 7 class-set check); the RUN that was here (`knn_query_unpack`'s
# request, `_resident_handle`'s index, the entry calls, `knn_query_refuse`) is
# the member's. THE HOLD (bindings/member_held_view_door.mojo, the object form):
# the state borrows `_index` (or a fingerprint fit's `_fp_index`) and `_y_cols`,
# keyed on each one's data address and identity, both pinned by the owner (the
# miss case (b) of THE OBJECT KEY: the user's own arrays held as they are). A
# hit is one record read and five compares; a MISS (the first query after a fit,
# an unpickled, loaded or copied model, a replaced field) makes the state ONCE:
# NEW + FIT on the door route borrow the two fields (no copy, no scan). THE
# SHARED INDEX: the state's one resident index, minted at its first query or
# `kneighbors`, released when the owner frees the state (a refit drops the hold
# at fit, as `_nn_fit` releases its handle there).


def _knn_member_kind(fields: PythonObject) raises -> Int:
    """0 for a k-NN classifier (its fit keeps `_classes_list`), 1 for a regressor."""
    return 0 if py_get(fields, "_classes_list") is not None else 1


def _knn_member_context(context: PythonObject) raises -> PythonObject:
    """The family owners' shared context, the ONE object a k-NN estimator's member state is held under
    whichever door asks: the family door is handed it, a query door carries it as
    `neighbor_query_family_context` (python/mojolearn/_native_neighbor_queries.py `connect`), a shard worker
    keeps its own. One dictionary read."""
    var family = py_get(context, "neighbor_query_family_context")
    return context if family is None else family


def _knn_route(model: PythonObject, binding: PythonObject, key: NeighborsEntryKey, kind: Int,
               scope: PythonObject) raises -> MemberPlan:
    """The member entry and route of the neighbors table `key` (the image the door's queries called),
    resolved once per estimator and table (THE ROUTE RECORD) and read back by every later miss."""
    var kept = member_route_plan(model, scope, scope)
    if kept.published and kept.plan.route.mode == key.mode and kept.plan.route.vendor == key.vendor:
        var moved = MemberPlan()
        swap(moved, kept.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    var route = DeviceRoute(DEVICE_CPU if key.vendor == 0 else DEVICE_GPU)
    route.mode = key.mode
    route.vendor = key.vendor
    route.entry = EntryRef(neighbors_ops_entry(key), entry_ref_word(key.mode, key.vendor, NB_OPERATION_COUNT))
    var plan = MemberPlan()
    plan.family = MEMBER_FAMILY_NEIGHBORS
    plan.kind = kind
    plan.route = route
    plan.member = member_resolve_family(MEMBER_FAMILY_NEIGHBORS, route)
    member_route_keep(model, scope, scope, binding, plan)
    return plan^


def _knn_held(model: PythonObject, binding: PythonObject, fields: PythonObject, kind: Int, metric: Int,
              context: PythonObject) raises -> MemberHeldView:
    """THE HOLD of a k-NN classifier / regressor's member state (see THE MEMBER above) on the neighbors table
    of `binding`'s image. The key is the table's (mode, vendor) words under the family's shared context
    (`_knn_member_context`), never the binding object: the family door hands the image's module and a query
    door its import-time alias of the same table, so `predict` and `kneighbors` find the SAME state and the
    same resident index (keyed on the object, the two doors would each upload their own copy). `metric` is
    the NEW metric word of a state made on a miss (a fingerprint fit's code is read from its fields; the
    door route reads the float metrics' words per query)."""
    var scope = _knn_member_context(context)
    var key = knn_ops_key(binding)
    var index = py_get(fields, "_index")
    var fp = index is None
    if fp:
        index = py_get(fields, "_fp_index")
    # The point kinds (NearestNeighbors 2, RadiusNeighbors 3; audit lane L4e) hold the points only. The radius
    # classifier (kind 4, lane L4f) holds the fit's class INDEX codes its vote reads (`_y_codes`), where the k-NN
    # classifier holds its raw labels; the regressors hold `_y_cols`.
    var supervised = kind != 2 and kind != 3
    var y_cols = PythonObject(None)
    if supervised:
        y_cols = family_field(fields, "_y_codes" if kind == NB_KIND_RADIUS_CLASSIFIER else "_y_cols")
    var keys = List[Int](capacity=7)
    member_held_key(keys, index, Int(py=classical_address(index)))
    if supervised:
        member_held_key(keys, y_cols, Int(py=classical_address(y_cols)))
    # The table's words as two plain key words beside the pairs (no second list per query), and whether the
    # state is a radius estimator's (kinds 4 / 5 vote on codes; a kind 1 state over the same `_y_cols`, made by
    # another radius path, must never answer for kind 5; lane L4f). Kinds 2 and 3 share their state.
    keys.append(key.mode)
    keys.append(key.vendor)
    keys.append(1 if kind >= NB_KIND_RADIUS_CLASSIFIER else 0)
    var held = member_held_object_view(model, scope, scope, keys, List[Float64]())
    if held.published:
        return held^
    # MISS: the state borrows the fields as the door's queries read them, once.
    var plan = _knn_route(model, binding, key, kind, scope)
    var pins = Python.tuple(index, y_cols, binding)
    var rows = Int(py=index.shape[0])
    var cols = Int(py=index.shape[1])
    var code = metric
    if fp:
        # THE FINGERPRINT ROUTE: the x_neighbors entry (`route.second`) the door connected per query
        # (`_fp_xn_binding`), connected once per state here; its provider pinned by the owner.
        var connection = LofConnection(_fp_xn_binding(model, context))
        plan.route.second = EntryRef(connection.driver.entry,
                                     entry_ref_word(plan.route.mode, plan.route.vendor, XN_OPERATION_COUNT))
        plan.route.has_second = True
        pins = Python.tuple(index, y_cols, binding, connection.provider)
        _ = connection^
        rows = Int(py=family_field(fields, "n_samples_fit_"))
        cols = Int(py=family_field(fields, "_fp_width"))
        code = KNN_DIST_FP_MINMAX if Int(py=family_field(fields, "_fp_metric")) == FP_MINMAX else KNN_DIST_FP_TANIMOTO
    var name = _class_name(model)
    var words: List[Float64] = [Float64(kind), 0.0, Float64(code), 2.0, 0.0, 0.0, Float64(name.byte_length())]
    member_words_append_text(words, name)
    plan.params = words^
    # THE INDEX STAMP's carry (lane LEFT, wave 6): the model's previous door-route state, while its record still
    # holds it (a device move to another table, a replaced `_y_cols`, a radius estimator's other kind), is handed
    # to the FIT, which takes its stamp when it borrowed this same index (the door's key: address and shape). One
    # record read, on a miss only (once per state); a hit reads nothing more.
    var before = member_held_refit_view(model)
    var previous = before.state if before.published and before.plan.family == MEMBER_FAMILY_NEIGHBORS else 0
    var call = member_new(plan)
    # THE FAMILY WORD (core/neighbors_member.mojo; L4e: an option word under the shared MEMBER_FIT_OPTIONS
    # selector, no family bit in the shared `call.flags`), then the previous state's handle (lane LEFT).
    var option: List[Float64] = [Float64(NB_ROUTE_FP if fp else 0), Float64(previous)]
    try:
        call.x = MemberMatrix(Int(py=classical_address(index)), rows, cols)
        if supervised:
            call.y = MemberMatrix(Int(py=classical_address(y_cols)), Int(py=y_cols.shape[0]),
                                  Int(py=y_cols.shape[1]),
                                  MEMBER_I32 if kind == 0 or kind == NB_KIND_RADIUS_CLASSIFIER else MEMBER_F32)
        call.params = Int(option.unsafe_ptr())
        call.param_count = 2
        call.flags = NB_ROUTE_DOOR
        _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    _ = len(option)  # the member read the option words by address
    _ = index  # the FIT above read X and y through their addresses: freed only after it
    _ = y_cols
    _ = before.keeper  # the previous owner (and its state) stays alive past the FIT that read its stamp
    # The member read the NEW words (kind, metric, the name) at NEW only, and every query on this state sets its
    # own words: the kept plan holds none, so a query's hold hit (`member_held_object_view` copies the plan per
    # hit) copies no parameter list (wave 7 round 1, lane R1-NEI; the form of lane R1-CLU's 277f19137b).
    plan.params = List[Float64]()
    var owner = member_held_object_keep(model, scope, scope, pins, plan, call.state, List[Float64]())
    member_held_view_identify(owner, keys, List[Int]())
    held = MemberHeldView()
    held.plan = plan^
    held.state = call.state
    held.keeper = owner
    held.published = True
    return held^


def knn_member_kind(fields: PythonObject, radius_family: Bool) raises -> Int:
    """The member kind of a neighbor estimator's door-route state (audit lane L4e): a k-NN or radius
    classifier 0 / regressor 1 (they hold `_y_cols`; the classifier's fit keeps `_classes_list`), else the
    point kinds: RadiusNeighbors 3 for the radius family, NearestNeighbors 2. One or two dictionary reads.
    The radius estimators' own queries ask for their kinds 4 / 5 instead (`knn_radius_estimator_kind`)."""
    if py_get(fields, "_y_cols") is not None:
        return _knn_member_kind(fields)
    return 3 if radius_family else 2


def knn_radius_estimator_kind(fields: PythonObject) raises -> Int:
    """The member kind of a fitted RadiusNeighborsClassifier (4: its fit keeps `_classes_list`) or
    RadiusNeighborsRegressor (5) whose public query runs its vote on the state (lane L4f, wave 6); -1 for a
    RadiusNeighbors (no `_y_cols`: its point kind, as before) and for a classifier whose fit stopped before its
    class tables (no `_y_codes`: its radius search keeps the labels' kind 0, as before). Two or three
    dictionary reads."""
    if py_get(fields, "_y_cols") is None:
        return -1
    if _knn_member_kind(fields) != 0:
        return NB_KIND_RADIUS_REGRESSOR
    return NB_KIND_RADIUS_CLASSIFIER if py_get(fields, "_y_codes") is not None else -1


# TOMBSTONE (audit lane L4e, wave 6): `_knn_member_handle` (the k-NN classes' kneighbors read their state's
# resident index by EXPORT NEIGHBORS_BLOCK_INDEX, then searched in the door) deleted with `knn_query_unpack`,
# `knn_query_refuse` and `_resident_handle` (NearestNeighbors' holder index): every kneighbors runs on its
# estimator's member state now (`knn_member_kneighbors`, core/neighbors_member.mojo NB_QUERY_KNEIGHBORS).
# Recoverable at 2ca8738664.


def knn_member_kneighbors(model: PythonObject, binding: PythonObject, fields: PythonObject, index: PythonObject,
                          q_addr: Int, nq: Int, q_cols: Int, k: Int, tested: Bool, rbc: Bool, dist: KnnDistWords,
                          dist_address: Int, ids_address: Int, context: PythonObject) raises -> Int:
    """UNPACK and RUN of `kneighbors` (bindings/parallel_neighbor_worker_door.mojo `neighbor_kneighbors`, every
    class with `_index`: NearestNeighbors and the k-NN estimators, a shard snapshot too) on the estimator's
    member state (THE HOLD; NB_QUERY_KNEIGHBORS): the request words the door built (`knn_query_unpack`'s
    query_tile read per call, the ball cover's words under `rbc`), the queries' deferred test; the index scan
    (CPU column, ball cover) is THE INDEX STAMP's, in the state (lane LEFT, wave 6). The device column searches THE SHARED INDEX (one
    upload per fitted model, the copy predict reads). Returns the entry's word (`used`); the member raised the
    door's refusals in `knn_query_refuse`'s order."""
    var held = _knn_held(model, binding, fields, knn_member_kind(fields, False), dist.metric, context)
    var call = member_call_of(held.plan, held.state)
    var words: Array[Float64, 7] = [0.0, Float64(k), Float64(dist.metric), dist.metric_arg, Float64(dist.weights),
                                    0.0, 0.0]
    var family = 0
    if rbc:
        family |= NB_KN_RBC
    else:
        words[5] = Float64(Int(py=family_field(fields, "query_tile")))
    # The index scan (CPU column, ball cover) is THE INDEX STAMP's, in the state (lane LEFT, wave 6).
    words[6] = Float64(family)
    call.params = Int(words.unsafe_ptr())
    call.param_count = 7
    call.block = NB_QUERY_KNEIGHBORS
    call.x = MemberMatrix(q_addr, nq, q_cols)
    call.dst = MemberMatrix(dist_address, nq, k)
    call.y = MemberMatrix(ids_address, nq, k, MEMBER_I32)
    call.flags = NB_ROUTE_DOOR | MEMBER_FAMILY_QUERY | (0 if tested else MEMBER_X_UNTESTED)
    _knn_query_run(held, MEMBER_OP_PREDICT, call)
    _ = index  # the state borrows the index the caller holds
    _ = words  # the member read this call's words by address
    _ = held.keeper  # the owner keeps the state (and its index) alive past the query
    return Int(call.value)


def _knn_query_call(held: MemberHeldView, fields: PythonObject, q_addr: Int, nq: Int, q_cols: Int, tested: Bool,
                    fold: DoorRowsStore, dist: KnnDistWords, mut words: Array[Float64, 7]) raises -> MemberCall:
    """UNPACK of one door-route query (the door's `knn_query_unpack` words): this call's six words (k and
    query_tile read from the fields per call, the resolved distance words) and THE FAMILY WORD (the fold's
    store ids), the queries or the fold, the deferred finite test. The CPU column's index scan is THE INDEX
    STAMP's, in the state (lane LEFT, wave 6: the door's record `knn_index_scan_due` is gone). `words` must
    outlive the call (the member reads them by address)."""
    var call = member_call_of(held.plan, held.state)
    words[0] = 0.0
    words[1] = Float64(Int(py=family_field(fields, "n_neighbors")))
    words[2] = Float64(dist.metric)
    words[3] = dist.metric_arg
    words[4] = Float64(dist.weights)
    words[5] = Float64(Int(py=family_field(fields, "query_tile")))
    var family = 0
    var flags = NB_ROUTE_DOOR
    if fold.active():
        # THE FOLD QUERIES: gathered and tested by the resident entry on the device.
        call.x = MemberMatrix(fold.base_id, fold.base_rows, q_cols)
        call.x.home = MEMBER_HOME_DEVICE
        call.row_index = MemberMatrix(fold.index_id, fold.rows, 1)
        call.row_index.home = MEMBER_HOME_DEVICE
        family |= NB_QUERY_FOLD
    else:
        call.x = MemberMatrix(q_addr, nq, q_cols)
        if not tested:
            flags |= MEMBER_X_UNTESTED
    words[6] = Float64(family)
    call.params = Int(words.unsafe_ptr())
    call.param_count = 7
    call.flags = flags
    return call^


def _knn_query_run(held: MemberHeldView, operation: Int, mut call: MemberCall) raises:
    """RUN of one door-route query: the member call with the GIL released (the door released it around the
    same entry call). THE INDEX STAMP (lane LEFT, wave 6): the CPU column's and the ball cover's index scan is
    recorded by the state itself, the moment it passed, whatever the call raised after it (the door's
    `knn_query_refuse` order); the door keeps no record."""
    var py = Python()
    with GILReleased(py):
        _ = member_call(held.plan.member, operation, call)


def _knn_class_set(uniq_address: Int, total: Int, fields: PythonObject, y_cols: PythonObject,
                   classes_list: PythonObject, context: PythonObject) raises:
    """POLICY 7 (moved unchanged from `_classify_on`): the entry's class set against ours, made visible, once
    per fitted state: skipped while `_y_cols` and `_classes_list` are the objects it passed for and the class
    lists' admission record still holds. The entry's set is THIS call's buffer (`uniq_address`, `total`
    int32 words, the door's per-call `uniq`; audit lane L4e: the state keeps none), copied into an array
    only when the check runs."""
    var b = _b()
    var class_holder = py_get(fields, "_resident_holder")
    if class_holder is not None and py_type(class_holder) is b.dict:
        var checked = py_get(class_holder, "class_set_checked")
        if (checked is not None and py_type(checked) is b.tuple and len(checked) == 2
                and checked[0] is y_cols and checked[1] is classes_list
                and _knn_lists_unchanged(fields, Python.tuple("_classes_list", "_label_names"),
                                         py_get(class_holder, "admitted_lists"))):
            knn_door_clock_mark("predict_class_set_skip")
            return
    var uniq = family_array(Python.tuple(total), "<i4", context)
    if total > 0:
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(uniq))),
                      src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=uniq_address), count=total)
    var flat = py_call(native_buffer_view(uniq._mv).tolist)
    var list_item = py_call(b.getattr, b.list, "__getitem__")
    var off = 0
    for i in range(len(classes_list)):  # driver-loop: over the class set check per output column
        var count = len(classes_list[i])
        var found = py_call(list_item, flat, py_call(b.slice, PythonObject(off), PythonObject(off + count)))
        off += count
        var expected = classes_list[i]
        if _ne(found, expected):
            var eight = py_call(b.slice, PythonObject(8))
            raise Error("RuntimeError: mojolearn: output " + String(i) + ": the implemented getUniquelabels found "
                        + "classes " + family_str(py_call(list_item, found, eight)) + "..., the host sort found "
                        + family_str(family_call(py_call(b.getattr, expected, PythonObject("__getitem__")), eight))
                        + "...; the two class sets disagree")
    if class_holder is not None and py_type(class_holder) is b.dict:
        py_setitem(class_holder, "class_set_checked", Python.tuple(y_cols, classes_list))
    knn_door_clock_mark("predict_class_set_check")


# ------------------------------------------------------------------ refusals


def _refuse_inert_p(cls_name: String, metric: PythonObject, p: PythonObject) raises:
    """`neighbors._refuse_inert_p`: only metric='minkowski'/'lp' reads p; any
    value but the default 2 under another metric is refused."""
    var b = _b()
    var is_default = False
    if not family_isinstance(p, b.bool):
        # `float(p)`; only its TypeError or ValueError reads as "not the
        # default", any other exception reaches the caller unchanged.
        ref cpy = Python().cpython()
        var type_error = b.TypeError
        var value_error = b.ValueError
        var envelope = Python.tuple(p)
        var result = cpy.PyObject_Call(b.float._obj_ptr, envelope._obj_ptr, PyObjectPtr())
        _ = envelope^
        if result:
            is_default = Float64(py=PythonObject(from_owned=result)) == 2.0
        elif (cpython_table()[].PyErr_ExceptionMatches(type_error._obj_ptr) != 0
                or cpython_table()[].PyErr_ExceptionMatches(value_error._obj_ptr) != 0):
            cpython_table()[].PyErr_Clear()
        else:
            var failure = stash_python_error()
            raise failure^
    if not is_default:
        knn_refuse_inert_p(cls_name, family_repr(metric), family_repr(p))


def knn_resolve_metric(cls_name: String, metric: PythonObject, p: PythonObject) raises -> PythonObject:
    """`neighbors._resolve_metric(cls_name, metric, p)`: `(metric_value,
    metric_arg)` for the brute-force table, or the same refusal, by name and
    in the same order."""
    var b = _b()
    if not family_is_str(metric):
        knn_refuse_metric_name(cls_name, family_repr(metric))
    # UNPACK: the name as a native string (`metric.lower()`, the Python
    # method, so a str subclass and non-ASCII case folding read as before);
    # RUN: the table is typed comparisons (neighbors/neighbors_knn_run.mojo
    # `knn_metric_code`), the repr is built only on a refusal (lane
    # py-neighbors 2026-11-14; was the Python dict `_METRIC_TABLE` connected
    # into the context and a `sorted` join per refusal).
    var key = String(py=family_call(py_call(b.getattr, metric, PythonObject("lower"))))
    var value = knn_metric_code(key)
    if value < 0:
        # lane chem-graph-2: the fingerprint metrics, asked only where every
        # older name missed (the refusal path), so no older metric pays a test.
        value = fp_knn_metric_code(key)
        if value < 0:
            value = knn_metric_resolve(cls_name, key, family_repr(metric))
    if value != KNN_DIST_LP:
        _refuse_inert_p(cls_name, metric, p)
    var arg = Float64(2.0)
    if value == KNN_DIST_LP:
        arg = Float64(py=family_call(b.float, p))
        var status = knn_minkowski_status(arg)
        if status != 0:
            knn_refuse_minkowski(cls_name, status, family_repr(p))
    return Python.tuple(PythonObject(value), PythonObject(arg))


def knn_resolve_weights(cls_name: String, weights: PythonObject) raises -> Int:
    """`neighbors._resolve_weights(cls_name, weights)`: 0 uniform (or None),
    1 distance; a callable or any other value is refused by name."""
    var b = _b()
    if weights is None:
        return 0
    if _truth(family_call(b.callable, weights)):
        knn_refuse_callable_weights(cls_name)
    var code = knn_weights_code(String(py=weights)) if family_is_str(weights) else -1
    if code < 0:
        knn_refuse_weights(cls_name, family_repr(weights))
    return code


def _is_knn(model: PythonObject, context: PythonObject) raises -> Bool:
    """`isinstance(self, (KNeighborsClassifier, KNeighborsRegressor))`."""
    return family_isinstance(model, context["family_xn_knn_classes"])


def _check_refusals(model: PythonObject, context: PythonObject) raises -> Int:
    """`NearestNeighbors._check_refusals` (and, for the k-NN classes, their
    `_resolve_weights` after it): every refusal by name, at fit. Returns the
    brute-force metric code it resolved (-1 under algorithm='rbc'), so the
    fit resolves the metric once."""
    var fields = py_fields(model)
    var cls_name = _class_name(model)
    var knn = _is_knn(model, context)
    if _eq(family_field(fields, "algorithm"), PythonObject("rbc")) and knn:
        knn_refuse_rbc_vote(cls_name)
    var metric = family_field(fields, "metric")
    if (_eq(py_get(fields, PythonObject("weights"), PythonObject(None)), PythonObject("distance"))
            and family_is_str(metric)
            and _eq(family_call(py_call(_b().getattr, metric, PythonObject("lower"))), PythonObject("inner_product"))):
        knn_refuse_distance_inner_product(cls_name)
    var algorithm = family_field(fields, "algorithm")
    var value = -1
    if _eq(algorithm, PythonObject("rbc")):
        _ = host_archive_rbc_metric_object(cls_name, family_field(fields, "metric"), family_field(fields, "p"), context)
    elif py_contains(Python.tuple(PythonObject("brute"), PythonObject("auto")), algorithm):
        value = Int(py=knn_resolve_metric(cls_name, family_field(fields, "metric"), family_field(fields, "p"))[0])
    else:
        knn_refuse_algorithm(family_repr(algorithm))
    if knn:
        _ = knn_resolve_weights(cls_name, family_field(fields, "weights"))
    return value


struct _DistObjects(Movable):
    var metric: PythonObject
    var metric_arg: PythonObject
    var weights: PythonObject

    def __init__(out self, metric: PythonObject, metric_arg: PythonObject, weights: PythonObject):
        self.metric = metric
        self.metric_arg = metric_arg
        self.weights = weights


def _dist_objects(model: PythonObject, context: PythonObject) raises -> _DistObjects:
    """`self._dist_params()`'s three values (the metric resolved first, then
    the weights; the base class never weights)."""
    var fields = py_fields(model)
    # p3-neighbors-cluster: the resolved triple is kept in the resident holder
    # (never `__dict__`) with the class and the metric, p and weights objects
    # it was resolved from; while they are the same immutable scalars
    # (exact str/int/float/bool/None), a query reuses it instead of resolving
    # the metric again. Any other value (a callable, a container) resolves
    # every call, as before.
    var b = _b()
    var metric = family_field(fields, "metric")
    var p = family_field(fields, "p")
    var weights_value = py_get(fields, "weights")
    var cls = py_type(model)
    var holder = py_get(fields, "_resident_holder")
    var cacheable = (holder is not None and py_type(holder) is b.dict
                     and _knn_immutable_word(b, metric) and _knn_immutable_word(b, p)
                     and _knn_immutable_word(b, weights_value))
    if cacheable:
        var held = py_get(holder, "dist_params")
        if (held is not None and py_type(held) is b.tuple and len(held) == 7 and held[0] is cls
                and held[1] is metric and held[2] is p and held[3] is weights_value):
            return _DistObjects(held[4], held[5], held[6])
    var cls_name = _class_name(model)
    var resolved = knn_resolve_metric(cls_name, metric, p)
    var weights = 0
    if _is_knn(model, context):
        weights = knn_resolve_weights(cls_name, family_field(fields, "weights"))
    if cacheable:
        py_setitem(holder, "dist_params", Python.tuple(cls, metric, p, weights_value,
                                                       resolved[0], resolved[1], PythonObject(weights)))
    return _DistObjects(resolved[0], resolved[1], PythonObject(weights))


def _dist_params(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """`self._dist_params()`: `[metric, metric_arg, weights]` as the public
    list (the `family_xn_knn_dist_params` operation). No query builds it:
    queries read `knn_dist_words`."""
    var resolved = _dist_objects(model, context)
    return Python.list(resolved.metric, resolved.metric_arg, resolved.weights)


def knn_dist_words(model: PythonObject, context: PythonObject) raises -> KnnDistWords:
    """UNPACK: the resolved triple as the typed words of a query request
    (the metric's float is rounded to Float32 by the entry, as the exports
    did). No Python list."""
    var resolved = _dist_objects(model, context)
    return KnnDistWords(Int(py=resolved.metric), Float64(py=resolved.metric_arg), Int(py=resolved.weights))


def _knn_immutable_word(b: PythonObject, value: PythonObject) raises -> Bool:
    if value is None:
        return True
    var cls = py_type(value)
    return cls is b.str or cls is b.int or cls is b.float or cls is b.bool


def _check_metric_input(cls_name: String, value: Int, x: ArrayMetadata) raises:
    # The same captured shape/address/owner is used for validation and the
    # subsequent call. The minimum is native, with no Python reduction door.
    knn_check_metric_input(cls_name, value, x.source.addr, x.count)


def _check_metric_input(cls_name: String, value: Int, x: PythonObject, context: PythonObject) raises:
    # Existing native shard workers supply their prepared array, not the
    # public operation snapshot. Keep that internal ABI while their owner
    # migrates; plain operations above consume the retained snapshot directly.
    if value == KNN_DIST_JS:
        var pin = ArrayPin()
        var snapshot = admit_family_meta(x, 2, "X", context, pin)
        _check_metric_input(cls_name, value, snapshot)
        _ = pin^


# ------------------------------------------------------------------ fit


def _nn_fit(model: PythonObject, x_source: PythonObject, context: PythonObject) raises:
    """`NearestNeighbors.fit(X)`: the refusals, the release of the last
    fit's device index, then the float32 points held on the instance."""
    var fields = py_fields(model)
    var cls_name = _class_name(model)
    var metric_value = _check_refusals(model, context)
    # A refit drops the device copy of the previous index HERE, not at the
    # next call: the copy is keyed on the array's address and shape.
    knn_release(model)
    knn_door_clock_mark("fit_refusals_release")
    if metric_value >= KNN_DIST_FP_TANIMOTO:
        # lane chem-graph-2: a fingerprint metric (codes above every cuVS
        # DistanceType; rbc is -1). Its rows are admitted in their own form
        # (packed integer words, bool bytes or float32 counts), never cast to
        # this float32 index; `_index` stays None (bindings/neighbors_fp_knn_door.mojo).
        knn_fp_fit(model, x_source, metric_value, context)
        return
    # Held on the instance so the memory outlives this call: the search
    # borrows the address at query time (an owned float32 Array: the cast
    # result itself, or the caller's float32 C-order block by reference,
    # never frozen or changed; any other layout is cast into an owned Array).
    # 0.8.66 regression C3 (knn fit 8.5x on istella): 0.8.55 and
    # scikit-learn's brute NearestNeighbors keep the caller's block; the
    # zero-filled copy is gone.
    var input_pin = ArrayPin()
    var input = knn_admit_x(x_source, model, context, input_pin)
    var idx: PythonObject
    if input.f32_c() and not input.copied:
        idx = input_pin.keep
    else:
        idx = admit_family_owned(input, input_pin, context)
    knn_door_clock_mark("fit_admit_x")
    # A MEASURED WINNER RESTORED (AGENTS.md "A measured winner is never
    # deleted on reasoning"; coordinator, 2026-11-14): 0.8.55's fit held the
    # host block and nothing else (python/mojolearn/neighbors.py at 0.8.55,
    # `fit`: refusals, release, `as_f32_dense_c`, the metric input check),
    # no device copy and no finite scan. Lane a7b moved the index upload and
    # its finite test into fit (`_resident_handle(..., True)` here); measured
    # k-NN fit 24.6 ms (0.8.55) -> 35.4 ms on taxi (L40S). The upload and the
    # finite test of the index now run at the first query, once per model
    # (the member state's `_door_handle` mints and tests; its THE INDEX STAMP
    # on the CPU column and RBC), held with the state so no later query pays them.
    # The metric is resolved once, by `_check_refusals` above (-1 for rbc).
    knn_door_clock_mark("fit_prepare_finite")
    if metric_value >= 0:
        _check_metric_input(cls_name, metric_value, input)
    py_setitem(fields, "_index", idx)
    py_setitem(fields, "n_samples_fit_", PythonObject(input.shape[0]))
    # lane chem-graph-3: a refit on an older metric releases a fingerprint
    # fit's rows (one dictionary read per fit).
    if py_get(fields, "_fp_index") is not None:
        py_setitem(fields, "_fp_index", PythonObject(None))
    py_setitem(fields, "n_features_in_", PythonObject(input.shape[1]))
    _ = input_pin^  # the door's pin held X through admission and the metric check
    knn_door_clock_mark("fit_metric_store")


def _y_shape(y: PythonObject, fields: PythonObject, context: PythonObject) raises -> List[Int]:
    """`_shape_of(y)` with the k-NN fits' rank and row-count refusals. An
    object with neither a `shape` nor list/tuple nesting reads `(len(y),)`
    when it has a length and `()` otherwise, as `_buffer.shape_of` did."""
    classical_admit_value(y, context)
    var shape = List[Int]() if y is None else labels_shape_of(y, context)
    knn_check_y_rank(len(shape))
    # n_samples_fit_ is the exact int `_nn_fit` stored in this same call.
    knn_check_y_rows(shape[0], Int(py=family_field(fields, "n_samples_fit_")))
    return shape^


def _is_float_buffer(y: PythonObject, context: PythonObject) raises -> Bool:
    """`_sk_validate.describe(y)` is `("buffer", shape, "float")`: a float
    buffer export (or a float Array), never a list, a sparse matrix, a
    frame or a str/bytes/dict."""
    var b = _b()
    if y is None:
        return False
    if host_sparse_format(y).byte_length() > 0:
        return False
    classical_admit_value(y, context)
    var cls = py_type(y)
    if cls is b.list or cls is b.tuple or cls is b.str or cls is b.bytes or cls is b.dict:
        return False
    var fmt: String
    if py_type(y) is context["array_class"]:
        fmt = String(y.dtype)
    else:
        try:
            fmt = String(native_buffer_view(y).format)
        except:
            return False  # no buffer export: a frame-like shape, or nothing
    return knn_float_format(fmt)


def _whole_float_labels(y: PythonObject, context: PythonObject) raises -> Bool:
    """`_sk_validate.whole_float_labels(y)`: a float buffer whose every value
    is a finite whole number. The finiteness scan is the base binding's
    `all_finite`; the integral test is `reduce_stat` over the distinct values
    `prepare_targets` found (`_all_finite`, then `_integral`)."""
    if not _is_float_buffer(y, context):
        return False
    # The labels in their own dtype, C order (bindings/admitted_input_unpack.mojo
    # admit_c_view; lane a1b: was two labels_view reads of the same y).
    var view = admit_c_view(y, "y", context)
    var typestr = admitted_dtype(view, context)
    var n = Int(py=view.size)
    var addr = Int(py=classical_address(view))
    if (typestr == "<f4" or typestr == "<f8") and not knn_labels_finite(addr, n, typestr == "<f8"):
        return False
    var big = 0
    for k in range(Int(py=view.ndim)):  # driver-loop: over array rank metadata
        if Int(py=view.shape[k]) > big:
            big = Int(py=view.shape[k])
    if knn_labels_skip_integral(typestr, n, big):
        return True
    var classes_store = family_array(Python.tuple(n), "<f8", context)
    var codes = family_array(Python.tuple(n), "<i4", context)
    var n_distinct = labels_prepare_targets(context, addr, KNN_CODE_F32 if typestr == "<f4" else KNN_CODE_F64, n,
                                            Int(py=classical_address(classes_store)), Int(py=classical_address(codes)),
                                            0, 0, 0)
    _ = view  # keep the Python object alive through the native call above
    _ = codes  # keep the Python object alive through the native call above
    var integral = _reduce(Int(py=classical_address(classes_store)), KNN_CODE_F64, n_distinct, KNN_REDUCE_INTEGRAL, context).i != 0
    _ = classes_store  # keep the Python object alive through the native call above
    return integral


def _encode_column(y_cols: PythonObject, row: Int, n: Int, context: PythonObject) raises -> PythonObject:
    """`encode_labels(y_cols[row])[0]`: the sorted classes of one int32
    label column (the native encoder over the row of the column block)."""
    var labels = classical_encode_words(y_cols, Int(py=classical_address(y_cols)) + 4 * row * n, n, "<i4", False,
                                        context)
    _ = y_cols  # keep the Python object alive through the native call above
    return labels.classes


def _knn_xn(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The x_neighbors binding of a k-NN fit (`args[0]`), admitted. Its one
    consumer is the multi-output label transpose (`xn_p2m_transpose[_i]`),
    so the default resolves it there and nowhere else, as 0.8.55's
    `self._bind(_XN)` inside the multi-output branch did; a single-output fit
    never reads it (the eager form lost A/B ab3 and is deleted,
    neighbors/neighbors_knn_run.mojo)."""
    # Locals, never a subscript in return position (AGENTS.md, the 2026-11-12
    # tail-call rule for borrowed PythonObject arguments).
    var admitted = xn_admit_arguments(estimator_arguments(model, "_mojolearn_x_neighbors", args, context), context)
    var selected = admitted[0]
    return selected


def _clf_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`KNeighborsClassifier.fit(X, y)`: the index, then int32 label columns
    (POLICY 6: `n_outputs` contiguous columns) and the classes per column."""
    _nn_fit(model, args[1], context)
    # Lane L4c: the last fit's member state (and its resident index) is released by `_nn_fit`'s
    # `knn_release` (audit lane L4e: one drop there, not a second here); the first query makes the new one.
    knn_clf_targets(model, args, context)


def knn_clf_targets(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`_clf_fit`'s label step after the index is held (lane radius-est-1 split
    it out, unchanged, so RadiusNeighborsClassifier's fit takes the same
    labels): `_y_cols`, `_classes_list`, `_label_names`, `outputs_2d_`; reads
    `n_samples_fit_` of the fit that ran first. args = (binding, X, y)."""
    var b = _b()
    var fields = py_fields(model)
    var y = args[2]
    var shape = _y_shape(y, fields, context)
    # The label steps run on the estimator's device (labels_scope), read once.
    var label_context = labels_scope(model, context)
    # whole-number float labels convert exactly to the integer labels below
    py_setitem(fields, "_label_names", PythonObject(None))
    if len(shape) == 1 and not mc_is_integer_labels(y, context) and not _whole_float_labels(y, label_context):
        # Labels of any other kind (str labels) vote as their dense codes in
        # `classes_` order; `predict` decodes the voted codes.
        var encoded = classical_encode_labels(y, label_context)
        var names = encoded.classes
        for i in range(len(names)):  # driver-loop: over kind test of the class labels (classes-sized: distinct classes)
            if not family_is_str(names[i]):
                raise Error("mojolearn: y must be integer or str class labels, got "
                            + mc_dtype_name(y, context) + "; cast your labels")
        py_setitem(fields, "_label_names", names)
        y = encoded.codes
    if not mc_is_integer_labels(y, context) and not _whole_float_labels(y, label_context):
        raise Error("mojolearn: y must be integer class labels, got "
                    + mc_dtype_name(y, context) + "; cuML converts to int32 "
                    + "(check_dtype=np.int32) and so does this surface -- cast "
                    + "your labels")
    knn_door_clock_mark("fit_labels_kind")
    # `as_i64_c(y, ndim=len(shape), name="y")`: the labels as int64 in the
    # view's storage order (the input itself when it already is int64).
    var view = admit_c_view(y, "y", context)
    knn_check_y_ndim(Int(py=view.ndim), len(shape))
    var count = Int(py=view.size)
    var y_typestr = admitted_dtype(view, context)
    var wide = PythonObject(None)
    # The words the int32 label columns are copied from, and their dtype.
    var wide_addr = Int(py=classical_address(view))
    var wide_type = String("<i8")
    if knn_labels_already_int32(y_typestr):
        # wave2-knn-0844-gap (2026-11-13): int32 labels (the board's, and the
        # dtype the refusal below tells callers to cast to) always fit int32,
        # so the range check cannot refuse them: no int64 widening, no
        # minimum and maximum (two device reductions, each an upload of the
        # labels, a launch and a synchronisation) and no narrowing back. The
        # columns below copy the same int32 words: same bits.
        # TOMBSTONE: MOJOLEARN_IDN_KNN_I32_LABEL_RANGE_OLD (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
        wide_type = "<i4"
    else:
        if y_typestr != "<i8":
            wide = family_array(Python.tuple(count), "<i8", context)
            wide_addr = Int(py=classical_address(wide))
            labels_cast(Int(py=classical_address(view)), y_typestr, wide_addr, "<i8", count, context)
            _ = wide  # keep the Python object alive through the native call above
        _ = view  # keep the Python object alive through the native call above
        var low = _reduce(wide_addr, KNN_CODE_I64, count, KNN_REDUCE_MIN, label_context).i
        _ = wide  # keep the Python object alive through the native call above
        _ = view  # keep the Python object alive through the native call above
        var high = 0
        if knn_int32_low_fits(low):
            high = _reduce(wide_addr, KNN_CODE_I64, count, KNN_REDUCE_MAX, label_context).i
            _ = wide  # keep the Python object alive through the native call above
            _ = view  # keep the Python object alive through the native call above
        knn_check_int32_labels(low, high)
    knn_door_clock_mark("fit_labels_range")
    var n = shape[0]
    var n_out = 1 if len(shape) == 1 else shape[1]
    py_setitem(fields, "outputs_2d_", PythonObject(len(shape) == 2 and shape[1] != 1))
    if n_out == 1:
        # One output is already its own contiguous column: the int64 ->
        # int32 narrowing (exact after the range check; an int32 copy for
        # int32 labels) and the classes from the native encoder on that buffer.
        var y32 = family_array(Python.tuple(n), "<i4", context)
        labels_cast(wide_addr, wide_type, Int(py=classical_address(y32)), "<i4", n, context)
        _ = y32  # keep the Python object alive through the native call above
        _ = wide  # keep the Python object alive through the native call above
        _ = view  # keep the Python object alive through the native call above
        py_setitem(fields, "_y_cols", labels_reshape(y32, Python.tuple(1, n), context))
        py_setitem(fields, "_classes_list", Python.list(classical_encode_labels(y32, label_context).classes))
        knn_door_clock_mark("fit_labels_cast_classes")
        return
    var yc = family_array(Python.tuple(n_out, n), "<i4", context)
    # admit_c_view hands the labels in C order (an F-ordered y is one
    # C-order copy), so the narrowing is a C-level copy (exact after the
    # range check) and the transpose a device op (`xn_p2m_transpose_i`; the
    # host binding's same op on a CPU-only install). Integers: the same
    # column words as the former storage-order narrowing of an F-ordered y.
    var y32 = family_array(Python.tuple(n, n_out), "<i4", context)
    labels_cast(wide_addr, wide_type, Int(py=classical_address(y32)), "<i4", count, context)
    _ = wide  # keep the Python object alive through the native call above
    _ = view  # keep the Python object alive through the native call above
    if n:
        # RUN: the typed x_neighbors driver (no Python list), the GIL released.
        var connection = LofConnection(_knn_xn(model, args, context))
        var source_address = Int(py=classical_address(y32))
        var columns_address = Int(py=classical_address(yc))
        try:
            with GILReleased(Python()):
                knn_transpose_targets_run(connection.driver, source_address, columns_address, n, n_out, True)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = yc
            _ = fields
            _ = y32
            _ = label_context
            _ = connection
            raise released_error^
        _ = connection^
        _ = y32  # keep the Python object alive through the native call above
        _ = yc  # keep the Python object alive through the native call above
    py_setitem(fields, "_y_cols", yc)
    var classes = Python.list()
    for j in range(n_out):  # driver-loop: over output columns, one native encoding each
        _ = py_call(classes.append, _encode_column(yc, j, n, label_context))
    py_setitem(fields, "_classes_list", classes)
    knn_door_clock_mark("fit_labels_cast_classes")


def _reg_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`KNeighborsRegressor.fit(X, y)`: the index, then float32 target
    columns (POLICY 6)."""
    _nn_fit(model, args[1], context)
    knn_reg_targets(model, args, context)


def knn_reg_targets(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`_reg_fit`'s target step after the index is held (lane radius-est-1 split
    it out, unchanged, for RadiusNeighborsRegressor): `_y_cols` (float32
    columns) and `outputs_2d_`. args = (binding, X, y)."""
    var b = _b()
    var fields = py_fields(model)
    var target_pin = ArrayPin()
    var target = admit_family_meta(args[2], -1, "y", context, target_pin)
    var shape = target.shape.copy()
    knn_check_y_rank(len(shape))
    knn_check_y_rows(shape[0], Int(py=family_field(fields, "n_samples_fit_")))
    var ya = target_pin.keep
    var n = shape[0]
    var n_out = 1 if len(shape) == 1 else shape[1]
    if n_out == 1:
        # One column IS one contiguous row of the transposed layout.
        py_setitem(fields, "_y_cols", labels_reshape(admit_family_owned(target, target_pin, context), Python.tuple(1, n), context))
    else:
        # The transpose on the device (`xn_p2m_transpose`; the host binding's
        # same op on a CPU-only install).
        var yc = family_array(Python.tuple(n_out, n), "<f4", context)
        if n:
            # RUN: the typed x_neighbors driver (no Python list), the GIL released.
            var connection = LofConnection(_knn_xn(model, args, context))
            var source_address = target.source.addr
            var columns_address = Int(py=classical_address(yc))
            try:
                with GILReleased(Python()):
                    knn_transpose_targets_run(connection.driver, source_address, columns_address, n, n_out, False)
            except released_error:
                # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                _ = yc
                _ = fields
                _ = target_pin
                _ = connection
                _ = ya
                raise released_error^
            _ = connection^
            _ = ya  # keep the Python object alive through the native call above
            _ = yc  # keep the Python object alive through the native call above
        py_setitem(fields, "_y_cols", yc)
    py_setitem(fields, "outputs_2d_", PythonObject(len(shape) == 2 and shape[1] != 1))
    _ = target
    _ = target_pin
    knn_door_clock_mark("fit_targets")


# ------------------------------------------------------------------ predict


def _fp_predict_due(fields: PythonObject) raises -> Bool:
    """Lane chem-graph-2, read only inside the prediction preamble's "call
    fit before predict" branch: True for a fingerprint fit (`_index` None,
    `_fp_index` and the labels held)."""
    return py_get(fields, PythonObject("_y_cols"), PythonObject(None)) is not None and knn_fp_fitted(fields)


def _queries(model: PythonObject, fields: PythonObject, x_source: PythonObject, mut dist: KnnDistWords,
             context: PythonObject, mut pin: ArrayPin) raises -> ArrayMetadata:
    """The prediction preamble after the fitted check (moved to its two
    callers, `_classify` and `_reg_predict`, lane chem-graph-2, so a
    fingerprint fit is routed from inside that check's refusal branch; the
    same reads and test as before): float32 queries, the metric input check
    (with `_dist_params`' refusals), width and k checks. `dist` receives the
    resolved `_dist_params`, read once per call."""
    var q = knn_admit_x(x_source, model, context, pin)
    dist = knn_dist_words(model, context)
    _check_metric_input(_class_name(model), dist.metric, q)
    _query_checks(fields, q.shape[1])
    return q^


def _query_checks(fields: PythonObject, columns: Int) raises:
    """The prediction preamble's width and k checks."""
    var features = family_field(fields, "n_features_in_")
    knn_check_width(columns, Int(py=features))
    var k = family_field(fields, "n_neighbors")
    var n_fit = family_field(fields, "n_samples_fit_")
    if _lt(k, PythonObject(1)) or _gt(k, n_fit):
        raise Error("mojolearn: n_neighbors must be in [1, " + family_str(n_fit) + "], got " + family_str(k))


def _knn_fold(model: PythonObject, binding: PythonObject, x_source: PythonObject, mut dist: KnnDistWords,
              context: PythonObject) raises -> DoorRowsStore:
    """A model-selection fold the resident classify / regress entry gathers
    on the device (lane a8b-device-x-neighbors-rest): the fold's store ids
    when `x_source` is a DeviceRows whose rows live in model selection's
    store, the binding has the resident entries and `knn_fold_ready` says
    the resident index's context is the store's, and the metric reads no
    host query words (cosine's zero-row refusal, Jensen-Shannon's
    non-negative check). Otherwise `DoorRowsStore.none()`: the caller
    gathers the fold on the host (`_queries`). `dist` receives the resolved
    `_dist_params` when the fold is taken."""
    if not door_is_device_rows(x_source, context):
        return DoorRowsStore.none()
    var ops = knn_ops_key(binding)
    if ops.vendor == 0:
        return DoorRowsStore.none()
    var entry = neighbors_ops_entry(ops)
    var ready = False
    with GILReleased(Python()):
        ready = nb_fold_ready_call(entry)
    if not ready:
        return DoorRowsStore.none()
    var fields = py_fields(model)
    if (py_get(fields, PythonObject("_index"), PythonObject(None)) is None
            or py_get(fields, PythonObject("_y_cols"), PythonObject(None)) is None):
        if _fp_predict_due(fields):
            # lane chem-graph-2: a fingerprint fit gathers the fold on the host
            # (`_classify` / `_reg_predict` route it); no resident gather.
            return DoorRowsStore.none()
        raise Error("mojolearn: call fit before predict")
    var resolved = knn_dist_words(model, context)
    var store = door_rows_store(x_source, context)
    if not store.active():
        return DoorRowsStore.none()
    _query_checks(fields, store.row_words)
    dist = resolved^
    return store


# TOMBSTONE (audit lane L4e, wave 6): `knn_query_unpack` and `knn_query_refuse` deleted (their request and
# refusals are core/neighbors_member.mojo `_door_kneighbors` / `_door_query`). Recoverable at 2ca8738664.


def _classify(model: PythonObject, binding: PythonObject, x_source: PythonObject, want_proba: Bool,
              context: PythonObject) raises -> PythonObject:
    """`KNeighborsClassifier._predict(X, want_proba)`: `(labels, proba,
    n_classes)`; the search and the vote are one compiled call. A
    model-selection fold the resident entry can gather stays on the device
    (`_knn_fold`); any other X is admitted on the host (`_queries`). The
    unasked output is None."""
    var dist = KnnDistWords(0, 0.0, 0)
    var fold = _knn_fold(model, binding, x_source, dist, context)
    knn_door_clock_mark("predict_fold_check")
    if fold.active():
        return _classify_on(model, binding, 0, fold.rows, fold.row_words, True, fold, want_proba, dist, context)
    var fields = py_fields(model)
    if (py_get(fields, PythonObject("_index"), PythonObject(None)) is None
            or py_get(fields, PythonObject("_y_cols"), PythonObject(None)) is None):
        if _fp_predict_due(fields):
            return _fp_classify(model, binding, fields, x_source, want_proba, context)
        raise Error("mojolearn: call fit before predict")
    var query_pin = ArrayPin()
    var query = _queries(model, fields, x_source, dist, context, query_pin)
    knn_door_clock_mark("predict_queries")
    var result = _classify_on(model, binding, query.source.addr, query.shape[0], query.shape[1],
                              knn_x_tested(query, x_source, context), DoorRowsStore.none(), want_proba, dist,
                              context)
    _ = query
    _ = query_pin^  # the door's pin retains the query's owners through execution
    return result


def _knn_class_counts(classes_list: PythonObject, mut class_counts: List[Int]) raises -> PythonObject:
    """UNPACK of the class counts (the door's per-call count of `_classes_list`): one Int word per output for
    the member, and the PACK's `n_classes` list."""
    var n_classes = Python.list()
    for i in range(len(classes_list)):  # driver-loop: over class counts per output column
        var count = len(classes_list[i])
        class_counts.append(count)
        _ = py_call(n_classes.append, PythonObject(count))  # PACK: the returned n_classes list
    return n_classes


def _classify_on(model: PythonObject, binding: PythonObject, q_addr: Int, nq: Int, q_cols: Int, tested: Bool,
                 fold: DoorRowsStore, want_proba: Bool, dist: KnnDistWords,
                 context: PythonObject) raises -> PythonObject:
    """`_classify` over admitted queries: host words at `q_addr` (`tested`:
    admission already tested them), or with `fold` active the fold's rows
    gathered on the device by the resident entry (`q_addr` 0). RUN is the
    member state's door route (THE MEMBER above): the search and the vote are
    one entry call over the state's one resident index. Returns `(labels,
    proba, n_classes)`; the output not asked for is None (the member's own
    one-word sentinel takes its place)."""
    var fields = py_fields(model)
    var y_cols = family_field(fields, "_y_cols")
    var n_out = Int(py=y_cols.shape[0])
    var classes_list = family_field(fields, "_classes_list")
    var class_counts = List[Int]()
    var n_classes = _knn_class_counts(classes_list, class_counts)
    var total = 0
    for i in range(len(class_counts)):  # small-loop(the outputs' class counts)
        total += class_counts[i]
    var labels = PythonObject(None)
    var proba = PythonObject(None)
    if want_proba:
        proba = family_array(Python.tuple(nq * total), "<f4", context)
    else:
        labels = family_array(Python.tuple(nq, n_out), "<i4", context)
    # The entry's class set: this call's own buffer, as the door's `uniq` array was (audit lane L4e: a
    # buffer in the shared state was written by two threads querying one model).
    var uniq = List[Int32](length=max(total, 1), fill=Int32(0))
    var idx = family_field(fields, "_index")
    knn_door_clock_mark("predict_outputs_alloc")
    # UNPACK: the member state (THE HOLD), this call's words and views.
    var held = _knn_held(model, binding, fields, 0, dist.metric, context)
    var words: Array[Float64, 7] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var call = _knn_query_call(held, fields, q_addr, nq, q_cols, tested, fold, dist, words)
    # The counts as the door counted them (the entry votes on that many outputs; more than the fitted
    # outputs is the member's refusal).
    call.classes = len(class_counts)
    call.class_counts = Int(class_counts.unsafe_ptr())
    call.y = MemberMatrix(Int(uniq.unsafe_ptr()), 1, max(total, 1), MEMBER_I32)
    if want_proba:
        call.dst = MemberMatrix(Int(py=classical_address(proba)), nq, total)
    else:
        call.dst = MemberMatrix(Int(py=classical_address(labels)), nq, n_out, MEMBER_I32)
    knn_door_clock_mark("predict_resident_handle")
    # RUN: the member's door route, the GIL released once; its refusals are the door's, in its order.
    _knn_query_run(held, MEMBER_OP_PREDICT_PROBA if want_proba else MEMBER_OP_PREDICT, call)
    _ = words  # the member read this call's words by address
    _ = class_counts^
    knn_door_clock_mark("predict_classify_call")
    # PACK: the query report, the outputs, POLICY 7.
    var used = PythonObject(Int(call.value))
    _ = idx  # keep the Python object alive through the native call above
    _ = y_cols  # keep the Python object alive through the native call above
    _ = labels  # keep the Python object alive through the native call above
    _ = proba  # keep the Python object alive through the native call above
    _report(fields, "used_query_tile_", used)
    knn_door_clock_mark("predict_status_report")
    _knn_class_set(Int(uniq.unsafe_ptr()), total, fields, y_cols, classes_list, context)
    _ = len(uniq)  # the entry wrote, and the check read, this call's class set by address
    _ = held.keeper  # the owner keeps the state alive past the query
    return Python.tuple(labels, proba, n_classes)


def _fp_classify(model: PythonObject, binding: PythonObject, fields: PythonObject, x_source: PythonObject,
                 want_proba: Bool, context: PythonObject) raises -> PythonObject:
    """`KNeighborsClassifier._predict(X, want_proba)` on a fingerprint fit (moved from
    bindings/neighbors_fp_knn_door.mojo `knn_fp_classify`: its UNPACK and PACK here, its RUN the member
    state's fingerprint route): `(labels, proba, n_classes)` with the door's shapes (labels (nq, outputs),
    proba (max(nq * classes, 1),)); POLICY 7's class-set check on every call, as that door made it."""
    var cls_name = _class_name(model)
    var weights = knn_resolve_weights(cls_name, family_field(fields, "weights"))
    var y_cols = py_get(fields, "_y_cols")
    var n_out = Int(py=y_cols.shape[0])
    var classes_list = py_get(fields, "_classes_list")
    var class_counts = List[Int]()
    var n_classes = _knn_class_counts(classes_list, class_counts)
    var fitted = List[Int]()
    var total = 0
    for i in range(len(classes_list)):  # driver-loop: over the fitted class ids per output (class metadata)
        var count = len(classes_list[i])
        total += count
        for j in range(count):  # driver-loop: over the fitted class ids of one output (class metadata)
            fitted.append(Int(py=classes_list[i][j]))
    var k = _fp_k(model, fields, PythonObject(None), cls_name)
    var query = _fp_query(model, fields, x_source, cls_name, context)
    var nq = query.rows.n
    var labels = PythonObject(None)
    var proba = PythonObject(None)
    if want_proba:
        proba = family_array(Python.tuple(max(nq * total, 1)), "<f4", context)
    else:
        labels = family_array(Python.tuple(nq, n_out), "<i4", context)
    # The vote's class set: this call's own buffer, as the door's `uniq` array was (audit lane L4e).
    var uniq = List[Int32](length=max(total, 1), fill=Int32(0))
    var held = _knn_held(model, binding, fields, 0, 0, context)
    var call = member_call_of(held.plan, held.state)
    # Six words and THE FAMILY WORD (0: a fingerprint state is queried on its own route).
    var words: Array[Float64, 7] = [0.0, Float64(k), 0.0, 2.0, Float64(weights), 0.0, 0.0]
    call.params = Int(words.unsafe_ptr())
    call.param_count = 7
    call.classes = len(class_counts)
    call.class_counts = Int(class_counts.unsafe_ptr())
    call.y = MemberMatrix(Int(uniq.unsafe_ptr()), 1, max(total, 1), MEMBER_I32)
    call.x = MemberMatrix(query.rows.x, nq, query.rows.width)
    if want_proba:
        call.dst = MemberMatrix(Int(py=classical_address(proba)), nq, total)
    else:
        call.dst = MemberMatrix(Int(py=classical_address(labels)), nq, n_out, MEMBER_I32)
    call.flags = NB_ROUTE_DOOR
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT_PROBA if want_proba else MEMBER_OP_PREDICT, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = held.keeper
        _ = proba
        _ = query
        _ = labels
        _ = n_classes
        raise released_error^
    _ = words
    _ = class_counts^
    _ = query^  # keep the admitted rows and the fitted array alive through the native call above
    # PACK: POLICY 7's class-set check (the vote kernel's class set is the fitted one), on every call as the
    # door made it, over this call's buffer.
    neighbor_class_sets_admit(Int(uniq.unsafe_ptr()), fitted)
    _ = len(uniq)
    _ = held.keeper
    _ = labels
    _ = proba
    _fp_report(fields)
    return Python.tuple(labels, proba, n_classes)


def _decode_output_rows(codes: PythonObject, names: PythonObject, context: PythonObject) raises -> PythonObject:
    """PACK (lane w3f3-k): a multi-output vote's int32 codes (rows x
    outputs) decoded per output through `names` (one label list per output:
    code c of output j is `names[j][c]`), as one decode of the codes shifted
    by the outputs' running class counts over the outputs' joined labels
    (`labels_decode_i32_codes`, the 1-D route's decoder); then one list per
    row of its outputs' labels (the multi-output text placement's form,
    providers/python/member_ensemble_boundary_door.mojo `_decode_text_outputs`)."""
    var b = _b()
    var rows = Int(py=codes.shape[0])
    var outputs = Int(py=codes.shape[1])
    var joined = Python.list()
    var offsets = List[Int](length=outputs, fill=0)
    var total = 0
    for j in range(outputs):  # driver-loop: over the outputs (their labels, once per call)
        offsets[j] = total
        var items = classifier_label_list(names[j], context)
        for c in range(len(items)):  # driver-loop: over one output's labels
            _ = py_call(joined.append, items[c])
        total += len(items)
    var shifted = List[Int32](length=rows * outputs, fill=Int32(0))
    if rows > 0:
        var src = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(codes)))
        for i in range(rows):  # driver-loop: over the rows (each output's code shifted to the joined labels)
            for j in range(outputs):  # small-loop(the outputs)
                shifted[i * outputs + j] = src[i * outputs + j] + Int32(offsets[j])
    _ = codes  # read through its address above
    var flat = labels_decode_i32_codes(joined, shifted, context)
    _ = shifted^
    var result = Python.list()
    for i in range(rows):  # driver-loop: over the rows (each row's labels, the returned objects)
        var row = Python.list()
        for j in range(outputs):  # small-loop(the outputs)
            _ = py_call(row.append, flat[i * outputs + j])
        _ = py_call(result.append, row)
    return result


def _clf_predict(model: PythonObject, binding: PythonObject, x_source: PythonObject,
                 context: PythonObject) raises -> PythonObject:
    """`KNeighborsClassifier.predict(X)`: the voted labels, int64 (decoded
    to the str classes when `y` had them)."""
    var fields = py_fields(model)
    var result = _classify(model, binding, x_source, False, context)
    var labels = result[0]
    var size = Int(py=labels.size)
    # The label names, read ONCE per call for either shape (the 1-D predict
    # always read them; lane w3f3-k moved the read before the shape branch so
    # a 2-D predict makes the same one read, no second).
    var names = py_get(fields, PythonObject("_label_names"), PythonObject(None))
    if _truth(family_field(fields, "outputs_2d_")):
        var output_names = names
        if output_names is not None:
            # Per-output label names (lane w3f3-k: a multi-output state packed
            # from a search over str / bool labels votes on codes).
            var rows_of = _decode_output_rows(labels, output_names, labels_scope(model, context))
            _ = labels  # keep the Python object alive through the native reads above
            return rows_of
        var wide2 = family_array(family_call(_b().tuple, labels.shape), "<i8", context)
        labels_cast(Int(py=classical_address(labels)), "<i4", Int(py=classical_address(wide2)), "<i8", size, context)
        _ = labels  # keep the Python object alive through the native call above
        _ = wide2  # keep the Python object alive through the native call above
        return wide2
    # (nq, 1) -> (nq,) is a C-order reshape; int32 -> int64 is exact.
    var codes = family_array(Python.tuple(Int(py=labels.shape[0])), "<i8", context)
    labels_cast(Int(py=classical_address(labels)), "<i4", Int(py=classical_address(codes)), "<i8", size, context)
    _ = labels  # keep the Python object alive through the native call above
    _ = codes  # keep the Python object alive through the native call above
    if names is not None:
        var decoded = classical_decode_labels(names, codes, labels_scope(model, context))
        knn_door_clock_mark("predict_output_cast")
        return decoded
    knn_door_clock_mark("predict_output_cast")
    return codes


def _clf_predict_proba(model: PythonObject, binding: PythonObject, x_source: PythonObject,
                       context: PythonObject) raises -> PythonObject:
    """`KNeighborsClassifier.predict_proba(X)`: each output's vote fractions
    as a (n_queries, n_classes) float32 block (a copy of its slice of the
    flat buffer); a list of them for a 2-D `y`."""
    var fields = py_fields(model)
    var result = _classify(model, binding, x_source, True, context)
    var proba = result[1]
    var n_classes = result[2]
    var total = 0
    for i in range(len(n_classes)):  # driver-loop: over class counts per output column
        total += Int(py=n_classes[i])
    var nq = knn_proba_rows(Int(py=proba.shape[0]), total)
    var out = Python.list()
    var off = 0
    var src = Int(py=classical_address(proba))
    for i in range(len(n_classes)):  # driver-loop: over probability block slices per output
        var count = Int(py=n_classes[i])
        var block = family_array(Python.tuple(nq, count), "<f4", context)
        knn_copy_proba_block(Int(py=classical_address(block)), src, off, nq, count)
        _ = block  # keep the Python object alive through the native call above
        _ = proba  # keep the Python object alive through the native call above
        _ = py_call(out.append, block)
        off += nq * count
    if _truth(family_field(fields, "outputs_2d_")):
        return out
    return out[0]


def _reg_predict(model: PythonObject, binding: PythonObject, x_source: PythonObject,
                 context: PythonObject) raises -> PythonObject:
    """`KNeighborsRegressor.predict(X)`: the (weighted) mean target per
    query, float32; one compiled call for the search and the mean. A fold
    the resident entry can gather stays on the device (`_knn_fold`)."""
    var dist = KnnDistWords(0, 0.0, 0)
    var fold = _knn_fold(model, binding, x_source, dist, context)
    knn_door_clock_mark("predict_fold_check")
    if fold.active():
        return _reg_predict_on(model, binding, 0, fold.rows, fold.row_words, True, fold, dist, context)
    var fields = py_fields(model)
    if (py_get(fields, PythonObject("_index"), PythonObject(None)) is None
            or py_get(fields, PythonObject("_y_cols"), PythonObject(None)) is None):
        if _fp_predict_due(fields):
            return _fp_regress(model, binding, fields, x_source, context)
        raise Error("mojolearn: call fit before predict")
    var query_pin = ArrayPin()
    var query = _queries(model, fields, x_source, dist, context, query_pin)
    knn_door_clock_mark("predict_queries")
    var result = _reg_predict_on(model, binding, query.source.addr, query.shape[0], query.shape[1],
                                 knn_x_tested(query, x_source, context), DoorRowsStore.none(), dist, context)
    _ = query
    _ = query_pin^  # the door's pin retains the query's owners through execution
    return result


def _reg_predict_on(model: PythonObject, binding: PythonObject, q_addr: Int, nq: Int, q_cols: Int, tested: Bool,
                    fold: DoorRowsStore, dist: KnnDistWords, context: PythonObject) raises -> PythonObject:
    """`_reg_predict` over admitted queries (see `_classify_on`): the search and the (weighted) mean are one
    entry call of the member state's door route."""
    var fields = py_fields(model)
    var y_cols = family_field(fields, "_y_cols")
    var n_out = Int(py=y_cols.shape[0])
    var out = family_array(Python.tuple(nq, n_out), "<f4", context)
    var idx = family_field(fields, "_index")
    knn_door_clock_mark("predict_outputs_alloc")
    # UNPACK: the member state (THE HOLD), this call's words and views.
    var held = _knn_held(model, binding, fields, 1, dist.metric, context)
    var words: Array[Float64, 7] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var call = _knn_query_call(held, fields, q_addr, nq, q_cols, tested, fold, dist, words)
    call.dst = MemberMatrix(Int(py=classical_address(out)), nq, n_out)
    knn_door_clock_mark("predict_resident_handle")
    # RUN: the member's door route, the GIL released once.
    _knn_query_run(held, MEMBER_OP_PREDICT, call)
    _ = words  # the member read this call's words by address
    knn_door_clock_mark("predict_regress_call")
    # PACK
    var used = PythonObject(Int(call.value))
    _ = idx  # keep the Python object alive through the native call above
    _ = y_cols  # keep the Python object alive through the native call above
    _ = out  # keep the Python object alive through the native call above
    _ = held.keeper
    _report(fields, "used_query_tile_", used)
    knn_door_clock_mark("predict_status_report")
    if _truth(family_field(fields, "outputs_2d_")):
        return out
    return labels_reshape(out, Python.tuple(nq), context)


def _fp_regress(model: PythonObject, binding: PythonObject, fields: PythonObject, x_source: PythonObject,
                context: PythonObject) raises -> PythonObject:
    """`KNeighborsRegressor.predict(X)` on a fingerprint fit (moved from bindings/neighbors_fp_knn_door.mojo
    `knn_fp_regress`: its UNPACK and PACK here, its RUN the member state's fingerprint route): the (weighted)
    mean target of the neighbours, float32, shaped as the older metrics' predict returns it."""
    var cls_name = _class_name(model)
    var weights = knn_resolve_weights(cls_name, family_field(fields, "weights"))
    var y_cols = py_get(fields, "_y_cols")
    var n_out = Int(py=y_cols.shape[0])
    var k = _fp_k(model, fields, PythonObject(None), cls_name)
    var query = _fp_query(model, fields, x_source, cls_name, context)
    var nq = query.rows.n
    var out = family_array(Python.tuple(nq, n_out), "<f4", context)
    var held = _knn_held(model, binding, fields, 1, 0, context)
    var call = member_call_of(held.plan, held.state)
    # Six words and THE FAMILY WORD (0: a fingerprint state is queried on its own route).
    var words: Array[Float64, 7] = [0.0, Float64(k), 0.0, 2.0, Float64(weights), 0.0, 0.0]
    call.params = Int(words.unsafe_ptr())
    call.param_count = 7
    call.x = MemberMatrix(query.rows.x, nq, query.rows.width)
    call.dst = MemberMatrix(Int(py=classical_address(out)), nq, n_out)
    call.flags = NB_ROUTE_DOOR
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = held.keeper
        _ = query
        raise released_error^
    _ = words
    _ = query^  # keep the admitted rows and the fitted array alive through the native call above
    _ = held.keeper
    _ = out
    _fp_report(fields)
    if Bool(py=py_get(fields, "outputs_2d_")):
        return out
    return labels_reshape(out, Python.tuple(nq), context)


def knn_fp_kneighbors(model: PythonObject, source: PythonObject, k_arg: PythonObject, distance_arg: PythonObject,
                      binding: PythonObject, context: PythonObject) raises -> PythonObject:
    """`kneighbors(X, n_neighbors, return_distance)` on a fingerprint fit (moved from
    bindings/neighbors_fp_knn_door.mojo `knn_fp_kneighbors`, audit lane L4e: its UNPACK and PACK here,
    unchanged, its RUN, the search and the widening, the member state's NB_QUERY_KNEIGHBORS on the
    fingerprint route): distances ascending, the lower index on a tie, int64 indices."""
    # UNPACK
    var fields = py_fields(model)
    var cls_name = String(py_type(model).__name__)
    var k = _fp_k(model, fields, k_arg, cls_name)
    host_inference_scalar(distance_arg, context, True)
    var return_distance = Bool(py=distance_arg)
    var query = _fp_query(model, fields, source, cls_name, context)
    var nq = query.rows.n
    var dist = family_array(Python.tuple(nq, k), "<f4", context)
    var wide = family_array(Python.tuple(nq, k), "<i8", context)
    # RUN: the member state's fingerprint route (its x_neighbors entry connected once per state, where the
    # door connected it per query); the int32 ids are the member's temporary, as they were the door's.
    var held = _knn_held(model, binding, fields, knn_member_kind(fields, False), 0, context)
    var call = member_call_of(held.plan, held.state)
    var words: Array[Float64, 7] = [0.0, Float64(k), 0.0, 2.0, 0.0, 0.0, 0.0]
    call.params = Int(words.unsafe_ptr())
    call.param_count = 7
    call.block = NB_QUERY_KNEIGHBORS
    call.x = MemberMatrix(query.rows.x, nq, query.rows.width)
    call.dst = MemberMatrix(Int(py=classical_address(dist)), nq, k)
    call.y = MemberMatrix(Int(py=classical_address(wide)), nq, k, MEMBER_I64)
    call.flags = NB_ROUTE_DOOR | MEMBER_FAMILY_QUERY
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = held.keeper
        _ = wide
        _ = dist
        _ = query
        raise released_error^
    _ = words
    _ = query^  # keep the admitted rows and the fitted array alive through the native calls above
    _ = held.keeper
    # PACK
    _fp_report(fields)
    if return_distance:
        return Python.tuple(dist, wide)
    return wide


# ------------------------------------------------------------------ score


def _clf_score(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`ClassifierScoreMixin.score(X, y, sample_weight)`: the accuracy of
    `predict(X)` against `y` (the x_metrics binding's grouped sums)."""
    var prediction = _clf_predict(model, args[0], args[1], context)
    var mode = py_get(py_fields(model), PythonObject("numeric_mode"), PythonObject(None))
    return PythonObject(classical_accuracy(args[2], prediction, args[3], mode, labels_scope(model, context)))


def _reg_score(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`RegressorScoreMixin.score(X, y, sample_weight)`: y as float32
    (`as_f32_c(y, ndim=None)`), the prediction as float32, then
    the R^2 on the score binding (`mcls_score_r2`). args[4] (None from the
    public score and model selection's recipe) is not read: lane
    untangle-bridges (2026-12-02) moved this score off the metrics binding,
    so the neighbors modules no longer connect `_mojolearn_metrics`."""
    var truth = admit_family(args[2], -1, "y", context).array
    var prediction = admit_family(_reg_predict(model, args[0], args[1], context), -1, "prediction", context).array
    var mode = py_get(py_fields(model), PythonObject("numeric_mode"), PythonObject(None))
    var score = estimator_binding(model, "_mojolearn_score", context)
    return mcls_score_r2(Python.tuple(score, truth, prediction, args[3],
                         PythonObject("uniform_average"), PythonObject(True), mode), context)


def _neighbors_knn_operation(model: PythonObject, operation: String, var args: PythonObject,
                            context: PythonObject) raises -> PythonObject:
    classical_connect_numpy(context)
    _admit_knn_state(model, context)
    var data_start = 0 if operation == "family_xn_knn_nn_fit" else 1
    for i in range(data_start, min(len(args), 4)):  # small-loop(public data arguments; metrics binding is not data)
        if host_sparse_format(args[i]).byte_length() == 0:
            classical_admit_value(args[i], context)
    knn_door_clock_mark("state_admission")
    # fix-knn-door-fixed-cost (2026-11-14): a classifier / regressor fit's
    # x_neighbors binding is resolved by its one consumer, the multi-output
    # transpose (`_knn_xn`), as 0.8.55 did; `args[0]` stays as the caller
    # passed it (None from every public fit).
    if (
        operation != "family_xn_knn_clf_fit"
        and operation != "family_xn_knn_reg_fit"
        and operation != "family_xn_knn_nn_fit"
    ):
        args = estimator_arguments(model, "_mojolearn", args, context)
    knn_door_clock_mark("binding_arguments")
    if operation == "family_xn_knn_nn_fit":
        # args = (X,)
        _nn_fit(model, args[0], context)
        return model
    if operation == "family_xn_knn_clf_fit":
        # args = (x_neighbors binding, X, y)
        _clf_fit(model, args, context)
        return model
    if operation == "family_xn_knn_reg_fit":
        # args = (x_neighbors binding, X, y)
        _reg_fit(model, args, context)
        return model
    if operation == "family_xn_knn_clf_predict":
        # args = (_mojolearn binding, X)
        return _clf_predict(model, args[0], args[1], context)
    if operation == "family_xn_knn_clf_predict_proba":
        return _clf_predict_proba(model, args[0], args[1], context)
    if operation == "family_xn_knn_clf_score":
        # args = (_mojolearn binding, X, y, sample_weight)
        return _clf_score(model, args, context)
    if operation == "family_xn_knn_reg_predict":
        return _reg_predict(model, args[0], args[1], context)
    if operation == "family_xn_knn_reg_score":
        # args = (_mojolearn binding, X, y, sample_weight, metrics binding)
        return _reg_score(model, args, context)
    raise Error("RuntimeError: unknown neighbors operation " + operation)


def neighbors_knn_operation(model: PythonObject, operation: String, args: PythonObject,
                                context: PythonObject) raises -> PythonObject:
    if operation == "family_xn_knn_clf_classes":
        # The public `classes_` property: sorted unique labels seen at fit
        # (the saved label names when fit kept them), a list per column for a
        # 2-D `y`. Reads the fit's own stored owners only.
        classical_connect_numpy(context)
        var fields = _fields(model)
        if py_get(fields, "_y_cols") is None:
            raise Error("AttributeError: classes_ is set by fit")
        var names = py_get(fields, "_label_names")
        if names is not None:
            return names
        if not py_contains(fields, "_classes_list") or not py_contains(fields, "outputs_2d_"):
            raise Error("AttributeError: classes_ is set by fit")
        var classes = fields["_classes_list"]
        var two_d = fields["outputs_2d_"]
        host_inference_scalar(two_d, context, True)
        if Bool(py=two_d):
            return classes
        if py_type(classes) is not _b().list:
            raise Error("TypeError: neighbor classes must be the native list fit stored")
        return classes[0]
    if operation == "family_xn_knn_refusals":
        # `NearestNeighbors._check_refusals()` (and the k-NN classes' weights
        # after it): the fit's refusals with no data, one binding call (lane
        # py-neighbors 2026-11-14; the Python resolution is deleted).
        _ = _check_refusals(model, context)
        return PythonObject(None)
    if operation == "family_xn_knn_dist_params":
        # `NearestNeighbors._dist_params()`: `[metric, metric_arg, weights]`.
        return _dist_params(model, context)
    if operation == "family_xn_knn_getstate":
        var fields = _fields(model)
        var state = py_call(builtin_types()[].t_dict, fields)
        _ = py_call(state.pop, "_resident", PythonObject(None))
        _ = py_call(state.pop, "_resident_holder", PythonObject(None))
        return state
    if operation == "family_xn_knn_setstate":
        var b = _b()
        var state = args[0]
        if py_type(state) is not b.dict:
            raise Error("TypeError: neighbor pickle state must be an exact dictionary")
        var keys = py_call(b.tuple, state.keys())
        for i in range(len(keys)):  # driver-loop: state keys before native dictionary update
            if py_type(keys[i]) is not b.str:
                raise Error("TypeError: neighbor pickle state keys must be exact strings")
        var fields = _fields(model)
        knn_release(model)  # with the member state and its index (audit lane L4e)
        _ = py_call(fields.update, state)
        py_setitem(fields, "_resident_holder", Python.dict())
        return PythonObject(None)
    knn_door_clock_open(operation)
    var call = neighbors_public_begin(model, operation, args, context)
    knn_door_clock_mark("public_begin")
    var result = PythonObject(None)
    try:
        result = _neighbors_knn_operation(model, operation, call.args, context)
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    var finished = neighbors_public_finish(model, operation, result, call, context)
    knn_door_clock_mark("public_finish")
    knn_door_clock_close()
    return finished
