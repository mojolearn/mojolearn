# SPDX-License-Identifier: Apache-2.0
# Native handlers for the neighbor/IVF shard protocol. The same compiled
# search/vote entries as the plain API; no estimator Python method is invoked.
# UNPACK and PACK only: every refusal that compares a count, a shape, a
# radius or a mode word, the method codes and keywords, the sort network's
# shape and the class-set check are typed in
# bindings/parallel_neighbor_worker_run.mojo. The radius query and the k-NN
# query and vote are typed end to end: neighbors/radius_run.mojo and
# neighbors/neighbors_knn_run.mojo (operations 7 to 13 of the neighbors
# table, the x_neighbors row sort), no `family_call`. The IVF entries are
# still reached through `family_call` (boundary calls).
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import GILReleased
from bindings.admitted_family_door import admit_family, admit_family_meta
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem, py_contains
from bindings.classical_arrays_door import classical_address
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_labels_door import labels_cast, labels_reshape, classical_decode_labels
from bindings.admitted_input_unpack import admit_ids
from bindings.family_common_pack import family_call, family_array
from bindings.ivf_ops_native_door import ivf_ops_key, ivf_door_search, ivf_door_prepare, ivf_door_release
from bindings.ivf_held_door import ivf_held_materialize
from core.ivf_entry_table import IvfIndexSpans, IvfIndexWords
from ivf.ivf_query_run import IvfSearchRequest
from bindings.parallel_shard_common_door import shard_model, shard_rows, shard_dtype
from bindings.parallel_shard_common_run import shard_item
from bindings.arena_materialize_native_door import arena_ragged_rows
from bindings.neighbors_metric_refusals_door import host_archive_rbc_metric_object
from providers.python.array_metadata_pyapi_door import ArrayPin
from bindings.neighbors_knn_native_door import (
    _nn_fit, _check_metric_input, _report, knn_release,
    knn_dist_words, knn_member_kneighbors, knn_member_kind, _knn_held,
    _clf_predict, _clf_predict_proba, _reg_predict, knn_door, _reduce,
    knn_admit_x, knn_x_tested, knn_host_finite, knn_ops_key,
)
from bindings.lof_provider_unpack import LofConnection
from bindings.neighbors_fp_knn_door import knn_fp_fitted
from bindings.neighbors_knn_native_door import knn_fp_kneighbors
from bindings.image_identity_pack import image_identity_mode_of
from bindings.neighbors_fp_radius_door import radius_fp_query
from core.neighbors_entry_table import neighbors_ops_entry
from neighbors.neighbors_knn_run import KnnDistWords, knn_vote_classify_run, knn_vote_regress_run
# Audit lane L4e (wave 6): the radius passes on the estimator's member state.
from core.member_abi import (
    MemberMatrix, member_call, member_call_of, MEMBER_OP_PREDICT, MEMBER_I32, MEMBER_I64, MEMBER_X_UNTESTED,
    MEMBER_FAMILY_QUERY,
)
from core.neighbors_member import (
    NB_ROUTE_DOOR, NB_QUERY_RADIUS_COUNT, NB_QUERY_RADIUS_FILL, NB_RADIUS_SELF, NB_RADIUS_SORT,
)
from core.entry_table import EntryRef, entry_ref_word
from x_neighbors.descriptor_schema import XN_OPERATION_COUNT
from bindings.kde_public_native_unpack import _kde_release
from providers.python.member_density_boundary_door import kde_public_scores
from bindings.member_held_view_door import member_held_drop, MemberHeldView
from bindings.neighbors_ann_native_door import _ivf_metric
from bindings.host_inference_scalars_door import host_inference_scalar
from core.shared_slot import SharedSlot
from bindings.parallel_keys_unpack import parallel_keys
from bindings.parallel_shard_common_run import (
    PARALLEL_SHARD_WORKER_OPN_IVF_SEARCH,
    PARALLEL_SHARD_WORKER_OPN_IVF_STORE,
    PARALLEL_SHARD_WORKER_OPN_QUERY_ROWS,
    PARALLEL_SHARD_WORKER_OPN_QUERY_STATE,
    PARALLEL_SHARD_WORKER_OPN_REFERENCE_QUERY,
    PARALLEL_SHARD_WORKER_OPN_REFERENCE_SHARD,
    PARALLEL_SHARD_WORKER_OPN_REFERENCE_STORE,
    PARALLEL_SHARD_WORKER_OPN_REFERENCE_VOTE,
    PARALLEL_SHARD_WORKER_OPN_RELEASE,
)
from bindings.py_balanced import py_item
from bindings.parallel_neighbor_worker_run import (
    NEIGHBOR_METHOD_KNEIGHBORS, NEIGHBOR_METHOD_RADIUS, NEIGHBOR_METHOD_PREDICT, NEIGHBOR_METHOD_PREDICT_PROBA,
    NEIGHBOR_METHOD_SCORE_SAMPLES, neighbor_method_code, neighbor_keyword_admit, neighbor_features_admit,
    neighbor_k_admit, neighbor_filled_admit, neighbor_radius_admit, neighbor_sort_admit,
    neighbor_radius_offsets_admit, neighbor_class_sets_admit, neighbor_ivf_features_admit,
    neighbor_ivf_mode_admit, neighbor_ivf_metric_admit, neighbor_ivf_counts_admit, neighbor_ivf_binding_admit,
    neighbor_ivf_data_admit, neighbor_ivf_lists_admit,
    NEIGHBOR_VOTE_REGRESS, neighbor_knn_rbc, neighbor_ids_dtype, neighbor_vote_route,
    IvfShardRecord, ivf_shard_keep, ivf_shard_record, ivf_shard_drop,
)


struct NeighborSnapshots(Defaultable, Movable):
    var models: PythonObject
    # Distributed IVF shards by store token (audit lane AMG): the received
    # state record until the first search prepares the shard, then the int
    # slot of its typed record (bindings/parallel_neighbor_worker_run.mojo
    # `IvfShardRecord`). Transport bookkeeping only.
    var ivf: PythonObject

    def __init__(out self):
        self.models = PythonObject(None)
        self.ivf = PythonObject(None)


# V2 (audit lane AMG, 2026-12-04): the `ivf` field. The name's V2 added by audit XC, wave 6 (the version had
# moved alone; THE RULE, core/shared_slot.mojo, moves both).
comptime NEIGHBOR_SNAPSHOTS = SharedSlot[NeighborSnapshots, "MojolearnParallelNeighborSnapshotsV2", 2]


def _snapshots() raises -> PythonObject:
    var state = NEIGHBOR_SNAPSHOTS.get_or_create_ptr()
    if state[].models is None:
        state[].models = Python.dict()
    return state[].models


def _ivf_shards() raises -> PythonObject:
    var state = NEIGHBOR_SNAPSHOTS.get_or_create_ptr()
    if state[].ivf is None:
        state[].ivf = Python.dict()
    return state[].ivf


def _ivf_shard_release(token: PythonObject) raises:
    """Drop the IVF shard stored under `token`: a prepared one's handle is
    released in the image that minted it (as the snapshot's `_resident`
    handle was); a received record not yet prepared holds no handle."""
    var entry = py_call(_ivf_shards().pop, token, PythonObject(None))
    if entry is None or py_type(entry) is not builtin_types()[].t_int:
        return
    var record = ivf_shard_drop(Int(py=entry))
    if record.live:
        ivf_door_release(record.key, record.handle)


def neighbor_binding(tables: PythonObject, name: String) raises -> PythonObject:
    var nk = parallel_keys()
    var result = py_get(py_item(tables, nk[].k_worker_bindings), name)
    if result is None:
        raise Error("ImportError: native shard binding is not connected: " + name)
    if py_type(result) is py_type(PythonObject("")):
        raise Error("ImportError: " + String(result))
    return result


def _sort_connection(tables: PythonObject) raises -> LofConnection:
    """The x_neighbors driver of the row sort. A public query hands the
    import-time alias of its route (python/mojolearn/_native_neighbor_queries.py
    `_capture`), which holds the image's factory entry but does not own it;
    the provider admits only the module that does, so the connection is made
    on the entry's owner (the module itself when a worker hands its module)."""
    # `knn_door` admits an exact module and a compiled entry owned by one.
    var factory = knn_door(neighbor_binding(tables, "_mojolearn_x_neighbors"), "x_neighbors_native_api_v1")
    if factory is None:
        raise Error("TypeError: neighbor execution requires compiled entry x_neighbors_native_api_v1")
    return LofConnection(factory.__self__)


def _flag(value: PythonObject, name: String, context: PythonObject) raises -> Bool:
    # Retain ordinary native scalar truth semantics (including NumPy bool),
    # while refusing Python-defined __bool__ before it can execute.
    host_inference_scalar(value, context, True)
    return Bool(py=value)


def _wide(source: PythonObject, shape: PythonObject, context: PythonObject) raises -> PythonObject:
    var result = family_array(shape, "<i8", context)
    labels_cast(Int(py=classical_address(source)), shard_dtype(source), Int(py=classical_address(result)),
                "<i8", Int(py=source.size), context)
    _ = source
    return result


def neighbor_kneighbors(model: PythonObject, source: PythonObject, k_arg: PythonObject,
                        distance_arg: PythonObject, binding: PythonObject, context: PythonObject) raises -> PythonObject:
    classical_connect_numpy(context)
    var b = builtin_types()
    var fields = py_fields(model)
    var nk = parallel_keys()
    var index = py_get(fields, nk[].k__index)
    if index is None:
        if knn_fp_fitted(fields):
            # lane chem-graph-2: a fingerprint fit holds `_fp_index`, never
            # `_index`; routed only from this refusal branch.
            return knn_fp_kneighbors(model, source, k_arg, distance_arg, binding, context)
        raise Error("ValueError: mojolearn: call fit before kneighbors")
    var k_obj = py_item(fields, nk[].k_n_neighbors) if k_arg is None else k_arg
    var integral = py_type(k_obj) is b[].t_bool
    var integers = py_item(context, nk[].k_integer_types)
    for i in range(len(integers)):  # driver-loop: connected native integer scalar identities
        integral = integral or py_type(k_obj) is integers[i]
    if not integral:
        raise Error("TypeError: n_neighbors must be an int")
    var k = Int(py=k_obj)
    # One operation-owned admission supplies the metric check, dimensions and
    # dispatch address. In particular Jensen-Shannon must not recapture the
    # same converted Array merely to read its minimum. No metadata is cached
    # across public calls or shard requests; mutable/released inputs re-admit.
    var query_pin = ArrayPin()
    var query = knn_admit_x(source, model, context, query_pin)
    var rbc = neighbor_knn_rbc(String(py_item(fields, nk[].k_algorithm)))
    var cls_name = String(py_type(model).__name__)
    # UNPACK: every public value once, into the typed request of
    # neighbors/neighbors_knn_run.mojo. RUN is that module (no Python import):
    # the host scans the ball cover and the CPU column need, then one
    # operation of the neighbors table, with the GIL released once. PACK is
    # the refusals, the query report and the two arrays.
    var words = KnnDistWords(0, 0.0, 0)
    if not rbc:
        words = knn_dist_words(model, context)
        _check_metric_input(cls_name, words.metric, query)
    neighbor_features_admit(query.shape[1], Int(py=py_item(fields, nk[].k_n_features_in_)))
    neighbor_k_admit(k, Int(py=py_item(fields, nk[].k_n_samples_fit_)))
    var return_distance = _flag(distance_arg, "return_distance", context)
    var nq = query.shape[0]
    var dist = family_array(Python.tuple(nq, k), "<f4", context)
    var ids = family_array(Python.tuple(nq, k), neighbor_ids_dtype(rbc), context)
    var dist_address = Int(py=classical_address(dist))
    var ids_address = Int(py=classical_address(ids))
    # Lane a7b: a borrowed query is tested behind the resident entry's upload
    # (status word); RBC and the CPU column scan it on the host.
    var tested = knn_x_tested(query, source, context)
    try:
        # RUN (audit lane L4e, wave 6): the estimator's member state (bindings/neighbors_knn_native_door.mojo
        # `knn_member_kneighbors`, core/neighbors_member.mojo NB_QUERY_KNEIGHBORS: the request, the search and
        # the refusals moved from here, `knn_query_unpack` and `knn_query_refuse`), the GIL released once.
        if rbc:
            var metric = host_archive_rbc_metric_object(cls_name, py_item(fields, nk[].k_metric), py_item(fields, nk[].k_p), context)
            words = KnnDistWords(Int(py=metric[0]), Float64(py=metric[1]), 0)
            # The ball cover reads host rows on every image: no resident
            # handle; the index test at the first query only (`_nn_fit`).
            var used = knn_member_kneighbors(model, binding, fields, index, query.source.addr, nq, query.shape[1],
                                             k, tested, True, words, dist_address, ids_address, context)
            _report(fields, "n_candidate_distances_", PythonObject(used))
            _report(fields, "used_query_tile_", PythonObject(None))
            # The old Array.min() uses this same native int32 reduction helper.
            neighbor_filled_admit(Int(_reduce(ids_address, 2, nq * k, 0, context).i))
        else:
            # The resident reference rows: the member state's one resident index on a GPU image (minted at
            # its first query, the copy predict reads); the CPU column mints none and scans and searches the
            # host rows.
            var used = knn_member_kneighbors(model, binding, fields, index, query.source.addr, nq, query.shape[1],
                                             k, tested, False, words, dist_address, ids_address, context)
            _report(fields, "used_query_tile_", PythonObject(used))
    finally:
        # RUN released the GIL and may raise; keep the admitted source
        # owner alive until every consumer of its captured address has left.
        _ = query
        _ = query_pin
    _ = index
    _ = dist
    var wide = _wide(ids, Python.tuple(nq, k), context)
    return Python.tuple(dist, wide) if return_distance else wide


def _radius(model: PythonObject, source: PythonObject, kwargs: PythonObject,
            binding: PythonObject, tables: PythonObject, context: PythonObject) raises -> PythonObject:
    """The worker's radius query as its CSR triple (lane ne2-i-j, plan row
    N451): `(row offsets int32 [nq + 1], ids int64 [nnz], distances float32
    [nnz], return_distance)`. The ragged per-row Arrays are built once in the
    parent (`neighbor_radius_rows`), so the reply carries three buffers, not
    one or two Python Arrays per query row."""
    var held = MemberHeldView()
    return radius_query_csr(model, source, kwargs, binding, tables, context, PythonObject(None), -1, held)


def radius_query_csr(model: PythonObject, source: PythonObject, kwargs: PythonObject, binding: PythonObject,
                     tables: PythonObject, context: PythonObject, words: PythonObject, member_kind: Int,
                     mut held: MemberHeldView) raises -> PythonObject:
    """`_radius`'s body (lane radius-est-1 split it out). `words` None: the
    ball-cover metric words are the fit's (`_metric_value`, `_metric_arg`,
    RadiusNeighbors and its estimators), read as before. Otherwise
    `(metric_value, metric_arg)`: the words a NearestNeighbors query resolved
    for itself (bindings/radius_estimators_door.mojo), whose index it scanned
    finite once; nothing else differs. `member_kind` -1: the estimator's
    door-route state of `knn_member_kind`; the radius estimators' own queries
    give their kinds 4 / 5 (lane L4f). `held` receives the state the two passes
    ran on, for a caller that runs its vote on it next (one hold per query); a
    caller that already holds that state passes it published (lane LEFT)."""
    classical_connect_numpy(context)
    var b = builtin_types()
    var fields = py_fields(model)
    var nk = parallel_keys()
    var index = py_get(fields, nk[].k__index)
    if index is None:
        if knn_fp_fitted(fields):
            # lane chem-graph-3: a fingerprint fit holds `_fp_index`, never
            # `_index`; routed only from this refusal branch.
            return radius_fp_query(model, source, kwargs, binding, words is None, member_kind, held, context)
        raise Error("ValueError: fit the estimator before radius_neighbors")
    # UNPACK: every public value once, into the typed request of
    # neighbors/radius_run.mojo. RUN is that module (no Python import), in two
    # stages with the GIL released, around the one allocation whose size the
    # first stage returns. PACK is the CSR triple below.
    var radius = py_get(kwargs, nk[].k_radius)
    radius = py_item(fields, nk[].k_radius) if radius is None else radius
    host_inference_scalar(radius, context)
    var r = Float64(py=radius)
    neighbor_radius_admit(r)
    var distances = _flag(py_get(kwargs, nk[].k_return_distance, True), "return_distance", context)
    var sort = _flag(py_get(kwargs, nk[].k_sort_results, False), "sort_results", context)
    neighbor_sort_admit(sort, distances)
    # Lane a8b-device-x-neighbors-rest: the index was tested ONCE, at fit
    # (radius_public_lifecycle_pyapi.mojo radius_fit) or at archive load
    # (host_archive_native.mojo host_archive_radius); only a borrowed query
    # is tested here, behind the count pass's query upload (one status word)
    # on the GPU image, by one parallel host scan on the CPU column. A query
    # of the index itself (source None) is not tested again.
    var ops = knn_ops_key(binding)
    var q = index
    var device_status = False
    if source is not None:
        var query_pin = ArrayPin()
        var query = knn_admit_x(source, model, context, query_pin)
        q = query_pin.keep
        if not knn_x_tested(query, source, context):
            if ops.vendor != 0:
                device_status = True
            else:
                knn_host_finite(model, query)
        _ = query^
        _ = query_pin
    var features = Int(py=index.shape[1])
    neighbor_features_admit(Int(py=q.shape[1]), features)
    var nq = Int(py=q.shape[0])
    var ptr = family_array(Python.tuple(nq + 1), "<i4", context)
    var metric_value = Int(py=py_item(fields, nk[].k__metric_value)) if words is None else Int(py=words[0])
    var metric_arg = Float64(py=py_item(fields, nk[].k__metric_arg)) if words is None else Float64(py=words[1])
    # RUN (audit lane L4e, wave 6): the two passes on the estimator's member state (core/neighbors_member.mojo
    # NB_QUERY_RADIUS_COUNT / _FILL, moved from here unchanged: the same RadiusRequest, the count's finite
    # refusal, the fill, the optional row sort, the widening), each with the GIL released, around the one
    # allocation whose size the count returns. The radius entries take host addresses: the index is uploaded
    # by the count pass per call, as before. The pass temporaries the door never returned (the int32 ids, and
    # under sort_results the unsorted distances and sorted ids) are the member's.
    # A caller that already holds the state (bindings/radius_estimators_door.mojo `_csr`, after THE INDEX STAMP's
    # scan, with these same arguments; lane LEFT, wave 6) hands it published: no second lookup.
    if not held.published:
        held = _knn_held(model, binding, fields,
                         member_kind if member_kind >= 0 else knn_member_kind(fields, words is None), metric_value,
                         context)
    var family = 0
    if source is None:
        family |= NB_RADIUS_SELF
    if sort:
        family |= NB_RADIUS_SORT
    var option: Array[Float64, 7] = [0.0, r, Float64(metric_value), metric_arg, 0.0, 0.0, Float64(family)]
    var call = member_call_of(held.plan, held.state)
    call.params = Int(option.unsafe_ptr())
    call.param_count = 7
    call.block = NB_QUERY_RADIUS_COUNT
    call.x = MemberMatrix(Int(py=classical_address(q)), nq, features)
    call.y = MemberMatrix(Int(py=classical_address(ptr)), 1, nq + 1, MEMBER_I32)
    call.flags = NB_ROUTE_DOOR | MEMBER_FAMILY_QUERY | (MEMBER_X_UNTESTED if device_status else 0)
    try:
        with GILReleased(Python()):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = q
        _ = index
        _ = ptr
        raise released_error^
    var nnz = Int(call.value)
    var dist = family_array(Python.tuple(nnz), "<f4", context)
    var wide = family_array(Python.tuple(nnz), "<i8", context)
    option[4] = Float64(nnz)
    call.block = NB_QUERY_RADIUS_FILL
    call.dst = MemberMatrix(Int(py=classical_address(wide)), 1, max(nnz, 1), MEMBER_I64)
    call.weights = MemberMatrix(Int(py=classical_address(dist)), 1, max(nnz, 1))
    if sort and nnz > 0:
        # The row sort's x_neighbors entry, resolved for this call only (an unsorted query never loads it).
        var sorter = _sort_connection(tables)
        call.route.second = EntryRef(sorter.driver.entry,
                                     entry_ref_word(call.route.mode, call.route.vendor, XN_OPERATION_COUNT))
        call.route.has_second = True
        try:
            with GILReleased(Python()):
                _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = q
            _ = index
            _ = wide
            _ = dist
            _ = sorter
            _ = ptr
            raise released_error^
        _ = sorter^
    else:
        try:
            with GILReleased(Python()):
                _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = q
            _ = index
            _ = wide
            _ = dist
            _ = ptr
            raise released_error^
    _ = option  # the member read the words by address
    _ = held.keeper
    _ = index
    _ = q
    return Python.tuple(ptr, wide, dist, distances)


def neighbor_radius_rows(triple: PythonObject, context: PythonObject) raises -> PythonObject:
    """One query shard's radius result from its CSR triple (`_radius`): the
    ragged rows the worker used to return, `(distance rows, id rows)` with
    `return_distance`, else the id rows. The same copies of the same words:
    one output Array per query row (the ragged radius contract)."""
    var b = builtin_types()
    if py_type(triple) is not b[].t_tuple or len(triple) != 4:
        raise Error("RuntimeError: radius worker returned an invalid result")
    var ptr = triple[0]
    var wide = triple[1]
    var dist = triple[2]
    var distances = Bool(py=triple[3])
    var nq = neighbor_radius_offsets_admit(Int(py=ptr.shape[0]))
    var rows = _ragged_rows(wide, ptr, nq, context)
    var drows = _ragged_rows(dist, ptr, nq, context) if distances else Python.list()
    _ = ptr
    return Python.tuple(drows, rows) if distances else rows


def _ragged_rows(source: PythonObject, ptr: PythonObject, nq: Int, context: PythonObject) raises -> PythonObject:
    # One output Array per query row (the ragged radius contract), built by
    # `arena_ragged_rows`: the source dtype, item size, address, the row
    # offsets, the Array class admission, the zero seed and the slot setters
    # are resolved once per call, not once per row (lane fb2-neighbors: the
    # per-row shard_array -> tsa_array -> _owned path re-resolved them for
    # every row, ~15 us x 2 x n_queries per radius_neighbors call). Each row
    # is still one native copy into its own store. The distance rows are
    # built only when they are returned.
    var dtype = shard_dtype(source)
    var item = shard_item(dtype)
    var rows = arena_ragged_rows(item[0], dtype, item[1], Int(py=classical_address(source)),
                                 Int(py=classical_address(ptr)), nq, context)
    _ = source  # keep the Python object alive through the native copies above
    _ = ptr
    return rows


def _vote(model: PythonObject, distances: PythonObject, indices: PythonObject, method: String,
          tables: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    var nq = Int(py=distances.shape[0])
    var k = Int(py=distances.shape[1])
    var nk = parallel_keys()
    var targets = py_item(fields, nk[].k__y_cols)
    var outputs = Int(py=targets.shape[0])
    var binding = neighbor_binding(tables, "neighbors_base")
    # UNPACK: plain words for the two vote operations of the neighbors table
    # (neighbors/neighbors_knn_run.mojo); no parameter list.
    var entry = neighbors_ops_entry(knn_ops_key(binding))
    var n_fit = Int(py=py_item(fields, nk[].k_n_samples_fit_))
    var weights = knn_dist_words(model, context).weights
    var distances_address = Int(py=classical_address(distances))
    var indices_address = Int(py=classical_address(indices))
    var targets_address = Int(py=classical_address(targets))
    var cls = py_type(model)
    # The class tests are UNPACK (two identity compares, the classifier one
    # read only when not a regressor's predict, as before); the route is RUN's.
    var regressor = cls is py_item(tables, nk[].k_knr_class)
    var classifier = False
    if not (regressor and method == "predict"):  # not a raising read inside a conditional expression
        classifier = cls is py_item(tables, nk[].k_knc_class)
    if neighbor_vote_route(regressor, classifier, method) == NEIGHBOR_VOTE_REGRESS:
        var out = family_array(Python.tuple(nq, outputs), "<f4", context)
        var out_address = Int(py=classical_address(out))
        try:
            with GILReleased(Python()):
                knn_vote_regress_run(entry, distances_address, indices_address, targets_address, out_address,
                                     n_fit, nq, k, outputs, weights)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = fields
            _ = out
            _ = targets
            raise released_error^
        _ = targets
        _ = distances
        _ = indices
        return out if Bool(py=py_item(fields, nk[].k_outputs_2d_)) else labels_reshape(out, Python.tuple(nq), context)
    var classes = py_item(fields, nk[].k__classes_list)
    var total = 0
    var class_counts = List[Int](capacity=len(classes))
    for i in range(len(classes)):  # driver-loop: class counts per output
        total += len(classes[i])
        class_counts.append(len(classes[i]))
    var labels = family_array(Python.tuple(nq, outputs), "<i4", context)
    var proba = family_array(Python.tuple(nq * total), "<f4", context)
    var unique = family_array(Python.tuple(total), "<i4", context)
    var labels_address = Int(py=classical_address(labels))
    var proba_address = Int(py=classical_address(proba))
    var unique_address = Int(py=classical_address(unique))
    var want_proba = method == "predict_proba"
    try:
        with GILReleased(Python()):
            knn_vote_classify_run(entry, distances_address, indices_address, targets_address, labels_address,
                                  proba_address, unique_address, n_fit, nq, k, want_proba, class_counts, weights)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = unique
        _ = classes
        _ = targets
        _ = proba
        _ = labels
        raise released_error^
    _ = class_counts^
    var fitted = List[Int](capacity=total)
    for i in range(len(classes)):  # driver-loop: fitted class ids per output
        for j in range(len(classes[i])):  # driver-loop: class metadata
            fitted.append(Int(py=classes[i][j]))
    neighbor_class_sets_admit(unique_address, fitted)
    var offset = 0
    _ = unique
    _ = targets
    _ = distances
    _ = indices
    if method == "predict":
        var wide = _wide(labels, Python.tuple(nq, outputs) if Bool(py=py_item(fields, nk[].k_outputs_2d_)) else Python.tuple(nq), context)
        var names = py_get(fields, nk[].k__label_names)
        if names is not None and not Bool(py=py_item(fields, nk[].k_outputs_2d_)):
            return classical_decode_labels(names, wide, labels_scope(model, context))
        return wide
    var result = Python.list()
    offset = 0
    for i in range(len(classes)):  # driver-loop: probability blocks per output
        var count = len(classes[i])
        var part = shard_rows(proba, offset, offset + nq * count, context)
        _ = py_call(result.append, labels_reshape(part, Python.tuple(nq, count), context))
        offset += nq * count
    return result if Bool(py=py_item(fields, nk[].k_outputs_2d_)) else result[0]


def _release(token: PythonObject, tables: PythonObject, context: PythonObject) raises:
    # A distributed IVF shard is no longer a snapshot model (audit lane AMG):
    # its token names an entry of the IVF shard map (`_ivf_shards`), which
    # no release request names (the driver releases query ("nq-") and
    # reference ("rs-") tokens only; an IVF pool's shards end with its
    # workers, as before), so this pop is not paid by a release here.
    var model = py_call(_snapshots().pop, token, PythonObject(None))
    if model is None:
        return
    var cls = py_type(model)
    var nk = parallel_keys()
    if cls is py_item(tables, nk[].k_kde_class):
        _kde_release(py_fields(model))
        # Lane typed-core-L4 wave 5: KernelDensity's resident fit is its held member state's now
        # (providers/python/member_density_boundary_door.mojo `kde_public_scores`): drop it with the snapshot.
        member_held_drop(model)
    else:
        # A neighbor snapshot's member state (and its one resident index, bindings/neighbors_knn_native_door.mojo
        # THE MEMBER) goes with the snapshot: `knn_release` drops it (audit lane L4e: one drop, not two).
        knn_release(model)


def _ivf_partial(token: PythonObject, source: PythonObject, tables: PythonObject, context: PythonObject) raises -> PythonObject:
    """One partial search of the shard stored under `token`. The shard's
    first search reads the received state record (the fields, in the order
    the snapshot model's search read them), prepares the shard once and
    keeps it as a typed record (`IvfShardRecord`, Python-free: the table
    key, the index words, the handle, k and n_probes); every later search
    reads that record. Audit lane AMG: the handle and the words were kept in
    the instance dictionary of a rebuilt IVFIndex (`_resident`)."""
    var shards = _ivf_shards()
    var entry = py_get(shards, token)
    if entry is None:
        raise Error("RuntimeError: shard worker has no stored snapshot")
    var nk = parallel_keys()
    if py_type(entry) is builtin_types()[].t_int:
        # A prepared shard: the typed record alone (the round's spans are
        # zero and the handle names the shard, as the held path was).
        var record = ivf_shard_record(Int(py=entry))
        var q = admit_family(source, 2, "queries", context, dense=True).array
        neighbor_ivf_features_admit(Int(py=q.shape[1]), record.index.dim)
        var m = Int(py=q.shape[0])
        var k = record.k
        var dist = family_array(Python.tuple(m, k), "<f4", context)
        var ids = family_array(Python.tuple(m, k), "<i4", context)
        var counts = family_array(Python.tuple(m), "<i4", context)
        ivf_door_search(record.key, IvfSearchRequest(
            record.index.copy(), record.handle, IvfIndexSpans(0, 0, 0, 0, 0), Int(py=classical_address(q)),
            Int(py=classical_address(dist)), Int(py=classical_address(ids)), Int(py=classical_address(counts)), 0,
            m, k, record.n_probes, True))
        _ = q
        return Python.tuple(dist, ids, counts)
    # The shard's first search: the received state record (`entry`).
    var fields = entry
    var q = admit_family(source, 2, "queries", context, dense=True).array
    neighbor_ivf_features_admit(Int(py=q.shape[1]), Int(py=py_item(fields, nk[].k_n_features_in_)))
    var m = Int(py=q.shape[0])
    var k = Int(py=py_item(fields, nk[].k_n_neighbors))
    var dist = family_array(Python.tuple(m, k), "<f4", context)
    var ids = family_array(Python.tuple(m, k), "<i4", context)
    var counts = family_array(Python.tuple(m), "<i4", context)
    var binding = neighbor_binding(tables, "_mojolearn_ivf")
    # RUN (ivf/ivf_query_run.mojo): the process set's IVF image through its
    # operations table, under the key read here once per shard (it was one
    # exact dictionary read per query round; the record keeps it).
    var ops_key = ivf_ops_key(binding)
    var index_words = IvfIndexWords(Int(py=py_item(fields, nk[].k_n_rows_)), Int(py=py_item(fields, nk[].k_n_features_in_)),
                                    Int(py=py_item(fields, nk[].k_n_lists_)), Int(py=py_item(fields, nk[].k_metric_code_)))
    # Worker shards are private and immutable: the first round prepares the
    # shard's disjoint storage once (every image that publishes the table
    # prepares an index; the image copies the five arrays into its own host
    # lists or device buffers, ivf/ops_entry_host.mojo / ops_entry_device.mojo
    # IVF_OP_INDEX_PREPARE), so the received record is dropped once the
    # shard's typed record holds the handle.
    var spans = IvfIndexSpans(
        Int(py=classical_address(py_item(fields, nk[].k_centers_))), Int(py=classical_address(py_item(fields, nk[].k_center_norms_))),
        Int(py=classical_address(py_item(fields, nk[].k_list_offsets_))), Int(py=classical_address(py_item(fields, nk[].k_list_indices_))),
        Int(py=classical_address(py_item(fields, nk[].k_list_data_))))
    var handle = ivf_door_prepare(ops_key, spans, index_words, True)
    var n_probes = Int(py=py_item(fields, nk[].k_n_probes))
    var slot = ivf_shard_keep(IvfShardRecord(ops_key.copy(), index_words.copy(), handle, k, n_probes, True))
    py_setitem(shards, token, PythonObject(slot))
    ivf_door_search(ops_key, IvfSearchRequest(
        index_words^, handle, spans^, Int(py=classical_address(q)), Int(py=classical_address(dist)),
        Int(py=classical_address(ids)), Int(py=classical_address(counts)), 0,
        m, k, n_probes, True))
    _ = q
    _ = fields  # the received arrays outlive the first round's prepare and search above
    return Python.tuple(dist, ids, counts)


def parallel_neighbor_worker(operation: Int, args: PythonObject, tables: PythonObject,
                             context: PythonObject) raises -> PythonObject:
    var b = builtin_types()
    var nk = parallel_keys()
    if operation == PARALLEL_SHARD_WORKER_OPN_REFERENCE_SHARD:
        var model = shard_model(py_item(tables, nk[].k_nearest_class), args[0])
        _nn_fit(model, args[1], context)
        try:
            return neighbor_kneighbors(model, args[2], args[3], PythonObject(True), neighbor_binding(tables, "neighbors_base"), context)
        finally:
            knn_release(model)
    if operation == PARALLEL_SHARD_WORKER_OPN_REFERENCE_STORE:
        # (token, params, block): one reference block fitted once and kept
        # under the driver's token until its "release" (pass 3, rank 108).
        _release(args[0], tables, context)
        var stored = shard_model(py_item(tables, nk[].k_nearest_class), args[1])
        _nn_fit(stored, args[2], context)
        py_setitem(_snapshots(), args[0], stored)
        return PythonObject(None)
    if operation == PARALLEL_SHARD_WORKER_OPN_REFERENCE_VOTE:
        var model = shard_model(py_item(tables, nk[].k_query_classes)[args[0]], args[1])
        return _vote(model, args[2], args[3], String(args[4]), tables, context)
    if operation == PARALLEL_SHARD_WORKER_OPN_QUERY_STATE:
        if args[2] is None:
            _release(args[0], tables, context)
        else:
            _release(args[0], tables, context)
            var model = shard_model(py_item(tables, nk[].k_query_classes)[args[1]], args[2])
            py_setitem(py_fields(model), nk[].k__resident_holder, Python.dict())
            py_setitem(_snapshots(), args[0], model)
        return PythonObject(None)
    if operation == PARALLEL_SHARD_WORKER_OPN_RELEASE:
        _release(args[0], tables, context)
        return PythonObject(None)
    if operation == PARALLEL_SHARD_WORKER_OPN_IVF_STORE:
        # (token, state record): the shard's received record is kept under the
        # token until its first search prepares it (`_ivf_partial`); no
        # IVFIndex is rebuilt here (audit lane AMG: the snapshot model and its
        # `_resident` handle are replaced by the typed `IvfShardRecord`). The
        # kept record is a dict filled from the received one exactly as the
        # snapshot model's instance dictionary was (`shard_model`: one
        # `dict.update`; `dict(...)` takes the same values and refuses the
        # same), so the fields read are the same.
        var state = py_call(builtin_types()[].t_dict, args[1])
        # The store step proves the image answers the partial search before
        # any round runs (before: its export probed by name).
        _ = ivf_ops_key(neighbor_binding(tables, "_mojolearn_ivf"))
        # A shard stored again under the same token replaces the old one,
        # whose prepared handle is released now (the replaced snapshot model
        # used to drop its `_resident` handle without releasing it).
        _ivf_shard_release(args[0])
        py_setitem(_ivf_shards(), args[0], state)
        return py_item(state, nk[].k_n_rows_)
    if operation == PARALLEL_SHARD_WORKER_OPN_IVF_SEARCH:
        return _ivf_partial(args[0], args[1], tables, context)
    var model = py_get(_snapshots(), args[0])
    if model is None:
        raise Error("RuntimeError: shard worker has no stored snapshot")
    if operation == PARALLEL_SHARD_WORKER_OPN_REFERENCE_QUERY:
        # (token, query rows, k): the stored block's k nearest, with distances.
        return neighbor_kneighbors(model, args[1], args[2], PythonObject(True), neighbor_binding(tables, "neighbors_base"), context)
    if operation != PARALLEL_SHARD_WORKER_OPN_QUERY_ROWS:
        raise Error("ValueError: unsupported native neighbor shard operation")
    var method = String(args[2])
    var kwargs = args[3]
    if py_type(kwargs) is not b[].t_dict:
        raise Error("TypeError: query keywords require an ordinary dict")
    var code = neighbor_method_code(method)
    var keys = py_call(b[].t_list, kwargs)
    for i in range(len(keys)):  # driver-loop: explicit query keyword admission
        var exact = py_type(keys[i]) is b[].t_str
        neighbor_keyword_admit(code, method, exact, String(keys[i]) if exact else String(""))
    var binding = PythonObject(None)
    if code != NEIGHBOR_METHOD_SCORE_SAMPLES:
        binding = neighbor_binding(tables, "neighbors_base")
    var result: PythonObject
    if code == NEIGHBOR_METHOD_KNEIGHBORS:
        result = neighbor_kneighbors(model, args[1], py_get(kwargs, nk[].k_n_neighbors),
            py_get(kwargs, nk[].k_return_distance, True), binding, context)
    elif code == NEIGHBOR_METHOD_RADIUS:
        result = _radius(model, args[1], kwargs, binding, tables, context)
    elif code == NEIGHBOR_METHOD_PREDICT_PROBA:
        result = _clf_predict_proba(model, binding, args[1], context)
    elif code == NEIGHBOR_METHOD_PREDICT and py_type(model) is py_item(tables, nk[].k_knr_class):
        result = _reg_predict(model, binding, args[1], context)
    elif code == NEIGHBOR_METHOD_PREDICT:
        result = _clf_predict(model, binding, args[1], context)
    elif code == NEIGHBOR_METHOD_SCORE_SAMPLES and py_type(model) is py_item(tables, nk[].k_kde_class):
        result = kde_public_scores(model, Python.tuple(neighbor_binding(tables, "neighbor_density"), args[1]), False,
            context)
    else:
        raise Error("ValueError: unsupported native neighbor query method")
    var diagnostics = Python.dict()
    var holder = py_get(py_fields(model), nk[].k__resident_holder, Python.dict())
    var names = Python.tuple("used_query_tile_", "n_candidate_distances_")
    for i in range(len(names)):  # small-loop(two query diagnostic fields)
        var name = names[i]
        if py_contains(holder, name):
            py_setitem(diagnostics, name, holder[name])
    return Python.tuple(result, diagnostics)


def _i32_vector(source: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    # The one integer admission (lane a1b: was labels_view, a serial strided
    # gather and labels_cast): one parallel read of the exporter's strides.
    return admit_ids(source, name, context, wide=False)


def parallel_ivf_admit(index: PythonObject, tables: PythonObject, context: PythonObject) raises -> PythonObject:
    var b = native_loaded_module("builtins")
    var nk = parallel_keys()
    if py_type(index) is not py_item(tables, nk[].k_ivf_class):
        raise Error("TypeError: requires mojolearn.IVFIndex")
    var fields = py_fields(index)
    if not py_contains(fields, nk[].k_list_data_) and not py_contains(fields, nk[].k__device_list_data):
        raise Error("ValueError: fit or load the index first")
    var mode = py_get(fields, nk[].k_numeric_mode)
    if mode is None or (py_type(mode) is b.str and String(mode) == ""):
        mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    var exact_mode = py_type(mode) is b.str
    neighbor_ivf_mode_admit(exact_mode, String(mode) if exact_mode else String(""))
    var metric = py_item(fields, nk[].k_metric)
    if py_type(metric) is not b.str and py_type(metric) is not b.int and py_type(metric) is not b.float:
        raise Error("TypeError: IVF metric requires an ordinary name or numeric code")
    neighbor_ivf_metric_admit(Int(py=_ivf_metric(fields, context)), Int(py=py_item(fields, nk[].k_metric_code_)))
    var names = Python.tuple("n_lists", "n_probes", "n_neighbors")
    for i in range(len(names)):  # small-loop(three integer parameters)
        if py_type(fields[names[i]]) is not b.int:
            raise Error("TypeError: " + String(names[i]) + " must be an int")
    neighbor_ivf_counts_admit(Int(py=py_item(fields, nk[].k_n_probes)), Int(py=py_item(fields, nk[].k_n_lists_)),
                              Int(py=py_item(fields, nk[].k_n_neighbors)))
    var binding = neighbor_binding(tables, "_mojolearn_ivf")
    # Lane AIDR (wave 6): `ivf_numeric_mode` from the IVF image's identity record (core/image_identity.mojo, no
    # allocation) when the module published one; else the optional entry by name, as before.
    var recorded_mode = image_identity_mode_of(binding, "ivf")
    if recorded_mode >= 0:
        neighbor_ivf_binding_admit(recorded_mode)
    else:
        var getter = knn_door(binding, "ivf_numeric_mode")
        if getter is not None:
            neighbor_ivf_binding_admit(Int(py=family_call(getter)))
    var n = Int(py=py_item(fields, nk[].k_n_rows_))
    var dim = Int(py=py_item(fields, nk[].k_n_features_in_))
    # THE IVF STATE (lane IVF): a device-built index's list vectors exported through the estimator's state
    # (bindings/ivf_held_door.mojo; the one export the old door made through the `_resident` tuple's handle,
    # not frozen, as before), recorded beside the owner's key so the index's next search keeps its state (the
    # old door rewrote the tuple's fifth key). Once per shard split of a device-built index.
    _ = ivf_held_materialize(fields, False, context)
    var data = py_item(fields, nk[].k_list_data_)
    var matrix = Int(py=data.ndim) == 2
    neighbor_ivf_data_admit(Int(py=data.ndim), Int(py=data.shape[0]) if matrix else -1, Int(py=data.shape[1]) if matrix else -1, n, dim)
    var ids = _i32_vector(py_item(fields, nk[].k_list_indices_), "list_indices_", context)
    var offsets = _i32_vector(py_item(fields, nk[].k_list_offsets_), "list_offsets_", context)
    neighbor_ivf_lists_admit(Int(py=ids.shape[0]), n, Int(py=offsets.shape[0]), Int(py=py_item(fields, nk[].k_n_lists_)))
    return Python.tuple(binding, ids, offsets)
