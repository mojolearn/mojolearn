# SPDX-License-Identifier: Apache-2.0
# HDBSCAN's public lifecycle: the operator of every public operation (UNPACK
# -> RUN -> PACK) and its PACK half: public output allocation, the per-model
# query record, and the returned objects. UNPACK is
# providers/python/hdbscan_public_lifecycle_pyapi_unpack.mojo; RUN is
# providers/python/hdbscan_public_lifecycle_run.mojo and the HDBSCAN member
# (hdbscan/hdbscan_member.mojo, lane L4d: the typed provider calls of
# core/hdbscan_query_api.mojo, entered with the GIL released by `_query`
# below); the fit is bindings/hdbscan_fit_boundary_pack.mojo `hdbscan_fit`.
from std.python import Python, PythonObject
from bindings.py_balanced import py_type, py_get, py_fields, py_item
from bindings.native_loaded_module_door import native_loaded_module
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.cluster_side_records_unpack import cluster_is_subclass, cluster_record_put, cluster_record_drop
from bindings.classical_validate_unpack import classical_check_x, classical_estimator_name
from bindings.native_array_view_pack import native_array_ndarray_view
from bindings.family_common_pack import family_array
from bindings.hdbscan_fit_boundary_unpack import _hdbscan_mode
from bindings.hdbscan_fit_boundary_pack import hdbscan_fit
from bindings.hdbscan_query_boundary_unpack import HdbscanQueryRecord
from std.python._cpython import GILReleased
from core.hdbscan_query_api import (
    HdbscanQueryRequest, HdbscanQueryPlan, HDBSCAN_QUERY_APPROXIMATE, HDBSCAN_QUERY_MEMBERSHIP,
    HDBSCAN_QUERY_ALL_POINTS,
)
from core.kmeans_variants_api import VariantsSpan
from core.member_abi import (
    MemberCall, MemberMatrix, member_call, member_new, member_free, MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM,
)
from hdbscan.hdbscan_member import (
    HDBSCAN_MEMBER_WORDS, HDB_QUERY_WORDS, HDB_QUERY_MEMBERSHIP, HDB_QUERY_ALL_POINTS, HDB_ROUTE_HOST,
    HDB_QUERY_PLAN_GIVEN,
)
from providers.python.estimator_binding_pyapi_door import estimator_binding
from providers.python.estimator_lifecycle_pyapi_unpack import estimator_outside, estimator_fit_begin, estimator_fit_end, estimator_fit_complete
from providers.python.estimator_tabular_boundary_pyapi_unpack import _target, _refusal
from providers.python.hdbscan_public_lifecycle_run import _query_slot, hdbscan_query_request
from providers.python.hdbscan_public_lifecycle_pyapi_unpack import (
    HdbscanQueryCall, hdbscan_initialize, hdbscan_query_unpack, hdbscan_query_unpack_storage,
    hdbscan_query_buffers, _admit, _record_key, _ADMIT_SLOT,
)
from bindings.operation_names_hdbscan import (
    HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_INITIALIZE, HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_BINDING,
    HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_FIT_PREDICT, HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_APPROXIMATE_PREDICT,
    HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_MEMBERSHIP_VECTOR, HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_ALL_POINTS_MEMBERSHIP_VECTORS)
from bindings.cluster_keys_unpack import cluster_keys
from providers.python.function_device_boundary_door import function_device_admit
from providers.python.device_route_boundary_door import device_request
from core.function_device_fitted import function_device_fitted


def _record(model: PythonObject, slot: String, key: PythonObject, binding: PythonObject,
            call: HdbscanQueryCall) raises:
    """Same weak-key/provider cache with typed counts and named pins, and
    (lane L4d) the member query state the record now owns (with the device
    image's fitted snapshot its first query took, lane vdf-misc4)."""
    var record = HdbscanQueryRecord(binding, call.provider, call.plan.copy(), call.dimensions(),
        call.raw, call.core, call.labels, call.parents, call.lambdas, call.deaths, call.clusters,
        call.children, call.indices, call.offsets, call.state)
    cluster_record_put(slot, model, key, PythonObject(alloc=record^))


def _span_words(mut words: Array[Float64, HDB_QUERY_WORDS], at: Int, span: VariantsSpan):
    words[at] = Float64(span.address)
    words[at + 1] = Float64(span.count)


def _query_words(mut words: Array[Float64, HDB_QUERY_WORDS], request: HdbscanQueryRequest):
    """The member query's words (hdbscan/hdbscan_member.mojo HDB_QUERY_WORDS), in the caller's frame (no heap
    allocation per query): the request's dimensions, its thirteen spans (address, count) in
    `HdbscanQueryBuffers` order, query rows and batch."""
    var d = request.dimensions.copy()
    var b = request.buffers.copy()
    words[0] = Float64(d.rows)
    words[1] = Float64(d.features)
    words[2] = Float64(d.edges)
    words[3] = Float64(d.condensed)
    words[4] = Float64(d.exemplars)
    words[5] = Float64(d.clusters)
    words[6] = Float64(d.neighbors)
    _span_words(words, 7, b.training)
    _span_words(words, 9, b.core_distances)
    _span_words(words, 11, b.labels)
    _span_words(words, 13, b.parents)
    _span_words(words, 15, b.lambdas)
    _span_words(words, 17, b.deaths)
    _span_words(words, 19, b.selected)
    _span_words(words, 21, b.index_into)
    _span_words(words, 23, b.exemplars)
    _span_words(words, 25, b.offsets)
    _span_words(words, 27, b.query)
    _span_words(words, 29, b.output)
    _span_words(words, 31, b.probabilities)
    words[33] = Float64(request.query_rows)
    words[34] = Float64(request.batch)


def _query(model: PythonObject, operation: Int, args: PythonObject, fields: PythonObject,
           binding: PythonObject, context: PythonObject, key: PythonObject) raises -> PythonObject:
    """approximate_predict, membership_vector or all_points_membership_vectors:
    UNPACK into `HdbscanQueryCall`, allocate the public output, build the
    typed request, one member call (the door's snapshot and provider calls,
    moved into hdbscan/hdbscan_member.mojo `_query`), publish. Same refusals
    in the same order and the same allocations at the same stages as the
    single body this replaced (`_inference`)."""
    var approximate = operation == HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_APPROXIMATE_PREDICT
    var call = HdbscanQueryCall()
    hdbscan_query_unpack(call, model, operation, args, fields, binding, context, key)
    var output = family_array(Python.tuple(call.nq), "<i4", context) if approximate else family_array(Python.tuple(call.nq, call.selected), "<f4", context)
    if not approximate and (call.selected == 0 or call.nq == 0):
        return output
    hdbscan_query_unpack_storage(call, model, operation, fields, binding, context)
    var probabilities = PythonObject(None)
    if approximate:
        probabilities = family_array(Python.tuple(call.nq), "<f4", context)
    var buffers = hdbscan_query_buffers(call, operation, output, probabilities)
    # RUN: typed request, one member call. Lane vdf-misc4: on the device image
    # the first query of a record's state takes the fitted arrays ONCE onto
    # the device (a snapshot the state owns, released with the record); later
    # queries read it in place.
    var request = hdbscan_query_request(call.dimensions(), buffers, call.nq, call.batch)
    var words = Array[Float64, HDB_QUERY_WORDS](fill=0.0)
    _query_words(words, request)
    # THE SNAPSHOTS UNDER THE GIL (audit lane XG, wave 6): on the host route the query plan's host copies (the
    # fitted arrays and the query rows, `HdbscanQueryState.capture`, whose contract is "the caller holds the GIL")
    # are taken here with the GIL held, as at f2ed0dbf1e (`hdbscan_query_run` built the plan before its release);
    # the member runs this plan (HDB_QUERY_PLAN_GIVEN). Its refusals (the request's shape checks) come before a
    # new state is minted, as the old door minted none. The device route copies nothing on a snapshot (unchanged).
    var kind = HDBSCAN_QUERY_APPROXIMATE
    if operation == HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_MEMBERSHIP_VECTOR:
        kind = HDBSCAN_QUERY_MEMBERSHIP
    elif not approximate:
        kind = HDBSCAN_QUERY_ALL_POINTS
    var host_route = (call.plan.route.flags & HDB_ROUTE_HOST) != 0
    var host_plans = List[HdbscanQueryPlan]()
    if host_route:
        host_plans.append(HdbscanQueryPlan(request, kind, True, 0))
    if not call.held:
        # A new query state for this record (NEW words of a query state are not read: zeros, kind 0).
        call.plan.params = List[Float64](length=HDBSCAN_MEMBER_WORDS, fill=0.0)
        var minted = member_new(call.plan)
        call.state = minted.state
        # The record keeps the plan without words: a held call copies it with no list to allocate.
        call.plan.params = List[Float64]()
    var member = MemberCall(call.plan.route, call.state)
    member.params = Int(words.unsafe_ptr())
    member.param_count = HDB_QUERY_WORDS
    var which = MEMBER_OP_PREDICT
    if operation == HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_MEMBERSHIP_VECTOR:
        which = MEMBER_OP_TRANSFORM
        member.block = HDB_QUERY_MEMBERSHIP
    elif not approximate:
        which = MEMBER_OP_TRANSFORM
        member.block = HDB_QUERY_ALL_POINTS
    if host_route:
        member.flags = HDB_QUERY_PLAN_GIVEN
        member.x = MemberMatrix(host_plans[0].address(), 1, 1)
    try:
        with GILReleased(Python()):
            _ = member_call(call.plan.member, which, member)
    except problem:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = output
        _ = probabilities
        if not call.held:
            # A state no record owns yet (the door's minted snapshot, released on failure).
            member_free(call.plan, member)
            call.state = 0
        _ = call.record  # the held record (owner of the state) through the call above, as below
        raise problem^
    _ = call.record  # the held record owns `call.state`: kept past the released call (obligation 1)
    _ = words
    _ = len(host_plans)  # the given plan's storage, read by the member call above
    if not call.held:
        try:
            _record(model, _query_slot(operation), key, binding, call)
        except problem:
            # No record took the state: free it here (the door's record never held its snapshot then).
            member_free(call.plan, member)
            raise problem^
    # Retain every input and output buffer owner through the final launch.
    _ = call^
    if approximate:
        return Python.tuple(output, probabilities)
    return output


# HDBSCAN has a device image and a CPU identical image (`_mojolearn_hdbscan`'s
# host route, the one HDBSCAN(device="cpu") runs).
comptime _HDBSCAN_HAS_GPU = True
comptime _HDBSCAN_HAS_CPU = True


def hdbscan_unknown_operation(operation: String) raises:
    """A `family_hdbscan_public_*` name the operation table does not hold
    (the shells pass table names only). The name chain had no refusal of
    its own (an unknown method ran the membership-vector query); the
    family door's unknown-operation text is raised instead."""
    raise Error("RuntimeError: unknown family operation " + operation)


def hdbscan_public_operation(model: PythonObject, operation: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`operation` is the leaf code of bindings/operation_names_hdbscan.mojo
    (lane bw2-cluster: it was the name, sliced to a method String per call
    and matched by up to nine compares; the fit name and the three query
    slot names were concatenated per call)."""
    classical_connect_numpy(context)
    var b = native_loaded_module("builtins")
    if py_type(args) is not b.tuple:
        raise Error("TypeError: HDBSCAN arguments require their native tuple")
    # Passive subclasses share the connected native owner: CPython's MRO
    # test (bindings/cluster_side_records.mojo), not a Python-level walk.
    var nk = cluster_keys()
    if not cluster_is_subclass(py_type(model), py_item(context, nk[].k_hdbscan_public_class)):
        raise Error("TypeError: HDBSCAN execution requires its connected class")
    if operation == HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_INITIALIZE:
        return hdbscan_initialize(model, args, context)
    var fitting = operation > HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_BINDING and operation <= HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_FIT_PREDICT
    var query = operation >= HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_APPROXIMATE_PREDICT
    if query:
        # The query function's `device` (lane vdf-misc), its last argument
        # item, admitted first in the shared words. A query runs where the
        # fitted clusterer lives (its own route, below); an explicit word that
        # disagrees with that side is refused before any work
        # (core/function_device_fitted.mojo). None is one identity compare.
        var word = args[len(args) - 1]
        if word is not None:
            var name = String("approximate_predict")
            if operation == HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_MEMBERSHIP_VECTOR:
                name = "membership_vector"
            elif operation == HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_ALL_POINTS_MEMBERSHIP_VECTORS:
                name = "all_points_membership_vectors"
            var device = function_device_admit(word, name, _HDBSCAN_HAS_GPU, _HDBSCAN_HAS_CPU, context, b)
            function_device_fitted(device, device_request(py_fields(model), b), name,
                                   classical_estimator_name(model))
    var key = _record_key(model, context) if query else PythonObject(None)
    var recorded = _admit(model, context, fitting, key)
    var fields = py_fields(model)
    if fitting:
        # A fit replaces the fitted state: release the old records now.
        cluster_record_drop(_ADMIT_SLOT, model)
        cluster_record_drop(_query_slot(HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_APPROXIMATE_PREDICT), model)
        cluster_record_drop(_query_slot(HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_MEMBERSHIP_VECTOR), model)
        cluster_record_drop(_query_slot(HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_ALL_POINTS_MEMBERSHIP_VECTORS), model)
    var binding = estimator_binding(model, "_mojolearn_hdbscan", context, False)
    if operation == HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_BINDING:
        _hdbscan_mode(model, binding, context)
        return binding
    if not fitting:
        var result = _query(model, operation, args, fields, binding, context, key)
        if query and not recorded:
            cluster_record_put(_ADMIT_SLOT, model, key, PythonObject(True))
        return result
    var name = classical_estimator_name(model)
    var x = classical_check_x(args[0], name, context)
    var rows = Int(py=x.shape[0])
    var columns = Int(py=x.shape[1])
    _target(args[1], rows, name, context)
    var depth = estimator_fit_begin(fields)
    var result = model
    try:
        # The fit's own operator (it was reached through the cluster fit
        # door's code dispatch with a Python tuple built per call).
        var labels = hdbscan_fit(model, binding, x, context)
        if operation == HDBSCAN_OPN_FAMILY_HDBSCAN_PUBLIC_FIT_PREDICT:
            result = labels
    except problem:
        var refused = _refusal(problem, True, depth > 0, rows, columns, name)
        raise refused^
    finally:
        estimator_fit_end(model, depth)
    estimator_fit_complete(model, args[0], False, context)
    if estimator_outside() and py_type(result) is py_item(context, nk[].k_array_class) and py_get(context, nk[].k_ndarray) is not None:
        return native_array_ndarray_view(result, context)
    return result
