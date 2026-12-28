# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEIGHBOR-SEARCH STACK UNIT of the split C library (sub-lane split-stack-nbr, round 3, 2026-12-08;
core/split_unit.mojo): neighbors/, x_neighbors/, x_ann/ and ivf/ compiled once, for every family unit that uses the
neighbor search (cluster, decomposition, kernel, stats, prepsel, metricsfn, meta). It serves no member family and no
function table: it answers HELLO and the stack's seams (core/seam_ids_nbr.mojo, range 300-349) with the direct
call, as the single library's seam modules (neighbors/seam_*.mojo, x_ann/seam_*.mojo) make it inline:
  - SEAM_NBR_ENTRY / SEAM_NBR_OPS_PUBLISHER: the stack's entry tables, once per route or function plan;
  - SEAM_NBR_KNN_* / SEAM_NBR_TRUST_EMBEDDED_KNN (neighbors/seam_knn.mojo): one whole exact k-NN search per call;
  - SEAM_NBR_IVF_GRAPH_* (x_ann/seam_graph.mojo): one whole IVF k-NN graph build per call.
Every seam is called once per route, plan, whole search or whole graph build: never per row, element or iteration.
Exports `mjunit_nbr_v1` only."""
from std.memory import bitcast
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_put_result, split_unit_fail, split_not_here,
    split_code_of,
)
from core.split_unit_names import SPLIT_UNIT_NBR
from core.seam_ids_nbr import (
    SEAM_NBR_ENTRY, SEAM_NBR_OPS_PUBLISHER,
    NBR_TABLE_XN_HOST, NBR_TABLE_XN_DEVICE, NBR_TABLE_ANN_HOST, NBR_TABLE_ANN_DEVICE,
    NBR_TABLE_NB_HOST, NBR_TABLE_NB_DEVICE, NBR_TABLE_IVF_HOST, NBR_TABLE_IVF_DEVICE, NBR_TABLE_OC_RESIDENT_DEVICE,
)
from core.member_route_rule import MEMBER_ROUTE_MODE
from svm.ocsvm_resident_api import OcResidentAPI
from x_neighbors.ocsvm_resident_native_device import OcDeviceResident
from x_neighbors.ocsvm_words import OCSVM_CLS2_RES
from x_neighbors.native_descriptor_host import xn_native_v1 as xn_native_host_v1
from x_neighbors.native_descriptor_device import xn_native_v1 as xn_native_device_v1
from x_ann.ops_entry_host import ann_ops_host_v1
from x_ann.ops_entry_device import ann_ops_device_v1
from neighbors.ops_entry_host import NEIGHBORS_OPS_HOST_API, neighbors_ops_host_v1
from neighbors.ops_entry_device import NEIGHBORS_OPS_DEVICE_API, neighbors_ops_device_v1
from ivf.ops_entry_host_build import ivf_ops_host_v1
from ivf.ops_entry_device import ivf_ops_device_v1
from max.gpu.host import DeviceBuffer, DeviceContext
from core.identity_trace import IdentityTrace
from core.seam_ids_nbr import (
    SEAM_NBR_KNN_SEARCH, SEAM_NBR_KNN_SEARCH_SLOT_QUERIES, SEAM_NBR_KNN_SELF_SEARCH_SLOT,
    SEAM_NBR_KNN_SELF_SEARCH_RESIDENT, SEAM_NBR_KNN_SEARCH_DEVICE_RESIDENT, SEAM_NBR_KNN_SELF_SEARCH_DEVICE_INDICES,
    SEAM_NBR_TRUST_EMBEDDED_KNN,
)
from neighbors.estimator import (
    knn_search, knn_search_slot_queries, knn_self_search_slot, knn_self_search_resident, knn_search_device_resident,
    knn_self_search_device_indices,
)
from neighbors.trust_knn_run import trust_embedded_knn
from core.seam_ids_nbr import SEAM_NBR_IVF_GRAPH_ENQUEUE, SEAM_NBR_IVF_GRAPH_HOST, SEAM_NBR_HOST_KNN_SEARCH
from neighbors.knn_host_predict import host_knn_search
from x_ann.cagra_fast_knn import ivf_graph_enqueue
from x_ann.host.knn_graph_host import ivf_graph_host

comptime _Ctx = MutPointer[DeviceContext, MutUntrackedOrigin]
comptime _F32Buf = MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin]
comptime _U32Buf = MutPointer[DeviceBuffer[DType.uint32], MutUntrackedOrigin]
comptime _Trace = MutPointer[IdentityTrace, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]


def _entry_code(table: Int) raises -> Int:
    # THE COLUMN GUARD (audit untangle-classical H, 2026-12-09): the device tables, the device publisher, the device
    # k-NN searches and the IVF graph enqueue are referenced only in a GPU build (`comptime if not
    # MEMBER_ROUTE_COLUMN_HOST`), as the single library's callers reference them only there
    # (cluster/member_route_rows_fam2d.mojo `_device_slots`, cluster/member_route_rows_p3nbr.mojo
    # `p3nbr_device_slots`, the device estimators). Unguarded, the host build of this unit elaborated their device
    # kernels with no accelerator target ("target 'unknown' is not supported by this build", as unit_linalg did).
    if table == NBR_TABLE_XN_HOST:
        return split_code_of(xn_native_host_v1)
    if table == NBR_TABLE_ANN_HOST:
        return split_code_of(ann_ops_host_v1)
    if table == NBR_TABLE_NB_HOST:
        return split_code_of(neighbors_ops_host_v1)
    if table == NBR_TABLE_IVF_HOST:
        return split_code_of(ivf_ops_host_v1)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if table == NBR_TABLE_XN_DEVICE:
            return split_code_of(xn_native_device_v1)
        if table == NBR_TABLE_ANN_DEVICE:
            return split_code_of(ann_ops_device_v1)
        if table == NBR_TABLE_NB_DEVICE:
            return split_code_of(neighbors_ops_device_v1)
        if table == NBR_TABLE_IVF_DEVICE:
            return split_code_of(ivf_ops_device_v1)
        # lane untangle2-map: OneClassSVM's resident solve, referenced exactly where the single library's
        # cluster/member_route_rows_fam2d.mojo `_device_slots` references it (`comptime if m == 0 and OCSVM_CLS2_RES`)
        comptime if MEMBER_ROUTE_MODE == 0 and OCSVM_CLS2_RES:
            if table == NBR_TABLE_OC_RESIDENT_DEVICE:
                return split_code_of(OcResidentAPI[OcDeviceResident].entry)
    raise split_not_here("nbr", "entry table " + String(table) + " on this library's column")


def _publisher(device: Int) raises -> Int:
    if device == 0:
        var api = NEIGHBORS_OPS_HOST_API.get_or_create_ptr()
        return Int(api[].entries.unsafe_ptr())
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise split_not_here("nbr", "the device neighbors publisher on the CPU column")
    else:
        var api = NEIGHBORS_OPS_DEVICE_API.get_or_create_ptr()
        return Int(api[].entries.unsafe_ptr())


def _knn_seam(seam: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    """The whole k-NN searches (neighbors/seam_knn.mojo; the layout is its split form's note): the direct call on the
    caller's context and buffers, read and written in place."""
    var ctx = _Ctx(unsafe_from_address=split_int(aa, na, 0))
    if seam == SEAM_NBR_KNN_SEARCH:
        split_put_result(result, knn_search(
            ctx[], _F32P(unsafe_from_address=split_int(pp, np, 1)), split_int(pp, np, 2),
            _F32P(unsafe_from_address=split_int(pp, np, 3)), split_int(pp, np, 4), split_int(pp, np, 5),
            split_int(pp, np, 6), _F32P(unsafe_from_address=split_int(pp, np, 7)),
            _U32P(unsafe_from_address=split_int(pp, np, 8)), split_int(pp, np, 9) != 0))
    elif seam == SEAM_NBR_KNN_SEARCH_SLOT_QUERIES:
        var index = _F32Buf(unsafe_from_address=split_int(aa, na, 1))
        var queries = _F32Buf(unsafe_from_address=split_int(aa, na, 2))
        var arg = _F32P(unsafe_from_address=split_int(aa, na, 3))[]
        var dist = _F32P(unsafe_from_address=split_int(pp, np, 5))
        var idx = _U32P(unsafe_from_address=split_int(pp, np, 6))
        if split_int(pp, np, 7) != 0:
            split_put_result(result, knn_search_slot_queries(
                ctx[], index[], split_int(pp, np, 1), queries[], split_int(pp, np, 2), split_int(pp, np, 3),
                split_int(pp, np, 4), dist, idx, metric=split_int(pp, np, 8), metric_arg=arg))
        else:
            split_put_result(result, knn_search_slot_queries(
                ctx[], index[], split_int(pp, np, 1), queries[], split_int(pp, np, 2), split_int(pp, np, 3),
                split_int(pp, np, 4), dist, idx))
    elif seam == SEAM_NBR_KNN_SELF_SEARCH_SLOT:
        var data = _F32Buf(unsafe_from_address=split_int(aa, na, 1))
        var arg = _F32P(unsafe_from_address=split_int(aa, na, 2))[]
        var dist = _F32P(unsafe_from_address=split_int(pp, np, 4))
        var idx = _U32P(unsafe_from_address=split_int(pp, np, 5))
        if split_int(pp, np, 6) != 0:
            split_put_result(result, knn_self_search_slot(
                ctx[], data[], split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3), dist, idx,
                metric=split_int(pp, np, 7), metric_arg=arg))
        else:
            split_put_result(result, knn_self_search_slot(
                ctx[], data[], split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3), dist, idx))
    elif seam == SEAM_NBR_KNN_SELF_SEARCH_RESIDENT:
        var trace = _Trace(unsafe_from_address=split_int(aa, na, 1))
        var data = _F32Buf(unsafe_from_address=split_int(aa, na, 2))
        var out_dist = _F32Buf(unsafe_from_address=split_int(aa, na, 3))
        var out_idx = _U32Buf(unsafe_from_address=split_int(aa, na, 4))
        split_put_result(result, knn_self_search_resident(
            ctx[], trace[], data[], split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3), out_dist[],
            out_idx[], split_int(pp, np, 4) != 0))
    elif seam == SEAM_NBR_KNN_SEARCH_DEVICE_RESIDENT:
        var trace = _Trace(unsafe_from_address=split_int(aa, na, 1))
        var index = _F32Buf(unsafe_from_address=split_int(aa, na, 2))
        var queries = _F32Buf(unsafe_from_address=split_int(aa, na, 3))
        var out_dist = _F32Buf(unsafe_from_address=split_int(aa, na, 4))
        var out_idx = _U32Buf(unsafe_from_address=split_int(aa, na, 5))
        if split_int(pp, np, 6) != 0:  # audit w1024a: the caller's metric
            split_put_result(result, knn_search_device_resident(
                ctx[], trace[], index[], split_int(pp, np, 1), queries[], split_int(pp, np, 2), split_int(pp, np, 3),
                split_int(pp, np, 4), out_dist[], out_idx[], metric=split_int(pp, np, 7),
                metric_arg=bitcast[DType.float32](UInt32(split_int(pp, np, 8)))))
        else:
            split_put_result(result, knn_search_device_resident(
                ctx[], trace[], index[], split_int(pp, np, 1), queries[], split_int(pp, np, 2), split_int(pp, np, 3),
                split_int(pp, np, 4), out_dist[], out_idx[], split_int(pp, np, 5) != 0))
    elif seam == SEAM_NBR_KNN_SELF_SEARCH_DEVICE_INDICES:
        var found = MutPointer[List[DeviceBuffer[DType.uint32]], MutUntrackedOrigin](
            unsafe_from_address=split_int(aa, na, 1))
        found[].append(knn_self_search_device_indices(
            ctx[], _F32P(unsafe_from_address=split_int(pp, np, 1)), split_int(pp, np, 2), split_int(pp, np, 3),
            split_int(pp, np, 4)))
    elif seam == SEAM_NBR_TRUST_EMBEDDED_KNN:
        var trace = _Trace(unsafe_from_address=split_int(aa, na, 1))
        var retained = MutPointer[List[DeviceBuffer[DType.uint32]], MutUntrackedOrigin](
            unsafe_from_address=split_int(aa, na, 2))
        trust_embedded_knn(
            ctx[], trace[], retained[], split_int(pp, np, 1) != 0, split_int(pp, np, 2),
            _F32P(unsafe_from_address=split_int(pp, np, 3)), split_int(pp, np, 4), split_int(pp, np, 5),
            split_int(pp, np, 6), _F32P(unsafe_from_address=split_int(pp, np, 7)),
            _U32P(unsafe_from_address=split_int(pp, np, 8)))
    else:
        raise split_not_here("nbr", "seam " + String(seam))


def _graph_seam(seam: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    """The whole IVF k-NN graph builds (x_ann/seam_graph.mojo; the layout is its split form's note)."""
    if seam == SEAM_NBR_IVF_GRAPH_ENQUEUE:
        # a GPU build only (THE COLUMN GUARD, `_entry_code`): the enqueue elaborates device kernels
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise split_not_here("nbr", "the device IVF graph build on the CPU column")
        else:
            var ctx = _Ctx(unsafe_from_address=split_int(aa, na, 0))
            var dx = _F32Buf(unsafe_from_address=split_int(aa, na, 1))
            var dnd = _F32Buf(unsafe_from_address=split_int(aa, na, 2))
            var dni = MutPointer[DeviceBuffer[DType.int32], MutUntrackedOrigin](
                unsafe_from_address=split_int(aa, na, 3))
            var built = ivf_graph_enqueue(ctx[], dx[], split_int(pp, np, 1), split_int(pp, np, 2),
                                          split_int(pp, np, 3), split_int(pp, np, 4), split_int(pp, np, 5),
                                          split_int(pp, np, 6), dnd[], dni[])
            split_put_result(result, 1 if built else 0)
    elif seam == SEAM_NBR_IVF_GRAPH_HOST:
        var built = ivf_graph_host(
            MutPointer[Float32, MutAnyOrigin](unsafe_from_address=split_int(pp, np, 1)), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4), split_int(pp, np, 5), split_int(pp, np, 6),
            split_int(pp, np, 7), MutPointer[Float32, MutAnyOrigin](unsafe_from_address=split_int(pp, np, 8)),
            MutPointer[Int32, MutAnyOrigin](unsafe_from_address=split_int(pp, np, 9)))
        split_put_result(result, 1 if built else 0)
    else:
        raise split_not_here("nbr", "seam " + String(seam))


def _host_knn_seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """The host column's whole k-NN search (neighbors/seam_knn.mojo `seam_host_knn_search`, seam 500; the layout is
    its split form's note): the direct call on the caller's Lists, read and written in place. Every column."""
    var index = MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
    var queries = MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
    var dist = MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
    var idx = MutPointer[List[UInt32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))
    var arg = _F32P(unsafe_from_address=split_int(aa, na, 4))[]
    host_knn_search(index[], split_int(pp, np, 1), queries[], split_int(pp, np, 2), split_int(pp, np, 3),
                    split_int(pp, np, 4), split_int(pp, np, 5), split_int(pp, np, 6) != 0, dist[], idx[], arg)


def _seam(aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    var seam = split_int(pp, np, 0)
    # audit2-seams (2026-12-09): the whole searches and graph builds (per fit / predict / transform / metric call)
    # before the entry tables (asked once per table per process: the front keeps them, SplitNbrEntries) and the
    # publisher (per Scrublet construction)
    if seam >= SEAM_NBR_KNN_SEARCH and seam <= SEAM_NBR_TRUST_EMBEDDED_KNN:
        # the device k-NN searches: a GPU build only (THE COLUMN GUARD, `_entry_code`)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise split_not_here("nbr", "the device k-NN search seam " + String(seam) + " on the CPU column")
        else:
            _knn_seam(seam, aa, na, pp, np, result)
    elif seam == SEAM_NBR_HOST_KNN_SEARCH:
        _host_knn_seam(aa, na, pp, np)
    elif seam == SEAM_NBR_IVF_GRAPH_ENQUEUE or seam == SEAM_NBR_IVF_GRAPH_HOST:
        _graph_seam(seam, aa, na, pp, np, result)
    elif seam == SEAM_NBR_ENTRY:
        split_put_result(result, _entry_code(split_int(pp, np, 1)))
    elif seam == SEAM_NBR_OPS_PUBLISHER:
        split_put_result(result, _publisher(split_int(pp, np, 1)))
    else:
        raise split_not_here("nbr", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams: first (every whole search); HELLO is once per process
        _seam(aa, na, pp, np, result)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NBR, aa, na)
    else:
        # a stack unit routes no family and no function table: the map never sends it a route question
        raise split_not_here("nbr", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_cluster import CLUSTER_GUARDS_OK


@export
def mjunit_nbr_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                  context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
