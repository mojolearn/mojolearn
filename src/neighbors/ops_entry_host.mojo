# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column of the neighbors operations table
(core/neighbors_entry_table.mojo): the host k-NN classifier and regressor
bodies (core/core_host_impl.mojo) the CPU binding's Python exports
(bindings/_mojolearn_core_host.mojo `knn_classify`, `knn_regress`) call, the
two radius passes, the host search, the host ball-cover search and the two
votes on merged neighbors.
The host binding has no resident index, so the resident operations and the
fold probe are refused here, as the absent exports were. The table entry is
called with the GIL already released by its caller.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.hostptr import f32_ptr, i32_ptr, u32_ptr
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from neighbors.neighbors_entry_table import (
    NB_OP_CLASSIFY, NB_OP_REGRESS, NB_CLASSIFY_FIXED, nb_ops_check_spans, nb_class_counts,
    NB_OP_RADIUS_COUNT, NB_OP_RADIUS_FILL,
    NB_OP_SEARCH, NB_OP_RBC_SEARCH, NB_OP_CLASSIFY_NEIGHBORS, NB_OP_REGRESS_NEIGHBORS,
    NB_CLASSIFY_NEIGHBORS_FIXED,
)
from neighbors.knn_host_impl import (  # lane untangle-front: was core/core_host_impl.mojo (moved unchanged)
    knn_classify_host, knn_regress_host, radius_neighbors_count_host, radius_neighbors_fill_host,
    knn_search_host, rbc_knn_search_host, knn_classify_neighbors_host, knn_regress_neighbors_host,
)
# lane radius-est-1
from neighbors.neighbors_entry_table import NB_OP_RADIUS_CLASSIFY, NB_OP_RADIUS_REGRESS
from neighbors.radius_vote import rn_request_from_words, radius_vote_host
# lane w709: the rows of a state with metric_params in its metric's space
from neighbors.neighbors_entry_table import NB_OP_METRIC_SPACE
from neighbors.metric_space import metric_space_host

#: The query tile the host entries report: the value of
#: bindings/_mojolearn_core_host.mojo `KNN_HOST_QUERY_TILE` (one query at a time).
comptime KNN_HOST_QUERY_TILE = 1


def nb_ops_host_run(operation: Int, a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin],
                    np: Int, f: MutPointer[Float64, MutUntrackedOrigin]) raises -> Int:
    if operation == NB_OP_CLASSIFY:
        var n_classes = nb_class_counts(p, NB_CLASSIFY_FIXED, np, p[unsafe_offset=5])
        # The query tile word (p[4]) is unread on the host, as in the export.
        knn_classify_host(
            a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], i32_ptr(a[unsafe_offset=3]), f32_ptr(a[unsafe_offset=4]), i32_ptr(a[unsafe_offset=5]),
            p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=5], p[unsafe_offset=6] != 0, n_classes, p[unsafe_offset=7], Float32(f[unsafe_offset=0]), p[unsafe_offset=8],
        )
        return KNN_HOST_QUERY_TILE
    if operation == NB_OP_REGRESS:
        knn_regress_host(
            a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], f32_ptr(a[unsafe_offset=3]), p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=5], p[unsafe_offset=6], Float32(f[unsafe_offset=0]), p[unsafe_offset=7],
        )
        return KNN_HOST_QUERY_TILE
    if operation == NB_OP_RADIUS_COUNT:
        # The export's body (bindings/_mojolearn_core_host.mojo
        # radius_neighbors_count_binding). The host pass returns no finite
        # word: the radius RUN scans a borrowed query on the host first.
        return radius_neighbors_count_host(a[unsafe_offset=0], a[unsafe_offset=1], i32_ptr(a[unsafe_offset=2]), p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], Float32(f[unsafe_offset=0]),
                                           p[unsafe_offset=3], Float32(f[unsafe_offset=1]))
    if operation == NB_OP_RADIUS_FILL:
        # The export's body (radius_neighbors_fill_binding): the id and
        # distance addresses are read only for a non-empty result.
        var capacity = p[unsafe_offset=3]
        return radius_neighbors_fill_host(a[unsafe_offset=0], a[unsafe_offset=1], i32_ptr(a[unsafe_offset=2]), a[unsafe_offset=3] if capacity > 0 else 0,
                                          a[unsafe_offset=4] if capacity > 0 else 0, p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], Float32(f[unsafe_offset=0]),
                                          capacity, p[unsafe_offset=4] != 0, p[unsafe_offset=5], Float32(f[unsafe_offset=1]))
    if operation == NB_OP_SEARCH:
        # The export's body (bindings/_mojolearn_core_host.mojo
        # knn_search_binding): the query tile word (p[5]) is unread on the host.
        knn_search_host(a[unsafe_offset=0], a[unsafe_offset=1], f32_ptr(a[unsafe_offset=2]), u32_ptr(a[unsafe_offset=3]), p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4] != 0,
                        p[unsafe_offset=6], Float32(f[unsafe_offset=0]))
        return KNN_HOST_QUERY_TILE
    if operation == NB_OP_RBC_SEARCH:
        # The export's body (rbc_knn_search_binding): the host computes every
        # candidate distance, and reports that count.
        rbc_knn_search_host(a[unsafe_offset=0], a[unsafe_offset=1], i32_ptr(a[unsafe_offset=2]), f32_ptr(a[unsafe_offset=3]), p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4],
                            Float32(f[unsafe_offset=0]))
        return p[unsafe_offset=1] * p[unsafe_offset=0]
    if operation == NB_OP_CLASSIFY_NEIGHBORS:
        # The export's body (knn_classify_neighbors_binding).
        var n_classes = nb_class_counts(p, NB_CLASSIFY_NEIGHBORS_FIXED, np, p[unsafe_offset=3])
        knn_classify_neighbors_host(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], i32_ptr(a[unsafe_offset=3]), f32_ptr(a[unsafe_offset=4]), i32_ptr(a[unsafe_offset=5]),
                                    p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4] != 0, n_classes, p[unsafe_offset=5])
        return 0
    if operation == NB_OP_REGRESS_NEIGHBORS:
        # The export's body (knn_regress_neighbors_binding).
        knn_regress_neighbors_host(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], f32_ptr(a[unsafe_offset=3]), p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4])
        return 0
    if operation == NB_OP_RADIUS_CLASSIFY or operation == NB_OP_RADIUS_REGRESS:
        # lane radius-est-1: the radius vote / average, the device's row bodies across every core
        var classify = operation == NB_OP_RADIUS_CLASSIFY
        radius_vote_host(rn_request_from_words(classify, a, p, np), classify)
        return 0
    if operation == NB_OP_METRIC_SPACE:
        # lane w709: metric_params' map of the rows, across every core
        return metric_space_host(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2])
    raise Error("neighbors ops: operation " + String(operation)
                + " needs a resident index or a device slot, which the CPU column does not keep")


def neighbors_ops_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        nb_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        var r = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)
        r[] = nb_ops_host_run(operation, a, p, np, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct NeighborsOpsHostAPI(Defaultable, Movable):
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(neighbors_ops_host_v1)


comptime _OPS_SLOT = "MojolearnNeighborsOpsHostIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnNeighborsOpsHostFastV1"
# The publisher identity of this image's table (its entry list's address).
comptime NEIGHBORS_OPS_HOST_API = SharedSlot[NeighborsOpsHostAPI, _OPS_SLOT]
