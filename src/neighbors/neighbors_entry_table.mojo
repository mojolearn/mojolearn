# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The neighbors operations table (lane calltable-cluster-neighbors,
2026-11-11): the k-NN entries of the base binding `_mojolearn` (device,
neighbors/ops_entry_device.mojo) and of its CPU column
`_mojolearn_core_host` (neighbors/ops_entry_host.mojo) as one
`NativeDescriptorCall` per image, dispatching on its operation id. The k-NN
owner (bindings/neighbors_knn_native.mojo) calls it with plain values
instead of the bindings' Python `knn_*` exports.

Modeled on core/solver_entry_table.mojo: the same core/entry_table.mojo
publication and lookup, separate slot names per tier and vendor. The key is
the `(mode, vendor)` an image records as its module attribute
`neighbors_native_key` when it publishes (vendor words 0 cpu, 1 metal,
2 cuda, 3 hip); the owner reads that attribute at UNPACK. Publication and
lookup are metadata operations with no independent numerical work to split.

Request layouts (a: addresses, p: Int words, f: Float64 words). The
classifier's p ends with `n_outputs` class counts.
  NB_OP_INDEX_PREPARE      a [index, status (0: none)]  p [n_index, n_features]       -> handle
  NB_OP_INDEX_RELEASE      a []  p [handle]                                           -> 0
  NB_OP_FOLD_READY         a []  p []                                                 -> 0 / 1
  NB_OP_CLASSIFY           a [index, queries, y, labels, proba, uniq]
                           p [n_index, n_queries, n_features, k, query_tile, n_outputs, want_proba,
                              metric, weights, n_classes...]  f [metric_arg]         -> query tile used
  NB_OP_REGRESS            a [index, queries, y, out]
                           p [n_index, n_queries, n_features, k, query_tile, n_outputs, metric, weights]
                           f [metric_arg]                                             -> query tile used
  NB_OP_CLASSIFY_RESIDENT  a [index, queries, y, labels, proba, uniq, status (0: none)]
                           p [handle, n_index, n_queries, n_features, k, query_tile, n_outputs, want_proba,
                              metric, weights, has_fold, fold_base, fold_rows, fold_index, n_classes...]
                           f [metric_arg]                                             -> query tile used
  NB_OP_REGRESS_RESIDENT   a [index, queries, y, out, status (0: none)]
                           p [handle, n_index, n_queries, n_features, k, query_tile, n_outputs, metric,
                              weights, has_fold, fold_base, fold_rows, fold_index]
                           f [metric_arg]                                             -> query tile used
The float word is rounded to Float32 by the entry, the same
`Float32(Float64(py=...))` rounding the Python exports apply, so the bits
are unchanged. The CPU column answers NB_OP_CLASSIFY, NB_OP_REGRESS, the
two radius passes, the search, the ball-cover search and the two votes on
merged neighbors (the host binding never had the resident entries); every
other operation is refused there.
"""
from core.entry_table import entry_table_publish, entry_table_read
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call

comptime NEIGHBORS_OPS_ABI = "mojolearn.neighbors.ops.v1"
comptime NB_OP_INDEX_PREPARE = 0
comptime NB_OP_INDEX_RELEASE = 1
comptime NB_OP_FOLD_READY = 2
comptime NB_OP_CLASSIFY = 3
comptime NB_OP_REGRESS = 4
comptime NB_OP_CLASSIFY_RESIDENT = 5
comptime NB_OP_REGRESS_RESIDENT = 6
# The two passes of a radius query (lane dw-neighbors, 2026-11-21): the bodies
# of the base bindings' `radius_neighbors_count` / `radius_neighbors_fill`
# exports, so the radius RUN (neighbors/radius_run.mojo) calls them with plain
# words and no Python list.
#   RADIUS_COUNT  a: index, queries, row starts (int32 [n_queries + 1]),
#                    finite status word (int32; 0 = none)
#                 p: n_index, n_queries, n_features, metric, cover
#                 f: radius, metric_arg            -> the edge count
#   RADIUS_FILL   a: index, queries, row starts, ids (int32), distances (float32)
#                 p: n_index, n_queries, n_features, nnz capacity, return_sqrt, metric, cover
#                 f: radius, metric_arg            -> the edge count found
# `cover` (lane w1343): 1 where the caller named the random ball cover. The CPU column compares every row without it; the
# GPU's pass is that cover either way. Above 1 (lane w1411) it is the address of n_index uint64 words that the caller lends both
# passes of one query: the count leaves every row's landmark there and the fill reads them, so that the distances from the rows
# to the landmarks are computed once a query.
comptime NB_OP_RADIUS_COUNT = 7
comptime NB_OP_RADIUS_FILL = 8
# The k-NN query and the vote on merged neighbors (lane dw-neighbors,
# 2026-11-21): the bodies of the base bindings' `knn_search`,
# `knn_search_resident`, `rbc_knn_search`, `knn_classify_neighbors` and
# `knn_regress_neighbors` exports, so the k-NN RUN
# (neighbors/neighbors_knn_run.mojo) calls them with plain words and no
# Python list.
#   SEARCH             a: index, queries, distances (float32 [nq * k]), ids (uint32 [nq * k])
#                      p: n_index, n_queries, n_features, k, return_sqrt, query_tile, metric
#                      f: metric_arg                -> the query tile that ran
#   SEARCH_RESIDENT    a: index, queries, distances, ids, finite status word (int32; 0 = none)
#                      p: handle, n_index, n_queries, n_features, k, return_sqrt, query_tile, metric
#                      f: metric_arg                -> the query tile that ran
#   RBC_SEARCH         a: index, queries, ids (int32 [nq * k], -1 unfilled), distances (float32)
#                      p: n_index, n_queries, n_features, k, metric
#                      f: metric_arg                -> candidate distances computed
#   CLASSIFY_NEIGHBORS a: distances, ids (uint32), y, labels, proba, uniq
#                      p: n_index, n_queries, k, n_outputs, want_proba, weights, n_classes...
#                      f: (none)                    -> 0
#   REGRESS_NEIGHBORS  a: distances, ids (uint32), y, out
#                      p: n_index, n_queries, k, n_outputs, weights
#                      f: (none)                    -> 0
# The CPU column answers all but SEARCH_RESIDENT (it keeps no resident index).
comptime NB_OP_SEARCH = 9
comptime NB_OP_SEARCH_RESIDENT = 10
comptime NB_OP_RBC_SEARCH = 11
comptime NB_OP_CLASSIFY_NEIGHBORS = 12
comptime NB_OP_REGRESS_NEIGHBORS = 13
#   INDEX_PREPARE_FOLD a: status (two host int32 words: finite, range)
#                      p: fold base id, base rows, fold index id (int64), n_index, n_features
#                      f: (none)                    -> handle (0: a flagged fold, nothing kept)
# Lane vdf-scope-cluster2a (2026-11-24): the resident index built from a
# model-selection fold on the device (the fold's rows of the resident base
# gathered into the index buffer, no host words); the device column only (the
# CPU column keeps no resident index and refuses it).
comptime NB_OP_INDEX_PREPARE_FOLD = 14
#: The fold prepare's sixth word (lane vdf2-tail): the metric's test of the index rows, made on the device once.
#: COSINE: the first all-zero row, kept with the resident index for every later cosine search plan (the host scan's
#: refusal, DEVIATION 553). JS: Jensen-Shannon's X >= 0 FIT refusal: a negative word sets the THIRD status word
#: (the caller then passes three int32 status words) and nothing is kept.
comptime NB_FOLD_TEST_NONE = 0
comptime NB_FOLD_TEST_COSINE = 1
comptime NB_FOLD_TEST_JS = 2
#   SEARCH_DEVICE      a: index, queries, distances (float32 [nq * k]), ids (uint32 [nq * k]): DEVICE addresses
#                         on the x_prep image's context (x_prep/store_slot.mojo `x_prep_ctx`), index and
#                         queries read only, distances and ids written and left there
#                      p: n_index, n_queries, n_features, k, return_sqrt
#                      f: (none)                    -> the query tile that ran
# Lane sc-scrublet-2 (2026-11-28): the exact L2 search of SEARCH (euclidean, or squared without the root) over
# rows already on the device with the result left on the device: the base binding's
# `knn_search_device_resident` (neighbors/estimator.mojo), the same plan, norms, search and (distance, index)
# order pass on the same words, every launch on the x_prep context, which owns the caller's buffers. The device
# column only (the CPU column refuses it with the other device-resident ids). Callers: the doublet detector's
# device fit (x_prep/scrublet_device.mojo); the neighbors family's lanes select it.
comptime NB_OP_SEARCH_DEVICE = 15
#   RADIUS_CLASSIFY    a: row starts (int32 [nq + 1]), ids (int64 [nnz]), distances (float32 [nnz]), codes (int32
#                         [n_outputs * n_index], the fit-time class index of each training row), labels (int32
#                         [nq * n_outputs]), proba (float32 blocks), counts (int32 [nq]), class values (int32, every
#                         output's), outlier values (int32 [n_outputs])
#                      p: n_index, n_queries, nnz, n_outputs, want_proba, weighted, skip_self, has_outlier, then
#                         n_classes per output, then outlier column per output (-1: not a class)
#                      f: (none)                    -> 0
#   RADIUS_REGRESS     a: row starts, ids, distances, targets (float32 [n_outputs * n_index]), out (float32
#                         [nq * n_outputs]), counts (int32 [nq])
#                      p: n_index, n_queries, nnz, n_outputs, weighted, skip_self
#                      f: (none)                    -> 0
# Lane radius-est-1 (2026-11-29): RadiusNeighborsClassifier / RadiusNeighborsRegressor over the CSR of the radius
# search the caller ran (neighbors/radius_vote.mojo), on both columns. Tested after every older id.
comptime NB_OP_RADIUS_CLASSIFY = 16
comptime NB_OP_RADIUS_REGRESS = 17
#   METRIC_SPACE       a: rows (float32 [n * d]), centre (float32 [d]), map (float32 [d], or [d * d] for a triangular
#                         one), moved rows (float32 [n * d], written)
#                      p: n, d, the map's kind (neighbors/metric_space.mojo MSPACE_*)
#                      f: (none)                    -> 1 when a moved value is not finite, else 0
# Lane w709: the rows of a state with metric_params moved into its metric's space, on both columns.
comptime NB_OP_METRIC_SPACE = 18
#   CODE_COUNTS        a: codes (int32 [n]; a hand-off slot's negative word too), counts (int32 [n_classes], written)
#                      p: n, n_classes
#                      f: (none)                    -> 0
# Lane w1090d: a radius classifier's outlier_label='most_frequent' fitted on codes that lie in a slot
# (cluster/neighbors_member.mojo `_most_frequent_there`). The device column only: codes on the host are counted there
# (neighbors/radius_vote.mojo `rn_most_frequent_code`).
comptime NB_OP_CODE_COUNTS = 19
# A SEARCH WITH THE FITTED ROWS SPLIT OVER SEVERAL DEVICES (lane w1139; bodies neighbors/shard_room_device.mojo; the driver
# binds each call's device to its thread). The device column only.
#   ROOM_OPEN          a: (none)
#                      p: parts, n_queries, k       -> the room's number, on the calling thread's device
#   ROOM_CLOSE         a: (none)
#                      p: room                      -> 0
#   SEARCH_ROOM        a: index, queries, finite status word (int32; 0 = none)
#                      p: handle, n_index, n_queries, n_features, k, query_tile, metric, room, part, the first of these
#                         queries in the room, the fitted row the part's row 0 is
#                      f: metric_arg                -> words of the answer that passed through host memory
#   FP_SEARCH_ROOM     a: queries, fitted rows (fingerprint rows: packed bytes, or float32 counts the caller has tested)
#                      p: n_queries, n_index, width, the fingerprint metric's word, k, room, part, the first query, the
#                         part's first fitted row
#                      f: (none)                    -> as SEARCH_ROOM
#   ROOM_MERGE         a: distances (float32 [nq * k]; 0 = none), ids (uint32 [nq * k]; 0 = none); both 0: the merged
#                         neighbours stay in the room for a vote
#                      p: room, metric
#   ROOM_CLASSIFY      a: y, labels, proba, uniq
#                      p: room, n_index, n_outputs, weights, want_proba, n_classes...
#   ROOM_REGRESS       a: y, out
#                      p: room, n_index, n_outputs, weights
#   ROW_STARTS_JOIN    a: the row blocks' row starts end to end (int32, each block's from 0), their lengths (int64 [blocks]),
#                         the joined row starts (int32, written)
#                      p: words of the first, blocks, words of the third
# The last joins radius_neighbors' row blocks answered on several devices (the one offset merge, model_selection's
# `msel_rebase_offsets_i32_device_run`).
comptime NB_OP_ROOM_OPEN = 20
comptime NB_OP_ROOM_CLOSE = 21
comptime NB_OP_SEARCH_ROOM = 22
comptime NB_OP_FP_SEARCH_ROOM = 23
comptime NB_OP_ROOM_MERGE = 24
comptime NB_OP_ROOM_CLASSIFY = 25
comptime NB_OP_ROOM_REGRESS = 26
comptime NB_OP_ROW_STARTS_JOIN = 27
comptime NB_OPERATION_COUNT = 28
#: The fixed p words before the room vote's class counts.
comptime NB_ROOM_CLASSIFY_FIXED = 5
#: The fixed p words before the radius classifier's per-output words.
comptime NB_RADIUS_CLASSIFY_FIXED = 8
#: The fixed p words before the classifier's class counts.
comptime NB_CLASSIFY_FIXED = 9
comptime NB_CLASSIFY_RESIDENT_FIXED = 14
#: The fixed p words before the neighbor vote's class counts.
comptime NB_CLASSIFY_NEIGHBORS_FIXED = 6


@fieldwise_init
struct NeighborsEntryKey(Copyable, Movable):
    var mode: Int
    var vendor: Int


def neighbors_vendor_word(vendor: StaticString) -> Int:
    """The table's vendor word for the string an image reports ("cpu" for
    the host image, `COMPILED_VENDOR` for the GPU one): 0 cpu, 1 metal,
    2 cuda, 3 hip, else -1 (publishes nothing)."""
    if vendor == "cpu":
        return 0
    if vendor == "metal":
        return 1
    if vendor == "cuda":
        return 2
    if vendor == "hip":
        return 3
    return -1


def nb_ops_check_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                       ff: Int, nf: Int, result: Int) raises:
    """Refuse a request whose spans do not match the operation's layout
    before any word is read (the classifiers' class-count tail is checked
    against n_outputs by the entry)."""
    if not result:
        raise Error("neighbors ops: null result word")
    if (na > 0 and not aa) or (np > 0 and not pp) or (nf > 0 and not ff) or na < 0 or np < 0 or nf < 0:
        raise Error("neighbors ops: null or invalid request span")
    var want_a: Int
    var want_p: Int
    var want_f: Int
    if operation == NB_OP_INDEX_PREPARE:
        want_a = 2
        want_p = 2
        want_f = 0
    elif operation == NB_OP_INDEX_RELEASE:
        want_a = 0
        want_p = 1
        want_f = 0
    elif operation == NB_OP_FOLD_READY:
        want_a = 0
        want_p = 0
        want_f = 0
    elif operation == NB_OP_INDEX_PREPARE_FOLD:
        want_a = 1
        want_p = 6
        want_f = 0
    elif operation == NB_OP_CLASSIFY:
        want_a = 6
        want_p = -1
        want_f = 1
        if np < NB_CLASSIFY_FIXED:
            raise Error("neighbors ops: classify needs at least " + String(NB_CLASSIFY_FIXED) + " words")
    elif operation == NB_OP_REGRESS:
        want_a = 4
        want_p = 8
        want_f = 1
    elif operation == NB_OP_CLASSIFY_RESIDENT:
        want_a = 7
        want_p = -1
        want_f = 1
        if np < NB_CLASSIFY_RESIDENT_FIXED:
            raise Error("neighbors ops: resident classify needs at least "
                        + String(NB_CLASSIFY_RESIDENT_FIXED) + " words")
    elif operation == NB_OP_REGRESS_RESIDENT:
        want_a = 5
        want_p = 13
        want_f = 1
    elif operation == NB_OP_RADIUS_COUNT:
        want_a = 4
        want_p = 5
        want_f = 2
    elif operation == NB_OP_RADIUS_FILL:
        want_a = 5
        want_p = 7
        want_f = 2
    elif operation == NB_OP_SEARCH:
        want_a = 4
        want_p = 7
        want_f = 1
    elif operation == NB_OP_SEARCH_RESIDENT:
        want_a = 5
        want_p = 8
        want_f = 1
    elif operation == NB_OP_RBC_SEARCH:
        want_a = 4
        want_p = 5
        want_f = 1
    elif operation == NB_OP_CLASSIFY_NEIGHBORS:
        want_a = 6
        want_p = -1
        want_f = 0
        if np < NB_CLASSIFY_NEIGHBORS_FIXED:
            raise Error("neighbors ops: classify neighbors needs at least "
                        + String(NB_CLASSIFY_NEIGHBORS_FIXED) + " words")
    elif operation == NB_OP_REGRESS_NEIGHBORS:
        want_a = 4
        want_p = 5
        want_f = 0
    elif operation == NB_OP_SEARCH_DEVICE:
        # lane sc-scrublet-2: last in the chain, so no existing id pays for it
        want_a = 4
        want_p = 5
        want_f = 0
    elif operation == NB_OP_RADIUS_CLASSIFY:
        # lane radius-est-1: after every older id
        want_a = 9
        want_p = -1
        want_f = 0
        if np < NB_RADIUS_CLASSIFY_FIXED or (np - NB_RADIUS_CLASSIFY_FIXED) % 2 != 0:
            raise Error("neighbors ops: radius classify needs " + String(NB_RADIUS_CLASSIFY_FIXED)
                        + " words and two per output")
    elif operation == NB_OP_RADIUS_REGRESS:
        want_a = 6
        want_p = 6
        want_f = 0
    elif operation == NB_OP_METRIC_SPACE:
        # lane w709: after every older id
        want_a = 4
        want_p = 3
        want_f = 0
    elif operation == NB_OP_CODE_COUNTS:
        want_a = 2
        want_p = 2
        want_f = 0
    elif operation == NB_OP_ROOM_OPEN:
        # lane w1139: the room operations, after every older id
        want_a = 0
        want_p = 3
        want_f = 0
    elif operation == NB_OP_ROOM_CLOSE:
        want_a = 0
        want_p = 1
        want_f = 0
    elif operation == NB_OP_SEARCH_ROOM:
        want_a = 3
        want_p = 11
        want_f = 1
    elif operation == NB_OP_FP_SEARCH_ROOM:
        want_a = 2
        want_p = 9
        want_f = 0
    elif operation == NB_OP_ROOM_MERGE:
        want_a = 2
        want_p = 2
        want_f = 0
    elif operation == NB_OP_ROOM_CLASSIFY:
        want_a = 4
        want_p = -1
        want_f = 0
        if np < NB_ROOM_CLASSIFY_FIXED:
            raise Error("neighbors ops: a room's vote needs at least " + String(NB_ROOM_CLASSIFY_FIXED) + " words")
    elif operation == NB_OP_ROOM_REGRESS:
        want_a = 2
        want_p = 4
        want_f = 0
    elif operation == NB_OP_ROW_STARTS_JOIN:
        want_a = 3
        want_p = 3
        want_f = 0
    else:
        raise Error("neighbors ops: unknown operation " + String(operation))
    if na != want_a or (want_p >= 0 and np != want_p) or nf != want_f:
        raise Error("neighbors ops: request spans differ from operation " + String(operation))


def nb_class_counts(p: MutPointer[Int, MutUntrackedOrigin], first: Int, np: Int, n_outputs: Int) raises -> List[Int]:
    """The classifier's `n_outputs` class counts at p[first:], refused when
    the tail length differs (the exports' "7 + n_outputs" refusal)."""
    if n_outputs < 0 or np != first + n_outputs:
        raise Error("knn_classify: params must hold " + String(first) + " + n_outputs ("
                    + String(first + n_outputs) + ") values, got " + String(np))
    var counts = List[Int](capacity=n_outputs)
    for i in range(n_outputs):  # small-loop(no: model outputs, one class count each): parameter list, not data
        counts.append(p[unsafe_offset=first + i])
    return counts^


def nb_status_word(address: Int) raises -> Int:
    """`_dist_status`'s check: 0, or a positive int32-aligned address."""
    if address < 0 or address % 4 != 0:
        raise Error("knn: the status address must be a positive int32-aligned address")
    return address


def nb_fold_words(has_fold: Int, base: Int, rows: Int, index: Int, status: Int) raises -> Tuple[Int, Int, Int]:
    """`_dist_fold`'s check: `(-1, 0, -1)` when no fold is asked."""
    if has_fold == 0:
        return (-1, 0, -1)
    if base < 0 or rows < 1 or index < 0:
        raise Error("knn: a fold needs a resident base id, its row count and an index id")
    if status == 0:
        raise Error("knn: a fold needs the status words' address")
    return (base, rows, index)


def neighbors_ops_publish(key: NeighborsEntryKey, publisher: Int, entry: NativeDescriptorCall) raises:
    var schemas: List[String] = [String(NEIGHBORS_OPS_ABI)]
    var operations: List[Int] = [NB_OPERATION_COUNT]
    var entries: List[NativeDescriptorCall] = [entry]
    if key.mode == 1 and key.vendor == 0:
        entry_table_publish["MojolearnEntriesNeighborsOpsIdenticalCPUV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 0:
        entry_table_publish["MojolearnEntriesNeighborsOpsFastCPUV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 1:
        entry_table_publish["MojolearnEntriesNeighborsOpsIdenticalMetalV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 1:
        entry_table_publish["MojolearnEntriesNeighborsOpsFastMetalV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 2:
        entry_table_publish["MojolearnEntriesNeighborsOpsIdenticalCUDAV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 2:
        entry_table_publish["MojolearnEntriesNeighborsOpsFastCUDAV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 3:
        entry_table_publish["MojolearnEntriesNeighborsOpsIdenticalHIPV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 3:
        entry_table_publish["MojolearnEntriesNeighborsOpsFastHIPV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    else:
        raise Error("native neighbors ops: unsupported execution key")
    _ = schemas
    _ = operations
    _ = entries


def neighbors_ops_entry(key: NeighborsEntryKey) raises -> NativeDescriptorCall:
    var schema = String(NEIGHBORS_OPS_ABI)
    if key.mode == 1 and key.vendor == 0:
        return entry_table_read["MojolearnEntriesNeighborsOpsIdenticalCPUV1"](key.mode, key.vendor, 0, schema, NB_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 0:
        return entry_table_read["MojolearnEntriesNeighborsOpsFastCPUV1"](key.mode, key.vendor, 0, schema, NB_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 1:
        return entry_table_read["MojolearnEntriesNeighborsOpsIdenticalMetalV1"](key.mode, key.vendor, 0, schema, NB_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 1:
        return entry_table_read["MojolearnEntriesNeighborsOpsFastMetalV1"](key.mode, key.vendor, 0, schema, NB_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 2:
        return entry_table_read["MojolearnEntriesNeighborsOpsIdenticalCUDAV1"](key.mode, key.vendor, 0, schema, NB_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 2:
        return entry_table_read["MojolearnEntriesNeighborsOpsFastCUDAV1"](key.mode, key.vendor, 0, schema, NB_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 3:
        return entry_table_read["MojolearnEntriesNeighborsOpsIdenticalHIPV1"](key.mode, key.vendor, 0, schema, NB_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 3:
        return entry_table_read["MojolearnEntriesNeighborsOpsFastHIPV1"](key.mode, key.vendor, 0, schema, NB_OPERATION_COUNT)
    raise Error("native neighbors ops: unsupported execution key")


# ---------------------------------------------------------------- typed calls
# Each call is synchronous; the caller keeps every addressed buffer alive
# until it returns and releases the GIL around it.


def nb_index_prepare_call(entry: NativeDescriptorCall, index: Int, status: Int, n_index: Int,
                          n_features: Int) raises -> Int:
    var addresses: List[Int] = [index, status]
    var ints: List[Int] = [n_index, n_features]
    var floats = List[Float64]()
    return native_descriptor_call(entry, NB_OP_INDEX_PREPARE, addresses, ints, floats)


def nb_index_prepare_fold_call(entry: NativeDescriptorCall, status: Int, fold: NbFold, n_index: Int,
                               n_features: Int, metric_test: Int) raises -> Int:
    """NB_OP_INDEX_PREPARE_FOLD: the resident index of fold rows `fold.index`
    of the resident base `fold.base` (`fold.rows` rows), gathered on the
    device; `status` two host int32 words (finite, range), handle 0 when
    either is set. `metric_test` (lane vdf2-tail, the sixth word): NB_FOLD_TEST_*
    (the cosine zero-row test kept with the index; the Jensen-Shannon sign
    test into a third status word, handle 0 when it is set)."""
    if metric_test < NB_FOLD_TEST_NONE or metric_test > NB_FOLD_TEST_JS:
        raise Error("knn: unknown fold metric test " + String(metric_test))
    var addresses: List[Int] = [status]
    var ints: List[Int] = [fold.base, fold.rows, fold.index, n_index, n_features, metric_test]
    var floats = List[Float64]()
    return native_descriptor_call(entry, NB_OP_INDEX_PREPARE_FOLD, addresses, ints, floats)


def nb_metric_space_call(entry: NativeDescriptorCall, x: Int, centre: Int, map_words: Int, dst: Int, rows: Int,
                         features: Int, kind: Int) raises -> Int:
    """NB_OP_METRIC_SPACE: `rows` rows at `x` moved into the metric's space at `dst`; 1 when one overflowed float32."""
    var addresses: List[Int] = [x, centre, map_words, dst]
    var ints: List[Int] = [rows, features, kind]
    var floats = List[Float64]()
    return native_descriptor_call(entry, NB_OP_METRIC_SPACE, addresses, ints, floats)


def nb_code_counts_call(entry: NativeDescriptorCall, codes: Int, counts: Int, n: Int, n_classes: Int) raises:
    """NB_OP_CODE_COUNTS: the rows of each class among the `n` codes at `codes`, into `n_classes` int32 words."""
    var addresses: List[Int] = [codes, counts]
    var ints: List[Int] = [n, n_classes]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, NB_OP_CODE_COUNTS, addresses, ints, floats)


def nb_index_release_call(entry: NativeDescriptorCall, handle: Int) raises:
    var addresses = List[Int]()
    var ints: List[Int] = [handle]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, NB_OP_INDEX_RELEASE, addresses, ints, floats)


def nb_fold_ready_call(entry: NativeDescriptorCall) raises -> Bool:
    var addresses = List[Int]()
    var ints = List[Int]()
    var floats = List[Float64]()
    return native_descriptor_call(entry, NB_OP_FOLD_READY, addresses, ints, floats) != 0


def nb_classify_call(entry: NativeDescriptorCall, index: Int, queries: Int, y: Int, labels: Int, proba: Int,
                     uniq: Int, n_index: Int, n_queries: Int, n_features: Int, k: Int, query_tile: Int,
                     want_proba: Bool, n_classes: List[Int], metric: Int, metric_arg: Float64,
                     weights: Int) raises -> Int:
    var addresses: List[Int] = [index, queries, y, labels, proba, uniq]
    var ints: List[Int] = [n_index, n_queries, n_features, k, query_tile, len(n_classes), Int(want_proba),
                           metric, weights]
    for i in range(len(n_classes)):  # small-loop(no: model outputs, one class count each): parameter list, not data
        ints.append(n_classes[i])
    var floats: List[Float64] = [metric_arg]
    return native_descriptor_call(entry, NB_OP_CLASSIFY, addresses, ints, floats)


def nb_regress_call(entry: NativeDescriptorCall, index: Int, queries: Int, y: Int, dst: Int, n_index: Int,
                    n_queries: Int, n_features: Int, k: Int, query_tile: Int, n_outputs: Int, metric: Int,
                    metric_arg: Float64, weights: Int) raises -> Int:
    var addresses: List[Int] = [index, queries, y, dst]
    var ints: List[Int] = [n_index, n_queries, n_features, k, query_tile, n_outputs, metric, weights]
    var floats: List[Float64] = [metric_arg]
    return native_descriptor_call(entry, NB_OP_REGRESS, addresses, ints, floats)


@fieldwise_init
struct NbFold(Copyable, Movable):
    """A model-selection fold the resident entry gathers on the device
    (`has_fold` 0: the queries are host words)."""
    var has_fold: Int
    var base: Int
    var rows: Int
    var index: Int

    @staticmethod
    def none() -> NbFold:
        return NbFold(0, -1, 0, -1)


def nb_classify_resident_call(entry: NativeDescriptorCall, handle: Int, index: Int, queries: Int, y: Int,
                              labels: Int, proba: Int, uniq: Int, status: Int, n_index: Int, n_queries: Int,
                              n_features: Int, k: Int, query_tile: Int, want_proba: Bool, n_classes: List[Int],
                              metric: Int, metric_arg: Float64, weights: Int, fold: NbFold) raises -> Int:
    var addresses: List[Int] = [index, queries, y, labels, proba, uniq, status]
    var ints: List[Int] = [handle, n_index, n_queries, n_features, k, query_tile, len(n_classes), Int(want_proba),
                           metric, weights, fold.has_fold, fold.base, fold.rows, fold.index]
    for i in range(len(n_classes)):  # small-loop(no: model outputs, one class count each): parameter list, not data
        ints.append(n_classes[i])
    var floats: List[Float64] = [metric_arg]
    return native_descriptor_call(entry, NB_OP_CLASSIFY_RESIDENT, addresses, ints, floats)


def nb_regress_resident_call(entry: NativeDescriptorCall, handle: Int, index: Int, queries: Int, y: Int,
                             dst: Int, status: Int, n_index: Int, n_queries: Int, n_features: Int, k: Int,
                             query_tile: Int, n_outputs: Int, metric: Int, metric_arg: Float64, weights: Int,
                             fold: NbFold) raises -> Int:
    var addresses: List[Int] = [index, queries, y, dst, status]
    var ints: List[Int] = [handle, n_index, n_queries, n_features, k, query_tile, n_outputs, metric, weights,
                           fold.has_fold, fold.base, fold.rows, fold.index]
    var floats: List[Float64] = [metric_arg]
    return native_descriptor_call(entry, NB_OP_REGRESS_RESIDENT, addresses, ints, floats)


def nb_radius_count_call(entry: NativeDescriptorCall, index: Int, queries: Int, row_starts: Int, status: Int,
                         n_index: Int, n_queries: Int, n_features: Int, metric: Int,
                         radius: Float64, metric_arg: Float64, cover: Int = 0) raises -> Int:
    var addresses: List[Int] = [index, queries, row_starts, status]
    var ints: List[Int] = [n_index, n_queries, n_features, metric, cover]
    var floats: List[Float64] = [radius, metric_arg]
    return native_descriptor_call(entry, NB_OP_RADIUS_COUNT, addresses, ints, floats)


def nb_radius_fill_call(entry: NativeDescriptorCall, index: Int, queries: Int, row_starts: Int, ids: Int,
                        distances: Int, n_index: Int, n_queries: Int, n_features: Int, capacity: Int,
                        metric: Int, radius: Float64, metric_arg: Float64, cover: Int = 0) raises -> Int:
    var addresses: List[Int] = [index, queries, row_starts, ids, distances]
    var ints: List[Int] = [n_index, n_queries, n_features, capacity, 1, metric, cover]
    var floats: List[Float64] = [radius, metric_arg]
    return native_descriptor_call(entry, NB_OP_RADIUS_FILL, addresses, ints, floats)


def nb_search_call(entry: NativeDescriptorCall, index: Int, queries: Int, distances: Int, ids: Int,
                   n_index: Int, n_queries: Int, n_features: Int, k: Int, return_sqrt: Bool, query_tile: Int,
                   metric: Int, metric_arg: Float64) raises -> Int:
    var addresses: List[Int] = [index, queries, distances, ids]
    var ints: List[Int] = [n_index, n_queries, n_features, k, Int(return_sqrt), query_tile, metric]
    var floats: List[Float64] = [metric_arg]
    return native_descriptor_call(entry, NB_OP_SEARCH, addresses, ints, floats)


def nb_search_device_call(entry: NativeDescriptorCall, index: Int, queries: Int, distances: Int, ids: Int,
                          n_index: Int, n_queries: Int, n_features: Int, k: Int, return_sqrt: Bool) raises -> Int:
    """NB_OP_SEARCH_DEVICE: every address a device address on the x_prep context (layout above)."""
    var addresses: List[Int] = [index, queries, distances, ids]
    var ints: List[Int] = [n_index, n_queries, n_features, k, Int(return_sqrt)]
    var floats = List[Float64]()
    return native_descriptor_call(entry, NB_OP_SEARCH_DEVICE, addresses, ints, floats)


def nb_search_resident_call(entry: NativeDescriptorCall, handle: Int, index: Int, queries: Int, distances: Int,
                            ids: Int, status: Int, n_index: Int, n_queries: Int, n_features: Int, k: Int,
                            return_sqrt: Bool, query_tile: Int, metric: Int, metric_arg: Float64) raises -> Int:
    var addresses: List[Int] = [index, queries, distances, ids, status]
    var ints: List[Int] = [handle, n_index, n_queries, n_features, k, Int(return_sqrt), query_tile, metric]
    var floats: List[Float64] = [metric_arg]
    return native_descriptor_call(entry, NB_OP_SEARCH_RESIDENT, addresses, ints, floats)


def nb_rbc_search_call(entry: NativeDescriptorCall, index: Int, queries: Int, ids: Int, distances: Int,
                       n_index: Int, n_queries: Int, n_features: Int, k: Int, metric: Int,
                       metric_arg: Float64) raises -> Int:
    var addresses: List[Int] = [index, queries, ids, distances]
    var ints: List[Int] = [n_index, n_queries, n_features, k, metric]
    var floats: List[Float64] = [metric_arg]
    return native_descriptor_call(entry, NB_OP_RBC_SEARCH, addresses, ints, floats)


@fieldwise_init
struct NbRoomPlace(Copyable, Movable):
    """Where a part's answer goes in the room of a search over several devices: the room's number, the part, the first of
    the queries in the room, and the fitted row the part's row 0 is."""
    var room: Int
    var part: Int
    var first: Int
    var base: Int


def nb_room_open_call(entry: NativeDescriptorCall, parts: Int, n_queries: Int, k: Int) raises -> Int:
    var addresses = List[Int]()
    var ints: List[Int] = [parts, n_queries, k]
    var floats = List[Float64]()
    return native_descriptor_call(entry, NB_OP_ROOM_OPEN, addresses, ints, floats)


def nb_room_close_call(entry: NativeDescriptorCall, room: Int) raises:
    var addresses = List[Int]()
    var ints: List[Int] = [room]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, NB_OP_ROOM_CLOSE, addresses, ints, floats)


def nb_search_room_call(entry: NativeDescriptorCall, handle: Int, index: Int, queries: Int, status: Int, n_index: Int,
                        n_queries: Int, n_features: Int, k: Int, query_tile: Int, metric: Int, metric_arg: Float64,
                        into: NbRoomPlace) raises -> Int:
    var addresses: List[Int] = [index, queries, status]
    var ints: List[Int] = [handle, n_index, n_queries, n_features, k, query_tile, metric, into.room, into.part,
                           into.first, into.base]
    var floats: List[Float64] = [metric_arg]
    return native_descriptor_call(entry, NB_OP_SEARCH_ROOM, addresses, ints, floats)


def nb_fp_search_room_call(entry: NativeDescriptorCall, queries: Int, index: Int, n_queries: Int, n_index: Int, width: Int,
                           metric: Int, k: Int, into: NbRoomPlace) raises -> Int:
    var addresses: List[Int] = [queries, index]
    var ints: List[Int] = [n_queries, n_index, width, metric, k, into.room, into.part, into.first, into.base]
    var floats = List[Float64]()
    return native_descriptor_call(entry, NB_OP_FP_SEARCH_ROOM, addresses, ints, floats)


def nb_room_merge_call(entry: NativeDescriptorCall, room: Int, metric: Int, distances: Int, ids: Int) raises:
    var addresses: List[Int] = [distances, ids]
    var ints: List[Int] = [room, metric]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, NB_OP_ROOM_MERGE, addresses, ints, floats)


def nb_room_classify_call(entry: NativeDescriptorCall, room: Int, y: Int, labels: Int, proba: Int, uniq: Int,
                          n_index: Int, want_proba: Bool, n_classes: List[Int], weights: Int) raises:
    var addresses: List[Int] = [y, labels, proba, uniq]
    var ints: List[Int] = [room, n_index, len(n_classes), weights, Int(want_proba)]
    for i in range(len(n_classes)):  # small-loop(no: model outputs, one class count each): parameter list, not data
        ints.append(n_classes[i])
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, NB_OP_ROOM_CLASSIFY, addresses, ints, floats)


def nb_room_regress_call(entry: NativeDescriptorCall, room: Int, y: Int, dst: Int, n_index: Int, n_outputs: Int,
                         weights: Int) raises:
    var addresses: List[Int] = [y, dst]
    var ints: List[Int] = [room, n_index, n_outputs, weights]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, NB_OP_ROOM_REGRESS, addresses, ints, floats)


def nb_row_starts_join_call(entry: NativeDescriptorCall, raw: Int, n_raw: Int, lengths: Int, blocks: Int, dst: Int,
                            n_dst: Int) raises:
    var addresses: List[Int] = [raw, lengths, dst]
    var ints: List[Int] = [n_raw, blocks, n_dst]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, NB_OP_ROW_STARTS_JOIN, addresses, ints, floats)


def nb_classify_neighbors_call(entry: NativeDescriptorCall, distances: Int, ids: Int, y: Int, labels: Int,
                               proba: Int, uniq: Int, n_index: Int, n_queries: Int, k: Int, want_proba: Bool,
                               n_classes: List[Int], weights: Int) raises:
    var addresses: List[Int] = [distances, ids, y, labels, proba, uniq]
    var ints: List[Int] = [n_index, n_queries, k, len(n_classes), Int(want_proba), weights]
    for i in range(len(n_classes)):  # small-loop(no: model outputs, one class count each): parameter list, not data
        ints.append(n_classes[i])
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, NB_OP_CLASSIFY_NEIGHBORS, addresses, ints, floats)


def nb_regress_neighbors_call(entry: NativeDescriptorCall, distances: Int, ids: Int, y: Int, dst: Int,
                              n_index: Int, n_queries: Int, k: Int, n_outputs: Int, weights: Int) raises:
    var addresses: List[Int] = [distances, ids, y, dst]
    var ints: List[Int] = [n_index, n_queries, k, n_outputs, weights]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, NB_OP_REGRESS_NEIGHBORS, addresses, ints, floats)
