# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTER LABEL-PAIR METRICS TABLE (lane mf-cluster5, 2026-11-23): the
entries of the metrics binding `_mojolearn_metrics` (device column,
metrics/cluster_entry_device.mojo) and of its CPU column
`_mojolearn_metrics_host` (metrics/host/cluster_entry_host.mojo) for
`rand_score`, `adjusted_rand_score`, `mutual_info_score`,
`homogeneity_score`, `completeness_score`, `v_measure_score`,
`fowlkes_mallows_score` and `homogeneity_completeness_v_measure`, as ONE
`NativeDescriptorCall` per image dispatching on its operation id. Each image
runs the SAME body its Python export runs (the export now calls it too), so
the GPU image keeps its device kernels and the host image its oracle loops:
two routes of one entry, no kernel swapped.

Callers: the public doors (bindings/mcls_cluster_door.mojo: UNPACK reads the
labels and the image's key `metrics_cluster_key = (mode, vendor)`, then the
typed RUN below with the GIL released) and the search scorers' RUN
(core/msel_scorer_run.mojo, over the entry its UNPACK resolved once per
admission). Publication and lookup are metadata operations, modeled on
core/neighbors_entry_table_umap.mojo (the same core/entry_table.mojo slots,
one per tier and vendor: 0 cpu, 1 metal, 2 cuda, 3 hip).

Request layout of every operation (a: addresses, p: Int words, f: Float64):
  a [labels_true, labels_pred, result (float64 words: 1, or 3 for CLUSTER_OP_HCV)]
  p [n, lower_class_range, upper_class_range]   (rand / adjusted rand: raw
                                                 labels; the range words unread)
  f [beta]                                       (v_measure / hcv; unread otherwise)
The entry answers the number of float64 words it wrote. No Python.

CLUSTER_OP_SILHOUETTE (lane typed-core-L8, wave 4d: silhouette_score and
silhouette_samples' host-input route; the body of the binding's
`silhouette` export, which now calls it too) has its own layout:
  a [X (rows x cols float32, row-major), labels (rows int32 codes in [0, k)),
     scores out (rows float32), mean out (one float64)]
  p [rows, cols, k, chunk, metric, aux] (the metric's word and its number: metrics/silhouette_cells.mojo)
  f [unread]
CLUSTER_OP_ENTROPY (wave 4f): a [labels (n int32), 0, result (one float64)], p [n, lower, upper]: nats.
CLUSTER_OP_KL_DIVERGENCE: a [P (n float32), Q (n float32), result], p [n, 0, 0]: the float32 answer widened.
CLUSTER_OP_TRUSTWORTHINESS: a [X (n x m float32), X_embedded (n x d float32), result],
  p [n, m, d, n_neighbors, batch_size, 1 when X is the n x n distances (a CPU library's entry) else 0].
CLUSTER_OP_ROC_AUC: a [flags (n int32 0/1), scores (n float32), out (one float64)], p [n, 0, 0]; answers 1.
CLUSTER_OP_PR_CURVE: a [flags, scores, precision (n + 1 float32), recall (n + 1), thresholds (n)], p [n, 0, 0];
  answers m (m + 1 precisions and recalls, m thresholds written).
CLUSTER_OP_CONFUSION (lane FW-MS, wave 6: confusion_matrix's default, unweighted host-input route; the body of the
  bindings' former by-name `confusion_matrix` export): a [y_true codes (n int32), y_pred codes (n int32), out
  (k x k: int64 counts for normalization 0, else float32 ratios)], p [n, k, normalization (0 none, 1 true, 2 pred,
  3 all)]; answers k * k. A code -1 (a label outside the chosen ones) is skipped.
CLUSTER_OP_PRF (lane FW-MS, wave 6: precision / recall / f1's default, unweighted host-input route; the former
  by-name `precision_recall_fscore` export): a [y_true codes, y_pred codes, out (3 * width + 3 float32)],
  p [n, k, average (0 None, 1 binary, 2 micro, 3 macro, 4 weighted), positive index, zero_division, selected];
  answers the float32 words written (width = selected for average 0, else 1).
CLUSTER_OP_MI_COUNTS (mutual_info_score's contingency=): a [counts (k x k int32), 0, result (one float64)], p [the
  counts' sum, k, 0]: nats, by the epilogue of CLUSTER_OP_MUTUAL_INFO.

Two-phase operations (lane XG-A, wave 7b; w6-audit-gil-window-RESULT.md "MOVED not fixed", option (a)). The
by-name exports these five operations replaced copied their inputs (`_load_f32` / `read_f32`, `_load_i32` /
`read_i32`) with the GIL HELD and computed with it released; a one-call operation makes those copies inside the
caller's release, so a borrowed input (the caller's own float32 array) was read released. The doors now call:
CLUSTER_OP_LOAD with the GIL held: a [first input, second input, handle out (one Int word)], p [target (SILHOUETTE,
  KL_DIVERGENCE, TRUSTWORTHINESS, ROC_AUC or PR_CURVE), then the target's own p words, padded with 0 to 6 (lane R3-FUN; was 5)]; the
  image's body makes exactly the copies (and, before them, the checks) the target's body makes, in its order, into
  a `ClusterLoaded` it allocates, and writes that handle's address; answers 1. A refusal allocates nothing.
CLUSTER_OP_ON_LOADED with the GIL released: a [handle, out0, out1, out2], p [unread]: the rest of the target's
  body over the handle's copies, the target's outputs at out0 .. out2 (SILHOUETTE: scores, mean; KL_DIVERGENCE,
  TRUSTWORTHINESS, ROC_AUC: result; PR_CURVE: precision, recall, thresholds; an unused word 0); answers what the
  target answers. The handle is not freed here.
CLUSTER_OP_FREE: a [handle, 0, 0], p [0, 0, 0]: the handle's copies and the handle released; handle 0 is a no-op;
  answers 0. The door calls it after ON_LOADED, and on every refusal after LOAD answered.
The one-call operations 8 and 10 .. 13 run the same two steps in one call (load, then the loaded body), so one body
serves both forms.
CLUSTER_OP_SLOTS (2026-12-17): THE DEVICE-INPUT FORM of the kernel entries (metrics/slot_entry_device.mojo
`metric_slot_run`, the same metrics/impl kernels on the same words as the operations above, each input a resident
store slot read in place or host words uploaded once, a label input optionally mapped through a class table on the
device). The C function entries call it inside a caller-held resident scope (core/resident_scope.mojo) for an input
they keep there (`cluster_slots_run`); the host image has no store and refuses it.
  a [inputs' addresses, their slots, their class tables (host int32 addresses, 0 none), the tables' entry counts
     (each n_inputs Int words), ints, floats (Float64 words), outs (Int words), values out (CLUSTER_SLOTS_VALUES
     float64 words)]
  p [the MS_* operation, n_inputs, n_ints, n_floats, n_outs]
  f [unread]
  answers the operation's count (1 or 3 scalars, k * k cells, the curve's m, the PRF words).
Lane R3-FUN (wave 7 round 3), the same decision for CLUSTER_OP_CONFUSION and CLUSTER_OP_PRF (their by-name exports,
f2ed0dbf1e bindings/_mojolearn_metrics.mojo `confusion_matrix_binding` / `precision_recall_fscore_binding`, and the
host `precision_recall_fscore_binding`, copied both code vectors with the GIL HELD): CLUSTER_OP_LOAD takes them as
targets, its p words padded to SIX (p [target, w0 .. w5]): CONFUSION's own words [n, k, normalization, out address]
(the null-output refusal before the copies, as the export's), PRF's [n, k, average, positive, zero_division,
selected]. ON_LOADED's out0 is the output (the same address). ENTROPY likewise (its device export `_load_i32`-copied
the labels held): words [n, lower, upper], ON_LOADED's out0 the one float64. The host image's CONFUSION and ENTROPY
copy nothing (their exports read the codes in place, released): its LOAD writes handle 0 and allocates nothing, and
the door then runs the one-call operation released, as before. Handle 0 never comes from any other target.
"""
from std.memory.alloc import unsafe_alloc
from std.memory import unsafe_memcpy
from core.entry_table import EntryRef, entry_table_publish, entry_table_resolve, entry_ref_call
from core.metric_route import MetricKeptInputs  # CLUSTER_OP_SLOTS' kept inputs (`cluster_slots_run`)
from core.native_descriptor_abi import NativeDescriptorCall
from core.labels_score_encode import score_encode_signed

# lanes seams (2026-12-10) and w718 (2026-12-22): this table's operation codes, 0 .. 20, and their count are
# core/metric_codes.mojo's (the search scorers' table and the routes that hold the entry name them there); imported back
from core.metric_codes import (
    CLUSTER_OP_RAND, CLUSTER_OP_ADJUSTED_RAND, CLUSTER_OP_MUTUAL_INFO, CLUSTER_OP_HOMOGENEITY, CLUSTER_OP_COMPLETENESS,
    CLUSTER_OP_V_MEASURE, CLUSTER_OP_FOWLKES_MALLOWS, CLUSTER_OP_HCV, CLUSTER_OP_SILHOUETTE, CLUSTER_OP_ENTROPY,
    CLUSTER_OP_KL_DIVERGENCE, CLUSTER_OP_TRUSTWORTHINESS, CLUSTER_OP_ROC_AUC, CLUSTER_OP_PR_CURVE, CLUSTER_OP_CONFUSION,
    CLUSTER_OP_PRF, CLUSTER_OP_LOAD, CLUSTER_OP_ON_LOADED, CLUSTER_OP_FREE, CLUSTER_OP_SLOTS, CLUSTER_OPERATION_COUNT,
)

comptime CLUSTER_OPS_ABI = "mojolearn.metrics.cluster.v1"
#: CLUSTER_OP_SLOTS' request: eight addresses, five words
comptime CLUSTER_SLOTS_ADDRESSES = 8
comptime CLUSTER_SLOTS_WORDS = 5
#: the most float64 answers one CLUSTER_OP_SLOTS call writes (MS_HCV's three)
comptime CLUSTER_SLOTS_VALUES = 3

comptime ClusterWordPtr = MutPointer[Int, MutUntrackedOrigin]
comptime ClusterFloatPtr = MutPointer[Float64, MutUntrackedOrigin]


def cluster_ops_check_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                            result: Int) raises:
    """Refuse a request whose spans do not match the one layout before any
    word is read."""
    if not result:
        raise Error("ValueError: metrics cluster ops: null result word")
    if operation < 0 or operation >= CLUSTER_OPERATION_COUNT:
        raise Error("ValueError: metrics cluster ops: unknown operation " + String(operation))
    var spans = 4 if operation == CLUSTER_OP_SILHOUETTE else 3
    var ints = spans
    if operation == CLUSTER_OP_PRF or operation == CLUSTER_OP_SILHOUETTE or operation == CLUSTER_OP_TRUSTWORTHINESS:
        ints = 6
    if operation == CLUSTER_OP_PR_CURVE:
        spans = 5
    if operation == CLUSTER_OP_LOAD:
        ints = 7  # lane R3-FUN, wave 7 round 3: six target words (PRF's), was five
    if operation == CLUSTER_OP_ON_LOADED:
        spans = 4
        ints = 1
    if operation == CLUSTER_OP_SLOTS:
        spans = CLUSTER_SLOTS_ADDRESSES
        ints = CLUSTER_SLOTS_WORDS
    if na != spans or np != ints or nf != 1 or not aa or not pp or not ff:
        raise Error("ValueError: metrics cluster ops: request spans differ from operation " + String(operation))


# ---------------------------------------------------------------- two-phase handle (lane XG-A, wave 7b)


struct ClusterLoaded(Movable):
    """The copies of one two-phase call (module note "Two-phase operations"): the target operation, its p words,
    and the inputs its body copied, each as the body copied it (float32 or int32; the other List stays empty,
    which allocates nothing). Allocated by the image's CLUSTER_OP_LOAD, released by its CLUSTER_OP_FREE."""

    var target: Int
    var words: List[Int]
    var first_f32: List[Float32]
    var first_i32: List[Int32]
    var second_f32: List[Float32]
    var second_i32: List[Int32]

    def __init__(out self, target: Int, var words: List[Int]):
        self.target = target
        self.words = words^
        self.first_f32 = List[Float32]()
        self.first_i32 = List[Int32]()
        self.second_f32 = List[Float32]()
        self.second_i32 = List[Int32]()


comptime ClusterLoadedPtr = MutPointer[ClusterLoaded, MutUntrackedOrigin]


def cluster_loaded_words(target: Int, p: ClusterWordPtr) raises -> List[Int]:
    """The target's own p words (SILHOUETTE 6, TRUSTWORTHINESS 6, KL_DIVERGENCE / ROC_AUC / PR_CURVE 3; lane R3-FUN:
    CONFUSION 4, PRF 6, ENTROPY 3), copied from `p`; any other target is refused before any input is read."""
    var count = 3
    if target == CLUSTER_OP_CONFUSION:
        count = 4
    elif target == CLUSTER_OP_SILHOUETTE:
        count = 6
    elif target == CLUSTER_OP_ENTROPY:
        count = 3
    elif target == CLUSTER_OP_TRUSTWORTHINESS:
        count = 6
    elif target == CLUSTER_OP_PRF:
        count = 6
    elif target != CLUSTER_OP_KL_DIVERGENCE and target != CLUSTER_OP_ROC_AUC and target != CLUSTER_OP_PR_CURVE:
        raise Error("ValueError: metrics cluster ops: operation " + String(target) + " has no two-phase form")
    var words = List[Int](capacity=count)
    for i in range(count):  # small-loop(words: the target's p words, at most 6)
        words.append(p[unsafe_offset=i])
    return words^


def cluster_loaded_keep(var loaded: ClusterLoaded) -> Int:
    """CLUSTER_OP_LOAD's last step: the copies moved into a handle this image allocates; its address."""
    var slot = unsafe_alloc[ClusterLoaded](1)
    slot.unsafe_write(loaded^)
    return Int(slot)


def cluster_loaded_at(handle: Int) raises -> ClusterLoadedPtr:
    """CLUSTER_OP_ON_LOADED: the handle CLUSTER_OP_LOAD wrote (refused when null)."""
    if handle == 0:
        raise Error("ValueError: metrics cluster ops: null load handle")
    return ClusterLoadedPtr(unsafe_from_address=handle)


def cluster_loaded_free(handle: Int):
    """CLUSTER_OP_FREE: the handle's copies and the handle released (0: nothing)."""
    if handle == 0:
        return
    var slot = ClusterLoadedPtr(unsafe_from_address=handle)
    slot.unsafe_deinit_pointee()
    slot.unsafe_free()


def cluster_ops_publish(mode: Int, vendor: Int, publisher: Int, entry: NativeDescriptorCall) raises:
    """The image's publication (its module init), one slot per tier and vendor."""
    var schemas: List[String] = [String(CLUSTER_OPS_ABI)]
    var operations: List[Int] = [CLUSTER_OPERATION_COUNT]
    var entries: List[NativeDescriptorCall] = [entry]
    if mode == 1 and vendor == 0:
        entry_table_publish["MojolearnEntriesMetricsClusterIdenticalCPUV1"](mode, vendor, publisher, schemas, operations, entries)
    elif mode == 0 and vendor == 0:
        entry_table_publish["MojolearnEntriesMetricsClusterFastCPUV1"](mode, vendor, publisher, schemas, operations, entries)
    elif mode == 1 and vendor == 1:
        entry_table_publish["MojolearnEntriesMetricsClusterIdenticalMetalV1"](mode, vendor, publisher, schemas, operations, entries)
    elif mode == 0 and vendor == 1:
        entry_table_publish["MojolearnEntriesMetricsClusterFastMetalV1"](mode, vendor, publisher, schemas, operations, entries)
    elif mode == 1 and vendor == 2:
        entry_table_publish["MojolearnEntriesMetricsClusterIdenticalCUDAV1"](mode, vendor, publisher, schemas, operations, entries)
    elif mode == 0 and vendor == 2:
        entry_table_publish["MojolearnEntriesMetricsClusterFastCUDAV1"](mode, vendor, publisher, schemas, operations, entries)
    elif mode == 1 and vendor == 3:
        entry_table_publish["MojolearnEntriesMetricsClusterIdenticalHIPV1"](mode, vendor, publisher, schemas, operations, entries)
    elif mode == 0 and vendor == 3:
        entry_table_publish["MojolearnEntriesMetricsClusterFastHIPV1"](mode, vendor, publisher, schemas, operations, entries)
    else:
        raise Error("ValueError: native metrics cluster ops: unsupported execution key")
    _ = schemas
    _ = operations
    _ = entries


def cluster_ops_entry(mode: Int, vendor: Int) raises -> EntryRef:
    """UNPACK: the image's entry, resolved ONCE (a door call, a search
    admission); every refusal of the table happens here."""
    var schema = String(CLUSTER_OPS_ABI)
    comptime C = CLUSTER_OPERATION_COUNT
    if mode == 1 and vendor == 0:
        return entry_table_resolve["MojolearnEntriesMetricsClusterIdenticalCPUV1"](mode, vendor, 0, schema, C)
    if mode == 0 and vendor == 0:
        return entry_table_resolve["MojolearnEntriesMetricsClusterFastCPUV1"](mode, vendor, 0, schema, C)
    if mode == 1 and vendor == 1:
        return entry_table_resolve["MojolearnEntriesMetricsClusterIdenticalMetalV1"](mode, vendor, 0, schema, C)
    if mode == 0 and vendor == 1:
        return entry_table_resolve["MojolearnEntriesMetricsClusterFastMetalV1"](mode, vendor, 0, schema, C)
    if mode == 1 and vendor == 2:
        return entry_table_resolve["MojolearnEntriesMetricsClusterIdenticalCUDAV1"](mode, vendor, 0, schema, C)
    if mode == 0 and vendor == 2:
        return entry_table_resolve["MojolearnEntriesMetricsClusterFastCUDAV1"](mode, vendor, 0, schema, C)
    if mode == 1 and vendor == 3:
        return entry_table_resolve["MojolearnEntriesMetricsClusterIdenticalHIPV1"](mode, vendor, 0, schema, C)
    if mode == 0 and vendor == 3:
        return entry_table_resolve["MojolearnEntriesMetricsClusterFastHIPV1"](mode, vendor, 0, schema, C)
    raise Error("ValueError: native metrics cluster ops: unsupported execution key")


# ---------------------------------------------------------------- the typed RUN


def cluster_ops_call(entry: EntryRef, operation: Int, truth: Int, pred: Int, n: Int, lower: Int, upper: Int,
                     beta: Float64, dst: Int) raises -> Int:
    """One call of the image's entry over int32 label words the caller keeps
    alive; `dst` receives the float64 answer(s)."""
    var a: Array[Int, 3] = [truth, pred, dst]
    var p: Array[Int, 3] = [n, lower, upper]
    var f: Array[Float64, 1] = [beta]
    return entry_ref_call(entry, operation, a, p, f)


def cluster_union_codes(truth: Int, pred: Int, n: Int, mut codes: List[Int32]) raises -> Int:
    """`_prepare_cluster_labels` (was bindings/mcls_cluster_door.mojo
    `_cluster_codes`): both clusterings' n int32 labels, concatenated, mapped
    onto 0 .. k-1 over the sorted union of their values by THE ONE label
    encoder (core/labels_score_encode.mojo `score_encode_signed`, which the
    door called on the same words). `codes` gets 2n words: truth's, then
    pred's. Returns k."""
    var total = 2 * n
    # Uninitialized, as the door's buffers were: every word is written below
    # (the class table: only its first k words, and only k is read).
    var both = List[Int32](unsafe_uninit_length=max(total, 1))
    if n > 0:
        unsafe_memcpy(dest=both.unsafe_ptr(), src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=truth),
                      count=n)
        unsafe_memcpy(dest=both.unsafe_ptr().unsafe_offset(n), src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=pred),
                      count=n)
    var classes = List[Int32](unsafe_uninit_length=max(total, 1))
    codes = List[Int32](unsafe_uninit_length=max(total, 1))
    var k = score_encode_signed(Int(both.unsafe_ptr()), 4, total, Int(classes.unsafe_ptr()), Int(codes.unsafe_ptr()))
    _ = len(both)  # read by the encoder above
    _ = len(classes)
    return k


def cluster_pair_run(entry: EntryRef, operation: Int, truth: Int, pred: Int, n: Int, beta: Float64) raises -> Float64:
    """THE TYPED RUN of one cluster label-pair metric (CLUSTER_OP_RAND ..
    CLUSTER_OP_FOWLKES_MALLOWS) over n int32 labels of each clustering (raw
    labels, or class codes in their labels' order: the same answer). The
    door's order: rand and adjusted rand read the raw labels; the others the
    union codes with the range [0, k-1]. Refusals are the image body's."""
    var out = List[Float64](length=3, fill=0.0)
    if operation == CLUSTER_OP_RAND or operation == CLUSTER_OP_ADJUSTED_RAND:
        _ = cluster_ops_call(entry, operation, truth, pred, n, 0, 0, beta, Int(out.unsafe_ptr()))
        return out[0]
    if operation == CLUSTER_OP_HCV:
        raise Error("RuntimeError: cluster_pair_run answers one value; use cluster_hcv_run")
    var codes = List[Int32]()
    var k = cluster_union_codes(truth, pred, n, codes)
    var base = Int(codes.unsafe_ptr())
    var value = cluster_codes_run(entry, operation, base, base + 4 * n, n, k, beta)
    _ = len(codes)  # read by the entry above
    return value


def cluster_codes_run(entry: EntryRef, operation: Int, truth: Int, pred: Int, n: Int, k: Int,
                      beta: Float64) raises -> Float64:
    """`cluster_pair_run` of two clusterings coded already among the k labels either holds, ascending: one call."""
    var value: Array[Float64, 1] = [0.0]
    _ = cluster_ops_call(entry, operation, truth, pred, n, 0, k - 1, beta, Int(value.unsafe_ptr()))
    var answer = value[0]
    _ = value
    return answer


def cluster_hcv_run(entry: EntryRef, truth: Int, pred: Int, n: Int, beta: Float64) raises -> Tuple[Float64, Float64, Float64]:
    """`homogeneity_completeness_v_measure`: the union codes once, one call
    (the image's fused body), three values."""
    var out = List[Float64](length=3, fill=0.0)
    var codes = List[Int32]()
    var k = cluster_union_codes(truth, pred, n, codes)
    var base = Int(codes.unsafe_ptr())
    _ = cluster_ops_call(entry, CLUSTER_OP_HCV, base, base + 4 * n, n, 0, k - 1, beta, Int(out.unsafe_ptr()))
    _ = len(codes)
    return (out[0], out[1], out[2])


def cluster_scalar_run(entry: EntryRef, operation: Int, first: Int, second: Int, n: Int, lower: Int,
                       upper: Int) raises -> Float64:
    """THE TYPED RUN of CLUSTER_OP_ENTROPY (first = labels, second = 0, lower / upper the class range) and
    CLUSTER_OP_KL_DIVERGENCE (first = P, second = Q, lower = upper = 0): one float64 answer (lane typed-core-L8
    wave 4f; the bindings' by-name `entropy` / `kl_divergence` exports, one call each)."""
    var value: Array[Float64, 1] = [0.0]
    var a: Array[Int, 3] = [first, second, Int(value.unsafe_ptr())]
    var p: Array[Int, 3] = [n, lower, upper]
    var f: Array[Float64, 1] = [0.0]
    _ = entry_ref_call(entry, operation, a, p, f)
    var answer = value[0]
    _ = value
    return answer


# lane XG-A, wave 7b: the one-call typed runs `cluster_silhouette_run`, `cluster_trustworthiness_run`,
# `cluster_roc_auc_run` and `cluster_pr_curve_run` deleted with their last callers (the doors call the two-phase
# runs below); the one-call operations stay in the table. Code recoverable at d549796112.
# Care-classical (2026-12-08): written again from d549796112 for the C function entry (core/metrics_fn_cluster.mojo,
# core/metrics_fn_scores.mojo), which holds no GIL: the two-phase form cost it a heap handle and two more entry calls
# per call for nothing. The same bodies and copies (the one-call operations run both halves in one call).


def cluster_silhouette_run(entry: EntryRef, x: Int, codes: Int, rows: Int, cols: Int, k: Int, chunk: Int,
                           metric: Int, aux: Int, scores: Int) raises -> Float64:
    """THE TYPED RUN of CLUSTER_OP_SILHOUETTE in one call: X (rows x cols float32) and its class codes in [0, k) the
    caller keeps alive; the rows' float32 coefficients at `scores`, their mean returned."""
    var mean: Array[Float64, 1] = [0.0]
    var a: Array[Int, 4] = [x, codes, scores, Int(mean.unsafe_ptr())]
    var p: Array[Int, 6] = [rows, cols, k, chunk, metric, aux]
    var f: Array[Float64, 1] = [0.0]
    _ = entry_ref_call(entry, CLUSTER_OP_SILHOUETTE, a, p, f)
    var value = mean[0]
    _ = mean
    return value


def cluster_trustworthiness_run(entry: EntryRef, x: Int, embedded: Int, n: Int, m: Int, d: Int, n_neighbors: Int,
                                batch_size: Int, given: Bool = False) raises -> Float64:
    """THE TYPED RUN of CLUSTER_OP_TRUSTWORTHINESS in one call: one float64 answer. `given` (lane w1050, a CPU library's
    entry): `x` holds the n x n distances of the rows, m = n; a GPU library's take the slots' form (MS_TRUST)."""
    var value: Array[Float64, 1] = [0.0]
    var a: Array[Int, 3] = [x, embedded, Int(value.unsafe_ptr())]
    var p: Array[Int, 6] = [n, m, d, n_neighbors, batch_size, Int(given)]
    var f: Array[Float64, 1] = [0.0]
    _ = entry_ref_call(entry, CLUSTER_OP_TRUSTWORTHINESS, a, p, f)
    var answer = value[0]
    _ = value
    return answer


def cluster_roc_auc_run(entry: EntryRef, flags: Int, scores: Int, n: Int) raises -> Float64:
    """THE TYPED RUN of CLUSTER_OP_ROC_AUC in one call: the area."""
    var value: Array[Float64, 1] = [0.0]
    var a: Array[Int, 3] = [flags, scores, Int(value.unsafe_ptr())]
    var p: Array[Int, 3] = [n, 0, 0]
    var f: Array[Float64, 1] = [0.0]
    _ = entry_ref_call(entry, CLUSTER_OP_ROC_AUC, a, p, f)
    var answer = value[0]
    _ = value
    return answer


def cluster_pr_curve_run(entry: EntryRef, flags: Int, scores: Int, n: Int, precision: Int, recall: Int,
                         thresholds: Int) raises -> Int:
    """THE TYPED RUN of CLUSTER_OP_PR_CURVE in one call: m, the threshold count."""
    var a: Array[Int, 5] = [flags, scores, precision, recall, thresholds]
    var p: Array[Int, 3] = [n, 0, 0]
    var f: Array[Float64, 1] = [0.0]
    return entry_ref_call(entry, CLUSTER_OP_PR_CURVE, a, p, f)


def cluster_load_run(entry: EntryRef, target: Int, first: Int, second: Int, w0: Int, w1: Int, w2: Int, w3: Int,
                     w4: Int, w5: Int = 0) raises -> Int:
    """THE TYPED LOAD of a two-phase call (CLUSTER_OP_LOAD; lane XG-A, wave 7b): called with the GIL HELD, as the
    by-name exports made these copies. `w0 .. w5` are the target's p words (padded with 0; `w5` lane R3-FUN, for
    PRF). Answers the handle (0 only from the host image's CONFUSION, which copies nothing); a refusal raises and
    leaves nothing allocated. The caller owes one `cluster_free_run` per nonzero handle."""
    var handle: Array[Int, 1] = [0]
    var a: Array[Int, 3] = [first, second, Int(handle.unsafe_ptr())]
    var p: Array[Int, 7] = [target, w0, w1, w2, w3, w4, w5]
    var f: Array[Float64, 1] = [0.0]
    _ = entry_ref_call(entry, CLUSTER_OP_LOAD, a, p, f)
    var word = handle[0]
    _ = handle
    return word


def cluster_loaded_run(entry: EntryRef, handle: Int, out0: Int, out1: Int, out2: Int) raises -> Int:
    """THE TYPED RUN on a handle (CLUSTER_OP_ON_LOADED): the target's computation over the handle's copies, called
    with the GIL released; its outputs at out0 .. out2 (module note); answers what the target answers. The
    handle stays allocated (freed by `cluster_free_run`)."""
    var a: Array[Int, 4] = [handle, out0, out1, out2]
    var p: Array[Int, 1] = [0]
    var f: Array[Float64, 1] = [0.0]
    return entry_ref_call(entry, CLUSTER_OP_ON_LOADED, a, p, f)


def cluster_value_loaded_run(entry: EntryRef, handle: Int) raises -> Float64:
    """`cluster_loaded_run` for KL_DIVERGENCE and TRUSTWORTHINESS: the one float64 answer, as
    `cluster_scalar_run` and the one-call TRUSTWORTHINESS answer it. GIL released by the caller."""
    var value: Array[Float64, 1] = [0.0]
    _ = cluster_loaded_run(entry, handle, Int(value.unsafe_ptr()), 0, 0)
    var answer = value[0]
    _ = value
    return answer


def cluster_silhouette_loaded_run(entry: EntryRef, handle: Int, scores: Int) raises -> Float64:
    """`cluster_loaded_run` for SILHOUETTE: the rows' float32 coefficients at `scores`, their mean answered, as
    the one-call SILHOUETTE answers it. GIL released by the caller."""
    var mean: Array[Float64, 1] = [0.0]
    _ = cluster_loaded_run(entry, handle, scores, Int(mean.unsafe_ptr()), 0)
    var value = mean[0]
    _ = mean
    return value


def cluster_free_run(entry: EntryRef, handle: Int) raises:
    """CLUSTER_OP_FREE: the handle `cluster_load_run` answered, released (after the run, and on every refusal
    between the load and the run's end)."""
    var a: Array[Int, 3] = [handle, 0, 0]
    var p: Array[Int, 3] = [0, 0, 0]
    var f: Array[Float64, 1] = [0.0]
    _ = entry_ref_call(entry, CLUSTER_OP_FREE, a, p, f)


def cluster_confusion_run(entry: EntryRef, truth: Int, pred: Int, n: Int, k: Int, normalization: Int,
                          dst: Int) raises -> Int:
    """THE TYPED RUN of CLUSTER_OP_CONFUSION: the k x k matrix at `dst` (int64 counts for normalization 0, else
    float32 ratios) over n int32 codes of each side the caller keeps alive; answers k * k (lane FW-MS, wave 6; the
    bindings' by-name `confusion_matrix` export, one call)."""
    var a: Array[Int, 3] = [truth, pred, dst]
    var p: Array[Int, 3] = [n, k, normalization]
    var f: Array[Float64, 1] = [0.0]
    return entry_ref_call(entry, CLUSTER_OP_CONFUSION, a, p, f)


# TOMBSTONE: `cluster_prf_run` (the one-call typed run of CLUSTER_OP_PRF) deleted 2026-12-05 by lane R3-FUN, wave 7
# round 3, with its last caller (bindings/mcls_classify_door.mojo `_prf` runs the two-phase form); the operation stays
# in the table. Code recoverable at 9206dd28fd. Written again below (care-classical, 2026-12-08) for the C function
# entry (core/metrics_fn_cls.mojo `_prf`), which holds no GIL and so has no use for the two-phase form.


def cluster_prf_run(entry: EntryRef, truth: Int, pred: Int, n: Int, k: Int, average: Int, positive: Int, zero: Int,
                    selected: Int, dst: Int) raises -> Int:
    """THE TYPED RUN of CLUSTER_OP_PRF in one call: n int32 codes of each side (the caller keeps them alive) into
    k labels; `average` (0 None, 1 binary, 2 micro, 3 macro, 4 weighted), `positive` the positive index,
    `zero` zero_division, `selected` the selected label count; the 3 * width + 3 float32 words at `dst` (width =
    selected for average 0, else 1). Answers the words written. The same body as the two-phase form's loaded half."""
    var a: Array[Int, 3] = [truth, pred, dst]
    var p: Array[Int, 6] = [n, k, average, positive, zero, selected]
    var f: Array[Float64, 1] = [0.0]
    return entry_ref_call(entry, CLUSTER_OP_PRF, a, p, f)


def cluster_slots_run(entry: EntryRef, ms_op: Int, kept: MetricKeptInputs, addrs: List[Int], ints: List[Int],
                      floats: List[Float64], outs: List[Int], mut values: List[Float64]) raises -> Int:
    """THE TYPED RUN of CLUSTER_OP_SLOTS (module note, 2026-12-17): the device-input form of kernel entry `ms_op`
    (metrics/slot_ops.mojo MS_*) over the inputs at `addrs`, each read from the slot `kept` holds for it, or its
    host words (uploaded once), a label input mapped through the class table `kept` names for it on the device;
    `values` gets the CLUSTER_SLOTS_VALUES float64 answer words. Answers the operation's count. Called only by an
    entry that kept some input in the caller-held resident scope (on the host image it is refused). Once per call."""
    var count = len(addrs)
    var slots = List[Int](capacity=max(count, 1))
    var tables = List[Int](capacity=max(count, 1))
    var counts = List[Int](capacity=max(count, 1))
    for i in range(count):  # small-loop(the operation's inputs: at most three)
        slots.append(kept.slot_of(addrs[i]))
        tables.append(kept.table_of(addrs[i]))
        counts.append(kept.table_count(addrs[i]))
    values = List[Float64](length=CLUSTER_SLOTS_VALUES, fill=0.0)
    var none = List[Int](length=1, fill=0)  # a real address for an empty word list (its count says 0)
    var none_f = List[Float64](length=1, fill=0.0)
    var a: Array[Int, CLUSTER_SLOTS_ADDRESSES] = [
        Int(addrs.unsafe_ptr()) if count > 0 else Int(none.unsafe_ptr()),
        Int(slots.unsafe_ptr()) if count > 0 else Int(none.unsafe_ptr()),
        Int(tables.unsafe_ptr()) if count > 0 else Int(none.unsafe_ptr()),
        Int(counts.unsafe_ptr()) if count > 0 else Int(none.unsafe_ptr()),
        Int(ints.unsafe_ptr()) if len(ints) > 0 else Int(none.unsafe_ptr()),
        Int(floats.unsafe_ptr()) if len(floats) > 0 else Int(none_f.unsafe_ptr()),
        Int(outs.unsafe_ptr()) if len(outs) > 0 else Int(none.unsafe_ptr()),
        Int(values.unsafe_ptr()),
    ]
    var p: Array[Int, CLUSTER_SLOTS_WORDS] = [ms_op, count, len(ints), len(floats), len(outs)]
    var f: Array[Float64, 1] = [0.0]
    var answer = entry_ref_call(entry, CLUSTER_OP_SLOTS, a, p, f)
    # the request's words are addresses, not owners: the lists are named again past the call
    _ = len(slots)
    _ = len(tables)
    _ = len(counts)
    _ = len(none)
    _ = len(none_f)
    _ = len(addrs)
    _ = len(ints)
    _ = len(floats)
    _ = len(outs)
    return answer
