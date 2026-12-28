# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device column of the cluster label-pair metrics table
(core/metrics_cluster_table.mojo, lane mf-cluster5): the bodies of
bindings/_mojolearn_metrics.mojo's `rand_score`, `adjusted_rand_score`,
`mutual_info_score`, `homogeneity_score`, `completeness_score`,
`v_measure_score`, `fowlkes_mallows_score` and
`homogeneity_completeness_v_measure`, moved here unchanged (the same label
loads and the same metrics/estimator.mojo device entries, on the image's one
process-lifetime context) so the table entry and the binding's Python
exports run ONE body. Called with the GIL released; no Python.
CLUSTER_OP_CONFUSION / CLUSTER_OP_PRF (lane FW-MS, wave 6) run the bodies of
the binding's former `confusion_matrix` / `precision_recall_fscore` exports
(`metrics_confusion_device_run`, `metrics_prf_device_run`), moved unchanged.
Lane R3-FUN, wave 7 round 3: CONFUSION, PRF and ENTROPY likewise (their copies in the load half, GIL held).
Lane XG-A, wave 7b: SILHOUETTE, KL_DIVERGENCE, TRUSTWORTHINESS, ROC_AUC and PR_CURVE are split in two halves
(`metrics_cluster_device_load`: the checks and copies; `metrics_cluster_device_loaded`: the kernels), so
CLUSTER_OP_LOAD makes the copies with the caller's GIL held, as the by-name exports did; the one-call operations
run both halves in one call.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from std.memory import unsafe_memcpy
from core.hostptr import read_i32, read_f32, f32_ptr
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
# lane seams (2026-12-10): the seven label-pair operation codes moved unchanged to core
from core.metric_codes import (
    CLUSTER_OP_RAND, CLUSTER_OP_ADJUSTED_RAND, CLUSTER_OP_MUTUAL_INFO, CLUSTER_OP_HOMOGENEITY,
    CLUSTER_OP_COMPLETENESS, CLUSTER_OP_V_MEASURE, CLUSTER_OP_FOWLKES_MALLOWS, CLUSTER_OP_MI_COUNTS,
)
from metrics.metrics_cluster_table import (
    CLUSTER_OP_HCV, CLUSTER_OP_SILHOUETTE,
    CLUSTER_OP_ENTROPY, CLUSTER_OP_KL_DIVERGENCE, CLUSTER_OP_TRUSTWORTHINESS, CLUSTER_OP_ROC_AUC, CLUSTER_OP_PR_CURVE,
    ClusterWordPtr, ClusterFloatPtr, cluster_ops_check_spans, CLUSTER_OP_CONFUSION, CLUSTER_OP_PRF,
    CLUSTER_OP_SLOTS, CLUSTER_SLOTS_VALUES,
    CLUSTER_OP_LOAD, CLUSTER_OP_ON_LOADED, CLUSTER_OP_FREE, ClusterLoaded, cluster_loaded_words, cluster_loaded_keep,
    cluster_loaded_at, cluster_loaded_free,
)
from metrics.mojolearn_metrics_run import precision_recall_curve_run, confusion_matrix_run
from metrics.slot_entry_device import metric_slot_run  # CLUSTER_OP_SLOTS (2026-12-17)
from metrics.estimator import (
    adjusted_rand_score_host, completeness_score_host, fowlkes_mallows_score_host, homogeneity_score_host,
    mutual_info_score_host, rand_score_host, v_measure_score_host, homogeneity_completeness_v_measure_host,
    silhouette_host, entropy_host, kl_divergence_host, trustworthiness_host, binary_ranking_host,
    precision_recall_fscore_host, mutual_info_counts_host,
)


def metrics_cluster_device_run(operation: Int, yt_addr: Int, yp_addr: Int, n: Int, lower_word: Int,
                               upper_word: Int, beta: Float64, dst: ClusterFloatPtr) raises -> Int:
    """The device body of one operation (module note); answers the float64
    words written at `dst`."""
    var lower = Int32(lower_word)
    var upper = Int32(upper_word)
    if operation == CLUSTER_OP_MI_COUNTS:  # (the first input is the k x k counts, k the word `lower_word`; no labels)
        dst[unsafe_offset=0] = mutual_info_counts_host(read_i32(yt_addr, lower_word * lower_word), lower_word, n)
        return 1
    # `_load_i32` (metrics/mojolearn_metrics_run.mojo): the labels copied once
    var yt = read_i32(yt_addr, max(0, n))
    var yp = read_i32(yp_addr, max(0, n))
    if operation == CLUSTER_OP_RAND:
        dst[unsafe_offset=0] = rand_score_host(yt, yp, n)
        return 1
    if operation == CLUSTER_OP_ADJUSTED_RAND:
        dst[unsafe_offset=0] = adjusted_rand_score_host(yt, yp, n)
        return 1
    if operation == CLUSTER_OP_MUTUAL_INFO:
        dst[unsafe_offset=0] = mutual_info_score_host(yt, yp, n, lower, upper)
        return 1
    if operation == CLUSTER_OP_FOWLKES_MALLOWS:
        dst[unsafe_offset=0] = fowlkes_mallows_score_host(yt, yp, n, lower, upper)
        return 1
    if operation == CLUSTER_OP_HOMOGENEITY:
        dst[unsafe_offset=0] = homogeneity_score_host(yt, yp, n, lower, upper)
        return 1
    if operation == CLUSTER_OP_COMPLETENESS:
        dst[unsafe_offset=0] = completeness_score_host(yt, yp, n, lower, upper)
        return 1
    if operation == CLUSTER_OP_V_MEASURE:
        dst[unsafe_offset=0] = v_measure_score_host(yt, yp, n, lower, upper, beta)
        return 1
    if operation == CLUSTER_OP_HCV:
        var h = Float64(0.0)
        var c = Float64(0.0)
        var v = Float64(0.0)
        homogeneity_completeness_v_measure_host(yt, yp, n, lower, upper, beta, h, c, v)
        dst[unsafe_offset=0] = h
        dst[unsafe_offset=1] = c
        dst[unsafe_offset=2] = v
        return 3
    raise Error("ValueError: metrics cluster ops: unknown operation " + String(operation))


# TOMBSTONE: `metrics_silhouette_device_run` (the body of the binding's by-name `silhouette` export, its last caller) deleted
# 2026-12-05 by lane R2-FUN with that export; code recoverable at 884a71c668. The doors' two-phase form runs
# `metrics_silhouette_device_loaded` on a CLUSTER_OP_LOAD handle's copies.


def metrics_silhouette_device_loaded(x: List[Float32], lab: List[Int32], n_rows: Int, n_cols: Int, n_labels: Int,
                                     chunk: Int, metric: Int, aux: Int, scores_addr: Int) raises -> Float32:
    """`metrics_silhouette_device_run` after its two copies (lane XG-A, wave 7b: the two-phase form runs it on a
    CLUSTER_OP_LOAD handle's copies): `silhouette_host`, the n_rows coefficients copied to `scores_addr`; the
    mean."""
    var sp = f32_ptr(scores_addr)
    var scores = List[Float32]()
    var mean = silhouette_host(x, lab, n_rows, n_cols, n_labels, chunk, scores, metric, aux)
    if n_rows > 0:
        unsafe_memcpy(dest=sp, src=scores.unsafe_ptr(), count=n_rows)
    _ = len(scores)
    return mean


def metrics_confusion_device_run(yt_addr: Int, yp_addr: Int, n: Int, k: Int, normalization: Int,
                                 address: Int) raises -> Int:
    """The body of bindings/_mojolearn_metrics.mojo's former `confusion_matrix`
    export (moved here unchanged, lane FW-MS wave 6; CLUSTER_OP_CONFUSION):
    the null-output refusal, both code vectors copied once (`_load_i32`),
    `confusion_matrix_run` writing the k x k cells at `address` (int64 for
    normalization 0, else float32); answers k * k."""
    if address == 0:
        raise Error("ValueError: confusion_matrix: null output")
    var y = read_i32(yt_addr, max(0, n))
    var p = read_i32(yp_addr, max(0, n))
    return _confusion_device_loaded(y, p, n, k, normalization, address)


def _confusion_device_loaded(y: List[Int32], p: List[Int32], n: Int, k: Int, normalization: Int,
                             address: Int) raises -> Int:
    """`metrics_confusion_device_run` after its refusal and its two copies (lane R3-FUN, wave 7 round 3: the
    two-phase form runs it on a CLUSTER_OP_LOAD handle's copies): `confusion_matrix_run`; answers k * k."""
    confusion_matrix_run(y, p, n, k, normalization, address)
    return k * k


def metrics_prf_device_run(yt_addr: Int, yp_addr: Int, n: Int, k: Int, average: Int, positive: Int, zero: Int,
                           selected: Int, out_addr: Int) raises -> Int:
    """The body of bindings/_mojolearn_metrics.mojo's former
    `precision_recall_fscore` export (moved here unchanged, lane FW-MS wave 6;
    CLUSTER_OP_PRF): both code vectors copied once, the values of
    `precision_recall_fscore_host` copied to `out_addr` (3 * width + 3
    float32 words); answers that count."""
    var y = read_i32(yt_addr, max(0, n))
    var p = read_i32(yp_addr, max(0, n))
    return _prf_device_loaded(y, p, n, k, average, positive, zero, selected, out_addr)


def _prf_device_loaded(y: List[Int32], p: List[Int32], n: Int, k: Int, average: Int, positive: Int, zero: Int,
                       selected: Int, out_addr: Int) raises -> Int:
    """`metrics_prf_device_run` after its two copies (lane R3-FUN, wave 7 round 3: the two-phase form runs it on a
    CLUSTER_OP_LOAD handle's copies): the values copied to `out_addr`; answers their count."""
    var output = f32_ptr(out_addr)
    var values = precision_recall_fscore_host(y, p, n, k, average, positive, zero, selected)
    unsafe_memcpy(dest=output, src=values.unsafe_ptr(), count=len(values))
    return len(values)


def metrics_cluster_device_load(target: Int, first: Int, second: Int, p: ClusterWordPtr) raises -> ClusterLoaded:
    """The first half of the five two-phase targets' bodies (lane XG-A, wave 7b; core/metrics_cluster_table.mojo
    "Two-phase operations"): the checks before the copies and the copies themselves, in the order and sizes the
    one-call bodies (and the by-name exports before them) made them. `p` points at the target's own p words.
    CLUSTER_OP_LOAD calls it with the GIL held; the one-call operations call it inside their caller's release."""
    var loaded = ClusterLoaded(target, cluster_loaded_words(target, p))
    if target == CLUSTER_OP_SILHOUETTE:
        loaded.first_f32 = read_f32(first, max(0, p[unsafe_offset=0] * p[unsafe_offset=1]))  # `_load_f32`
        loaded.second_i32 = read_i32(second, max(0, p[unsafe_offset=0]))  # `_load_i32`
    elif target == CLUSTER_OP_ROC_AUC or target == CLUSTER_OP_PR_CURVE:
        # lane typed-core-L8 wave 4f: the bodies of the former `roc_auc_score` / `precision_recall_curve` exports.
        var n = p[unsafe_offset=0]
        if n <= 0 or n > 2147483647:
            raise Error("ValueError: " + ("roc_auc_score" if target == CLUSTER_OP_ROC_AUC else "precision_recall_curve")
                        + ": invalid n")
        loaded.first_i32 = read_i32(first, n)
        loaded.second_f32 = read_f32(second, n)
    elif target == CLUSTER_OP_KL_DIVERGENCE:
        # the former `kl_divergence` export: both operands copied once.
        loaded.first_f32 = read_f32(first, max(0, p[unsafe_offset=0]))
        loaded.second_f32 = read_f32(second, max(0, p[unsafe_offset=0]))
    elif target == CLUSTER_OP_CONFUSION:
        # lane R3-FUN, wave 7 round 3: `metrics_confusion_device_run`'s null-output refusal (p[3]: the output
        # address), then its two copies (the former `confusion_matrix` export's `_load_i32`, GIL held).
        if p[unsafe_offset=3] == 0:
            raise Error("ValueError: confusion_matrix: null output")
        loaded.first_i32 = read_i32(first, max(0, p[unsafe_offset=0]))
        loaded.second_i32 = read_i32(second, max(0, p[unsafe_offset=0]))
    elif target == CLUSTER_OP_PRF:
        # lane R3-FUN: `metrics_prf_device_run`'s two copies (the former `precision_recall_fscore` export's).
        loaded.first_i32 = read_i32(first, max(0, p[unsafe_offset=0]))
        loaded.second_i32 = read_i32(second, max(0, p[unsafe_offset=0]))
    elif target == CLUSTER_OP_ENTROPY:
        # lane R3-FUN: the one-call ENTROPY arm's copy (the former `entropy` export's `_load_i32`, GIL held).
        loaded.first_i32 = read_i32(first, max(0, p[unsafe_offset=0]))
    else:
        # CLUSTER_OP_TRUSTWORTHINESS (`cluster_loaded_words` refused every other target): the former
        # `trustworthiness` export's two copies.
        loaded.first_f32 = read_f32(first, max(0, p[unsafe_offset=0] * p[unsafe_offset=1]))
        loaded.second_f32 = read_f32(second, max(0, p[unsafe_offset=0] * p[unsafe_offset=2]))
    return loaded^


def metrics_cluster_device_loaded(mut loaded: ClusterLoaded, out0: Int, out1: Int, out2: Int) raises -> Int:
    """The second half of the five two-phase targets' bodies (no Python; called with the GIL released): the
    kernels over the copies, the outputs at out0 .. out2 (core/metrics_cluster_table.mojo "Two-phase
    operations"); answers the target's result word."""
    var target = loaded.target
    if target == CLUSTER_OP_SILHOUETTE:
        var rows = loaded.words[0]
        var cols = loaded.words[1]
        var k = loaded.words[2]
        var chunk = loaded.words[3]
        var mean = metrics_silhouette_device_loaded(loaded.first_f32, loaded.second_i32, rows, cols, k, chunk,
                                                     loaded.words[4], loaded.words[5], out0)
        ClusterFloatPtr(unsafe_from_address=out1)[] = Float64(mean)
        return 1
    if target == CLUSTER_OP_ROC_AUC or target == CLUSTER_OP_PR_CURVE:
        var n = loaded.words[0]
        if target == CLUSTER_OP_ROC_AUC:
            var result = binary_ranking_host[False](loaded.first_i32, loaded.second_f32, n)
            f32_ptr(out0).unsafe_store(0, result[0][0])
            return 1
        return precision_recall_curve_run(loaded.first_i32, loaded.second_f32, n, f32_ptr(out0), f32_ptr(out1),
                                          f32_ptr(out2))
    if target == CLUSTER_OP_KL_DIVERGENCE:
        # the float32 answer widened.
        var count = loaded.words[0]
        ClusterFloatPtr(unsafe_from_address=out0)[] = Float64(kl_divergence_host(loaded.first_f32, loaded.second_f32,
                                                                                 count))
        return 1
    if target == CLUSTER_OP_TRUSTWORTHINESS:
        var n = loaded.words[0]
        var m = loaded.words[1]
        var d = loaded.words[2]
        var neighbors = loaded.words[3]
        var batch = loaded.words[4]
        if loaded.words[5] != 0:
            raise Error("RuntimeError: trustworthiness: a GPU library reads given distances in the slots' form")
        # `trustworthiness_host` takes both copies `mut`: swapped out of the handle into two locals (no copy; the
        # handle keeps two empty Lists for FREE), so no two mutable arguments come from one struct.
        var x = List[Float32]()
        var emb = List[Float32]()
        swap(x, loaded.first_f32)
        swap(emb, loaded.second_f32)
        ClusterFloatPtr(unsafe_from_address=out0)[] = trustworthiness_host(x, emb, n, m, d, neighbors, batch)
        return 1
    if target == CLUSTER_OP_CONFUSION:
        # lane R3-FUN: words [n, k, normalization, out address]; out0 is that address.
        return _confusion_device_loaded(loaded.first_i32, loaded.second_i32, loaded.words[0], loaded.words[1],
                                        loaded.words[2], out0)
    if target == CLUSTER_OP_ENTROPY:
        # lane R3-FUN: words [n, lower, upper]; out0 the one float64 (nats).
        ClusterFloatPtr(unsafe_from_address=out0)[] = entropy_host(loaded.first_i32, loaded.words[0],
                                                                   Int32(loaded.words[1]), Int32(loaded.words[2]))
        return 1
    if target == CLUSTER_OP_PRF:
        # lane R3-FUN: words [n, k, average, positive, zero_division, selected]; out0 the 3 * width + 3 float32.
        return _prf_device_loaded(loaded.first_i32, loaded.second_i32, loaded.words[0], loaded.words[1],
                                  loaded.words[2], loaded.words[3], loaded.words[4], loaded.words[5], out0)
    raise Error("ValueError: metrics cluster ops: operation " + String(target) + " has no two-phase form")


from core.device_work_lock import DeviceWorkHold, device_work_entry


def _metrics_slots_device_run(a: ClusterWordPtr, p: ClusterWordPtr) raises -> Int:
    """CLUSTER_OP_SLOTS (metrics/metrics_cluster_table.mojo module note, 2026-12-17): the request's words as the
    device-input body's lists (`metric_slot_run`, the same kernels as this table's host-input operations), its
    float64 answers written at a[7]; answers its count. Once per call; the lists are a handful of words."""
    var inputs = p[unsafe_offset=1]
    var n_ints = p[unsafe_offset=2]
    var n_floats = p[unsafe_offset=3]
    var n_outs = p[unsafe_offset=4]
    if inputs < 0 or n_ints < 0 or n_floats < 0 or n_outs < 0:
        raise Error("ValueError: metrics cluster ops: negative CLUSTER_OP_SLOTS word counts")
    var addrs = List[Int](capacity=inputs)
    var slots = List[Int](capacity=inputs)
    var tables = List[Int](capacity=inputs)
    var counts = List[Int](capacity=inputs)
    for i in range(inputs):  # small-loop(the operation's inputs: at most three)
        addrs.append(ClusterWordPtr(unsafe_from_address=a[unsafe_offset=0])[unsafe_offset=i])
        slots.append(ClusterWordPtr(unsafe_from_address=a[unsafe_offset=1])[unsafe_offset=i])
        tables.append(ClusterWordPtr(unsafe_from_address=a[unsafe_offset=2])[unsafe_offset=i])
        counts.append(ClusterWordPtr(unsafe_from_address=a[unsafe_offset=3])[unsafe_offset=i])
    var ints = List[Int](capacity=n_ints)
    for i in range(n_ints):  # small-loop(the operation's integer words: at most six)
        ints.append(ClusterWordPtr(unsafe_from_address=a[unsafe_offset=4])[unsafe_offset=i])
    var floats = List[Float64](capacity=n_floats)
    for i in range(n_floats):  # small-loop(the operation's float words: at most one)
        floats.append(ClusterFloatPtr(unsafe_from_address=a[unsafe_offset=5])[unsafe_offset=i])
    var outs = List[Int](capacity=n_outs)
    for i in range(n_outs):  # small-loop(the operation's outputs: at most three)
        outs.append(ClusterWordPtr(unsafe_from_address=a[unsafe_offset=6])[unsafe_offset=i])
    var values = List[Float64]()
    var count = metric_slot_run(p[unsafe_offset=0], addrs, slots, tables, counts, ints, floats, outs, values)
    if len(values) > CLUSTER_SLOTS_VALUES:
        raise Error("RuntimeError: metrics cluster ops: CLUSTER_OP_SLOTS answered more values than its request holds")
    for i in range(len(values)):  # small-loop(the scalar answers: one or three)
        ClusterFloatPtr(unsafe_from_address=a[unsafe_offset=7])[unsafe_offset=i] = values[i]
    return count


def metrics_cluster_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _metrics_cluster_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _metrics_cluster_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        cluster_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = ClusterWordPtr(unsafe_from_address=aa)
        var p = ClusterWordPtr(unsafe_from_address=pp)
        var f = ClusterFloatPtr(unsafe_from_address=ff)
        var r = ClusterWordPtr(unsafe_from_address=result)
        if operation == CLUSTER_OP_LOAD:
            # lane XG-A, wave 7b: the target's checks and copies (GIL held by the caller) into a handle.
            var loaded = metrics_cluster_device_load(p[unsafe_offset=0], a[unsafe_offset=0], a[unsafe_offset=1], p.unsafe_offset(1))
            ClusterWordPtr(unsafe_from_address=a[unsafe_offset=2])[] = cluster_loaded_keep(loaded^)
            r[] = 1
            return 0
        if operation == CLUSTER_OP_ON_LOADED:
            var held = cluster_loaded_at(a[unsafe_offset=0])
            r[] = metrics_cluster_device_loaded(held[], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3])
            return 0
        if operation == CLUSTER_OP_FREE:
            cluster_loaded_free(a[unsafe_offset=0])
            r[] = 0
            return 0
        if operation == CLUSTER_OP_SLOTS:
            r[] = _metrics_slots_device_run(a, p)
            return 0
        if (operation == CLUSTER_OP_SILHOUETTE or operation == CLUSTER_OP_ROC_AUC or operation == CLUSTER_OP_PR_CURVE
                or operation == CLUSTER_OP_KL_DIVERGENCE or operation == CLUSTER_OP_TRUSTWORTHINESS):
            # the one-call form: the same two halves in one call (out0 is a[2] for all five; SILHOUETTE's mean and
            # PR_CURVE's recall at a[3]; PR_CURVE's thresholds at a[4]).
            var loaded = metrics_cluster_device_load(operation, a[unsafe_offset=0], a[unsafe_offset=1], p)
            var out1 = a[unsafe_offset=3] if (operation == CLUSTER_OP_SILHOUETTE or operation == CLUSTER_OP_PR_CURVE) else 0
            var out2 = a[unsafe_offset=4] if operation == CLUSTER_OP_PR_CURVE else 0
            r[] = metrics_cluster_device_loaded(loaded, a[unsafe_offset=2], out1, out2)
            return 0
        if operation == CLUSTER_OP_CONFUSION:
            r[] = metrics_confusion_device_run(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], a[unsafe_offset=2])
            return 0
        if operation == CLUSTER_OP_PRF:
            r[] = metrics_prf_device_run(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], a[unsafe_offset=2])
            return 0
        if operation == CLUSTER_OP_ENTROPY:
            # lane typed-core-L8 wave 4f: the body of bindings/_mojolearn_metrics.mojo's former `entropy` export.
            var lab = read_i32(a[unsafe_offset=0], max(0, p[unsafe_offset=0]))
            ClusterFloatPtr(unsafe_from_address=a[unsafe_offset=2])[] = entropy_host(lab, p[unsafe_offset=0], Int32(p[unsafe_offset=1]), Int32(p[unsafe_offset=2]))
            r[] = 1
            return 0
        r[] = metrics_cluster_device_run(operation, a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], f[unsafe_offset=0],
                                         ClusterFloatPtr(unsafe_from_address=a[unsafe_offset=2]))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct MetricsClusterDeviceAPI(Defaultable, Movable):
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(metrics_cluster_device_v1)


comptime _OPS_SLOT = ("MojolearnMetricsClusterDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                      else "MojolearnMetricsClusterDeviceFastV1")
# The publisher identity of this image's table (its entry list's address).
comptime METRICS_CLUSTER_DEVICE_API = SharedSlot[MetricsClusterDeviceAPI, _OPS_SLOT]
