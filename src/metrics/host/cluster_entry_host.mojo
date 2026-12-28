# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column of the cluster label-pair metrics table
(core/metrics_cluster_table.mojo, lane mf-cluster5): the host bodies of
bindings/_mojolearn_metrics_host.mojo's `rand_score`, `adjusted_rand_score`,
`mutual_info_score`, `homogeneity_score`, `completeness_score`,
`v_measure_score`, `fowlkes_mallows_score` and
`homogeneity_completeness_v_measure`, moved here unchanged (the same reads,
checks, refusal words and oracle calls, in their order) so the table entry
and the binding's Python exports run ONE body. Called with the GIL released;
no Python.
Lane R3-FUN, wave 7 round 3: PRF likewise (its copies in the load half, GIL held); CONFUSION's and ENTROPY's load
answers handle 0.
Lane XG-A, wave 7b: SILHOUETTE, KL_DIVERGENCE, TRUSTWORTHINESS, ROC_AUC and PR_CURVE are split in two halves
(`metrics_cluster_host_load`: the checks before the copies and the copies; `metrics_cluster_host_loaded`: the
checks after them and the oracles), so CLUSTER_OP_LOAD makes the copies with the caller's GIL held, as the
by-name exports did; the one-call operations run both halves in one call.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.hostptr import i32_ptr, read_i32, read_f32, f32_ptr
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from std.memory import unsafe_memcpy
from neighbors.impl.distance.detail.distance_cells import PD_EUCLIDEAN
from metrics.metrics_cluster_table import CLUSTER_OP_CONFUSION, CLUSTER_OP_PRF
from metrics.mojolearn_metrics_host_run import confusion_matrix_run
from metrics.host.metrics_host_entries_impl import check_classification
from metrics.host.classification_oracle import host_precision_recall_fscore
# lane seams (2026-12-10): the seven label-pair operation codes moved unchanged to core
from core.metric_codes import (
    CLUSTER_OP_RAND, CLUSTER_OP_ADJUSTED_RAND, CLUSTER_OP_MUTUAL_INFO, CLUSTER_OP_HOMOGENEITY,
    CLUSTER_OP_COMPLETENESS, CLUSTER_OP_V_MEASURE, CLUSTER_OP_FOWLKES_MALLOWS, CLUSTER_OP_MI_COUNTS,
)
from metrics.metrics_cluster_table import (
    CLUSTER_OP_HCV, CLUSTER_OP_SILHOUETTE,
    CLUSTER_OP_ENTROPY, CLUSTER_OP_KL_DIVERGENCE, CLUSTER_OP_TRUSTWORTHINESS, CLUSTER_OP_ROC_AUC, CLUSTER_OP_PR_CURVE,
    ClusterWordPtr, ClusterFloatPtr, cluster_ops_check_spans,
    CLUSTER_OP_SLOTS,
    CLUSTER_OP_LOAD, CLUSTER_OP_ON_LOADED, CLUSTER_OP_FREE, ClusterLoaded, cluster_loaded_words, cluster_loaded_keep,
    cluster_loaded_at, cluster_loaded_free,
)
from metrics.host.metrics_oracle import (
    host_adjusted_rand_score, host_fowlkes_mallows, host_homogeneity_score, host_mutual_info_counts, host_mutual_info_ptr,
    host_v_measure,
)
from metrics.host.classification_oracle import host_rand_score, host_kl_divergence, host_trustworthiness
from metrics.host.metrics_host_entries_impl import binary_ranking_checked
from metrics.host.metrics_oracle import host_entropy_ptr
from metrics.label_pair_admission import metrics_check_float_pair
from metrics.label_pair_admission import metrics_check_pair as _check_pair, metrics_check_range as _check_range
from metrics.mojolearn_metrics_host_run import homogeneity_completeness_v_measure_run, silhouette_run, precision_recall_curve_run


def metrics_cluster_host_run(operation: Int, yt_addr: Int, yp_addr: Int, n: Int, lower_word: Int, upper_word: Int,
                             beta: Float64, dst: ClusterFloatPtr) raises -> Int:
    """The host body of one operation (module note); answers the float64
    words written at `dst`."""
    var lower = Int32(lower_word)
    var upper = Int32(upper_word)
    if operation == CLUSTER_OP_MI_COUNTS:  # (the first input is the k x k counts, k the word `lower_word`; no labels)
        dst[unsafe_offset=0] = host_mutual_info_counts(read_i32(yt_addr, lower_word * lower_word), lower_word, n)
        return 1
    if operation == CLUSTER_OP_RAND:
        var yt = read_i32(yt_addr, max(0, n))
        var yp = read_i32(yp_addr, max(0, n))
        _check_pair(yt, yp, n)
        dst[unsafe_offset=0] = host_rand_score(yt, yp, n)
        return 1
    if operation == CLUSTER_OP_ADJUSTED_RAND:
        var yt = read_i32(yt_addr, n)
        var yp = read_i32(yp_addr, n)
        _check_pair(yt, yp, n)
        dst[unsafe_offset=0] = host_adjusted_rand_score(yt, yp, n)
        return 1
    if operation == CLUSTER_OP_MUTUAL_INFO:
        if n <= 0:
            raise Error("ValueError: metrics: n must be positive, got " + String(n))
        _check_range(lower, upper)
        dst[unsafe_offset=0] = host_mutual_info_ptr(i32_ptr(yt_addr), i32_ptr(yp_addr), n, lower, upper)
        return 1
    var yt = read_i32(yt_addr, n)
    var yp = read_i32(yp_addr, n)
    if operation == CLUSTER_OP_FOWLKES_MALLOWS:
        # the body admits its inputs, as the device body does (lane r3-small)
        dst[unsafe_offset=0] = host_fowlkes_mallows(yt, yp, n, lower, upper)
        return 1
    if operation == CLUSTER_OP_HCV:
        var hcv = homogeneity_completeness_v_measure_run(yt, yp, n, lower, upper, beta)
        dst[unsafe_offset=0] = hcv[0]
        dst[unsafe_offset=1] = hcv[1]
        dst[unsafe_offset=2] = hcv[2]
        return 3
    _check_pair(yt, yp, n)
    _check_range(lower, upper)
    if operation == CLUSTER_OP_HOMOGENEITY:
        dst[unsafe_offset=0] = host_homogeneity_score(yt, yp, n, lower, upper)
    elif operation == CLUSTER_OP_COMPLETENESS:
        dst[unsafe_offset=0] = host_homogeneity_score(yp, yt, n, lower, upper)
    elif operation == CLUSTER_OP_V_MEASURE:
        dst[unsafe_offset=0] = host_v_measure(yt, yp, n, lower, upper, beta)
    else:
        raise Error("ValueError: metrics cluster ops: unknown operation " + String(operation))
    return 1


# TOMBSTONE: `metrics_silhouette_host_run` (the body of the binding's by-name `silhouette` export, its last caller) deleted
# 2026-12-05 by lane R2-FUN with that export; code recoverable at 884a71c668. The doors' two-phase form runs
# `metrics_silhouette_host_loaded` on a CLUSTER_OP_LOAD handle's copies.


def metrics_silhouette_host_loaded(x: List[Float32], lab: List[Int32], n_rows: Int, n_cols: Int, n_labels: Int,
                                   chunk: Int, scores_addr: Int) raises -> Float32:
    """`metrics_silhouette_host_run` after its two copies (lane XG-A, wave 7b: the two-phase form runs it on a
    CLUSTER_OP_LOAD handle's copies): `silhouette_run` writing the coefficients at `scores_addr`; the mean."""
    return silhouette_run(x, lab, n_rows, n_cols, n_labels, chunk, f32_ptr(scores_addr))


def metrics_cluster_host_load(target: Int, first: Int, second: Int, p: ClusterWordPtr) raises -> ClusterLoaded:
    """The first half of the five two-phase targets' host bodies (lane XG-A, wave 7b; core/metrics_cluster_table.mojo
    "Two-phase operations"): the checks before the copies and the copies themselves, in the order and sizes the
    one-call bodies (and the by-name exports before them) made them. `p` points at the target's own p words.
    CLUSTER_OP_LOAD calls it with the GIL held; the one-call operations call it inside their caller's release."""
    var loaded = ClusterLoaded(target, cluster_loaded_words(target, p))
    if target == CLUSTER_OP_SILHOUETTE:
        loaded.first_f32 = read_f32(first, p[unsafe_offset=0] * p[unsafe_offset=1])
        loaded.second_i32 = read_i32(second, p[unsafe_offset=0])
    elif target == CLUSTER_OP_ROC_AUC or target == CLUSTER_OP_PR_CURVE:
        # lane typed-core-L8 wave 4f: the bodies of the former `roc_auc_score` / `precision_recall_curve` exports.
        var n = p[unsafe_offset=0]
        if n <= 0 or n > 2147483647:
            raise Error("ValueError: " + ("roc_auc_score" if target == CLUSTER_OP_ROC_AUC else "precision_recall_curve")
                        + ": invalid n")
        loaded.first_i32 = read_i32(first, n)
        loaded.second_f32 = read_f32(second, n)
    elif target == CLUSTER_OP_KL_DIVERGENCE:
        # the former `kl_divergence` export's two copies.
        loaded.first_f32 = read_f32(first, max(0, p[unsafe_offset=0]))
        loaded.second_f32 = read_f32(second, max(0, p[unsafe_offset=0]))
    elif target == CLUSTER_OP_PRF:
        # lane R3-FUN, wave 7 round 3: `metrics_prf_host_run`'s two copies (the former host
        # `precision_recall_fscore` export's `read_i32`, GIL held); its check follows them, in the second half.
        loaded.first_i32 = read_i32(first, max(0, p[unsafe_offset=0]))
        loaded.second_i32 = read_i32(second, max(0, p[unsafe_offset=0]))
    elif target == CLUSTER_OP_CONFUSION or target == CLUSTER_OP_ENTROPY:
        # never reached: the host CONFUSION / ENTROPY load copies nothing (metrics_cluster_host_v1 answers handle 0).
        raise Error("ValueError: metrics cluster ops: operation " + String(target) + " has no loaded form on the host")
    else:
        # CLUSTER_OP_TRUSTWORTHINESS (`cluster_loaded_words` refused every other target): the former
        # `trustworthiness` export's two copies (its size check follows them, in the second half).
        loaded.first_f32 = read_f32(first, max(0, p[unsafe_offset=0] * p[unsafe_offset=1]))
        loaded.second_f32 = read_f32(second, max(0, p[unsafe_offset=0] * p[unsafe_offset=2]))
    return loaded^


def metrics_cluster_host_loaded(mut loaded: ClusterLoaded, out0: Int, out1: Int, out2: Int) raises -> Int:
    """The second half of the five two-phase targets' host bodies (no Python; called with the GIL released): the
    checks that followed the copies, the oracles over the copies, the outputs at out0 .. out2
    (core/metrics_cluster_table.mojo "Two-phase operations"); answers the target's result word."""
    var target = loaded.target
    if target == CLUSTER_OP_SILHOUETTE:
        var rows = loaded.words[0]
        var cols = loaded.words[1]
        var k = loaded.words[2]
        var chunk = loaded.words[3]
        var mean: Float32
        if loaded.words[4] == PD_EUCLIDEAN:
            mean = metrics_silhouette_host_loaded(loaded.first_f32, loaded.second_i32, rows, cols, k, chunk, out0)
        else:  # another metric, and its aux word (metrics/silhouette_cells.mojo)
            mean = silhouette_run(loaded.first_f32, loaded.second_i32, rows, cols, k, chunk, f32_ptr(out0), loaded.words[4],
                                  loaded.words[5])
        ClusterFloatPtr(unsafe_from_address=out1)[] = Float64(mean)
        return 1
    if target == CLUSTER_OP_ROC_AUC or target == CLUSTER_OP_PR_CURVE:
        var n = loaded.words[0]
        if target == CLUSTER_OP_ROC_AUC:
            var result = binary_ranking_checked(loaded.first_i32, loaded.second_f32, n, False)
            f32_ptr(out0)[unsafe_offset=0] = result[0][0]
            return 1
        return precision_recall_curve_run(loaded.first_i32, loaded.second_f32, n, f32_ptr(out0), f32_ptr(out1),
                                          f32_ptr(out2))
    if target == CLUSTER_OP_KL_DIVERGENCE:
        var count = loaded.words[0]
        metrics_check_float_pair(loaded.first_f32, loaded.second_f32, count)
        ClusterFloatPtr(unsafe_from_address=out0)[] = Float64(host_kl_divergence(loaded.first_f32, loaded.second_f32, count))
        return 1
    if target == CLUSTER_OP_TRUSTWORTHINESS:
        var n = loaded.words[0]
        var m = loaded.words[1]
        var d = loaded.words[2]
        var neighbors = loaded.words[3]
        var batch = loaded.words[4]
        if n <= 0 or m <= 0 or d <= 0:
            raise Error("ValueError: trustworthiness: n, n_features and n_components must all be positive, got "
                        + String(n) + ", " + String(m) + ", " + String(d))
        ClusterFloatPtr(unsafe_from_address=out0)[] = host_trustworthiness(loaded.first_f32, loaded.second_f32, n, m, d, neighbors, batch, loaded.words[5] != 0)
        return 1
    if target == CLUSTER_OP_PRF:
        # lane R3-FUN: words [n, k, average, positive, zero_division, selected]; out0 the 3 * width + 3 float32.
        return _prf_host_loaded(loaded.first_i32, loaded.second_i32, loaded.words[0], loaded.words[1],
                                loaded.words[2], loaded.words[3], loaded.words[4], loaded.words[5], out0)
    raise Error("ValueError: metrics cluster ops: operation " + String(target) + " has no two-phase form")


def metrics_cluster_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        cluster_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = ClusterWordPtr(unsafe_from_address=aa)
        var p = ClusterWordPtr(unsafe_from_address=pp)
        var f = ClusterFloatPtr(unsafe_from_address=ff)
        var r = ClusterWordPtr(unsafe_from_address=result)
        if operation == CLUSTER_OP_SLOTS:
            # (2026-12-17) the device-input form: a host image has no resident store (no caller asks it here: the
            # entries keep nothing on the host column)
            raise Error("RuntimeError: metrics cluster ops: the host image keeps no device-resident inputs")
        if operation == CLUSTER_OP_LOAD:
            if p[unsafe_offset=0] == CLUSTER_OP_CONFUSION or p[unsafe_offset=0] == CLUSTER_OP_ENTROPY:
                # lane R3-FUN, wave 7 round 3: the host confusion and entropy bodies read the codes in place (their
                # by-name exports did, released): nothing to copy, handle 0, nothing allocated; the door runs the
                # one-call operation released, as before.
                ClusterWordPtr(unsafe_from_address=a[unsafe_offset=2])[] = 0
                r[] = 1
                return 0
            # lane XG-A, wave 7b: the target's checks and copies (GIL held by the caller) into a handle.
            var loaded = metrics_cluster_host_load(p[unsafe_offset=0], a[unsafe_offset=0], a[unsafe_offset=1], p.unsafe_offset(1))
            ClusterWordPtr(unsafe_from_address=a[unsafe_offset=2])[] = cluster_loaded_keep(loaded^)
            r[] = 1
            return 0
        if operation == CLUSTER_OP_ON_LOADED:
            var held = cluster_loaded_at(a[unsafe_offset=0])
            r[] = metrics_cluster_host_loaded(held[], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3])
            return 0
        if operation == CLUSTER_OP_FREE:
            cluster_loaded_free(a[unsafe_offset=0])
            r[] = 0
            return 0
        if (operation == CLUSTER_OP_SILHOUETTE or operation == CLUSTER_OP_ROC_AUC or operation == CLUSTER_OP_PR_CURVE
                or operation == CLUSTER_OP_KL_DIVERGENCE or operation == CLUSTER_OP_TRUSTWORTHINESS):
            # the one-call form: the same two halves in one call (out0 is a[2] for all five; SILHOUETTE's mean and
            # PR_CURVE's recall at a[3]; PR_CURVE's thresholds at a[4]).
            var loaded = metrics_cluster_host_load(operation, a[unsafe_offset=0], a[unsafe_offset=1], p)
            var out1 = a[unsafe_offset=3] if (operation == CLUSTER_OP_SILHOUETTE or operation == CLUSTER_OP_PR_CURVE) else 0
            var out2 = a[unsafe_offset=4] if operation == CLUSTER_OP_PR_CURVE else 0
            r[] = metrics_cluster_host_loaded(loaded, a[unsafe_offset=2], out1, out2)
            return 0
        if operation == CLUSTER_OP_CONFUSION:
            r[] = metrics_confusion_host_run(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], a[unsafe_offset=2])
            return 0
        if operation == CLUSTER_OP_PRF:
            r[] = metrics_prf_host_run(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5], a[unsafe_offset=2])
            return 0
        if operation == CLUSTER_OP_ENTROPY:
            # lane typed-core-L8 wave 4f: the body of bindings/_mojolearn_metrics_host.mojo's former `entropy` export.
            # the export's order (lane R2-FUN, wave 7 round 2): the labels' pointer (a null address refused, e.g.
            # an empty list's Array) before the positive-n and range refusals
            var lab = i32_ptr(a[unsafe_offset=0])
            if p[unsafe_offset=0] <= 0:
                raise Error("ValueError: entropy: n must be positive, got " + String(p[unsafe_offset=0]))
            _check_range(Int32(p[unsafe_offset=1]), Int32(p[unsafe_offset=2]))
            ClusterFloatPtr(unsafe_from_address=a[unsafe_offset=2])[] = host_entropy_ptr(lab, p[unsafe_offset=0], Int32(p[unsafe_offset=1]), Int32(p[unsafe_offset=2]))
            r[] = 1
            return 0
        r[] = metrics_cluster_host_run(operation, a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], f[unsafe_offset=0],
                                       ClusterFloatPtr(unsafe_from_address=a[unsafe_offset=2]))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct MetricsClusterHostAPI(Defaultable, Movable):
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(metrics_cluster_host_v1)


comptime _OPS_SLOT = ("MojolearnMetricsClusterHostIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                      else "MojolearnMetricsClusterHostFastV1")
# The publisher identity of this image's table (its entry list's address).
comptime METRICS_CLUSTER_HOST_API = SharedSlot[MetricsClusterHostAPI, _OPS_SLOT]


def metrics_confusion_host_run(yt_addr: Int, yp_addr: Int, n: Int, k: Int, normalization: Int,
                               address: Int) raises -> Int:
    """The body of bindings/_mojolearn_metrics_host.mojo's former
    `confusion_matrix` export (moved here unchanged, lane FW-MS wave 6;
    CLUSTER_OP_CONFUSION): the null-output refusal, the code vectors read in
    place, `confusion_matrix_run` (its own range check, then int64 counts for
    normalization 0, else float32 ratios, at `address`); answers k * k."""
    if address == 0:
        raise Error("ValueError: confusion_matrix: null output")
    var y = i32_ptr(yt_addr)
    var p = i32_ptr(yp_addr)
    confusion_matrix_run(y, p, n, k, normalization, address)
    return k * k


def metrics_prf_host_run(yt_addr: Int, yp_addr: Int, n: Int, k: Int, average: Int, positive: Int, zero: Int,
                         selected: Int, out_addr: Int) raises -> Int:
    """The body of bindings/_mojolearn_metrics_host.mojo's former
    `precision_recall_fscore` export (moved here unchanged, lane FW-MS wave 6;
    CLUSTER_OP_PRF): both code vectors copied once, `check_classification`,
    `host_precision_recall_fscore`'s values copied to `out_addr`; answers
    their count."""
    var y = read_i32(yt_addr, max(0, n))
    var p = read_i32(yp_addr, max(0, n))
    return _prf_host_loaded(y, p, n, k, average, positive, zero, selected, out_addr)


def _prf_host_loaded(y: List[Int32], p: List[Int32], n: Int, k: Int, average: Int, positive: Int, zero: Int,
                     selected: Int, out_addr: Int) raises -> Int:
    """`metrics_prf_host_run` after its two copies (lane R3-FUN, wave 7 round 3: the two-phase form runs it on a
    CLUSTER_OP_LOAD handle's copies): `check_classification`, the values copied to `out_addr`; their count."""
    var output = f32_ptr(out_addr)
    check_classification(y, p, n, k, False)
    var values = host_precision_recall_fscore(y, p, n, k, average, positive, zero, selected)
    unsafe_memcpy(dest=output, src=values.unsafe_ptr(), count=len(values))
    return len(values)
