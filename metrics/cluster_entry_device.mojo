# SPDX-License-Identifier: Apache-2.0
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
"""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from std.memory import unsafe_memcpy
from core.hostptr import read_i32, read_f32, f32_ptr
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from core.metrics_cluster_table import (
    CLUSTER_OP_RAND, CLUSTER_OP_ADJUSTED_RAND, CLUSTER_OP_MUTUAL_INFO, CLUSTER_OP_HOMOGENEITY,
    CLUSTER_OP_COMPLETENESS, CLUSTER_OP_V_MEASURE, CLUSTER_OP_FOWLKES_MALLOWS, CLUSTER_OP_HCV, CLUSTER_OP_SILHOUETTE,
    CLUSTER_OP_ENTROPY, CLUSTER_OP_KL_DIVERGENCE, CLUSTER_OP_TRUSTWORTHINESS, CLUSTER_OP_ROC_AUC, CLUSTER_OP_PR_CURVE,
    ClusterWordPtr, ClusterFloatPtr, cluster_ops_check_spans, CLUSTER_OP_CONFUSION, CLUSTER_OP_PRF,
)
from metrics.mojolearn_metrics_run import precision_recall_curve_run, confusion_matrix_run
from metrics.estimator import (
    adjusted_rand_score_host, completeness_score_host, fowlkes_mallows_score_host, homogeneity_score_host,
    mutual_info_score_host, rand_score_host, v_measure_score_host, homogeneity_completeness_v_measure_host,
    silhouette_host, entropy_host, kl_divergence_host, trustworthiness_host, binary_ranking_host,
    precision_recall_fscore_host,
)


def metrics_cluster_device_run(operation: Int, yt_addr: Int, yp_addr: Int, n: Int, lower_word: Int,
                               upper_word: Int, beta: Float64, dst: ClusterFloatPtr) raises -> Int:
    """The device body of one operation (module note); answers the float64
    words written at `dst`."""
    var lower = Int32(lower_word)
    var upper = Int32(upper_word)
    # `_load_i32` (metrics/mojolearn_metrics_run.mojo): the labels copied once
    var yt = read_i32(yt_addr, max(0, n))
    var yp = read_i32(yp_addr, max(0, n))
    if operation == CLUSTER_OP_RAND:
        dst[0] = rand_score_host(yt, yp, n)
        return 1
    if operation == CLUSTER_OP_ADJUSTED_RAND:
        dst[0] = adjusted_rand_score_host(yt, yp, n)
        return 1
    if operation == CLUSTER_OP_MUTUAL_INFO:
        dst[0] = mutual_info_score_host(yt, yp, n, lower, upper)
        return 1
    if operation == CLUSTER_OP_FOWLKES_MALLOWS:
        dst[0] = fowlkes_mallows_score_host(yt, yp, n, lower, upper)
        return 1
    if operation == CLUSTER_OP_HOMOGENEITY:
        dst[0] = homogeneity_score_host(yt, yp, n, lower, upper)
        return 1
    if operation == CLUSTER_OP_COMPLETENESS:
        dst[0] = completeness_score_host(yt, yp, n, lower, upper)
        return 1
    if operation == CLUSTER_OP_V_MEASURE:
        dst[0] = v_measure_score_host(yt, yp, n, lower, upper, beta)
        return 1
    if operation == CLUSTER_OP_HCV:
        var h = Float64(0.0)
        var c = Float64(0.0)
        var v = Float64(0.0)
        homogeneity_completeness_v_measure_host(yt, yp, n, lower, upper, beta, h, c, v)
        dst[0] = h
        dst[1] = c
        dst[2] = v
        return 3
    raise Error("metrics cluster ops: unknown operation " + String(operation))


def metrics_silhouette_device_run(x_addr: Int, labels_addr: Int, n_rows: Int, n_cols: Int, n_labels: Int,
                                  chunk: Int, scores_addr: Int) raises -> Float32:
    """The body of bindings/_mojolearn_metrics.mojo's `silhouette` export
    (moved here unchanged, lane typed-core-L8 wave 4d; the export and the
    table entry's CLUSTER_OP_SILHOUETTE run it): X and the codes copied once,
    `silhouette_host`, the n_rows coefficients copied to `scores_addr`; the
    mean. Called with the GIL released; no Python."""
    var x = read_f32(x_addr, max(0, n_rows * n_cols))  # `_load_f32`
    var lab = read_i32(labels_addr, max(0, n_rows))  # `_load_i32`
    var sp = f32_ptr(scores_addr)
    var scores = List[Float32]()
    var mean = silhouette_host(x, lab, n_rows, n_cols, n_labels, chunk, scores)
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
        raise Error("confusion_matrix: null output")
    var y = read_i32(yt_addr, max(0, n))
    var p = read_i32(yp_addr, max(0, n))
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
    var output = f32_ptr(out_addr)
    var values = precision_recall_fscore_host(y, p, n, k, average, positive, zero, selected)
    unsafe_memcpy(dest=output, src=values.unsafe_ptr(), count=len(values))
    return len(values)


def metrics_cluster_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        cluster_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = ClusterWordPtr(unsafe_from_address=aa)
        var p = ClusterWordPtr(unsafe_from_address=pp)
        var f = ClusterFloatPtr(unsafe_from_address=ff)
        var r = ClusterWordPtr(unsafe_from_address=result)
        if operation == CLUSTER_OP_SILHOUETTE:
            var mean = metrics_silhouette_device_run(a[0], a[1], p[0], p[1], p[2], p[3], a[2])
            ClusterFloatPtr(unsafe_from_address=a[3])[] = Float64(mean)
            r[] = 1
            return 0
        if operation == CLUSTER_OP_CONFUSION:
            r[] = metrics_confusion_device_run(a[0], a[1], p[0], p[1], p[2], a[2])
            return 0
        if operation == CLUSTER_OP_PRF:
            r[] = metrics_prf_device_run(a[0], a[1], p[0], p[1], p[2], p[3], p[4], p[5], a[2])
            return 0
        if operation == CLUSTER_OP_ROC_AUC or operation == CLUSTER_OP_PR_CURVE:
            # lane typed-core-L8 wave 4f: the bodies of the former `roc_auc_score` / `precision_recall_curve` exports.
            var n = p[0]
            if n <= 0 or n > 2147483647:
                raise Error(("roc_auc_score" if operation == CLUSTER_OP_ROC_AUC else "precision_recall_curve")
                            + ": invalid n")
            var y = read_i32(a[0], n)
            var scores = read_f32(a[1], n)
            if operation == CLUSTER_OP_ROC_AUC:
                var result = binary_ranking_host[False](y, scores, n)
                f32_ptr(a[2]).unsafe_store(0, result[0][0])
                r[] = 1
            else:
                r[] = precision_recall_curve_run(y, scores, n, f32_ptr(a[2]), f32_ptr(a[3]), f32_ptr(a[4]))
            return 0
        if operation == CLUSTER_OP_ENTROPY:
            # lane typed-core-L8 wave 4f: the body of bindings/_mojolearn_metrics.mojo's former `entropy` export.
            var lab = read_i32(a[0], max(0, p[0]))
            ClusterFloatPtr(unsafe_from_address=a[2])[] = entropy_host(lab, p[0], Int32(p[1]), Int32(p[2]))
            r[] = 1
            return 0
        if operation == CLUSTER_OP_KL_DIVERGENCE:
            # the former `kl_divergence` export: both operands copied once, the float32 answer widened.
            var pv = read_f32(a[0], max(0, p[0]))
            var qv = read_f32(a[1], max(0, p[0]))
            ClusterFloatPtr(unsafe_from_address=a[2])[] = Float64(kl_divergence_host(pv, qv, p[0]))
            r[] = 1
            return 0
        if operation == CLUSTER_OP_TRUSTWORTHINESS:
            # the former `trustworthiness` export.
            var x = read_f32(a[0], max(0, p[0] * p[1]))
            var emb = read_f32(a[1], max(0, p[0] * p[2]))
            ClusterFloatPtr(unsafe_from_address=a[2])[] = trustworthiness_host(x, emb, p[0], p[1], p[2], p[3], p[4])
            r[] = 1
            return 0
        r[] = metrics_cluster_device_run(operation, a[0], a[1], p[0], p[1], p[2], f[0],
                                         ClusterFloatPtr(unsafe_from_address=a[2]))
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
