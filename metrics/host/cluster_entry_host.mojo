# SPDX-License-Identifier: Apache-2.0
"""The CPU column of the cluster label-pair metrics table
(core/metrics_cluster_table.mojo, lane mf-cluster5): the host bodies of
bindings/_mojolearn_metrics_host.mojo's `rand_score`, `adjusted_rand_score`,
`mutual_info_score`, `homogeneity_score`, `completeness_score`,
`v_measure_score`, `fowlkes_mallows_score` and
`homogeneity_completeness_v_measure`, moved here unchanged (the same reads,
checks, refusal words and oracle calls, in their order) so the table entry
and the binding's Python exports run ONE body. Called with the GIL released;
no Python.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.hostptr import i32_ptr, read_i32, read_f32, f32_ptr
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from std.memory import unsafe_memcpy
from core.metrics_cluster_table import CLUSTER_OP_CONFUSION, CLUSTER_OP_PRF
from metrics.mojolearn_metrics_host_run import confusion_matrix_run
from metrics.host.metrics_host_entries_impl import check_classification
from metrics.host.classification_oracle import host_precision_recall_fscore
from core.metrics_cluster_table import (
    CLUSTER_OP_RAND, CLUSTER_OP_ADJUSTED_RAND, CLUSTER_OP_MUTUAL_INFO, CLUSTER_OP_HOMOGENEITY,
    CLUSTER_OP_COMPLETENESS, CLUSTER_OP_V_MEASURE, CLUSTER_OP_FOWLKES_MALLOWS, CLUSTER_OP_HCV, CLUSTER_OP_SILHOUETTE,
    CLUSTER_OP_ENTROPY, CLUSTER_OP_KL_DIVERGENCE, CLUSTER_OP_TRUSTWORTHINESS, CLUSTER_OP_ROC_AUC, CLUSTER_OP_PR_CURVE,
    ClusterWordPtr, ClusterFloatPtr, cluster_ops_check_spans,
)
from metrics.host.metrics_oracle import (
    host_adjusted_rand_score, host_fowlkes_mallows, host_homogeneity_score, host_mutual_info_ptr, host_v_measure,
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
    if operation == CLUSTER_OP_RAND:
        var yt = read_i32(yt_addr, max(0, n))
        var yp = read_i32(yp_addr, max(0, n))
        _check_pair(yt, yp, n)
        dst[0] = host_rand_score(yt, yp, n)
        return 1
    if operation == CLUSTER_OP_ADJUSTED_RAND:
        var yt = read_i32(yt_addr, n)
        var yp = read_i32(yp_addr, n)
        _check_pair(yt, yp, n)
        dst[0] = host_adjusted_rand_score(yt, yp, n)
        return 1
    if operation == CLUSTER_OP_MUTUAL_INFO:
        if n <= 0:
            raise Error("metrics: n must be positive, got " + String(n))
        _check_range(lower, upper)
        dst[0] = host_mutual_info_ptr(i32_ptr(yt_addr), i32_ptr(yp_addr), n, lower, upper)
        return 1
    var yt = read_i32(yt_addr, n)
    var yp = read_i32(yp_addr, n)
    if operation == CLUSTER_OP_FOWLKES_MALLOWS:
        # the body admits its inputs, as the device body does (lane r3-small)
        dst[0] = host_fowlkes_mallows(yt, yp, n, lower, upper)
        return 1
    if operation == CLUSTER_OP_HCV:
        var hcv = homogeneity_completeness_v_measure_run(yt, yp, n, lower, upper, beta)
        dst[0] = hcv[0]
        dst[1] = hcv[1]
        dst[2] = hcv[2]
        return 3
    _check_pair(yt, yp, n)
    _check_range(lower, upper)
    if operation == CLUSTER_OP_HOMOGENEITY:
        dst[0] = host_homogeneity_score(yt, yp, n, lower, upper)
    elif operation == CLUSTER_OP_COMPLETENESS:
        dst[0] = host_homogeneity_score(yp, yt, n, lower, upper)
    elif operation == CLUSTER_OP_V_MEASURE:
        dst[0] = host_v_measure(yt, yp, n, lower, upper, beta)
    else:
        raise Error("metrics cluster ops: unknown operation " + String(operation))
    return 1


def metrics_silhouette_host_run(x_addr: Int, labels_addr: Int, n_rows: Int, n_cols: Int, n_labels: Int,
                                chunk: Int, scores_addr: Int) raises -> Float32:
    """The body of bindings/_mojolearn_metrics_host.mojo's `silhouette`
    export (moved here unchanged, lane typed-core-L8 wave 4d; the export and
    the table entry's CLUSTER_OP_SILHOUETTE run it): X and the codes copied
    once, `silhouette_run` writing the coefficients at `scores_addr`; the
    mean. Called with the GIL released; no Python."""
    var x = read_f32(x_addr, n_rows * n_cols)
    var lab = read_i32(labels_addr, n_rows)
    return silhouette_run(x, lab, n_rows, n_cols, n_labels, chunk, f32_ptr(scores_addr))


def metrics_cluster_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        cluster_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = ClusterWordPtr(unsafe_from_address=aa)
        var p = ClusterWordPtr(unsafe_from_address=pp)
        var f = ClusterFloatPtr(unsafe_from_address=ff)
        var r = ClusterWordPtr(unsafe_from_address=result)
        if operation == CLUSTER_OP_SILHOUETTE:
            var mean = metrics_silhouette_host_run(a[0], a[1], p[0], p[1], p[2], p[3], a[2])
            ClusterFloatPtr(unsafe_from_address=a[3])[] = Float64(mean)
            r[] = 1
            return 0
        if operation == CLUSTER_OP_CONFUSION:
            r[] = metrics_confusion_host_run(a[0], a[1], p[0], p[1], p[2], a[2])
            return 0
        if operation == CLUSTER_OP_PRF:
            r[] = metrics_prf_host_run(a[0], a[1], p[0], p[1], p[2], p[3], p[4], p[5], a[2])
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
                var result = binary_ranking_checked(y, scores, n, False)
                f32_ptr(a[2])[0] = result[0][0]
                r[] = 1
            else:
                r[] = precision_recall_curve_run(y, scores, n, f32_ptr(a[2]), f32_ptr(a[3]), f32_ptr(a[4]))
            return 0
        if operation == CLUSTER_OP_ENTROPY:
            # lane typed-core-L8 wave 4f: the body of bindings/_mojolearn_metrics_host.mojo's former `entropy` export.
            if p[0] <= 0:
                raise Error("entropy: n must be positive, got " + String(p[0]))
            _check_range(Int32(p[1]), Int32(p[2]))
            ClusterFloatPtr(unsafe_from_address=a[2])[] = host_entropy_ptr(i32_ptr(a[0]), p[0], Int32(p[1]), Int32(p[2]))
            r[] = 1
            return 0
        if operation == CLUSTER_OP_KL_DIVERGENCE:
            # the former `kl_divergence` export.
            var pv = read_f32(a[0], max(0, p[0]))
            var qv = read_f32(a[1], max(0, p[0]))
            metrics_check_float_pair(pv, qv, p[0])
            ClusterFloatPtr(unsafe_from_address=a[2])[] = Float64(host_kl_divergence(pv, qv, p[0]))
            r[] = 1
            return 0
        if operation == CLUSTER_OP_TRUSTWORTHINESS:
            # the former `trustworthiness` export.
            var x = read_f32(a[0], max(0, p[0] * p[1]))
            var emb = read_f32(a[1], max(0, p[0] * p[2]))
            if p[0] <= 0 or p[1] <= 0 or p[2] <= 0:
                raise Error("trustworthiness: n, n_features and n_components must all be positive, got "
                            + String(p[0]) + ", " + String(p[1]) + ", " + String(p[2]))
            ClusterFloatPtr(unsafe_from_address=a[2])[] = host_trustworthiness(x, emb, p[0], p[1], p[2], p[3], p[4])
            r[] = 1
            return 0
        r[] = metrics_cluster_host_run(operation, a[0], a[1], p[0], p[1], p[2], f[0],
                                       ClusterFloatPtr(unsafe_from_address=a[2]))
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
        raise Error("confusion_matrix: null output")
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
    var output = f32_ptr(out_addr)
    check_classification(y, p, n, k, False)
    var values = host_precision_recall_fscore(y, p, n, k, average, positive, zero, selected)
    unsafe_memcpy(dest=output, src=values.unsafe_ptr(), count=len(values))
    return len(values)
