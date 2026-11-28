# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for the `_mojolearn_metrics` family: the label, regression
and silhouette metrics (workstream E batch 2, lane/cpu-training-e2,
2026-09-14).

HOST ONLY. No DeviceContext, no kernel launch, no GPU. The arithmetic is
`metrics/host/metrics_oracle.mojo`, the second spelling of the integer
kernels (a count, a histogram, a contingency matrix) as serial loops and
of DEVIATION 653's slab tree for every float sum; that file's header names
every original by file and line. The validation is the GPU entry's, in the
GPU entry's words (`metrics/estimator.mojo`'s length checks, then the
kernels' own refusals), so a bad call raises the same error and nothing is
written on a refusal.

THE EXPORTED NAMES ARE THE GPU BINDING'S NAMES for what this covers
(`bindings/_mojolearn_metrics.mojo`): `accuracy_score`,
`adjusted_rand_score`, `entropy`, `mutual_info_score`,
`homogeneity_score`, `completeness_score`, `v_measure_score`, `r2_score`
and `silhouette`, each with the SAME address contract and `params` list
(repeated in the docstrings below and mirrored in
`python/mojolearn/_metrics_impl.py`), so `mojolearn.metrics` runs
unchanged on a CPU-only install through `_backend._HOST_MODULES`
(`"_mojolearn_metrics": "_mojolearn_metrics_host"`). The read-backs
`metrics_vendor` ("cpu") and `metrics_numeric_mode` (1) are the ones
`_metrics_impl._get_binding` and `_backend` consult.

THE SPECTRAL AND UMAP ENTRIES described in the next two paragraphs left this
binding with their code for `bindings/_mojolearn_spectral_host.mojo` and
`bindings/_mojolearn_umap_host.mojo` (lane binding-split-3, 2026-11-28); the
paragraphs are kept as they stood.

THE SPECTRAL CLUSTERING ENTRY (the spectral lane, same batch):
`spectral_fit_predict_dataset` under the GPU binding's name and eight-value
`params` list, over `spectral/host/spectral_oracle.mojo` (the host oracle
the device arm is gated against, moved there from spectral/checks/, plus
the k-NN graph, the symmetrize kernel and the k-means recluster restated
on the host); `python/mojolearn/_spectral_impl.py` runs unchanged. The
spectral-precomputed lane (2026-09-14) adds `spectral_fit_predict_graph`,
the GPU binding's precomputed affinity entry under its name and eight-value
`params` list, over `host_spectral_fit_predict_coo` (the same oracle, the
graph given as COO triples); the dense affinity's COO scan it needs,
`nonzero_f64_count` and `nonzero_f64_fill`, is in the core host binding.

THE UMAP ENTRIES (lane/cpu-training-umap-b, 2026-09-14):
`umap_fit_transform`, `umap_transform` and `umap_numeric_mode` under the
GPU binding's names, address contracts and 10/13 and 11/14 value `params`
lists, over `umap/host/umap_oracle.mojo` (the host k-NN, the fuzzy graph,
the spectral oracle for the initialization, and the IDENTICAL device epoch
fold restated vertex by vertex); `python/mojolearn/_umap_impl.py` runs
unchanged.

THE METRICS-CLASSIFICATION LANE (2026-09-14) adds the GPU binding's
remaining metric entries under their names and params lists: `rand_score`,
`roc_auc_score`, `precision_recall_curve`, `log_loss`, `confusion_matrix`,
`precision_recall_fscore`, `mean_squared_error`, `mean_absolute_error`,
`root_mean_squared_error`, `kl_divergence` and `trustworthiness`, over
`metrics/host/classification_oracle.mojo` (the log loss's probability
check, `probability_rows_f32`, is in the core host binding).

The GPU binding's OTHER entries (`graph_parallel_available`) are deliberately ABSENT here, so every lane that
reaches them keeps refusing BY NAME through `_HostBinding` until a lane
lands them.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.math import isfinite
from std.memory import unsafe_memcpy
from std.os import abort
from std.python import Python, PythonObject
# `_index`: this binding's, now the leaf the UMAP host binding imports too (lane binding-split-3).
from bindings.host_metrics_index_unpack import _index
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder

from core.hostptr import f32_ptr, read_f32, read_i32
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.hostptr import i32_ptr
from metrics.mojolearn_metrics_host_run import (
    homogeneity_completeness_v_measure_run, silhouette_run, precision_recall_curve_run, confusion_matrix_run,
)
from metrics.host.r2_entry_host import _r2_value, _r2_weighted_value, publish_metrics_r2_host
from bindings.py_balanced import py_setattr
from metrics.host.cluster_entry_host import METRICS_CLUSTER_HOST_API, metrics_cluster_host_run, metrics_cluster_host_v1
from core.metrics_cluster_table import (
    CLUSTER_OP_RAND, CLUSTER_OP_ADJUSTED_RAND, CLUSTER_OP_MUTUAL_INFO, CLUSTER_OP_HOMOGENEITY,
    CLUSTER_OP_COMPLETENESS, CLUSTER_OP_V_MEASURE, CLUSTER_OP_FOWLKES_MALLOWS, CLUSTER_OP_HCV,
    ClusterFloatPtr, cluster_ops_publish,
)
from metrics.host.metrics_oracle import (
    METRICS_ORACLE_HOST_SABOTAGE,
    host_accuracy_score,
    host_accuracy_score_ptr,
    host_adjusted_rand_score,
    host_entropy,
    host_entropy_ptr,
    host_fowlkes_mallows,
    host_weighted_accuracy,
    host_weighted_accuracy_ptr,
    host_weighted_r2,
    host_homogeneity_score,
    host_mutual_info,
    host_mutual_info_ptr,
    host_r2_score,
    host_v_measure,
)
from metrics.host.metrics_host_entries_impl import (
    binary_ranking_checked,
    check_classification,
    log_loss_inputs_check,
    regression_inputs_finite,
)
from metrics.label_pair_admission import (
    metrics_check_pair as _check_pair,
    metrics_check_float_pair as _check_float_pair,
    metrics_check_range as _check_range,
)
from metrics.host.classification_oracle import (
    MAX_CONFUSION_CLASSES,
    MAX_PRF_CLASSES,
    host_binary_ranking,
    host_confusion_matrix_f32,
    host_confusion_matrix_i64,
    host_kl_divergence,
    host_log_loss,
    host_precision_recall_fscore,
    host_rand_score,
    host_regression_error,
    host_regression_error_ptr,
    host_trustworthiness,
)


# `_index` moved whole to bindings/host_metrics_index_unpack.mojo (lane binding-split-3), imported above.


def _want(name: String, params: PythonObject, k: Int) raises:
    """`_want`, `bindings/_mojolearn_metrics.mojo`, verbatim."""
    if len(params) != k:
        raise Error(
            name + ": params must contain " + String(k) + " values, got "
            + String(len(params))
        )

def _cluster_export(operation: Int, y_true_addr: PythonObject, y_pred_addr: PythonObject, n: Int, lower: Int,
                    upper: Int, beta: Float64) raises -> PythonObject:
    """The cluster label-pair exports (lane mf-cluster5): THE ONE BODY the
    table entry runs (metrics_cluster_host_run), with the GIL released
    around it as the exports released it; `homogeneity_completeness_v_measure`
    answers its three values as a tuple."""
    var yt = _index(y_true_addr)
    var yp = _index(y_pred_addr)
    var out = List[Float64](length=3, fill=0.0)
    var dst = ClusterFloatPtr(unsafe_from_address=Int(out.unsafe_ptr()))
    var count = 0
    with GILReleased(Python()):
        count = metrics_cluster_host_run(operation, yt, yp, n, lower, upper, beta, dst)
    if count == 3:
        return Python.tuple(PythonObject(out[0]), PythonObject(out[1]), PythonObject(out[2]))
    return PythonObject(out[0])


def metrics_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def metrics_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def metrics_host_column_binding() raises -> PythonObject:
    """`column_name(TARGET_COLUMN)`, the comptime assert's witness: "cpu".
    THE COLUMN IS THE CPU COLUMN, OR THIS DOES NOT BUILD; the assert lives
    in a function body PyInit registers, so it is compiled in every build.
    `bindings/build_metrics_host.sh` passes -D MOJOLEARN_COLUMN_CPU."""
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "metrics host: this binding compiles the CPU column only; pass"
        " -D MOJOLEARN_COLUMN_CPU (bindings/build_metrics_host.sh does)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


# There is no `metrics_host_detected_column` read-back, for the reason
# 8d16ce2f removed it from the forest and byte LM host bindings: the detected
# column folds to the GPU of the machine that ran the build, so its name
# would land in the vendor-neutral binary. The comptime assert above is the
# check.


def metrics_host_sabotage_binding() raises -> PythonObject:
    """Whether this binary was built with -D MOJOLEARN_HOST_SABOTAGE=1 (the
    gate's negative control): every slab tree's chunk boundaries shifted by
    one value, a perturbed value read by accuracy, the adjusted Rand index,
    entropy, mutual information, r2 and the silhouette
    (`metrics/host/metrics_oracle.mojo`, THE NEGATIVE CONTROL); refused outside
    the gate as one set. The spectral recluster, spectral predict and UMAP
    perturbations this probe also answered left with their code for the
    spectral and UMAP host bindings (`spectral_host_sabotage`,
    `umap_host_sabotage`, lane binding-split-3)."""
    return PythonObject(METRICS_ORACLE_HOST_SABOTAGE)


# The GPU binding's names, same contract.


def metrics_vendor_binding() raises -> PythonObject:
    """"cpu". On a CPU-only install `_backend.vendor()` is "cpu" and the
    read-back cross-check expects that string from every host binding."""
    return PythonObject(String("cpu"))


def metrics_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: always 1 here, a host
    binding is IDENTICAL only (the build script refuses any other)."""
    return PythonObject(GLOBAL_NUMERIC_MODE)


# ===========================================================================
# Group A: the label metrics. int32 labels, one shape each.
# ===========================================================================


def accuracy_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::accuracy_score_py` on the host. `params`: `0 n`."""
    _want(String("accuracy_score"), params, 1)
    var n = _index(params[0])
    var yt = i32_ptr(_index(y_true_addr))
    var yp = i32_ptr(_index(y_pred_addr))
    var out = Float32(0.0)
    with GILReleased(Python()):
        out = host_accuracy_score_ptr(yt, yp, n)
    return PythonObject(Float64(out))


def adjusted_rand_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::adjusted_rand_index` on the host, RAW labels.
    `params`: `0 n`."""
    _want(String("adjusted_rand_score"), params, 1)
    var n = _index(params[0])
    var lower = 0
    var upper = 0
    var beta = 0.0
    return _cluster_export(CLUSTER_OP_ADJUSTED_RAND, y_true_addr, y_pred_addr, n, lower, upper, beta)


def entropy_binding(
    labels_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::entropy` on the host, in NATS. `params`: `0 n, 1
    lower_class_range, 2 upper_class_range`."""
    _want(String("entropy"), params, 3)
    var n = _index(params[0])
    var lower = Int32(_index(params[1]))
    var upper = Int32(_index(params[2]))
    var lab = i32_ptr(_index(labels_addr))
    var out = Float64(0.0)
    with GILReleased(Python()):
        if n <= 0:
            raise Error("entropy: n must be positive, got " + String(n))
        _check_range(lower, upper)
        out = host_entropy_ptr(lab, n, lower, upper)
    return PythonObject(out)


def mutual_info_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::mutual_info_score` on the host, in NATS. `params`:
    `0 n, 1 lower_class_range, 2 upper_class_range`."""
    _want(String("mutual_info_score"), params, 3)
    var n = _index(params[0])
    var lower = _index(params[1])
    var upper = _index(params[2])
    var beta = 0.0
    return _cluster_export(CLUSTER_OP_MUTUAL_INFO, y_true_addr, y_pred_addr, n, lower, upper, beta)


def accuracy_score_weighted_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    w_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Weighted accuracy on the host. `params`: `0 n`."""
    _want(String("accuracy_score_weighted"), params, 1)
    var n = _index(params[0])
    var yt = i32_ptr(_index(y_true_addr))
    var yp = i32_ptr(_index(y_pred_addr))
    var w = f32_ptr(_index(w_addr))
    var out = Float32(0.0)
    with GILReleased(Python()):
        if n <= 0:
            raise Error("metrics: n must be positive, got " + String(n))
        out = host_weighted_accuracy_ptr(yt, yp, w, n)
    return PythonObject(Float64(out))


def r2_score_weighted_binding(
    y_addr: PythonObject,
    y_hat_addr: PythonObject,
    w_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Weighted R2 on the host (`force_finite=True`). `params`: `0 n`."""
    _want(String("r2_score_weighted"), params, 1)
    var n = _index(params[0])
    var y_word = _index(y_addr)
    var yh_word = _index(y_hat_addr)
    var w_word = _index(w_addr)
    var out = Float32(0.0)
    with GILReleased(Python()):
        out = _r2_weighted_value(y_word, yh_word, w_word, n)
    return PythonObject(Float64(out))


def fowlkes_mallows_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """scikit-learn `fowlkes_mallows_score` on the host. `params`: `0 n, 1
    lower_class_range, 2 upper_class_range`."""
    _want(String("fowlkes_mallows_score"), params, 3)
    var n = _index(params[0])
    var lower = _index(params[1])
    var upper = _index(params[2])
    var beta = 0.0
    return _cluster_export(CLUSTER_OP_FOWLKES_MALLOWS, y_true_addr, y_pred_addr, n, lower, upper, beta)


def homogeneity_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::homogeneity_score` on the host. `params`: `0 n, 1
    lower_class_range, 2 upper_class_range`."""
    _want(String("homogeneity_score"), params, 3)
    var n = _index(params[0])
    var lower = _index(params[1])
    var upper = _index(params[2])
    var beta = 0.0
    return _cluster_export(CLUSTER_OP_HOMOGENEITY, y_true_addr, y_pred_addr, n, lower, upper, beta)


def completeness_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::completeness_score` on the host, the homogeneity of the
    swapped arrays. `params`: `0 n, 1 lower_class_range, 2
    upper_class_range`."""
    _want(String("completeness_score"), params, 3)
    var n = _index(params[0])
    var lower = _index(params[1])
    var upper = _index(params[2])
    var beta = 0.0
    return _cluster_export(CLUSTER_OP_COMPLETENESS, y_true_addr, y_pred_addr, n, lower, upper, beta)


def v_measure_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::v_measure` on the host with `beta` honored. `params`:
    `0 n, 1 lower_class_range, 2 upper_class_range, 3 beta (float)`."""
    _want(String("v_measure_score"), params, 4)
    var n = _index(params[0])
    var lower = _index(params[1])
    var upper = _index(params[2])
    var beta = Float64(py=params[3])
    return _cluster_export(CLUSTER_OP_V_MEASURE, y_true_addr, y_pred_addr, n, lower, upper, beta)


def homogeneity_completeness_v_measure_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`(homogeneity, completeness, v_measure)` on the host in one call: the
    two homogeneity folds the single entries ran (completeness = the
    swapped pair), the V-measure composed from them as `host_v_measure`
    composes it. `params`: `0 n, 1 lower_class_range, 2
    upper_class_range, 3 beta (float)`."""
    _want(String("homogeneity_completeness_v_measure"), params, 4)
    var n = _index(params[0])
    var lower = _index(params[1])
    var upper = _index(params[2])
    var beta = Float64(py=params[3])
    return _cluster_export(CLUSTER_OP_HCV, y_true_addr, y_pred_addr, n, lower, upper, beta)


# ===========================================================================
# Group B: r2. float32 in, float32 out.
# ===========================================================================


def r2_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::r2_score_py` on the host, the float overload
    (DEVIATIONS 653, 657). `params`: `0 n`."""
    _want(String("r2_score"), params, 1)
    var n = _index(params[0])
    var y_word = _index(y_true_addr)
    var yh_word = _index(y_pred_addr)
    var out = Float32(0.0)
    with GILReleased(Python()):
        out = _r2_value(y_word, yh_word, n)
    return PythonObject(Float64(out))


# ===========================================================================
# Group C: silhouette. Writes n_rows per-sample scores, returns their mean.
# ===========================================================================


def silhouette_binding(
    x_addr: PythonObject,
    labels_addr: PythonObject,
    scores_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::Batched::silhouette_score` on the host (DEVIATIONS 654,
    656). Writes `n_rows` float32 per-sample coefficients to `scores_addr`
    and returns their mean. `params`: `0 n_rows, 1 n_cols, 2 n_labels
    (labels mapped onto [0, n_labels-1]), 3 chunksize (validated >= 1,
    scheduling only)`."""
    _want(String("silhouette"), params, 4)
    var n_rows = _index(params[0])
    var n_cols = _index(params[1])
    var n_labels = _index(params[2])
    var chunk = _index(params[3])
    var x = read_f32(_index(x_addr), n_rows * n_cols)
    var lab = read_i32(_index(labels_addr), n_rows)
    var sp = f32_ptr(_index(scores_addr))
    var mean = Float32(0.0)
    with GILReleased(Python()):
        mean = silhouette_run(x, lab, n_rows, n_cols, n_labels, chunk, sp)
    return PythonObject(Float64(mean))


# TOMBSTONE: the by-name spectral exports (spectral_fit_predict_dataset/_graph/_dataset_state/_graph_state,
# spectral_predict, spectral_embedding_dataset/_graph) and their state writer deleted 2026-11-23 on
# lane/sab-host-missed-cls: no caller (SpectralClustering and SpectralEmbedding run spectral_native_api_v1; the
# bridge captured these names and nothing read them). Code recoverable at 4519097d38.


# ===========================================================================
# The metrics-classification lane (2026-09-14): the GPU binding's remaining
# metric entries, same names, same address contracts and params lists, over
# metrics/host/classification_oracle.mojo. Validation is the GPU binding's
# and metrics/estimator.mojo's, in their order and words.
# ===========================================================================


def rand_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::rand_index` on the host (DEVIATION 652). `params`:
    `0 n`."""
    _want(String("rand_score"), params, 1)
    var n = _index(params[0])
    var lower = 0
    var upper = 0
    var beta = 0.0
    return _cluster_export(CLUSTER_OP_RAND, y_true_addr, y_pred_addr, n, lower, upper, beta)


def _regression_error_entry(
    y_true_addr: PythonObject, y_pred_addr: PythonObject, params: PythonObject,
    absolute: Bool, root: Bool,
) raises -> PythonObject:
    _want(String("regression_error"), params, 1)
    var n = _index(params[0])
    var y = f32_ptr(_index(y_true_addr))
    var prediction = f32_ptr(_index(y_pred_addr))
    var result = Float32(0.0)
    with GILReleased(Python()):
        if n <= 0:
            raise Error("metrics: n must be positive, got " + String(n))
        regression_inputs_finite(y, prediction, n)
        result = host_regression_error_ptr(y, prediction, n, absolute, root)
    return PythonObject(Float64(result))


def mean_squared_error_binding(
    y_true_addr: PythonObject, y_pred_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    """`regression_error[False, False]` on the host. `params`: `0 n`."""
    return _regression_error_entry(y_true_addr, y_pred_addr, params, False, False)


def mean_absolute_error_binding(
    y_true_addr: PythonObject, y_pred_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    """`regression_error[True, False]` on the host. `params`: `0 n`."""
    return _regression_error_entry(y_true_addr, y_pred_addr, params, True, False)


def root_mean_squared_error_binding(
    y_true_addr: PythonObject, y_pred_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    """`regression_error[False, True]` on the host. `params`: `0 n`."""
    return _regression_error_entry(y_true_addr, y_pred_addr, params, False, True)


def roc_auc_score_binding(
    true_addr: PythonObject, score_addr: PythonObject, out_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    """Binary ROC AUC on the host. `params`: `0 n`; one float32 written."""
    _want(String("roc_auc_score"), params, 1)
    var n = _index(params[0])
    if n <= 0 or n > 2147483647:
        raise Error("roc_auc_score: invalid n")
    var y = read_i32(_index(true_addr), n)
    var scores = read_f32(_index(score_addr), n)
    var output = f32_ptr(_index(out_addr))
    with GILReleased(Python()):
        var result = binary_ranking_checked(y, scores, n, False)
        output[0] = result[0][0]
    return PythonObject(1)


def precision_recall_curve_binding(
    true_addr: PythonObject, score_addr: PythonObject, precision_addr: PythonObject,
    recall_addr: PythonObject, threshold_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    """Binary PR curve on the host. `params`: `0 n`; writes `m + 1`
    precisions and recalls and `m` thresholds, returns `m`."""
    _want(String("precision_recall_curve"), params, 1)
    var n = _index(params[0])
    if n <= 0 or n > 2147483647:
        raise Error("precision_recall_curve: invalid n")
    var y = read_i32(_index(true_addr), n)
    var scores = read_f32(_index(score_addr), n)
    var precision = f32_ptr(_index(precision_addr))
    var recall = f32_ptr(_index(recall_addr))
    var thresholds = f32_ptr(_index(threshold_addr))
    var m = 0
    with GILReleased(Python()):
        m = precision_recall_curve_run(y, scores, n, precision, recall, thresholds)
    return PythonObject(m)


def log_loss_binding(
    true_addr: PythonObject, probabilities_addr: PythonObject, out_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    """Log loss on the host. `params`: `0 n, 1 k, 2 normalize`; one float32
    written."""
    _want(String("log_loss"), params, 3)
    var n = _index(params[0])
    var k = _index(params[1])
    var normalize = _index(params[2])
    if n <= 0 or n > 2147483647 or k < 2 or k > 2147483647 // n:
        raise Error("log_loss: invalid input dimensions")
    var y = read_i32(_index(true_addr), n)
    var probability = read_f32(_index(probabilities_addr), n * k)
    var out = f32_ptr(_index(out_addr))
    with GILReleased(Python()):
        if len(y) < n or len(probability) < n * k or normalize < 0 or normalize > 1:
            raise Error("log_loss: invalid input length or normalization")
        log_loss_inputs_check(y, probability, n, k)
        out[0] = host_log_loss(y, probability, n, k, normalize)
    return PythonObject(1)


def confusion_matrix_binding(
    true_addr: PythonObject, pred_addr: PythonObject, out_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    """Confusion counts on the host. `params`: `0 n, 1 n_classes,
    2 normalization`; normalization 0 writes Int64 counts, 1 (true), 2
    (pred) and 3 (all) write Float32 ratios. Returns `k * k`."""
    _want(String("confusion_matrix"), params, 3)
    var n = _index(params[0])
    var k = _index(params[1])
    var normalization = _index(params[2])
    var address = _index(out_addr)
    if address == 0:
        raise Error("confusion_matrix: null output")
    var y = i32_ptr(_index(true_addr))
    var p = i32_ptr(_index(pred_addr))
    with GILReleased(Python()):
        confusion_matrix_run(y, p, n, k, normalization, address)
    return PythonObject(k * k)


def precision_recall_fscore_binding(
    true_addr: PythonObject, pred_addr: PythonObject, out_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    """Precision, recall and F1 on the host. `params`: `0 n, 1 k,
    2 average (0 None, 1 binary, 2 micro, 3 macro, 4 weighted), 3 pos_idx,
    4 zero_division, 5 n_selected`; writes `3 * width + 3` float32 values
    and returns that count."""
    _want(String("precision_recall_fscore"), params, 6)
    var n = _index(params[0])
    var k = _index(params[1])
    var average = _index(params[2])
    var positive = _index(params[3])
    var zero = _index(params[4])
    var selected = _index(params[5])
    var y = read_i32(_index(true_addr), max(0, n))
    var p = read_i32(_index(pred_addr), max(0, n))
    var output = f32_ptr(_index(out_addr))
    var written = 0
    with GILReleased(Python()):
        check_classification(y, p, n, k, False)
        var values = host_precision_recall_fscore(y, p, n, k, average, positive, zero, selected)
        unsafe_memcpy(dest=output, src=values.unsafe_ptr(), count=len(values))
        written = len(values)
    return PythonObject(written)


def kl_divergence_binding(
    p_addr: PythonObject,
    q_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::kl_divergence` on the host, the float overload
    (DEVIATIONS 653, 658), not normalized. `params`: `0 n`."""
    _want(String("kl_divergence"), params, 1)
    var n = _index(params[0])
    var p = read_f32(_index(p_addr), max(0, n))
    var q = read_f32(_index(q_addr), max(0, n))
    var out = Float32(0.0)
    with GILReleased(Python()):
        _check_float_pair(p, q, n)
        out = host_kl_divergence(p, q, n)
    return PythonObject(Float64(out))


def trustworthiness_binding(
    x_addr: PythonObject,
    x_embedded_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::trustworthiness_score<float, L2SqrtUnexpanded>` on the
    host (DEVIATION 655). `params`: `0 n, 1 m, 2 d, 3 n_neighbors,
    4 batch_size`."""
    _want(String("trustworthiness"), params, 5)
    var n = _index(params[0])
    var m = _index(params[1])
    var d = _index(params[2])
    var n_neighbors = _index(params[3])
    var batch_size = _index(params[4])
    var x = read_f32(_index(x_addr), max(0, n * m))
    var emb = read_f32(_index(x_embedded_addr), max(0, n * d))
    var out = Float64(0.0)
    with GILReleased(Python()):
        if n <= 0 or m <= 0 or d <= 0:
            raise Error(
                "trustworthiness: n, n_features and n_components must all be"
                " positive, got " + String(n) + ", " + String(m) + ", " + String(d)
            )
        out = host_trustworthiness(x, emb, n, m, d, n_neighbors, batch_size)
    return PythonObject(out)


# lane binding-split-3 (2026-11-28): Group F (UMAP fit_transform and transform: `_umap_ints`,
# `_umap_floats`, `umap_fit_transform`, `umap_fit_transform_ex`, `umap_transform`) moved verbatim to
# bindings/_mojolearn_umap_host.mojo.


def _publish_cluster_ops(module: PythonObject) raises:
    # lane binding-split-3: the UMAP half of this function (the CPU column of the UMAP operations
    # table, `umap_native_key`, UMAP's member entry) moved to bindings/_mojolearn_umap_host.mojo
    # `_publish_umap_ops`.
    # THE CLUSTER LABEL-PAIR METRICS TABLE (lane mf-cluster5, core/metrics_cluster_table.mojo):
    # rand / adjusted rand / mutual information / homogeneity / completeness / v-measure /
    # Fowlkes-Mallows, the bodies the exports above run; the public doors and the search scorers'
    # RUN read the key from `metrics_cluster_key` and resolve the entry once.
    var cluster_api = METRICS_CLUSTER_HOST_API.get_or_create_ptr()
    cluster_ops_publish(Int(GLOBAL_NUMERIC_MODE), 0, Int(cluster_api[].entries.unsafe_ptr()), metrics_cluster_host_v1)
    py_setattr(module, "metrics_cluster_key", Python.tuple(PythonObject(Int(GLOBAL_NUMERIC_MODE)), PythonObject(0)))


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_metrics_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
# lane binding-split-3 (2026-11-28): `spectral_native_api_v1` (its imports, the SPECTRAL_API slot) moved
# verbatim to bindings/_mojolearn_spectral_host.mojo.
def build__mojolearn_metrics_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_metrics_host")
        # R^2 for native callers in other modules (core/metrics_entry_table.mojo);
        # the Python r2_score entries below stay for mojolearn.metrics.
        publish_metrics_r2_host()
        module.def_function[metrics_host_numeric_mode_binding]("metrics_host_numeric_mode")
        module.def_function[metrics_host_vendor_binding]("metrics_host_vendor")
        module.def_function[metrics_host_column_binding]("metrics_host_column")
        module.def_function[metrics_host_sabotage_binding]("metrics_host_sabotage")
        module.def_function[metrics_vendor_binding]("metrics_vendor")
        module.def_function[metrics_numeric_mode_binding]("metrics_numeric_mode")
        module.def_function[accuracy_score_binding]("accuracy_score")
        module.def_function[adjusted_rand_score_binding]("adjusted_rand_score")
        module.def_function[entropy_binding]("entropy")
        module.def_function[mutual_info_score_binding]("mutual_info_score")
        module.def_function[fowlkes_mallows_score_binding]("fowlkes_mallows_score")
        module.def_function[accuracy_score_weighted_binding]("accuracy_score_weighted")
        module.def_function[r2_score_weighted_binding]("r2_score_weighted")
        module.def_function[homogeneity_score_binding]("homogeneity_score")
        module.def_function[completeness_score_binding]("completeness_score")
        module.def_function[v_measure_score_binding]("v_measure_score")
        module.def_function[homogeneity_completeness_v_measure_binding]("homogeneity_completeness_v_measure")
        module.def_function[r2_score_binding]("r2_score")
        module.def_function[silhouette_binding]("silhouette")
        module.def_function[rand_score_binding]("rand_score")
        module.def_function[mean_squared_error_binding]("mean_squared_error")
        module.def_function[mean_absolute_error_binding]("mean_absolute_error")
        module.def_function[root_mean_squared_error_binding]("root_mean_squared_error")
        module.def_function[roc_auc_score_binding]("roc_auc_score")
        module.def_function[precision_recall_curve_binding]("precision_recall_curve")
        module.def_function[log_loss_binding]("log_loss")
        module.def_function[confusion_matrix_binding]("confusion_matrix")
        module.def_function[precision_recall_fscore_binding]("precision_recall_fscore")
        module.def_function[kl_divergence_binding]("kl_divergence")
        module.def_function[trustworthiness_binding]("trustworthiness")
        # `umap_numeric_mode` stays registered here as the tier read-back alias the GPU binding keeps; the
        # UMAP entries left with their bodies for bindings/_mojolearn_umap_host.mojo (lane binding-split-3).
        module.def_function[metrics_numeric_mode_binding]("umap_numeric_mode")
        var published_module = module.finalize()
        _publish_cluster_ops(published_module)
        # lane binding-split-3: SpectralClustering's member entry is published by the spectral host binding
        # (bindings/_mojolearn_spectral_host.mojo), UMAP's table, key and member entry by the UMAP host binding.
        return published_module
    except error:
        abort(String("failed to create _mojolearn_metrics_host: ", error))
