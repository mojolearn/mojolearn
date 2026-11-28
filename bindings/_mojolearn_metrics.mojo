# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary for the verified metrics kernels.

Kept in a SEPARATE extension, like `_mojolearn_estimators.mojo`, so an
independently changing binding does not become a merge point. Arrays cross
as borrowed NumPy addresses; every device buffer and context lives for one
call and no pointer is retained past the call that was handed it.

SpectralClustering / SpectralEmbedding and UMAP shared this extension until
lane binding-split-3 (2026-11-28) gave them their own bindings,
`bindings/_mojolearn_spectral.mojo` (release family cluster) and
`bindings/_mojolearn_umap.mojo` (release family decomp), so a metrics edit no
longer rebuilds and re-records their lanes and the reverse. The spectral
paragraphs below are kept as they stood; they describe the spectral binding.

WHY THE SCALARS ARRIVE AS ONE LIST. `PythonModuleBuilder.def_function`
infers its signature from arity and stops working above roughly nine
arguments. Buffer addresses go positionally, every scalar goes in one
`params` list, and **THE ORDER OF THAT LIST IS WRITTEN OUT IN A COMMENT ON
BOTH SIDES IN THE SAME WORDS** -- here and in
`python/mojolearn/_metrics_impl.py` / `_spectral_impl.py`. A silent
reordering here is a WRONG ANSWER rather than a failure, so every entry
below also checks `len(params)` and names the count it wanted.

THE CERTIFICATION STATUS OF THE TWO LANES IS NOT THE SAME, and a reader of
this file should know which is which before believing a number that comes
out of it:

  * `metrics/` is CERTIFIED bit-identical Apple M4 <-> NVIDIA H100 <-> AMD
    MI325X at leg 11 (`archive/evidence/E3_RESULTS.md` round 11, commit 144aa5b, section 7,
    34 stages), on the 34-stage card of that commit. The card has since
    grown to 61 stages on Apple only; the three-vendor leg on the GROWN card
    is OWED (`metrics/README.md` Status).
  * `spectral/` has run on ONE Apple M4 and NOWHERE ELSE. Its contract says
    so in section 10: "no cross-vendor result of any kind". It is not in
    `tools/e1_bootstrap.sh` phase 8, it has no card in either leg-11 lane
    directory, and `tools/e3_round_judge.sh` section 7 does not name it.

Neither of those sentences may be softened in this file or in the Python
wrappers without a leg to point at.
"""

# DEVIATION 2486: shared byte-preserving host copies.
from core.experiment_guards_base import BASE_GUARDS_OK
from bindings.device_plan_binding_pack import device_plan_enter_binding, device_plan_exit_binding, device_plan_log_binding
from metrics.mojolearn_metrics_run import (
    _f32_ptr, _i32_ptr, _load_i32, _load_f32,
    precision_recall_curve_run, confusion_matrix_run,
)
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder

from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
# This binding's ONE process-lifetime DeviceContext slot
# ("MojolearnMetricsContext*V3", core/neural_context.mojo) is now named by
# its users: umap/ops_entry_device.mojo, metrics/estimator.mojo and the
# spectral modules (the UMAP and spectral modules now in their own bindings,
# bindings/_mojolearn_umap.mojo and _mojolearn_spectral.mojo, lane
# binding-split-3: one named slot per process whichever binary creates it).
from metrics.r2_entry_device import _r2_value, _r2_weighted_value, publish_metrics_r2_device

from std.memory import unsafe_memcpy
from core.neighbors_entry_table import neighbors_vendor_word
from bindings.py_balanced import py_setattr
from metrics.cluster_entry_device import METRICS_CLUSTER_DEVICE_API, metrics_cluster_device_run, metrics_cluster_device_v1
from core.metrics_cluster_table import (
    CLUSTER_OP_RAND, CLUSTER_OP_ADJUSTED_RAND, CLUSTER_OP_MUTUAL_INFO, CLUSTER_OP_HOMOGENEITY,
    CLUSTER_OP_COMPLETENESS, CLUSTER_OP_V_MEASURE, CLUSTER_OP_FOWLKES_MALLOWS, CLUSTER_OP_HCV,
    ClusterFloatPtr, cluster_ops_publish,
)

from metrics.estimator import (
    accuracy_score_host,
    accuracy_score_weighted_host,
    adjusted_rand_score_host,
    completeness_score_host,
    entropy_host,
    fowlkes_mallows_score_host,
    homogeneity_score_host,
    kl_divergence_host,
    mutual_info_score_host,
    r2_score_host,
    r2_score_weighted_host,
    regression_error_host,
    log_loss_host,
    binary_ranking_host,
    precision_recall_fscore_host,
    rand_score_host,
    silhouette_host,
    trustworthiness_host,
    v_measure_score_host,
    homogeneity_completeness_v_measure_host,
)
from metrics.slot_entry_device import metric_slot_run
from metrics.slot_ops import MS_HCV
from metrics.slot_inputs import metric_slot_create


def _want(name: String, params: PythonObject, k: Int) raises:
    if len(params) != k:
        raise Error(
            name + ": params must contain " + String(k) + " values, got "
            + String(len(params))
        )

def _cluster_export(operation: Int, y_true_addr: PythonObject, y_pred_addr: PythonObject, n: Int, lower: Int,
                    upper: Int, beta: Float64) raises -> PythonObject:
    """The cluster label-pair exports (lane mf-cluster5): THE ONE BODY the
    table entry runs (metrics_cluster_device_run), with the GIL released
    around it as the exports released it; `homogeneity_completeness_v_measure`
    answers its three values as a tuple."""
    var yt = Int(py=y_true_addr)
    var yp = Int(py=y_pred_addr)
    var out = List[Float64](length=3, fill=0.0)
    var dst = ClusterFloatPtr(unsafe_from_address=Int(out.unsafe_ptr()))
    var count = 0
    with GILReleased(Python()):
        count = metrics_cluster_device_run(operation, yt, yp, n, lower, upper, beta, dst)
    if count == 3:
        return Python.tuple(PythonObject(out[0]), PythonObject(out[1]), PythonObject(out[2]))
    return PythonObject(out[0])


# ===========================================================================
# Group A: the label metrics. int32 labels, one shape each.
# ===========================================================================


def accuracy_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::accuracy_score_py`: the fraction of agreeing positions.

    `params`, in this exact order (mirrored in
    `python/mojolearn/_metrics_impl.py`):

        0  n
    """
    _want(String("accuracy_score"), params, 1)
    var n = Int(py=params[0])
    var yt = _load_i32(Int(py=y_true_addr), n)
    var yp = _load_i32(Int(py=y_pred_addr), n)
    var out = Float32(0.0)
    with GILReleased(Python()):
        out = accuracy_score_host(yt, yp, n)
    return PythonObject(Float64(out))


def rand_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::rand_index` (DEVIATION 652).

    `params`, in this exact order (mirrored in
    `python/mojolearn/_metrics_impl.py`):

        0  n
    """
    _want(String("rand_score"), params, 1)
    var n = Int(py=params[0])
    var lower = 0
    var upper = 0
    var beta = 0.0
    return _cluster_export(CLUSTER_OP_RAND, y_true_addr, y_pred_addr, n, lower, upper, beta)


def adjusted_rand_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::adjusted_rand_index`, the int32 instantiation. Takes
    RAW labels: this entry has no label range, because theirs has none.

    `params`, in this exact order (mirrored in
    `python/mojolearn/_metrics_impl.py`):

        0  n
    """
    _want(String("adjusted_rand_score"), params, 1)
    var n = Int(py=params[0])
    var lower = 0
    var upper = 0
    var beta = 0.0
    return _cluster_export(CLUSTER_OP_ADJUSTED_RAND, y_true_addr, y_pred_addr, n, lower, upper, beta)


def entropy_binding(
    labels_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::entropy`, in NATS (DEVIATIONS 650, 651).

    `params`, in this exact order (mirrored in
    `python/mojolearn/_metrics_impl.py`):

        0  n
        1  lower_class_range
        2  upper_class_range
    """
    _want(String("entropy"), params, 3)
    var n = Int(py=params[0])
    var lower = Int32(Int(py=params[1]))
    var upper = Int32(Int(py=params[2]))
    var lab = _load_i32(Int(py=labels_addr), n)
    var out = Float64(0.0)
    with GILReleased(Python()):
        out = entropy_host(lab, n, lower, upper)
    return PythonObject(out)


def mutual_info_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::mutual_info_score`, in NATS (DEVIATIONS 650, 651).

    `params`, in this exact order (mirrored in
    `python/mojolearn/_metrics_impl.py`):

        0  n
        1  lower_class_range
        2  upper_class_range
    """
    _want(String("mutual_info_score"), params, 3)
    var n = Int(py=params[0])
    var lower = Int(py=params[1])
    var upper = Int(py=params[2])
    var beta = 0.0
    return _cluster_export(CLUSTER_OP_MUTUAL_INFO, y_true_addr, y_pred_addr, n, lower, upper, beta)


def accuracy_score_weighted_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    w_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Weighted accuracy (`metrics/impl/weighted_scores.mojo`), scikit-learn's
    `np.average(y_true == y_pred, weights=w)` in Float32.

    `params`, in this exact order (matched in
    `python/mojolearn/_metrics_impl.py`):

        0  n
    """
    _want(String("accuracy_score_weighted"), params, 1)
    var n = Int(py=params[0])
    var yt = _load_i32(Int(py=y_true_addr), n)
    var yp = _load_i32(Int(py=y_pred_addr), n)
    var w = _load_f32(Int(py=w_addr), n)
    var out = Float32(0.0)
    with GILReleased(Python()):
        out = accuracy_score_weighted_host(yt, yp, w, n)
    return PythonObject(Float64(out))


def r2_score_weighted_binding(
    y_addr: PythonObject,
    y_hat_addr: PythonObject,
    w_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Weighted R2 (`metrics/impl/weighted_scores.mojo`), scikit-learn's
    weighted `r2_score` with `force_finite=True`, Float32.

    `params`, in this exact order (matched in
    `python/mojolearn/_metrics_impl.py`):

        0  n
    """
    _want(String("r2_score_weighted"), params, 1)
    var n = Int(py=params[0])
    var y_word = Int(py=y_addr)
    var yh_word = Int(py=y_hat_addr)
    var w_word = Int(py=w_addr)
    var out = Float32(0.0)
    with GILReleased(Python()):
        out = _r2_weighted_value(y_word, yh_word, w_word, n)
    return PythonObject(Float64(out))


def fowlkes_mallows_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """scikit-learn `fowlkes_mallows_score` (cuML has none) over the device
    contingency matrix (`metrics/impl/fowlkes_mallows.mojo`).

    `params`, in this exact order (matched in
    `python/mojolearn/_metrics_impl.py`):

        0  n
        1  lower_class_range
        2  upper_class_range
    """
    _want(String("fowlkes_mallows_score"), params, 3)
    var n = Int(py=params[0])
    var lower = Int(py=params[1])
    var upper = Int(py=params[2])
    var beta = 0.0
    return _cluster_export(CLUSTER_OP_FOWLKES_MALLOWS, y_true_addr, y_pred_addr, n, lower, upper, beta)


def homogeneity_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::homogeneity_score`.

    `params`, in this exact order (mirrored in
    `python/mojolearn/_metrics_impl.py`):

        0  n
        1  lower_class_range
        2  upper_class_range
    """
    _want(String("homogeneity_score"), params, 3)
    var n = Int(py=params[0])
    var lower = Int(py=params[1])
    var upper = Int(py=params[2])
    var beta = 0.0
    return _cluster_export(CLUSTER_OP_HOMOGENEITY, y_true_addr, y_pred_addr, n, lower, upper, beta)


def completeness_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::completeness_score` (RAFT's homogeneity with the two
    arrays swapped, so the TRANSPOSED fold).

    `params`, in this exact order (mirrored in
    `python/mojolearn/_metrics_impl.py`):

        0  n
        1  lower_class_range
        2  upper_class_range
    """
    _want(String("completeness_score"), params, 3)
    var n = Int(py=params[0])
    var lower = Int(py=params[1])
    var upper = Int(py=params[2])
    var beta = 0.0
    return _cluster_export(CLUSTER_OP_COMPLETENESS, y_true_addr, y_pred_addr, n, lower, upper, beta)


def v_measure_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::v_measure` with `beta` honored.

    `params`, in this exact order (mirrored in
    `python/mojolearn/_metrics_impl.py`):

        0  n
        1  lower_class_range
        2  upper_class_range
        3  beta               (float)
    """
    _want(String("v_measure_score"), params, 4)
    var n = Int(py=params[0])
    var lower = Int(py=params[1])
    var upper = Int(py=params[2])
    var beta = Float64(py=params[3])
    return _cluster_export(CLUSTER_OP_V_MEASURE, y_true_addr, y_pred_addr, n, lower, upper, beta)


def homogeneity_completeness_v_measure_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`(homogeneity, completeness, v_measure)` of one remapped label pair in
    one call: the labels uploaded once, the same values the three single
    entries return. `params` as `v_measure_score`: `0 n, 1
    lower_class_range, 2 upper_class_range, 3 beta (float)`."""
    _want(String("homogeneity_completeness_v_measure"), params, 4)
    var n = Int(py=params[0])
    var lower = Int(py=params[1])
    var upper = Int(py=params[2])
    var beta = Float64(py=params[3])
    return _cluster_export(CLUSTER_OP_HCV, y_true_addr, y_pred_addr, n, lower, upper, beta)


# ===========================================================================
# Group B: r2 and KL divergence. float32 in, float32 out.
# ===========================================================================


def r2_score_binding(
    y_true_addr: PythonObject,
    y_pred_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::r2_score_py`, the float overload (DEVIATIONS 653, 657).

    `params`, in this exact order (mirrored in
    `python/mojolearn/_metrics_impl.py`):

        0  n
    """
    _want(String("r2_score"), params, 1)
    var n = Int(py=params[0])
    var y_word = Int(py=y_true_addr)
    var yh_word = Int(py=y_pred_addr)
    var out = Float32(0.0)
    with GILReleased(Python()):
        out = _r2_value(y_word, yh_word, n)
    return PythonObject(Float64(out))



def regression_error_binding[absolute: Bool = False, root: Bool = False](
    y_true_addr: PythonObject, y_pred_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    # params[0] = n; finite 1-D Float32, unweighted. Entire reduction is GPU.
    _want(String("regression_error"), params, 1)
    var n = Int(py=params[0])
    var y = _load_f32(Int(py=y_true_addr), n)
    var prediction = _load_f32(Int(py=y_pred_addr), n)
    var result = Float32(0.0)
    with GILReleased(Python()):
        result = regression_error_host[absolute, root](y, prediction, n)
    return PythonObject(Float64(result))




def roc_auc_score_binding(true_addr: PythonObject, score_addr: PythonObject, out_addr: PythonObject, params: PythonObject) raises -> PythonObject:
    _want(String("roc_auc_score"),params,1)
    var n = Int(py=params[0])
    if n <= 0 or n > 2147483647:
        raise Error("roc_auc_score: invalid n")
    var y = _load_i32(Int(py=true_addr),n)
    var scores = _load_f32(Int(py=score_addr),n)
    var output = _f32_ptr(Int(py=out_addr))
    with GILReleased(Python()):
        var result = binary_ranking_host[False](y,scores,n)
        output.unsafe_store(0,result[0][0])
    return PythonObject(1)


def precision_recall_curve_binding(true_addr: PythonObject, score_addr: PythonObject, precision_addr: PythonObject, recall_addr: PythonObject, threshold_addr: PythonObject, params: PythonObject) raises -> PythonObject:
    _want(String("precision_recall_curve"),params,1)
    var n = Int(py=params[0])
    if n <= 0 or n > 2147483647:
        raise Error("precision_recall_curve: invalid n")
    var y = _load_i32(Int(py=true_addr),n)
    var scores = _load_f32(Int(py=score_addr),n)
    var precision = _f32_ptr(Int(py=precision_addr))
    var recall = _f32_ptr(Int(py=recall_addr))
    var thresholds = _f32_ptr(Int(py=threshold_addr))
    var m = 0
    with GILReleased(Python()):
        m = precision_recall_curve_run(y, scores, n, precision, recall, thresholds)
    return PythonObject(m)


def log_loss_binding(
    true_addr: PythonObject, probabilities_addr: PythonObject, out_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    _want(String("log_loss"), params, 3)
    var n = Int(py=params[0])
    var k = Int(py=params[1])
    var normalize = Int(py=params[2])
    if n <= 0 or n > 2147483647 or k < 2 or k > 2147483647 // n:
        raise Error("log_loss: invalid input dimensions")
    var y = _load_i32(Int(py=true_addr), n)
    var probability = _load_f32(Int(py=probabilities_addr), n*k)
    var out = _f32_ptr(Int(py=out_addr))
    with GILReleased(Python()):
        out.unsafe_store(0, log_loss_host(y,probability,n,k,normalize))
    return PythonObject(1)


def confusion_matrix_binding(
    true_addr: PythonObject, pred_addr: PythonObject, out_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    # params=[n,n_classes,normalization]; norm0:Int64,1true/2pred/3all:Float32.
    _want(String("confusion_matrix"),params,3)
    var n = Int(py=params[0])
    var k = Int(py=params[1])
    var normalization = Int(py=params[2])
    var address = Int(py=out_addr)
    if address == 0:
        raise Error("confusion_matrix: null output")
    var y = _load_i32(Int(py=true_addr),n)
    var p = _load_i32(Int(py=pred_addr),n)
    with GILReleased(Python()):
        confusion_matrix_run(y, p, n, k, normalization, address)
    return PythonObject(k*k)


def precision_recall_fscore_binding(
    true_addr: PythonObject, pred_addr: PythonObject, out_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    # params=[n,k,average,pos_idx,zero_division,n_selected]. The selected
    # classes are first in the encoding; all remaining labels STILL count.
    # avg0None/1binary/2micro/3macro/4weighted. Output3*w+3 Float32:
    # precision,recall,F1 rows; three trailing undefined flags.
    _want(String("precision_recall_fscore"),params,6)
    var n = Int(py=params[0])
    var k = Int(py=params[1])
    var average = Int(py=params[2])
    var positive = Int(py=params[3])
    var zero = Int(py=params[4])
    var selected = Int(py=params[5])
    var y = _load_i32(Int(py=true_addr),n)
    var p = _load_i32(Int(py=pred_addr),n)
    var output = _f32_ptr(Int(py=out_addr))
    var written = 0
    with GILReleased(Python()):
        var values = precision_recall_fscore_host(y,p,n,k,average,positive,zero,selected)
        unsafe_memcpy(dest=output, src=values.unsafe_ptr(), count=len(values))
        written = len(values)
    return PythonObject(written)


def kl_divergence_binding(
    p_addr: PythonObject,
    q_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::kl_divergence`, the float overload (DEVIATIONS 653,
    658). NOT normalized, exactly as theirs.

    `params`, in this exact order (mirrored in
    `python/mojolearn/_metrics_impl.py`):

        0  n
    """
    _want(String("kl_divergence"), params, 1)
    var n = Int(py=params[0])
    var p = _load_f32(Int(py=p_addr), n)
    var q = _load_f32(Int(py=q_addr), n)
    var out = Float32(0.0)
    with GILReleased(Python()):
        out = kl_divergence_host(p, q, n)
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
    """`ML::Metrics::Batched::silhouette_score`, the float batched entry
    cuML's Python dispatches (DEVIATIONS 654, 656). Writes `n_rows` float32
    per-sample coefficients to `scores_addr` (cuML's `silhouette_samples`)
    and returns their mean (cuML's `silhouette_score`).

    `params`, in this exact order (mirrored in
    `python/mojolearn/_metrics_impl.py`):

        0  n_rows
        1  n_cols
        2  n_labels    (labels must already be mapped onto [0, n_labels-1])
        3  chunksize   (cuML's chunk, default 40000; validated >= 1,
                        SCHEDULING only -- no distance tile is materialized)

    There is no `metric` slot: only `DistanceType::L2SqrtUnexpanded` (cuML
    'euclidean'/'l2') is implemented and the Python wrapper refuses every other
    name before reaching here.
    """
    _want(String("silhouette"), params, 4)
    var n_rows = Int(py=params[0])
    var n_cols = Int(py=params[1])
    var n_labels = Int(py=params[2])
    var chunk = Int(py=params[3])
    var x = _load_f32(Int(py=x_addr), n_rows * n_cols)
    var lab = _load_i32(Int(py=labels_addr), n_rows)
    var sp = _f32_ptr(Int(py=scores_addr))
    var scores = List[Float32]()
    var mean = Float32(0.0)
    with GILReleased(Python()):
        mean = silhouette_host(x, lab, n_rows, n_cols, n_labels, chunk, scores)
    if n_rows > 0:
        unsafe_memcpy(dest=sp, src=scores.unsafe_ptr(), count=n_rows)
    _ = len(scores)
    return PythonObject(Float64(mean))


# ===========================================================================
# Group D: trustworthiness.
# ===========================================================================


def trustworthiness_binding(
    x_addr: PythonObject,
    x_embedded_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ML::Metrics::trustworthiness_score<float, L2SqrtUnexpanded>`
    (DEVIATION 655).

    `params`, in this exact order (mirrored in
    `python/mojolearn/_metrics_impl.py`):

        0  n            (rows of X and of X_embedded)
        1  m            (columns of X)
        2  d            (columns of X_embedded)
        3  n_neighbors
        4  batch_size   (cuML's batchSize; validated >= 1, sizes nothing
                         because DEVIATION 655 counts ranks instead of
                         sorting the n x n distance matrix)
    """
    _want(String("trustworthiness"), params, 5)
    var n = Int(py=params[0])
    var m = Int(py=params[1])
    var d = Int(py=params[2])
    var n_neighbors = Int(py=params[3])
    var batch_size = Int(py=params[4])
    var x = _load_f32(Int(py=x_addr), n * m)
    var emb = _load_f32(Int(py=x_embedded_addr), n * d)
    var out = Float64(0.0)
    with GILReleased(Python()):
        out = trustworthiness_host(x, emb, n, m, d, n_neighbors, batch_size)
    return PythonObject(out)


# ===========================================================================
# Device-resident inputs (lane vdf-xm-kernels, 2026-11-24): one export over
# metrics/slot_entry_device.mojo for every entry above. Each input is a pair
# (host address, store slot): slot >= 0 is read IN PLACE from the resident
# store (`resident()` / `DeviceRows`), else the host words go up once. The
# doors call it only when an input of the call is device-resident.
# ===========================================================================


def _words(values: PythonObject) raises -> List[Int]:
    var out = List[Int](capacity=len(values))
    for i in range(len(values)):  # small-loop(values: the address / slot / integer words of one entry call, at most 6)
        out.append(Int(py=values[i]))
    return out^


def metric_slots_binding(
    op: PythonObject, addrs: PythonObject, slots: PythonObject, ints: PythonObject, floats: PythonObject,
    outs: PythonObject,
) raises -> PythonObject:
    """`metric_slots(op, addrs, slots, ints, floats, outs)`: the operation
    table of metrics/slot_entry_device.mojo. Answers the entry's value: a
    float (scalars, the silhouette mean), a 3-tuple (MS_HCV) or the written
    count (curve, confusion, prfs, encode)."""
    var o = Int(py=op)
    var a = _words(addrs)
    var s = _words(slots)
    var i = _words(ints)
    var o_words = _words(outs)
    var f = List[Float64](capacity=len(floats))
    for j in range(len(floats)):  # small-loop(floats: at most one float word, beta)
        f.append(Float64(py=floats[j]))
    var values = List[Float64]()
    var count = 0
    with GILReleased(Python()):
        count = metric_slot_run(o, a, s, i, f, o_words, values)
    if o == MS_HCV:
        return Python.tuple(PythonObject(values[0]), PythonObject(values[1]), PythonObject(values[2]))
    if len(values) > 0:
        return PythonObject(values[0])
    return PythonObject(count)


def metric_slot_create_binding(n_words: PythonObject) raises -> PythonObject:
    """A new resident-store slot of `n_words` words (a resident label
    encode's codes); the caller frees it with `x_prep_dev_free`."""
    var n = Int(py=n_words)
    var id = 0
    with GILReleased(Python()):
        id = metric_slot_create(n)
    return PythonObject(id)


# TOMBSTONE: the by-name spectral exports (spectral_fit_predict_dataset/_graph/_dataset_state/_graph_state, spectral_fit_predict_dense,
# spectral_predict, spectral_predict_prepare/_resident/_release, spectral_embedding_dataset/_graph, spectral_embedding_dense) and their state writer deleted 2026-11-23 on
# lane/sab-host-missed-cls: no caller (SpectralClustering and SpectralEmbedding run spectral_native_api_v1; the
# bridge captured these names and nothing read them). Code recoverable at 4519097d38.


# lane binding-split-3 (2026-11-28): `spectral_predict_count` moved verbatim to
# bindings/_mojolearn_spectral.mojo, the UMAP exports (`_umap_ints`, `_umap_floats`,
# `umap_fit_transform`, `umap_fit_transform_ex`, `umap_transform`) to bindings/_mojolearn_umap.mojo.
# `umap_numeric_mode_binding` stays: it answers `metrics_numeric_mode` too.


def umap_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def metrics_vendor_binding() raises -> PythonObject:
    """THE ACCELERATOR API THIS BINARY WAS COMPILED FOR: 'metal', 'cuda',
    'hip' or 'none'. A compile-time constant folded in from
    `checks/vendor.mojo`, the same shape as the tier read-back
    (`gbdt_numeric_mode`): the answer comes from the binary that actually
    loaded, never from the directory it sat in or from the environment.
    `python/mojolearn/_backend.py` refuses at import when this disagrees
    with the vendor directory the set was loaded from."""
    return PythonObject(String(COMPILED_VENDOR))


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_metrics.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
# lane binding-split-3 (2026-11-28): `spectral_native_api_v1` (its imports, the SPECTRAL_API slot) and the
# resident store's publication moved verbatim to bindings/_mojolearn_spectral.mojo; the store's publication is
# also made by bindings/_mojolearn_umap.mojo.


# TOMBSTONE: metrics_store_v1 export (dead export: no caller since the members resolve the store in process, core/metrics_store_ref.mojo) deleted 2026-11-24 by lane vdf2-native; code recoverable at 2da8727c02.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/dead_export_metrics_store_v1.patch; record in docs/TOMBSTONES.md.


def _publish_cluster_ops(module: PythonObject) raises:
    # lane binding-split-3: the UMAP half of this function (the device column of the UMAP
    # operations table, `umap_native_key`, UMAP's member entry) moved to bindings/_mojolearn_umap.mojo
    # `_publish_umap_ops`; this half keeps the early return of a build with no GPU vendor ("none"),
    # which publishes nothing and records no key.
    var word = neighbors_vendor_word(COMPILED_VENDOR)
    if word < 0:
        return
    # THE CLUSTER LABEL-PAIR METRICS TABLE (lane mf-cluster5, core/metrics_cluster_table.mojo):
    # rand / adjusted rand / mutual information / homogeneity / completeness / v-measure /
    # Fowlkes-Mallows, the bodies the exports above run; the public doors and the search scorers'
    # RUN read the key from `metrics_cluster_key` and resolve the entry once.
    var cluster_api = METRICS_CLUSTER_DEVICE_API.get_or_create_ptr()
    cluster_ops_publish(Int(GLOBAL_NUMERIC_MODE), word, Int(cluster_api[].entries.unsafe_ptr()), metrics_cluster_device_v1)
    py_setattr(module, "metrics_cluster_key", Python.tuple(PythonObject(Int(GLOBAL_NUMERIC_MODE)), PythonObject(word)))


def build__mojolearn_metrics() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_metrics")
        # R^2 for native callers in other modules (core/metrics_entry_table.mojo);
        # the Python r2_score entries below stay for mojolearn.metrics.
        publish_metrics_r2_device()
        # TOMBSTONE: metrics_store_v1 export (dead export: no caller since the members resolve the store in process, core/metrics_store_ref.mojo) deleted 2026-11-24 by lane vdf2-native; code recoverable at 2da8727c02.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/dead_export_metrics_store_v1.patch; record in docs/TOMBSTONES.md.
        # TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
        m.def_function[device_plan_enter_binding]("device_plan_enter")
        m.def_function[device_plan_exit_binding]("device_plan_exit")
        m.def_function[device_plan_log_binding]("device_plan_log")
        m.def_function[metrics_vendor_binding]("metrics_vendor")
        # `umap_numeric_mode` stays registered here as the tier read-back the score doors fall back to
        # (bindings/classical_labels_door.mojo, trees_public_score_door.mojo); the UMAP entries left with
        # their bodies for bindings/_mojolearn_umap.mojo (lane binding-split-3).
        m.def_function[umap_numeric_mode_binding]("umap_numeric_mode")
        m.def_function[accuracy_score_binding]("accuracy_score")
        m.def_function[rand_score_binding]("rand_score")
        m.def_function[adjusted_rand_score_binding]("adjusted_rand_score")
        m.def_function[entropy_binding]("entropy")
        m.def_function[mutual_info_score_binding]("mutual_info_score")
        m.def_function[fowlkes_mallows_score_binding]("fowlkes_mallows_score")
        m.def_function[accuracy_score_weighted_binding]("accuracy_score_weighted")
        m.def_function[r2_score_weighted_binding]("r2_score_weighted")
        m.def_function[homogeneity_score_binding]("homogeneity_score")
        m.def_function[completeness_score_binding]("completeness_score")
        m.def_function[v_measure_score_binding]("v_measure_score")
        m.def_function[homogeneity_completeness_v_measure_binding]("homogeneity_completeness_v_measure")
        m.def_function[r2_score_binding]("r2_score")
        m.def_function[roc_auc_score_binding]("roc_auc_score")
        m.def_function[precision_recall_curve_binding]("precision_recall_curve")
        m.def_function[log_loss_binding]("log_loss")
        m.def_function[confusion_matrix_binding]("confusion_matrix")
        m.def_function[precision_recall_fscore_binding]("precision_recall_fscore")
        m.def_function[regression_error_binding[False, False]]("mean_squared_error")
        m.def_function[regression_error_binding[True, False]]("mean_absolute_error")
        m.def_function[regression_error_binding[False, True]]("root_mean_squared_error")
        m.def_function[umap_numeric_mode_binding]("metrics_numeric_mode")
        m.def_function[kl_divergence_binding]("kl_divergence")
        m.def_function[silhouette_binding]("silhouette")
        m.def_function[trustworthiness_binding]("trustworthiness")
        m.def_function[metric_slots_binding]("metric_slots")
        m.def_function[metric_slot_create_binding]("metric_slot_create")
        var published_module = m.finalize()
        _publish_cluster_ops(published_module)
        # lane binding-split-3: SpectralClustering's member entry and the resident store are published by
        # the spectral binding (bindings/_mojolearn_spectral.mojo), UMAP's table, key and member entry by the
        # UMAP binding (bindings/_mojolearn_umap.mojo), with their entries.
        return published_module
    except e:
        abort(String("failed to create _mojolearn_metrics: ", e))


# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch

