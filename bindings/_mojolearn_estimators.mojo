"""CPython boundary for the verified DBSCAN, OLS, Ridge and logistic kernels.

PCA and tSVD left for `bindings/_mojolearn_decomp.mojo` (release family decomp)
with lane binding-split-2, 2026-11-28.

Kept in a separate extension so the independently changing primary binding
does not become a merge point. Arrays cross as borrowed NumPy addresses; all
device buffers and contexts live for one call and no pointer is retained.
"""
from core.experiment_guards_linear import LINEAR_GUARDS_OK
from glm.linear_predict_device import LINEAR_PREDICT_DEVICE_API, linear_predict_device
from core.linear_boundary_types import LinearPredictRequest
from core.logistic_native_api import (
    QnQueryRequest, QN_NATIVE_DECISION,
    QN_NATIVE_MULTICLASS, QN_NATIVE_PROBA,
)
from glm.logistic_native_device import QnDeviceKernels, LOGISTIC_DEVICE_API
from glm.linear_fit_device import LINEAR_FIT_DEVICE_API
from glm.mojolearn_estimators_run import (
    _DEVCTX_SLOT, _f32_ptr, _i32_ptr, _f64_ptr,
    _publish_linear_entry_table, _publish_estimators_qn_table,
)
from glm.linear_svc_native_device import LINEAR_SVC_DEVICE_API
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from dbscan.dbscan_native_device import DBSCAN_DEVICE_API, DBSCANDeviceKernels
from core.dbscan_native_api import DBSCANFitRequest
from kde.kde_native_device import KDE_DEVICE_API, KDEDeviceKernels
from glm.estimators_store import ESTIMATORS_STORE_API
from core.kde_native_api import KDEPrepareRequest, KDEQueryRequest, KDEResidentQuery, KDE_CAP_IMMUTABLE
from bindings.device_plan_binding_pack import device_plan_enter_binding, device_plan_exit_binding, device_plan_log_binding
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632


# DEVIATION 2486: shared byte-preserving host copies.
from std.os import abort
# TOMBSTONE: MOJOLEARN_SCOPED_GEMM_AUDIT (never measured, deleted) deleted 2026-11-09 by 0a1dfdf971; code recoverable at
# f59d913b0b (its witnesses scoped_gemm_flags, scoped_gemm_count, scoped_gemm_metadata, and the MOJOLEARN_SOFTMAX_G2_AUDIT
# witnesses softmax_g2_state / _count / _last / _reset with bindings/softmax_g2_observe.mojo).
# Restore: git apply experiments/removed/MOJOLEARN_SCOPED_GEMM_AUDIT.patch
from std.math import isfinite
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from bindings.dbscan_core_device_pack import dbscan_core_arrays_device
from providers.python.core_py2mojo_rows_pyapi_pack import py2mojo_rows_device_binding
from core.py2mojo_linear import py2mojo_linear_flags

from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.vendor import COMPILED_VENDOR
from core.device_route import device_vendor_code
from dbscan.density_member import density_member_publish
from hierarchy.hierarchy_member import hierarchy_member_publish

from glm.linear_route_controls import RIDGE_FAST_RESIDENT

from max.gpu.host import DeviceContext
from core.neural_context import process_ctx


from dbscan.labeled_reference_predict import labeled_reference_predict
from core.hostptr import f32_ptr, i32_ptr
from dbscan.labeled_reference_resident import (
    labeled_reference_prepare,
    labeled_reference_release,
    labeled_reference_predict_resident,
)
# Lane binding-split-2 (2026-11-28): the decomposition imports (decomposition.estimator,
# tsvd_resident_state, svd_full, pca_owner, pca_ops_entry_device, core.decomp_entry_table_pca,
# core.neighbors_entry_table, py_setattr, core.estimators_impl) went with the PCA and
# TruncatedSVD entries to bindings/_mojolearn_decomp.mojo.
from glm.estimator import (
    ols_fit_host,
    ridge_fit_host,
)
from glm.impl.center_device import scale_rows_device
from glm.linear_multi_device import (
    lm_col_sums_run, lm_means_finish_run, lm_center_run, publish_ridge_multi,
)


# ---- from bindings/labeled_reference_resident_binding_pack.mojo (inlined: its one importer is this file) ----
# SPDX-License-Identifier: Apache-2.0
# The estimators binding's resident entries of `labeled_reference_predict`
# (dbscan/labeled_reference_resident.mojo): DBSCAN and AgglomerativeClustering
# keep their fitted reference rows on the device under a handle minted at
# fit, and predict uploads only the queries. Same kernel, same launches,
# same bits as `labeled_reference_predict`.


def labeled_reference_prepare_binding(addrs: PythonObject, params: PythonObject) raises -> PythonObject:
    """Upload a reference set once; returns its handle. `addrs`: refs
    (float32 n_refs x n_features), keys (int32 n_refs), ref_labels (int32
    n_refs). `params`: n_refs, n_features, metric (0 L2, 1 L1, 2 cosine).
    Release with `labeled_reference_release`."""
    if len(addrs) != 3:
        raise Error("labeled_reference_prepare: addrs must contain 3 addresses, got " + String(len(addrs)))
    if len(params) != 3:
        raise Error("labeled_reference_prepare: params must contain 3 values, got " + String(len(params)))
    var rp = f32_ptr(Int(py=addrs[0]))
    var kp = i32_ptr(Int(py=addrs[1]))
    var lp = i32_ptr(Int(py=addrs[2]))
    var n_refs = Int(py=params[0])
    var n_features = Int(py=params[1])
    var metric = Int(py=params[2])
    var handle: Int
    with GILReleased(Python()):
        handle = labeled_reference_prepare(rp, n_refs, kp, lp, n_features, metric)
    return PythonObject(handle)


def labeled_reference_release_binding(handle: PythonObject) raises -> PythonObject:
    """Drop a resident reference set."""
    labeled_reference_release(Int(py=handle))
    return PythonObject(None)


def labeled_reference_predict_resident_binding(
    handle: PythonObject, addrs: PythonObject, params: PythonObject
) raises -> PythonObject:
    """`labeled_reference_predict` over a resident reference set. `addrs`:
    queries (float32 n_queries x n_features), out_labels (int32 n_queries).
    `params`: n_queries, n_features, metric, eps (float, read only when
    has_thresh), has_thresh (0/1). Returns 0."""
    if len(addrs) != 2:
        raise Error("labeled_reference_predict_resident: addrs must contain 2 addresses, got " + String(len(addrs)))
    if len(params) != 5:
        raise Error("labeled_reference_predict_resident: params must contain 5 values, got " + String(len(params)))
    var h = Int(py=handle)
    var qp = f32_ptr(Int(py=addrs[0]))
    var olp = i32_ptr(Int(py=addrs[1]))
    var n_queries = Int(py=params[0])
    var n_features = Int(py=params[1])
    var metric = Int(py=params[2])
    var eps = Float64(py=params[3])
    var has_thresh = Int(py=params[4]) != 0
    with GILReleased(Python()):
        labeled_reference_predict_resident(h, qp, n_queries, n_features, metric, eps, has_thresh, olp)
    return PythonObject(0)

# TOMBSTONE: MOJOLEARN_PCA_FAST_COMPENSATED_COV (never measured, deleted) deleted 2026-11-09 by e4e58162e9; code
# recoverable at f59d913b0b (its reach counter export pca_compensated_cov_count).
# Restore: git apply experiments/removed/MOJOLEARN_PCA_FAST_COMPENSATED_COV.patch


def dbscan_fit_binding(
    x_addr: PythonObject,
    labels_addr: PythonObject,
    weight_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """Fit DBSCAN. Returns the propagation pass count.

    `params` is, in this exact order (mirrored in
    `python/mojolearn/density.py`):

        0  n_rows
        1  n_features
        2  eps            (float)
        3  min_samples
        4  budget_mb      (max_mbytes_per_batch; 0 = cuML's own estimate)
        5  max_iter       (max_iterations of the label propagation; 0 =
                           run to the fixed point, DEVIATION 519)
        6  eps_nn_method  (0 = EPS_NN_BRUTE_FORCE, 1 = EPS_NN_RBC)
        7  metric         (0 = DBSCAN_METRIC_L2, 1 = DBSCAN_METRIC_L1)

    Slot 6 was added 2026-08-23 (DEVIATION 516): the wrapper used to have
    no way to choose the eps-neighbourhood arm, so the ball cover -- the
    shipped DEFAULT, DEVIATION 35 -- was the only arm a Python caller
    could reach and the brute-force arm E1U certified was unreachable
    from Python. `dbscan/estimator.mojo` refuses any other value by name.

    Slot 7 and `weight_addr` were added 2026-09-01 with the L1 arm
    (DEVIATION 27) and `sample_weight`. `weight_addr` is a SEPARATE
    ARGUMENT and not a params slot because it is an ARRAY ADDRESS and the
    params list is scalars; `0` is their `sample_weight == nullptr` and is
    what an unweighted fit passes. The array must be `n_rows` contiguous
    float32, which `density.py` guarantees with `as_f32_c`.
    """
    return _dbscan_fit_run(x_addr, labels_addr, weight_addr, 0, params)


def dbscan_fit_core_binding(
    x_addr: PythonObject,
    labels_addr: PythonObject,
    weight_addr: PythonObject,
    core_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`dbscan_fit` with the fit's core mask read back, for
    `DBSCAN(prediction_data=True)` (lane/inference-transductive-predict,
    2026-09-15). The params list is `dbscan_fit`'s; `core_addr` receives
    `n_rows` uint8, 1 where the fit's core test held. The mask is a COPY of
    the device buffer the fit computed (`dbscan_fit_impl_weighted`'s
    `out_core_addr`); the labels and the pass count are the same call's."""
    var ca = Int(py=core_addr)
    if ca == 0:
        raise Error("dbscan_fit_core: core_addr must be an array address, got 0")
    return _dbscan_fit_run(x_addr, labels_addr, weight_addr, ca, params)


def labeled_reference_predict_binding(
    addrs: PythonObject, params: PythonObject
) raises -> PythonObject:
    """Out-of-sample labels for DBSCAN and AgglomerativeClustering
    (`core/labeled_reference_predict.mojo`; the rule is stated in
    `core/labeled_reference_host_predict.mojo`). DEVIATION 2740: new
    capability, neither cuML nor scikit-learn has it.

    `addrs`, in this exact order (mirrored in `python/mojolearn/density.py`
    and `python/mojolearn/_hierarchy_impl.py`): refs (float32 n_refs x
    n_features), keys (int32 n_refs), ref_labels (int32 n_refs), queries
    (float32 n_queries x n_features), out_labels (int32 n_queries), out_refs
    (int32 n_queries). `params`: n_refs, n_queries, n_features, metric (0 L2,
    1 L1), eps (float, read only when has_thresh), has_thresh (0/1).
    Returns 0."""
    if len(addrs) != 6:
        raise Error(
            "labeled_reference_predict: addrs must contain 6 addresses, got "
            + String(len(addrs))
        )
    if len(params) != 6:
        raise Error(
            "labeled_reference_predict: params must contain 6 values, got "
            + String(len(params))
        )
    var rp = _f32_ptr(Int(py=addrs[0]))
    var kp = _i32_ptr(Int(py=addrs[1]))
    var lp = _i32_ptr(Int(py=addrs[2]))
    var qp = _f32_ptr(Int(py=addrs[3]))
    var olp = _i32_ptr(Int(py=addrs[4]))
    var orp = _i32_ptr(Int(py=addrs[5]))
    var n_refs = Int(py=params[0])
    var n_queries = Int(py=params[1])
    var n_features = Int(py=params[2])
    var metric = Int(py=params[3])
    var eps = Float64(py=params[4])
    var has_thresh = Int(py=params[5]) != 0
    with GILReleased(Python()):
        var ctx = process_ctx[_DEVCTX_SLOT]()
        labeled_reference_predict(
            ctx, rp, n_refs, kp, lp, qp, n_queries, n_features, metric, eps,
            has_thresh, olp, orp,
        )
        ctx.synchronize()
    return PythonObject(0)


def _dbscan_fit_run(
    x_addr: PythonObject,
    labels_addr: PythonObject,
    weight_addr: PythonObject,
    core_address: Int,
    params: PythonObject,
) raises -> PythonObject:
    if len(params) != 8:
        raise Error(
            "dbscan_fit: params must contain 8 values, got "
            + String(len(params))
        )
    var xp = _f32_ptr(Int(py=x_addr))
    var lp = _i32_ptr(Int(py=labels_addr))
    var wa = Int(py=weight_addr)
    var nr = Int(py=params[0])
    var nf = Int(py=params[1])
    var eps = Float64(py=params[2])
    var min_samples = Int(py=params[3])
    var budget = Int(py=params[4])
    var max_iter = Int(py=params[5])
    var eps_nn_method = Int(py=params[6])
    var metric = Int(py=params[7])
    var request = DBSCANFitRequest(Int(xp), Int(lp), wa, core_address, nr, nf, min_samples,
                                   budget, max_iter, eps_nn_method, metric, eps)
    var passes = 0
    with GILReleased(Python()):
        passes = DBSCANDeviceKernels.fit(request)
    return PythonObject(passes)


# TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_estimators.patch


def ols_fit_binding(
    x_addr: PythonObject,
    y_addr: PythonObject,
    coef_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    if len(params) != 2:
        raise Error("ols_fit: params must contain n_rows, n_features")
    var xp = _f32_ptr(Int(py=x_addr))
    var yp = _f32_ptr(Int(py=y_addr))
    var wp = _f32_ptr(Int(py=coef_addr))
    var nr = Int(py=params[0])
    var nf = Int(py=params[1])
    with GILReleased(Python()):
        var ctx = process_ctx[_DEVCTX_SLOT]()
        ols_fit_host(ctx, xp, yp, wp, nr, nf)
        ctx.synchronize()
    return PythonObject(0)


# TOMBSTONE: MOJOLEARN_OLS_FAST_DEVICE_CENTER (DROPPED-semantics) deleted 2026-10-03 by dd83da010; code recoverable at dd83da010^.
# Restore: git apply experiments/removed/MOJOLEARN_OLS_FAST_DEVICE_CENTER.patch; record in docs/TOMBSTONES.md.


# TOMBSTONE: MOJOLEARN_CLASSICAL_C02_LINEAR_PAIR (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at d61f68e1ea.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C02_LINEAR_PAIR.expdel2-01-base.patch


def lm_col_sums_binding(x_addr: PythonObject, out_addr: PythonObject, params: PythonObject) raises -> PythonObject:
    """Lane hr-small-passes: the exact, correctly rounded float64 sum of
    every column of a float32 [rows, cols] matrix, on the device
    (glm/impl/center_device.mojo). params: rows, cols. Returns 0."""
    if len(params) != 2:
        raise Error("lm_col_sums: params must contain rows, cols")
    var xa = Int(py=x_addr)
    var oa = Int(py=out_addr)
    var nr = Int(py=params[0])
    var nc = Int(py=params[1])
    with GILReleased(Python()):
        lm_col_sums_run(xa, oa, nr, nc)
    return PythonObject(0)


def lm_means_finish_binding(
    sums_addr: PythonObject, mean64_addr: PythonObject, mean32_addr: PythonObject,
    params: PythonObject, total: PythonObject,
) raises -> PythonObject:
    """Lane py-runtime: the column means from `lm_col_sums`' exact float64
    sums (glm/impl/lm_finish.mojo; it was Python's `_column_means_f64`,
    `_column_means` and `_vector_mean`). params: cols, rows, weighted (1:
    mean * rows / total, cuML's weighted mean). Writes the binary64 means
    and their float32 roundings. Returns 0."""
    if len(params) != 3:
        raise Error("lm_means_finish: params must contain cols, rows, weighted")
    var nc = Int(py=params[0])
    var nr = Int(py=params[1])
    var weighted = Int(py=params[2]) != 0
    var t = Float64(py=total)
    if nc <= 0:
        return PythonObject(0)
    lm_means_finish_run(Int(py=sums_addr), Int(py=mean64_addr), Int(py=mean32_addr), nc, nr, weighted, t)
    return PythonObject(0)


def lm_center_binding(x_addr: PythonObject, mu_addr: PythonObject, out_addr: PythonObject, params: PythonObject) raises -> PythonObject:
    """Lane hr-small-passes: out = x - mu per column in float32 on the
    device, subnormals flushed. params: rows, cols. Returns 0."""
    if len(params) != 2:
        raise Error("lm_center: params must contain rows, cols")
    var xa = Int(py=x_addr)
    var ma = Int(py=mu_addr)
    var oa = Int(py=out_addr)
    var nr = Int(py=params[0])
    var nc = Int(py=params[1])
    with GILReleased(Python()):
        lm_center_run(xa, ma, oa, nr, nc)
    return PythonObject(0)


def lm_scale_rows_binding(x_addr: PythonObject, w_addr: PythonObject, out_addr: PythonObject, params: PythonObject) raises -> PythonObject:
    """Lane hr-small-passes: out = x * w per row in float32 on the device,
    subnormals flushed. params: rows, cols. Returns 0."""
    if len(params) != 2:
        raise Error("lm_scale_rows: params must contain rows, cols")
    var xa = Int(py=x_addr)
    var wa = Int(py=w_addr)
    var oa = Int(py=out_addr)
    var nr = Int(py=params[0])
    var nc = Int(py=params[1])
    with GILReleased(Python()):
        var ctx = process_ctx[_DEVCTX_SLOT]()
        scale_rows_device(ctx, xa, wa, oa, nr, nc)
    return PythonObject(0)


def dbscan_native_api_v1_binding() raises -> PythonObject:
    var api = DBSCAN_DEVICE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def kde_native_api_v1_binding() raises -> PythonObject:
    var api = KDE_DEVICE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def estimators_store_v1_binding() raises -> PythonObject:
    """The image's resident store as a scope transport entry (core/estimators_store.mojo, lane
    vdf-scope-cluster2b): the KernelDensity member boundary connects it once and hands it to the member in
    `route.second`."""
    var api = ESTIMATORS_STORE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def linear_fit_native_api_v1_binding() raises -> PythonObject:
    var api = LINEAR_FIT_DEVICE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def linear_svc_native_api_v1_binding() raises -> PythonObject:
    var api = LINEAR_SVC_DEVICE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def logistic_native_api_v1_binding() raises -> PythonObject:
    var api = LOGISTIC_DEVICE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def linear_predict_native_api_v1_binding() raises -> PythonObject:
    var api = LINEAR_PREDICT_DEVICE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def ols_predict_binding(
    x_addr: PythonObject, coef_addr: PythonObject, out_addr: PythonObject, params: PythonObject,
) raises -> PythonObject:
    """Legacy address door; shares the typed prediction implementation."""
    if len(params) != 3:
        raise Error("ols_predict: params must contain n_rows, n_features, intercept")
    var xp = _f32_ptr(Int(py=x_addr))
    var cp = _f32_ptr(Int(py=coef_addr))
    var dst = _f32_ptr(Int(py=out_addr))
    var request = LinearPredictRequest(Int(xp), Int(cp), Int(dst),
        Int(py=params[0]), Int(py=params[1]), Float64(py=params[2]))
    with GILReleased(Python()):
        _ = linear_predict_device(request)
    return PythonObject(0)


def ridge_fit_binding(
    x_addr: PythonObject,
    y_addr: PythonObject,
    coef_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`ridgeFit`, the eig arm (DEVIATION 545). params: n_rows, n_features,
    alpha. The intercept is the Python layer's host centering, as for OLS."""
    if len(params) != 3:
        raise Error("ridge_fit: params must contain n_rows, n_features, alpha")
    var xp = _f32_ptr(Int(py=x_addr))
    var yp = _f32_ptr(Int(py=y_addr))
    var wp = _f32_ptr(Int(py=coef_addr))
    var nr = Int(py=params[0])
    var nf = Int(py=params[1])
    var alpha = Float32(Float64(py=params[2]))
    with GILReleased(Python()):
        var ctx = process_ctx[_DEVCTX_SLOT]()
        ridge_fit_host(ctx, xp, yp, wp, nr, nf, alpha)
        ctx.synchronize()
    return PythonObject(0)


# TOMBSTONE: MOJOLEARN_CLASSICAL_LINEAR_GRAM_SOLVE_OFF (old path; the Gram solve is the recorded winner, EXP:2015) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 501c279651.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_LINEAR_GRAM_SOLVE_OFF.expdel2-01-base.patch


def ridge_resident_default_binding() raises -> PythonObject:
    """True when this build routes Ridge.fit through `ridge_fit_resident`
    (`RIDGE_FAST_RESIDENT`, lane apple-fast-ridgespeed)."""
    return PythonObject(RIDGE_FAST_RESIDENT)


# TOMBSTONE: MOJOLEARN_RIDGE_RESIDENT_OFF (old path of the FAST Apple resident Ridge fit, EXP:247 KEPT; NVIDIA/AMD never owed: FAST is Apple only) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 76bf633f92.
# Restore: git apply experiments/removed/MOJOLEARN_RIDGE_RESIDENT_OFF.expdel2-01-base.patch


# TOMBSTONE: ridge_fit_multi / ridge_predict_multi Python exports (no live caller: MultiOutputRegressor's
# one-program ridge reaches glm/linear_multi_device.mojo through the ridge multi table) deleted
# 2026-11-11 by lane calltable-base-helpers; code recoverable at 17b0a91b04.

def qn_decision_function_binding(
    x_addr: PythonObject,
    coef_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`qnDecisionFunction`: scores = X w + b. params: n_rows, n_features,
    fit_intercept and, since lane/logistic-multiclass (2026-09-14), an
    OPTIONAL 4th, n_classes: absent or below 3 is the binary shape (out is
    n_rows floats, the contract every 3-field caller has), `n_classes > 2`
    the softmax shape (out is `n_rows * n_classes` floats, row-major)."""
    # lane a8c: an optional 5th, the host address of the deferred finite
    # status word of X (glm/qn_infer.mojo qn_x_status; n_classes then given)
    if len(params) < 3 or len(params) > 5:
        raise Error("qn_decision_function: params must contain n_rows, n_features, fit_intercept, an optional n_classes and an optional status address")
    var xp = _f32_ptr(Int(py=x_addr))
    var cp = _f32_ptr(Int(py=coef_addr))
    var op = _f32_ptr(Int(py=out_addr))
    var nr = Int(py=params[0])
    var nf = Int(py=params[1])
    var fi = Int(py=params[2]) != 0
    var nc = Int(py=params[3]) if len(params) >= 4 else 1
    var status = Int(py=params[4]) if len(params) == 5 else 0
    var request = QnQueryRequest(Int(xp), Int(cp), Int(op), status, nr, nf, nc, fi, False)
    with GILReleased(Python()):
        QnDeviceKernels.query(QN_NATIVE_DECISION, request)
    return PythonObject(0)


def qn_proba_binding(
    x_addr: PythonObject,
    coef_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
) raises -> PythonObject:
    """`predict_proba` in one call: `qn_decision_function` then the sigmoid
    (n_classes < 3: out float64 (n_rows, 2)) or softmax (out float64
    (n_rows, n_classes)) link, the same kernels and words as the two entries
    called in turn, with the scores kept on the device between them.
    params: n_rows, n_features, fit_intercept, n_classes and an optional
    5th, log (0/1): 1 writes `log(p)` (`py2mojo_rows` ROWS_LOG's words,
    `predict_log_proba`) instead of `p`. Returns 0."""
    # ne2-g-linear (N357, N361): the scores stay in a device buffer from the
    # decision to the link (was: download into a host List, upload again),
    # and the log of predict_log_proba runs in the same session. One upload
    # of X and coef_, one download of the output.
    # lane a8c: an optional 6th, the deferred finite status word's host
    # address (the log flag then given)
    if len(params) < 4 or len(params) > 6:
        raise Error("qn_proba: params must contain n_rows, n_features, fit_intercept, n_classes, an optional log flag and an optional status address")
    var xp = _f32_ptr(Int(py=x_addr))
    var cp = _f32_ptr(Int(py=coef_addr))
    var op = _f64_ptr(Int(py=out_addr))
    var nr = Int(py=params[0])
    var nf = Int(py=params[1])
    var fi = Int(py=params[2]) != 0
    var nc = Int(py=params[3])
    var log_out = len(params) >= 5 and Int(py=params[4]) != 0
    var status = Int(py=params[5]) if len(params) == 6 else 0
    var request = QnQueryRequest(Int(xp), Int(cp), Int(op), status, nr, nf, nc, fi, log_out)
    with GILReleased(Python()):
        QnDeviceKernels.query(QN_NATIVE_PROBA, request)
    return PythonObject(0)


# Lane sab-missed-5 (2026-11-23): the device binding's qn_predict_binary,
# qn_sigmoid and qn_softmax exports were deleted: no product path called them (predict_proba on the
# device is one QN_NATIVE_PROBA query through `qn_proba` and the logistic
# owner). The CPU binding keeps its own exports. Recoverable at af2d8329e6.


def kde_score_samples_binding(
    train_addr: PythonObject,
    query_addr: PythonObject,
    weights_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
    kernel: PythonObject,
    metric: PythonObject,
) raises -> PythonObject:
    """KernelDensity.score_samples (kde/, DEVIATIONS 600-604): log density
    of each query row under the fitted training set. Writes `n_query`
    float32 to `out_addr`. `params`, in this order (mirrored in
    `python/mojolearn/density.py`):

        0  n_train
        1  n_query
        2  n_features
        3  bandwidth   (float)
        4  has_weights (0/1; weights_addr is read only when 1)

    `kernel` and `metric` are the sklearn/cuML names; the host entry
    refuses every unimplemented one BY NAME (kde/estimator.mojo). Returns
    n_query. Added 2026-08-23 by the identity lane on the kde lane's
    hand-off (kde/README.md).
    """
    if len(params) != 5 and len(params) != 6:
        raise Error(
            "kde_score_samples: params must contain 5 or 6 values, got "
            + String(len(params))
        )
    if len(params) == 6 and Int(py=params[5]) != 0:
        # the sum folds on the device in `kde_score_samples_resident` (the
        # route KernelDensity takes wherever `kde_fit_prepare` exists)
        raise Error("kde_score_samples: want_total is served by kde_score_samples_resident on this binding")
    var tp = _f32_ptr(Int(py=train_addr))
    var qp = _f32_ptr(Int(py=query_addr))
    var op = _f32_ptr(Int(py=out_addr))
    var n_train = Int(py=params[0])
    var n_query = Int(py=params[1])
    var n_features = Int(py=params[2])
    var bandwidth = Float32(Float64(py=params[3]))
    var has_weights = Int(py=params[4]) != 0
    var kname = String(py=kernel)
    var mname = String(py=metric)
    var weights_address = 0
    if has_weights:
        weights_address = Int(_f32_ptr(Int(py=weights_addr)))
    var request = KDEQueryRequest(Int(tp), Int(qp), weights_address, Int(op), n_train, n_query,
                                  n_features, Float64(bandwidth), has_weights, False, kname^, mname^)
    with GILReleased(Python()):
        _ = KDEDeviceKernels.query(request)
    return PythonObject(n_query)


def kde_fast_immutable_fit_binding() raises -> PythonObject:
    return PythonObject(Int((KDEDeviceKernels.capabilities() & KDE_CAP_IMMUTABLE) != 0))


def kde_fit_prepare_binding(
    train_addr: PythonObject,
    weights_addr: PythonObject,
    params: PythonObject,
    kernel: PythonObject,
    metric: PythonObject,
) raises -> PythonObject:
    """Validate and upload a KDE fit set once (DEVIATION 3003); returns the
    handle `kde_score_samples_resident` scores through. `params`, in this
    order (mirrored in `python/mojolearn/density.py`):

        0  n_train
        1  n_features
        2  bandwidth   (float)
        3  has_weights (0/1; weights_addr is read only when 1)
        4  finite_tested (optional, 0/1; lane a7b-device-x-neighbors: the
           door's fit tested the rows, so the serial host pass runs only
           for the sqeuclidean bound and the cosine zero-row rule)

    Refuses, by name, everything `kde_score_samples` refuses about the fit
    set. Release with `kde_fit_release`."""
    if len(params) != 4 and len(params) != 5:
        raise Error(
            "kde_fit_prepare: params must contain 4 or 5 values, got "
            + String(len(params))
        )
    var tp = _f32_ptr(Int(py=train_addr))
    var n_train = Int(py=params[0])
    var n_features = Int(py=params[1])
    var bandwidth = Float32(Float64(py=params[2]))
    var has_weights = Int(py=params[3]) != 0
    var finite_tested = len(params) == 5 and Int(py=params[4]) != 0
    var kname = String(py=kernel)
    var mname = String(py=metric)
    var weights_address = 0
    if has_weights:
        weights_address = Int(_f32_ptr(Int(py=weights_addr)))
    var request = KDEPrepareRequest(Int(tp), weights_address, n_train, n_features, Float64(bandwidth),
                                    has_weights, finite_tested, kname^, mname^)
    var handle: Int
    with GILReleased(Python()):
        handle = KDEDeviceKernels.prepare(request)
    return PythonObject(handle)


def kde_fit_release_binding(handle: PythonObject) raises -> PythonObject:
    """Drop a resident KDE fit set (DEVIATION 3003)."""
    KDEDeviceKernels.release(Int(py=handle))
    return PythonObject(None)


def kde_score_samples_resident_binding(
    handle: PythonObject,
    query_addr: PythonObject,
    out_addr: PythonObject,
    params: PythonObject,
    kernel: PythonObject,
    metric: PythonObject,
) raises -> PythonObject:
    """`kde_score_samples` over a resident fit set (DEVIATION 3003).
    `params`: [n_query, n_features, bandwidth(, want_total(, status
    address))]; the status address (lane a7b-device-x-neighbors) is a host
    int32 word that receives the queries' finite status (0 = finite). Writes
    `n_query` float32 to `out_addr`; returns n_query, or with want_total the
    scores' fixed-order float32 sum (on the device, `device_sum_f32_fixed`;
    lane pyglue-numeric: KernelDensity.score summed them on the host)."""
    if len(params) < 3 or len(params) > 5:
        raise Error(
            "kde_score_samples_resident: params must contain 3 to 5 values, got "
            + String(len(params))
        )
    var want_total = len(params) >= 4 and Int(py=params[3]) != 0
    var status = 0 if len(params) < 5 else Int(py=params[4])
    if status < 0 or status % 4 != 0:
        raise Error("kde_score_samples_resident: the status address must be a positive int32-aligned address")
    var h = Int(py=handle)
    var qp = _f32_ptr(Int(py=query_addr))
    var op = _f32_ptr(Int(py=out_addr))
    var n_query = Int(py=params[0])
    var n_features = Int(py=params[1])
    var bandwidth = Float32(Float64(py=params[2]))
    var kname = String(py=kernel)
    var mname = String(py=metric)
    var request = KDEResidentQuery(h, Int(qp), Int(op), status, n_query, n_features,
                                   Float64(bandwidth), want_total, kname^, mname^)
    var total = Float64(0)
    with GILReleased(Python()):
        total = KDEDeviceKernels.resident(request)
    if want_total:
        return PythonObject(Float64(total))
    return PythonObject(n_query)


def estimators_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER, as the `NUMERIC_*` code itself: 0 FAST, 1
    IDENTICAL. The same shape as `svm_numeric_mode`. This
    binding had no read-back until 2026-09-10, so
    `NumericModeMixin.numeric_mode_used()` fell through to the module path
    hint, which for the FAST tier is the package directory itself and read
    back as the word 'mojolearn' rather than a tier."""
    return PythonObject(GLOBAL_NUMERIC_MODE)


def estimators_vendor_binding() raises -> PythonObject:
    """THE ACCELERATOR API THIS BINARY WAS COMPILED FOR: 'metal', 'cuda',
    'hip' or 'none'. A compile-time constant folded in from
    `checks/vendor.mojo`, the same shape as the tier read-back
    (`gbdt_numeric_mode`): the answer comes from the binary that actually
    loaded, never from the directory it sat in or from the environment.
    `python/mojolearn/_backend.py` refuses at import when this disagrees
    with the vendor directory the set was loaded from."""
    return PythonObject(String(COMPILED_VENDOR))


def py2mojo_rows_binding(mode: PythonObject, src_addr: PythonObject, dst_addr: PythonObject,
                         params: PythonObject) raises -> PythonObject:
    """lane/apple-fast-py2mojo-linear: per-row probability glue on the
    device (`core/py2mojo_rows.mojo`)."""
    return py2mojo_rows_device_binding(process_ctx[_DEVCTX_SLOT](), mode, src_addr, dst_addr, params)


def py2mojo_linear_flags_binding() raises -> PythonObject:
    return PythonObject(py2mojo_linear_flags())


def dbscan_core_arrays_binding(
    x_addr: PythonObject, labels_addr: PythonObject, core_addr: PythonObject, params: PythonObject
) raises -> PythonObject:
    """DBSCAN's core arrays on the device (lane cpu4-python,
    bindings/dbscan_core_device.mojo); the host walk is the host column's."""
    var ctx = process_ctx[_DEVCTX_SLOT]()
    return dbscan_core_arrays_device(ctx, x_addr, labels_addr, core_addr, params)


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_estimators.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).


def build__mojolearn_estimators() -> PythonObject:
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_estimators")
        m.def_function[device_plan_enter_binding]("device_plan_enter")
        m.def_function[device_plan_exit_binding]("device_plan_exit")
        m.def_function[device_plan_log_binding]("device_plan_log")
        # TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
        m.def_function[estimators_vendor_binding]("estimators_vendor")
        m.def_function[estimators_numeric_mode_binding]("estimators_numeric_mode")
        m.def_function[py2mojo_rows_binding]("py2mojo_rows")
        m.def_function[py2mojo_linear_flags_binding]("py2mojo_linear_flags")
        m.def_function[dbscan_fit_binding]("dbscan_fit")
        m.def_function[dbscan_fit_core_binding]("dbscan_fit_core")
        m.def_function[dbscan_core_arrays_binding]("dbscan_core_arrays")
        # TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_estimators.patch
        m.def_function[labeled_reference_predict_binding]("labeled_reference_predict")
        m.def_function[labeled_reference_prepare_binding]("labeled_reference_prepare")
        m.def_function[labeled_reference_release_binding]("labeled_reference_release")
        m.def_function[labeled_reference_predict_resident_binding]("labeled_reference_predict_resident")
        m.def_function[kde_score_samples_binding]("kde_score_samples")
        m.def_function[kde_fit_prepare_binding]("kde_fit_prepare")
        m.def_function[kde_fast_immutable_fit_binding]("kde_fast_immutable_fit")
        m.def_function[kde_fit_release_binding]("kde_fit_release")
        m.def_function[kde_score_samples_resident_binding]("kde_score_samples_resident")
        # TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_estimators.patch
        # Lane binding-split-2 (2026-11-28): pca_fit, pca_fit_full, pca_transform, pca_whiten_transform,
        # pca_whiten_inverse_transform, tsvd_fit, tsvd_transform, tsvd_explained, tsvd_fit_explained,
        # inverse_transform, the _TsvdResidentLease type and its four resident entries, pca_fit_owned,
        # pca_fit_randomized, pca_native_api_v1, tsvd_native_api_v1, the decomp_pca_native_key publication
        # and the decomposition member moved with their bodies to bindings/_mojolearn_decomp.mojo.
        m.def_function[ols_fit_binding]("ols_fit")
        # TOMBSTONE: dead Python exports linear_gram_fit, linear_gram_solve_default, lm_classical_stats, lm_col_sums_pair, lm_intercept, lm_ols_prep, ols_fit_resident, ols_normal_eq_default, ols_predict_wide, ridge_fit_resident (no caller: the linear owner reaches these routes through the published native entry table, core/linear_entry_table.mojo; their last retention, the classical connection cells, went with lane pilot-ridge-device) deleted 2026-11-20 by lane pilot-ridge-device; code recoverable at 7051aa1897.
        # Restore: git apply experiments/removed/dead_entries_estimators_linear_cells.patch
        m.def_function[lm_col_sums_binding]("lm_col_sums")
        m.def_function[lm_means_finish_binding]("lm_means_finish")
        # TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_estimators.patch
        m.def_function[lm_center_binding]("lm_center")
        m.def_function[lm_scale_rows_binding]("lm_scale_rows")
        m.def_function[linear_predict_native_api_v1_binding]("linear_predict_native_api_v1")
        m.def_function[kde_native_api_v1_binding]("kde_native_api_v1")
        m.def_function[estimators_store_v1_binding]("estimators_store_v1")
        m.def_function[dbscan_native_api_v1_binding]("dbscan_native_api_v1")
        m.def_function[logistic_native_api_v1_binding]("logistic_native_api_v1")
        m.def_function[linear_svc_native_api_v1_binding]("linear_svc_native_api_v1")
        m.def_function[linear_fit_native_api_v1_binding]("linear_fit_native_api_v1")
        m.def_function[ols_predict_binding]("ols_predict")
        m.def_function[qn_proba_binding]("qn_proba")
        m.def_function[ridge_fit_binding]("ridge_fit")
        m.def_function[ridge_resident_default_binding]("ridge_resident_default")
        # TOMBSTONE: ridge_fit_multi / ridge_predict_multi registrations deleted 2026-11-11 by lane
        # calltable-base-helpers (see above); code recoverable at 17b0a91b04.
        m.def_function[qn_decision_function_binding]("qn_decision_function")
        var published_module = m.finalize()
        # Lane binding-split-2: the _TsvdResidentLease owner registration moved with
        # the type to bindings/_mojolearn_decomp.mojo.
        _publish_linear_entry_table()
        _publish_estimators_qn_table()
        # DBSCAN's member entry (dbscan/density_member.mojo) beside its kernel table.
        density_member_publish(Int(GLOBAL_NUMERIC_MODE), device_vendor_code(String(COMPILED_VENDOR)), Int(DBSCAN_DEVICE_API.get_or_create_ptr()[].entries.unsafe_ptr()))
        # AgglomerativeClustering's member entry (hierarchy/hierarchy_member.mojo): its predict runs on
        # this image's labeled-reference queries.
        hierarchy_member_publish(Int(GLOBAL_NUMERIC_MODE), device_vendor_code(String(COMPILED_VENDOR)), Int(DBSCAN_DEVICE_API.get_or_create_ptr()[].entries.unsafe_ptr()))
        # The ridge multi table (core/linear_entry_table_multi.mojo).
        publish_ridge_multi()
        return published_module
    except e:
        abort(String("failed to create _mojolearn_estimators: ", e))


# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch


# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
