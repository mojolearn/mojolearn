"""CPython boundary for the verified OLS, Ridge and logistic kernels.

PCA and tSVD left for `bindings/_mojolearn_decomp.mojo` (release family decomp),
DBSCAN, KernelDensity and the labeled-reference queries for
`bindings/_mojolearn_density.mojo` (release family cluster), with lane
binding-split-2, 2026-11-28.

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
from core.label_weights_native import LABEL_WEIGHTS_API
from glm.estimators_store import ESTIMATORS_STORE_API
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
from providers.python.core_py2mojo_rows_pyapi_pack import py2mojo_rows_device_binding
from core.py2mojo_linear import py2mojo_linear_flags

from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.vendor import COMPILED_VENDOR

from glm.linear_route_controls import RIDGE_FAST_RESIDENT

from max.gpu.host import DeviceContext
from core.neural_context import process_ctx


# Lane binding-split-2 (2026-11-28): the DBSCAN, KernelDensity and labeled-reference imports
# (dbscan_native_device, kde_native_device, their request types, labeled_reference_predict and
# _resident, dbscan_core_device_pack, device_route, density_member, hierarchy_member) went with
# their entries to bindings/_mojolearn_density.mojo.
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


# TOMBSTONE: MOJOLEARN_PCA_FAST_COMPENSATED_COV (never measured, deleted) deleted 2026-11-09 by e4e58162e9; code
# recoverable at f59d913b0b (its reach counter export pca_compensated_cov_count).
# Restore: git apply experiments/removed/MOJOLEARN_PCA_FAST_COMPENSATED_COV.patch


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


# The class-weight programs of the linear machines (lane untangle-loads-2, 2026-12-02): LogisticRegression and
# LinearSVC read `label_weights_native_api_v1` from THIS binding (python/mojolearn/_native_logistic_bridge.py,
# bindings/svc_linear_boundary_unpack.mojo), not from `_mojolearn_x_trees`, so their lanes load no tree binding.
# The descriptor and its kernels are family-neutral (core/label_weights_native.mojo, core/label_weights_kernels.mojo);
# `_mojolearn_x_trees` registers the same one for the tree family.
def label_weights_native_api_v1_binding() raises -> PythonObject:
    var api = LABEL_WEIGHTS_API.get_or_create_ptr()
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
        # TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_estimators.patch
        # Lane binding-split-2 (2026-11-28): dbscan_fit, dbscan_fit_core, dbscan_core_arrays, the four
        # labeled_reference entries, the five kde entries, kde_native_api_v1, dbscan_native_api_v1 and the
        # DBSCAN and AgglomerativeClustering member publications moved with their bodies to
        # bindings/_mojolearn_density.mojo (estimators_store_v1 is exported by both: one named store).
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
        m.def_function[estimators_store_v1_binding]("estimators_store_v1")
        m.def_function[logistic_native_api_v1_binding]("logistic_native_api_v1")
        m.def_function[label_weights_native_api_v1_binding]("label_weights_native_api_v1")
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
        # Lane binding-split-2: the DBSCAN and AgglomerativeClustering member publications moved with
        # the DBSCAN table to bindings/_mojolearn_density.mojo.
        # The ridge multi table (core/linear_entry_table_multi.mojo).
        publish_ridge_multi()
        return published_module
    except e:
        abort(String("failed to create _mojolearn_estimators: ", e))


# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch


# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
