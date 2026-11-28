# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed host work of the `_mojolearn_estimators_host` binding (the CPU
column).

The Python door stays in `bindings/_mojolearn_estimators_host.mojo`: it
unpacks Python object arguments, releases the GIL, calls one function here
and converts the result back. The validation, the oracle calls and every
copy of a result into the caller's buffers live here with no Python import,
word for word as they were in the binding (lane thin-core, 2026-10-21: a
pure move, no bit change).

Lane binding-split-2 (2026-11-28): the PCA and TruncatedSVD bodies moved whole
to `decomposition/decomp_host_impl.mojo` and `_positive` to
`core/estimators_host_positive.mojo` (the decomposition binding left this
family's); the imports only they read went with them.
"""
from core.host_finite_scan import host_all_finite_list

from core.hostptr import f32_ptr, i32_ptr, read_f32
from checks.numerics import ftz
from core.device_fold import host_sum_f32_fixed
from core.host_predict_threads import host_predict_task_count
from core.estimators_host_positive import _positive
from dbscan.labeled_reference_host_predict import (
    host_labeled_reference_predict,
    labeled_reference_threshold,
    labeled_reference_validate,
)
from dbscan.host.dbscan_oracle import host_dbscan_fit
from gemm.host.identical_gemm import OP_TN, gemm_oracle
from glm.host.glm_oracle import host_ols_fit, host_ridge_fit
from glm.host.qn_oracle import host_qn_fit
from kde.host.kde_oracle import oracle_score_samples_into
from kde.impl.neighbors.kernel_density import (
    kde_fit_validate,
    kde_validate_data_ptr,
    kernel_from_name,
    metric_from_name,
)
from kernel_methods.host.km_host_oracle import (
    kmh_kernel_ridge_predict,
    kmh_nystroem_transform,
    kmh_rbf_sampler_transform,
)
from preprocessing.host.scaler_oracle import (
    host_minmax_transform,
    host_standard_transform,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


def kde_score_samples_host_run(
    tp: _F32P, qp: _F32P, op: _F32P, weights: List[Float32], has_weights: Bool,
    n_train: Int, n_query: Int, n_features: Int, bandwidth: Float32,
    kname: String, mname: String, want_total: Bool,
) raises -> Float64:
    """`kde_score_samples`' checks and scoring; returns the scores'
    `host_sum_f32_fixed` as binary64 when `want_total`, else 0."""
    # The GPU entry's checks, in its order, so a bad call raises the
    # same error before anything is read or written.
    var k = kernel_from_name(kname)
    var m = metric_from_name(mname)
    kde_fit_validate(n_train, n_features, bandwidth, k, m, weights, has_weights)
    if n_query <= 0:
        raise Error("kde: X must have at least one row (n_query)")
    kde_validate_data_ptr(tp, n_train, n_features, m, "train")
    kde_validate_data_ptr(qp, n_query, n_features, m, "query")
    # THE ONE CALL THAT COMPUTES ANYTHING. metric_arg is Minkowski's p,
    # 2.0 here as in the GPU binding, which passes no other value.
    # DEVIATION 2920: read in place and scored straight into `out`, the
    # query rows split across the host thread policy; the per-row
    # arithmetic is `oracle_score_samples`'s, which the checks keep.
    oracle_score_samples_into(
        tp, qp, weights, has_weights, n_train, n_query, n_features,
        bandwidth, k, m, op, host_predict_task_count(n_query), Float32(2.0),
    )
    if want_total:
        var scores = List[Float32](capacity=n_query)
        for i in range(n_query):
            scores.append(op[i])
        return Float64(host_sum_f32_fixed(scores, n_query))
    return 0.0


def ols_fit_host_run(x_address: Int, y_address: Int, wp: _F32P, nr: Int, nf: Int) raises:
    """`ols_fit` on the host: `n_features` coefficients written."""
    _positive(nr, "n_rows")
    _positive(nf, "n_features")
    var x = read_f32(x_address, nr * nf)
    var y = read_f32(y_address, nr)
    var w = host_ols_fit(x, y, nr, nf)
    for i in range(nf):
        wp[i] = w[i]


def ridge_fit_host_run(
    x_address: Int, y_address: Int, wp: _F32P, nr: Int, nf: Int, alpha: Float32,
) raises:
    """`ridge_fit` on the host: `n_features` coefficients written."""
    _positive(nr, "n_rows")
    _positive(nf, "n_features")
    var x = read_f32(x_address, nr * nf)
    var y = read_f32(y_address, nr)
    var w = host_ridge_fit(x, y, nr, nf, alpha)
    for i in range(nf):
        wp[i] = w[i]


def qn_fit_host_run(
    x_address: Int, y_address: Int, wp: _F32P, ip: _F32P,
    nr: Int, nf: Int, nc: Int, l1: Float64, l2: Float64,
    grad_tol: Float64, change_tol: Float64, max_iter: Int, ls_max: Int,
    mem: Int, fit_intercept: Bool, normalized: Bool, has_sw: Bool,
    loss: Int, sw_address: Int, svr_eps: Float64,
) raises -> Int:
    """`qn_fit` on the host: coefficients and `info` written; returns
    num_iters."""
    _positive(nr, "n_rows")
    _positive(nf, "n_features")
    var x = read_f32(x_address, nr * nf)
    var y = read_f32(y_address, nr)
    var sw = read_f32(sw_address, nr) if has_sw else List[Float32]()
    var coef = List[Float32]()
    var r = host_qn_fit(
        x, y, nr, nf, nc, l1, l2, grad_tol, change_tol, max_iter, ls_max,
        mem, fit_intercept, normalized, has_sw, loss, sw, coef, svr_eps,
    )
    for i in range(len(coef)):
        wp[i] = coef[i]
    ip[0] = r.fx
    ip[1] = Float32(r.retcode)
    return r.n_iter


def labeled_reference_predict_host_run(
    refs_address: Int, keys_address: Int, labels_address: Int,
    queries_address: Int, olp: _I32P, orp: _I32P,
    n_refs: Int, n_queries: Int, n_features: Int, metric: Int,
    eps: Float64, has_thresh: Bool,
) raises:
    """`labeled_reference_predict` on the host: labels and reference
    indices written."""
    labeled_reference_validate(n_refs, n_queries, n_features, metric)
    var refs = read_f32(refs_address, n_refs * n_features)
    var queries = read_f32(queries_address, n_queries * n_features)
    var kp = i32_ptr(keys_address)
    var lp = i32_ptr(labels_address)
    var keys = List[Int32](capacity=n_refs)
    var ref_labels = List[Int32](capacity=n_refs)
    for i in range(n_refs):
        keys.append(kp[i])
        ref_labels.append(lp[i])
    var thresh = Float32(0.0)
    if has_thresh:
        thresh = labeled_reference_threshold(metric, eps)
    var out = host_labeled_reference_predict(
        refs, n_refs, keys, ref_labels, queries, n_queries, n_features,
        metric, thresh, has_thresh,
    )
    for i in range(n_queries):
        olp[i] = out.labels[i]
        orp[i] = out.refs[i]


def dbscan_fit_host_run(
    x_address: Int, lp: _I32P, wa: Int, core_address: Int,
    nr: Int, nf: Int, eps: Float64, min_samples: Int, max_iter: Int,
    eps_nn_method: Int, metric: Int,
) raises -> Int:
    """`dbscan_fit` on the host: labels (and the core mask when
    `core_address != 0`) written; returns the propagation pass count."""
    if nr < 1 or nf < 1:
        raise Error(
            "dbscan_fit needs n_samples and n_features >= 1: got "
            + String(nr)
            + ", "
            + String(nf)
        )
    var x = read_f32(x_address, nr * nf)
    var weights = List[Float32]()
    if wa != 0:
        weights = read_f32(wa, nr)
    var fit = host_dbscan_fit(
        x, nr, nf, eps, min_samples, max_iter, eps_nn_method, metric,
        weights, wa != 0,
    )
    for i in range(nr):
        lp[i] = fit.labels[i]
    if core_address != 0:
        var cp = MutPointer[UInt8, MutUntrackedOrigin](
            unsafe_from_address=core_address
        )
        for i in range(nr):
            cp.unsafe_store(i, fit.core[i])
    return fit.passes



def _pp_minmax_finite(values: List[Float32]) raises:
    # parallel: the one host finite scan (was a serial isfinite loop)
    if not host_all_finite_list(values):
        raise Error("MinMaxScaler: nonfinite input or Float32 arithmetic overflow")


def _pp_standard_finite(values: List[Float32]) raises:
    # parallel: the one host finite scan (was a serial isfinite loop)
    if not host_all_finite_list(values):
        raise Error("StandardScaler: nonfinite input or Float32 arithmetic overflow")


def standard_transform_host_run(
    x: List[Float32], mean: List[Float32], scale: List[Float32], output: _F32P,
    n: Int, d: Int, inverse: Int, with_mean: Int, with_std: Int,
) raises:
    """`standard_transform` on the host: the refusals, then n*d outputs."""
    if len(x) < n * d or len(mean) < d or len(scale) < d or inverse < 0 or inverse > 1:
        raise Error("StandardScaler: invalid transform parameters")
    _pp_standard_finite(x)
    if with_mean != 0:
        _pp_standard_finite(mean)
    if with_std != 0:
        _pp_standard_finite(scale)
        for c in range(d):
            if scale[c] <= 0:
                raise Error("StandardScaler: scale must be positive")
    var result = host_standard_transform(x, mean, scale, n, d, inverse, with_mean, with_std)
    _pp_standard_finite(result)
    for i in range(n * d):
        output[i] = result[i]


def minmax_transform_host_run(
    x: List[Float32], scale: List[Float32], offset: List[Float32], output: _F32P,
    n: Int, d: Int, inverse: Int, clip: Int, lower: Float32, upper: Float32,
) raises:
    """`minmax_transform` on the host: the refusals, then n*d outputs."""
    if len(x) < n * d or len(scale) < d or len(offset) < d or inverse < 0 or inverse > 1 or clip < 0 or clip > 1:
        raise Error("MinMaxScaler: invalid transform parameters")
    _pp_minmax_finite(x)
    _pp_minmax_finite(scale)
    _pp_minmax_finite(offset)
    for c in range(d):
        if scale[c] <= 0:
            raise Error("MinMaxScaler: scale must be positive")
    var result = host_minmax_transform(x, scale, offset, n, d, inverse, clip, lower, upper)
    _pp_minmax_finite(result)
    for i in range(n * d):
        output[i] = result[i]


def cd_predict_host_run(
    x_address: Int, coef_address: Int, op: _F32P, n_rows: Int, n_cols: Int,
    intercept: Float32,
) raises:
    """`cd_predict` on the host: `gemm_oracle` at OP_TN, then
    `ftz(v + intercept)` when the intercept is not zero."""
    if n_rows < 1 or n_cols < 1:
        raise Error(
            "cd_predict_host needs n_rows and n_cols >= 1: got "
            + String(n_rows) + ", " + String(n_cols)
        )
    if n_cols <= 0:
        raise Error(
            "Parameter n_cols: number of columns cannot be less than one"
        )
    # A prediction takes any row count >= 1 (scikit-learn predicts one
    # row); cuML's two-row floor belongs to the fit (cdFit), not cdPredict.
    var x = read_f32(x_address, n_rows * n_cols)
    var coef = read_f32(coef_address, n_cols)
    var pred = gemm_oracle(x, coef, OP_TN, n_rows, 1, n_cols)
    for i in range(n_rows):
        var v = pred[i]
        if intercept != Float32(0.0):
            v = ftz(v + intercept)
        op[i] = v


def kernel_ridge_predict_host_run(
    op: _F32P, x_fit: List[Float32], dual: List[Float32], x_new: List[Float32],
    n: Int, d: Int, t: Int, kernel: Int, degree: Int, gamma: Float64,
    coef0: Float64, q: Int,
) raises:
    """`kernel_ridge_predict` on the host: q*t outputs written."""
    var out = kmh_kernel_ridge_predict(
        x_fit, dual, n, d, t, kernel, degree, gamma, coef0, x_new, q
    )
    for i in range(q * t):
        op.unsafe_store(i, out[i])
    _ = out^


def nystroem_transform_host_run(
    op: _F32P, components: List[Float32], normalization: List[Float32],
    x: List[Float32], q: Int, d: Int, kernel: Int, degree: Int,
    gamma: Float64, coef0: Float64, m: Int,
) raises:
    """`nystroem_transform` on the host: m*q outputs written."""
    var out = kmh_nystroem_transform(
        components, normalization, q, d, kernel, degree, gamma, coef0, x, m
    )
    for i in range(m * q):
        op.unsafe_store(i, out[i])
    _ = out^


def rbf_sampler_transform_host_run(
    op: _F32P, weights: List[Float32], offset: List[Float32], x: List[Float32],
    d: Int, q: Int, scale: Float32, m: Int,
) raises:
    """`rbf_sampler_transform` on the host: m*q outputs written."""
    var out = kmh_rbf_sampler_transform(weights, offset, d, q, scale, x, m)
    for i in range(m * q):
        op.unsafe_store(i, out[i])
    _ = out^
