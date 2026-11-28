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
from core.estimators_host_positive import _positive
# Lane binding-split-2: the KernelDensity, DBSCAN and labeled-reference bodies moved
# whole to dbscan/density_host_impl.mojo with their imports.
from gemm.host.identical_gemm import OP_TN, gemm_oracle
from glm.host.glm_oracle import host_ols_fit, host_ridge_fit
from glm.host.qn_oracle import host_qn_fit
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
