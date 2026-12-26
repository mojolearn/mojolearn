# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Internal CPU verifier: compiled into the gp host binding for identity checks; not a public CPU surface.
"""`GaussianProcessRegressor.sample_y` on the HOST (2026-09-15), the
internal CPU verifier of `gaussian_process/estimator.mojo::gpr_sample_y_host`.

A separate file from `gpr_oracle.mojo` because the stream imports
`core/philox.mojo`, and `gpr_oracle.mojo`'s import list is pinned GPU-free
(test_cpu_training_gp). Every step is the device line's host spelling,
DEVIATION 2793 in `gaussian_process/checks/sample_y.mojo`:

    K_* = k(Xtr, X*)    gpr_host_kernel_matrix, is_self False
    mean                gemm_oracle(kcross, dual, OP_TN, n_star, 1, n_train)
    V = L^-1 K_*        chol_host_trsm_lower in place
    V^T V               gemm_oracle(V, V, OP_TN, n_star, n_star, n_train)
    K** = k(X*, X*)     gpr_host_kernel_matrix, is_self True
    C, mirrored         gp_sample_y_covariance (shared host code)
    L_C                 chol_host_potrf(C, n_star, 2^-20)
    Z                   gp_sample_y_normals (shared host code)
    L_C Z               gemm_oracle(L_C, Z, OP_NN, n_star, n_samples, n_star)
    y                   gp_sample_y_add_mean (shared host code)

Public CPU access to `sample_y` from a saved model is not here; it belongs
to lane/inference-neighbors-density. The sabotage build moves this path
through `gpr_oracle.mojo`'s descending feature walk (both kernel matrices)
and `gemm_oracle`'s own leaf.
"""

from cholesky.host.chol_oracle import (
    chol_host_jitter_pinned,
    chol_host_potrf,
    chol_host_trsm_lower,
)
from gaussian_process.checks.sample_y import (
    gp_sample_y_add_mean,
    gp_sample_y_check_factor,
    gp_sample_y_covariance,
    gp_sample_y_normals,
    gp_sample_y_validate,
)
from gaussian_process.host.gpr_oracle import (
    GPHostKernelSpec,
    gpr_host_kernel_diag,
    gpr_host_kernel_diag_rows,
    gpr_host_kernel_matrix,
    gpr_host_validate_data,
    gpr_host_validate_kernel,
)
from gaussian_process.host.gpr_targets_host import gpr_host_targets_draws
from checks.numerics import ftz, identical_sqrt
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from gemm.host.identical_gemm import OP_NN, OP_TN, gemm_oracle
from gemm.host_gemm_simd import host_gemm_identical


def gpr_host_sample_y(
    x_train: List[Float32],
    l: List[Float32],
    dual: List[Float32],
    n_train: Int,
    n_features: Int,
    spec: GPHostKernelSpec,
    info: Int,
    x_star: List[Float32],
    n_star: Int,
    n_samples: Int,
    seed: UInt64,
    targets: Int = 1,
    scales: Int = 0,
) raises -> List[Float32]:
    """`n_star x n_samples` float32 row-major draws, the device method's
    bytes; of T = `targets` >= 2 (the dual n_train x T), `n_star x T x
    n_samples` at the targets' own `scales`."""
    gp_sample_y_validate(info, n_star, n_samples)
    gpr_host_validate_data(x_star, n_star, n_features, String("X_star"))
    var kcross = gpr_host_kernel_matrix(
        x_train, n_train, x_star, n_star, n_features, spec, False
    )
    var mean = host_gemm_identical(kcross, dual, OP_TN, n_star, targets, n_train)
    chol_host_trsm_lower(l, kcross, n_train, n_star)
    var vtv = host_gemm_identical(kcross, kcross, OP_TN, n_star, n_star, n_train)
    var kss = gpr_host_kernel_matrix(
        x_star, n_star, x_star, n_star, n_features, spec, True
    )
    var cov = gp_sample_y_covariance(kss, vtv, n_star)
    var y = _host_draws(cov, mean, n_star, n_samples, seed, targets, scales)
    _ = kcross^
    _ = vtv^
    _ = kss^
    _ = cov^
    return y^


def _host_draws(
    cov: List[Float32], mean: List[Float32], n_star: Int, n_samples: Int, seed: UInt64, targets: Int = 1,
    scales: Int = 0,
) raises -> List[Float32]:
    """`estimator.mojo::_gp_draws`: the draws of N(mean, cov), `n_star x n_samples` row-major; the posterior's and the
    prior's; `targets` T >= 2: a fitted model's, `n_star x T x n_samples`."""
    var factor = chol_host_potrf(cov, n_star, chol_host_jitter_pinned())
    gp_sample_y_check_factor(factor.info, n_star)
    var columns = n_samples * targets
    var z = gp_sample_y_normals(n_star, columns, seed)
    var lz = host_gemm_identical(factor.l, z, OP_NN, n_star, columns, n_star)
    var y: List[Float32]
    if targets > 1:
        y = gpr_host_targets_draws(mean, lz, scales, n_star, targets, n_samples)
    else:
        y = gp_sample_y_add_mean(mean, lz, n_star, n_samples)
    _ = factor^
    _ = z^
    _ = lz^
    return y^


def gpr_host_prior_std(spec: GPHostKernelSpec, n_features: Int) raises -> Float32:
    """`gpr_prior.mojo::gpr_prior_std_value`: sqrt(k(x, x)), one value for every row (DEVIATION 1770)."""
    gpr_host_validate_kernel(spec, n_features)
    return ftz(identical_sqrt(gpr_host_kernel_diag(spec)))


def gpr_host_prior_std_rows(
    spec: GPHostKernelSpec, x_star: List[Float32], n_star: Int, n_features: Int, targets: Int,
    dst: MutPointer[Float32, MutUntrackedOrigin],
) raises:
    """`gpr_prior_std_device` where the diagonal varies (lane w737): each row's sqrt(k(x, x)), once a target."""
    gpr_host_validate_data(x_star, n_star, n_features, String("X_star"))
    var diag = gpr_host_kernel_diag_rows(x_star, n_star, n_features, spec)
    for i in range(n_star):  # one root a row, beside the diagonal's fold over the features
        var value = ftz(identical_sqrt(diag[i]))
        for t in range(targets):
            dst.unsafe_store(i * targets + t, value)


def gpr_host_prior_cov(
    spec: GPHostKernelSpec, x_star: List[Float32], n_star: Int, n_features: Int, targets: Int
) raises -> List[Float32]:
    """`gpr_prior.mojo::gpr_prior_cov_device`: k(X, X), `n_star x n_star x targets` row-major, each target's the
    same (scikit-learn _gpr.py predict before a fit: `np.repeat(..., axis=-1)`)."""
    gpr_host_validate_data(x_star, n_star, n_features, String("X_star"))
    var kss = gpr_host_kernel_matrix(x_star, n_star, x_star, n_star, n_features, spec, True)
    if targets == 1:
        return kss^
    var width = n_star * targets
    var wide = List[Float32](unsafe_uninit_length=n_star * width)  # every word written below
    var dst = wide.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
    var tasks = host_predict_task_count_work(n_star, n_star * width)
    var chunk = host_predict_chunk(n_star, tasks)

    def _rows(task: Int) {imm kss, imm n_star, imm targets, imm width, imm chunk, imm dst}:
        for i in range(task * chunk, min(task * chunk + chunk, n_star)):
            for j in range(n_star):
                for t in range(targets):
                    dst.unsafe_store(i * width + j * targets + t, kss[i * n_star + j])

    if tasks == 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    return wide^


def gpr_host_prior_sample(
    spec: GPHostKernelSpec, x_star: List[Float32], n_star: Int, n_features: Int, targets: Int, n_samples: Int,
    seed: UInt64,
) raises -> List[Float32]:
    """`gpr_prior.mojo::gpr_prior_sample_device`: `n_star x targets x n_samples` draws of N(0, k(X, X)); target t's
    draw s is the stream's column t * n_samples + s, so the targets are independent."""
    gp_sample_y_validate(0, n_star, n_samples)
    gpr_host_validate_data(x_star, n_star, n_features, String("X_star"))
    var kss = gpr_host_kernel_matrix(x_star, n_star, x_star, n_star, n_features, spec, True)
    var zeros = List[Float32](length=n_star, fill=Float32(0.0))
    var y = _host_draws(kss, zeros, n_star, targets * n_samples, seed)
    _ = kss^
    _ = zeros^
    return y^


def gpr_host_predict_cov(
    x_train: List[Float32],
    l: List[Float32],
    dual: List[Float32],
    n_train: Int,
    n_features: Int,
    spec: GPHostKernelSpec,
    info: Int,
    x_star: List[Float32],
    n_star: Int,
    mut mean_out: List[Float32],
    targets: Int = 1,
) raises -> List[Float32]:
    """`predict(X, return_cov=True)`: `gpr_predict_cov_host`'s bytes. Writes
    the mean into `mean_out`, returns the `n_star x n_star` covariance
    (`gpr_host_sample_y`'s first half, the same line for line), both in the
    normalized scale; `targets` T >= 2: the dual is n_train x T and the mean
    n_star x T."""
    if info != 0:
        raise Error(
            "gpr_predict_cov_host: refusing to predict from a FAILED fit"
            " (info=" + String(info) + "). Refit with a larger alpha."
        )
    if n_star <= 0:
        raise Error("gpr_predict_cov_host: n_star must be positive, got " + String(n_star))
    gpr_host_validate_data(x_star, n_star, n_features, String("X_star"))
    var kcross = gpr_host_kernel_matrix(
        x_train, n_train, x_star, n_star, n_features, spec, False
    )
    mean_out = gemm_oracle(kcross, dual, OP_TN, n_star, targets, n_train)
    chol_host_trsm_lower(l, kcross, n_train, n_star)
    var vtv = gemm_oracle(kcross, kcross, OP_TN, n_star, n_star, n_train)
    var kss = gpr_host_kernel_matrix(
        x_star, n_star, x_star, n_star, n_features, spec, True
    )
    var cov = gp_sample_y_covariance(kss, vtv, n_star)
    _ = kcross^
    _ = vtv^
    _ = kss^
    return cov^
