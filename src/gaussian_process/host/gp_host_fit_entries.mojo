# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed GP and Cholesky host bodies behind `bindings/_mojolearn_gp_host.mojo`'s
Python doors (lane thin-trees-metrics, 2026-10-21: moved word for word out of
that shell, so a Python-free caller reaches the same source; no Python here).
The address and params contracts are that file's."""
from std.memory import unsafe_memcpy
from core.hostptr import f32_ptr, f64_ptr
from gaussian_process.host.gpr_targets_host import gpr_host_targets_shift, gpr_host_targets_spread
from gaussian_process.host.gp_theta import (
    gp_theta_param,
)
from gaussian_process.host.gpr_grad_oracle import gpr_host_lml_grad
from gaussian_process.gp_grad_items import gp_free_count
from gaussian_process.host.gp_optim_host import GPHostOptimizer
from cholesky.host.chol_oracle import chol_host_potrf
from cholesky.host.chol_oracle import chol_host_factor_run as _cholesky_factor_run  # lane dedup-core: the one body
from gaussian_process.unnorm import GP_UNNORM_COV, GP_UNNORM_MEAN, gp_unnorm_cell
from gaussian_process.host.gpr_oracle import GPHostKernelSpec, gpr_host_fit
from gaussian_process.host.sample_y_oracle import gpr_host_predict_cov, gpr_host_sample_y
from gaussian_process.host.gpc_oracle import gpc_host_fit


def _gpr_fit_run(
    x: List[Float32],
    y: List[Float32],
    spec: GPHostKernelSpec,
    n_train: Int,
    n_features: Int,
    alpha: Float32,
    lp: MutPointer[Float32, MutUntrackedOrigin],
    dp: MutPointer[Float32, MutUntrackedOrigin],
    sp: MutPointer[Float64, MutUntrackedOrigin],
    targets: Int = 1,
) raises -> Int:
    """The GIL-free half of `gpr_fit_binding`."""
    var model = gpr_host_fit(x, n_train, n_features, y, spec, alpha, targets)
    for i in range(n_train * n_train):
        lp.unsafe_store(i, model.l[i])
    for i in range(n_train * targets):
        dp.unsafe_store(i, model.dual[i])
    # info, nb, logdet, ydotalpha, lml -- the GPU binding's order; each
    # float32 widens to float64 exactly.
    sp.unsafe_store(0, Float64(model.info))
    sp.unsafe_store(1, Float64(model.nb))
    sp.unsafe_store(2, Float64(model.logdet))
    sp.unsafe_store(3, Float64(model.ydotalpha))
    sp.unsafe_store(4, Float64(model.lml))
    var info = model.info
    _ = model^
    return info


def _gpc_fit_run(
    x: List[Float32],
    y: List[Float32],
    spec: GPHostKernelSpec,
    n_train: Int,
    n_features: Int,
    max_iter_predict: Int,
    lp: MutPointer[Float32, MutUntrackedOrigin],
    pp: MutPointer[Float32, MutUntrackedOrigin],
    wp: MutPointer[Float32, MutUntrackedOrigin],
    sp: MutPointer[Float64, MutUntrackedOrigin],
) raises -> Int:
    """The GIL-free half of `gpc_fit_binding`."""
    var fit = gpc_host_fit(x, n_train, n_features, y, spec, max_iter_predict)
    for i in range(n_train * n_train):
        lp.unsafe_store(i, fit.l[i])
    for i in range(n_train):
        pp.unsafe_store(i, fit.pi[i])
        wp.unsafe_store(i, fit.wsr[i])
    sp.unsafe_store(0, Float64(fit.lml))
    sp.unsafe_store(1, Float64(fit.n_iter))
    sp.unsafe_store(2, Float64(fit.nb))
    return fit.n_iter


def _gpr_host_optimize(
    x: List[Float32],
    n_train: Int,
    n_features: Int,
    y: List[Float32],
    spec: GPHostKernelSpec,
    free: List[Int32],
    bounds: List[Float32],
    alpha: Float32,
    n_restarts: Int,
    seed_lo: UInt32,
    seed_hi: UInt32,
    tp: MutPointer[Float64, MutUntrackedOrigin],
    vp: MutPointer[Float64, MutUntrackedOrigin],
    rp: MutPointer[Float64, MutUntrackedOrigin],
    targets: Int = 1,
) raises -> Int:
    """`gaussian_process/gp_optim.mojo::gpr_optimize_device` on the host:
    the same `gp_optim_items` statements (tid 0 of 1 thread), the same
    order, each evaluation `gpr_host_lml_grad` at the parameter table the
    items wrote."""
    var nt = gp_free_count(spec.kinds, spec.ls_len, free)
    if nt < 1:
        raise Error("gpr_optimize: the kernel has no free hyperparameter")
    if len(bounds) != 2 * nt:
        raise Error(
            "gpr_optimize: bounds holds " + String(len(bounds)) + " values, the kernel's "
            + String(nt) + " free hyperparameters need " + String(2 * nt)
        )
    if n_restarts < 0:
        raise Error("gpr_optimize: n_restarts cannot be negative")
    var optimizer = GPHostOptimizer(spec, free, bounds, nt, n_restarts)
    for run in range(1 + n_restarts):  # driver-loop: over optimizer restarts (model structure)
        optimizer.start(run, seed_lo, seed_hi)
        while True:  # driver-loop: over optimizer evaluations, bounded by the driver's cap
            var r = gpr_host_lml_grad(x, n_train, n_features, y, optimizer.kernel(), free, alpha, targets)
            if optimizer.step(r.lml, r.grad, r.info):
                break
        optimizer.end(run)
    optimizer.finish()
    for i in range(nt):
        tp.unsafe_store(i, Float64(optimizer.res[i]))
        vp.unsafe_store(i, Float64(optimizer.res[nt + i]))
    for i in range(len(optimizer.rec)):
        rp.unsafe_store(i, Float64(optimizer.rec[i]))
    return optimizer.best()


# _cholesky_factor_run: deleted by lane dedup-core (2026-12-10); the one body is cholesky/host/chol_oracle.mojo
# `chol_host_factor_run`, imported above under this name.


def _gpr_sample_y_run(
    xt: List[Float32],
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
    yp: MutPointer[Float32, MutUntrackedOrigin],
    unnorm: Bool,
    y_std: Float32,
    y_mean: Float32,
    targets: Int = 1,
    scales: Int = 0,
) raises:
    """The GIL-free half of `gpr_sample_y_binding`."""
    var y = gpr_host_sample_y(
        xt, l, dual, n_train, n_features, spec, info, x_star, n_star,
        n_samples, seed, targets, scales,
    )
    if targets > 1:  # the draws are at their targets' scales already
        unsafe_memcpy(dest=yp, src=y.unsafe_ptr(), count=len(y))
        _ = len(y)
        return
    for i in range(n_star * n_samples):
        yp.unsafe_store(i, gp_unnorm_cell(y[i], y_std, y_mean, GP_UNNORM_MEAN) if unnorm else y[i])
    _ = y^


def _gpr_predict_cov_run(
    xt: List[Float32],
    l: List[Float32],
    dual: List[Float32],
    n_train: Int,
    n_features: Int,
    spec: GPHostKernelSpec,
    info: Int,
    x_star: List[Float32],
    n_star: Int,
    mp: MutPointer[Float32, MutUntrackedOrigin],
    cp: MutPointer[Float32, MutUntrackedOrigin],
    unnorm: Bool,
    y_std: Float32,
    y_mean: Float32,
    targets: Int = 1,
    scales: Int = 0,
) raises:
    """The GIL-free half of `gpr_predict_cov_binding`."""
    var mean = List[Float32]()
    var cov = gpr_host_predict_cov(
        xt, l, dual, n_train, n_features, spec, info, x_star, n_star, mean, targets
    )
    if targets > 1:
        gpr_host_targets_shift(mean, Int(mp), scales, n_star, targets)
        gpr_host_targets_spread(cov, Int(cp), scales, n_star * n_star, targets, GP_UNNORM_COV)
        return
    for i in range(n_star):
        mp.unsafe_store(i, gp_unnorm_cell(mean[i], y_std, y_mean, GP_UNNORM_MEAN) if unnorm else mean[i])
    for i in range(n_star * n_star):
        cp.unsafe_store(i, gp_unnorm_cell(cov[i], y_std, y_mean, GP_UNNORM_COV) if unnorm else cov[i])
    _ = mean^
    _ = cov^


def _gpr_lml_grad_run(
    x: List[Float32],
    n_train: Int,
    n_features: Int,
    y: List[Float32],
    spec: GPHostKernelSpec,
    free: List[Int32],
    alpha: Float32,
    gp: MutPointer[Float64, MutUntrackedOrigin],
    sp: MutPointer[Float64, MutUntrackedOrigin],
    targets: Int = 1,
) raises -> Int:
    """The GIL-free half of `gpr_lml_grad_binding`; returns `info`."""
    var r = gpr_host_lml_grad(x, n_train, n_features, y, spec, free, alpha, targets)
    for i in range(len(r.grad)):
        gp.unsafe_store(i, Float64(r.grad[i]))
    sp.unsafe_store(0, Float64(r.info))
    sp.unsafe_store(1, Float64(r.lml))
    var info = r.info
    _ = r^
    return info


# TOMBSTONE: gp_log64 (dead native entry: no live caller) deleted 2026-10-26 by c8e73e3a4; code recoverable at 485ba9cc1.
# Restore: git apply experiments/removed/gp_log64.patch


def gp_theta_params_list(values: List[Float64]) -> List[Float64]:
    """`gp_theta_param` of each value, widened to float64, in order."""
    var out = List[Float64]()
    for i in range(len(values)):
        out.append(Float64(gp_theta_param(values[i])))
    return out^

