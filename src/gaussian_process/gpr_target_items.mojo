# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GaussianProcessRegressor on a y of T >= 2 targets (lane w708a): the statements that see the target axis, ONE
definition for the device (gaussian_process/gpr_targets.mojo) and the host column
(gaussian_process/host/gpr_targets_host.mojo). scikit-learn 1.9.1 _gpr.py: one kernel and one factor for every target,

    alpha_       cho_solve(L, y), n x T row-major
    lml          the sum over the targets of -0.5 y_t . alpha_t - 0.5 log|K| - n/2 log(2 pi)
    gradient     0.5 sum_ij (sum_t alpha_it alpha_jt - T Kinv_ij) dK_ij
    predictions  target t's own shift and scale: mean_t = s_t m_t + mu_t, std_t = sqrt(var s_t^2), cov_t = cov s_t^2

A fit of one target never reaches this file: it runs gpc_items.mojo's and gp_grad_items.mojo's items as before."""
from checks.numerics import ftz, identical_mul, identical_mul_add
from gaussian_process.gp_grad_items import GP_GRAD_ROWS
from gaussian_process.gpc_items import GPC_FOLD
from gaussian_process.unnorm import GP_UNNORM_MEAN, gp_unnorm_cell

comptime _P = MutPointer[Float32, MutAnyOrigin]


@always_inline
def gpr_targets_ydot_part_item(k: Int, y: _P, dual: _P, n: Int, nb: Int, targets: Int, part: _P):
    """Item k = t * nb + b: target t's y . alpha_ over row block b, `gpr_ydot_part_item`'s chain on a stride of T."""
    var t = k // nb
    var lo = (k - t * nb) * GPC_FOLD
    var hi = min(lo + GPC_FOLD, n)
    var acc = Float32(0.0)
    for i in range(lo, hi):
        var at = i * targets + t
        acc = ftz(identical_mul_add(ftz(y.unsafe_load(at)), ftz(dual.unsafe_load(at)), acc))
    part.unsafe_store(k, acc)


@always_inline
def gpr_targets_ydot_fin(t: Int, part: _P, nb: Int) -> Float32:
    """Target t's block partials added ascending (`gpr_ydot_fin`)."""
    var acc = Float32(0.0)
    for b in range(nb):
        acc = ftz(acc + part.unsafe_load(t * nb + b))
    return ftz(acc)


@always_inline
def gpr_targets_grad_part_item(k: Int, dual: _P, kinv: _P, dk: _P, n: Int, nb: Int, targets: Int, part: _P):
    """`gp_grad_part_item` with the inner term summed over the targets: w = -(T Kinv_ij), then + alpha_it alpha_jt,
    t ascending. The partials are finished by `gp_grad_fin_item`, as one target's are."""
    var p = k // nb
    var b = k - p * nb
    var base = p * n * n
    var lo = b * GP_GRAD_ROWS
    var hi = min(lo + GP_GRAD_ROWS, n)
    var count = Float32(targets)
    var acc = Float32(0.0)
    for i in range(lo, hi):
        for j in range(n):
            var w = ftz(-ftz(identical_mul(count, ftz(kinv.unsafe_load(i * n + j)))))
            for t in range(targets):
                w = ftz(identical_mul_add(ftz(dual.unsafe_load(i * targets + t)), ftz(dual.unsafe_load(j * targets + t)), w))
            acc = ftz(identical_mul_add(w, ftz(dk.unsafe_load(base + j * n + i)), acc))
    part.unsafe_store(k, acc)


@always_inline
def gpr_targets_shift_item(c: Int, dst: _P, scales: _P, targets: Int):
    """Word c of a rows x T table of means, in place: `scales` holds the T standard deviations, then the T means."""
    var t = c - (c // targets) * targets
    dst.unsafe_store(c, gp_unnorm_cell(dst.unsafe_load(c), scales.unsafe_load(t), scales.unsafe_load(targets + t),
                                       GP_UNNORM_MEAN))


@always_inline
def gpr_targets_spread_item(c: Int, src: _P, dst: _P, scales: _P, targets: Int, mode: Int):
    """dst[cell, t] from the one normalized value src[cell] (a variance or a covariance) at target t's scale."""
    var cell = c // targets
    dst.unsafe_store(c, gp_unnorm_cell(src.unsafe_load(cell), scales.unsafe_load(c - cell * targets), Float32(0.0), mode))


@always_inline
def gpr_targets_draw_item(c: Int, mean: _P, lz: _P, dst: _P, scales: _P, targets: Int, samples: Int):
    """dst[i, t, s] = s_t (mean[i, t] + (L_C Z)[i, t * samples + s]) + mu_t (`gp_sample_y_add_mean`, then normalize_y)."""
    var width = targets * samples
    var i = c // width
    var t = (c - i * width) // samples
    var v = ftz(ftz(mean.unsafe_load(i * targets + t)) + ftz(lz.unsafe_load(c)))
    dst.unsafe_store(c, gp_unnorm_cell(v, scales.unsafe_load(t), scales.unsafe_load(targets + t), GP_UNNORM_MEAN))
