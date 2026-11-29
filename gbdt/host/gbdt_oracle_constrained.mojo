# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The two passes of the leaf walk UNDER SPLIT CONSTRAINTS on the host: the
CPU column of `gbdt/methods/leaves_estimation/constrained_walk.mojo`'s two
kernels (lanes gbdt-constraints-3 and -4, 2026-11-29).

The walk itself is not here. The host has two walkers
(`gbdt_oracle.mojo::_estimate_leaves_walk`, the oracle's losses, and
`gbdt_oracle_losses.mojo::_walker_estimate_walk`, every pointwise loss),
each written once and generic over `constrained`; their constrained
instantiations (the non-symmetric host fit with a `TSplitConstraints`,
`gbdt_oracle_depthwise.mojo::_ns_fit_core`) call these two bodies at the
points the device walk launches its two kernels:

  constrain  after every move and its `_regularize`, the start point
             included: `_constrain_point`, `clamp_leaf_value` per leaf (the
             searcher's clamp, one body with the device kernel), before
             `_oracle_move_to`;
  L1         after every accepted evaluation, when reg_alpha > 0:
             `_l1_direction`, `T(h * c + g, alpha) / (h + 1e-20f) - c` in
             hardware doubles, the statements of the device's
             `walk_l1_direction` (soft-float64 there, correctly rounded, so
             the same bits).

This module imports nothing of the host oracles, so both walkers import it.
Per-leaf scalar work over one tree's leaves, inside a walk whose
evaluations already split across the cores.
"""
from std.math import fma

from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import (
    clamp_leaf_value,
)
from gbdt.methods.score_calcer_body import FLOAT32_MAX


def _l1_direction(
    gradient: List[Float64],
    hessian: List[Float64],
    point: List[Float32],
    reg_alpha: Float32,
) -> List[Float32]:
    """The device's `walker_l1_direction_kernel`: per leaf, 0 when the
    second derivative is not positive, else the proximal Newton direction
    at the leaf's point (`walk_l1_direction`'s statements)."""
    comptime EPS_1E20F = Float64(Float32(1e-20))
    var alpha = Float64(reg_alpha)
    var direction = List[Float32]()
    for i in range(len(gradient)):  # driver-loop: over the leaves
        if hessian[i] > 0:
            var c = Float64(point[i])
            var z = fma(hessian[i], c, gradient[i])
            var thresholded = Float64(0.0)
            if z > alpha:
                thresholded = z - alpha
            elif z < -alpha:
                thresholded = z + alpha
            direction.append(
                Float32(thresholded / (hessian[i] + EPS_1E20F) - c)
            )
        else:
            direction.append(Float32(0.0))
    return direction^


def _constrain_point(
    mut point: List[Float32],
    max_delta_step: Float32,
    has_bounds: Bool,
    lower: List[Float32],
    upper: List[Float32],
):
    """The device's `walker_constrain_kernel` (without its `MoveTo`, which
    is the caller's `_oracle_move_to`): every leaf's point under its
    limits, in place."""
    for leaf in range(len(point)):  # driver-loop: over the leaves
        var lo = -FLOAT32_MAX
        var hi = FLOAT32_MAX
        if has_bounds:
            lo = lower[leaf]
            hi = upper[leaf]
        point[leaf] = clamp_leaf_value(point[leaf], max_delta_step, lo, hi)

