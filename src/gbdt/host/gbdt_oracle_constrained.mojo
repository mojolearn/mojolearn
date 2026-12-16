# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
             `_l1_direction`, `T(h * c + g, alpha) / (h + 1e-20f) - c`: the
             device's own body `walk_l1_direction` (leafwise_score_body.mojo,
             soft float64), called on the double bits (lane audit-devices:
             one body, was a second copy in hardware doubles).

This module imports nothing of the host oracles, so both walkers import it.
Per-leaf scalar work over one tree's leaves, inside a walk whose
evaluations already split across the cores.
"""
from std.math import fma
from std.memory import bitcast

from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import (
    clamp_leaf_value,
    walk_l1_direction,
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
    # lane audit-devices (2026-11-29): the device's body itself
    # (`walk_l1_direction`, leafwise_score_body.mojo), on the double bits;
    # was a second copy of its statements in hardware doubles
    var alpha = bitcast[DType.uint64](Float64(reg_alpha))
    var direction = List[Float32]()
    for i in range(len(gradient)):  # driver-loop: over the leaves
        if hessian[i] > 0:
            direction.append(
                walk_l1_direction(
                    bitcast[DType.uint64](gradient[i]),
                    bitcast[DType.uint64](hessian[i]),
                    bitcast[DType.uint64](Float64(point[i])),
                    alpha,
                )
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

