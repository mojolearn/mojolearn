# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The leaf walk UNDER SPLIT CONSTRAINTS on the host: the CPU column of
`gbdt/methods/leaves_estimation/constrained_walk.mojo` (lane
gbdt-constraints-3, 2026-11-29).

Only the non-symmetric host fit with a `TSplitConstraints`
(`gbdt_oracle_depthwise.mojo::_ns_fit_core`) calls it; the two host walkers
it stands beside (`gbdt_oracle.mojo::_estimate_leaves`,
`gbdt_oracle_losses.mojo::_walker_estimate`) are not changed. It calls their
bodies (`_walker_move`, `_regularize`, `_oracle_move_to`, the two
evaluations, `_second_derivatives`, `_diagonal_direction`) in their order
and adds the device walk's two passes at the same points:

  constrain  after every move and its `_regularize`, the start point
             included: `clamp_leaf_value` (the searcher's clamp, one body
             with the device kernel), before `_oracle_move_to`;
  L1         after every accepted evaluation, when reg_alpha > 0: the
             direction `T(h * c + g, alpha) / (h + 1e-20f) - c` in hardware
             doubles, the statements of the device's `walk_l1_direction`
             (soft-float64 there, correctly rounded, so the same bits).

A change to the walk's sequence in either host walker or in
`constrained_walk.mojo` is to be made here too.
"""
from std.math import fma

from gbdt.host.gbdt_oracle import (
    GBDT_FLOAT32_MAX,
    GBDT_ORACLE_HOST_SABOTAGE,
    GBDT_PINNED_SM,
    _diagonal_direction,
    _gather_rows,
    _leaf_bins,
    _oracle_eval,
    _oracle_move_to,
    _pinned_partition_stats,
    _regularize,
    _second_derivatives,
    _walker_move,
)
from gbdt.host.gbdt_oracle_losses import GbdtHostLoss, _loss_eval
from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import (
    clamp_leaf_value,
)
from gbdt.options.catboost_options import LEAF_ESTIMATION_NEWTON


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
        var lo = -GBDT_FLOAT32_MAX
        var hi = GBDT_FLOAT32_MAX
        if has_bounds:
            lo = lower[leaf]
            hi = upper[leaf]
        point[leaf] = clamp_leaf_value(point[leaf], max_delta_step, lo, hi)


def _estimate_leaves_constrained[
    plain: Bool
](
    loss: GbdtHostLoss,
    targets: List[Float32],
    cursor: List[Float32],
    row_index: List[Int],
    offsets: List[Int],
    sizes: List[Int],
    n_rows: Int,
    border: Float32,
    l2_leaf_reg: Float32,
    iterations: Int,
    weights: List[Float32],
    reg_alpha: Float32,
    max_delta_step: Float32,
    has_bounds: Bool,
    lower: List[Float32],
    upper: List[Float32],
) raises -> List[Float32]:
    """One estimation task under split constraints. `plain` (comptime)
    picks the evaluation the unconstrained fit would have used for this
    loss: `_oracle_eval` with Newton leaves (`_estimate_leaves`, the
    Logloss Newton walker) or `_loss_eval` with `loss.method`
    (`_estimate_leaves_for_loss`'s walker). `lower` / `upper` are the
    tree's value bounds in the model's bin order, read with `has_bounds`.
    Every leaf of the result is inside its limits."""
    var n_leaves = len(sizes)
    if has_bounds and (len(lower) != n_leaves or len(upper) != n_leaves):
        raise Error(
            "constrained leaf walk: " + String(len(lower)) + " bounds for "
            + String(n_leaves) + " leaves"
        )
    var g_target = List[Float32](length=n_rows, fill=Float32(0.0))
    var g_cursor = List[Float32](length=n_rows, fill=Float32(0.0))
    _gather_rows(targets, row_index, n_rows, g_target)
    _gather_rows(cursor, row_index, n_rows, g_cursor)
    var g_weights = List[Float32]()
    var weights_cpu = List[Float64]()
    if len(weights) > 0:
        g_weights = List[Float32](length=n_rows, fill=Float32(0.0))
        _gather_rows(weights, row_index, n_rows, g_weights)
        var weight_sums = List[Float32](length=n_leaves, fill=Float32(0.0))
        _pinned_partition_stats(
            g_weights, offsets, sizes, 2 * GBDT_PINNED_SM, weight_sums
        )
        for leaf in range(n_leaves):  # driver-loop: over the leaves
            weights_cpu.append(Float64(weight_sums[leaf]))
    else:
        for leaf in range(n_leaves):  # driver-loop: over the leaves
            weights_cpu.append(Float64(sizes[leaf]))
    var bins = List[Int](length=n_rows, fill=0)
    _leaf_bins(offsets, sizes, n_rows, bins)
    var lambda_reg = Float64(l2_leaf_reg)
    comptime if GBDT_ORACLE_HOST_SABOTAGE:
        lambda_reg = lambda_reg + 1.0
    var method = loss.method
    comptime if plain:
        method = LEAF_ESTIMATION_NEWTON

    var current_point = List[Float32](length=n_leaves, fill=Float32(0.0))
    # the start point: the zero point under the limits
    var cur_point = List[Float32](length=n_leaves, fill=Float32(0.0))
    _regularize(weights_cpu, cur_point)
    _constrain_point(cur_point, max_delta_step, has_bounds, lower, upper)
    var cur_value = Float64(0.0)
    var cur_grad = List[Float64]()
    var cached_der2 = List[Float64]()
    _oracle_move_to(cur_point, current_point, bins, g_cursor, n_rows)
    comptime if plain:
        _oracle_eval(
            g_target, g_cursor, offsets, sizes, n_rows, border, lambda_reg,
            cur_value, cur_grad, cached_der2, g_weights,
        )
    else:
        _loss_eval(
            loss, g_target, g_cursor, offsets, sizes, n_rows, lambda_reg,
            cur_value, cur_grad, cached_der2, g_weights,
        )
    var cur_hess = _second_derivatives(method, weights_cpu, lambda_reg, cached_der2)
    var direction = _diagonal_direction(cur_grad, cur_hess)
    if reg_alpha > Float32(0.0):
        direction = _l1_direction(cur_grad, cur_hess, cur_point, reg_alpha)

    if iterations == 1:
        var result = _walker_move(cur_point, direction, 1.0)
        _regularize(weights_cpu, result)
        _constrain_point(result, max_delta_step, has_bounds, lower, upper)
        return result^

    var updated = False
    var iteration = 0
    while iteration < iterations:
        var function_value = cur_value
        var step = Float64(1.0)
        var accepted = False
        var next_value = Float64(0.0)
        var next_grad = List[Float64]()
        while iteration < iterations or ((not updated) and iteration < 100):
            var next_point = _walker_move(cur_point, direction, step)
            _regularize(weights_cpu, next_point)
            _constrain_point(next_point, max_delta_step, has_bounds, lower, upper)
            _oracle_move_to(next_point, current_point, bins, g_cursor, n_rows)
            comptime if plain:
                _oracle_eval(
                    g_target, g_cursor, offsets, sizes, n_rows, border,
                    lambda_reg, next_value, next_grad, cached_der2, g_weights,
                )
            else:
                _loss_eval(
                    loss, g_target, g_cursor, offsets, sizes, n_rows,
                    lambda_reg, next_value, next_grad, cached_der2, g_weights,
                )
            if function_value <= next_value:
                cur_hess = _second_derivatives(method, weights_cpu, lambda_reg, cached_der2)
                cur_point = next_point.copy()
                cur_value = next_value
                cur_grad = next_grad.copy()
                direction = _diagonal_direction(cur_grad, cur_hess)
                if reg_alpha > Float32(0.0):
                    direction = _l1_direction(cur_grad, cur_hess, cur_point, reg_alpha)
                iteration += 1
                updated = True
                accepted = True
                break
            iteration += 1
            step /= 2
        if not accepted:
            break
    return cur_point^
