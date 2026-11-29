# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The leafwise score statements, written ONCE (AGENTS.md "One body per
operation"; lane gbdt-cpu-rest-4-ns, 2026-11-23).

GPU-free: no `max.gpu`, no `DeviceContext`, no kernel. The device's score
kernels (`kernel/compute_scores.mojo`: `_leafwise_scan_part`, which
`compute_optimal_split_kernel` (Lossguide) and
`compute_optimal_splits_region_kernel` (Depthwise) run, and the symmetric
`compute_optimal_splits_kernel`) and the CPU non-symmetric driver
(`gbdt/host/gbdt_oracle_depthwise.mojo::_leafwise_gain`), the CPU symmetric
and multiclass searchers (`gbdt/host/gbdt_oracle.mojo::_add_leaf_cosine`)
call these, so a candidate is scored with the same statements on every
column:

- `child_hessian_below`: the child-Hessian rejection, by bits;
- `add_leaf_score`: `calcer.AddLeaf(sum, weight)` for the Cosine /
  NewtonCosine and L2 / NewtonL2 calcers (the old `_add_leaf`);
- `leafwise_finish_gain`: the Cosine normalization, the per-feature noise
  draw, the zero-part rule and the gain times the feature weight.

Before this module the host held its own copies of all three (the inline
bits test and tail in `_leafwise_gain`, `_add_leaf_cosine`, and
`gbdt_oracle_lossguide.add_leaf_l2`). Their statements were the kernel's
one for one (the pinned arm), so no bit is expected to move.
"""
from std.memory import bitcast

from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_IDENTICAL,
    ftz,
    identical_mul_add,
)
from gbdt.gpu_util.kernel.random_gen import advance_seed_k, next_normal_f
from gbdt.methods.score_calcer_body import FLOAT32_MAX, cosine_gain
from gbdt.options.catboost_options import (
    SCORE_FUNCTION_COSINE,
    SCORE_FUNCTION_NEWTON_COSINE,
)


@always_inline
def child_hessian_below(mass: Float32, threshold: Float32) -> Bool:
    """Compare nonnegative score-plane masses without subnormal FTZ.

    Sign clearing canonicalizes both signed zeros. The caller must clamp
    masses nonnegative and validate the enabled threshold before this call.
    """
    return (bitcast[DType.uint32](mass) & UInt32(0x7FFFFFFF)) < (bitcast[DType.uint32](threshold) & UInt32(0x7FFFFFFF))


@always_inline
def add_leaf_score[
    score_function: Int,
    normalize: Bool,
    pin_mul_add: Bool = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL),
](
    sum: Float32,
    weight: Float32,
    lambda_l2: Float32,
    mut score: Float32,
    mut denum_sqr: Float32,
):
    """`calcer.AddLeaf(sum, weight)` -- one score calcer's accumulation."""
    comptime cosine = (
        score_function == SCORE_FUNCTION_COSINE
        or score_function == SCORE_FUNCTION_NEWTON_COSINE
    )

    comptime if cosine:
        var lam = lambda_l2
        comptime if normalize:
            lam = ftz(lambda_l2 * weight)
        var mu = Float32(0.0)
        if weight > Float32(0.0):
            mu = sum / (weight + lam)

        comptime if pin_mul_add:
            mu = ftz(mu)
            # the two pinned mul-adds, written once for this calcer and the
            # constrained one (same statements, inlined)
            add_leaf_score_at_value[score_function](
                sum, weight, lambda_l2, mu, score, denum_sqr
            )
        else:
            score += sum * mu
            denum_sqr += weight * mu * mu
    else:
        if weight > Float32(1e-20):
            comptime if pin_mul_add:
                var num = ftz(sum * sum)
                score = ftz(score + ftz(num / (weight + lambda_l2)))
            else:
                score += (sum * sum) / (weight + lambda_l2)


@always_inline
def leafwise_finish_gain[
    score_function: Int
](
    score: Float32,
    denum_sqr: Float32,
    score_b: Float32,
    denum_sqr_b: Float32,
    to_zero_part_split: Bool,
    score_std_dev: Float32,
    global_seed: UInt64,
    feature_id: Int,
    feature_weight: Float32,
) -> Float32:
    """The tail of one leafwise candidate (`compute_scores.cu:406-472`):
    the Cosine normalization of the split and the parent scores, the noise
    draw per FEATURE (`advance_seed_k(seed + feature, 4)`, one normal, the
    pinned mul-add on both), the zero-part rule and the gain times the
    feature weight. The L2 calcers have no normalization and no noise."""
    comptime cosine = (
        score_function == SCORE_FUNCTION_COSINE
        or score_function == SCORE_FUNCTION_NEWTON_COSINE
    )
    var final_score = score
    var score_before = score_b
    comptime if cosine:
        final_score = cosine_gain(score, denum_sqr)
        score_before = cosine_gain(score_b, denum_sqr_b)

        if score_std_dev != Float32(0.0):
            var seed = advance_seed_k(global_seed + UInt64(feature_id), 4)
            var draw = next_normal_f(seed)
            var neg_draw = -draw[0]
            final_score = ftz(
                identical_mul_add(neg_draw, score_std_dev, final_score)
            )
            score_before = ftz(
                identical_mul_add(neg_draw, score_std_dev, score_before)
            )

    if to_zero_part_split:
        final_score = -FLOAT32_MAX
        score_before = -FLOAT32_MAX

    var gain = Float32(0.0)
    if not to_zero_part_split:
        gain = ftz(final_score - score_before)
    return ftz(gain * feature_weight)


# ===========================================================================
# THE CONSTRAINED CALCER (lane gbdt-constraints-2, 2026-11-29)
# ===========================================================================
# monotone_constraints, the L1 leaf penalty (reg_alpha / lambda_l1) and
# max_delta_step, written once for the device's constrained score kernels
# (`kernel/compute_scores.mojo`: `_leafwise_scan_part_constrained`, the
# prospect kernel) and the CPU non-symmetric driver
# (`gbdt/host/gbdt_oracle_depthwise.mojo::_leafwise_gain_constrained`).
# Single-output fits only (stat count 2). A fit that sets none of them never
# instantiates any of these: its score kernels call `add_leaf_score` above.
#
# The reference is XGBoost's `TreeEvaluator` (`CalcWeight`: the L1 soft
# threshold, the max_delta_step clamp, then the clamp to the node's bounds;
# `CalcGainGivenWeight`; `CalcSplitGain`: a split whose child values break
# the feature's sign is not a candidate; `AddSplit`: the children's bounds
# meet at the mid-point of the two child values). Our sums are descent
# directions (value = sum / (weight + l2)), so no sign flips.
#
# THREE RULES SETTLED BY LANE gbdt-constraints-3 (2026-11-29), from the
# references' published definitions (recalled, no source on this disk: each
# is listed under DOUBTS in that lane's RESULT with what to check):
#
# 1. WHICH SUM IS THRESHOLDED IN THE GAIN. The gain of a leaf held at value
#    `v` is `2 * T(S, alpha) * v - (W + l2) * v^2`, the soft-thresholded sum.
#    That is LightGBM's `GetLeafGainGivenOutput` (`sg_l1 =
#    ThresholdL1(sum_gradients, l1)`, `-(2 * sg_l1 * output + (sum_hessians +
#    l2) * output^2)`), and it is the L1-penalized objective exactly whenever
#    `v` keeps the sign of `S` (then `2 * S * v - 2 * alpha * |v| = 2 * T * v`);
#    at the unclamped optimum it is `T^2 / (W + l2)`, both libraries'
#    unconstrained gain. XGBoost's constrained `CalcGainGivenWeight` takes
#    the RAW sum there (`-(2 * G * w + (H + lambda) * w^2)`), which at
#    alpha > 0 does not reduce to XGBoost's own unconstrained gain
#    (`ThresholdL1(G)^2 / (H + lambda)`); that form is not taken.
#
# 2. THE MONOTONE PENALTY. LightGBM's `ComputeMonotoneSplitGainPenalty`
#    (`monotone_constraints.hpp`), `kEpsilon = 1e-15`, depth 0 at the root:
#    `penalty >= depth + 1` gives `kEpsilon`; `penalty <= 1` gives
#    `1 - penalty / 2^depth + kEpsilon`; otherwise
#    `1 - 2^(penalty - 1 - depth) + kEpsilon`. LightGBM multiplies the gain
#    of a split on a constrained feature by it; its candidate gains are
#    positive by construction (gain above `min_gain_shift`), so the factor is
#    applied here to positive gains only (a factor below 1 on a negative
#    gain would raise it).
#
# 3. THE UNITS OF THE BOUNDS. A bound is a mid-point of two score-plane
#    values `T(sum) / (weight + l2)`. XGBoost's bounds are in leaf-weight
#    units because its score plane IS the Newton step. Here the two agree
#    only when the score plane's weight is the Hessian sum (NewtonL2 /
#    NewtonCosine) and the leaf estimate is the Newton step. Monotonicity
#    holds in any units (the final leaf values are clamped to ordered
#    bounds), but with a first-order score function the mid-points sit on
#    the gradient-step scale and would clamp Newton leaves far too tightly.
#    So the fit REFUSES monotone_constraints unless the score function is
#    NewtonL2 or NewtonCosine and the leaf estimation method is Newton
#    (`doc_parallel_boosting.fit_with_test`,
#    `gbdt/options/split_constraints_admission.mojo`).


@always_inline
def soft_threshold_l1(sum: Float32, alpha: Float32) -> Float32:
    """`ThresholdL1`: `sign(sum) * max(|sum| - alpha, 0)`. `alpha` is
    nonnegative; at 0 this returns `sum` (a subnormal flushed)."""
    if sum > alpha:
        return ftz(sum - alpha)
    if sum < -alpha:
        return ftz(sum + alpha)
    return Float32(0.0)


@always_inline
def constrained_leaf_value[
    score_function: Int, normalize: Bool
](
    sum_l1: Float32,
    weight: Float32,
    lambda_l2: Float32,
    max_delta_step: Float32,
    lower: Float32,
    upper: Float32,
) -> Float32:
    """The value a leaf of (`sum_l1`, `weight`) takes under its bounds:
    `sum_l1 / (weight + l2)` with the calcer's own empty-leaf rule (0 for a
    Cosine weight of 0, for an L2 weight at or under 1e-20), clamped to
    `[-max_delta_step, max_delta_step]` when `max_delta_step > 0`, then to
    `[lower, upper]`. `sum_l1` is already soft-thresholded. With no bound,
    no step limit and a Cosine calcer this is `add_leaf_score`'s pinned
    `mu`, bit for bit."""
    comptime cosine = (
        score_function == SCORE_FUNCTION_COSINE
        or score_function == SCORE_FUNCTION_NEWTON_COSINE
    )
    var value = Float32(0.0)
    comptime if cosine:
        var lam = lambda_l2
        comptime if normalize:
            lam = ftz(lambda_l2 * weight)
        if weight > Float32(0.0):
            value = ftz(sum_l1 / (weight + lam))
    else:
        if weight > Float32(1e-20):
            value = ftz(sum_l1 / (weight + lambda_l2))
    return clamp_leaf_value(value, max_delta_step, lower, upper)


@always_inline
def clamp_leaf_value(
    value: Float32, max_delta_step: Float32, lower: Float32, upper: Float32
) -> Float32:
    """A leaf value under its limits: `[-max_delta_step, max_delta_step]`
    when `max_delta_step > 0`, then `[lower, upper]` (the bounds win over
    the step limit, as XGBoost's `TreeEvaluator::CalcWeight` clamps to the
    node's bounds last). A NaN passes through. ONE body for the searcher's
    candidate values (`constrained_leaf_value`), the leaf walker's point on
    the device (`leaves_estimation/constrained_walk.mojo`) and on the host
    (`gbdt/host/gbdt_oracle_constrained.mojo`)."""
    var clamped = value
    if max_delta_step > Float32(0.0):
        if clamped > max_delta_step:
            clamped = max_delta_step
        elif clamped < -max_delta_step:
            clamped = -max_delta_step
    if clamped < lower:
        clamped = lower
    if clamped > upper:
        clamped = upper
    return clamped


@always_inline
def add_leaf_score_at_value[
    score_function: Int
](
    sum: Float32,
    weight: Float32,
    lambda_l2: Float32,
    value: Float32,
    mut score: Float32,
    mut denum_sqr: Float32,
):
    """`calcer.AddLeaf` for a leaf whose value is GIVEN (pinned arm).

    Cosine / NewtonCosine: the two pinned mul-adds of `add_leaf_score`
    (which calls this with its own `mu`). L2 / NewtonL2:
    `2 * sum * value - (weight + l2) * value^2`, XGBoost's
    `CalcGainGivenWeight`; at `value = sum / (weight + l2)` it is
    `add_leaf_score`'s `sum^2 / (weight + l2)` up to rounding, and only the
    constrained kernels use this arm."""
    comptime cosine = (
        score_function == SCORE_FUNCTION_COSINE
        or score_function == SCORE_FUNCTION_NEWTON_COSINE
    )
    comptime if cosine:
        score = ftz(identical_mul_add(sum, value, score))
        denum_sqr = ftz(
            identical_mul_add(ftz(weight * value), value, denum_sqr)
        )
    else:
        if weight > Float32(1e-20):
            var linear = ftz(sum * value)
            linear = ftz(linear + linear)
            var curve = ftz(ftz(weight + lambda_l2) * value)
            score = ftz(
                score + ftz(identical_mul_add(-curve, value, linear))
            )


@always_inline
def monotone_split_admissible(
    sign: Int32, value_left: Float32, value_right: Float32
) -> Bool:
    """Whether a split on a feature of constraint `sign` (+1 increasing, -1
    decreasing, 0 none) keeps its order. Left is the low side of the
    border."""
    if sign > Int32(0):
        return value_left <= value_right
    if sign < Int32(0):
        return value_left >= value_right
    return True


@always_inline
def monotone_child_bounds(
    sign: Int32,
    value_left: Float32,
    value_right: Float32,
    lower: Float32,
    upper: Float32,
    mut left_lower: Float32,
    mut left_upper: Float32,
    mut right_lower: Float32,
    mut right_upper: Float32,
):
    """The children's value bounds after a split of a node bounded by
    `[lower, upper]`: inherited, and on a constrained feature cut at the
    mid-point of the two child values (increasing: left at most the
    mid-point, right at least it; decreasing: the reverse)."""
    left_lower = lower
    left_upper = upper
    right_lower = lower
    right_upper = upper
    if sign != Int32(0):
        var mid = ftz(ftz(value_left + value_right) * Float32(0.5))
        if sign > Int32(0):
            left_upper = mid
            right_lower = mid
        else:
            left_lower = mid
            right_upper = mid


def monotone_gain_factor(penalty: Float32, depth: Int) -> Float32:
    """LightGBM's `ComputeMonotoneSplitGainPenalty` for a leaf at `depth`
    (root 0): the factor a positive gain on a monotone feature is
    multiplied by. `penalty >= depth + 1` forbids such splits (1e-15);
    `penalty <= 1` gives `1 - penalty / 2^depth`; otherwise
    `1 - 2^(penalty - 1 - depth)`. 1.0 when `penalty` is 0.

    Host arithmetic in Float64 with a fixed operation order and no library
    call (exact halvings; a 24-term series for the fractional power), so
    every host derives the same Float32."""
    if not (penalty > Float32(0.0)):
        return Float32(1.0)
    var p = Float64(penalty)
    if p >= Float64(depth) + Float64(1.0):
        return Float32(1e-15)
    if p <= Float64(1.0):
        var scale = Float64(1.0)
        for _ in range(depth):  # driver-loop: over tree depth (exact halvings)
            scale = scale * Float64(0.5)
        var cut = p * scale
        return Float32(Float64(1.0) - cut + Float64(1e-15))
    var e = p - Float64(1.0)
    var whole = Int(e)
    var y = (e - Float64(whole)) * Float64(0.6931471805599453)
    var term = Float64(1.0)
    var series = Float64(1.0)
    for k in range(1, 25):  # driver-loop: fixed 24 series terms
        var scaled = term * y
        term = scaled / Float64(k)
        series = series + term
    for _ in range(depth - whole):  # driver-loop: over tree depth (exact halvings)
        series = series * Float64(0.5)
    return Float32(Float64(1.0) - series + Float64(1e-15))
