# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
from core.soft_f64 import (
    SF64_ZERO,
    sf64_add,
    sf64_div,
    sf64_fma,
    sf64_from_f32,
    sf64_gt,
    sf64_lt,
    sf64_neg,
    sf64_sub,
    sf64_to_f32,
)
from gbdt.gpu_util.kernel.random_gen import advance_seed_k, next_normal_f
from gbdt.methods.score_calcer_body import FLOAT32_MAX, cosine_gain
from gbdt.options.catboost_options import (
    SCORE_FUNCTION_COSINE,
    SCORE_FUNCTION_L2,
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
    score_function: Int,
    # (lane w1089h) CatBoost's model_size_reg on a leafwise tree: the weight
    # multiplies the split's score before the leaf's is taken off it
    # (`gbdt/methods/model_size_reg.mojo`, THE LEAFWISE TREES). The `False`
    # one is the tail every other fit runs
    weigh_raw: Bool = False,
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
    comptime if weigh_raw:
        final_score = ftz(final_score * feature_weight)
    comptime if cosine:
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
    comptime if weigh_raw:
        return gain
    else:
        return ftz(gain * feature_weight)


# ===========================================================================
# THE CONSTRAINED CALCER (lane gbdt-constraints-2, 2026-11-29; corrected to
# the references' source by lane gbdt-constraints-5, 2026-11-29)
# ===========================================================================
# monotone_constraints, the L1 leaf penalty (reg_alpha / lambda_l1) and
# max_delta_step, written once for the device's constrained score kernels
# (`kernel/compute_scores.mojo`: `_leafwise_scan_part_constrained`, the
# prospect kernel) and the CPU non-symmetric driver
# (`gbdt/host/gbdt_oracle_depthwise.mojo::_leafwise_gain_constrained`).
# Single-output fits only (stat count 2). A fit that sets none of them never
# instantiates any of these: its score kernels call `add_leaf_score` above.
#
# Our sums are descent directions: S = -G (XGBoost's gradient sum G), W = H,
# so a leaf's value is `T(S, alpha) / (W + l2)` with no sign flip.
#
# THE RULES, each with the reference lines it follows (quoted in
# `gbdt-refcheck-1-FINDINGS.md`, fetched 2026-11-29: XGBoost v3.4.2 and
# master, LightGBM master). They replace what lanes 2 and 3 recalled.
#
# 1. THE LEAF WEIGHT, in XGBoost's order. `tree::CalcWeight`
#    (`src/tree/param.h` 233-262 at v3.4.2): `dw = -ThresholdL1(sum_grad,
#    reg_alpha) / (sum_hess + reg_lambda)`, then `if (max_delta_step != 0 &&
#    fabs(dw) > max_delta_step) dw = copysign(max_delta_step, dw)`; then the
#    evaluator clamps to the node's bounds (`split_evaluator.h` 255-258:
#    "boxed by max_delta_step", `ApplyBounds`). LightGBM's
#    `CalculateSplittedLeafOutput` (`feature_histogram.hpp` 713-832) has the
#    same order with path smoothing between the two clamps, which is not
#    built here. `constrained_leaf_value` and `clamp_leaf_value` below.
#
# 2. THE GAIN AT A WEIGHT, XGBoost v3.4's `CalcGainGivenWeight` (`param.h`):
#    `-(2 * sum_grad * w + (sum_hess + reg_lambda) * w^2 + 2 * reg_alpha *
#    |w|)` with the RAW gradient sum. In our signs:
#    `2 * S * v - (W + l2) * v^2 - 2 * alpha * |v|`, which is minus twice the
#    penalized objective `G w + (H + lambda) w^2 / 2 + alpha |w|` at `v`: the
#    exact objective reduction, whatever a clamp did to `v`
#    (`split_gain.h` on master: "max_delta_step and monotone constraints
#    clamp the weight, after which the gain is evaluated at the clamped
#    weight"). Lanes 2 and 3 used the thresholded sum (LightGBM's
#    `GetLeafGainGivenOutput`, `-(2 * sg_l1 * output + (H + l2) * output^2)`).
#    The two agree when `v` keeps the sign of `S` and `|S| > alpha`, so at
#    every unclamped optimum; they differ when a bound moves `v` across zero
#    or off zero while `|S| <= alpha`. XGBoost's form is used everywhere
#    (`add_leaf_gain_at_weight`).
#
# 3. A SPLIT THAT BREAKS THE FEATURE'S DIRECTION IS FORBIDDEN. XGBoost's
#    `CalcSplitGain` (`split_evaluator.h` 187-210): `constraint > 0` returns
#    `wleft <= wright ? gain : kNegInf`, `constraint < 0` the reverse. The
#    candidate is skipped here (LightGBM returns gain 0 instead; not taken).
#    The children's bounds, `AddSplit` (`split_evaluator.h` 372-389): both
#    children copy the parent's bounds, then `mid = (left_weight +
#    right_weight) / 2` of the weights BEFORE the learning rate replaces one
#    bound on each side (`c > 0`: `upper[left] = mid; lower[right] = mid`;
#    `c < 0`: `lower[left] = mid; upper[right] = mid`). Both child weights are
#    computed under the PARENT's bounds, so the mid-point lies inside them.
#
# 4. THE MONOTONE PENALTY, LightGBM's `ComputeMonotoneSplitGainPenalty`
#    (`monotone_constraints.hpp` 358-366), `kEpsilon = 1e-15f` (`meta.h` 55),
#    depth 0 at the root (`tree.cpp` 46): `penalization >= depth + 1` gives
#    `kEpsilon`; `penalization <= 1` gives `1 - penalization / 2^depth +
#    kEpsilon`; otherwise `1 - 2^(penalization - 1 - depth) + kEpsilon`.
#    `serial_tree_learner.cpp` 1001-1004 multiplies the gain of a split on a
#    constrained feature by it (`new_split.gain *= penalty`). LightGBM's
#    recorded gains are above its `min_gain_shift`, so positive; ours may be
#    negative, and a factor below 1 would RAISE a negative gain, so the
#    factor multiplies positive gains only. A "forbidden" level scales by
#    1e-15, it does not ban: such a split can still win when no other
#    candidate has positive gain, as in LightGBM.
#
# 5. THE UNITS OF THE BOUNDS. A bound is a mid-point of two score-plane
#    values `T(sum) / (weight + l2)`. XGBoost's bounds are leaf weights
#    because its score plane IS the Newton step. Here the two agree only
#    when the score plane's weight is the Hessian sum (NewtonL2 /
#    NewtonCosine) and the leaf estimate is the Newton step, so a monotone
#    fit runs with a Newton score function and Newton leaves: unset, both
#    resolve to those; an explicit other value is refused by name
#    (`gbdt/options/split_constraints_admission.mojo`).
#
# 6. WHICH SIDE IS LOW. XGBoost applies a feature's constraint to its
#    categorical splits too (`hist/evaluate_splits.h` 246, 254, 457 call
#    `CalcSplitGain` with the feature's sign; the matching category goes
#    right). Here a histogram cell holds the LEFT (low, `<=` border) side of
#    an ordered column and the RIGHT side (the rows EQUAL to the category) of
#    a one-hot column (`kernel/split_points.mojo`: `goes_right` is
#    `feature_val == value` for one-hot, `>` otherwise), and the left child
#    keeps the parent's id in both. So the sign word of a one-hot column is
#    twice its sign (`monotone_sign_word`), and the order test reads the
#    cell's value as the high side for such a word. An increasing one-hot
#    column therefore means: the rows of the split-off category never score
#    below the rest (XGBoost's `wleft <= wright`).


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
    when `max_delta_step > 0` (0 or below is no limit), then `[lower,
    upper]` (the bounds win over the step limit: XGBoost's
    `TreeEvaluator::CalcWeight` is "boxed by max_delta_step" and applies the
    node's bounds last, rule 1 above). The value is the weight BEFORE the
    learning rate. A NaN passes through. ONE body for the searcher's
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
def walk_l1_direction(g: UInt64, h: UInt64, c: UInt64, alpha: UInt64) -> Float32:
    """The proximal Newton direction at point `c` (double bits throughout):
    `T(h * c + g, alpha) / (h + 1e-20f) - c`, with one fused multiply-add,
    then the threshold, the divide and the subtraction, each rounded once
    (core/soft_f64.mojo: the same words on every vendor and the host).
    ONE body (lane audit-devices, 2026-11-29; was written twice, here in
    soft float64 and on the host in hardware doubles): the leaf walker's
    `walker_l1_direction_kernel` on the device
    (`leaves_estimation/constrained_walk.mojo`) and `_l1_direction` on the
    host (`gbdt/host/gbdt_oracle_constrained.mojo`)."""
    var z = sf64_fma(h, c, g)
    var thresholded = SF64_ZERO
    if sf64_gt(z, alpha):
        thresholded = sf64_sub(z, alpha)
    elif sf64_lt(z, sf64_neg(alpha)):
        thresholded = sf64_add(z, alpha)
    var eps = sf64_from_f32(Float32(1e-20))
    return sf64_to_f32(
        sf64_sub(sf64_div(thresholded, sf64_add(h, eps)), c)
    )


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
    `2 * sum * value - (weight + l2) * value^2`; at `value = sum / (weight +
    l2)` it is `add_leaf_score`'s `sum^2 / (weight + l2)` up to rounding,
    and only the constrained calcer (`add_leaf_gain_at_weight`, which adds
    the L1 term) uses this arm."""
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
def add_leaf_gain_at_weight[
    score_function: Int
](
    sum: Float32,
    weight: Float32,
    lambda_l2: Float32,
    reg_alpha: Float32,
    value: Float32,
    mut score: Float32,
    mut denum_sqr: Float32,
):
    """One leaf's term of the constrained score, at the leaf's (clamped)
    value: XGBoost v3.4's `CalcGainGivenWeight` (rule 2 above).

    `sum` is the RAW sum (not soft-thresholded). L2 / NewtonL2:
    `2 * sum * value - (weight + l2) * value^2 - 2 * reg_alpha * |value|`,
    the exact reduction of the L1- and L2-penalized objective at `value`,
    wherever the step limit or a monotone bound put it. Cosine /
    NewtonCosine: the calcer's numerator is `sum * value`, half that scale,
    so the L1 term is `reg_alpha * |value|`; the denominator is unchanged.
    With `reg_alpha` 0 the subtraction is of +0 and the result is
    `add_leaf_score_at_value`'s, bit for bit. ONE body for the device's
    constrained scan and the CPU column's."""
    comptime cosine = (
        score_function == SCORE_FUNCTION_COSINE
        or score_function == SCORE_FUNCTION_NEWTON_COSINE
    )
    add_leaf_score_at_value[score_function](
        sum, weight, lambda_l2, value, score, denum_sqr
    )
    var magnitude = value
    if magnitude < Float32(0.0):
        magnitude = -magnitude
    var l1_term = ftz(reg_alpha * magnitude)
    comptime if cosine:
        score = ftz(score - l1_term)
    else:
        if weight > Float32(1e-20):
            score = ftz(score - ftz(l1_term + l1_term))


@always_inline
def monotone_sign_word(sign: Int32, one_hot: Bool) -> Int32:
    """The word the score kernels read for a column's monotone constraint:
    the sign (+1 increasing, -1 decreasing, 0 free) for an ordered column,
    twice the sign for a one-hot column, whose histogram cell is the HIGH
    side of its split (rule 6 above). Filled once per fit by both columns."""
    if one_hot:
        return sign + sign
    return sign


@always_inline
def monotone_split_admissible(
    word: Int32, value_cell: Float32, value_rest: Float32
) -> Bool:
    """Whether a split on a column of sign word `word`
    (`monotone_sign_word`) keeps its direction: XGBoost's `CalcSplitGain`
    test `wleft <= wright` for an increasing feature, `wleft >= wright` for
    a decreasing one (a split that fails it is forbidden, rule 3 above).
    `value_cell` is the value of the histogram cell's rows and `value_rest`
    the other child's: the cell is the low (left) side of an ordered column
    and the high (right) side of a one-hot column."""
    var low = value_cell
    var high = value_rest
    if word > Int32(1) or word < Int32(-1):
        low = value_rest
        high = value_cell
    if word > Int32(0):
        return low <= high
    if word < Int32(0):
        return low >= high
    return True


# ===========================================================================
# THE CONSTRAINED CANDIDATE, written once (lane devices-gaps-b, 2026-11-29):
# the device's `_leafwise_scan_part_constrained` and the CPU column's
# `_leafwise_gain_constrained` held two copies of this composition. Three
# bodies so each caller keeps its order of loads and its hoisting: the
# parent's score (once per leaf on the device, once per (leaf, block) task on
# the host), the child masses with the child-Hessian rejection (before the
# sum plane is read), then the candidate's gain.
# ===========================================================================


@always_inline
def constrained_parent_score[score_function: Int, normalize: Bool](
    part_stat: Float32,
    part_weight: Float32,
    lambda_l2: Float32,
    reg_alpha: Float32,
    max_delta_step: Float32,
    lower: Float32,
    upper: Float32,
    mut score_b: Float32,
    mut denum_sqr_b: Float32,
):
    """The parent leaf's own term under its bounds: its constrained value
    (rule 1) and the calcer at that value from the raw sums (rule 4),
    written into `score_b` / `denum_sqr_b` from their zero state."""
    var value_part = constrained_leaf_value[score_function, normalize](
        soft_threshold_l1(part_stat, reg_alpha), part_weight, lambda_l2,
        max_delta_step, lower, upper,
    )
    score_b = Float32(0.0)
    denum_sqr_b = Float32(1e-10)
    add_leaf_gain_at_weight[score_function](
        part_stat, part_weight, lambda_l2, reg_alpha, value_part,
        score_b, denum_sqr_b,
    )


@always_inline
def constrained_child_masses(
    weight_left_cell: Float32,
    part_weight: Float32,
    min_child_hessian: Float32,
    mut weight_left: Float32,
    mut weight_right: Float32,
) -> Bool:
    """The two children's masses (the cell clamped nonnegative, the rest of
    the parent) and the child-Hessian rejection: True when the candidate is
    rejected (`min_child_hessian >= 0` and either child below it)."""
    weight_left = max(weight_left_cell, Float32(0.0))
    weight_right = ftz(max(part_weight - weight_left, Float32(0.0)))
    return min_child_hessian >= Float32(0.0) and (
        child_hessian_below(weight_left, min_child_hessian)
        or child_hessian_below(weight_right, min_child_hessian)
    )


@always_inline
def constrained_candidate_gain[score_function: Int, normalize: Bool](
    weight_left: Float32,
    weight_right: Float32,
    sum_left: Float32,
    part_stat: Float32,
    score_b: Float32,
    denum_sqr_b: Float32,
    lambda_l2: Float32,
    reg_alpha: Float32,
    max_delta_step: Float32,
    lower: Float32,
    upper: Float32,
    sign: Int32,
    mono_factor: Float32,
    score_std_dev: Float32,
    global_seed: UInt64,
    feature_id: Int,
    feature_weight: Float32,
    mut rejected: Bool,
) -> Float32:
    """One candidate past its allowed-set test and `constrained_child_masses`:
    the two child values under the leaf's bounds (rule 1), the monotone order
    (rule 3; `rejected` when it breaks), the calcer at those values (rule 4),
    the shared tail (`leafwise_finish_gain`), the leaf's gain factor on a
    constrained feature when the gain is positive (rule 6). (The statements
    are `constrained_candidate_gain_sided`'s, each side under the one pair.)"""
    return constrained_candidate_gain_sided[score_function, normalize](
        weight_left, weight_right, sum_left, part_stat, score_b, denum_sqr_b,
        lambda_l2, reg_alpha, max_delta_step, lower, upper, lower, upper,
        sign, mono_factor, score_std_dev, global_seed, feature_id,
        feature_weight, rejected,
    )


@always_inline
def constrained_candidate_gain_sided[score_function: Int, normalize: Bool](
    weight_left: Float32,
    weight_right: Float32,
    sum_left: Float32,
    part_stat: Float32,
    score_b: Float32,
    denum_sqr_b: Float32,
    lambda_l2: Float32,
    reg_alpha: Float32,
    max_delta_step: Float32,
    left_lower: Float32,
    left_upper: Float32,
    right_lower: Float32,
    right_upper: Float32,
    sign: Int32,
    mono_factor: Float32,
    score_std_dev: Float32,
    global_seed: UInt64,
    feature_id: Int,
    feature_weight: Float32,
    mut rejected: Bool,
) -> Float32:
    """`constrained_candidate_gain` with each side under its own bounds
    (lane w1074): the one body of the candidate. 'basic' and 'intermediate'
    hold both sides to the leaf's one pair; 'advanced' holds each side to the
    bounds of the leaves next to it at this threshold (the section "LIGHTGBM'S
    INTERMEDIATE AND ADVANCED METHODS" below)."""
    rejected = False
    var to_zero_part_split = (
        weight_left < Float32(1e-20) or weight_right < Float32(1e-20)
    )
    var sum_right = ftz(part_stat - sum_left)
    var value_left = constrained_leaf_value[score_function, normalize](
        soft_threshold_l1(sum_left, reg_alpha), weight_left, lambda_l2,
        max_delta_step, left_lower, left_upper,
    )
    var value_right = constrained_leaf_value[score_function, normalize](
        soft_threshold_l1(sum_right, reg_alpha), weight_right, lambda_l2,
        max_delta_step, right_lower, right_upper,
    )
    if not monotone_split_admissible(sign, value_left, value_right):
        rejected = True
        return Float32(0.0)
    var score = Float32(0.0)
    var denum_sqr = Float32(1e-10)
    add_leaf_gain_at_weight[score_function](
        sum_left, weight_left, lambda_l2, reg_alpha, value_left,
        score, denum_sqr,
    )
    add_leaf_gain_at_weight[score_function](
        sum_right, weight_right, lambda_l2, reg_alpha, value_right,
        score, denum_sqr,
    )
    var gain = leafwise_finish_gain[score_function](
        score, denum_sqr, score_b, denum_sqr_b, to_zero_part_split,
        score_std_dev, global_seed, feature_id, feature_weight,
    )
    if sign != Int32(0) and gain > Float32(0.0):
        gain = ftz(gain * mono_factor)
    return gain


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
    `[lower, upper]`, XGBoost's `AddSplit` (rule 3 above): both children
    copy the parent's bounds, and on a constrained column the mid-point of
    the two child values (before the learning rate) replaces one bound on
    each side (increasing: left at most the mid-point, right at least it;
    decreasing: the reverse). `sign` is the column's sign word; only its
    sign is read, and the mid-point is symmetric in the two values, so the
    caller passes them in either order: the LEFT child (the one that keeps
    the parent's id) is the low side of an ordered and of a one-hot split
    alike (rule 6 above)."""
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


# ===========================================================================
# SCIKIT-LEARN'S BOUNDED CALCER (audit w1056a, 2026-12-28): the search of a
# HistGradientBoosting fit under constraints (`TSplitConstraints.rows_rule`),
# written once for the device (`kernel/bounded_scores.mojo`) and the host
# (`gbdt/host/gbdt_oracle_depthwise.mojo::_score_leaves_constrained`). The
# rule, from scikit-learn 1.9.1's sklearn/ensemble/_hist_gradient_boosting
# (splitting.pyx, grower.py), read for behaviour:
#
# - a side's value is -G / (H + l2) held to the node's bounds
#   (`compute_node_value`): `constrained_leaf_value` of the negated gradient's
#   sum S over the Hessian plane, the same quotient;
# - a split on a constrained feature whose two values are in the wrong order
#   is not considered (`_split_gain`), which `monotone_split_admissible` tests;
# - the gain is S_l v_l + S_r v_r - S_p v_p (`_loss_from_value` is G times the
#   value, linear where XGBoost's is the quadratic `add_leaf_gain_at_weight`:
#   the two agree at an unbounded value and differ at a bounded one), S_p v_p
#   being 0 at a tree's root, whose value the grower sets to 0; it must be
#   above 0 (`min_split_gain` 0, `gbdt_schema.mojo::_sk_learner`);
# - each side holds at least min_samples_leaf ROWS, whatever their weights, and
#   a summed Hessian of at least 1e-3 (the grower's `min_hessian_to_split`);
# - below a split on a constrained feature the two sides are bounded by the
#   mid-point of their values: `monotone_child_bounds`, the same rule.
#
# THE ROWS are a third stat plane. Every row carries `unit` = Q / scale, both
# powers of two, scale the tree's fixed-point multiplier and Q
# `rows_plane_quantum`, so a cell holds count * Q grid units exactly and the
# count of a side is `cell * scale / Q`. The bound is half a row below the
# least count (`rows_plane_bound`): an integer test in float32 words.
# ===========================================================================

#: `TreeGrower(min_hessian_to_split=1e-3)`, which HistGradientBoosting leaves
comptime BOUNDED_MIN_HESSIAN = Float32(1e-3)


def rows_plane_quantum(n_rows: Int) -> Float32:
    """Q: the fixed-point grid units one row adds to the rows' plane, the
    largest power of two with `n_rows * Q < 2^28` (the least total
    `checks/fixed_point.mojo::choose_scale` allows a plane), at least 1. Host
    arithmetic, once per tree."""
    var q = 1
    while 2 * q * max(n_rows, 1) < (1 << 28):  # small-loop(at most 28 doublings)
        q = 2 * q
    return Float32(q)


def rows_plane_bound(min_child_rows: Float32, quantum: Float32) -> Float32:
    """What a side's rows plane times the scale must reach: half a row below
    the least count of a child (1 when the fit asks for none). Once per tree."""
    var least = max(min_child_rows, Float32(1.0))
    return (least - Float32(0.5)) * quantum


@always_inline
def bounded_child_masses(
    weight_left_cell: Float32,
    part_weight: Float32,
    rows_left_cell: Float32,
    part_rows: Float32,
    rows_scale: Float32,
    rows_bound: Float32,
    mut weight_left: Float32,
    mut weight_right: Float32,
) -> Bool:
    """The two sides' Hessian masses (`constrained_child_masses`' clamps) and
    the rejection: True when either side holds too few rows or too little
    Hessian."""
    weight_left = max(weight_left_cell, Float32(0.0))
    weight_right = ftz(max(part_weight - weight_left, Float32(0.0)))
    var rows_right_cell = ftz(part_rows - rows_left_cell)
    return (
        ftz(rows_left_cell * rows_scale) < rows_bound
        or ftz(rows_right_cell * rows_scale) < rows_bound
        or weight_left < BOUNDED_MIN_HESSIAN
        or weight_right < BOUNDED_MIN_HESSIAN
    )


@always_inline
def bounded_parent_score(
    part_stat: Float32,
    part_weight: Float32,
    lambda_l2: Float32,
    lower: Float32,
    upper: Float32,
    is_root: Bool,
) -> Float32:
    """The node's own term `S v`: 0 at the root."""
    if is_root:
        return Float32(0.0)
    var value = constrained_leaf_value[SCORE_FUNCTION_L2, False](
        part_stat, part_weight, lambda_l2, Float32(0.0), lower, upper
    )
    return ftz(part_stat * value)


@always_inline
def bounded_candidate_gain(
    weight_left: Float32,
    weight_right: Float32,
    sum_left: Float32,
    part_stat: Float32,
    parent_score: Float32,
    lambda_l2: Float32,
    lower: Float32,
    upper: Float32,
    sign: Int32,
    mut rejected: Bool,
) -> Float32:
    """One candidate past `bounded_child_masses`: `rejected` when the two
    values break the column's order, else the gain (the section note)."""
    rejected = False
    var sum_right = ftz(part_stat - sum_left)
    var value_left = constrained_leaf_value[SCORE_FUNCTION_L2, False](
        sum_left, weight_left, lambda_l2, Float32(0.0), lower, upper
    )
    var value_right = constrained_leaf_value[SCORE_FUNCTION_L2, False](
        sum_right, weight_right, lambda_l2, Float32(0.0), lower, upper
    )
    if not monotone_split_admissible(sign, value_left, value_right):
        rejected = True
        return Float32(0.0)
    var score = ftz(
        identical_mul_add(sum_right, value_right, ftz(sum_left * value_left))
    )
    return ftz(score - parent_score)


def monotone_gain_factor(penalty: Float32, depth: Int) -> Float32:
    """LightGBM's `ComputeMonotoneSplitGainPenalty` for a leaf at `depth`
    (root 0; rule 4 above): the factor a positive gain on a monotone
    feature is multiplied by. `penalty >= depth + 1` forbids such splits
    (the factor is kEpsilon, 1e-15); `penalty <= 1` gives
    `1 - penalty / 2^depth`; otherwise `1 - 2^(penalty - 1 - depth)`. 1.0
    when `penalty` is 0.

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


# ===========================================================================
# LIGHTGBM'S INTERMEDIATE AND ADVANCED METHODS (lane w1074, 2026-12-28):
# `monotone_constraints_method`, written once for the device
# (`kernel/monotone_refresh.mojo`) and the host
# (`gbdt/host/gbdt_oracle_depthwise.mojo`). The rule is LightGBM's, read for
# behaviour from its MIT-licensed source at v4.6.0 (audit w1074a;
# PROVENANCE.md): `src/treelearner/monotone_constraints.hpp` (cited below as
# MC), `feature_histogram.hpp` (FH) and `serial_tree_learner.cpp` (STL).
#
# 'basic' (rule 3 above; `BasicLeafConstraints::Update`, MC :487) bounds a
# split's two sides by the mid-point of their values and touches no other
# leaf. It over-constrains: the mid-point is a bound neither side asked for.
#
# 'intermediate' (`IntermediateLeafConstraints`, MC :516):
# - each side of a split on a constrained feature is bounded by the OTHER
#   side's value (`UpdateConstraintsWithOutputs`, MC :545;
#   `intermediate_child_bounds`); a bound moves only to a tighter one. The
#   two values are the ones the split's candidate was scored with: each
#   side's Newton step held to that side's bounds, before the learning rate
#   (`CalculateSplittedLeafOutput<USE_MC>`, FH :740-755, written into the
#   split at FH :1034-1049 and handed to `Update` at STL :909-913);
# - then, from the split node up to the root, one ancestor split at a time
#   (`GoUpToFindLeavesToUpdate`, MC :624): where the ancestor's feature is
#   constrained, the leaves under its other child that are next to the new
#   leaves take the new values as a bound (the larger as a lower bound, the
#   smaller as an upper one, of whichever of the two new leaves each is next
#   to: MC :719-751, `refresh_neighbour_bound`), and a leaf whose bound moved
#   has its best split found again over the histogram it already holds, and
#   nothing else is done to it (`RecomputeBestSplitForLeaf`, STL :915-917,
#   :1019). Which leaves are next to the new ones is a question of the tree's
#   structure alone and is answered on the host, once per split
#   (`monotone_refresh_plan.mojo`, where the walk is written down); the
#   values never leave the device.
# - A split therefore changes what other leaves may do, so ONE LEAF SPLITS A
#   ROUND, and it is the leaf of the best gain, as in LightGBM's leaf-wise
#   growth (`ArgMax(best_split_per_leaf_)`, STL :225): Lossguide's own
#   choice, and under Depthwise the best of its improving leaves, so a
#   Depthwise tree of depth d is LightGBM's tree of max_depth d.
#
# 'advanced' (`AdvancedLeafConstraints`, MC :858): a bound is not one pair a
# leaf but one pair for each side of each threshold of each feature. A
# leaf's bound is a list of entries, each a leaf as it stood when the entry
# was made, and a candidate's side reads the entries that hold a bin of the
# candidate's feature on that side (`advanced_entry_sides`). Where the
# entries come from (a split's two sides copy the split leaf's and take each
# other; a leaf the walk above reaches has the side that split bounds found
# again from the tree) is `monotone_refresh_plan.mojo` `TAdvancedPlan`. The
# leaves a split sends back to be scored are the ones 'intermediate'
# reaches, every one of them (MC :442-458 always answer "changed").
#
# WHAT LIGHTGBM DOES AND WE DO NOT, each stated:
# - A leaf with no valid split (its gain `kMinScore`, MC :715) is neither
#   bounded nor scored again there. Here its bound is still moved under
#   'intermediate' (the leaf walker reads it) and it is not scored again when
#   it is terminal, so the trees searched are the same.
# - A split that breaks the feature's direction has gain 0 there (FH :788)
#   and is forbidden here (rule 3): neither is taken.
# - A feature with no improving candidate in a leaf is not scored in the
#   leaves under it (`is_splittable`, STL :391-394, FH :195, :918): LightGBM's
#   pruning of its search under every method, constrained or not, and no part
#   of a monotone method. Here every leaf scores every feature it is allowed.
#   The two agree wherever each feature a leaf splits on improved in every
#   leaf above it; the verify tests' rows are chosen so (their notes say it).
# - A constraint on a categorical feature: LightGBM stops the fit ("The
#   output cannot be monotone with respect to categorical features", under
#   all three methods; lightgbm 4.7.0). Here it is refused by name under these
#   two methods, and (lane w1074c) under 'basic' given by name, which is
#   LightGBM's too: `TSplitConstraints.check_method_one_hot`, one refusal for
#   the three words (a fit that names no method serves a one-hot column, rule
#   6, XGBoost's).
#
# THE LEAF'S OWN TERM (lane w1074b). A candidate's gain is its two sides'
# terms at their bounded values less the leaf's own term, and under these two
# methods the leaf's own term is LightGBM's `min_gain_shift` (FH :198,
# `BeforeNumerical`): the leaf's gain at its UNBOUNDED value (its Newton step
# under the L1 threshold and the step limit, and no monotone bound), so a
# leaf whose value a bound holds needs sides that improve on what the leaf
# could reach with no bound, not on what it holds. `constrained_parent_score`
# is called with the open pair (-FLOAT32_MAX, FLOAT32_MAX): the scan's
# `free_parent` instantiation on the device (`kernel/compute_scores.mojo`),
# `_score_leaves_constrained`'s `free_parent` instantiation on the host, and
# the 'advanced' kernel and its host twin directly.
# (lane w1074c) THE WORD GIVEN AND THE WORD NOT GIVEN. The parameter is
# LightGBM's, so 'basic' GIVEN BY NAME is LightGBM's 'basic' whole: the
# mid-point bounds of rule 5 with this own term (the same `free_parent`
# instantiations; the mid-point prospect and install every constrained fit
# runs; `TSplitConstraints.own_term_free`). The word NOT GIVEN keeps the term
# at the bounded value (rule 2, XGBoost's `CalcGainGivenWeight` of the node's
# own weight): the search and the bits a monotone fit had before the word was
# read. The two agree wherever no bound holds the leaf's own value.
#
# THE LEAVES' VALUES. LightGBM's leaf keeps the value its split was scored
# with (the side's Newton step held to the side's bounds as they stood then,
# FH :1034-1049, STL :794-806); nothing touches it after the tree is grown,
# and every later bound is consistent with it (MC :736-742). Here the leaves
# are estimated after the tree is grown (CatBoost's order: every
# permutation's own walk) and the walker holds each estimate to a pair, so
# the pair given under these two methods IS that value, for every leaf a
# constraint bounds: lower and upper both the leaf's search value
# (`refresh_walker_bounds`), whatever the walker's own estimate. A leaf no
# constraint bounds keeps the walker's estimate.
# One guard, ours, which moves nothing while the search's bounds hold: the
# value is first held between the mid-point of the leaf's lower bound and the
# value and the mid-point of the value and its upper bound. Two leaves the
# constraint orders hold each other's value as a bound (or a tighter one;
# under 'advanced' the pair is taken from every two leaves the tree orders,
# `TAdvancedPlan.final_pairs`), so the low one's upper mid-point is at or
# below the high one's lower mid-point: the prediction is monotone even
# where a bound was found late. 'basic' needs none of this: its bounds are
# mid-points already and its walker keeps its own estimate inside them.
# ===========================================================================

#: `refresh_neighbour_bound`'s flag bits: the bound is an upper one (else a
#: lower one); the leaf is next to the new left leaf; to the new right leaf
comptime REFRESH_UPDATE_MAX = 1
comptime REFRESH_USE_LEFT = 2
comptime REFRESH_USE_RIGHT = 4


@always_inline
def intermediate_child_bounds(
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
    """The two sides' bounds after a split of a node bounded by `[lower,
    upper]`, LightGBM's `UpdateConstraintsWithOutputs`: both copy the node's,
    and on a constrained feature each takes the other's value where that is
    tighter (increasing: the left at most the right's value, the right at
    least the left's; decreasing: the reverse). `sign` is the feature's sign
    (an ordered column: this method takes no sign on a one-hot column); the
    left side is the low one."""
    left_lower = lower
    left_upper = upper
    right_lower = lower
    right_upper = upper
    if sign > Int32(0):
        if value_right < left_upper:
            left_upper = value_right
        if value_left > right_lower:
            right_lower = value_left
    elif sign < Int32(0):
        if value_right > left_lower:
            left_lower = value_right
        if value_left < right_upper:
            right_upper = value_left


@always_inline
def refresh_neighbour_bound(
    flags: Int,
    value_left: Float32,
    value_right: Float32,
    mut lower: Float32,
    mut upper: Float32,
) -> Bool:
    """One leaf's bound from the two new leaves of a split it is next to
    (LightGBM's `GoDownToFindLeavesToUpdate` at a leaf): the pair is the two
    values in order when the leaf is next to both, the one value twice when
    next to one (the left's when the flags name neither, as theirs); a lower
    bound takes the pair's larger, an upper bound its smaller, and only where
    that is tighter. True when the bound moved."""
    var low = value_left
    var high = value_left
    if (flags & REFRESH_USE_LEFT) != 0 and (flags & REFRESH_USE_RIGHT) != 0:
        if value_right < value_left:
            low = value_right
        else:
            high = value_right
    elif (flags & REFRESH_USE_RIGHT) != 0:
        low = value_right
        high = value_right
    if (flags & REFRESH_UPDATE_MAX) != 0:
        if low < upper:
            upper = low
            return True
        return False
    if high > lower:
        lower = high
        return True
    return False


@always_inline
def refresh_walker_bounds(
    lower: Float32,
    upper: Float32,
    value: Float32,
    mut walk_lower: Float32,
    mut walk_upper: Float32,
):
    """The pair the leaf walker holds a leaf to under 'intermediate' and
    'advanced' (the section note, THE LEAVES' VALUES): for a leaf with a
    bound, both ends are its own search value `value`, LightGBM's leaf
    output, first held between the mid-point of each finite bound and that
    value (the guard: it moves nothing while `lower <= value <= upper`). A
    leaf with no bound stays open: `value` is not read."""
    walk_lower = lower
    walk_upper = upper
    var bounded = False
    var kept = value
    if lower > -FLOAT32_MAX:
        var low_mid = ftz(ftz(lower + value) * Float32(0.5))
        if kept < low_mid:
            kept = low_mid
        bounded = True
    if upper < FLOAT32_MAX:
        var high_mid = ftz(ftz(value + upper) * Float32(0.5))
        if kept > high_mid:
            kept = high_mid
        bounded = True
    if bounded:
        walk_lower = kept
        walk_upper = kept


@always_inline
def advanced_entry_bound(
    entry_upper: Bool, value: Float32, mut lower: Float32, mut upper: Float32
):
    """One entry's value into a leaf's own pair ('advanced': the pair the
    leaf's own term is scored under, and at the end of a tree the pair the
    leaf walker's mid-points are taken from): an upper bound takes the least
    of its entries' values, a lower bound the greatest."""
    if entry_upper:
        if value < upper:
            upper = value
    elif value > lower:
        lower = value


@always_inline
def advanced_entry_sides(
    entry_upper: Bool,
    entry_read: Bool,
    same_feature: Bool,
    value: Float32,
    first_bin: Int,
    last_bin: Int,
    threshold: Int,
    mut left_lower: Float32,
    mut left_upper: Float32,
    mut right_lower: Float32,
    mut right_upper: Float32,
):
    """One entry's value into the bounds of the two sides a candidate at
    `threshold` of a feature would make ('advanced'; LightGBM's
    `CumulativeFeatureConstraint`, MC :217-259, over the runs
    `UpdateConstraints` wrote). The entry's node holds the bins `first_bin ..
    last_bin` of that feature; the low side of the candidate holds the bins
    at or under `threshold` and the high side those above it, so the entry
    bounds the low side when `first_bin <= threshold` and the high side when
    `last_bin > threshold`. `same_feature`: the candidate's feature is the
    one that orders the leaf and the entry, whose node lies beyond the whole
    leaf: it bounds both sides. `entry_read`: the entry has no tag or the
    candidate's feature as its tag (`monotone_refresh_plan.mojo`, THE WALK);
    an entry not read bounds neither. The four bounds are the cell's side
    (`left_*`: the low side of an ordered column) and the other's; a one-hot
    column's boxes are never narrowed, so each of its entries bounds both."""
    if not entry_read:
        return
    var on_left = same_feature or first_bin <= threshold
    var on_right = same_feature or last_bin > threshold
    if entry_upper:
        if on_left and value < left_upper:
            left_upper = value
        if on_right and value < right_upper:
            right_upper = value
    else:
        if on_left and value > left_lower:
            left_lower = value
        if on_right and value > right_lower:
            right_lower = value
