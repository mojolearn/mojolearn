# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MONOTONIC CONSTRAINTS of the RF-layout trees (scikit-learn's `monotonic_cst`, lane w652): the ONE body of the
constraint's arithmetic, called by the device builder (ensemble/decisiontree/batched_levelalgo: the constrained
split kernel `find_best_splits_mono_kernel`, the leaf clip kernel, the bounds propagation in `Builder`) and by the
host column (ensemble/host/rf_oracle.mojo `_node_best_split[MONO]`, `_rf_host_tree[MONO]`), so the columns compute
the same float32 words (the same bits on every vendor and the CPU).

THE REFERENCE (scikit-learn 1.9.1, read, never run): sklearn/tree/_criterion.pyx `_check_monotonicity` (a candidate
split whose two children's values leave the node's [lower, upper] bounds, or whose values go against the feature's
constraint, is rejected), `middle_value` (the mean of the two children's values), `clip_node_value` (a node's value
clipped into its bounds; a binary classifier's class-1 probability is then 1 - p0), and sklearn/tree/_tree.pyx's
builders (children inherit the bounds; on a constrained split the middle value becomes the upper bound of the left
child and the lower bound of the right one for +1, mirrored for -1). A classifier's constraint is on the probability
of the POSITIVE class; like scikit-learn (_classes.py:418-424) the trees constrain the probability of class 0 and the
signs are flipped once per fit (ensemble/forest_member_run.mojo `_monotonic_words`).

THE VALUE of a child is the float32 its leaf would hold, computed from the split's own fixed-point histogram sums
(the gains' operands): regression `sum / weight`, classification the class-0 weight over the child's weight, each
division stored through `ftz` as the leaf's `SetLeafVector` stores it.

Where scikit-learn computes in float64 these compute in float32 (the trees' one precision); the docstrings of the
estimators say so. Nothing here is reached by a fit without `monotonic_cst`: the constrained kernels and branches are
selected ONCE per fit (`fit_forest_prepared`, `rf_host_fit` callers), never tested inside an unconstrained loop."""

from std.math import inf
from checks.numerics import ftz


#: a feature's constraint words (scikit-learn's int8 values, after the classifier's sign flip)
comptime MONO_DECREASING = Int32(-1)
comptime MONO_FREE = Int32(0)
comptime MONO_INCREASING = Int32(1)


@always_inline
def mono_lowest() -> Float32:
    """The root's lower bound: scikit-learn's -INFINITY (`_tree.pyx` `lower_bound = -INFINITY`)."""
    return -inf[DType.float32]()


@always_inline
def mono_highest() -> Float32:
    """The root's upper bound: scikit-learn's INFINITY."""
    return inf[DType.float32]()


@always_inline
def mono_split_ok(cst: Int32, lower: Float32, upper: Float32, value_left: Float32, value_right: Float32) -> Bool:
    """`_check_monotonicity` (`_criterion.pyx:209-229`) for a split on a feature of constraint `cst` (+1 / -1; the
    callers do not ask for a free feature, scikit-learn's `monotonic_cst[feature] != 0` guard): both children inside
    the node's bounds, and `(value_left - value_right) * cst <= 0`, written as the exact compare it means (no
    subtraction, so no rounding and no flush of a tiny difference: the sign is the reference's)."""
    var inside = (value_left >= lower and value_right >= lower and value_left <= upper and value_right <= upper)
    if cst > Int32(0):
        return inside and value_left <= value_right
    if cst < Int32(0):
        return inside and value_left >= value_right
    return True


@always_inline
def mono_middle(value_left: Float32, value_right: Float32) -> Float32:
    """`middle_value` (`_criterion.pyx:897-906`): `sum_left / (2 w_left) + sum_right / (2 w_right)`, the two halves
    of the children's values added (a halving is exact, so the one rounding is the sum's)."""
    return ftz(ftz(value_left * Float32(0.5)) + ftz(value_right * Float32(0.5)))


@always_inline
def mono_child_bounds(cst: Int32, lower: Float32, upper: Float32, middle: Float32) -> SIMD[DType.float32, 4]:
    """The two children's bounds of a split on a feature of constraint `cst` (`_tree.pyx:266-300`): [left lower,
    left upper, right lower, right upper]. A free feature passes the parent's bounds to both."""
    if cst > Int32(0):
        return SIMD[DType.float32, 4](lower, middle, middle, upper)
    if cst < Int32(0):
        return SIMD[DType.float32, 4](middle, upper, lower, middle)
    return SIMD[DType.float32, 4](lower, upper, lower, upper)


@always_inline
def mono_clip(value: Float32, lower: Float32, upper: Float32) -> Float32:
    """`clip_node_value` (`_criterion.pyx:887-893`): the value clipped into [lower, upper] (if / elif, theirs)."""
    if value < lower:
        return lower
    if value > upper:
        return upper
    return value


@always_inline
def mono_value(numerator: Float32, denominator: Float32) -> Float32:
    """A child's value from its two float32 operands, stored through `ftz` as `SetLeafVector` stores a leaf."""
    return ftz(numerator / denominator)
