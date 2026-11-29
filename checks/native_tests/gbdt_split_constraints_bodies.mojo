# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The boosting split-constraint bodies against known values (lane
gbdt-constraints-3, 2026-11-29).

GPU-free: the bodies under test are the ones the device kernels and the CPU
column both call, so known values here bind both columns.

- `soft_threshold_l1`, `clamp_leaf_value`, `constrained_leaf_value`,
  `add_leaf_score_at_value` (`leafwise_score_body.mojo`): the L1 threshold,
  the step limit and the bounds, and the L2 gain at a given value reducing
  to `T^2 / (W + l2)` at the unclamped optimum;
- `monotone_split_admissible`, `monotone_child_bounds`: the order test and
  the mid-point bounds;
- `monotone_gain_factor`: LightGBM's three branches at exact points;
- `TAllowedRows.child_row`: XGBoost's interaction rule on a three-group
  spec;
- `ns_variant_for` and `TSplitConstraints.check`'s refusals;
- the host walk's two passes (`gbdt_oracle_constrained._l1_direction`,
  `_constrain_point`).

Every case is a handful of scalars; nothing to split across cores.
"""
from std.testing import TestSuite

from checks.native_tests.testsuite_cases import require
from gbdt.host.gbdt_oracle_constrained import _constrain_point, _l1_direction
from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import (
    add_leaf_score_at_value,
    clamp_leaf_value,
    constrained_leaf_value,
    monotone_child_bounds,
    monotone_gain_factor,
    monotone_split_admissible,
    soft_threshold_l1,
)
from gbdt.methods.greedy_subsets_searcher.structure_searcher_options import (
    NS_VARIANT_CONSTRAINED,
    NS_VARIANT_HESSIAN_GUARD,
    NS_VARIANT_PLAIN,
    TAllowedRows,
    TSplitConstraints,
    ns_variant_for,
)
from gbdt.methods.score_calcer_body import FLOAT32_MAX
from gbdt.options.catboost_options import SCORE_FUNCTION_L2


def close(got: Float32, want: Float64, tol: Float64) -> Bool:
    var d = Float64(got) - want
    if d < 0.0:
        d = -d
    return d <= tol


def test_soft_threshold_and_clamp() raises:
    require(soft_threshold_l1(Float32(3.0), Float32(1.0)) == Float32(2.0), "T(3, 1)")
    require(soft_threshold_l1(Float32(-3.0), Float32(1.0)) == Float32(-2.0), "T(-3, 1)")
    require(soft_threshold_l1(Float32(0.5), Float32(1.0)) == Float32(0.0), "T(0.5, 1)")
    require(soft_threshold_l1(Float32(-1.0), Float32(1.0)) == Float32(0.0), "T(-1, 1) is 0 at the edge")
    require(soft_threshold_l1(Float32(2.5), Float32(0.0)) == Float32(2.5), "T(x, 0) is x")
    var lo = -FLOAT32_MAX
    var hi = FLOAT32_MAX
    require(clamp_leaf_value(Float32(5.0), Float32(0.0), lo, hi) == Float32(5.0), "no limit")
    require(clamp_leaf_value(Float32(5.0), Float32(2.0), lo, hi) == Float32(2.0), "step limit above")
    require(clamp_leaf_value(Float32(-5.0), Float32(2.0), lo, hi) == Float32(-2.0), "step limit below")
    require(clamp_leaf_value(Float32(0.25), Float32(0.0), Float32(0.5), Float32(1.0)) == Float32(0.5), "lower bound")
    require(clamp_leaf_value(Float32(3.0), Float32(0.0), Float32(0.5), Float32(1.0)) == Float32(1.0), "upper bound")
    # the bounds win over the step limit
    require(clamp_leaf_value(Float32(0.0), Float32(0.25), Float32(0.5), Float32(1.0)) == Float32(0.5), "bounds after the step limit")


def test_constrained_value_and_l2_gain() raises:
    # sum 6, alpha 2, weight 3, l2 1: T = 4, value = 4 / 4 = 1, gain = T^2 / (W + l2) = 4
    var t = soft_threshold_l1(Float32(6.0), Float32(2.0))
    var v = constrained_leaf_value[SCORE_FUNCTION_L2, False](
        t, Float32(3.0), Float32(1.0), Float32(0.0), -FLOAT32_MAX, FLOAT32_MAX
    )
    require(v == Float32(1.0), "the L2 value at the optimum")
    var score = Float32(0.0)
    var denum = Float32(1e-10)
    add_leaf_score_at_value[SCORE_FUNCTION_L2](t, Float32(3.0), Float32(1.0), v, score, denum)
    require(close(score, 4.0, 1e-6), "2 T v - (W + l2) v^2 at the optimum is T^2 / (W + l2)")
    # held at 0.5 by an upper bound: 2 * 4 * 0.5 - 4 * 0.25 = 3
    var held = constrained_leaf_value[SCORE_FUNCTION_L2, False](
        t, Float32(3.0), Float32(1.0), Float32(0.0), -FLOAT32_MAX, Float32(0.5)
    )
    require(held == Float32(0.5), "the L2 value under an upper bound")
    var score_held = Float32(0.0)
    add_leaf_score_at_value[SCORE_FUNCTION_L2](t, Float32(3.0), Float32(1.0), held, score_held, denum)
    require(close(score_held, 3.0, 1e-6), "the gain at a bound is below the optimum's")
    # an empty leaf takes 0, then its bounds
    var empty = constrained_leaf_value[SCORE_FUNCTION_L2, False](
        Float32(1.0), Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.25), Float32(1.0)
    )
    require(empty == Float32(0.25), "an empty leaf is clamped to its bounds")


def test_monotone_order_and_bounds() raises:
    require(monotone_split_admissible(Int32(1), Float32(0.1), Float32(0.2)), "increasing keeps left <= right")
    require(not monotone_split_admissible(Int32(1), Float32(0.3), Float32(0.2)), "increasing refuses left > right")
    require(monotone_split_admissible(Int32(-1), Float32(0.3), Float32(0.2)), "decreasing keeps left >= right")
    require(not monotone_split_admissible(Int32(-1), Float32(0.1), Float32(0.2)), "decreasing refuses left < right")
    require(monotone_split_admissible(Int32(0), Float32(0.3), Float32(0.2)), "a free feature is always admissible")
    var ll = Float32(0.0)
    var lu = Float32(0.0)
    var rl = Float32(0.0)
    var ru = Float32(0.0)
    monotone_child_bounds(Int32(1), Float32(0.25), Float32(0.75), Float32(-1.0), Float32(2.0), ll, lu, rl, ru)
    require(ll == Float32(-1.0) and lu == Float32(0.5), "increasing: left at most the mid-point")
    require(rl == Float32(0.5) and ru == Float32(2.0), "increasing: right at least the mid-point")
    monotone_child_bounds(Int32(-1), Float32(0.75), Float32(0.25), Float32(-1.0), Float32(2.0), ll, lu, rl, ru)
    require(ll == Float32(0.5) and lu == Float32(2.0), "decreasing: left at least the mid-point")
    require(rl == Float32(-1.0) and ru == Float32(0.5), "decreasing: right at most the mid-point")
    monotone_child_bounds(Int32(0), Float32(0.75), Float32(0.25), Float32(-1.0), Float32(2.0), ll, lu, rl, ru)
    require(ll == Float32(-1.0) and lu == Float32(2.0) and rl == Float32(-1.0) and ru == Float32(2.0), "a free feature inherits")


def test_monotone_gain_factor() raises:
    require(monotone_gain_factor(Float32(0.0), 3) == Float32(1.0), "penalty 0 is factor 1")
    # penalty >= depth + 1: kEpsilon
    require(close(monotone_gain_factor(Float32(2.0), 0), 1e-15, 1e-20), "forbidden at the root")
    require(close(monotone_gain_factor(Float32(2.0), 1), 1e-15, 1e-20), "forbidden at depth 1")
    # penalty <= 1: 1 - penalty / 2^depth
    require(close(monotone_gain_factor(Float32(0.5), 1), 0.75, 1e-7), "1 - 0.5 / 2")
    require(close(monotone_gain_factor(Float32(1.0), 2), 0.75, 1e-7), "1 - 1 / 4")
    # otherwise 1 - 2^(penalty - 1 - depth)
    require(close(monotone_gain_factor(Float32(2.0), 2), 0.5, 1e-7), "1 - 2^-1")
    require(close(monotone_gain_factor(Float32(1.5), 2), 0.6464466094067263, 1e-7), "1 - 2^-1.5")
    require(close(monotone_gain_factor(Float32(2.5), 4), 0.8232233047033631, 1e-7), "1 - 2^-2.5")


def test_interaction_rows() raises:
    # groups {0, 1}, {1, 2}, {3}; feature 4 is in no group
    var spec = TSplitConstraints()
    var offsets: List[Int] = [0, 2, 4, 5]
    var members: List[Int] = [0, 1, 1, 2, 3]
    spec.group_offsets = offsets^
    spec.group_features = members^
    spec.check(5)
    require(spec.group_count() == 3 and spec.shapes_tree(), "three groups shape the tree")
    var rows = TAllowedRows(5, 8, 3)
    require(rows.row_of(0) == 0 and rows.allowed[0] == UInt8(1) and rows.allowed[4] == UInt8(1), "the root may split on every feature")
    # the root (leaf 0) splits on feature 1: its children may use 0, 1, 2
    var r1 = rows.child_row(0, 1, spec)
    require(r1 == 1 and rows.row_of(0) == 1 and rows.row_of(1) == 1, "both children share the new row")
    require(rows.allowed[5 + 0] == UInt8(1) and rows.allowed[5 + 1] == UInt8(1) and rows.allowed[5 + 2] == UInt8(1), "features of the groups holding 1")
    require(rows.allowed[5 + 3] == UInt8(0) and rows.allowed[5 + 4] == UInt8(0), "features outside them are refused")
    # leaf 0 then splits on feature 0: only group {0, 1} still holds the path
    var r2 = rows.child_row(0, 0, spec)
    require(r2 == 2 and rows.row_of(0) == 2 and rows.row_of(2) == 2 and rows.row_of(1) == 1, "the split's children move, the sibling stays")
    require(rows.allowed[10 + 0] == UInt8(1) and rows.allowed[10 + 1] == UInt8(1) and rows.allowed[10 + 2] == UInt8(0), "the path {1, 0} leaves group {0, 1}")
    # a feature in no group may be used alone: the root splits on 4
    rows.begin_tree()
    var r3 = rows.child_row(0, 4, spec)
    require(r3 == 1 and rows.allowed[5 + 4] == UInt8(1), "an ungrouped feature stays usable on its own path")
    require(rows.allowed[5 + 0] == UInt8(0) and rows.allowed[5 + 3] == UInt8(0), "and admits no other feature")


def test_variant_and_refusals() raises:
    require(ns_variant_for(-1.0, False) == NS_VARIANT_PLAIN, "a plain fit")
    require(ns_variant_for(0.0, False) == NS_VARIANT_HESSIAN_GUARD, "min_child_hessian alone")
    require(ns_variant_for(-1.0, True) == NS_VARIANT_CONSTRAINED, "a constraint spec")
    require(ns_variant_for(2.0, True) == NS_VARIANT_CONSTRAINED, "a spec with min_child_hessian")
    var refused = 0
    var bad_alpha = TSplitConstraints()
    bad_alpha.reg_alpha = Float32(-1.0)
    try:
        bad_alpha.check(3)
    except e:
        refused += 1
    var bad_sign = TSplitConstraints()
    var signs_bad: List[Int32] = [1, 2, 0]
    bad_sign.monotone = signs_bad^
    try:
        bad_sign.check(3)
    except e:
        refused += 1
    var bad_len = TSplitConstraints()
    var signs_short: List[Int32] = [1, 0]
    bad_len.monotone = signs_short^
    try:
        bad_len.check(3)
    except e:
        refused += 1
    var bad_group = TSplitConstraints()
    var offsets_bad: List[Int] = [0, 2]
    var members_bad: List[Int] = [0, 7]
    bad_group.group_offsets = offsets_bad^
    bad_group.group_features = members_bad^
    try:
        bad_group.check(3)
    except e:
        refused += 1
    require(refused == 4, "four malformed specs refused, got " + String(refused))


def test_host_walk_passes() raises:
    # h = 4, g = 6, c = 0, alpha 2: T(6, 2) / 4 - 0 = 1
    var g: List[Float64] = [6.0, -6.0, 1.0, 6.0, 6.0]
    var h: List[Float64] = [4.0, 4.0, 4.0, 0.0, 4.0]
    var c: List[Float32] = [0.0, 0.0, 0.0, 0.0, 0.5]
    var d = _l1_direction(g, h, c, Float32(2.0))
    require(close(d[0], 1.0, 1e-7), "T(6, 2) / 4")
    require(close(d[1], -1.0, 1e-7), "T(-6, 2) / 4")
    require(d[2] == Float32(0.0), "inside the threshold at the zero point: no move")
    require(d[3] == Float32(0.0), "a non-positive second derivative keeps direction 0")
    # c = 0.5: z = 4 * 0.5 + 6 = 8, T = 6, v = 1.5, direction 1.0
    require(close(d[4], 1.0, 1e-7), "the proximal step from a nonzero point")
    var point: List[Float32] = [3.0, -3.0, 0.0, 0.2]
    var lower: List[Float32] = [-10.0, -10.0, 0.5, -10.0]
    var upper: List[Float32] = [10.0, 10.0, 1.0, 0.1]
    _constrain_point(point, Float32(2.0), True, lower, upper)
    require(point[0] == Float32(2.0) and point[1] == Float32(-2.0), "the step limit")
    require(point[2] == Float32(0.5) and point[3] == Float32(0.1), "the bounds")
    var free: List[Float32] = [3.0, -3.0]
    var none = List[Float32]()
    _constrain_point(free, Float32(0.0), False, none, none)
    require(free[0] == Float32(3.0) and free[1] == Float32(-3.0), "no limit, no bounds")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
