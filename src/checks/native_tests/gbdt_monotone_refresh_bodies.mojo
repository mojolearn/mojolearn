# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LightGBM's 'intermediate' and 'advanced' monotone methods and CatBoost's
`rsm`, their host bodies against values worked by hand (lane w1074,
2026-12-28).

GPU-free: the bodies under test are the ones the device driver and kernels
and the CPU column both call, so known values here bind both columns.

- `TSplitDraw` (`split_feature_draw.mojo`): the count's rounding, the two
  draws of the verify test identity.w1074.rsm-two-levels (seed 0: the root
  takes feature 1, its left side feature 0; the test's note walks the
  arithmetic), every feature where the count reaches the eligible ones, and a
  feature without borders never drawn;
- `intermediate_child_bounds`, `refresh_neighbour_bound`,
  `refresh_walker_bounds`, `advanced_entry_bound`, `advanced_entry_sides`
  (`leafwise_score_body.mojo`);
- `TMonotonePlan` and `TAdvancedPlan` (`monotone_refresh_plan.mojo`) on the
  tree of the verify tests identity.w1074.monotone-intermediate and
  -advanced (features c, a, b; a increasing), and the walk's one pruning
  rule on a chain of three splits of one feature.

Every case is a handful of integers and scalars; nothing to split across
cores.
"""
from std.testing import TestSuite

from checks.native_tests.testsuite_cases import require
from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import (
    REFRESH_UPDATE_MAX,
    REFRESH_USE_LEFT,
    REFRESH_USE_RIGHT,
    advanced_entry_bound,
    advanced_entry_sides,
    intermediate_child_bounds,
    refresh_neighbour_bound,
    refresh_walker_bounds,
)
from gbdt.methods.greedy_subsets_searcher.monotone_refresh_plan import (
    ADVANCED_ENTRY_UPPER,
    ADVANCED_NO_HIGH_EDGE,
    TAdvancedPlan,
    TMonotonePlan,
)
from gbdt.methods.greedy_subsets_searcher.split_feature_draw import (
    TSplitDraw,
    split_draw_count,
)
from gbdt.methods.score_calcer_body import FLOAT32_MAX


def test_split_draw_count_and_two_leaves() raises:
    # K = max(1, floor(rsm x eligible + 1/2)), the once-a-tree draw's count
    require(split_draw_count(2, 0.5) == 1, "1 of 2 at one half")
    require(split_draw_count(10, 0.25) == 3, "floor(2.5 + 0.5) of 10 at one quarter")
    require(split_draw_count(10, 1.0) == 10, "every feature at 1")
    require(split_draw_count(7, 0.01) == 1, "never fewer than one")
    var folds: List[Int] = [1, 1]
    var draw = TSplitDraw(2, 0.5, UInt64(0))
    draw.begin_tree(folds, 0)
    # the root of tree 0 under seed 0: word 2911103669, at or above 2^31
    draw.draw(0, 0)
    require(draw.row[0] == UInt8(0) and draw.row[1] == UInt8(1), "the root draws feature 1")
    # its left side (depth 1, leaf 0): word 169406687, under 2^31
    draw.draw(1, 0)
    require(draw.row[0] == UInt8(1) and draw.row[1] == UInt8(0), "the root's left side draws feature 0")
    # the same leaf again: the draw is a function of its key
    draw.draw(0, 0)
    require(draw.row[0] == UInt8(0) and draw.row[1] == UInt8(1), "a leaf's draw does not move")


def test_split_draw_edges() raises:
    var folds: List[Int] = [3, 0, 2, 5]
    var whole = TSplitDraw(4, 0.9, UInt64(7))
    whole.begin_tree(folds, 3)
    whole.draw(2, 5)  # K = floor(0.9 x 3 + 0.5) = 3 = the eligible features: no draw
    require(
        whole.row[0] == UInt8(1) and whole.row[1] == UInt8(0) and whole.row[2] == UInt8(1)
        and whole.row[3] == UInt8(1),
        "every feature with borders, and never the one without",
    )
    var some = TSplitDraw(4, 0.5, UInt64(7))
    some.begin_tree(folds, 3)
    for leaf in range(8):  # small-loop(eight leaves of one tree)
        some.draw(3, leaf)
        var drawn = Int(some.row[0]) + Int(some.row[2]) + Int(some.row[3])
        require(drawn == 2 and some.row[1] == UInt8(0), "K = floor(0.5 x 3 + 0.5) = 2 of the three with borders")


def test_intermediate_child_bounds() raises:
    var ll = Float32(0.0)
    var lu = Float32(0.0)
    var rl = Float32(0.0)
    var ru = Float32(0.0)
    # an increasing feature: the left side at most the right's value, the right at least the left's
    intermediate_child_bounds(Int32(1), Float32(-6.0), Float32(10.0), -FLOAT32_MAX, FLOAT32_MAX, ll, lu, rl, ru)
    require(ll == -FLOAT32_MAX and lu == Float32(10.0) and rl == Float32(-6.0) and ru == FLOAT32_MAX, "increasing")
    # a decreasing feature: the reverse
    intermediate_child_bounds(Int32(-1), Float32(10.0), Float32(-6.0), -FLOAT32_MAX, FLOAT32_MAX, ll, lu, rl, ru)
    require(ll == Float32(-6.0) and lu == FLOAT32_MAX and rl == -FLOAT32_MAX and ru == Float32(10.0), "decreasing")
    # a free feature: the parent's pair on both sides
    intermediate_child_bounds(Int32(0), Float32(1.0), Float32(2.0), Float32(-3.0), Float32(4.0), ll, lu, rl, ru)
    require(ll == Float32(-3.0) and lu == Float32(4.0) and rl == Float32(-3.0) and ru == Float32(4.0), "free")
    # only to a tighter bound: the parent's upper 8 stands under a right value of 10
    intermediate_child_bounds(Int32(1), Float32(2.0), Float32(10.0), Float32(-3.0), Float32(8.0), ll, lu, rl, ru)
    require(lu == Float32(8.0) and rl == Float32(2.0), "a bound moves only to a tighter one")


def test_neighbour_bound() raises:
    var lower = Float32(-6.0)
    var upper = FLOAT32_MAX
    # next to both new leaves, from below: the larger of -20 and 8
    var moved = refresh_neighbour_bound(REFRESH_USE_LEFT | REFRESH_USE_RIGHT, Float32(-20.0), Float32(8.0), lower, upper)
    require(moved and lower == Float32(8.0) and upper == FLOAT32_MAX, "a lower bound takes the pair's larger")
    moved = refresh_neighbour_bound(REFRESH_USE_LEFT | REFRESH_USE_RIGHT, Float32(-20.0), Float32(8.0), lower, upper)
    require(not moved and lower == Float32(8.0), "and does not move again")
    # next to the left one only, from above: 8 under an upper bound of 10
    upper = Float32(10.0)
    moved = refresh_neighbour_bound(REFRESH_UPDATE_MAX | REFRESH_USE_LEFT, Float32(8.0), Float32(30.0), lower, upper)
    require(moved and upper == Float32(8.0), "an upper bound from the left leaf alone")
    # next to the right one only: 30 is no tighter
    upper = Float32(10.0)
    moved = refresh_neighbour_bound(REFRESH_UPDATE_MAX | REFRESH_USE_RIGHT, Float32(8.0), Float32(30.0), lower, upper)
    require(not moved and upper == Float32(10.0), "a looser value moves nothing")
    # next to both, from above: the pair's smaller
    moved = refresh_neighbour_bound(
        REFRESH_UPDATE_MAX | REFRESH_USE_LEFT | REFRESH_USE_RIGHT, Float32(9.0), Float32(3.0), lower, upper,
    )
    require(moved and upper == Float32(3.0), "an upper bound takes the pair's smaller")


def test_walker_bounds() raises:
    var wl = Float32(0.0)
    var wu = Float32(0.0)
    refresh_walker_bounds(Float32(8.0), FLOAT32_MAX, Float32(30.0), wl, wu)
    require(wl == Float32(19.0) and wu == FLOAT32_MAX, "the lower mid-point; an open bound stays open")
    refresh_walker_bounds(-FLOAT32_MAX, Float32(10.0), Float32(8.0), wl, wu)
    require(wl == -FLOAT32_MAX and wu == Float32(9.0), "the upper mid-point")
    # two leaves the constraint orders: values 8 and 30, each the other's bound: the mid-point parts them
    refresh_walker_bounds(-FLOAT32_MAX, Float32(30.0), Float32(8.0), wl, wu)
    var low_side_upper = wu
    refresh_walker_bounds(Float32(8.0), FLOAT32_MAX, Float32(30.0), wl, wu)
    require(low_side_upper == Float32(19.0) and wl == Float32(19.0), "the low side's upper is the high side's lower")


def test_advanced_entries() raises:
    var lower = -FLOAT32_MAX
    var upper = FLOAT32_MAX
    advanced_entry_bound(True, Float32(10.0), lower, upper)
    advanced_entry_bound(True, Float32(12.0), lower, upper)
    advanced_entry_bound(False, Float32(-20.0), lower, upper)
    advanced_entry_bound(False, Float32(8.0), lower, upper)
    require(lower == Float32(8.0) and upper == Float32(10.0), "the least upper value, the greatest lower one")
    var ll = -FLOAT32_MAX
    var lu = FLOAT32_MAX
    var rl = -FLOAT32_MAX
    var ru = FLOAT32_MAX
    # a candidate at threshold 0 of a feature; a related leaf over the bin 0 only bounds the left side,
    # one over the bins above it the right side (`low_edge` is the largest bin under the range)
    advanced_entry_sides(False, False, Float32(-20.0), -1, 0, 0, ll, lu, rl, ru)
    advanced_entry_sides(False, False, Float32(8.0), 0, 255, 0, ll, lu, rl, ru)
    require(ll == Float32(-20.0) and rl == Float32(8.0), "each side from the leaf next to it")
    require(lu == FLOAT32_MAX and ru == FLOAT32_MAX, "and no upper bound from lower entries")
    # a related leaf over every bin, and one ordered by the candidate's own feature, bound both sides
    advanced_entry_sides(True, False, Float32(40.0), -1, 255, 0, ll, lu, rl, ru)
    advanced_entry_sides(True, True, Float32(35.0), 9, 9, 0, ll, lu, rl, ru)
    require(lu == Float32(35.0) and ru == Float32(35.0), "both sides")


def test_plan_of_the_verify_tree() raises:
    # features c (0), a (1, increasing), b (2); the tree of identity.w1074.monotone-intermediate
    var sign: List[Int32] = [0, 1, 0]
    var hot: List[Bool] = [False, False, False]
    var plan = TMonotonePlan(sign, hot)
    plan.split(0, 0, 0)  # the root on c: leaves 0 and 1
    require(len(plan.target_leaf) == 0, "a split under no constrained ancestor reaches no leaf")
    plan.split(0, 1, 0)  # leaf 0 on a: leaves 0 (L) and 2 (R)
    require(len(plan.target_leaf) == 0, "its only ancestor is the split on c, which is free")
    plan.split(0, 2, 0)  # L on b: leaves 0 and 3
    require(len(plan.target_leaf) == 1 and plan.target_leaf[0] == 2, "R is next to L's two new leaves")
    require(plan.target_flags[0] == (REFRESH_USE_LEFT | REFRESH_USE_RIGHT), "from below, next to both")
    plan.split(2, 2, 0)  # R on b: leaves 2 and 4
    require(len(plan.target_leaf) == 2 and plan.target_leaf[0] == 0 and plan.target_leaf[1] == 3, "L's two leaves")
    require(plan.target_flags[0] == (REFRESH_UPDATE_MAX | REFRESH_USE_LEFT), "b = 0 under b = 0 only, from above")
    require(plan.target_flags[1] == (REFRESH_UPDATE_MAX | REFRESH_USE_RIGHT), "b = 1 under b = 1 only, from above")
    require(len(plan.path_feature) == 5 and len(plan.path_feature[4]) == 3, "five leaves; the last three splits deep")


def test_plan_leaves_out_what_an_inner_split_parts() raises:
    # one increasing feature x: the root at 5, its left side at 2, that one's left side at 1
    var sign: List[Int32] = [1]
    var hot: List[Bool] = [False]
    var plan = TMonotonePlan(sign, hot)
    plan.split(0, 0, 5)  # leaves 0 (x <= 5) and 1 (x > 5)
    plan.split(0, 0, 2)  # leaves 0 (x <= 2) and 2 (2 < x <= 5)
    require(len(plan.target_leaf) == 1 and plan.target_leaf[0] == 1, "the leaf of x > 5, across the root")
    require(plan.target_flags[0] == (REFRESH_USE_LEFT | REFRESH_USE_RIGHT), "from below")
    plan.split(0, 0, 1)  # leaves 0 (x <= 1) and 3 (1 < x <= 2)
    require(len(plan.target_leaf) == 1 and plan.target_leaf[0] == 2, "the leaf of 2 < x <= 5 only")
    # (the leaf of x > 5 is not reached: the split at 2, kept from the same side, lies between)


def test_advanced_plan_of_the_verify_tree() raises:
    var adv = TAdvancedPlan(3)
    adv.split(0, 0, 0, Int32(0), False)  # the root on c
    require(len(adv.related[0]) == 0 and len(adv.related[1]) == 0, "a free split relates no leaves")
    adv.split(0, 1, 0, Int32(1), False)  # leaf 0 on a (increasing): L = 0, R = 2
    require(len(adv.related[0]) == 2 and adv.related[0][0] == 2, "L is bounded by R")
    require(adv.related[0][1] == 1 * 2 + ADVANCED_ENTRY_UPPER, "from above, ordered by a")
    require(len(adv.related[2]) == 2 and adv.related[2][0] == 0 and adv.related[2][1] == 1 * 2, "R by L, from below")
    adv.split(0, 2, 0, Int32(0), False)  # L on b: leaves 0 (b <= 0) and 3 (b > 0)
    require(len(adv.related[0]) == 2 and len(adv.related[3]) == 2 and len(adv.related[2]) == 4, "R is next to both")
    require(Int(adv.high_edge[0 * 3 + 2]) == 0 and Int(adv.low_edge[3 * 3 + 2]) == 1, "the two ranges of b")
    require(Int(adv.high_edge[3 * 3 + 2]) == ADVANCED_NO_HIGH_EDGE, "the right side keeps the open end")
    adv.split(2, 2, 0, Int32(0), False)  # R on b: leaves 2 (b <= 0) and 4 (b > 0)
    require(len(adv.related[2]) == 2 and adv.related[2][0] == 0, "R's b = 0 side is next to L's b = 0 leaf only")
    require(len(adv.related[4]) == 2 and adv.related[4][0] == 3, "R's b = 1 side to L's b = 1 leaf only")
    require(len(adv.related[0]) == 2 and adv.related[0][0] == 2, "and each of L's leaves to its own")
    require(len(adv.related[3]) == 2 and adv.related[3][0] == 4 and adv.related[3][1] == 1 * 2 + ADVANCED_ENTRY_UPPER, "")
    var refused = False
    try:
        adv.split(0, 2, 255, Int32(0), False)
    except:
        refused = True
    require(refused, "a threshold the one byte cannot hold is refused")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
