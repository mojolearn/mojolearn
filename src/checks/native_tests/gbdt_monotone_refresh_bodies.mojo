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
- `tree_draw_heads`, `tree_draw_take`, `tree_left_out` (the same file): the
  once-a-tree draw where a categorical feature has several columns;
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
    TREE_DRAW_PERSIST,
    TSplitDraw,
    split_draw_count,
    tree_draw_heads,
    tree_draw_take,
    tree_left_out,
    tree_slot_source,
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
    draw.begin_tree(folds)
    require(draw.tree == 0, "the first tree begun is tree 0")
    # the root of tree 0 under seed 0: word 2156016380, at or above 2^31
    draw.draw(0, 0)
    require(draw.row[0] == UInt8(0) and draw.row[1] == UInt8(1), "the root draws feature 1")
    # its left side (depth 1, leaf 0): word 3709352230, at or above 2^31
    draw.draw(1, 0)
    require(draw.row[0] == UInt8(0) and draw.row[1] == UInt8(1), "the root's left side draws feature 1")
    # its right side (depth 1, leaf 1): word 234602187, under 2^31
    draw.draw(1, 1)
    require(draw.row[0] == UInt8(1) and draw.row[1] == UInt8(0), "the root's right side draws feature 0")
    # the same leaf again: the draw is a function of its key
    draw.draw(0, 0)
    require(draw.row[0] == UInt8(0) and draw.row[1] == UInt8(1), "a leaf's draw does not move")
    draw.begin_tree(folds)
    require(draw.tree == 1, "the draw counts the trees it has begun")


def test_level_draw_and_its_two_masks() raises:
    # (lane w1074b) a symmetric tree's level draws as leaf 0 at its depth:
    # levels 0 and 1 of tree 0 under seed 0 are the words 2156016380 and
    # 3709352230, feature 1 both times
    var folds: List[Int] = [2, 1]
    var draw = TSplitDraw(2, 0.5, UInt64(0))
    draw.begin_tree(folds)
    draw.draw_level(0)
    require(draw.row[0] == UInt8(0) and draw.row[1] == UInt8(1), "level 0 draws feature 1")
    draw.draw_level(1)
    require(draw.row[0] == UInt8(0) and draw.row[1] == UInt8(1), "level 1 draws feature 1")
    # the device's form: feature 0 holds the cells 0 and 1, feature 1 the
    # cell 2; the cells of the feature not drawn are skipped (1)
    var first: List[Int] = [0, 2]
    var skip = List[UInt8](length=6, fill=UInt8(7))
    draw.fill_skip_bytes(first, skip, 3)
    require(skip[0] == UInt8(7) and skip[2] == UInt8(7), "the bytes before the level's row are not written")
    require(skip[3] == UInt8(1) and skip[4] == UInt8(1), "feature 0's two cells are skipped")
    require(skip[5] == UInt8(0), "feature 1's cell is a candidate")
    # the CPU's form: the same cells lose their gains
    var cell_feature: List[Int] = [0, 0, 1]
    var gains: List[Float32] = [5.0, 9.0, 2.0]
    draw.mask_level_gains(cell_feature, gains, 3, -FLOAT32_MAX)
    require(gains[0] == -FLOAT32_MAX and gains[1] == -FLOAT32_MAX, "feature 0's gains are taken out")
    require(gains[2] == Float32(2.0), "feature 1's gain stands")


def test_level_draw_over_combination_slots() raises:
    # (lane w1074c) a tree with feature combinations: the layout is two base
    # columns, two persist slots and two candidate slots; a level draws among
    # ITS candidates (`level_slots`), so a combination made inside a level is
    # drawn with that level. rsm 0.3: K = max(1, floor(0.3 x eligible + 1/2))
    # is 1 for two and for three eligible columns. Seed 0, tree 0: level 0's
    # word is 2156016380 and level 1's 3709352230 (the words of
    # `test_level_draw_and_its_two_masks`); the column drawn is number
    # floor(word x eligible / 2^32) of the eligible ones.
    var folds: List[Int] = [2, 1, 3, 3, 3, 3]
    var none_live: List[Bool] = [False, False]
    var first_live: List[Bool] = [True, False]
    var draw = TSplitDraw(6, 0.3, UInt64(0))
    draw.begin_tree(folds)
    # level 0: no slot holds a column: the two base columns are eligible;
    # floor(2156016380 x 2 / 2^32) = 1: column 1
    draw.level_slots(2, 2, 0, none_live)
    draw.draw_level(0)
    require(
        draw.row[0] == UInt8(0) and draw.row[1] == UInt8(1) and draw.row[2] == UInt8(0)
        and draw.row[3] == UInt8(0) and draw.row[4] == UInt8(0) and draw.row[5] == UInt8(0),
        "level 0 draws base column 1; no slot is a candidate",
    )
    # level 1: the level's combination sits in candidate slot 0 (column 4):
    # eligible are columns 0, 1 and 4; floor(3709352230 x 3 / 2^32) = 2: the
    # third of them, the combination made inside this level
    draw.level_slots(2, 2, 0, first_live)
    draw.draw_level(1)
    require(
        draw.row[0] == UInt8(0) and draw.row[1] == UInt8(0) and draw.row[2] == UInt8(0)
        and draw.row[3] == UInt8(0) and draw.row[4] == UInt8(1) and draw.row[5] == UInt8(0),
        "level 1 draws the combination its own level made",
    )
    # the same level of a tree that holds one combination (persist slot 0,
    # column 2) and mints none: eligible are columns 0, 1 and 2: column 2
    draw.level_slots(2, 2, 1, none_live)
    draw.draw_level(1)
    require(
        draw.row[0] == UInt8(0) and draw.row[1] == UInt8(0) and draw.row[2] == UInt8(1)
        and draw.row[3] == UInt8(0) and draw.row[4] == UInt8(0) and draw.row[5] == UInt8(0),
        "a persist slot the tree holds is a candidate; an empty one is not",
    )
    # the CPU's form over one cell a column: every cell but the drawn
    # column's loses its gain, an empty slot's included
    var cell_feature: List[Int] = [0, 1, 2, 3, 4, 5]
    var gains: List[Float32] = [5.0, 9.0, 2.0, 8.0, 7.0, 6.0]
    draw.mask_level_gains(cell_feature, gains, 6, -FLOAT32_MAX)
    require(gains[2] == Float32(2.0), "the drawn column's gain stands")
    require(
        gains[0] == -FLOAT32_MAX and gains[1] == -FLOAT32_MAX and gains[3] == -FLOAT32_MAX
        and gains[4] == -FLOAT32_MAX and gains[5] == -FLOAT32_MAX,
        "every other column's gain is taken out",
    )


def test_tree_draw_over_categorical_columns() raises:
    # (lane w1089b) the once-a-tree draw over a layout of nine columns:
    # feature 0 numeric (column 0), feature 1 a categorical one of three CTR
    # columns, the first without borders (1, 2, 3), feature 2 numeric without
    # borders (4), feature 3 a one-hot column (5), then two persist slots (6,
    # 7) and the candidate slot of feature 1 (8)
    var folds: List[Int] = [4, 0, 15, 15, 0, 3, 15, 15, 15]
    var source: List[Int] = [0, 1, 1, 1, 2, 3, TREE_DRAW_PERSIST, TREE_DRAW_PERSIST, tree_slot_source(1)]
    var none = List[Int]()
    # three features have borders; the categorical one is there once
    var heads = tree_draw_heads(folds, source)
    require(len(heads) == 3 and heads[0] == 0 and heads[1] == 2 and heads[2] == 5, "one entry a feature with borders")
    require(len(tree_draw_heads(folds, none)) == 7, "without the features, every column with borders")
    # the categorical feature drawn: all its columns with borders, no slot
    var drawn = List[Int](length=9, fill=0)
    tree_draw_take(folds, source, 2, drawn)
    require(drawn[0] == 0 and drawn[1] == 0 and drawn[2] == 15 and drawn[3] == 15, "feature 1's columns together")
    require(drawn[4] == 0 and drawn[5] == 0 and drawn[6] == 0 and drawn[7] == 0 and drawn[8] == 0, "and nothing else")
    var left = tree_left_out(folds, drawn, source)
    require(left[0] and left[5], "the two other features with borders are left out")
    require(not left[1] and not left[2] and not left[3], "the drawn one is not")
    require(not left[4] and not left[6] and not left[7], "nor a feature outside the draw, nor a persist slot")
    require(not left[8], "the drawn feature's combinations are candidates")
    # the one-hot feature drawn: the categorical one's combinations go too
    var other = List[Int](length=9, fill=0)
    tree_draw_take(folds, source, 5, other)
    var left_other = tree_left_out(folds, other, source)
    require(other[5] == 3 and not left_other[5], "feature 3 is drawn")
    require(left_other[0] and left_other[2] and left_other[3] and left_other[8], "feature 1 and its slot are left out")
    # a level of that tree: base columns 0 .. 5, the slot of feature 1 live;
    # with every candidate drawn (rsm 1) the one column left is number 5
    var draw = TSplitDraw(9, 1.0, UInt64(0))
    var live: List[Bool] = [True]
    draw.leave_out(left_other^)
    draw.begin_tree(folds)
    draw.level_slots(6, 2, 0, live)
    draw.draw_level(0)
    for c in range(9):  # small-loop(nine columns)
        require((draw.row[c] != UInt8(0)) == (c == 5), "column " + String(c) + " at the level")


def test_split_draw_edges() raises:
    var folds: List[Int] = [3, 0, 2, 5]
    var whole = TSplitDraw(4, 0.9, UInt64(7))
    whole.begin_tree(folds)
    whole.draw(2, 5)  # K = floor(0.9 x 3 + 0.5) = 3 = the eligible features: no draw
    require(
        whole.row[0] == UInt8(1) and whole.row[1] == UInt8(0) and whole.row[2] == UInt8(1)
        and whole.row[3] == UInt8(1),
        "every feature with borders, and never the one without",
    )
    var some = TSplitDraw(4, 0.5, UInt64(7))
    some.begin_tree(folds)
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
    # a bounded leaf keeps its search value: both ends of the walker's pair
    refresh_walker_bounds(Float32(8.0), FLOAT32_MAX, Float32(30.0), wl, wu)
    require(wl == Float32(30.0) and wu == Float32(30.0), "30 above its lower bound 8 stays 30")
    refresh_walker_bounds(-FLOAT32_MAX, Float32(10.0), Float32(8.0), wl, wu)
    require(wl == Float32(8.0) and wu == Float32(8.0), "8 under its upper bound 10 stays 8")
    # a leaf with no bound is left to the walker
    refresh_walker_bounds(-FLOAT32_MAX, FLOAT32_MAX, Float32(5.0), wl, wu)
    require(wl == -FLOAT32_MAX and wu == FLOAT32_MAX, "no bound: open")
    # the guard: a value past its bound is held at the mid-point of the two, so two leaves that hold each
    # other's value as a bound never cross: 30 under an upper bound 8 goes to 19, 8 over a lower bound 30 to 19
    refresh_walker_bounds(-FLOAT32_MAX, Float32(8.0), Float32(30.0), wl, wu)
    require(wl == Float32(19.0) and wu == Float32(19.0), "(30 + 8) / 2 from above")
    refresh_walker_bounds(Float32(30.0), FLOAT32_MAX, Float32(8.0), wl, wu)
    require(wl == Float32(19.0) and wu == Float32(19.0), "(30 + 8) / 2 from below")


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
    # (an entry's node holds the bins first .. last of the candidate's feature)
    advanced_entry_sides(False, True, False, Float32(-20.0), 0, 0, 0, ll, lu, rl, ru)
    advanced_entry_sides(False, True, False, Float32(8.0), 1, 255, 0, ll, lu, rl, ru)
    require(ll == Float32(-20.0) and rl == Float32(8.0), "each side from the leaf next to it")
    require(lu == FLOAT32_MAX and ru == FLOAT32_MAX, "and no upper bound from lower entries")
    # an entry over every bin, and one ordered by the candidate's own feature, bound both sides
    advanced_entry_sides(True, True, False, Float32(40.0), 0, 255, 0, ll, lu, rl, ru)
    advanced_entry_sides(True, True, True, Float32(35.0), 10, 10, 0, ll, lu, rl, ru)
    require(lu == Float32(35.0) and ru == Float32(35.0), "both sides")
    # an entry the candidate does not read (its tag is another feature) bounds neither
    advanced_entry_sides(True, False, False, Float32(1.0), 0, 255, 0, ll, lu, rl, ru)
    require(lu == Float32(35.0) and ru == Float32(35.0), "an entry not read")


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
    # features c (0), a (1, increasing), b (2); the tree of identity.w1074.monotone-advanced in its order.
    # Nodes: the root 0; the split that makes leaf id r makes nodes 2 r - 1 (left) and 2 r (right)
    var sign: List[Int32] = [0, 1, 0]
    var hot: List[Bool] = [False, False, False]
    var adv = TAdvancedPlan(3, sign, hot)
    adv.split(0, 0, 0)  # the root on c: leaf 0 (node 1), leaf 1 (node 2)
    require(len(adv.entries[0]) == 0 and len(adv.entries[1]) == 0, "a free split makes no entry")
    adv.split(0, 1, 0)  # leaf 0 on a (increasing): L = leaf 0 (node 3), R = leaf 2 (node 4)
    var upper_by_a = 1 * 2 + ADVANCED_ENTRY_UPPER
    require(len(adv.entries[0]) == 3 and adv.entries[0][0] == 4, "L takes R's node as an entry")
    require(adv.entries[0][1] == upper_by_a and adv.entries[0][2] == 0, "from above, ordered by a, no tag")
    require(len(adv.entries[2]) == 3 and adv.entries[2][0] == 3 and adv.entries[2][1] == 1 * 2, "R takes L's, from below")
    adv.split(2, 2, 0)  # R on b: leaf 2 (node 5, b <= 0) and leaf 3 (node 6, b > 0)
    require(len(adv.entries[2]) == 3 and len(adv.entries[3]) == 3 and adv.entries[3][0] == 3, "both sides copy R's entry")
    require(adv.high_edge[5 * 3 + 2] == 0 and adv.low_edge[6 * 3 + 2] == 1, "the two boxes in b")
    require(adv.high_edge[6 * 3 + 2] == ADVANCED_NO_HIGH_EDGE, "the right side keeps the open end")
    require(len(adv.entries[0]) == 3 and adv.entries[0][0] == 4, "L still holds R as it stood (node 4)")
    # the split reaches L from above (TMonotonePlan: REFRESH_UPDATE_MAX): its upper entries are found again
    adv.refresh(0, True)
    require(len(adv.entries[0]) == 6, "R's two sides, each an entry")
    require(adv.entries[0][0] + adv.entries[0][3] == 5 + 6, "nodes 5 and 6")
    require(adv.entries[0][1] == upper_by_a and adv.entries[0][4] == upper_by_a, "from above, ordered by a")
    require(adv.entries[0][2] == 0 and adv.entries[0][5] == 0, "b is free: no tag")
    adv.split(0, 2, 0)  # L on b: leaf 0 (node 7, b <= 0) and leaf 4 (node 8, b > 0)
    require(len(adv.entries[0]) == 6 and len(adv.entries[4]) == 6, "both sides copy L's entries")
    # the end of the tree: every two leaves apart in a alone bound each other
    adv.final_pairs()
    require(len(adv.entries[1]) == 0, "the leaf of c = 1 is apart from the others in c, which is free")
    require(len(adv.entries[0]) == 3 and adv.entries[0][0] == 5 and adv.entries[0][1] == upper_by_a, "b = 0: L's under R's")
    require(len(adv.entries[2]) == 3 and adv.entries[2][0] == 7 and adv.entries[2][1] == 1 * 2, "and R's over L's")
    require(len(adv.entries[4]) == 3 and adv.entries[4][0] == 6, "b = 1: L's under R's")
    require(len(adv.entries[3]) == 3 and adv.entries[3][0] == 8, "and R's over L's")
    var refused = False
    try:
        adv.split(0, 2, 255)
    except:
        refused = True
    require(refused, "a threshold the one byte cannot hold is refused")


def test_advanced_walk_tags_the_less_binding_child() raises:
    # x (0) and g (1), both increasing. The root on x at 5; its right side on g at 3.
    var sign: List[Int32] = [1, 1]
    var hot: List[Bool] = [False, False]
    var adv = TAdvancedPlan(2, sign, hot)
    adv.split(0, 0, 5)  # leaf 0 (node 1, x <= 5), leaf 1 (node 2, x > 5)
    adv.split(1, 1, 3)  # leaf 1 (node 3, g <= 3), leaf 2 (node 4, g > 3)
    adv.refresh(0, True)
    # leaf 0 lies under both. For its upper bound the low side of g (node 3) binds more and every candidate
    # reads it; the high side (node 4) is read by a candidate on g only, whose thresholds it bounds apart
    require(len(adv.entries[0]) == 6, "two entries")
    var plain = 0 if adv.entries[0][2] == 0 else 3
    var tagged = 3 - plain
    require(adv.entries[0][plain] == 3 and adv.entries[0][plain + 2] == 0, "node 3, no tag")
    require(adv.entries[0][tagged] == 4 and adv.entries[0][tagged + 2] == 1 + 1, "node 4, tagged g")
    require(adv.entries[0][plain + 1] == 0 * 2 + ADVANCED_ENTRY_UPPER, "from above, ordered by x")
    # its lower entries: leaf 0 is on the low side of x, nothing bounds it from below
    adv.refresh(0, False)
    require(len(adv.entries[0]) == 6, "the upper entries stay, no lower one is found")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
