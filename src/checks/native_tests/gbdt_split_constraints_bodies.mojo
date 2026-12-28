# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The boosting split-constraint bodies against known values (lane
gbdt-constraints-3, 2026-11-29).

GPU-free: the bodies under test are the ones the device kernels and the CPU
column both call, so known values here bind both columns.

- `soft_threshold_l1`, `clamp_leaf_value`, `constrained_leaf_value`,
  `add_leaf_gain_at_weight` (`leafwise_score_body.mojo`): the L1 threshold,
  the step limit and the bounds in XGBoost's `CalcWeight` order, and the
  gain at a weight (XGBoost v3.4's `CalcGainGivenWeight`, raw sum) reducing
  to `T^2 / (W + l2)` at the unclamped optimum; three HAND-COMPUTED cases
  where a clamp makes XGBoost's and LightGBM's gain forms differ (lane
  gbdt-constraints-5; the body must give XGBoost's);
- `monotone_sign_word`, `monotone_split_admissible`,
  `monotone_child_bounds`: the order test on ordered and one-hot columns
  and the mid-point bounds;
- `monotone_gain_factor`: LightGBM's three branches at exact points;
- `TAllowedRows.child_row`: XGBoost's documented interaction rule (the
  union over the path) on a three-group spec and on its tutorial's example;
- `ns_variant_for`, `TSplitConstraints.check`'s refusals and the one fit
  admission body `check_fit`;
- the host walk's two passes (`gbdt_oracle_constrained._l1_direction`,
  `_constrain_point`).

Every case is a handful of scalars; nothing to split across cores.
"""
from std.testing import TestSuite

from checks.native_tests.testsuite_cases import require
from gbdt.host.gbdt_oracle_constrained import _constrain_point, _l1_direction
from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import (
    add_leaf_gain_at_weight,
    bounded_candidate_gain,
    bounded_child_masses,
    bounded_parent_score,
    clamp_leaf_value,
    constrained_leaf_value,
    monotone_child_bounds,
    monotone_gain_factor,
    monotone_sign_word,
    monotone_split_admissible,
    rows_plane_bound,
    rows_plane_quantum,
    soft_threshold_l1,
)
from gbdt.methods.greedy_subsets_searcher.structure_searcher_options import (
    NS_VARIANT_CONSTRAINED,
    NS_VARIANT_DRAWN,
    NS_VARIANT_DRAWN_CONSTRAINED,
    NS_VARIANT_HESSIAN_GUARD,
    NS_VARIANT_PLAIN,
    TAllowedRows,
    TSplitConstraints,
    ns_variant_for,
)
from gbdt.methods.score_calcer_body import FLOAT32_MAX
from gbdt.options.catboost_options import SCORE_FUNCTION_COSINE, SCORE_FUNCTION_L2
# lane w1070: the category-set split's one body
from gbdt.methods.greedy_subsets_searcher.set_split_body import (
    set_beats_ordered,
    set_candidate_gain,
    set_candidate_holds,
    set_category_enters,
    set_category_key,
    set_left_count,
    set_missing_code,
    set_right_count,
    set_route_unseen,
    set_sorts_before,
    set_support_bound,
    set_support_factor,
)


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


def test_constrained_value_and_gain_at_weight() raises:
    # sum 6, alpha 2, weight 3, l2 1: T = 4, value = 4 / 4 = 1. XGBoost's CalcGainGivenWeight with the
    # RAW sum: 2 * 6 * 1 - 4 * 1 - 2 * 2 * 1 = 4, which is T^2 / (W + l2) at the unclamped optimum.
    var t = soft_threshold_l1(Float32(6.0), Float32(2.0))
    var v = constrained_leaf_value[SCORE_FUNCTION_L2, False](
        t, Float32(3.0), Float32(1.0), Float32(0.0), -FLOAT32_MAX, FLOAT32_MAX
    )
    require(v == Float32(1.0), "the L2 value at the optimum")
    var score = Float32(0.0)
    var denum = Float32(1e-10)
    add_leaf_gain_at_weight[SCORE_FUNCTION_L2](
        Float32(6.0), Float32(3.0), Float32(1.0), Float32(2.0), v, score, denum
    )
    require(close(score, 4.0, 1e-6), "2 S v - (W + l2) v^2 - 2 alpha |v| at the optimum is T^2 / (W + l2)")
    # held at 0.5 by an upper bound: 2 * 6 * 0.5 - 4 * 0.25 - 2 * 2 * 0.5 = 3
    var held = constrained_leaf_value[SCORE_FUNCTION_L2, False](
        t, Float32(3.0), Float32(1.0), Float32(0.0), -FLOAT32_MAX, Float32(0.5)
    )
    require(held == Float32(0.5), "the L2 value under an upper bound")
    var score_held = Float32(0.0)
    add_leaf_gain_at_weight[SCORE_FUNCTION_L2](
        Float32(6.0), Float32(3.0), Float32(1.0), Float32(2.0), held, score_held, denum
    )
    require(close(score_held, 3.0, 1e-6), "the gain at a bound is below the optimum's")
    # an empty leaf takes 0, then its bounds
    var empty = constrained_leaf_value[SCORE_FUNCTION_L2, False](
        Float32(1.0), Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.25), Float32(1.0)
    )
    require(empty == Float32(0.25), "an empty leaf is clamped to its bounds")


def test_gain_where_the_two_libraries_differ() raises:
    # HAND-COMPUTED, every number exact in binary. XGBoost v3.4 CalcGainGivenWeight
    # (-(2 G w + (H + lambda) w^2 + 2 alpha |w|), raw G; ours with S = -G) against LightGBM's
    # GetLeafGainGivenOutput (-(2 T(G) w + (H + l2) w^2), thresholded G). They differ when a clamp
    # moves the weight off zero while |S| <= alpha, or across zero. The body must give XGBoost's.
    #
    # Case A: S = 0.25, W = 1, l2 = 0, alpha = 0.5. T(S) = 0, so the free weight is 0; a lower bound
    # of 0.5 moves it to 0.5.
    #   XGBoost:  2 * 0.25 * 0.5 - 1 * 0.25 - 2 * 0.5 * 0.5 = 0.25 - 0.25 - 0.5 = -0.5
    #   LightGBM: 2 * 0    * 0.5 - 1 * 0.25                 = -0.25
    var ta = soft_threshold_l1(Float32(0.25), Float32(0.5))
    require(ta == Float32(0.0), "case A: the sum is inside the threshold")
    var va = constrained_leaf_value[SCORE_FUNCTION_L2, False](
        ta, Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.5), FLOAT32_MAX
    )
    require(va == Float32(0.5), "case A: the bound moves the weight off zero")
    var ga = Float32(0.0)
    var da = Float32(1e-10)
    add_leaf_gain_at_weight[SCORE_FUNCTION_L2](
        Float32(0.25), Float32(1.0), Float32(0.0), Float32(0.5), va, ga, da
    )
    require(ga == Float32(-0.5), "case A: XGBoost's gain is -0.5 (LightGBM's form gives -0.25)")
    # Case B: S = -1, W = 2, l2 = 0, alpha = 0.5. T(S) = -0.5, free weight -0.25; a lower bound of
    # 0.5 moves it across zero to 0.5.
    #   XGBoost:  2 * (-1)   * 0.5 - 2 * 0.25 - 2 * 0.5 * 0.5 = -1 - 0.5 - 0.5 = -2
    #   LightGBM: 2 * (-0.5) * 0.5 - 2 * 0.25                 = -1
    var tb = soft_threshold_l1(Float32(-1.0), Float32(0.5))
    require(tb == Float32(-0.5), "case B: T(-1, 0.5)")
    var vb = constrained_leaf_value[SCORE_FUNCTION_L2, False](
        tb, Float32(2.0), Float32(0.0), Float32(0.0), Float32(0.5), FLOAT32_MAX
    )
    require(vb == Float32(0.5), "case B: the bound moves the weight across zero")
    var gb = Float32(0.0)
    var db = Float32(1e-10)
    add_leaf_gain_at_weight[SCORE_FUNCTION_L2](
        Float32(-1.0), Float32(2.0), Float32(0.0), Float32(0.5), vb, gb, db
    )
    require(gb == Float32(-2.0), "case B: XGBoost's gain is -2 (LightGBM's form gives -1)")
    # Case C: the step limit, then the bound (XGBoost's CalcWeight order). S = 8, W = 1, l2 = 1,
    # alpha = 2: T = 6, free weight 3, max_delta_step 1 gives 1, an upper bound of 0.5 gives 0.5.
    #   gain: 2 * 8 * 0.5 - 2 * 0.25 - 2 * 2 * 0.5 = 8 - 0.5 - 2 = 5.5
    var vc = constrained_leaf_value[SCORE_FUNCTION_L2, False](
        soft_threshold_l1(Float32(8.0), Float32(2.0)), Float32(1.0), Float32(1.0), Float32(1.0),
        -FLOAT32_MAX, Float32(0.5),
    )
    require(vc == Float32(0.5), "case C: the step limit first, the bound last")
    var gc = Float32(0.0)
    var dc = Float32(1e-10)
    add_leaf_gain_at_weight[SCORE_FUNCTION_L2](
        Float32(8.0), Float32(1.0), Float32(1.0), Float32(2.0), vc, gc, dc
    )
    require(gc == Float32(5.5), "case C: the gain at the twice-clamped weight")
    # a step limit at or below 0 is no limit
    require(clamp_leaf_value(Float32(5.0), Float32(-1.0), -FLOAT32_MAX, FLOAT32_MAX) == Float32(5.0), "a negative max_delta_step is no limit")
    # the Cosine calcer's numerator is half that scale: S v - alpha |v|; case B gives -0.5 - 0.25
    var gk = Float32(0.0)
    var dk = Float32(0.0)
    add_leaf_gain_at_weight[SCORE_FUNCTION_COSINE](
        Float32(-1.0), Float32(2.0), Float32(0.0), Float32(0.5), Float32(0.5), gk, dk
    )
    require(gk == Float32(-0.75) and dk == Float32(0.5), "case B on the Cosine calcer: -0.75 over W v^2 = 0.5")
    # with alpha 0 the L1 term subtracts +0: the plain value form, bit for bit
    var g0 = Float32(0.0)
    var d0 = Float32(1e-10)
    add_leaf_gain_at_weight[SCORE_FUNCTION_L2](
        Float32(6.0), Float32(3.0), Float32(1.0), Float32(0.0), Float32(1.5), g0, d0
    )
    require(g0 == Float32(9.0), "alpha 0: 2 * 6 * 1.5 - 4 * 2.25 = 9")


def test_monotone_order_and_bounds() raises:
    require(monotone_split_admissible(Int32(1), Float32(0.1), Float32(0.2)), "increasing keeps left <= right")
    require(not monotone_split_admissible(Int32(1), Float32(0.3), Float32(0.2)), "increasing forbids left > right")
    require(monotone_split_admissible(Int32(-1), Float32(0.3), Float32(0.2)), "decreasing keeps left >= right")
    require(not monotone_split_admissible(Int32(-1), Float32(0.1), Float32(0.2)), "decreasing forbids left < right")
    require(monotone_split_admissible(Int32(0), Float32(0.3), Float32(0.2)), "a free feature is always admissible")
    require(monotone_split_admissible(Int32(1), Float32(0.2), Float32(0.2)), "equal sides keep the order (wleft <= wright)")
    # a one-hot column: the cell (first value) is the HIGH side, the matching category's rows
    require(monotone_sign_word(Int32(1), False) == Int32(1) and monotone_sign_word(Int32(-1), False) == Int32(-1), "an ordered column's word is its sign")
    require(monotone_sign_word(Int32(1), True) == Int32(2) and monotone_sign_word(Int32(-1), True) == Int32(-2), "a one-hot column's word is twice its sign")
    require(monotone_sign_word(Int32(0), True) == Int32(0), "a free one-hot column stays free")
    require(monotone_split_admissible(Int32(2), Float32(0.3), Float32(0.2)), "one-hot increasing: the category at or above the rest")
    require(not monotone_split_admissible(Int32(2), Float32(0.1), Float32(0.2)), "one-hot increasing forbids the category below the rest")
    require(monotone_split_admissible(Int32(-2), Float32(0.1), Float32(0.2)), "one-hot decreasing: the category at or below the rest")
    require(not monotone_split_admissible(Int32(-2), Float32(0.3), Float32(0.2)), "one-hot decreasing forbids the category above the rest")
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
    # a one-hot word: the cell's value comes first (0.75, the high side); the LEFT child is the rest
    monotone_child_bounds(Int32(2), Float32(0.75), Float32(0.25), Float32(-1.0), Float32(2.0), ll, lu, rl, ru)
    require(ll == Float32(-1.0) and lu == Float32(0.5), "one-hot increasing: the rest (left) at most the mid-point")
    require(rl == Float32(0.5) and ru == Float32(2.0), "one-hot increasing: the category (right) at least the mid-point")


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
    # the root (leaf 0) splits on feature 1: its children may use 0, 1, 2 (both groups hold 1)
    var r1 = rows.child_row(0, 1, spec)
    require(r1 == 1 and rows.row_of(0) == 1 and rows.row_of(1) == 1, "both children share the new row")
    require(rows.allowed[5 + 0] == UInt8(1) and rows.allowed[5 + 1] == UInt8(1) and rows.allowed[5 + 2] == UInt8(1), "features of the groups holding 1")
    require(rows.allowed[5 + 3] == UInt8(0) and rows.allowed[5 + 4] == UInt8(0), "features outside them are forbidden")
    # leaf 0 then splits on feature 0: the UNION over the path {1, 0} still holds 2 (XGBoost's
    # documented rule; its CPU code would drop group {1, 2} here)
    var r2 = rows.child_row(0, 0, spec)
    require(r2 == 2 and rows.row_of(0) == 2 and rows.row_of(2) == 2 and rows.row_of(1) == 1, "the split's children move, the sibling stays")
    require(rows.allowed[10 + 0] == UInt8(1) and rows.allowed[10 + 1] == UInt8(1) and rows.allowed[10 + 2] == UInt8(1), "the union over the path {1, 0} keeps feature 2")
    require(rows.allowed[10 + 3] == UInt8(0) and rows.allowed[10 + 4] == UInt8(0), "and still forbids 3 and 4")
    # a feature in no group: allowed at the root; below a split on it only the path's features
    rows.begin_tree()
    var r3 = rows.child_row(0, 4, spec)
    require(r3 == 1 and rows.allowed[5 + 4] == UInt8(1), "an ungrouped feature stays usable on its own path")
    require(rows.allowed[5 + 0] == UInt8(0) and rows.allowed[5 + 3] == UInt8(0), "and admits no other feature")
    # XGBoost's tutorial example: [[0, 1], [1, 3, 4]], splits on 0 then on 1 allow {0, 1, 3, 4}
    var doc = TSplitConstraints()
    var doc_offsets: List[Int] = [0, 2, 5]
    var doc_members: List[Int] = [0, 1, 1, 3, 4]
    doc.group_offsets = doc_offsets^
    doc.group_features = doc_members^
    doc.check(5)
    var doc_rows = TAllowedRows(5, 8, 2)
    var d1 = doc_rows.child_row(0, 0, doc)
    require(doc_rows.allowed[5 * d1 + 0] == UInt8(1) and doc_rows.allowed[5 * d1 + 1] == UInt8(1), "below a split on 0: its group {0, 1}")
    require(doc_rows.allowed[5 * d1 + 3] == UInt8(0) and doc_rows.allowed[5 * d1 + 2] == UInt8(0), "below a split on 0: not yet 3, never 2")
    var d2 = doc_rows.child_row(0, 1, doc)
    require(
        doc_rows.allowed[5 * d2 + 0] == UInt8(1) and doc_rows.allowed[5 * d2 + 1] == UInt8(1)
        and doc_rows.allowed[5 * d2 + 3] == UInt8(1) and doc_rows.allowed[5 * d2 + 4] == UInt8(1),
        "the tutorial's third layer: {0, 1, 3, 4}",
    )
    require(doc_rows.allowed[5 * d2 + 2] == UInt8(0), "feature 2 stays out")


def test_variant_and_refusals() raises:
    require(ns_variant_for(-1.0, False) == NS_VARIANT_PLAIN, "a plain fit")
    require(ns_variant_for(0.0, False) == NS_VARIANT_HESSIAN_GUARD, "min_child_hessian alone")
    require(ns_variant_for(-1.0, True) == NS_VARIANT_CONSTRAINED, "a constraint spec")
    require(ns_variant_for(2.0, True) == NS_VARIANT_CONSTRAINED, "a spec with min_child_hessian")
    require(ns_variant_for(-1.0, False, True) == NS_VARIANT_DRAWN, "a leaf's drawn rows counted")
    require(ns_variant_for(2.0, True, True) == NS_VARIANT_DRAWN_CONSTRAINED, "that count under a spec")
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


def test_bounded_search_by_hand() raises:
    # scikit-learn's bounded calcer (audit w1056a) on the left child of the verify test
    # identity.w1056a.hgb-monotone-binary: S = -1 and H = 1 over four rows, held under 1/2; the candidate puts S = -3/2
    # and H = 3/4 (three rows) on the low side, so the values are -2 and 2 -> 1/2 and the gain is
    # 3/2 x 2 + 1/2 x 1/2 - 1 = 9/4. Every number is exact in float32
    var parent = bounded_parent_score(Float32(-1.0), Float32(1.0), Float32(0.0), -FLOAT32_MAX, Float32(0.5), False)
    require(parent == Float32(1.0), "the node's own term S v")
    require(
        bounded_parent_score(Float32(-1.0), Float32(1.0), Float32(0.0), -FLOAT32_MAX, FLOAT32_MAX, True) == Float32(0.0),
        "the root's own term is 0",
    )
    var rejected = False
    var gain = bounded_candidate_gain(
        Float32(0.75), Float32(0.25), Float32(-1.5), Float32(-1.0), parent, Float32(0.0), -FLOAT32_MAX, Float32(0.5),
        Int32(0), rejected,
    )
    require(gain == Float32(2.25) and not rejected, "the linear gain at a bounded value")
    _ = bounded_candidate_gain(
        Float32(0.75), Float32(0.25), Float32(-1.5), Float32(-1.0), parent, Float32(0.0), -FLOAT32_MAX, Float32(0.5),
        Int32(-1), rejected,
    )
    require(rejected, "a rising split on a falling feature is not considered")
    # the rows' plane: 6 rows of 2^25 grid units hold 201326592, under 2^28; a side of one row is under a bound of two
    var quantum = rows_plane_quantum(6)
    require(quantum == Float32(33554432.0), "the largest power of two with 6 Q under 2^28")
    var bound = rows_plane_bound(Float32(2.0), quantum)
    var left = Float32(0.0)
    var right = Float32(0.0)
    require(
        bounded_child_masses(
            Float32(0.75), Float32(1.0), Float32(3.0), Float32(4.0), quantum, bound, left, right
        ),
        "one row on the high side is under min_samples_leaf 2",
    )
    require(
        not bounded_child_masses(
            Float32(0.5), Float32(1.0), Float32(2.0), Float32(4.0), quantum, bound, left, right
        ),
        "two rows a side are not",
    )
    require(left == Float32(0.5) and right == Float32(0.5), "the two sides' Hessians")


def test_fit_admission_is_one_body() raises:
    # `TSplitConstraints.check_fit`: the facts as Bools, the one body both columns call
    var signed = TSplitConstraints()
    var signs: List[Int32] = [1, 0, 0]
    signed.monotone = signs^
    signed.check_fit(3, True, True, True, False, True, True)
    var refused = 0
    try:
        signed.check_fit(3, False, True, True, False, True, True)
    except e:
        refused += 1  # the symmetric learner
    try:
        signed.check_fit(3, True, False, True, False, True, True)
    except e:
        refused += 1  # a loss that is not carried
    try:
        signed.check_fit(3, True, True, False, False, True, True)
    except e:
        refused += 1  # neither Newton nor Gradient leaves
    try:
        signed.check_fit(3, True, True, False, True, True, True)
    except e:
        refused += 1  # monotone with Gradient leaves
    try:
        signed.check_fit(3, True, True, True, False, False, True)
    except e:
        refused += 1  # monotone with a first-order score
    var l1 = TSplitConstraints()
    l1.reg_alpha = Float32(0.5)
    l1.check_fit(3, True, True, False, True, False, True)
    try:
        l1.check_fit(3, True, True, True, False, True, False)
    except e:
        refused += 1  # reg_alpha with more than one leaf iteration
    require(refused == 6, "six fits refused by the one admission body, got " + String(refused))
    # max_delta_step at or below 0 is no limit, not a malformed spec
    var no_limit = TSplitConstraints()
    no_limit.max_delta_step = Float32(-1.0)
    no_limit.check_fit(3, True, True, True, False, False, True)


def test_set_split_body_by_hand() raises:
    # (lane w1070) the category-set split's statements on the root of the verify test
    # identity.w1070.hgb-categorical-set: thirty rows, three categories of ten rows with S = -50, 70, -20 and H = 10
    # each. Every number is exact in float32. The rows plane holds Q a row at the scale 1: Q is the largest power of
    # two with 30 Q under 2^28, 2^23
    var quantum = rows_plane_quantum(30)
    require(quantum == Float32(8388608.0), "the largest power of two with 30 Q under 2^28")
    var support = set_support_bound(quantum)
    require(support == Float32(83886080.0), "ten rows' worth of the quantum")
    var part_rows = Float32(30.0) * quantum
    var factor = set_support_factor(part_rows, Float32(1.0), Float32(30.0))
    require(factor == quantum, "n / H is Q where a row's Hessian is 1")
    require(set_support_factor(part_rows, Float32(1.0), Float32(0.0)) == Float32(0.0), "a node without Hessian")
    require(set_category_enters(Float32(10.0), factor, support), "ten rows enter")
    require(not set_category_enters(Float32(9.0), factor, support), "nine rows do not")
    require(not set_category_enters(Float32(0.0), factor, support), "an empty category does not")
    # the keys S / (H + 10), and the order: the larger key first, equal keys by code
    require(set_category_key(Float32(70.0), Float32(10.0)) == Float32(3.5), "the key of category 1")
    require(set_category_key(Float32(-50.0), Float32(10.0)) == Float32(-2.5), "the key of category 0")
    require(set_category_key(Float32(-66.0), Float32(30.0)) == Float32(-1.65), "the constant is added to the Hessian")
    require(set_sorts_before(Float32(3.5), 1, Float32(-1.0), 2), "the larger key stands first")
    require(not set_sorts_before(Float32(-2.5), 0, Float32(-1.0), 2), "the smaller key does not")
    require(set_sorts_before(Float32(1.0), 0, Float32(1.0), 1), "equal keys: the lower code first")
    require(not set_sorts_before(Float32(1.0), 1, Float32(1.0), 0), "equal keys: the higher code after")
    # the candidates of an order of m categories: (m + 1) // 2 prefixes, then (m + 1) // 2 - 1 suffixes
    require(set_left_count(2) == 1 and set_right_count(2) == 0, "two categories: one candidate")
    require(set_left_count(3) == 2 and set_right_count(3) == 1, "three categories")
    require(set_left_count(4) == 2 and set_right_count(4) == 1, "four categories")
    require(set_left_count(5) == 3 and set_right_count(5) == 2, "five categories")
    require(set_candidate_holds(1, 4, 0) and set_candidate_holds(1, 4, 1), "the prefix of two holds places 0 and 1")
    require(not set_candidate_holds(1, 4, 2), "and not place 2")
    require(set_candidate_holds(2, 4, 3) and not set_candidate_holds(2, 4, 2), "the suffix of one holds the last place")
    # the candidate {1}: S = 70 over ten rows against -70 over twenty: 70 x 7 + 70 x 3.5 = 735
    var rows_bound = rows_plane_bound(Float32(1.0), quantum)
    var rejected = False
    var gain = set_candidate_gain(
        Float32(10.0), Float32(10.0) * quantum, Float32(70.0), Float32(30.0), Float32(0.0), part_rows, Float32(1.0),
        rows_bound, Float32(0.0), Float32(0.0), -FLOAT32_MAX, FLOAT32_MAX, rejected,
    )
    require(gain == Float32(735.0) and not rejected, "the gain of the set {1}")
    # {1, 2}: S = 50 over twenty rows against -50 over ten: 50 x 2.5 + 50 x 5 = 375
    gain = set_candidate_gain(
        Float32(20.0), Float32(20.0) * quantum, Float32(50.0), Float32(30.0), Float32(0.0), part_rows, Float32(1.0),
        rows_bound, Float32(0.0), Float32(0.0), -FLOAT32_MAX, FLOAT32_MAX, rejected,
    )
    require(gain == Float32(375.0) and not rejected, "the gain of the set {1, 2}")
    # min_samples_leaf 11: the ten rows of {1} are too few
    _ = set_candidate_gain(
        Float32(10.0), Float32(10.0) * quantum, Float32(70.0), Float32(30.0), Float32(0.0), part_rows, Float32(1.0),
        rows_plane_bound(Float32(11.0), quantum), Float32(0.0), Float32(0.0), -FLOAT32_MAX, FLOAT32_MAX, rejected,
    )
    require(rejected, "a side of ten rows is under min_samples_leaf 11")
    # against an ordered split: the larger gain, the set on a tie (scikit-learn's categorical columns come first)
    require(set_beats_ordered(Float32(5.0), True, Float32(5.0)), "a tie goes to the set")
    require(not set_beats_ordered(Float32(4.0), True, Float32(5.0)), "a smaller gain does not")
    require(set_beats_ordered(Float32(-1.0), False, Float32(0.0)), "a leaf without an ordered candidate")
    # the missing word, and where an unseen category goes
    require(set_missing_code(Int32(3)) == 3 and set_missing_code(Int32(-1)) == -1 and set_missing_code(Int32(-5)) == 3,
            "the missing code of the three forms")
    require(set_route_unseen(Int32(3), True, False), "missing in the training rows and in the set: left")
    require(not set_route_unseen(Int32(3), False, True), "missing in the training rows, not in the set: right")
    require(set_route_unseen(Int32(-1), False, True), "no missing value: the child of more rows")
    require(not set_route_unseen(Int32(-1), False, False), "equal children: right")
    require(not set_route_unseen(Int32(-5), True, False), "missing among other rows only: the child of more rows")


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
