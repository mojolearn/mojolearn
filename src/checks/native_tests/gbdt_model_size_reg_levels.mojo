# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CatBoost's model_size_reg, the weights a level scores its category statistics at (gbdt/methods/model_size_reg.mojo):
the two counts, a statistic the tree already split on, a level that drew only some statistics, and the model's marks.

Worked by hand. The fit of Q23 of w1089/probes3.txt: column 0 a statistic of a feature of 4 categories, column 1 one of a
feature of 8, column 2 a float column. A level that holds both statistics has the most 8: column 0 scores at
(1 + 4 / 8) ^ -r and column 1 at (1 + 8 / 8) ^ -r; at r = 1 these are 1 / 1.5 = 0.6666667 and 0.5. CatBoost 1.2.10 printed
the float split (L2 score 299.52) taken in place of the first statistic's (442.46) from model_size_reg 0.96875 and not at
0.9375: 1.5 ^ -0.9375 = exp(-0.3801235) = 0.683777 keeps 302.54, 1.5 ^ -0.96875 = exp(-0.3927943) = 0.675168 keeps 298.73.
A level that drew column 0 and not column 1 has the most 4: column 0 scores at (1 + 4 / 4) ^ -1 = 0.5."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from gbdt.methods.model_size_reg import TModelSizeReg, model_size_weight


def _state(reg: Float64) raises -> TModelSizeReg:
    var columns: List[Int] = [0, 1]
    var features: List[Int] = [0, 1]
    var kinds: List[Int] = [0, 0]
    var uniques: List[Int] = [4, 8]
    return TModelSizeReg(reg, 3, columns, features, kinds, uniques)


def _near(got: Float32, want: Float32, tolerance: Float32) -> Bool:
    var d = got - want
    if d < Float32(0.0):
        d = -d
    return d <= tolerance


def test_the_two_counts() raises:
    var folds: List[Int] = [1, 1, 1]
    var every = List[UInt8]()
    var s = _state(1.0)
    s.begin_tree(2)
    s.stage_level(0, folds, every)
    require(_near(s.level_weight(0, 0), Float32(0.6666667), Float32(1e-6)), "4 categories at a most of 8: 1 / 1.5")
    require(_near(s.level_weight(0, 1), Float32(0.5), Float32(1e-6)), "8 categories at a most of 8: 1 / 2")
    require(s.level_weight(0, 2) == Float32(1.0), "a float column scores at 1")
    # CatBoost's printed flip (Q23): between 0.9375 and 0.96875
    var kept = model_size_weight(4, 8, 0.9375)
    var lost = model_size_weight(4, 8, 0.96875)
    require(_near(kept, Float32(0.683777), Float32(2e-5)), "1.5 ^ -0.9375")
    require(_near(lost, Float32(0.675168), Float32(2e-5)), "1.5 ^ -0.96875")
    require(kept * Float32(442.46) > Float32(299.52), "the statistic is taken at 0.9375")
    require(lost * Float32(442.46) < Float32(299.52), "the float split is taken at 0.96875")


def test_a_statistic_the_tree_split_on() raises:
    var folds: List[Int] = [1, 1, 1]
    var every = List[UInt8]()
    var s = _state(1.0)
    s.begin_tree(2)
    s.stage_level(0, folds, every)
    s.mark_level(0)
    s.stage_level(1, folds, every)
    require(s.level_weight(1, 0) == Float32(1.0), "the first level's statistic scores at 1 at the second")
    require(_near(s.level_weight(1, 1), Float32(0.5), Float32(1e-6)), "the other statistic keeps its weight")
    # the tree kept no split: its mark does not outlive it
    s.begin_tree(2)
    s.stage_level(0, folds, every)
    require(_near(s.level_weight(0, 0), Float32(0.6666667), Float32(1e-6)), "a tree's mark ends with the tree")
    # a tree kept the split: every later tree scores it at 1
    var grown: List[Int] = [0]
    require(s.mark_columns(grown), "the kept split marks its statistic")
    s.begin_tree(2)
    s.stage_level(0, folds, every)
    require(s.level_weight(0, 0) == Float32(1.0), "a statistic of the model scores at 1")
    require(_near(s.level_weight(0, 1), Float32(0.5), Float32(1e-6)), "the unused one keeps its weight")


def test_the_most_of_what_a_level_holds() raises:
    var folds: List[Int] = [1, 1, 1]
    var drawn: List[UInt8] = [1, 0, 1]
    var s = _state(1.0)
    s.begin_tree(1)
    s.stage_level(0, folds, drawn)
    require(_near(s.level_weight(0, 0), Float32(0.5), Float32(1e-6)), "alone at its level: (1 + 4 / 4) ^ -1")
    # a tree that left the second statistic's column out (no borders in its layout)
    var kept_folds: List[Int] = [1, 0, 1]
    var every = List[UInt8]()
    s.begin_tree(1)
    s.stage_level(0, kept_folds, every)
    require(_near(s.level_weight(0, 0), Float32(0.5), Float32(1e-6)), "the tree's own draw counts the same way")


def test_a_level_with_combinations() raises:
    # Q24 of w1089/probes3.txt: two features of 3 categories (columns 0 and 1), a float column (2), then the
    # combination slots: two persist slots (3, 4) and a candidate slot a feature (5, 6)
    var folds: List[Int] = [1, 1, 1, 1, 1, 1, 1]
    var every = List[UInt8]()
    var columns: List[Int] = [0, 1]
    var features: List[Int] = [0, 1]
    var kinds: List[Int] = [0, 0]
    var uniques: List[Int] = [3, 3]
    var s = TModelSizeReg(1.0, 7, columns, features, kinds, uniques)
    s.begin_tree(1)
    # the first level: no combination yet, the most is 3
    var none: List[Int] = [0, 0, 0, 0]
    var unused: List[Bool] = [False, False, False, False]
    s.stage_combined_level(folds, every, 3, none, unused)
    require(_near(s.level_weights[0], Float32(0.5), Float32(1e-6)), "(1 + 3 / 3) ^ -1 with no combination")
    require(s.level_weights[5] == Float32(1.0), "a slot that holds no column is weighed by nothing")
    # after a float split each feature's combination with it has 6 distinct values: a single feature's statistic
    # scores at (1 + 3 / 6) ^ -1, a combination at (1 + 6 / 6) ^ -1
    var six: List[Int] = [0, 0, 6, 6]
    s.stage_combined_level(folds, every, 3, six, unused)
    require(_near(s.level_weights[0], Float32(0.6666667), Float32(1e-6)), "3 distinct values at a most of 6: 1 / 1.5")
    require(_near(s.level_weights[5], Float32(0.5), Float32(1e-6)), "6 distinct values at a most of 6: 1 / 2")
    require(s.level_weights[2] == Float32(1.0), "a float column scores at 1")
    # a combination the model holds, and a statistic this tree split on, score at 1
    var held: List[Bool] = [False, False, True, False]
    s.mark_level(1)
    s.stage_combined_level(folds, every, 3, six, held)
    require(s.level_weights[5] == Float32(1.0), "a used combination scores at 1")
    require(s.level_weights[1] == Float32(1.0), "a statistic the tree split on scores at 1")
    require(_near(s.level_weights[6], Float32(0.5), Float32(1e-6)), "the unused combination keeps its weight")
    # a level that drew no combination counts the most of what it drew
    var drawn: List[UInt8] = [1, 1, 1, 0, 0, 0, 0]
    s.stage_combined_level(folds, drawn, 3, six, unused)
    require(_near(s.level_weights[0], Float32(0.5), Float32(1e-6)), "combinations not drawn do not count")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
