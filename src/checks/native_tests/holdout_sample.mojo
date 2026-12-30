# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SAMPLE FORM OF THE HOLD-OUT SPLIT (model_selection/holdout_split.mojo `holdout_mask(sample=True)`; audit w1068a): the 10,000
training rows a scorer reads of a larger HistGradientBoosting fit, on a handful of rows: the draw is the same at every
size, and a fit of more than 10,000 rows would decide nothing more.

Cases (one row each, run across the host cores by `check_cases`):
  0 four of ten rows with the class counts 5, 3, 2: `_approximate_mode`'s shares 2.0, 1.2, 0.8, floors 2, 1, 0, the row
    left to the largest remainder, the last class: 2, 1, 1. Fail-proof: leave `quota` the split's own (3, 1, 0).
  1 five of ten with the counts 8, 1, 1: 4.0, 0.5, 0.5, the row left to the lower code of the equal remainders: 4, 1, 0.
    The split of the same rows is refused (a class of one row); the sample has no such rule. Fail-proof: drop
    `and not sample` of the class-of-one test.
  2 a regressor's (no codes): exactly four of ten, the same rows for the same seed.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from model_selection.holdout_split import holdout_mask

comptime CASES = 3


def _drawn(codes: List[Int32], count: Int, classes: Int) raises -> List[Int]:
    """The sampled rows of each class."""
    var mask = holdout_mask(len(codes), count, Int(codes.unsafe_ptr()), classes, UInt64(7), sample=True)
    var drawn = List[Int](length=classes, fill=0)
    for i in range(len(codes)):  # small-loop(fixture)
        if mask[i] != 0:
            drawn[Int(codes[i])] += 1
    return drawn^


def check_shares() raises:
    var codes: List[Int32] = [0, 1, 0, 2, 0, 1, 0, 2, 0, 1]
    var drawn = _drawn(codes, 4, 3)
    require(drawn[0] == 2 and drawn[1] == 1 and drawn[2] == 1, "4 of (5, 3, 2) is 2, 1, 1")


def check_class_of_one() raises:
    var codes: List[Int32] = [0, 0, 0, 1, 0, 0, 2, 0, 0, 0]
    var drawn = _drawn(codes, 5, 3)
    require(drawn[0] == 4 and drawn[1] == 1 and drawn[2] == 0, "5 of (8, 1, 1) is 4, 1, 0")
    var words = String("")
    try:
        _ = holdout_mask(len(codes), 5, Int(codes.unsafe_ptr()), 3, UInt64(7))
    except refused:
        words = String(refused)
    require("have only 1 member" in words, "the split of a class of one row is refused: " + words)
    _ = len(codes)


def check_plain() raises:
    var first = holdout_mask(10, 4, 0, 1, UInt64(7), sample=True)
    var again = holdout_mask(10, 4, 0, 1, UInt64(7), sample=True)
    var drawn = 0
    for i in range(10):  # small-loop(fixture)
        drawn += Int(first[i])
        require(first[i] == again[i], "the same seed draws the same rows")
    require(drawn == 4, "four rows are drawn")


def test_holdout_sample() raises:
    def run_case(which: Int) raises:
        if which == 0:
            check_shares()
        elif which == 1:
            check_class_of_one()
        else:
            check_plain()
    check_cases("holdout_sample", CASES, run_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
