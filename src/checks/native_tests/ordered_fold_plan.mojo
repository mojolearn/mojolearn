# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What GradientBoosting's fold_len_multiplier and fold_permutation_block decide (lane w1373): the folds of an Ordered fit and
the block its permutations move. Both are whole numbers worked by hand from CatBoost's definitions; the values of a fit they
move depend on the permutation drawn, so no answer of a fit is worked here. The host column's folds are read
(gbdt/host/gbdt_oracle_ordered.mojo `_ordered_folds`); the block size is one function for both columns
(gbdt/data/ordered_plan.mojo).

THE FOLDS are pairs: the rows that estimate, then the end of the rows scored behind them. A boundary asked at row r is the
next one, r + 1, and none passes the last row. The first fold estimates on the boundary of row 1, two rows; each end is the
boundary of the rows before it times the multiplier.

Fail-proof edits: grow the folds by 2.0 instead of `growth_rate` (case 2); return 64 instead of `suggested` (case 4).
"""
from std.testing import TestSuite, assert_equal
from gbdt.data.ordered_plan import ordered_permutation_block_size
from gbdt.host.gbdt_oracle_ordered import _ordered_folds


def _folds_are(multiplier: Float64, want: List[Int]) raises:
    """The folds of ten rows."""
    var got = _ordered_folds(10, multiplier, 100)
    assert_equal(len(got), len(want))
    for i in range(len(want)):
        assert_equal(got[i], want[i])


def test_folds_double() raises:
    """Case 1: the multiplier 2: two rows, scored to 2 x 2 + 1; five rows, scored to the end."""
    var want: List[Int] = [2, 5, 5, 10]
    _folds_are(2.0, want)


def test_folds_of_another_multiplier() raises:
    """Case 2: the multiplier 3: two rows, scored to 2 x 3 + 1; seven rows, to the end. At 20 one fold holds them all."""
    var three: List[Int] = [2, 7, 7, 10]
    _folds_are(3.0, three)
    var twenty: List[Int] = [2, 10]
    _folds_are(20.0, twenty)


def test_small_fits_move_single_rows() raises:
    """Case 3: below 50000 rows a permutation moves single rows, whatever the block asked."""
    assert_equal(ordered_permutation_block_size(49999, 0), 1)
    assert_equal(ordered_permutation_block_size(49999, 8), 1)


def test_block_of_a_large_fit() raises:
    """Case 4: from 50000 rows 64 unless given, a given one the next power of two."""
    assert_equal(ordered_permutation_block_size(50000, 0), 64)
    assert_equal(ordered_permutation_block_size(50000, 5), 8)
    assert_equal(ordered_permutation_block_size(50000, 1), 1)
    assert_equal(ordered_permutation_block_size(50000, 256), 256)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
