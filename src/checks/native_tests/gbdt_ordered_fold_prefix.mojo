# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Ordered boosting estimates a fold's leaves on the fold's PREFIX, never on the rows it is scored on (audit w1084ba).

Eight rows, two binary features, RMSE, two trees of one split, learning rate 1, no L2, no start, one learn order. The
rows are laid out by their POSITION in the fit's learn order (`ordered_permutations`, the function both columns call),
so the arithmetic below holds whatever the order is. `y = 10 (2 A - 1) + e`:

    position   0    1    2    3     4     5      6     7
    A          0    1    0    1     0     1      0     1
    B          0    0    1    1     0     0      1     1
    e          1    1   -1   -1  -4.5   3.5   -3.5   4.5

BY HAND. Eight rows make the folds [0,1)|[1,2), [0,2)|[2,4), [0,4)|[4,8) (prefix | scored rows). A split's score is the
sum over the folds of (the prefix's mean on each side) x (the scored rows' sum there), over the root of the sum of
(scored rows) x (mean)^2; the greatest is taken, the lower feature on a tie.

Tree 1: A scores 758 / sqrt(602), B -101 / sqrt(85): A. The model's leaves are over all rows: -48 / 4 = -12 and 12.

Tree 2 reads each fold's cursor. The last fold's leaves are its prefix's means, -10 and 10, so its residuals are e; the
two smaller folds' prefixes hold one row a side at most, so their residuals there are 0 and they score 0. A: the prefix's
residuals 1 and -1 cancel on each side, so A scores 0. B: means 1 and -1 against sums -1 and 1: -2 / sqrt(4) = -1. A is
taken again. The model's residuals are 3, -1, 1, -3, -2.5, 1.5, -1.5, 2.5 by position: each side of A sums to 0, so the
second tree adds nothing and predict is -12 where A is 0 and 12 where A is 1.

THE FAULT ARM gbdt/sabotage/w1084b_ordered_whole_fold.patch estimates a fold's leaves on the whole fold. The last fold's
leaves are then -12 and 12 and its residuals the model's: A scores (2 x -4 - 2 x 4) = -16, with the middle fold's -2
over sqrt(16 + 2): -4.24; B stays -1. The second tree splits on B, whose sides' means are 1/4 and -1/4: predict is
-11.75, 12.25, -12.25 and 11.75 on (A, B) = (0, 0), (1, 0), (0, 1), (1, 1).

Every value is a multiple of a half and every mean exact, so the sums are exact on every column.
"""
from std.sys.compile import is_defined
from std.testing import TestSuite
from checks.native_tests.gbdt_public_fits import GbdtInputs, GbdtOpts, _DeviceFit, _HostFit, fit, predict
from checks.native_tests.testsuite_cases import require
from gbdt.data.ordered_plan import ordered_permutations
from gbdt.gbdt_entry import GbdtImage

comptime ROWS = 8


def _prefix_only[I: GbdtImage]() raises:
    var orders = ordered_permutations(ROWS, 1, 1, UInt64(0))
    var e: List[Float32] = [1.0, 1.0, -1.0, -1.0, -4.5, 3.5, -3.5, 4.5]
    var x = List[Float32](length=2 * ROWS, fill=Float32(0.0))
    var y = List[Float32](length=ROWS, fill=Float32(0.0))
    var seen = 0
    for position in range(ROWS):  # small-loop(the eight rows)
        var row = Int(orders[0][position])
        var a = position % 2
        x[row] = Float32(a)
        x[ROWS + row] = Float32((position // 2) % 2)
        y[row] = Float32(20 * a - 10) + e[position]
        seen |= 1 << row
    require(seen == (1 << ROWS) - 1, "the learn order is no permutation of the rows")
    var o = GbdtOpts(String("RMSE"), 2, 1)
    o.deterministic()
    o.boosting_type = "Ordered"
    o.permutation_count = 1
    o.learning_rate = 1.0
    o.l2_leaf_reg = 0.0
    o.leaf_method = "Newton"
    o.leaf_iterations = 1
    o.score_function = "Cosine"
    o.boost_from_average = 0
    var outcome = fit[I](o, GbdtInputs(x.copy(), ROWS, 2, y^))
    var got = predict(outcome.text, x, ROWS)
    for row in range(ROWS):  # small-loop(the eight rows)
        var want = Float32(12.0) if x[row] == Float32(1.0) else Float32(-12.0)
        require(abs(got[row] - want) <= Float32(1e-4),
                "row " + String(row) + ": predict " + String(got[row]) + ", by hand " + String(want))


def test_prefix_only() raises:
    comptime if is_defined["MOJOLEARN_COLUMN_CPU"]():
        _prefix_only[_HostFit]()
    else:
        _prefix_only[_DeviceFit]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
