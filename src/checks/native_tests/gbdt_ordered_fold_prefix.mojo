# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Ordered boosting estimates a fold's leaves on the fold's PREFIX, never on the rows it is scored on (audit w1084ba).

Eight rows, two binary features, RMSE, two trees of one split, learning rate 1, no L2, no start, one learn order. The
rows are laid out by their POSITION in the fit's learn order (`ordered_permutations`, the function both columns call),
so the arithmetic below holds whatever the order is. `y = 10 (2 A - 1) + e`:

    position   0    1    2    3    4    5    6    7
    A          0    1    0    0    0    1    1    1
    B          0    0    1    1    0    1    1    0
    e          0    1    4    2   -6   -4   -3    6
    y        -10   11   -6   -8  -16    6    7   16

BY HAND. Eight rows make the folds [0,2)|[2,5) and [0,5)|[5,8) (prefix | scored rows): CatBoost starts at one row, takes
the row after it as a prefix's end, doubles, and again takes the row after (gbdt/methods/dynamic_boosting_folds.mojo
`create_folds`). A split's score is the sum over the folds of (the prefix's mean on each side) x (the scored rows' sum
there), over the root of the sum of (scored rows) x (mean)^2; the greatest is taken, and a split whose every prefix mean is
0 is never taken (`cosine_cost`).

Tree 1: A's means are -10 and 11 in both folds, against sums -30 and 29: (300 + 319) / sqrt(300 + 363) = 24.0. B is
negative: A. The model's leaves are over all rows: -40 / 4 = -10 and 40 / 4 = 10.

Tree 2 reads each fold's cursor, whose leaves are its prefix's means, -10 and 11 in both. The first fold's prefix is left 0
and 0, and scores nothing. The second's is left 0, 0, 4, 2, -6: each side of A sums to 0, so A is not taken; B's means are
-2 and 3, so B is. The model's residuals are e: B's sides sum to 1 and -1, so its leaves are 1/4 and -1/4 and predict is
-9.75, 10.25, -10.25 and 9.75 on (A, B) = (0, 0), (1, 0), (0, 1), (1, 1).

THE FAULT ARM gbdt/sabotage/w1084b_ordered_whole_fold.patch estimates a fold's leaves on the whole fold. The second fold's
are then -10 and 10 and its residuals e: A's means are 0 and 1 against sums 0 and -1: -1 / sqrt(3) = -0.58; B's are -5/3
and 3 against 6 and -7: -31 / sqrt(20.8) = -6.8. The second tree splits on A, whose sides sum to 0 over all rows: predict is
-10 and 10.

Every value is whole and A's prefix sides hold four rows and one, so its means and their zero are exact on every column.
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
    var side_a: List[Int] = [0, 1, 0, 0, 0, 1, 1, 1]
    var side_b: List[Int] = [0, 0, 1, 1, 0, 1, 1, 0]
    var e: List[Float32] = [0.0, 1.0, 4.0, 2.0, -6.0, -4.0, -3.0, 6.0]
    var x = List[Float32](length=2 * ROWS, fill=Float32(0.0))
    var y = List[Float32](length=ROWS, fill=Float32(0.0))
    var seen = 0
    for position in range(ROWS):  # small-loop(the eight rows)
        var row = Int(orders[0][position])
        var a = side_a[position]
        x[row] = Float32(a)
        x[ROWS + row] = Float32(side_b[position])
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
        var want = Float32(20.0) * x[row] - Float32(9.75) - Float32(0.5) * x[ROWS + row]
        require(abs(got[row] - want) <= Float32(1e-4),
                "row " + String(row) + ": predict " + String(got[row]) + ", by hand " + String(want))


def test_prefix_only() raises:
    comptime if is_defined["MOJOLEARN_COLUMN_CPU"]():
        _prefix_only[_HostFit]()
    else:
        _prefix_only[_DeviceFit]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
