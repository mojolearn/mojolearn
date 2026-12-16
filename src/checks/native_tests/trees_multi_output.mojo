# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The multi-output tree classifier on the host column (lane trees-multioutput, 2026-12-09): scikit-learn's
DecisionTreeClassifier / RandomForestClassifier on a y of shape (n_samples, n_outputs), one tree per draw over
every output, the node's impurity the mean over the outputs of each output's Gini (or entropy), a leaf holding one
class distribution per output (ensemble/forest_multi_output.mojo, ensemble/host/rf_oracle.mojo MULTI).

THE STUMP (hand-computed; `trees_multi_fits.stump_x` / `stump_y`, 12 rows, features C, A, B, two binary outputs of
six rows each). Gini decrease of the candidate partitions (12 rows, parent Gini 0.5 for each output):
  feature A after 6 rows: output 0 left 5:1, right 1:5, decrease 0.2222; output 1 3:3 / 3:3, decrease 0;
  feature B after 6 rows: the mirror, output 1 0.2222, output 0 0;
  feature C after 3 rows: the three (0, 0) rows alone, each output's right side 3:6, decrease 0.1667 each;
  feature C after 4 rows: output 0 0.0625, output 1 0.25.
Every other partition decreases each output's Gini less (the generator of this check's numbers is in the lane's
RESULT; each is a ratio of small integers). So output 0 alone splits A after 6 rows (0.2222), output 1 alone splits C
after 4 rows (0.25), and the mean over the two outputs is largest for C after 3 rows (0.1667, against 0.1563 for C
after 4 and 0.1111 for A or B after 6): the summed rule picks a split neither output alone picks. Checked: the
two-output stump's root is feature 0 with three rows left, its left leaf [1, 0 | 1, 0] and its right leaf
[3/9, 6/9 | 3/9, 6/9] (float32 quotients); output 0's stump splits feature 1 with six rows left; output 1's stump
splits feature 0 with four rows left.

IDENTICAL COPIES. A two-output fit whose two outputs are the same column grows, tree for tree, the single-output
forest of that column: every split equal (offsets, colid, quesval bits, left child) and each output's leaf block
equal to the single-output leaf (bits). Each output's gain is the single-output body over its planes, so the two
are the same float; their sum is exactly twice it and the division by two exact: this pins "the mean over outputs"
to the single-output arithmetic. Run on a bootstrap forest (sqrt features, three classes) and on a weighted
decision tree (the weighted objective). Two copies only: a division by three is not exact, so three copies may move
a near tie.

THE CAPACITY. More class planes than the leaf holds is refused in words by the member's admission
(`multi_output_admit`), before any image; nothing grows with the number of outputs (per-output codes, no packed
joint code): 40 binary outputs are admitted and fit, and keep the summed rule's split.

The cases are independent fits across the host cores (`check_cases`), each with its own parallel builder.

    pixi run mojo run -I . checks/native_tests/trees_multi_output.mojo
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.py2mojo_forest_fits import RfSpec, rf_fit, Forest, INT32_MAX
from checks.native_tests.trees_multi_fits import (
    rf_fit_multi, stump_x, stump_y, one_output, STUMP_N, STUMP_D,
)
from ensemble.forest_multi_output import multi_output_admit, MULTI_OUTPUT_PLANES_MAX

comptime N = 64
comptime D = 4
comptime MULTI_CASES = 6


def _x() -> List[Float32]:
    """Row-major N x D, a fixed hash of (row, column) in [0, 1)."""
    var x = List[Float32](length=N * D, fill=Float32(0))
    for i in range(N):  # small-loop(fixture staging)
        for j in range(D):  # small-loop(the features of one row)
            x[i * D + j] = Float32((i * 37 + j * 11 + i * j) % 61) / Float32(61)
    return x^


def _codes3(x: List[Float32]) -> List[Int32]:
    """Three classes from the first two features."""
    var codes = List[Int32](length=N, fill=Int32(0))
    for i in range(N):  # small-loop(fixture labels)
        var s = x[i * D] + Float32(0.5) * x[i * D + 1]
        codes[i] = Int32(0) if s < Float32(0.5) else (Int32(1) if s < Float32(0.9) else Int32(2))
    return codes^


def _left_count(f: Forest, x: List[Float32], n: Int, d: Int) -> Int:
    """The rows of X the root of tree 0 sends left (x[col] <= quesval)."""
    var col = Int(f.colid[0])
    var count = 0
    for r in range(n):  # small-loop(the fixture rows)
        if x[r * d + col] <= f.quesval[0]:
            count += 1
    return count


def _stump(multi: Bool, output: Int) raises:
    var spec = RfSpec.decision_tree(True, 1)
    var x = stump_x()
    var y = stump_y()
    if multi:
        var f = rf_fit_multi(spec, x, STUMP_N, STUMP_D, y, 2, 2, List[Float32]())
        require(f.outputs == 4, "two-output stump: " + String(f.outputs) + " leaf values a node, want 4")
        require(len(f.colid) == 3, "two-output stump: " + String(len(f.colid)) + " nodes, want 3")
        require(Int(f.colid[0]) == 0, "two-output stump: root feature " + String(Int(f.colid[0]))
            + ", want 0 (the summed Gini's split, which neither output alone picks)")
        require(_left_count(f, x, STUMP_N, STUMP_D) == 3, "two-output stump: the root sends "
            + String(_left_count(f, x, STUMP_N, STUMP_D)) + " rows left, want 3")
        var left = Int(f.left[0])
        var third = Float32(3.0) / Float32(9.0)
        var two_thirds = Float32(6.0) / Float32(9.0)
        var want_left: List[Float32] = [1.0, 0.0, 1.0, 0.0]
        var want_right: List[Float32] = [third, two_thirds, third, two_thirds]
        for c in range(4):  # small-loop(the leaf's four values)
            require(bitcast[DType.uint32](f.leaves[left * 4 + c]) == bitcast[DType.uint32](want_left[c]),
                "two-output stump: left leaf value " + String(c) + " is " + String(f.leaves[left * 4 + c]))
            require(bitcast[DType.uint32](f.leaves[(left + 1) * 4 + c]) == bitcast[DType.uint32](want_right[c]),
                "two-output stump: right leaf value " + String(c) + " is " + String(f.leaves[(left + 1) * 4 + c]))
    else:
        var codes = one_output(y, STUMP_N, 2, output)
        var f = rf_fit(spec, x, STUMP_N, STUMP_D, codes, List[Float32](), 2, List[Float32]())
        var want_col = 1 if output == 0 else 0
        var want_left = 6 if output == 0 else 4
        require(Int(f.colid[0]) == want_col, "output " + String(output) + " stump: root feature "
            + String(Int(f.colid[0])) + ", want " + String(want_col))
        require(_left_count(f, x, STUMP_N, STUMP_D) == want_left, "output " + String(output) + " stump: the root "
            + "sends " + String(_left_count(f, x, STUMP_N, STUMP_D)) + " rows left, want " + String(want_left))
    _ = x^
    _ = y^


def _same_forest(label: String, multi: Forest, single: Forest, n_outputs: Int) raises:
    require(len(multi.offsets) == len(single.offsets), label + ": tree counts differ")
    for t in range(len(single.offsets)):  # small-loop(the trees)
        require(multi.offsets[t] == single.offsets[t], label + ": tree " + String(t) + " starts at another node")
    require(len(multi.colid) == len(single.colid), label + ": node counts differ")
    var k = single.outputs
    require(multi.outputs == n_outputs * k, label + ": " + String(multi.outputs) + " leaf values a node, want "
        + String(n_outputs * k))
    for j in range(len(single.colid)):  # small-loop(the nodes)
        require(multi.colid[j] == single.colid[j] and multi.left[j] == single.left[j]
                and bitcast[DType.uint32](multi.quesval[j]) == bitcast[DType.uint32](single.quesval[j]),
                label + ": node " + String(j) + " splits differently")
        for o in range(n_outputs):  # small-loop(the outputs of one leaf)
            for c in range(k):  # small-loop(one output's classes)
                require(bitcast[DType.uint32](multi.leaves[j * n_outputs * k + o * k + c])
                        == bitcast[DType.uint32](single.leaves[j * k + c]),
                        label + ": node " + String(j) + " output " + String(o) + " class " + String(c)
                        + " leaf value differs from the single-output leaf")


def _copies(weighted: Bool) raises:
    var x = _x()
    var codes = _codes3(x)
    var copies = List[Int32](length=N * 2, fill=Int32(0))
    for i in range(N):  # small-loop(fixture staging: the column twice)
        copies[i * 2] = codes[i]
        copies[i * 2 + 1] = codes[i]
    var weights = List[Float32]()
    var spec: RfSpec
    if weighted:
        spec = RfSpec.decision_tree(True, 6)
        weights = List[Float32](length=N, fill=Float32(1))
        for i in range(N):  # small-loop(fixture weights, not all one, none zero)
            weights[i] = Float32(1 + (i * 7) % 3)
    else:
        spec = RfSpec(True, 5, 7)
        spec.max_depth = 6
    var single = rf_fit(spec, x, N, D, codes, List[Float32](), 3, weights)
    var multi = rf_fit_multi(spec, x, N, D, copies, 2, 3, weights)
    _same_forest(String("identical copies (weighted tree)") if weighted else String("identical copies (forest)"),
                 multi, single, 2)
    _ = x^
    _ = codes^
    _ = copies^
    _ = weights^


def _capacity() raises:
    # the leaf's planes: n_outputs x the stride above MULTI_OUTPUT_PLANES_MAX
    var big: List[Int] = [MULTI_OUTPUT_PLANES_MAX // 2 + 1, 2]
    var refused = False
    try:
        _ = multi_output_admit(2, Int(big.unsafe_ptr()), String("RandomForestClassifier"))
    except e:
        refused = String(e).find("class values per leaf") >= 0
    require(refused, "a leaf of more class values than the builder holds was not refused in words")
    # no limit grows with the outputs (audit trees-multioutput: per-output codes, no packed joint code): 40 binary
    # outputs (2^40 joint labels) are admitted and fit; the stump's two outputs repeated 20 times each keep the
    # summed rule's split (feature 0, three rows left: its mean decrease 0.1667 against 0.1563 next)
    var many = List[Int](length=40, fill=2)
    var wide = multi_output_admit(40, Int(many.unsafe_ptr()), String("DecisionTreeClassifier"))
    require(wide.planes() == 80, "40 binary outputs: " + String(wide.planes()) + " planes, want 80")
    var sx = stump_x()
    var sy = stump_y()
    var y40 = List[Int32](length=STUMP_N * 40, fill=Int32(0))
    for r in range(STUMP_N):  # small-loop(fixture labels)
        for o in range(40):  # small-loop(the outputs of one row)
            y40[r * 40 + o] = sy[r * 2 + (o % 2)]
    var f40 = rf_fit_multi(RfSpec.decision_tree(True, 1), sx, STUMP_N, STUMP_D, y40, 40, 2, List[Float32]())
    require(f40.outputs == 80, "40-output stump: " + String(f40.outputs) + " leaf values a node, want 80")
    require(Int(f40.colid[0]) == 0 and _left_count(f40, sx, STUMP_N, STUMP_D) == 3,
        "40-output stump: root feature " + String(Int(f40.colid[0])) + ", want 0 with three rows left")
    _ = sx^
    _ = sy^
    _ = y40^
    # an admitted shape: counts 2 and 3, stride 3, planes 6, predict_proba's 5 columns
    var counts: List[Int] = [2, 3]
    var shape = multi_output_admit(2, Int(counts.unsafe_ptr()), String("RandomForestClassifier"))
    require(shape.stride == 3 and shape.planes() == 6 and shape.proba_cols() == 5, "the shape of counts [2, 3]")
    _ = big^
    _ = many^
    _ = counts^


def multi_case(unit: Int) raises:
    if unit == 0:
        _stump(True, 0)
    elif unit == 1:
        _stump(False, 0)
    elif unit == 2:
        _stump(False, 1)
    elif unit == 3:
        _copies(False)
    elif unit == 4:
        _copies(True)
    else:
        _capacity()


def test_trees_multi_output() raises:
    check_cases("trees multi-output", MULTI_CASES, multi_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
