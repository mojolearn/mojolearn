# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The multi-output ExtraTrees classifier on the host column (lane trees-multi2, 2026-12-09): the ExtraTrees
builder's multi-output passes (extratrees/impl/decisiontree/batched_levelalgo: `node_feature_score_host` /
`_multi_cell_host`, `multi_gain_per_split`, `set_leaf_predictions_exact_host`'s per-output leaf) through
`fit_extra_trees_classifier_host_multi`, the body the host image's `_et_host_multi_fit` runs.

THE BINARY STUMP (hand-computed; trees_multi_et_fits module note): the two-output stump splits feature 0 with three
rows left (the mean over the outputs), leaves [1, 0, 1, 0] and [3/9, 6/9, 3/9, 6/9]; each output alone (the
one-output fit of its column) splits feature 1 (output 0) or feature 2 (output 1).

IDENTICAL COPIES. A two-output fit whose outputs are one column twice is, tree for tree, that column's one-output
forest with each leaf block twice: the key over both outputs is exactly twice the one-output key (the shift is 0 at
these row counts), so it ranks the same; the metric is the mean of two equal gains (exact); every output pure
exactly when the column is; each output's leaf the one-output leaf. A Gini bootstrap forest of three classes, and
an entropy forest without bootstrap with sample weights (the totals from output 0; the entropy key is the float
gain, whose mean of two equal values is exact).

The cases are independent fits across the host cores (`check_cases`), each with its own parallel builder.

    pixi run mojo run -I src src/checks/native_tests/trees_multi_output_et.mojo
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.trees_multi_et_fits import (
    et_stump_x, et_stump_y, et_config, et_codes_f32, same_et_copies, ET_STUMP_N, ET_STUMP_D,
)
from extratrees.host_estimator import fit_extra_trees_classifier_host_exact, fit_extra_trees_classifier_host_multi

comptime N = 64
comptime D = 4
comptime ET_CASES = 5


def _x_cm() -> List[Float32]:
    """Column-major N x D, a fixed hash of (row, column) in [0, 1)."""
    var x = List[Float32](length=N * D, fill=Float32(0))
    for i in range(N):  # small-loop(fixture staging)
        for j in range(D):  # small-loop(the features of one row)
            x[j * N + i] = Float32((i * 37 + j * 11 + i * j) % 61) / Float32(61)
    return x^


def _stump(output: Int) raises:
    var config = et_config(1, 1, False, False)
    var x = et_stump_x()
    var y = et_stump_y()
    if output < 0:
        var fit = fit_extra_trees_classifier_host_multi(x, y, Int32(ET_STUMP_N), Int32(ET_STUMP_D), Int32(2),
                                                        Int32(2), config)
        ref tree = fit.forest.trees[0]
        require(len(tree.sparsetree) == 3, "two-output ET stump: " + String(len(tree.sparsetree)) + " nodes, want 3")
        require(Int(tree.sparsetree[0].colid) == 0, "two-output ET stump: root feature "
                + String(Int(tree.sparsetree[0].colid)) + ", want 0 (the mean over the outputs)")
        var left = Int(tree.sparsetree[0].left_child_id)
        var want_left: List[Float32] = [1.0, 0.0, 1.0, 0.0]
        var three = Float32(3.0) / Float32(9.0)
        var six = Float32(6.0) / Float32(9.0)
        var want_right: List[Float32] = [three, six, three, six]
        for v in range(4):  # small-loop(the leaf's four values)
            require(bitcast[DType.uint32](tree.vector_leaf[left * 4 + v]) == bitcast[DType.uint32](want_left[v]),
                    "two-output ET stump: left leaf value " + String(v) + " is " + String(tree.vector_leaf[left * 4 + v]))
            require(bitcast[DType.uint32](tree.vector_leaf[(left + 1) * 4 + v]) == bitcast[DType.uint32](want_right[v]),
                    "two-output ET stump: right leaf value " + String(v) + " is "
                    + String(tree.vector_leaf[(left + 1) * 4 + v]))
    else:
        var labels = et_codes_f32(y, ET_STUMP_N, 2, output)
        var fit = fit_extra_trees_classifier_host_exact(x, labels, Int32(ET_STUMP_N), Int32(ET_STUMP_D), Int32(2),
                                                        config)
        var want = 1 if output == 0 else 2
        require(Int(fit.forest.trees[0].sparsetree[0].colid) == want, "output " + String(output) + " ET stump: root "
                + "feature " + String(Int(fit.forest.trees[0].sparsetree[0].colid)) + ", want " + String(want))
        _ = labels^
    _ = x^
    _ = y^


def _copies(weighted: Bool) raises:
    var x = _x_cm()
    var codes = List[Int32](length=N, fill=Int32(0))
    for i in range(N):  # small-loop(fixture labels: three classes of the first two features)
        var s = x[0 * N + i] + x[1 * N + i]
        codes[i] = Int32(0) if s < Float32(0.7) else (Int32(1) if s < Float32(1.3) else Int32(2))
    var copies = List[Int32](length=N * 2, fill=Int32(0))
    for i in range(N):  # small-loop(fixture staging: the column twice)
        copies[i * 2] = codes[i]
        copies[i * 2 + 1] = codes[i]
    var labels = et_codes_f32(codes, N, 1, 0)
    var weights = List[Float32]()
    var config = et_config(5, 6, weighted, not weighted)
    if weighted:
        weights = List[Float32](length=N, fill=Float32(1))
        for i in range(N):  # small-loop(fixture weights, not all one, none zero)
            weights[i] = Float32(1 + (i * 7) % 3)
    var single = fit_extra_trees_classifier_host_exact(x, labels, Int32(N), Int32(D), Int32(3), config, 0,
                                                       weights.copy())
    var multi = fit_extra_trees_classifier_host_multi(x, copies, Int32(N), Int32(D), Int32(2), Int32(3), config, 0,
                                                      weights.copy())
    same_et_copies(String("ET identical outputs (entropy, weighted)") if weighted
                   else String("ET identical outputs (gini, bootstrap)"), multi.forest, single.forest, 3)
    _ = x^
    _ = codes^
    _ = copies^
    _ = labels^
    _ = weights^


def et_case(unit: Int) raises:
    if unit == 0:
        _stump(-1)
    elif unit == 1:
        _stump(0)
    elif unit == 2:
        _stump(1)
    elif unit == 3:
        _copies(False)
    else:
        _copies(True)


def test_trees_multi_output_et() raises:
    check_cases("trees multi-output ExtraTrees", ET_CASES, et_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
