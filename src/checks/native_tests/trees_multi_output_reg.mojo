# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The multi-output tree REGRESSOR, the multi-output out-of-bag outputs and the per-output class weights on the host
column (lane trees-multi2, 2026-12-09; the classifier's checks are trees_multi_output.mojo).

THE REGRESSION STUMP (hand-computed). The classifier stump's two binary outputs as float32 targets
(`trees_multi_fits.stump_targets`): a 0 / 1 target's squared-error decrease is half its Gini decrease (with k ones
of n, n Var = k - k^2 / n and n Gini = 2 (k - k^2 / n)), so every candidate's per-output decrease is half the
classifier stump's: output 0 alone splits feature 1 after six rows (0.1111), output 1 alone feature 0 after four
(0.125), and the mean over the outputs is largest for feature 0 after three rows (0.0833, against 0.0781 next). The
two-output tree's root is feature 0 with three rows left; its left leaf [0, 0] (the three (0, 0) rows) and its
right leaf [6/9, 6/9] (float32 quotients: each output's label sum 6 over 9 rows; the label scale is a power of two,
so the dequantized sum is exactly 6).

IDENTICAL COPIES. A two-output fit whose targets are one column twice grows, tree for tree, that column's
single-output forest: each output's scale is the single fit's (`choose_scale` of the same magnitude and rows), each
output's gain the single-output body on the same plane, their sum exactly twice it and the halving exact; the leaf
the single leaf (bits). A bootstrap forest and a weighted tree (the weighted objective, the label scale sized by the
largest weight).

THE OUT-OF-BAG OUTPUTS. A bootstrap forest on two copies of one column: the multi-output OOB predictions are the
single-output ones in each output's column, and the score the single-output score (the regressor's uniform average
of two equal R^2 words: (r + r) / 2 = r exactly in binary64; the classifier's subset accuracy of two equal outputs is
the accuracy). The classifier's out-of-bag decision function is laid out rows x classes x outputs (scikit-learn's
(n, max_classes, n_outputs) in C order): each class's two words equal the single-output word.

THE CLASS WEIGHTS. `forest_class_rows_multi` over two outputs of 2 and 3 classes with dicts {0: 2, 1: 1} and
{0: 1, 1: 0.5, 2: 4}: each row's weight is the product of its two outputs' weights (every factor a power of two,
so each float32 product is exact); and 'balanced' on outputs whose classes are balanced is no factor at all (0).

The cases are independent fits across the host cores (`check_cases`), each with its own parallel builder.

    pixi run mojo run -I src src/checks/native_tests/trees_multi_output_reg.mojo
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.py2mojo_forest_fits import RfSpec, rf_fit, Forest
from checks.native_tests.trees_multi_fits import (
    rf_fit_multi_reg, rf_fit_oob, stump_x, stump_targets, STUMP_N, STUMP_D,
)
from core.class_weight_plan import ClassWeightInputs
from ensemble.forest_class_weight import forest_class_rows_multi

comptime N = 64
comptime D = 4
comptime REG_CASES = 7


def _x() -> List[Float32]:
    """Row-major N x D, a fixed hash of (row, column) in [0, 1)."""
    var x = List[Float32](length=N * D, fill=Float32(0))
    for i in range(N):  # small-loop(fixture staging)
        for j in range(D):  # small-loop(the features of one row)
            x[i * D + j] = Float32((i * 37 + j * 11 + i * j) % 61) / Float32(61)
    return x^


def _target(x: List[Float32]) -> List[Float32]:
    """A continuous target of the first two features, in the hundreds (a scale the label quantizer must hold)."""
    var y = List[Float32](length=N, fill=Float32(0))
    for i in range(N):  # small-loop(fixture targets)
        y[i] = Float32(100) * x[i * D] + Float32(37) * x[i * D + 1] * x[i * D + 2] + Float32(5)
    return y^


def _left_count(f: Forest, x: List[Float32], n: Int, d: Int) -> Int:
    var col = Int(f.colid[0])
    var count = 0
    for r in range(n):  # small-loop(the fixture rows)
        if x[r * d + col] <= f.quesval[0]:
            count += 1
    return count


def _reg_stump(multi: Bool, output: Int) raises:
    var spec = RfSpec.decision_tree(False, 1)
    var x = stump_x()
    var y = stump_targets()
    if multi:
        var f = rf_fit_multi_reg(spec, x, STUMP_N, STUMP_D, y, 2, List[Float32]())
        require(f.outputs == 2, "two-target stump: " + String(f.outputs) + " leaf values a node, want 2")
        require(len(f.colid) == 3, "two-target stump: " + String(len(f.colid)) + " nodes, want 3")
        require(Int(f.colid[0]) == 0 and _left_count(f, x, STUMP_N, STUMP_D) == 3,
            "two-target stump: root feature " + String(Int(f.colid[0])) + " with "
            + String(_left_count(f, x, STUMP_N, STUMP_D)) + " rows left, want feature 0 with 3 (the mean's split)")
        var left = Int(f.left[0])
        var right_value = Float32(6.0) / Float32(9.0)
        for o in range(2):  # small-loop(the two outputs)
            require(bitcast[DType.uint32](f.leaves[left * 2 + o]) == bitcast[DType.uint32](Float32(0)),
                "two-target stump: left leaf output " + String(o) + " is " + String(f.leaves[left * 2 + o]))
            require(bitcast[DType.uint32](f.leaves[(left + 1) * 2 + o]) == bitcast[DType.uint32](right_value),
                "two-target stump: right leaf output " + String(o) + " is " + String(f.leaves[(left + 1) * 2 + o]))
    else:
        var one = List[Float32](length=STUMP_N, fill=Float32(0))
        for r in range(STUMP_N):  # small-loop(fixture staging: one output's column)
            one[r] = y[r * 2 + output]
        var f = rf_fit(spec, x, STUMP_N, STUMP_D, List[Int32](), one, 0, List[Float32]())
        var want_col = 1 if output == 0 else 0
        var want_left = 6 if output == 0 else 4
        require(Int(f.colid[0]) == want_col and _left_count(f, x, STUMP_N, STUMP_D) == want_left,
            "target " + String(output) + " stump: root feature " + String(Int(f.colid[0])) + " with "
            + String(_left_count(f, x, STUMP_N, STUMP_D)) + " rows left, want feature " + String(want_col) + " with "
            + String(want_left))
    _ = x^
    _ = y^


def _same_reg_forest(label: String, multi: Forest, single: Forest) raises:
    require(len(multi.offsets) == len(single.offsets) and len(multi.colid) == len(single.colid),
            label + ": the forests' shapes differ")
    require(multi.outputs == 2 and single.outputs == 1, label + ": leaf widths " + String(multi.outputs) + " / "
            + String(single.outputs) + ", want 2 / 1")
    for t in range(len(single.offsets)):  # small-loop(the trees)
        require(multi.offsets[t] == single.offsets[t], label + ": tree " + String(t) + " starts at another node")
    for j in range(len(single.colid)):  # small-loop(the nodes)
        require(multi.colid[j] == single.colid[j] and multi.left[j] == single.left[j]
                and bitcast[DType.uint32](multi.quesval[j]) == bitcast[DType.uint32](single.quesval[j]),
                label + ": node " + String(j) + " splits differently")
        for o in range(2):  # small-loop(the two copies)
            require(bitcast[DType.uint32](multi.leaves[j * 2 + o]) == bitcast[DType.uint32](single.leaves[j]),
                    label + ": node " + String(j) + " output " + String(o) + " leaf differs from the single leaf")


def _reg_copies(weighted: Bool) raises:
    var x = _x()
    var y = _target(x)
    var copies = List[Float32](length=N * 2, fill=Float32(0))
    for i in range(N):  # small-loop(fixture staging: the column twice)
        copies[i * 2] = y[i]
        copies[i * 2 + 1] = y[i]
    var weights = List[Float32]()
    var spec: RfSpec
    if weighted:
        spec = RfSpec.decision_tree(False, 6)
        weights = List[Float32](length=N, fill=Float32(1))
        for i in range(N):  # small-loop(fixture weights, not all one, none zero)
            weights[i] = Float32(1 + (i * 7) % 3)
    else:
        spec = RfSpec(False, 5, 7)
        spec.max_depth = 6
    var single = rf_fit(spec, x, N, D, List[Int32](), y, 0, weights)
    var multi = rf_fit_multi_reg(spec, x, N, D, copies, 2, weights)
    _same_reg_forest(String("identical targets (weighted tree)") if weighted else String("identical targets (forest)"),
                     multi, single)
    _ = x^
    _ = y^
    _ = copies^
    _ = weights^


def _oob_copies(classifier: Bool) raises:
    var x = _x()
    var spec = RfSpec(classifier, 6, 7)
    spec.max_depth = 4
    var single_out = List[Float64](length=N * 2, fill=0.0)
    var single_score = List[Float64](length=1, fill=0.0)
    var multi_out = List[Float64](length=N * 4, fill=0.0)
    var multi_score = List[Float64](length=1, fill=0.0)
    if classifier:
        var codes = List[Int32](length=N, fill=Int32(0))
        for i in range(N):  # small-loop(fixture labels: two classes)
            codes[i] = Int32(1) if x[i * D] + x[i * D + 1] > Float32(1) else Int32(0)
        var copies = List[Int32](length=N * 2, fill=Int32(0))
        for i in range(N):  # small-loop(fixture staging: the column twice)
            copies[i * 2] = codes[i]
            copies[i * 2 + 1] = codes[i]
        _ = rf_fit_oob(spec, x, N, D, codes, List[Float32](), 2, 1, Int(single_out.unsafe_ptr()),
                       Int(single_score.unsafe_ptr()))
        _ = rf_fit_oob(spec, x, N, D, copies, List[Float32](), 2, 2, Int(multi_out.unsafe_ptr()),
                       Int(multi_score.unsafe_ptr()))
        # rows x classes x outputs: class c of output o at r * 4 + c * 2 + o
        for r in range(N):  # small-loop(the rows)
            for c in range(2):  # small-loop(the classes)
                for o in range(2):  # small-loop(the two copies)
                    require(bitcast[DType.uint64](multi_out[r * 4 + c * 2 + o])
                            == bitcast[DType.uint64](single_out[r * 2 + c]),
                            "OOB copies (classifier): row " + String(r) + " class " + String(c) + " output "
                            + String(o) + " differs from the single-output decision function")
        _ = codes^
        _ = copies^
    else:
        var y = _target(x)
        var copies = List[Float32](length=N * 2, fill=Float32(0))
        for i in range(N):  # small-loop(fixture staging: the column twice)
            copies[i * 2] = y[i]
            copies[i * 2 + 1] = y[i]
        _ = rf_fit_oob(spec, x, N, D, List[Int32](), y, 0, 1, Int(single_out.unsafe_ptr()),
                       Int(single_score.unsafe_ptr()))
        _ = rf_fit_oob(spec, x, N, D, List[Int32](), copies, 0, 2, Int(multi_out.unsafe_ptr()),
                       Int(multi_score.unsafe_ptr()))
        for r in range(N):  # small-loop(the rows)
            for o in range(2):  # small-loop(the two copies)
                require(bitcast[DType.uint64](multi_out[r * 2 + o]) == bitcast[DType.uint64](single_out[r]),
                        "OOB copies (regressor): row " + String(r) + " output " + String(o)
                        + " differs from the single-output prediction")
        _ = y^
        _ = copies^
    require(bitcast[DType.uint64](multi_score[0]) == bitcast[DType.uint64](single_score[0]),
            "OOB copies (" + (String("classifier") if classifier else String("regressor")) + "): score "
            + String(multi_score[0]) + " is not the single-output " + String(single_score[0]))
    _ = x^
    _ = single_out^
    _ = single_score^
    _ = multi_out^
    _ = multi_score^


def _class_weights() raises:
    # two outputs: output 0 codes 0 / 1, output 1 codes 0 / 1 / 2, twelve rows
    var n = 12
    var codes = List[Int32](length=n * 2, fill=Int32(0))
    for r in range(n):  # small-loop(fixture codes)
        codes[r * 2] = Int32(r % 2)
        codes[r * 2 + 1] = Int32(r % 3)
    var counts: List[Int] = [2, 3]
    var table = ClassWeightInputs()
    var values: List[Float64] = [2.0, 1.0, 1.0, 0.5, 4.0]
    for v in values:  # small-loop(the five dict weights)
        table.append_validated(v, v == 1.0)
    var rows = List[Float32]()
    var addr = forest_class_rows_multi(False, table, Int(codes.unsafe_ptr()), n, counts, rows)
    require(addr != 0, "class weights: a list of dicts with weights other than 1 made no row weights")
    var w = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr)
    for r in range(n):  # small-loop(the rows)
        var want = Float32(values[r % 2]) * Float32(values[2 + r % 3])
        require(bitcast[DType.uint32](w[r]) == bitcast[DType.uint32](want), "class weights: row " + String(r)
                + " weighs " + String(w[r]) + ", want the outputs' product " + String(want))
    _ = len(rows)
    # 'balanced' on outputs whose classes are balanced (six of each, four of each): every weight 1, no factor
    var none = ClassWeightInputs()
    var plain = List[Float32]()
    var none_addr = forest_class_rows_multi(True, none, Int(codes.unsafe_ptr()), n, counts, plain)
    require(none_addr == 0, "class weights: 'balanced' on balanced outputs made row weights")
    _ = codes^
    _ = counts^


def reg_case(unit: Int) raises:
    if unit == 0:
        _reg_stump(True, 0)
    elif unit == 1:
        _reg_stump(False, 0)
    elif unit == 2:
        _reg_stump(False, 1)
    elif unit == 3:
        _reg_copies(False)
    elif unit == 4:
        _reg_copies(True)
    elif unit == 5:
        _oob_copies(False)
        _oob_copies(True)
    else:
        _class_weights()


def test_trees_multi_output_reg() raises:
    check_cases("trees multi-output regressor", REG_CASES, reg_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
