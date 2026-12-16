# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Multi-output ExtraTrees classifier fixtures for the Mojo checks (lane trees-multi2, 2026-12-09). Importable; no
`main()`, no `test_*`.

THE BINARY STUMP. Twelve rows, three features of values 0 / 1 only, so every extremely randomized threshold (drawn
in [0, 1), the draw that lands on 1 replaced by 0) sends the 0 rows left and the 1 rows right: each feature has ONE
partition whatever the draw. The two binary outputs are trees_multi_fits.stump_y's (output 0 = [0]*6 + [1]*6,
output 1 = [0,0,0,1,1,1] twice) and the features are the RF stump's three splits made binary:
  feature 0 = 0 on rows {0, 1, 2}: both outputs' three (0, 0) rows alone; each output's Gini decrease 1/6
            (left pure, right 3:6 of nine: 0.5 - (9/12)(4/9) = 1/6);
  feature 1 = 0 on rows {0, 1, 2, 3, 4, 9}: output 0 5:1 / 1:5 (decrease 2/9), output 1 3:3 / 3:3 (0);
  feature 2 = 0 on rows {0, 1, 2, 6, 7, 9}: output 0 3:3 / 3:3 (0), output 1 5:1 / 1:5 (2/9).
Output 0 alone splits feature 1 (2/9 > 1/6 > 0), output 1 alone feature 2; the mean over the outputs is 1/6 for
feature 0 against 1/9 for the other two, so the two-output stump's root is feature 0, three rows left, with leaves
[1, 0, 1, 0] (the three (0, 0) rows) and [3/9, 6/9, 3/9, 6/9] (each output's three zeros and six ones of nine,
float32 quotients), laid out output after output.
"""
from extratrees.estimator import ExtraTreesConfig, MAX_FEATURES_ALL
from extratrees.impl.decisiontree.decisiontree import CRITERION_GINI, CRITERION_ENTROPY
from extratrees.impl.randomforest.randomforest import Forest
from checks.native_tests.testsuite_cases import require
from std.memory import bitcast

comptime ET_STUMP_N = 12
comptime ET_STUMP_D = 3


def et_stump_x() -> List[Float32]:
    """Column-major 12 x 3 of 0 / 1 (module note)."""
    var x = List[Float32](length=ET_STUMP_N * ET_STUMP_D, fill=Float32(1))
    var zeros0: List[Int] = [0, 1, 2]
    var zeros1: List[Int] = [0, 1, 2, 3, 4, 9]
    var zeros2: List[Int] = [0, 1, 2, 6, 7, 9]
    for r in zeros0:  # small-loop(fixture staging)
        x[0 * ET_STUMP_N + r] = Float32(0)
    for r in zeros1:  # small-loop(fixture staging)
        x[1 * ET_STUMP_N + r] = Float32(0)
    for r in zeros2:  # small-loop(fixture staging)
        x[2 * ET_STUMP_N + r] = Float32(0)
    return x^


def et_stump_y() -> List[Int32]:
    """Rows x 2 codes, row-major (trees_multi_fits.stump_y)."""
    var y = List[Int32](length=ET_STUMP_N * 2, fill=Int32(0))
    for r in range(ET_STUMP_N):  # small-loop(fixture labels)
        y[r * 2] = Int32(0) if r < 6 else Int32(1)
        y[r * 2 + 1] = Int32(1) if (r % 6) >= 3 else Int32(0)
    return y^


def et_config(n_estimators: Int, max_depth: Int, entropy: Bool, bootstrap: Bool) -> ExtraTreesConfig:
    """An ExtraTreesClassifier configuration: every feature a node (the stump's three must all be scored),
    random_state 7."""
    var config = ExtraTreesConfig()
    config.n_estimators = Int32(n_estimators)
    config.max_depth = Int32(max_depth)
    config.max_features_spec = MAX_FEATURES_ALL
    config.criterion = CRITERION_ENTROPY if entropy else CRITERION_GINI
    config.bootstrap = bootstrap
    config.random_state = UInt64(7)
    return config^


def et_codes_f32(codes: List[Int32], rows: Int, n_outputs: Int, o: Int) -> List[Float32]:
    """Output `o`'s codes as the float32 labels the one-output host fit reads."""
    var out = List[Float32](length=rows, fill=Float32(0))
    for r in range(rows):  # small-loop(fixture staging)
        out[r] = Float32(Int(codes[r * n_outputs + o]))
    return out^


def same_et_copies(label: String, multi: Forest, single: Forest, stride: Int) raises:
    """`multi` (two outputs of `stride` classes) is `single` (one output) tree for tree, node for node, with each
    leaf's block twice: the identical-copies property."""
    require(len(multi.trees) == len(single.trees), label + ": tree counts differ")
    require(Int(multi.num_outputs) == 2 * stride and Int(single.num_outputs) == stride,
            label + ": leaf widths " + String(multi.num_outputs) + " / " + String(single.num_outputs))
    for t in range(len(single.trees)):  # small-loop(the trees)
        ref a = multi.trees[t]
        ref b = single.trees[t]
        require(len(a.sparsetree) == len(b.sparsetree), label + ": tree " + String(t) + " node counts differ")
        for j in range(len(b.sparsetree)):  # small-loop(the nodes)
            require(a.sparsetree[j].colid == b.sparsetree[j].colid
                    and a.sparsetree[j].left_child_id == b.sparsetree[j].left_child_id
                    and bitcast[DType.uint32](a.sparsetree[j].quesval) == bitcast[DType.uint32](b.sparsetree[j].quesval),
                    label + ": tree " + String(t) + " node " + String(j) + " splits differently")
            for o in range(2):  # small-loop(the two copies)
                for c in range(stride):  # small-loop(the classes)
                    require(bitcast[DType.uint32](a.vector_leaf[j * 2 * stride + o * stride + c])
                            == bitcast[DType.uint32](b.vector_leaf[j * stride + c]),
                            label + ": tree " + String(t) + " node " + String(j) + " output " + String(o)
                            + " class " + String(c) + " differs from the single leaf")


def same_et_forest(label: String, a: Forest, b: Forest) raises:
    """Two forests of the same leaf width are the same words (the device column against the host column)."""
    require(len(a.trees) == len(b.trees) and a.num_outputs == b.num_outputs, label + ": the forests' shapes differ")
    for t in range(len(b.trees)):  # small-loop(the trees)
        ref p = a.trees[t]
        ref q = b.trees[t]
        require(len(p.sparsetree) == len(q.sparsetree) and len(p.vector_leaf) == len(q.vector_leaf),
                label + ": tree " + String(t) + " shapes differ")
        for j in range(len(q.sparsetree)):  # small-loop(the nodes)
            require(p.sparsetree[j].colid == q.sparsetree[j].colid
                    and p.sparsetree[j].left_child_id == q.sparsetree[j].left_child_id
                    and bitcast[DType.uint32](p.sparsetree[j].quesval) == bitcast[DType.uint32](q.sparsetree[j].quesval),
                    label + ": tree " + String(t) + " node " + String(j) + " splits differently")
        for v in range(len(q.vector_leaf)):  # small-loop(the leaf values)
            require(bitcast[DType.uint32](p.vector_leaf[v]) == bitcast[DType.uint32](q.vector_leaf[v]),
                    label + ": tree " + String(t) + " leaf value " + String(v) + " differs")
