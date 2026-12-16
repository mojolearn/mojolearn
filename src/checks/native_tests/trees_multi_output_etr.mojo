# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The multi-output ExtraTrees REGRESSOR on the host column (audit trees-multi2, 2026-12-09): the ExtraTrees builder's
multi-output regression passes (extratrees/impl/decisiontree/batched_levelalgo: `node_feature_score_host`'s MULTI
regression arm, `multi_reg_gain_per_split`, `set_leaf_predictions_exact_host`'s per-target leaf) through
`fit_extra_trees_regressor_host_multi`, the body the host image's `_et_host_multi_reg_fit` runs.

THE DESIGNED STUMP (hand-computed). Eight rows, two binary features (every extremely randomized threshold, drawn in
[0, 1), sends the 0 rows left and the 1 rows right: one partition a feature whatever the draw):
  feature 0 = [0, 0, 0, 0, 1, 1, 1, 1], feature 1 = [0, 0, 1, 1, 0, 0, 1, 1];
  target 0 = feature 0 (0 / 1), target 1 = 100 x feature 1 (0 / 100).
Squared-error decrease in each target's own units: feature 0 splits target 0 perfectly (variance 1/4 -> 0: 0.25) and
leaves target 1's variance (0); feature 1 the reverse, target 1's 2500. Target 0 alone picks feature 0; the mean over
the targets (scikit-learn's multi-output criterion) is 0.125 for feature 0 against 1250 for feature 1: the two-target
stump splits feature 1, its leaves [0.5, 0] (rows 0, 1, 4, 5) and [0.5, 100] (rows 2, 3, 6, 7), each value exact.
A rule that dropped target 1 or ranked the targets' gains in their fixed-point units with one common scale would pick
feature 0 (the arm trees-multi-etr-sum-drop-last makes it).

EACH TARGET AT ITS OWN SCALE. On a hashed 64 x 4 fixture, y1 = 1024 x y0 (a power of two, so exact): every leaf's
target-1 value is 1024 times its target-0 value, bit for bit (each target quantized at its own scale gives the same
integers, and the leaf scales differ by exactly 1024); the fit of the swapped targets is the same trees with each
leaf's two values swapped (the fold over the targets adds two float32 terms, and float32 addition commutes); and each
leaf value is the mean (weighted: the weighted mean) of its rows' targets, recomputed here by routing every training
row through the fitted tree, to float32 quantization tolerance. Unweighted and with sample weights.

The cases are independent fits across the host cores (`check_cases`), each with its own parallel builder.

    pixi run mojo run -I src src/checks/native_tests/trees_multi_output_etr.mojo
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from extratrees.estimator import ExtraTreesConfig, MAX_FEATURES_ALL
from extratrees.impl.randomforest.randomforest import Forest
from extratrees.host_estimator import fit_extra_trees_regressor_host_exact, fit_extra_trees_regressor_host_multi

comptime N = 64
comptime D = 4
comptime ETR_CASES = 4
comptime STUMP_N = 8


def _config(n_estimators: Int, max_depth: Int) -> ExtraTreesConfig:
    """An ExtraTreesRegressor configuration (squared error, every feature a node, no bootstrap), random_state 7."""
    var config = ExtraTreesConfig().for_regression()
    config.n_estimators = Int32(n_estimators)
    config.max_depth = Int32(max_depth)
    config.max_features_spec = MAX_FEATURES_ALL
    config.bootstrap = False
    config.random_state = UInt64(7)
    return config^


def _stump_x() -> List[Float32]:
    """Column-major 8 x 2 (module note)."""
    var f0: List[Float32] = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    var f1: List[Float32] = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    var x = List[Float32](length=STUMP_N * 2, fill=Float32(0))
    for r in range(STUMP_N):  # small-loop(fixture staging)
        x[r] = f0[r]
        x[STUMP_N + r] = f1[r]
    return x^


def _stump_column(target: Int) -> List[Float32]:
    """Target 0 = feature 0; target 1 = 100 x feature 1."""
    var x = _stump_x()
    var y = List[Float32](length=STUMP_N, fill=Float32(0))
    for r in range(STUMP_N):  # small-loop(fixture staging)
        y[r] = x[r] if target == 0 else Float32(100) * x[STUMP_N + r]
    return y^


def _stump_multi() raises:
    var x = _stump_x()
    var y0 = _stump_column(0)
    var y1 = _stump_column(1)
    var y = List[Float32](length=STUMP_N * 2, fill=Float32(0))
    for r in range(STUMP_N):  # small-loop(fixture staging: rows x targets, row-major)
        y[r * 2] = y0[r]
        y[r * 2 + 1] = y1[r]
    var fit = fit_extra_trees_regressor_host_multi(x, y, Int32(STUMP_N), Int32(2), Int32(2), _config(1, 1))
    ref tree = fit.forest.trees[0]
    require(Int(tree.sparsetree[0].colid) == 1, "ETR stump: the root splits feature " + String(Int(
        tree.sparsetree[0].colid)) + ", not feature 1 (the mean over the targets in their own units)")
    var lc = Int(tree.sparsetree[0].left_child_id)
    require(tree.vector_leaf[lc * 2] == Float32(0.5) and tree.vector_leaf[lc * 2 + 1] == Float32(0),
            "ETR stump: the left leaf is [" + String(tree.vector_leaf[lc * 2]) + ", "
            + String(tree.vector_leaf[lc * 2 + 1]) + "], not [0.5, 0]")
    require(tree.vector_leaf[(lc + 1) * 2] == Float32(0.5) and tree.vector_leaf[(lc + 1) * 2 + 1] == Float32(100),
            "ETR stump: the right leaf is [" + String(tree.vector_leaf[(lc + 1) * 2]) + ", "
            + String(tree.vector_leaf[(lc + 1) * 2 + 1]) + "], not [0.5, 100]")
    _ = x^
    _ = y^


def _stump_single() raises:
    """The design's premise: each target alone (the one-output fit) splits its own feature."""
    var x = _stump_x()
    for target in range(2):  # small-loop(the two targets)
        var y = _stump_column(target)
        var fit = fit_extra_trees_regressor_host_exact(x, y, Int32(STUMP_N), Int32(2), _config(1, 1))
        require(Int(fit.forest.trees[0].sparsetree[0].colid) == target,
                "ETR stump: target " + String(target) + " alone splits feature "
                + String(Int(fit.forest.trees[0].sparsetree[0].colid)))
        _ = y^
    _ = x^


def _hash_x() -> List[Float32]:
    var x = List[Float32](length=N * D, fill=Float32(0))
    for i in range(N):  # small-loop(fixture staging)
        for j in range(D):  # small-loop(the features of one row)
            x[j * N + i] = Float32((i * 37 + j * 11 + i * j) % 61) / Float32(61)
    return x^


def _leaf_of(tree_x: List[Float32], fit: Forest, t: Int, row: Int) -> Int:
    """The leaf training row `row` reaches in tree `t` (column-major X)."""
    ref tree = fit.trees[t]
    var node = 0
    while not tree.sparsetree[node].IsLeaf():  # small-loop(the tree's depth)
        var col = Int(tree.sparsetree[node].colid)
        var lc = Int(tree.sparsetree[node].left_child_id)
        node = lc if tree_x[col * N + row] <= tree.sparsetree[node].quesval else lc + 1
    return node


def _scaled_copies(weighted: Bool) raises:
    var x = _hash_x()
    var y0 = List[Float32](length=N, fill=Float32(0))
    for i in range(N):  # small-loop(fixture targets: fine fractions, so a coarse common scale would show)
        y0[i] = Float32(0.25) + Float32((i * 37) % 101) / Float32(97)
    var a = List[Float32](length=N * 2, fill=Float32(0))
    var b = List[Float32](length=N * 2, fill=Float32(0))
    for i in range(N):  # small-loop(fixture staging: rows x targets)
        a[i * 2] = y0[i]
        a[i * 2 + 1] = Float32(1024) * y0[i]
        b[i * 2] = Float32(1024) * y0[i]
        b[i * 2 + 1] = y0[i]
    var weights = List[Float32]()
    if weighted:
        weights = List[Float32](length=N, fill=Float32(1))
        for i in range(N):  # small-loop(fixture weights, not all one, none zero)
            weights[i] = Float32(1 + (i * 5) % 4)
    var config = _config(3, 4)
    var fa = fit_extra_trees_regressor_host_multi(x, a, Int32(N), Int32(D), Int32(2), config, 0, weights.copy())
    var fb = fit_extra_trees_regressor_host_multi(x, b, Int32(N), Int32(D), Int32(2), config, 0, weights.copy())
    var label = String("ETR scaled copies") + (" (weighted)" if weighted else "")
    require(len(fa.forest.trees) == len(fb.forest.trees), label + ": tree counts differ")
    for t in range(len(fa.forest.trees)):  # small-loop(the trees)
        ref p = fa.forest.trees[t]
        ref q = fb.forest.trees[t]
        require(len(p.sparsetree) == len(q.sparsetree), label + ": tree " + String(t) + " sizes differ")
        for j in range(len(p.sparsetree)):  # small-loop(the nodes)
            require(p.sparsetree[j].colid == q.sparsetree[j].colid
                    and bitcast[DType.uint32](p.sparsetree[j].quesval) == bitcast[DType.uint32](q.sparsetree[j].quesval),
                    label + ": tree " + String(t) + " node " + String(j) + " splits differently with the targets swapped")
            if not p.sparsetree[j].IsLeaf():
                continue
            var v0 = p.vector_leaf[j * 2]
            var v1 = p.vector_leaf[j * 2 + 1]
            require(bitcast[DType.uint32](v1) == bitcast[DType.uint32](Float32(1024) * v0),
                    label + ": tree " + String(t) + " leaf " + String(j) + " target 1 is " + String(v1)
                    + ", not 1024 x " + String(v0))
            require(bitcast[DType.uint32](q.vector_leaf[j * 2]) == bitcast[DType.uint32](v1)
                    and bitcast[DType.uint32](q.vector_leaf[j * 2 + 1]) == bitcast[DType.uint32](v0),
                    label + ": tree " + String(t) + " leaf " + String(j) + " is not the swapped fit's, swapped")
            # the leaf is its rows' (weighted) target-0 mean, recomputed by routing every training row
            var num = Float64(0)
            var den = Float64(0)
            for r in range(N):  # small-loop(the training rows)
                if _leaf_of(x, fa.forest, t, r) == j:
                    var w = Float64(weights[r]) if weighted else Float64(1)
                    num += w * Float64(y0[r])
                    den += w
            require(den > 0 and abs(Float64(v0) - num / den) <= 1.0e-5 * (1.0 + abs(num / den)),
                    label + ": tree " + String(t) + " leaf " + String(j) + " is " + String(v0)
                    + ", its rows' mean " + String(num / den if den > 0 else 0.0))
    _ = x^
    _ = a^
    _ = b^
    _ = y0^
    _ = weights^


def etr_case(unit: Int) raises:
    if unit == 0:
        _stump_multi()
    elif unit == 1:
        _stump_single()
    elif unit == 2:
        _scaled_copies(False)
    else:
        _scaled_copies(True)


def test_trees_multi_output_etr() raises:
    check_cases("trees multi-output ExtraTrees regressor", ETR_CASES, etr_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
