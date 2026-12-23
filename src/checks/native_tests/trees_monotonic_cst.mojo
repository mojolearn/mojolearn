# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scikit-learn's `monotonic_cst` on the RF-layout trees, reached natively on the host column (lane w652,
2026-12-23): the host image's fit body `_rf_fit_forest` (ensemble/mojolearn_rf_host_run.mojo) on a request whose
XF_W_MONOTONIC word holds the constraint words, as the forest member hands it (ensemble/forest_member_run.mojo
`_monotonic_words`, which flips a classifier's signs: the trees constrain P(class 0); this check flips them the same
way), then the strict predict route.

THE DEFINING PROPERTY, asserted without a reference: along a constrained feature, with every other feature held
fixed, the predictions are monotone in the constraint's direction, exactly (float compares on the predicted words).
Each case fits a deep tree (or a bootstrap forest) on generated data whose target rises with the feature plus noise
that an unconstrained tree follows into decreasing steps, then walks a grid of the feature at several anchors:

- 0 / 1: DecisionTreeRegressor depth unlimited, +1 on feature 0 / -1 on feature 1 (the bounds and the clip carry
  the property below the first constrained split);
- 2: DecisionTreeClassifier (binary), +1 on feature 0: P(class 0), the word the trees constrain, only falls (the
  image's second leaf word is the unclipped class-0 probability, which the forest member turns into P(class 1));
- 3: RandomForestRegressor (8 trees, bootstrap), +1 on feature 2: the mean of monotone trees is monotone;
- 4: the hand-worked trees of the verify lanes (core/schema/verify_lanes.d/monotonic_cst.json): the rejected split
  [2, 3, 3, 3] beside the unconstrained [5, 5, 0.5, 0.5], and the clipped leaf [0, 4.25, 6, 6];
- 5: every constraint 0 through the constrained builder grows the unconstrained regressor's tree word for word
  (no test applies, the bounds are infinite and the clip changes nothing): the constrained body is the same body;
- 6: the unconstrained fit of case 0's data is NOT monotone (the fixture can fail: without the constraint the
  property breaks, so cases 0-3 prove the constraint, not the data).

The cases are independent units across the host cores (`check_cases`).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from core.entry_table import entry_ref_unresolved
from ensemble.forest_config_run import forest_request, FOREST_FEATURES_FRACTION
from xtrees.trees_forest_run import ForestFit
from ensemble.mojolearn_rf_host_run import _rf_fit_forest
from checks.native_tests.py2mojo_forest_fits import RfSpec, rf_config, Forest, predict

comptime N = 160
comptime D = 3
comptime GRID = 24
comptime ANCHORS = 6
comptime MONO_CASES = 7


def _lcg(mut state: UInt64) -> Float32:
    """A uniform float32 in [0, 1) from a 64-bit LCG (Knuth's MMIX constants): the fixture's only randomness."""
    state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
    return Float32(Int(state >> 40)) / Float32(16777216.0)


def _x(seed: UInt64) -> List[Float32]:
    """N x D row-major, every value in [0, 1)."""
    var state = seed
    var x = List[Float32](length=N * D, fill=Float32(0))
    for k in range(N * D):  # small-loop(fixture generation)
        x[k] = _lcg(state)
    return x^


def _targets(x: List[Float32], feature: Int, sign: Float32, seed: UInt64) -> List[Float32]:
    """y = sign * 4 x[feature] + x[(feature + 1) % D] + noise in [-1.5, 1.5): an unconstrained deep tree fits the
    noise into steps against the trend."""
    var state = seed
    var y = List[Float32](length=N, fill=Float32(0))
    for i in range(N):  # small-loop(fixture generation)
        var noise = Float32(3.0) * (_lcg(state) - Float32(0.5))
        y[i] = sign * Float32(4.0) * x[i * D + feature] + x[i * D + (feature + 1) % D] + noise
    return y^


def _codes(y: List[Float32]) -> List[Int32]:
    """Binary labels: 1 where the regression target exceeds 2 (the trend rises with feature 0)."""
    var codes = List[Int32](length=N, fill=Int32(0))
    for i in range(N):  # small-loop(fixture generation)
        codes[i] = Int32(1) if y[i] > Float32(2.0) else Int32(0)
    return codes^


def _fit(classifier: Bool, trees: Int, bootstrap: Bool, max_depth: Int, x: List[Float32], n: Int, d: Int,
         codes: List[Int32], y: List[Float32], cst: List[Int32]) raises -> Forest:
    """One host fit, the constraint words (empty: none) at XF_W_MONOTONIC; a classifier's flipped as the member
    flips them. Every feature is sampled at every node (max_features 1.0), as a DecisionTree* fits."""
    var s = RfSpec(classifier, trees, 0)
    s.bootstrap = bootstrap
    s.features = FOREST_FEATURES_FRACTION
    s.fraction = 1.0
    s.max_depth = max_depth
    var words = List[Int32](length=len(cst), fill=Int32(0))
    for k in range(len(cst)):  # small-loop(the features' constraints)
        words[k] = -cst[k] if classifier else cst[k]
    var fit = ForestFit(classifier, rowmajor_ok=True)
    var y_addr = Int(codes.unsafe_ptr()) if classifier else Int(y.unsafe_ptr())
    var request = forest_request(rf_config(s), entry_ref_unresolved(), n, d, 2 if classifier else 0,
                                 Int(x.unsafe_ptr()), y_addr, fit, False)
    request.gil_free = True
    request.monotonic = Int(words.unsafe_ptr()) if len(words) > 0 else 0
    var f: Forest
    if classifier:
        var r = _rf_fit_forest[True, True](request)
        f = Forest(r.offsets.copy(), r.colid.copy(), r.quesval.copy(), r.left_child.copy(), r.leaves.copy(),
                   r.n_trees, r.num_outputs, d)
    else:
        var r = _rf_fit_forest[False, True](request)
        f = Forest(r.offsets.copy(), r.colid.copy(), r.quesval.copy(), r.left_child.copy(), r.leaves.copy(),
                   r.n_trees, r.num_outputs, d)
    _ = words^
    _ = request^
    _ = len(codes)  # (audit w652a) borrowed lists read through their addresses: named again, never copied
    _ = len(y)
    return f^


def _grid_monotone(f: Forest, x: List[Float32], feature: Int, sign: Int, column: Int) raises -> Bool:
    """Along `feature` (GRID points across [0, 1)), at ANCHORS rows of the data holding every other feature: the
    predicted word `column` of each row never moves against `sign` (+1 non-decreasing, -1 non-increasing)."""
    var rows = GRID * ANCHORS
    var q = List[Float32](length=rows * D, fill=Float32(0))
    for a in range(ANCHORS):  # small-loop(the anchors)
        for g in range(GRID):  # small-loop(the grid)
            var r = a * GRID + g
            for j in range(D):  # small-loop(the features of one row)
                q[r * D + j] = x[(a * 7) * D + j]
            q[r * D + feature] = Float32(g) / Float32(GRID)
    var p = predict(f, q, rows)
    var k = f.outputs
    for a in range(ANCHORS):  # small-loop(the anchors)
        for g in range(1, GRID):  # small-loop(the grid)
            var before = p[(a * GRID + g - 1) * k + column]
            var after = p[(a * GRID + g) * k + column]
            if sign > 0 and after < before:
                return False
            if sign < 0 and after > before:
                return False
    return True


def _values(f: Forest, x: List[Float32], rows: Int, want: List[Float32], label: String) raises:
    var p = predict(f, x, rows)
    require(len(p) == len(want), label + ": " + String(len(p)) + " predicted words for " + String(len(want)))
    for k in range(len(want)):  # small-loop(the predicted words)
        var gap = p[k] - want[k]
        require(gap < Float32(1e-6) and gap > Float32(-1e-6),
                label + ": word " + String(k) + " is " + String(p[k]) + ", worked by hand " + String(want[k]))


def _hand_cases() raises:
    var x1: List[Float32] = [0.0, 1.0, 2.0, 3.0]
    var y1: List[Float32] = [2.0, 8.0, 0.0, 1.0]
    var none = List[Int32]()
    var up: List[Int32] = [1]
    var want_t: List[Float32] = [2.0, 3.0, 3.0, 3.0]
    var want_u: List[Float32] = [5.0, 5.0, 0.5, 0.5]
    var want_b: List[Float32] = [0.0, 4.25, 6.0, 6.0]
    var t = _fit(False, 1, False, 1, x1, 4, 1, List[Int32](), y1, up)
    _values(t, x1, 4, want_t, "the rejected split (monotonic_cst=[1])")
    var u = _fit(False, 1, False, 1, x1, 4, 1, List[Int32](), y1, none)
    _values(u, x1, 4, want_u, "the unconstrained tree")
    var x2: List[Float32] = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    var y2: List[Float32] = [0.0, 5.0, 6.0, 6.0]
    var cst2: List[Int32] = [1, 0]
    var b = _fit(False, 1, False, 2, x2, 4, 2, List[Int32](), y2, cst2)
    _values(b, x2, 4, want_b, "the clipped leaf (monotonic_cst=[1, 0])")


def _same_tree(a: Forest, b: Forest) -> Bool:
    if len(a.colid) != len(b.colid) or len(a.leaves) != len(b.leaves):
        return False
    for k in range(len(a.colid)):  # small-loop(the trees' nodes)
        if a.colid[k] != b.colid[k] or a.left[k] != b.left[k]:
            return False
        if a.left[k] != Int32(-1) and a.quesval[k] != b.quesval[k]:
            return False
    for k in range(len(a.leaves)):  # small-loop(the leaves' words)
        if a.leaves[k] != b.leaves[k]:
            return False
    return True


def mono_case(unit: Int) raises:
    var x = _x(UInt64(1234 + unit))
    var none = List[Int32]()
    if unit == 0:
        var y = _targets(x, 0, Float32(1.0), UInt64(99))
        var cst: List[Int32] = [1, 0, 0]
        var f = _fit(False, 1, False, 2147483647, x, N, D, List[Int32](), y, cst)
        require(_grid_monotone(f, x, 0, 1, 0), "DecisionTreeRegressor(monotonic_cst=[1, 0, 0]): not increasing in x0")
    elif unit == 1:
        var y = _targets(x, 1, Float32(-1.0), UInt64(98))
        var cst: List[Int32] = [0, -1, 0]
        var f = _fit(False, 1, False, 2147483647, x, N, D, List[Int32](), y, cst)
        require(_grid_monotone(f, x, 1, -1, 0), "DecisionTreeRegressor(monotonic_cst=[0, -1, 0]): not decreasing in x1")
    elif unit == 2:
        var y = _targets(x, 0, Float32(1.0), UInt64(97))
        var codes = _codes(y)
        var cst: List[Int32] = [1, 0, 0]
        var f = _fit(True, 1, False, 2147483647, x, N, D, codes, List[Float32](), cst)
        require(_grid_monotone(f, x, 0, -1, 0),
                "DecisionTreeClassifier(monotonic_cst=[1, 0, 0]): P(class 0) not decreasing in x0")
    elif unit == 3:
        var y = _targets(x, 2, Float32(1.0), UInt64(96))
        var cst: List[Int32] = [0, 0, 1]
        var f = _fit(False, 8, True, 2147483647, x, N, D, List[Int32](), y, cst)
        require(_grid_monotone(f, x, 2, 1, 0), "RandomForestRegressor(monotonic_cst=[0, 0, 1]): not increasing in x2")
    elif unit == 4:
        _hand_cases()
    elif unit == 5:
        var y = _targets(x, 0, Float32(1.0), UInt64(95))
        var free: List[Int32] = [0, 0, 0]
        var a = _fit(False, 1, False, 2147483647, x, N, D, List[Int32](), y, free)
        var b = _fit(False, 1, False, 2147483647, x, N, D, List[Int32](), y, none)
        require(_same_tree(a, b), "monotonic_cst=[0, 0, 0] grew another tree than the unconstrained fit")
    else:
        var x0 = _x(UInt64(1234))
        var y = _targets(x0, 0, Float32(1.0), UInt64(99))
        var f = _fit(False, 1, False, 2147483647, x0, N, D, List[Int32](), y, none)
        require(not _grid_monotone(f, x0, 0, 1, 0),
                "the unconstrained tree of case 0 is already increasing in x0: the fixture cannot fail")


def test_trees_monotonic_cst() raises:
    check_cases("trees_monotonic_cst", MONO_CASES, mono_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
