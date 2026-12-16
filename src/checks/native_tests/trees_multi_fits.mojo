# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Host multi-output tree classifier fits for the Mojo checks (lane trees-multioutput, 2026-12-09). Importable; no
`main()`, no `test_*`.

A fit is what `RandomForestClassifier.fit` / `DecisionTreeClassifier.fit` (splitter 'best') run on the host column
for a y of shape (n_samples, n_outputs): the door's configuration (`py2mojo_forest_fits.rf_config`),
`forest_request` with the class word set to the stride (the largest class count over the outputs) and the request's
outputs word (XF_W_OUTPUTS), then the host image's fit body `_rf_fit_forest` (ensemble/mojolearn_rf_host_run.mojo),
which hands a request of two or more outputs to `_rf_multi_fit_forest`. The codes are rows x n_outputs int32,
row-major, as the core hands them to the member. The export's leaf width is `n_outputs * stride`.

Also the designed two-output data of the stump check (`stump_x`, `stump_y`): see trees_multi_output.mojo.
"""
from core.entry_table import entry_ref_unresolved
from ensemble.forest_config_run import forest_request
from xtrees.trees_forest_run import ForestFit
from ensemble.mojolearn_rf_host_run import _rf_fit_forest
from checks.native_tests.py2mojo_forest_fits import RfSpec, rf_config, column_major, Forest

#: The stump data: 12 rows, 3 features (C, A, B), two binary outputs (trees_multi_output.mojo THE STUMP).
comptime STUMP_N = 12
comptime STUMP_D = 3


def stump_x() -> List[Float32]:
    """Row-major 12 x 3: feature 0 (C) orders rows so its split after 3 rows leaves the three (0, 0) rows alone;
    feature 1 (A) splits output 0 5:1 / 1:5 and output 1 3:3 / 3:3 after 6 rows; feature 2 (B) the mirror for
    output 1. Every value is distinct within its feature."""
    var x: List[Float32] = [
        1.0, 2.0, 2.0,
        2.0, 5.0, 5.0,
        3.0, 6.0, 6.0,
        5.0, 1.0, 8.0,
        8.0, 4.0, 10.0,
        11.0, 9.0, 12.0,
        4.0, 8.0, 1.0,
        7.0, 10.0, 4.0,
        10.0, 12.0, 9.0,
        6.0, 3.0, 3.0,
        9.0, 7.0, 7.0,
        12.0, 11.0, 11.0,
    ]
    return x^


def stump_y() -> List[Int32]:
    """Rows x 2 codes, row-major: output 0 = [0]*6 + [1]*6, output 1 = [0,0,0,1,1,1] twice."""
    var y = List[Int32](length=STUMP_N * 2, fill=Int32(0))
    for r in range(STUMP_N):  # small-loop(fixture labels)
        y[r * 2] = Int32(0) if r < 6 else Int32(1)
        y[r * 2 + 1] = Int32(1) if (r % 6) >= 3 else Int32(0)
    return y^


def one_output(y: List[Int32], rows: Int, n_outputs: Int, o: Int) -> List[Int32]:
    """Output `o`'s codes of the rows x n_outputs codes."""
    var out = List[Int32](length=rows, fill=Int32(0))
    for r in range(rows):  # small-loop(fixture staging)
        out[r] = y[r * n_outputs + o]
    return out^


def rf_fit_multi(s: RfSpec, x: List[Float32], n: Int, d: Int, codes: List[Int32], n_outputs: Int, stride: Int,
                 weights: List[Float32]) raises -> Forest:
    """One host multi-output fit. `x` row-major n x d; `codes` int32 rows x n_outputs (row-major); `stride` the
    largest class count; `weights` empty for an unweighted fit. The export's outputs are `n_outputs * stride`."""
    var weighted = len(weights) > 0
    var staged = column_major(x, n, d) if weighted else x.copy()
    var fit = ForestFit(True, rowmajor_ok=not weighted, weights=Int(weights.unsafe_ptr()) if weighted else 0)
    var request = forest_request(rf_config(s), entry_ref_unresolved(), n, d, stride, Int(staged.unsafe_ptr()),
                                 Int(codes.unsafe_ptr()), fit, False)
    request.gil_free = True
    request.outputs = n_outputs
    var f: Forest
    if weighted:
        var r = _rf_fit_forest[True, False](request)
        f = Forest(r.offsets.copy(), r.colid.copy(), r.quesval.copy(), r.left_child.copy(), r.leaves.copy(),
                   r.n_trees, r.num_outputs, d)
    else:
        var r = _rf_fit_forest[True, True](request)
        f = Forest(r.offsets.copy(), r.colid.copy(), r.quesval.copy(), r.left_child.copy(), r.leaves.copy(),
                   r.n_trees, r.num_outputs, d)
    _ = staged^
    _ = request^
    _ = codes
    _ = weights
    return f^


def compact_proba(votes: List[Float32], rows: Int, n_outputs: Int, stride: Int, counts: List[Int]) -> List[Float32]:
    """The forest's votes (rows x n_outputs * stride) as predict_proba's (rows x sum counts), each output's first
    `counts[o]` columns in turn (the member's `multi_output_compact`, restated on the check side)."""
    var cols = 0
    for o in range(n_outputs):  # small-loop(the outputs)
        cols += counts[o]
    var out = List[Float32](length=rows * cols, fill=Float32(0))
    for r in range(rows):  # small-loop(oracle side: one prediction block)
        var at = r * cols
        for o in range(n_outputs):  # small-loop(the outputs of one row)
            for c in range(counts[o]):  # small-loop(one output's classes)
                out[at] = votes[r * n_outputs * stride + o * stride + c]
                at += 1
    return out^


# ---- lane trees-multi2: the multi-output regressor's and the out-of-bag fits ----


def stump_targets() -> List[Float32]:
    """The stump's two binary outputs as float32 targets (rows x 2): a 0 / 1 target's squared-error decrease is half
    its Gini decrease (n Var = k - k^2 / n, n Gini = 2 (k - k^2 / n)), so the regression stump's choices are the
    classifier stump's (trees_multi_output.mojo THE STUMP)."""
    var codes = stump_y()
    var y = List[Float32](length=STUMP_N * 2, fill=Float32(0))
    for i in range(STUMP_N * 2):  # small-loop(fixture staging)
        y[i] = Float32(Int(codes[i]))
    return y^


def rf_fit_multi_reg(s: RfSpec, x: List[Float32], n: Int, d: Int, targets: List[Float32], n_outputs: Int,
                     weights: List[Float32], oob: Int = 0, score: Int = 0) raises -> Forest:
    """One host multi-output REGRESSOR fit (the host image's `_rf_multi_reg_fit_forest` through `_rf_fit_forest`):
    `targets` float32 rows x n_outputs (row-major); `weights` empty for an unweighted fit; `oob` / `score` (0: none)
    the out-of-bag outputs' float64 destinations (rows x n_outputs, one word). X goes column-major when weighted or
    out-of-bag (the member's rule)."""
    var weighted = len(weights) > 0
    var colmaj = weighted or oob != 0
    var staged = column_major(x, n, d) if colmaj else x.copy()
    var w_max = 0.0
    if weighted:
        for w in weights:  # small-loop(the largest weight, as the member's `_largest`)
            w_max = max(w_max, Float64(w))
    var fit = ForestFit(False, rowmajor_ok=not colmaj, weights=Int(weights.unsafe_ptr()) if weighted else 0,
                        oob=oob, score=score, weight_max=w_max)
    var request = forest_request(rf_config(s), entry_ref_unresolved(), n, d, 0, Int(staged.unsafe_ptr()),
                                 Int(targets.unsafe_ptr()), fit, False)
    request.gil_free = True
    request.outputs = n_outputs
    var f: Forest
    if colmaj:
        var r = _rf_fit_forest[False, False](request)
        f = Forest(r.offsets.copy(), r.colid.copy(), r.quesval.copy(), r.left_child.copy(), r.leaves.copy(),
                   r.n_trees, r.num_outputs, d)
    else:
        var r = _rf_fit_forest[False, True](request)
        f = Forest(r.offsets.copy(), r.colid.copy(), r.quesval.copy(), r.left_child.copy(), r.leaves.copy(),
                   r.n_trees, r.num_outputs, d)
    _ = staged^
    _ = request^
    _ = targets
    _ = weights
    return f^


def rf_fit_oob(s: RfSpec, x: List[Float32], n: Int, d: Int, codes: List[Int32], y: List[Float32], classes: Int,
               n_outputs: Int, oob: Int, score: Int) raises -> Forest:
    """One host OOB fit, single- (`n_outputs` 1) or multi-output: a classifier on `codes` (rows x n_outputs int32;
    `classes` the class word: the stride of a multi-output fit) or a regressor on `y` (rows x n_outputs float32), X
    column-major (an out-of-bag fit's entry), the outputs at `oob` / `score`."""
    var staged = column_major(x, n, d)
    var fit = ForestFit(s.classifier, rowmajor_ok=False, oob=oob, score=score)
    var y_addr = Int(codes.unsafe_ptr()) if s.classifier else Int(y.unsafe_ptr())
    var request = forest_request(rf_config(s), entry_ref_unresolved(), n, d, classes if s.classifier else 0,
                                 Int(staged.unsafe_ptr()), y_addr, fit, False)
    request.gil_free = True
    request.outputs = n_outputs if n_outputs > 1 else 0
    var f: Forest
    if s.classifier:
        var r = _rf_fit_forest[True, False](request)
        f = Forest(r.offsets.copy(), r.colid.copy(), r.quesval.copy(), r.left_child.copy(), r.leaves.copy(),
                   r.n_trees, r.num_outputs, d)
    else:
        var r = _rf_fit_forest[False, False](request)
        f = Forest(r.offsets.copy(), r.colid.copy(), r.quesval.copy(), r.left_child.copy(), r.leaves.copy(),
                   r.n_trees, r.num_outputs, d)
    _ = staged^
    _ = request^
    _ = codes
    _ = y
    return f^
