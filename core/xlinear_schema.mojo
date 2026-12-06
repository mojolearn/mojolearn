# SPDX-License-Identifier: Apache-2.0
"""The XLinear classes on the schema path (lane fam1-a, 2026-12-06): the member's NEW words (core/xlinear_member.mojo,
the per-kind counts of `_xl_word_count`) from the words core/schema/xlinear.json packs. Python-free.

Per kind, what the door derives (bindings/member_xlinear_boundary_door.mojo) and the finish repeats:
  * 2 TweedieRegressor: [3] the link of 'auto' (packed 2): identity (0) for power 0, else log (1)
    (bindings/x_linear_regressors_unpack.mojo:25 `_xl_tweedie_link`).
  * 9 RidgeClassifier: the raw [3] class_weight code (1 'balanced') becomes the 'balanced' tail from word 3
    (core/member_class_weight.mojo: kind 9's 'balanced' is the tail alone).
  * 11 LassoCV, 12 ElasticNetCV: [7] the path's alpha count: alphas=None / 'warn' / 'deprecated' (packed -1) take
    the raw [11] (n_alphas: 100, the door's value for every non-int n_alphas, `_xl_enetcv_grid` :439); the raw word
    dropped. The scalar forms only: [8] explicit 0, [9] one l1_ratio, [10] it (an explicit grid or a list of
    l1_ratios is a value the C API cannot carry yet: fam1-a-RESULT.md SCHEMA READER NEEDS).
  * 13 LogisticRegressionCV: the raw [7] int Cs becomes [6] the grid's count and the grid from word 7
    (`xlinear_cs_grid`, the door's bindings/x_linear_cv_unpack.mojo:268 `_xl_cs_grid`).
  * 14 IsotonicRegression: [2] / [4] whether y_min / y_max were given (None packs -/+ Float64.MAX: an unbounded side,
    which is what None means) and [3] / [5] their values, 0 when not given (`_xl_or(value, 0.0)`).
Every other kind's words are packed directly. Once per construction; never on a fit or a predict.
"""
from std.math import isinf
from core.member_class_weight import member_cw_balanced_words

comptime _TWEEDIE = 2
comptime _RIDGE_CLASSIFIER = 9
comptime _LASSO_CV = 11
comptime _ELASTIC_NET_CV = 12
comptime _LOGISTIC_CV = 13
comptime _ISOTONIC = 14
comptime _NO_LOW = -1.7976931348623157e308    # IsotonicRegression y_min=None (the JSON's "none")
comptime _NO_HIGH = 1.7976931348623157e308    # IsotonicRegression y_max=None


def xlinear_cs_grid(m: Int) raises -> List[Float64]:
    """LogisticRegressionCV's grid of an int Cs `m` (the door's `_xl_cs_grid`): [1e-4] for m <= 1, else m values
    10 ** (-4 + 8 i / (m - 1)), the exponent formed as the door forms it. The door's power is the decimal module's
    at 50 digits, one correctly rounded conversion; this is the float64 power. RUN OWED (fam1-a-RESULT.md): the bits
    of both for m = 2 .. 1000 decide whether a correctly rounded power is needed here. Serial by nature: a few dozen
    scalars, once per construction."""
    var grid = List[Float64]()
    if m <= 1:
        grid.append(1e-4)
        return grid^
    for i in range(m):  # small-loop(the Cs grid, once per construction)
        var exponent = -4.0 + Float64(8 * i) / Float64(m - 1)
        var value = Float64(10.0) ** exponent
        if isinf(value):
            raise Error("OverflowError: math range error")
        grid.append(value)
    return grid^


def xlinear_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """The derived words of `kind` (module note); the raw words dropped."""
    if kind == _TWEEDIE:
        if words[3] == 2.0:
            words[3] = 0.0 if words[4] == 0.0 else 1.0
        return
    if kind == _RIDGE_CLASSIFIER:
        var balanced = len(words) > 3 and words[3] == 1.0
        while len(words) > 3:  # small-loop(the one raw word)
            _ = words.pop()
        if balanced:
            member_cw_balanced_words(words)
        return
    if kind == _LASSO_CV or kind == _ELASTIC_NET_CV:
        if len(words) <= 11:
            raise Error("RuntimeError: mojolearn core: the CV schema words hold " + String(len(words))
                + " words, fewer than its raw n_alphas word")
        if words[7] == -1.0:
            words[7] = words[11]
        while len(words) > 11:  # small-loop(the one raw word)
            _ = words.pop()
        return
    if kind == _LOGISTIC_CV:
        if len(words) <= 7:
            raise Error("RuntimeError: mojolearn core: the LogisticRegressionCV schema words hold "
                + String(len(words)) + " words, fewer than its raw Cs word")
        var grid = xlinear_cs_grid(Int(words[7]))
        words[6] = Float64(len(grid))
        while len(words) > 7:  # small-loop(the one raw word)
            _ = words.pop()
        for i in range(len(grid)):  # small-loop(the Cs grid, once per construction)
            words.append(grid[i])
        return
    if kind == _ISOTONIC:
        var low_given = words[3] != _NO_LOW
        var high_given = words[5] != _NO_HIGH
        words[2] = 1.0 if low_given else 0.0
        if not low_given:
            words[3] = 0.0
        words[4] = 1.0 if high_given else 0.0
        if not high_given:
            words[5] = 0.0
        return
