# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The XLinear classes on the schema path (lane fam1-a, 2026-12-06): the member's NEW words (core/xlinear_member.mojo,
the per-kind counts of `_xl_word_count`) from the words core/schema/xlinear.json packs. Python-free.

Per kind, what the door derives (bindings/member_xlinear_boundary_door.mojo) and the finish repeats:
  * 2 TweedieRegressor: [3] the link of 'auto' (packed 2): identity (0) for power 0, else log (1)
    (bindings/x_linear_regressors_unpack.mojo:25 `_xl_tweedie_link`).
  * 9 RidgeClassifier: the raw [3] class_weight code (1 'balanced') becomes the 'balanced' tail from word 3
    (core/member_class_weight.mojo: kind 9's 'balanced' is the tail alone).
  * 11 LassoCV, 12 ElasticNetCV: [7] the path's alpha count: alphas=None / 'warn' / 'deprecated' (packed -1) take
    100 (scikit-learn 1.9, which removed n_alphas: lane w520-s1; the raw [11] is no longer packed); the raw word
    dropped. [8] explicit 0, [9] one l1_ratio, [10] it; parity-main G19 (origin/main's door took both lists,
    bindings/x_linear_cv_unpack.mojo:489-492, :568-571): ElasticNetCV's l1_ratio list packs its count in [9], -1 in
    [10] and its values in the tail; an explicit alphas grid packs [8] = 1, its count in [7] and its values in the
    tail after the l1_ratios' (the params' order). The finish moves the ratios to words 10.. and the alphas, sorted
    descending (the door's `sorted(..., reverse=True)`), after them: the member's layout. Lane w689: [12] selection
    (0 'cyclic', 1 'random') and [13] random_state (its low 32 bits) are packed before the tails (which start at
    word 14) and the finish moves them to the END, after the ratios and the alphas: the member reads them there.
  * 13 LogisticRegressionCV: an int Cs (packed -1 in [6], m in [7]) becomes [6] the grid's count and the grid from
    word 7 (`xlinear_cs_grid`, the door's bindings/x_linear_cv_unpack.mojo:268 `_xl_cs_grid`); an explicit grid
    (parity-main G19: packed its count in [6], its values in the tail) moves to words 7.., as given. Lane w999: the raw
    [8] l1_ratios' count (-1 none), [9] penalty code and [10] solver code, and the ratios (before the Cs in the tail),
    follow the grid.
  * 14 IsotonicRegression: [2] / [4] whether y_min / y_max were given (None packs -/+ Float64.MAX: an unbounded side,
    which is what None means) and [3] / [5] their values, 0 when not given (`_xl_or(value, 0.0)`).
Every other kind's words are packed directly. Once per construction; never on a fit or a predict.
"""
from std.math import isinf, fma, floor
from std.memory import bitcast
from checks.numerics import pinned_mul_f64
from core.member_class_weight import member_cw_balanced_words

comptime _TWEEDIE = 2
comptime _RIDGE_CLASSIFIER = 9
comptime _LASSO_CV = 11
comptime _ELASTIC_NET_CV = 12
comptime _LOGISTIC_CV = 13
comptime _ISOTONIC = 14
comptime _RIDGE_CLASSIFIER_CV = 18  # lane w550-a3
comptime _NO_LOW = -1.7976931348623157e308    # IsotonicRegression y_min=None (the JSON's "none")
comptime _NO_HIGH = 1.7976931348623157e308    # IsotonicRegression y_max=None

# ln(10) and ln(2) as double-double pairs (hi = the binary64 nearest, lo = the binary64 nearest the remainder; the QD
# library's dd_real::_log10 / _log2, 19 significant digits each so the literals round-trip to those words).
comptime _LN10_HI = 2.302585092994045901e+00
comptime _LN10_LO = -2.170756223382249351e-16
comptime _LN2_HI = 6.931471805599452862e-01
comptime _LN2_LO = 2.319046813846299558e-17
comptime _EXPM1_TERMS = 10        # Taylor terms of expm1 on |s| <= 0.347 / 1024: the 11th is below 1e-38
comptime _HALVINGS = 10           # s = r / 2**10, then ten doublings expm1(2x) = 2 expm1(x) + expm1(x)**2


# THE DOUBLE-DOUBLE STEPS of `xlinear_exp10` (Dekker / Knuth; Hida, Li and Bailey's QD library). Every product is
# `pinned_mul_f64` (checks/numerics.mojo: correctly rounded and never fused into a neighbouring add, whatever the
# build's contraction mode) and every error product an explicit `fma` (exact on every host): the same IEEE binary64
# operations in the same order on arm64 and x86-64, so the Apple, Linux and every vendor's host column compute the
# same grid words. A pair (hi, lo) is a Tuple: hi + lo is the value, |lo| <= ulp(hi) / 2.
@always_inline
def _two_sum(a: Float64, b: Float64) -> Tuple[Float64, Float64]:
    var s = a + b
    var v = s - a
    return (s, (a - (s - v)) + (b - v))


@always_inline
def _fast_two_sum(a: Float64, b: Float64) -> Tuple[Float64, Float64]:
    var s = a + b
    return (s, b - (s - a))


@always_inline
def _two_prod(a: Float64, b: Float64) -> Tuple[Float64, Float64]:
    var p = pinned_mul_f64(a, b)
    return (p, fma(a, b, -p))


@always_inline
def _dd_add(ah: Float64, al: Float64, bh: Float64, bl: Float64) -> Tuple[Float64, Float64]:
    var s = _two_sum(ah, bh)
    var t = _two_sum(al, bl)
    var u = _fast_two_sum(s[0], s[1] + t[0])
    return _fast_two_sum(u[0], u[1] + t[1])


@always_inline
def _dd_mul(ah: Float64, al: Float64, bh: Float64, bl: Float64) -> Tuple[Float64, Float64]:
    var p = _two_prod(ah, bh)
    return _fast_two_sum(p[0], p[1] + (pinned_mul_f64(ah, bl) + pinned_mul_f64(al, bh)))


@always_inline
def _dd_mul_d(ah: Float64, al: Float64, b: Float64) -> Tuple[Float64, Float64]:
    var p = _two_prod(ah, b)
    return _fast_two_sum(p[0], p[1] + pinned_mul_f64(al, b))


@always_inline
def _dd_div_d(ah: Float64, al: Float64, b: Float64) -> Tuple[Float64, Float64]:
    var q1 = ah / b
    var p = _two_prod(q1, b)
    var s = _two_sum(ah, -p[0])
    var q2 = (s[0] + ((s[1] - p[1]) + al)) / b
    return _fast_two_sum(q1, q2)


def xlinear_exp10(e: Float64) -> Float64:
    """10 ** e for a binary64 `e` in [-4, 4] (the Cs grid's exponents), rounded ONCE to binary64 from a double-double
    value within about 2**-100 of the exact power: the correctly rounded power except when the exact value lies
    within 2**-100 (relative) of a rounding midpoint. That is what the Python door computes (the decimal module's
    power at 50 digits, then one conversion to binary64: correctly rounded except within 1e-50 of a midpoint), so
    the two agree bit for bit outside those two vanishing bands (RUN OWED: m = 2 .. 1000 against the door's words).
    Not the platform's `pow`: libm's power is not correctly rounded and differs between hosts (Apple, glibc).
    exp(e ln 10) = 2**k exp(r), r = e ln 10 - k ln 2 in [-0.35, 0.35], exp(r) - 1 by its Taylor series on r / 1024
    and ten doublings, then 1 added and the exact power of two applied."""
    var t = _dd_mul_d(_LN10_HI, _LN10_LO, e)
    var k = floor(t[0] / _LN2_HI + 0.5)
    var kl = _dd_mul_d(_LN2_HI, _LN2_LO, k)
    var r = _dd_add(t[0], t[1], -kl[0], -kl[1])
    var sh = pinned_mul_f64(r[0], 0.0009765625)  # / 2**10: exact
    var sl = pinned_mul_f64(r[1], 0.0009765625)
    var ph = sh
    var pl = sl
    var th = sh
    var tl = sl
    for n in range(2, _EXPM1_TERMS + 1):  # small-loop(the Taylor terms of expm1: a fixed nine, once per grid value)
        var m = _dd_mul(th, tl, sh, sl)
        var q = _dd_div_d(m[0], m[1], Float64(n))
        th = q[0]
        tl = q[1]
        var a = _dd_add(ph, pl, th, tl)
        ph = a[0]
        pl = a[1]
    for _ in range(_HALVINGS):  # small-loop(the ten doublings, once per grid value)
        var sq = _dd_mul(ph, pl, ph, pl)
        var a = _dd_add(pinned_mul_f64(ph, 2.0), pinned_mul_f64(pl, 2.0), sq[0], sq[1])
        ph = a[0]
        pl = a[1]
    var one = _dd_add(ph, pl, 1.0, 0.0)
    # 2**k exactly (k in [-14, 14] for e in [-4, 4]: a normal power of two, so both products are exact)
    var scale = bitcast[DType.float64](UInt64(1023 + Int(k)) << UInt64(52))
    return pinned_mul_f64(one[0], scale) + pinned_mul_f64(one[1], scale)


def xlinear_cs_grid(m: Int) raises -> List[Float64]:
    """LogisticRegressionCV's grid of an int Cs `m` (the door's bindings/x_linear_cv_unpack.mojo:268 `_xl_cs_grid`,
    which is NOT NumPy's logspace): [1e-4] for m <= 1, else m values 10 ** e, e = -4 + 8 i / (m - 1) formed as the
    door forms it (binary64: the product 8 i as an integer, one division, one addition), the power by
    `xlinear_exp10` (the door's decimal power, module note there). ONE BODY: the door's int branch is to call this
    function in the Python pass (fam1-a-RESULT.md / afam1-a-RESULT.md SCHEMA READER NEEDS), so both paths compute the
    grid the same way by construction. Serial by nature: m scalars (10 by default), once per construction; a parallel
    split would cost more than the grid. The door's isinf refusal is kept for its words; no e in [-4, 4] reaches it."""
    var grid = List[Float64]()
    if m <= 1:
        grid.append(1e-4)
        return grid^
    for i in range(m):  # small-loop(the Cs grid, once per construction)
        var exponent = -4.0 + Float64(8 * i) / Float64(m - 1)
        var value = xlinear_exp10(exponent)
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
        if len(words) <= 13:
            raise Error("RuntimeError: mojolearn core: the CV schema words hold " + String(len(words))
                + " words, fewer than its raw n_alphas, selection and random_state words")
        var explicit = words[8] != 0.0
        var grid = Int(words[7]) if explicit else 0
        # lane w689: selection and random_state, moved to the end below (the member's last two words)
        var selection = words[12]
        var seed = words[13]
        # a list of l1_ratios: -1 in word 10 AND its count's values in the tail (a scalar -1 a door packed as given,
        # to be refused by the member, has no tail)
        var listed = kind == _ELASTIC_NET_CV and words[10] == -1.0 and len(words) - 14 - grid == Int(words[9])
        if words[7] == -1.0 and not explicit:
            words[7] = 100.0  # scikit-learn 1.9: alphas=None (deprecated) is 100 alphas; n_alphas is gone (lane w520-s1)
        if not explicit and not listed:
            while len(words) > 11:  # small-loop(the raw words)
                _ = words.pop()
            words.append(selection)
            words.append(seed)
            return
        # the tails (parity-main G19): the l1_ratio list's L values from word 14, then the explicit alphas' G
        var ratios = Int(words[9]) if listed else 0
        if ratios < 0 or grid < 0 or len(words) != 14 + ratios + grid:
            raise Error("RuntimeError: mojolearn core: the CV schema words hold " + String(len(words))
                + " words, not 14 + the " + String(ratios) + " l1_ratios + the " + String(grid) + " alphas")
        var tail = List[Float64](capacity=ratios + grid)
        for i in range(ratios + grid):  # small-loop(the user's l1_ratio and alpha lists, once per construction)
            tail.append(words[14 + i])
        # the alphas descending, as the door's sorted(map(float, alphas), reverse=True): an insertion sort over
        # the user's few alphas, once per construction (equal values keep their order, as Python's stable sort)
        for i in range(ratios + 1, ratios + grid):  # small-loop(the user's alpha grid)
            var v = tail[i]
            var j = i
            while j > ratios and tail[j - 1] < v:  # small-loop(the user's alpha grid)
                tail[j] = tail[j - 1]
                j -= 1
            tail[j] = v
        while len(words) > (10 if listed else 11):  # small-loop(the raw word and the tails)
            _ = words.pop()
        for i in range(ratios + grid):  # small-loop(the user's lists, once per construction)
            words.append(tail[i])
        words.append(selection)  # lane w689: the member's last two words
        words.append(seed)
        return
    if kind == _LOGISTIC_CV:
        # raw: [6] the count of the given Cs (-1: an int m in [7]), [8] the count of the given l1_ratios (-1: none),
        # [9] the penalty's code, [10] the solver's, then the ratios and the given Cs (parity-main G19: as given,
        # origin/main's `list(map(float, Cs))`). The member's: [6] the grid's count, the grid, then the ratios' count, the
        # two codes and the ratios (lane w999; x_linear/xlinear_member.mojo `_LcvRatios`)
        var ratios = Int(words[8]) if len(words) >= 11 and words[8] > 0.0 else 0
        var given = Int(words[6]) if len(words) > 6 and words[6] > 0.0 else 0
        if len(words) != 11 + ratios + given:
            raise Error("RuntimeError: mojolearn core: the LogisticRegressionCV schema words hold "
                + String(len(words)) + " words, not 11 + its " + String(ratios) + " l1_ratios + its " + String(given)
                + " Cs")
        var grid = List[Float64](capacity=max(given, 1))
        if words[6] >= 0.0:
            for i in range(given):  # small-loop(the user's Cs grid, once per construction)
                grid.append(words[11 + ratios + i])
        else:
            grid = xlinear_cs_grid(Int(words[7]))
        var tail: List[Float64] = [words[8], words[9], words[10]]
        for i in range(ratios):  # small-loop(the user's l1_ratios, once per construction)
            tail.append(words[11 + i])
        words[6] = Float64(len(grid))
        while len(words) > 7:  # small-loop(the raw words)
            _ = words.pop()
        for i in range(len(grid)):  # small-loop(the Cs grid, once per construction)
            words.append(grid[i])
        for i in range(len(tail)):  # small-loop(the ratios, once per construction)
            words.append(tail[i])
        return
    if kind == _RIDGE_CLASSIFIER_CV:
        # lane w550-a3: [5] the raw class_weight code (1 'balanced') between the five words and the alphas' tail
        # (core/schema/xlinear.json packs the alphas' count in [4] and their values after the six words): the alphas
        # move to words 5.. and a 'balanced' code becomes the tail after them (core/member_class_weight.mojo), as
        # RidgeClassifier's word 3 does
        if len(words) < 6:
            raise Error("RuntimeError: mojolearn core: the RidgeClassifierCV schema words hold " + String(len(words))
                + " words, fewer than its raw class_weight word")
        var balanced_cv = words[5] == 1.0
        var count = len(words) - 6
        for i in range(count):  # small-loop(the user's alpha grid, once per construction)
            words[5 + i] = words[6 + i]
        _ = words.pop()
        if balanced_cv:
            member_cw_balanced_words(words)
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
