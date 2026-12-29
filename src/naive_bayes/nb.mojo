# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Naive Bayes units (the 13th family), in the prep lane's program model
(x_prep/common.mojo): one source for the CPU and every GPU.

Reference: scikit-learn `sklearn/naive_bayes.py` -- GaussianNB `_partial_fit`
(var_smoothing: epsilon_ = var_smoothing * max(var(X, axis=0))) and
`_joint_log_likelihood`; MultinomialNB `_update_feature_log_prob`;
BernoulliNB `_update_feature_log_prob` / `_joint_log_likelihood`;
ComplementNB `_update_feature_log_prob` / `_joint_log_likelihood`;
CategoricalNB `_update_feature_log_prob` / `_joint_log_likelihood`;
`_BaseDiscreteNB._update_class_log_prior`.
Float32 throughout (the reference is float64); every sum runs in ascending
index order inside one unit.
"""
from checks.numerics import ftz
from x_prep.common import FP, IP, p, ld, st, pos_inf
from x_prep.prims import add, sub, mul, div, logf

#: 2 * pi, float32 (0x40C90FDB)
comptime TWO_PI = Float32(6.2831855)


def gnb_eps_unit(t: Int, f: FP, q: IP):
    """q = [VARROW, d, EPS, VS]; t = 0: EPS = VS * max_c VARROW[c]."""
    var m = Float32(0)
    for c in range(p(q, 1)):
        var v = ld(f, p(q, 0) + c)
        if v > m:
            m = v
    st(f, p(q, 2), mul(ld(f, p(q, 3)), m))


def gnb_params_unit(t: Int, f: FP, q: IP):
    """q = [CNT, VAR, K, d, n, EPS, PRIOR, CONST, GIVEN, PIN]; t = class k.
    VAR[k, :] += EPS (a variance still <= 0 is one: never 0/0 downstream);
    PRIOR[k] = CNT[k] / n, or PIN[k] when GIVEN (the `priors` option);
    CONST[k] = log(PRIOR[k]) - 0.5 * sum_c log(2 pi VAR[k, c])."""
    var d = p(q, 3)
    var k = t
    var sl = Float32(0)
    for c in range(d):
        var v = add(ld(f, p(q, 1) + k * d + c), ld(f, p(q, 5)))
        if v <= Float32(0):
            v = Float32(1)
        st(f, p(q, 1) + k * d + c, v)
        sl = add(sl, logf(mul(TWO_PI, v)))
    var prior = div(ld(f, p(q, 0) + k), Float32(p(q, 4)))
    if p(q, 8) != 0:
        prior = ld(f, p(q, 9) + k)
    st(f, p(q, 6) + k, prior)
    st(f, p(q, 7) + k, sub(logf(prior), mul(Float32(0.5), sl)))


def gnb_jll_unit(t: Int, f: FP, q: IP):
    """q = [X, n, d, THETA, VAR, CONST, K, OUT, TS, VS]; t = i*K + k.
    OUT = CONST[k] - 0.5 * sum_c (x_c - theta_kc)^2 / var_kc.
    TS, VS >= 0 (`cls_jll_stages` when the scores feed the softmax or the
    argmax, never when the joint log likelihood is the answer): the
    col_stats rows (min at 3d, max at 4d) of theta and var over the classes.
    A feature whose theta and var are one word in every class (min == max of
    both: a column constant in the training data, var = epsilon) adds the same
    term to every class, so it is left out of every class's sum: the result
    is the joint log likelihood less one per-row constant, which the softmax
    and the argmax do not see. Kept, that term is (x - theta)^2 / epsilon,
    about 1e9 for an x off the constant, and float32 at 1e9 keeps no class
    difference below 64 (oracle-1, 2026-12-05: predict_proba 1.0 where
    scikit-learn's float64 gives 0.84). A row with no such feature sums the
    same terms in the same order as without TS / VS (same words)."""
    var d = p(q, 2)
    var K = p(q, 6)
    var i = t // K
    var k = t % K
    var s = Float32(0)
    if p(q, 8) >= 0:
        var ts = p(q, 8)
        var vs = p(q, 9)
        for c in range(d):
            var shared = ld(f, ts + 3 * d + c) == ld(f, ts + 4 * d + c) and ld(f, vs + 3 * d + c) == ld(
                f, vs + 4 * d + c)
            if shared:
                continue
            var e = sub(ld(f, p(q, 0) + i * d + c), ld(f, p(q, 3) + k * d + c))
            s = add(s, div(mul(e, e), ld(f, p(q, 4) + k * d + c)))
    else:
        for c in range(d):
            var e = sub(ld(f, p(q, 0) + i * d + c), ld(f, p(q, 3) + k * d + c))
            s = add(s, div(mul(e, e), ld(f, p(q, 4) + k * d + c)))
    st(f, p(q, 7) + t, sub(ld(f, p(q, 5) + k), mul(Float32(0.5), s)))


def class_log_prior_unit(t: Int, f: FP, q: IP):
    """q = [CNT, K, OUT]; t = k: log(CNT[k]) - log(sum CNT)."""
    var tot = Float32(0)
    for k in range(p(q, 1)):
        tot = add(tot, ld(f, p(q, 0) + k))
    st(f, p(q, 2) + t, sub(logf(ld(f, p(q, 0) + t)), logf(tot)))


@always_inline
def _mnb_by_feature(f: FP, FC: Int, d: Int, A: Int, FLP: Int):
    """`mnb_params_unit`'s class with the smoothing A[c] of each feature; FC
    and FLP the class's rows."""
    var tot = Float32(0)
    for c in range(d):
        tot = add(tot, add(ld(f, FC + c), ld(f, A + c)))
    var lt = logf(tot) if tot != Float32(0) else Float32(0)
    for c in range(d):
        st(f, FLP + c, sub(logf(add(ld(f, FC + c), ld(f, A + c))), lt))


def mnb_params_unit(t: Int, f: FP, q: IP):
    """q = [FC, K, d, ALPHA, FLP, EACH]; t = k (MultinomialNB):
    FLP[k, c] = log(FC[k, c] + a) - log(sum_c (FC[k, c] + a)).
    With a = 0 a feature the class never counted is log 0 = -inf, and so is
    every feature of a class with no counts at all (never log 0 - log 0).
    EACH 1: ALPHA holds a smoothing a feature, a_c for a."""
    var d = p(q, 2)
    var k = t
    if p(q, 5) != 0:
        _mnb_by_feature(f, p(q, 0) + k * d, d, p(q, 3), p(q, 4) + k * d)
        return
    var a = ld(f, p(q, 3))
    var tot = Float32(0)
    for c in range(d):
        tot = add(tot, add(ld(f, p(q, 0) + k * d + c), a))
    var lt = logf(tot) if tot != Float32(0) else Float32(0)
    for c in range(d):
        st(f, p(q, 4) + k * d + c, sub(logf(add(ld(f, p(q, 0) + k * d + c), a)), lt))


@always_inline
def _bnb_absent(cnt: Float32, fc: Float32, a: Float32, ld_cnt: Float32) -> Float32:
    """log(1 - P(feature | class)) = log((CNT - FC) + a) - log(CNT + 2a): the
    reference's log(1 - exp(FLP)) without the exponential, whose rounding
    lost the rare absences of a feature nearly every row of a class has. A
    weighted FC a rounding above CNT counts no absence."""
    var rest = sub(cnt, fc)
    if rest < Float32(0):
        rest = Float32(0)
    return sub(logf(add(rest, a)), ld_cnt)


@always_inline
def _bnb_by_feature[LOGS: Bool](f: FP, q: IP, k: Int, d: Int):
    """`bnb_params_unit`'s class with the smoothing A[c] of each feature: its
    denominator is CNT + 2 A[c]. LOGS (q[10] 1): some A[c] is 0, so W and BIAS
    are the forms of a = 0 for every feature."""
    var cnt = ld(f, p(q, 1) + k)
    var sn = Float32(0)
    for c in range(d):
        var a = ld(f, p(q, 4) + c)
        var fc = ld(f, p(q, 0) + k * d + c)
        var den = add(cnt, mul(Float32(2), a))
        var ld_cnt = logf(den) if den != Float32(0) else Float32(0)
        var flp = sub(logf(add(fc, a)), ld_cnt)
        var neg = _bnb_absent(cnt, fc, a, ld_cnt)
        st(f, p(q, 6) + k * d + c, flp)
        comptime if LOGS:
            st(f, p(q, 7) + k * d + c, neg)
        else:
            st(f, p(q, 7) + k * d + c, sub(flp, neg))
            sn = add(sn, neg)
    st(f, p(q, 8) + k, add(ld(f, p(q, 5) + k), sn))


def bnb_params_unit(t: Int, f: FP, q: IP):
    """q = [FC, CNT, K, d, ALPHA, CLP, FLP, W, BIAS, EACH, LOGS]; t = k
    (BernoulliNB): FLP = log(FC + a) - log(CNT + 2a); neg = log(1 - exp(FLP)),
    from the counts (`_bnb_absent`); W = FLP - neg; BIAS[k] = CLP[k] + sum_c neg.
    With a = 0 both logs may be -inf and no finite linear form exists: W is
    neg and BIAS is CLP[k], which `nb_unsmoothed_unit` reads. EACH 1: ALPHA
    holds a smoothing a feature (`_bnb_by_feature`)."""
    var d = p(q, 3)
    var k = t
    if p(q, 9) != 0:
        if p(q, 10) != 0:
            _bnb_by_feature[True](f, q, k, d)
        else:
            _bnb_by_feature[False](f, q, k, d)
        return
    var a = ld(f, p(q, 4))
    var cnt = ld(f, p(q, 1) + k)
    var den = add(cnt, mul(Float32(2), a))
    var ld_cnt = logf(den) if den != Float32(0) else Float32(0)
    if a == Float32(0):
        for c in range(d):
            var fc = ld(f, p(q, 0) + k * d + c)
            st(f, p(q, 6) + k * d + c, sub(logf(fc), ld_cnt))
            st(f, p(q, 7) + k * d + c, _bnb_absent(cnt, fc, a, ld_cnt))
        st(f, p(q, 8) + k, ld(f, p(q, 5) + k))
        return
    var sn = Float32(0)
    for c in range(d):
        var fc = ld(f, p(q, 0) + k * d + c)
        var flp = sub(logf(add(fc, a)), ld_cnt)
        var neg = _bnb_absent(cnt, fc, a, ld_cnt)
        st(f, p(q, 6) + k * d + c, flp)
        st(f, p(q, 7) + k * d + c, sub(flp, neg))
        sn = add(sn, neg)
    st(f, p(q, 8) + k, add(ld(f, p(q, 5) + k), sn))


def cnb_params_unit(t: Int, f: FP, q: IP):
    """q = [FC, K, d, ALPHA, NORM, FLP, EACH]; t = k (ComplementNB):
    comp = a + the sum of FC[j, c] over the other classes j; w = -log(comp /
    sum_c comp); FLP = w / sum_c w (NORM) or w. EACH 1: ALPHA holds a smoothing
    a feature, a_c for a. The class's own count is never added and taken off
    again: beside a large one a small a was lost, and with it the feature's
    finite weight.
    With a = 0 comp is exactly 0 for a feature only class k has: its weight is
    -log 0 = +inf. With NORM the reference divides -inf by -inf (NaN); here the
    weights are their limit as a falls to 0: the m such features share the
    weight, 1 / m each, and every other one is 0. (One feature alone, NORM: its
    log is 0 and so is its weight.)"""
    var FC = p(q, 0)
    var K = p(q, 1)
    var d = p(q, 2)
    var norm = p(q, 4) != 0
    var FLP = p(q, 5)
    var A = p(q, 3)
    var step = p(q, 6)
    var k = t
    var tot = Float32(0)
    var none = 0
    for c in range(d):
        var comp = ld(f, A + c * step)
        for j in range(k):  # the classes before k, then those after it
            comp = add(comp, ld(f, FC + j * d + c))
        for j in range(k + 1, K):
            comp = add(comp, ld(f, FC + j * d + c))
        st(f, FLP + k * d + c, comp)
        tot = add(tot, comp)
        if comp == Float32(0):
            none += 1
    var sl = Float32(0)
    for c in range(d):
        var comp = ld(f, FLP + k * d + c)
        var w = pos_inf()
        if comp != Float32(0):
            w = sub(Float32(0), logf(div(comp, tot)))
        if norm and none > 0:
            w = div(Float32(1), Float32(none)) if comp == Float32(0) else Float32(0)
        st(f, FLP + k * d + c, w)
        sl = add(sl, w)
    if norm and none == 0 and sl != Float32(0):
        for c in range(d):
            st(f, FLP + k * d + c, div(ld(f, FLP + k * d + c), sl))


# TOMBSTONE: x_prep op 34 cat_params (CategoricalNB's one-unit-per-cell counts and logs; no builder since the blocked
# cat_hpart / cat_hfold (133 / 134) and cat_flp (93) became the only order) deleted 2026-12-28 by lane/w993; recoverable
# at e97b161198. Op id 34 is `nb_unsmoothed_unit`.
#: `nb_unsmoothed_unit`'s forms (x_prep/prep_classify_prog_run.mojo stages them by the same numbers)
comptime NB_UNSMOOTHED_SCORE = 0
comptime NB_UNSMOOTHED_COUNTS = 1
comptime NB_UNSMOOTHED_EVIDENCE = 2


def nb_unsmoothed_unit(t: Int, f: FP, q: IP):
    """The discrete models with alpha = 0 (one feature's is enough), whose log
    probabilities may be infinite: q = [X, FORM, d, K, A, OUT, KIND, B, W, THR] (an absent operand
    is -1; form 1 reads X and OUT with d = 1, form 2 X, K and OUT with d = K).

    FORM 0, t = i*K + k: the joint log likelihood of row i and class k, the
    terms in ascending column order, then B[k] (class_log_prior_). A term
    with a zero factor is 0 (0 log 0 = 0) and is not formed, where the
    reference's dense product makes NaN of it and its sparse one skips it.
      KIND 1 MultinomialNB, 3 ComplementNB: sum over x_c != 0 of x_c * A[k, c].
      KIND 2 BernoulliNB: A[k, c] where the feature is present (x_c > THR, or
      x_c != 0 without a threshold), else W[k, c], the log of its absence.
    ComplementNB's evidence of a feature only one class has is +inf.
    FORM 1, t = k: a class count, 1 for a class with none (CategoricalNB: its
    logs are then log 0 - log 1).
    FORM 2, t = i*K + k, OUT apart from X: ComplementNB's scores X (n x K) for
    the softmax. In a row with an infinite evidence the classes that hold it
    are 0 and the others -inf: they share the probability, and no inf - inf
    is formed. Any other row is copied."""
    var form = p(q, 1)
    if form == NB_UNSMOOTHED_COUNTS:
        var held = ld(f, p(q, 0) + t)
        st(f, p(q, 5) + t, held if held != Float32(0) else Float32(1))
        return
    var d = p(q, 2)
    var K = p(q, 3)
    if form == NB_UNSMOOTHED_EVIDENCE:
        var row = p(q, 0) + (t // K) * K
        var v = ld(f, p(q, 0) + t)
        for j in range(K):
            if ld(f, row + j) == pos_inf():
                v = Float32(0) if v == pos_inf() else -pos_inf()
                break
        st(f, p(q, 5) + t, v)
        return
    var x0 = p(q, 0) + (t // K) * d
    var k = t % K
    var a0 = p(q, 4) + k * d
    var s = Float32(0)
    if p(q, 6) == 2:
        var w0 = p(q, 8) + k * d
        if p(q, 9) >= 0:  # (which test of presence: chosen once a unit, not once a feature)
            var thr = ld(f, p(q, 9))
            for c in range(d):
                s = add(s, ld(f, (a0 if ld(f, x0 + c) > thr else w0) + c))
        else:
            for c in range(d):
                s = add(s, ld(f, (a0 if ld(f, x0 + c) != Float32(0) else w0) + c))
    else:
        for c in range(d):
            var x = ld(f, x0 + c)
            if x != Float32(0):
                s = add(s, mul(x, ld(f, a0 + c)))
    # (no prior is added to an infinite evidence: a zero prior's -inf would make it NaN)
    if p(q, 7) >= 0 and s != pos_inf():
        s = add(s, ld(f, p(q, 7) + k))
    st(f, p(q, 5) + t, s)


def cat_jll_unit(t: Int, f: FP, q: IP):
    """q = [X, n, d, FLP, K, CMAX, CLP, OUT]; t = i*K + k:
    CLP[k] + sum_j FLP[(j*K + k)*CMAX + x_ij], j ascending. A category
    outside [0, CMAX) adds nothing and reads nothing: the caller checks the
    input's range from the same program's column stats and refuses it (the
    words of a valid input are unchanged)."""
    var d = p(q, 2)
    var K = p(q, 4)
    var cmax = p(q, 5)
    var i = t // K
    var k = t % K
    var s = Float32(0)
    for j in range(d):
        var v = Int(ld(f, p(q, 0) + i * d + j))
        if v < 0 or v >= cmax:
            continue
        s = add(s, ld(f, p(q, 3) + (j * K + k) * cmax + v))
    st(f, p(q, 7) + t, add(s, ld(f, p(q, 6) + k)))


def log_unit(t: Int, f: FP, q: IP):
    """q = [X, OUT]; t = element: OUT = log(X) (a given class prior's log)."""
    st(f, p(q, 1) + t, logf(ld(f, p(q, 0) + t)))


def gnb_merge_unit(t: Int, f: FP, q: IP):
    """q = [OCNT, OMEAN, OVAR, NCNT, NMEAN, NVAR, K, d, CNT, MEAN, VAR, KEEP];
    t = k*d + c (GaussianNB.partial_fit, sklearn `_update_mean_variance`):
    the running class count, mean and variance (no epsilon) merged with a
    batch's. n = n_past + n_new; mean = (n_new*mu_new + n_past*mu) / n;
    ssd = n_past*var + n_new*var_new + (n_new*n_past / n) * (mu - mu_new)^2;
    var = ssd / n. A class the batch lacks keeps its values; a class not seen
    before takes the batch's. KEEP != 0 (StandardScaler.partial_fit; the
    naive Bayes callers pass 0): two exactly constant parts with the same
    value (both variances zero, equal means) keep that value and variance
    zero, the exact answer the float32 weighted mean can miss by an ulp,
    which a later merge would read as a nonzero variance (STD-1's exact-
    constant rule carried across batches)."""
    var d = p(q, 7)
    var k = t // d
    var c = t % d
    var np_ = ld(f, p(q, 0) + k)
    var nn = ld(f, p(q, 3) + k)
    var mu = ld(f, p(q, 1) + t)
    var va = ld(f, p(q, 2) + t)
    var nmu = ld(f, p(q, 4) + t)
    var nva = ld(f, p(q, 5) + t)
    var m = mu
    var v = va
    if nn != Float32(0):
        if np_ == Float32(0):
            m = nmu
            v = nva
        elif p(q, 11) != 0 and va == Float32(0) and nva == Float32(0) and mu == nmu:
            v = Float32(0)
        else:
            var tot = add(np_, nn)
            m = div(add(mul(nn, nmu), mul(np_, mu)), tot)
            var e = sub(mu, nmu)
            var ssd = add(add(mul(np_, va), mul(nn, nva)), mul(div(mul(nn, np_), tot), mul(e, e)))
            v = div(ssd, tot)
    st(f, p(q, 9) + t, m)
    st(f, p(q, 10) + t, v)
    if c == 0:
        st(f, p(q, 8) + k, add(np_, nn))


# TOMBSTONE: x_prep op 92 cat_counts (CategoricalNB one-thread-per-cell counts; no builder since lane dead-ops removed the unblocked order, the blocked cat_hpart/cat_hfold (133/134) are the route) deleted 2026-12-02 by lane/dead-ops; recoverable at 5725449c99. Op id 92 stays unused.


def cat_flp_unit(t: Int, f: FP, q: IP):
    """q = [CC, K, NCAT, CMAX, CNT, ALPHA, FLP]; t = (j*K + k)*CMAX + v
    (CategoricalNB `_update_feature_log_prob` from the category counts CC):
    FLP = log(CC + a) - log(CNT[k] + a * NCAT[j]). Slots v >= NCAT[j] are left as they are."""
    var K = p(q, 1)
    var cmax = p(q, 3)
    var v = t % cmax
    var j = (t // cmax) // K
    var k = (t // cmax) % K
    var ncat = Int(ld(f, p(q, 2) + j))
    if v >= ncat:
        return
    var a = ld(f, p(q, 5))
    var den = add(ld(f, p(q, 4) + k), mul(a, Float32(ncat)))
    st(f, p(q, 6) + t, sub(logf(add(ld(f, p(q, 0) + t), a)), logf(den)))
