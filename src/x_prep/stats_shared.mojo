# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT THE FITS SHARE WITH THE k-SAMPLE TESTS (moved here whole from x_prep/stats_ktests.mojo by audit w956a, 2026-12-27; the
bodies are unchanged): a sorted sample's value, the sums of the Gumbel's and of the logistic's likelihood over a block of it, and
the sizes of a block and of its records. x_prep/stats_ktests.mojo stages them over the float32 sample (anderson's fits) and
x_prep/stats_fit.mojo over its mapped float64 values.

WHY A FILE. x_prep/stats_fit.mojo, x_prep/stats_fit_bounds.mojo and x_prep/stats_shares.mojo took these from
x_prep/stats_ktests.mojo, which holds the one-sample rows of every law: the units that compile the fits' and the summary
statistics' kernels compiled core/contin_laws.mojo with them and were rebuilt by each edit of a law, for no code of theirs.

Every product is pinned (`dmul`). No state, no allocation, no launch."""
from x_prep.common import FP, IP, p, ld
from x_prep.stats_measures import _get_d, _put_d, _tanh
from x_prep.stats_search_step import SEARCH_BLOCK, SEARCH_REC
from core.d64_words import D64, D64_ZERO, D64_ONE, D64_HALF, dadd, dsub, dmul, ddiv, dexp, dneg, dfrom_f32

#: positions a segment holds (a size rule: long enough that a segment's record is a small part of its work); the number is
#: stated once, beside the search step that reads the fits' blocks (x_prep/stats_search_step.mojo, a leaf: lane w815)
comptime SK_BLOCK = SEARCH_BLOCK
#: int64 words of one rank record: the doubled rank sum, the tie term (hi, lo), the values counted
comptime SK_REC = 4
#: float64 words of one Anderson fit record (the search step's record: x_prep/stats_search_step.mojo)
comptime SK_AD_REC = SEARCH_REC

#: THE FORMULAS OF A LAW'S ONE-SAMPLE ROW, word 6 of its stage (x_prep/stats_rows.mojo; the words of x_prep/stats_ktests.mojo's
#: tests and of the entries that stage a row): the CDF distances of ks_1samp, and the log densities' sum of nnlf and of a fit's search
comptime SK_DIST_KS = 0
comptime SK_DIST_NLL = 1
#: (lane w765b) the squared distances of the middle ranks from the CDF, cramervonmises'
comptime SK_DIST_CVM = 2
#: (lane w803) the probability plots': the quantiles at given probabilities, and at the candidates of a shape the sums their
#: correlation with a sorted sample is made of
comptime SK_DIST_PPF = 3
comptime SK_DIST_PPCC = 4
#: (lane w810) the sums of the logarithms of the spacings, stats.fit's method 'mse'
comptime SK_DIST_SPACING = 5
#: the formulas of a continuous law's block: the six words above, 0 .. 5 (`sk_dist_form_unit`; x_prep/launch_laws.mojo `_launch_form`)
comptime SK_DIST_FORMS = 6
#: float64 words of one CDF-distance record: D+, its value, D-, its value
comptime SK_KS_REC = 4


@always_inline
def _sorted_x(f: FP, at: Int) -> D64:
    """A sorted sample's float32 word widened exactly."""
    return dfrom_f32(ld(f, at))


@always_inline
def sk_value[WIDE: Bool](f: FP, at: Int, i: Int) -> D64:
    """Value i of the float32 sample at `at`, or (WIDE) of the float64 values there (x_prep/stats_fit.mojo's mapped ones)."""
    comptime if WIDE:
        return _get_d(f, at + 2 * i)
    else:
        return _sorted_x(f, at + i)


@always_inline
def sk_gumbel_sums[WIDE: Bool](t: Int, f: FP, q: IP):
    """q = [VALUES, n, nb, REC, STATE]; t = block. With y = x - smallest and s the state's scale: the sums of
    e = exp(-y / s), y e and y^2 e. WIDE: over v = sign x, the sign the state's word 7."""
    var n = p(q, 1)
    var at = p(q, 0)
    var rate = dneg(ddiv(D64_ONE, _get_d(f, p(q, 4) + 2)))  # -1 / s, once a block (audit w760: a division per value)
    var centre = _get_d(f, p(q, 4) + 8)
    var sign = D64_ONE
    comptime if WIDE:
        sign = _get_d(f, p(q, 4) + 14)
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    for i in range(t * SK_BLOCK, min(n, (t + 1) * SK_BLOCK)):  # one block's values
        var x = sk_value[WIDE](f, at, i)
        comptime if WIDE:
            x = dmul(sign, x)
        var y = dsub(x, centre)
        var e = dexp(dmul(y, rate))
        var ye = dmul(y, e)
        s0 = dadd(s0, e)
        s1 = dadd(s1, ye)
        s2 = dadd(s2, dmul(y, ye))
    var rec = p(q, 3) + 2 * SK_AD_REC * t
    _put_d(f, rec, s0)
    _put_d(f, rec + 2, s1)
    _put_d(f, rec + 4, s2)


@always_inline
def sk_logistic_sums[WIDE: Bool](t: Int, f: FP, q: IP):
    """q = [VALUES, n, nb, REC, STATE]; t = block. With y = (x - centre) / unit, u = tanh((theta y - phi) / 2) and
    w = (1 - u^2) / 2: the sums of u, y u, w, y w and y^2 w."""
    var n = p(q, 1)
    var at = p(q, 0)
    var theta = _get_d(f, p(q, 4) + 4)
    var phi = _get_d(f, p(q, 4) + 6)
    var centre = _get_d(f, p(q, 4) + 8)
    var over = ddiv(D64_ONE, _get_d(f, p(q, 4) + 10))  # 1 / unit, once a block (audit w760)
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var s3 = D64_ZERO
    var s4 = D64_ZERO
    for i in range(t * SK_BLOCK, min(n, (t + 1) * SK_BLOCK)):  # one block's values
        var y = dmul(dsub(sk_value[WIDE](f, at, i), centre), over)
        var u = _tanh(dmul(D64_HALF, dsub(dmul(theta, y), phi)))
        var w = dmul(D64_HALF, dsub(D64_ONE, dmul(u, u)))
        var yw = dmul(y, w)
        s0 = dadd(s0, u)
        s1 = dadd(s1, dmul(y, u))
        s2 = dadd(s2, w)
        s3 = dadd(s3, yw)
        s4 = dadd(s4, dmul(y, yw))
    var rec = p(q, 3) + 2 * SK_AD_REC * t
    _put_d(f, rec, s0)
    _put_d(f, rec + 2, s1)
    _put_d(f, rec + 4, s2)
    _put_d(f, rec + 6, s3)
    _put_d(f, rec + 8, s4)
