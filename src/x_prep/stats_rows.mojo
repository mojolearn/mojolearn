# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LAWS' ONE-SAMPLE ROWS (out of x_prep/stats_ktests.mojo, lane w969, 2026-12-27; the statements are unchanged): a block of a
sample under a law named by its code, in six formulas: the distances of ks_1samp and of cramervonmises, a quantile, the sums of a
probability plot, the log densities of nnlf and of a fit's search, the spacings of a fit by 'mse'.

THE LAW COMES THROUGH A TABLE. Each function takes T, the table of a group of laws (core/law_table.mojo `LawTable`), before the law's
code: a compile-time word that folds away. This file imports no law, so the unit that compiles one group's rows
(x_prep/launch_laws.mojo) compiles that group's file alone, and an edit of a law rebuilds no other group's. The library that is
one file and the host's stages take every law's table (core/law_all.mojo).

Every product is pinned (`dmul`). No state, no allocation, no launch."""
from std.sys.info import is_apple_gpu
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dlog, disnan, dlt, dgt, deq, dneg,
    dfrom_int,
)
from core.law_codes import ST_CDF, ST_DISC_LAST, ST_LOGPDF, ST_MORE, ST_PPF
from core.law_kinds import dist_discrete, dist_fourth
from core.law_table import LawTable, dist_eval_of, dist_loc
from core.tails_d64 import D_BETA_VALUE
from x_prep.common import FP, IP, p, ldi
from x_prep.stats_measures import _get_d, _put_d
from x_prep.stats_shared import (
    SK_AD_REC, SK_BLOCK, SK_DIST_CVM, SK_DIST_KS, SK_DIST_NLL, SK_DIST_PPCC, SK_DIST_PPF, SK_DIST_SPACING, SK_KS_REC, _sorted_x,
)


@always_inline
def _fourth[DIST: Int](f: FP, par: Int) -> D64:
    """The sixth parameter word at `par`: the fourth shape of the laws that have one (compile time), else 0, no word read."""
    comptime if dist_fourth(DIST):
        return _get_d(f, par + 10)
    else:
        return D64_ZERO


@always_inline
def _ks_distances[T: LawTable, DIST: Int](t: Int, f: FP, q: IP):
    """q = [SORTED, n, START, nb, PAR, REC, SK_DIST_KS]; t = c nb + b. Over positions [b SK_BLOCK, (b + 1) SK_BLOCK) of
    line c's m sorted values x: the largest (i + 1) / m - F(x) (D+) and F(x) - i / m (D-), each with the first x that reaches it,
    F scipy.stats.<DIST>.cdf with the parameters PAR (float64 words: two shapes, loc, scale, ncf's third shape). Four
    float64 words; a block without values writes NaN values at distance -1 (below every real one)."""
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    var m = ldi(f, p(q, 2) + 2 * c + 1)
    var at = p(q, 0) + c * p(q, 1)
    var s1 = _get_d(f, p(q, 4))
    var s2 = _get_d(f, p(q, 4) + 2)
    var loc = _get_d(f, p(q, 4) + 4)
    var scale = _get_d(f, p(q, 4) + 6)
    var s3 = _get_d(f, p(q, 4) + 8)
    var s4 = _fourth[DIST](f, p(q, 4))
    var mm = dfrom_int(m)
    var up = dneg(D64_ONE)
    var up_x = D64_NAN
    var down = dneg(D64_ONE)
    var down_x = D64_NAN
    var before = ddiv(dfrom_int(b * SK_BLOCK), mm)  # i / m, the step below value i: the last value's step above
    for i in range(b * SK_BLOCK, min(m, (b + 1) * SK_BLOCK)):  # one block's values
        var x = _sorted_x(f, at + i)
        var cdf = dist_eval_of[T, DIST, ST_CDF](x, s1, s2, loc, scale, s3, s4)
        if disnan(cdf):
            up = D64_NAN  # a parameter outside its domain: every value answers NaN
            down = D64_NAN
            break
        var after = ddiv(dfrom_int(i + 1), mm)
        var above = dsub(after, cdf)
        var below = dsub(cdf, before)
        before = after
        if dgt(above, up):
            up = above
            up_x = x
        if dgt(below, down):
            down = below
            down_x = x
    var rec = p(q, 5) + 2 * SK_KS_REC * t
    _put_d(f, rec, up)
    _put_d(f, rec + 2, up_x)
    _put_d(f, rec + 4, down)
    _put_d(f, rec + 6, down_x)


@always_inline
def _cvm_block[T: LawTable, DIST: Int](t: Int, f: FP, q: IP):
    """q = [SORTED, n, START, nb, PAR, REC, SK_DIST_CVM]; t = c nb + b. The sum of ((2 i + 1) / (2 m) - F(x))^2 over positions
    i of block b of line c's m sorted values, a float64 word (NaN for parameters outside F's domain)."""
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    var m = ldi(f, p(q, 2) + 2 * c + 1)
    var at = p(q, 0) + c * p(q, 1)
    var s1 = _get_d(f, p(q, 4))
    var s2 = _get_d(f, p(q, 4) + 2)
    var loc = _get_d(f, p(q, 4) + 4)
    var scale = _get_d(f, p(q, 4) + 6)
    var s3 = _get_d(f, p(q, 4) + 8)
    var s4 = _fourth[DIST](f, p(q, 4))
    var twice = dfrom_int(2 * m)
    var s = D64_ZERO
    for i in range(b * SK_BLOCK, min(m, (b + 1) * SK_BLOCK)):  # one block's values
        var cdf = dist_eval_of[T, DIST, ST_CDF](_sorted_x(f, at + i), s1, s2, loc, scale, s3, s4)
        var e = dsub(ddiv(dfrom_int(2 * i + 1), twice), cdf)
        s = dadd(s, dmul(e, e))
    _put_d(f, p(q, 5) + 2 * t, s)


@always_inline
def _ppf_value[T: LawTable, DIST: Int](t: Int, f: FP, q: IP):
    """q = [V, PAR, DST, -, -, -, SK_DIST_PPF]; t = value: the quantile at the t-th probability of V under the parameter words
    at PAR (shape 1, shape 2, loc, scale, shape 3, and shape 4 for the laws that have one)."""
    var par = p(q, 1)
    _put_d(f, p(q, 2) + 2 * t, dist_eval_of[T, DIST, ST_PPF](_get_d(f, p(q, 0) + 2 * t), _get_d(f, par), _get_d(f, par + 2),
                                                             _get_d(f, par + 4), _get_d(f, par + 6), _get_d(f, par + 8),
                                                             _fourth[DIST](f, par)))


@always_inline
def _ppcc_add(mut sums: SIMD[DType.uint64, 8], m: D64, y: D64):
    """One value's part of `_ppcc_block`'s five sums."""
    sums[0] = dadd(sums[0], m)
    sums[1] = dadd(sums[1], dmul(m, m))
    sums[2] = dadd(sums[2], dmul(m, y))
    sums[3] = dadd(sums[3], y)
    sums[4] = dadd(sums[4], dmul(y, y))


@always_inline
def _ppcc_block[T: LawTable, DIST: Int](t: Int, f: FP, q: IP):
    """q = [Y, n, nb, CAND, V, MEAN, SK_DIST_PPCC, REC, PAR, LINE, ROW]; t = k nb + b. Over block b of the n sorted values the sums of
    m, m^2, m y, y and y^2: m the quantile at the i-th probability of V less the median, y the value less the word at MEAN; then the
    median. PAR (or -1): the five parameter words; else the law at the k-th word of CAND as its first shape.
    LINE and ROW (0 for the one sample): the float32 words between one line's values, and its MEAN, and the next one's, and between
    their parameter rows (goodness_of_fit's lines, k the line: x_prep/stats_goodness_entry.mojo)."""
    var nb = p(q, 2)
    var k = t // nb
    var b = t - k * nb
    var values = p(q, 0) + k * p(q, 9)
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var loc = D64_ZERO
    var scale = D64_ONE
    var s3 = D64_ZERO
    var s4 = D64_ZERO
    if p(q, 8) >= 0:
        var par = p(q, 8) + k * p(q, 10)
        s1 = _get_d(f, par)
        s2 = _get_d(f, par + 2)
        loc = _get_d(f, par + 4)
        scale = _get_d(f, par + 6)
        s3 = _get_d(f, par + 8)
        s4 = _fourth[DIST](f, par)
    else:
        s1 = _get_d(f, p(q, 3) + 2 * k)
    var mean = _get_d(f, p(q, 5) + k * p(q, 9))
    var sums = SIMD[DType.uint64, 8](0)
    var first = b * SK_BLOCK
    var end = min(p(q, 1), (b + 1) * SK_BLOCK)
    var centre = D64_NAN
    comptime if is_apple_gpu():
        # (the Mojo compiler's Metal path inlines every call: the median is the turn before the block's first value, so the law's
        # whole quantile stands in the kernel once, lane w953a; the same quantiles in the same order)
        for i in range(first - 1, max(first, end)):  # the median, then one block's values
            var level = D64_HALF
            if i >= first:
                level = _get_d(f, p(q, 4) + 2 * i)
            var x = dist_eval_of[T, DIST, ST_PPF](level, s1, s2, loc, scale, s3, s4)
            if i >= first:
                _ppcc_add(sums, dsub(x, centre), dsub(_get_d(f, values + 2 * i), mean))
            else:
                centre = x
                if disnan(centre):  # (parameters outside the domain)
                    break
    else:
        centre = dist_eval_of[T, DIST, ST_PPF](D64_HALF, s1, s2, loc, scale, s3, s4)
        if not disnan(centre):  # (parameters inside the domain)
            for i in range(first, end):  # one block's values
                var m = dsub(dist_eval_of[T, DIST, ST_PPF](_get_d(f, p(q, 4) + 2 * i), s1, s2, loc, scale, s3, s4), centre)
                _ppcc_add(sums, m, dsub(_get_d(f, values + 2 * i), mean))
    var rec = p(q, 7) + 12 * t
    comptime for j in range(5):  # (the record's sums: each lane a compile-time one, lane w952)
        _put_d(f, rec + 2 * j, sums[j])
    _put_d(f, rec + 10, centre)


@always_inline
def _nll_block[T: LawTable, DIST: Int](t: Int, f: FP, q: IP):
    """q = [X, n, -, nb, PAR, REC, SK_DIST_NLL, POINTS, STATE]; t = c nb + b: block b of the n float64 values at X under the c-th five
    parameter words at PAR (nnlf has one such row, a fit's search a row a trial point). The record's words: the sum of the finite
    standardized log densities log f((x - loc) / scale); how many values have none (outside the support, NaN, or a density
    of 0); how many have an infinite density; 1 where a parameter is outside its domain (nothing is summed then); 0.
    POINTS (0 for the one sample): c runs over POINTS rows of each of many samples, a line of n values each at X, and a sample's
    rows stand STATE float32 words behind the one's before it (goodness_of_fit's simulated samples, each its own search:
    x_prep/stats_goodness_entry.mojo). One compare a block, whose values' log densities are its work."""
    var at = p(q, 0)
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    comptime WORDS = SK_AD_REC + 1 if dist_fourth(DIST) else SK_AD_REC  # (a law with a fourth shape has six words a row)
    var par = p(q, 4) + 2 * WORDS * c
    var points = p(q, 7)
    if points > 0:
        var line = c // points
        at += 2 * p(q, 1) * line
        par = p(q, 4) + p(q, 8) * line + 2 * WORDS * (c - points * line)
    var s1 = _get_d(f, par)
    var s2 = _get_d(f, par + 2)
    var loc = _get_d(f, par + 4)
    var scale = _get_d(f, par + 6)
    var s3 = _get_d(f, par + 8)
    var s4 = _fourth[DIST](f, par)
    var acc = D64_ZERO
    var lost = 0
    var above = 0
    var outside = D64_ZERO
    comptime COUNTS = dist_discrete(DIST) and DIST < ST_DISC_LAST  # (lane w810: a law on whole numbers, for stats.fit)
    if dgt(scale, D64_ZERO) and _in_domain[T, DIST](s1, s2, s3, s4):
        var shape = D64_ZERO  # what the shape parameters alone put into each log density, once a block
        comptime if DIST >= ST_MORE and not COUNTS:
            shape = T.log_shape[DIST](s1, s2, s3, s4)
            loc = dist_loc[DIST](loc, scale, s1, s2, s3)
        for i in range(b * SK_BLOCK, min(p(q, 1), (b + 1) * SK_BLOCK)):  # one block's values
            var z = ddiv(dsub(_get_d(f, at + 2 * i), loc), scale)
            var lp: D64
            comptime if COUNTS:
                lp = T.count_eval[DIST, ST_LOGPDF, False](z, s1, s2, s3, D64_ZERO)
            elif DIST >= ST_MORE:
                lp = T.logpdf_at[DIST](z, s1, s2, s3, shape, s4)
            else:
                lp = T.logpdf[DIST](z, s1, s2, s3, D64_ZERO)
            if disnan(lp) or deq(lp, D64_NEG_INF):
                lost += 1
            elif deq(lp, D64_INF):
                above += 1
            else:
                acc = dadd(acc, lp)
    else:
        outside = D64_ONE
    var rec = p(q, 5) + 2 * SK_AD_REC * t
    _put_d(f, rec, acc)
    _put_d(f, rec + 2, dfrom_int(lost))
    _put_d(f, rec + 4, dfrom_int(above))
    _put_d(f, rec + 6, outside)
    _put_d(f, rec + 8, D64_ZERO)


@always_inline
def _in_domain[T: LawTable, DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> Bool:
    """The shape parameters are in their domain, a law's on whole numbers too (lane w810)."""
    comptime if dist_discrete(DIST) and DIST < ST_DISC_LAST:
        return T.count_ok[DIST](s1, s2, s3)
    else:
        return T.ok[DIST](s1, s2, s3, s4)


@always_inline
def _spacing_block[T: LawTable, DIST: Int](t: Int, f: FP, q: IP):
    """q = [SORTED, n, -, nb, PAR, REC, SK_DIST_SPACING]; t = c nb + b (lane w810): scipy.stats.fit's method 'mse', the maximum product
    of spacings: block b's part, under the c-th parameter words, of the sum over the distinct values x inside the support of m
    log((F(x) - F(the one before)) / m), m the times x stands there, F 0 before the first; the last value adds log(1 - F(x)) where
    that is above 0. The record's words are `_nll_block`'s: the sum, how many values or spacings have none, 0, 1 for a parameter outside
    its domain."""
    var at = p(q, 0)
    var n = p(q, 1)
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    comptime WORDS = SK_AD_REC + 1 if dist_fourth(DIST) else SK_AD_REC
    comptime COUNTS = dist_discrete(DIST) and DIST < ST_DISC_LAST
    var par = p(q, 4) + 2 * WORDS * c
    var s1 = _get_d(f, par)
    var s2 = _get_d(f, par + 2)
    var loc = _get_d(f, par + 4)
    var scale = _get_d(f, par + 6)
    var s3 = _get_d(f, par + 8)
    var s4 = _fourth[DIST](f, par)
    var acc = D64_ZERO
    var lost = 0
    var outside = D64_ZERO
    if dgt(scale, D64_ZERO) and _in_domain[T, DIST](s1, s2, s3, s4):
        var lower: D64
        var upper: D64
        comptime if COUNTS:
            lower = T.count_end[DIST, False](s1, s2, s3)
            upper = T.count_end[DIST, True](s1, s2, s3)
        else:
            lower = T.lower[DIST](s1, s2, s3)
            upper = T.upper[DIST](s1, s2, s3)
            loc = dist_loc[DIST](loc, scale, s1, s2, s3)
        for i in range(b * SK_BLOCK, min(n, (b + 1) * SK_BLOCK)):  # one block's values
            var x = _get_d(f, at + 2 * i)
            var z = ddiv(dsub(x, loc), scale)
            if dlt(z, lower) or dgt(z, upper):
                lost += 1
                continue
            if i > 0 and deq(_get_d(f, at + 2 * (i - 1)), x):
                continue  # (its first one has it)
            var after = i + 1
            while after < n and deq(_get_d(f, at + 2 * after), x):  # small-loop(the values equal to it)
                after += 1
            var before = D64_ZERO
            var here = D64_ZERO
            comptime if is_apple_gpu():
                # (lane w953 round 3: the distribution function at the value before and at this one are two turns at ONE site,
                # the same two calls on the same operands in the same order: the Mojo compiler's Metal path inlines every call,
                # and a law's whole tail stood twice in this kernel. The site is the laws' inlined arm, `_below_arm`: a loop
                # over a bare call would be written out again.)
                var w = z
                var two = False
                if i > 0:
                    w = ddiv(dsub(_get_d(f, at + 2 * (i - 1)), loc), scale)
                    two = not dlt(w, lower)
                for leg in range(2):  # small-loop(the value before, then this one)
                    if leg == 0 and not two:
                        continue
                    var tail = _below_arm[T, DIST](w if leg == 0 else z, s1, s2, s3, s4)
                    if leg == 0:
                        before = tail
                    else:
                        here = tail
            else:
                if i > 0:
                    var w = ddiv(dsub(_get_d(f, at + 2 * (i - 1)), loc), scale)
                    if not dlt(w, lower):
                        before = _below[T, DIST](w, s1, s2, s3, s4)
                here = _below[T, DIST](z, s1, s2, s3, s4)
            var times = dfrom_int(after - i)
            var part = dmul(times, dlog(ddiv(dsub(here, before), times)))
            if deq(dsub(part, part), D64_ZERO):
                acc = dadd(acc, part)
            else:
                lost += 1
            if after == n or dgt(ddiv(dsub(_get_d(f, at + 2 * after), loc), scale), upper):
                var rest = dsub(D64_ONE, here)
                if dgt(rest, D64_ZERO):
                    acc = dadd(acc, dlog(rest))
    else:
        outside = D64_ONE
    var rec = p(q, 5) + 2 * SK_AD_REC * t
    _put_d(f, rec, acc)
    _put_d(f, rec + 2, dfrom_int(lost))
    _put_d(f, rec + 4, D64_ZERO)
    _put_d(f, rec + 6, outside)
    _put_d(f, rec + 8, D64_ZERO)


@always_inline
def _below[T: LawTable, DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """The standardized distribution function."""
    comptime if dist_discrete(DIST) and DIST < ST_DISC_LAST:
        return T.count_eval[DIST, ST_CDF, False](z, s1, s2, s3, D64_ZERO)
    else:
        return T.cdf[DIST](z, s1, s2, s3, s4)


@always_inline
def _below_arm[T: LawTable, DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """`_below` through the laws' inlined arms (`LawTable.tail_ask` and `tail_side`, each the call `cdf` makes): for an Apple kernel's
    loop over it, which keeps one site only where its body is the inlined function (AGENTS.md part 6)."""
    comptime if dist_discrete(DIST) and DIST < ST_DISC_LAST:
        return T.count_eval[DIST, ST_CDF, True](z, s1, s2, s3, D64_ZERO)
    elif DIST >= ST_MORE:
        return T.tail_side[DIST](z, s1, s2, s3, s4, False)
    else:
        return T.tail_ask[DIST](z, s1, s2, False, D_BETA_VALUE)


# ---------------------------------------------------------------- the dispatch


@always_inline
def sk_dist_form_unit[T: LawTable, DIST: Int, FORM: Int](t: Int, f: FP, q: IP):
    """ONE FORMULA of a continuous law's block, FORM a compile-time word: what `sk_dist_unit[T, DIST]` runs where the stage's
    word q[6] is FORM (a word that is no other formula's is SK_DIST_KS, as its chain reads it). The device launches the kernel of
    the law AND of the formula, chosen once a stage from that word (x_prep/launch_laws.mojo `_launch_form`, lane w952, 2026-12-26):
    AGENTS.md part 6, a kernel does not choose among many float formulas by a run-time code. Before, one kernel a law held all
    six, each with its own copies of the law's tail and quantile; Apple's Metal linker passed 4 GiB on each of the six such
    kernels tried alone, and on five censored ones (x_prep/stats_censored.mojo) that hold one formula. The bodies
    are the chain's own: one body each, both columns."""
    comptime if FORM == SK_DIST_NLL:
        _nll_block[T, DIST](t, f, q)
    elif FORM == SK_DIST_CVM:
        _cvm_block[T, DIST](t, f, q)
    elif FORM == SK_DIST_PPF:
        _ppf_value[T, DIST](t, f, q)
    elif FORM == SK_DIST_PPCC:
        _ppcc_block[T, DIST](t, f, q)
    elif FORM == SK_DIST_SPACING:
        _spacing_block[T, DIST](t, f, q)
    else:
        _ks_distances[T, DIST](t, f, q)


@always_inline
def sk_dist_unit[T: LawTable, DIST: Int](t: Int, f: FP, q: IP):
    """The unit of the stage SK_DIST + DIST, the formula by the stage's word 6."""
    comptime if dist_discrete(DIST):
        # (lane w815) a law on whole numbers has the likelihood and the spacings alone (stats.fit, lane w810): the other
        # forms read a continuous law's rows, which it has none of; the runners stage the codes below ST_DISC_LAST
        if p(q, 6) == SK_DIST_SPACING:
            _spacing_block[T, DIST](t, f, q)
        else:
            _nll_block[T, DIST](t, f, q)
    else:
        # (the host column's stage, and the device's `laws_kernel` of a word where one is asked for by name: the formula by the
        # stage's word, once a unit. The device's own launch takes `sk_dist_form_unit` with the word fixed, lane w952)
        if p(q, 6) == SK_DIST_NLL:
            sk_dist_form_unit[T, DIST, SK_DIST_NLL](t, f, q)
        elif p(q, 6) == SK_DIST_CVM:
            sk_dist_form_unit[T, DIST, SK_DIST_CVM](t, f, q)
        elif p(q, 6) == SK_DIST_PPF:
            sk_dist_form_unit[T, DIST, SK_DIST_PPF](t, f, q)
        elif p(q, 6) == SK_DIST_PPCC:
            sk_dist_form_unit[T, DIST, SK_DIST_PPCC](t, f, q)
        elif p(q, 6) == SK_DIST_SPACING:
            sk_dist_form_unit[T, DIST, SK_DIST_SPACING](t, f, q)
        else:
            sk_dist_form_unit[T, DIST, SK_DIST_KS](t, f, q)
