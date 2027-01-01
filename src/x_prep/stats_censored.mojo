# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CENSORED LOG LIKELIHOOD (lane w805, 2026-12-23): two units of a fit over scipy.stats.CensoredData, whose values are rows
(low, high): both the same for a value that is known, low minus infinity for one known to lie below high, high infinity for
one known to lie above low, else one known to lie between.

  censored_block[DIST]  a block of the search's objective, in the place of x_prep/stats_rows.mojo `_nll_block` and with its
                        record: a known value gives log f(z) - log(scale), one below log F(z), one above log S(z), one between
                        the logarithm of F(z1) - F(z0), taken from the tails that are small
  tail_logs_block[DIST] (lane w961a) the logarithms of both tails of each value of many samples, by the reads a censored value's
                        term is made of: goodness_of_fit's statistics (a stage kind of its own, SX_LOGS + DIST)
  place_block           the sample a search starts from, as SciPy's `_uncensor`: a bound for a value beyond it, the middle of
                        an interval; and how many rows are censored

Two stage kinds of their own (x_prep/stats_tests.mojo SX_PLACE and SX_CENSORED + DIST, one word a distribution as SK_DIST's), so a
call chooses the censored likelihood once, by the word it stages, and the uncensored blocks hold no trace of it. The CPU's
program and the GPU's one body. THE LAW COMES THROUGH A TABLE T, the first parameter of each (lane w969; x_prep/stats_rows.mojo's
note): this file imports no law but nct's two words. No state, no allocation."""
from std.sys.info import is_apple_gpu
from core.contin_d64 import nct_norms
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_ZERO, dadd, ddiv, deq, dfrom_f32, dfrom_int, dgt, disnan, dlog, dlt, dmul,
    dneg, dsub, dto_f32,
)
from core.law_codes import LAW_NCF, LAW_NCT, ST_MORE, ST_NORM
from core.law_kinds import (
    dist_fourth, law_far_is_tail, law_has_asks, law_has_site, law_has_word, law_is_stable,
    law_log_is_of_tail, law_row, law_tail_is_log,
)
from core.law_table import (
    _FAR_LEAST, _std_far_done, LawTable, dist_loc, law_log_beside, law_log_is_high, law_tail_is_lost,
)
from core.special_d64 import sd_log1p
from core.tails_d64 import D_BETA_FAR, D_BETA_FRONT, D_BETA_VALUE, d_log_ndtr
from x_prep.common import FP, IP, ld, p, st
from x_prep.stats_measures import _get_d, _put_d

#: rows of one block, and the record's float64 words (x_prep/stats_ktests.mojo SK_BLOCK and SK_AD_REC, whose stages these are)
comptime CENSORED_BLOCK = 1024
comptime CENSORED_REC = 5


@always_inline
def _beside_term[T: LawTable, DIST: Int, SINGLE: Bool = False](low: D64, high: D64, z0: D64, z1: D64, s1: D64, s2: D64, s3: D64,
                                                               s4: D64) -> D64:
    """The term of a row (low, high) whose value is not known, z0 and z1 its ends standardized: below z1, above z0, or between.
    SINGLE (compile time): never between, `tail_logs_block`'s rows, and the interval's reads are not compiled.
    In an Apple kernel, where the Mojo compiler's Metal path inlines every call (core/contin_d64.mojo's module note, ONE SITE), the
    further laws' two logarithms are one site with the side a word, and the interval's up to three tails turns at one site: the
    same calls on the same operands in the same order. Where a law's logarithm is read from its tail (`law_log_is_of_tail`) that
    tail, and the other one above 1/2, are turns at the interval's site too; so are the laws whose tail is formed as its
    logarithm (`law_tail_is_log`)."""
    comptime if is_apple_gpu() and DIST >= ST_MORE:
        comptime ROW = law_row(DIST)
        var below = deq(low, D64_NEG_INF)
        var single = SINGLE or below or deq(high, D64_INF)
        var at = z1 if below else z0
        var upper = single and not below
        var other = False
        if single:
            comptime if law_log_is_of_tail(ROW) or law_tail_is_log(ROW):  # (`law_log_tail`'s values outside the support)
                if not dgt(at, T.lower[DIST](s1, s2, s3)):
                    return D64_ZERO if upper else D64_NEG_INF
                if not dlt(at, T.upper[DIST](s1, s2, s3)):
                    return D64_NEG_INF if upper else D64_ZERO
            else:
                return T.log_tail_side[DIST](at, s1, s2, s3, s4, upper)
        # F(z0), and then F(z1) up to one half, S(z0) and S(z1) above it
        var held = D64_ZERO
        var far = False
        for leg in range(3):  # small-loop(the tails of one interval)
            var v: D64
            comptime if law_tail_is_log(ROW):  # (the tail and its logarithm are one integral: audit w953c)
                v = T.tail_or_log[DIST](at, s1, s2, s3, s4, upper, single)
                if single:
                    if not other and law_log_is_high(v):
                        other = True
                        upper = not upper
                        continue
                    return dadd(law_log_beside(v) if other else v, D64_ZERO)  # (-0 as +0)
            elif law_far_is_tail(ROW):  # (its far logarithm is a further turn at the tail's site: audit w953c)
                v = T.tail_far[DIST](at, s1, s2, s3, upper, far)
                if single:
                    if far:
                        return dadd(v, D64_ZERO)  # (-0 as +0)
                    if not other and dgt(v, D64_HALF):
                        other = True
                        upper = not upper
                        continue
                    if not other and law_tail_is_lost(v):
                        far = True
                        continue
                    return dadd(sd_log1p(dneg(v)) if other else dlog(v), D64_ZERO)
            else:
                v = T.tail_side[DIST](at, s1, s2, s3, s4, upper)
            comptime if law_log_is_of_tail(ROW) and not law_far_is_tail(ROW):
                if single:
                    if not other and dgt(v, D64_HALF):
                        other = True
                        upper = not upper
                        continue
                    return dadd(T.log_of_tail[DIST](v, other, at, s1, s2, s3, upper), D64_ZERO)  # (-0 as +0)
            if leg == 0:
                if dgt(v, D64_HALF):
                    upper = True
                    continue
                held = v
            elif upper and leg == 1:
                held = v
            else:
                return dlog(dsub(held, v) if upper else dsub(v, held))
            at = z1
        return D64_NEG_INF  # (every path has answered)
    else:
        if deq(low, D64_NEG_INF):
            return T.log_tail[DIST, True](z1, s1, s2, s3, s4)
        if deq(high, D64_INF):
            return T.log_tail[DIST, False](z0, s1, s2, s3, s4)
        var under = T.cdf[DIST](z0, s1, s2, s3, s4)
        if dgt(under, D64_HALF):
            return dlog(dsub(T.sf[DIST](z0, s1, s2, s3, s4), T.sf[DIST](z1, s1, s2, s3, s4)))
        return dlog(dsub(T.cdf[DIST](z1, s1, s2, s3, s4), under))


def _asked_at_one_site(dist: Int) -> Bool:
    """(compile time) The laws whose reads in an Apple kernel are the asks of one function: the six standard ones and those of the
    further ones of `law_has_asks` (nct, ncf, betaprime, jf_skew_t, rdist, semicircular, audit w953b; levy_stable and landau, lane
    w1002) or that are asked through `site_ask` (von Mises on the circle and on a line, truncnorm, exponnorm; lane w953 round 5)."""
    return dist < ST_MORE or law_has_asks(law_row(dist)) or law_has_site(law_row(dist))


def _density_at_the_site(dist: Int) -> Bool:
    """(compile time) Those of them whose log density is an ask too."""
    return dist < ST_MORE or law_row(dist) == LAW_NCF or law_is_stable(law_row(dist))


@always_inline
def _law_ask[T: LawTable, DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, word: D64, side: Bool, asked: Bool, log: Bool, ask: Int,
                                     mut done: Bool) -> D64:
    """What `_one_site_term` reads of a law of `_asked_at_one_site`, ONE SITE IN AN APPLE KERNEL for what a caller reads of it at x
    (core/contin_d64.mojo's module note; core/law_table.mojo `LawTable`; `word`: `censored_block`'s, formed once a block).
    A standard law's `tail_ask` (core/law_six.mojo `_std_tail_ask`).
    A law of `law_has_asks`, `beta_ask` (`word` nct's second word of `nct_norms`, which the other laws do not read):
      D_BETA_VALUE  its lower or upper (`side`) tail, at any x; for `log` the tail of `side` that the logarithm of the
                    tail `asked` is read from, inside the support;
      D_BETA_FAR    the logarithm of the tail of `side` where it is below 1e-300;
      D_BETA_FRONT  the log density of ncf and the stable laws.
    `done` where the word is the logarithm asked for already (jf_skew_t's leading power). The betaprime and jf_skew_t logarithm
    is `d_log_beta_lower`'s of the tail asked for, so both its reads are of the shapes in that tail's order.
    A law of `law_has_site`, `site_ask` (`word` its `LawTable.word`, 0 for exponnorm):
      not `log`  its lower or upper (`side`) tail at any x;
      `log`      inside the support, the word that the logarithm of the tail `asked` is read from: the tail of
                 `side` (the caller turns to the other side above one half, and asks `far` where `site_is_far` says), or,
                 with `done`, that logarithm itself (truncnorm's; exponnorm's lower one up to log 1/2: above it the word is 1, so
                 the caller turns to the upper tail, as the public logarithm does);
      far        the logarithm of the tail of `side` that has left the float64 range.
    The calls of the other columns on the same operands."""
    comptime if DIST < ST_MORE:
        return T.tail_ask[DIST](x, s1, s2, side, ask)
    elif law_has_site(law_row(DIST)):
        return T.site_ask[DIST](x, s1, s2, s3, word, side, asked, log, ask == D_BETA_FAR, done)
    else:
        return T.beta_ask[DIST](x, s1, s2, s3, word, side, asked, log, ask, done)


@always_inline
def _law_other[T: LawTable, DIST: Int](x: D64, asked: Bool) -> Bool:
    """Whether the logarithm of the tail `asked` of a further law is read from the other one from the start: rdist and semicircular,
    whose one incomplete beta is the tail beyond |x| (core/law_maps_more.mojo `_round_log_tail`)."""
    comptime if law_has_site(law_row(DIST)):
        return False
    else:
        return T.beta_other[DIST](x, asked)


@always_inline
def _law_is_far[T: LawTable, DIST: Int](v: D64, other: Bool, x: D64) -> Bool:
    """Whether the tail v at x that a further law's logarithm was read from is followed by its far logarithm: the rules of the law's
    own logarithm (`cont_log_tail`, `d_log_beta_lower`, `_round_log_tail`)."""
    comptime if law_has_site(law_row(DIST)):
        return T.site_is_far[DIST](v, other, x)
    else:
        return T.beta_is_far[DIST](v, other)


@always_inline
def _one_site_term[T: LawTable, DIST: Int, SINGLE: Bool = False](low: D64, high: D64, z0: D64, z1: D64, s1: D64, s2: D64, s3: D64,
                                                                 shape: D64, log_scale: D64, word: D64) -> D64:
    """A row's term under a law of `_asked_at_one_site` IN AN APPLE KERNEL (lane w953 round 3, audit w953b): every read of the law
    is a turn at ONE site of `_law_ask`, because the Mojo compiler's Metal path inlines every call and the incomplete beta is
    some 600,000 instructions a site (the censored kernels of t, f and beta held it fourteen times and were 14 to 15
    million). The turns, each the call the other columns make (the table's `logpdf`, `log_tail`, `cdf`, `sf` and the further laws'
    reads), on the same operands in the same order:
      a known value        the log density at z0, less log(scale);
      below z1 / above z0  the tail asked for; above a half, the other one; below 1e-300, that tail's far logarithm
                           (`log_tail`'s rule; the normal's is `d_log_ndtr` at once; `_law_is_far`);
      between              F(z0), and then F(z1) up to one half, S(z0) and S(z1) above it.
    SINGLE (compile time): a tail's logarithm alone, below z1 or above z0 (`tail_logs_block`'s rows): neither a known value's
    density nor an interval's reads are compiled."""
    var known = not SINGLE and deq(low, high)
    comptime if not SINGLE and not _density_at_the_site(DIST):
        if known:
            return dsub(T.logpdf_at[DIST](z0, s1, s2, s3, shape, D64_ZERO), log_scale)
    var below = not known and deq(low, D64_NEG_INF)
    var single = not known and (SINGLE or below or deq(high, D64_INF))
    var at = z1 if below else z0
    var upper = single and not below
    comptime if DIST == ST_NORM:
        if single:
            return d_log_ndtr(dneg(at) if upper else at)
    var asked = upper
    var other = False
    comptime if DIST >= ST_MORE:
        if single:  # (`law_log_tail`'s values outside the support)
            if not dgt(at, T.lower[DIST](s1, s2, s3)):
                return D64_ZERO if upper else D64_NEG_INF
            if not dlt(at, T.upper[DIST](s1, s2, s3)):
                return D64_NEG_INF if upper else D64_ZERO
            other = _law_other[T, DIST](at, asked)
            upper = asked != other
    var ask = D_BETA_FRONT if known else D_BETA_VALUE
    var held = D64_ZERO
    var done = False
    for leg in range(3):  # small-loop(the reads of one row: at most three)
        var v = _law_ask[T, DIST](at, s1, s2, s3, word, upper, asked, single, ask, done)
        comptime if _density_at_the_site(DIST):
            if known:
                return dsub(v, log_scale)
        comptime if DIST != ST_NORM:
            if single:
                if done:
                    return dadd(v, D64_ZERO)  # (-0 as +0, as below: audit w1002a)
                if ask == D_BETA_FAR:
                    return _std_far_done(v, other)
                if not other and dgt(v, D64_HALF):
                    other = True
                    upper = not upper
                    continue
                var far: Bool
                comptime if DIST < ST_MORE:
                    far = dlt(v, _FAR_LEAST)
                else:
                    far = _law_is_far[T, DIST](v, other, at)
                if far:
                    ask = D_BETA_FAR
                    continue
                # (-0 as +0, as every law's own logarithm ends: where the other tail is 0 the sum was -0 here and +0 in the other
                # columns, a word of goodness_of_fit's samples; lane w1002)
                return dadd(sd_log1p(dneg(v)) if other else dlog(v), D64_ZERO)
        if leg == 0:
            if dgt(v, D64_HALF):
                upper = True
                continue
            held = v
        elif upper and leg == 1:
            held = v
        else:
            return dlog(dsub(held, v) if upper else dsub(v, held))
        at = z1
    return D64_NEG_INF  # (every path has answered)


@always_inline
def censored_block[T: LawTable, DIST: Int](t: Int, f: FP, q: IP):
    """q = [V, n, -, nb, PAR, REC, ..]; t = c nb + b: block b of the n rows of two float64 words at V under the c-th parameter
    row at PAR: five words (the two shapes, loc, scale, the third shape), six for a law with a fourth shape (compile time), as
    x_prep/stats_rows.mojo `_nll_block` reads them. The record: the finite terms' sum, the terms that are none, those that
    are infinite, 1 where a parameter is outside its domain, 0.
    THE LAW'S ROW (lane w815, the merge with lanes w808 and w810): DIST is a continuous distribution code of
    core/law_codes.mojo, and its row is `law_row(DIST)`: DIST - ST_MORE below the further
    discrete codes, LAW_INTEGRAL_FIRST on for the laws whose tails are an integral (irwinhall .. levy_stable). The density,
    both tails and their logarithms come through the reads the uncensored fit and the public methods use (`logpdf_at`,
    `cdf`, `sf`, `log_tail` of the table), the fourth shape with them; levy_stable's location is `dist_loc`'s."""
    var at = p(q, 0)
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    comptime WORDS = CENSORED_REC + 1 if dist_fourth(DIST) else CENSORED_REC
    var par = p(q, 4) + 2 * WORDS * c
    var s1 = _get_d(f, par)
    var s2 = _get_d(f, par + 2)
    var loc = _get_d(f, par + 4)
    var scale = _get_d(f, par + 6)
    var s3 = _get_d(f, par + 8)
    var s4 = D64_ZERO
    comptime if dist_fourth(DIST):
        s4 = _get_d(f, par + 10)
    var total = D64_ZERO
    var lost = 0
    var above = 0
    var outside = D64_ZERO
    if dgt(scale, D64_ZERO) and T.ok[DIST](s1, s2, s3, s4):
        var shape = D64_ZERO  # what the shape parameters alone put into each log density, once a block
        var word = D64_ZERO  # (an Apple kernel: a word of the shapes that the tails read, once a block: `word`, `nct_norms`)
        comptime if DIST >= ST_MORE:
            comptime if is_apple_gpu() and law_has_word(law_row(DIST)):
                # (lane w953 round 5: `log_shape`'s statement in its two halves, so its first half serves the rows' tails)
                word = T.word[DIST](s1, s2)
                shape = T.shape_of_word[DIST](word)
            elif is_apple_gpu() and law_row(DIST) == LAW_NCT:
                # (audit w953d: the tail rule's word of the shapes beside the density's, both at one site and once a block)
                var norms = nct_norms(s1, s2)
                shape = norms[0]
                word = norms[1]
            else:
                shape = T.log_shape[DIST](s1, s2, s3, s4)
            loc = dist_loc[DIST](loc, scale, s1, s2, s3)
        var log_scale = dlog(scale)
        for i in range(b * CENSORED_BLOCK, min(p(q, 1), (b + 1) * CENSORED_BLOCK)):  # one block's rows
            var low = _get_d(f, at + 4 * i)
            var high = _get_d(f, at + 4 * i + 2)
            var z0 = ddiv(dsub(low, loc), scale)
            var z1 = ddiv(dsub(high, loc), scale)
            var term: D64
            comptime if is_apple_gpu() and _asked_at_one_site(DIST):
                term = _one_site_term[T, DIST](low, high, z0, z1, s1, s2, s3, shape, log_scale, word)  # (one site, lane w953)
            else:
                if deq(low, high):
                    comptime if DIST >= ST_MORE:
                        term = dsub(T.logpdf_at[DIST](z0, s1, s2, s3, shape, s4), log_scale)
                    else:
                        term = dsub(T.logpdf[DIST](z0, s1, s2, s3, D64_ZERO), log_scale)
                else:
                    term = _beside_term[T, DIST](low, high, z0, z1, s1, s2, s3, s4)
            if disnan(term) or deq(term, D64_NEG_INF):
                lost += 1
            elif deq(term, D64_INF):
                above += 1
            else:
                total = dadd(total, term)
    else:
        outside = D64_ONE
    var rec = p(q, 5) + 2 * CENSORED_REC * t
    _put_d(f, rec, total)
    _put_d(f, rec + 2, dfrom_int(lost))
    _put_d(f, rec + 4, dfrom_int(above))
    _put_d(f, rec + 6, outside)
    _put_d(f, rec + 8, D64_ZERO)


@always_inline
def _tail_log[T: LawTable, DIST: Int](z: D64, upper: Bool, s1: D64, s2: D64, s3: D64, s4: D64, word: D64) -> D64:
    """log F(z), or for `upper` log S(z), of the standardized law. An Apple kernel reads it as the censored likelihood reads a row
    with one open end, the side a run-time word at one site of the law (of the row's two ends only which one is open is read: the
    other stands as 0); every other column makes the call of the side that the public logcdf and logsf make."""
    comptime if is_apple_gpu():
        var low = D64_ZERO if upper else D64_NEG_INF
        var high = D64_INF if upper else D64_ZERO
        comptime if _asked_at_one_site(DIST):
            return _one_site_term[T, DIST, True](low, high, z, z, s1, s2, s3, D64_ZERO, D64_ZERO, word)
        else:
            return _beside_term[T, DIST, True](low, high, z, z, s1, s2, s3, s4)
    else:
        if upper:
            return T.log_tail[DIST, False](z, s1, s2, s3, s4)
        return T.log_tail[DIST, True](z, s1, s2, s3, s4)


@always_inline
def tail_logs_block[T: LawTable, DIST: Int](t: Int, f: FP, q: IP):
    """q = [X, n, PAR, nb, ROW, LOGS]; t = line nb + b (lane w961a, goodness_of_fit: x_prep/stats_goodness_entry.mojo). Over block b of
    a line's n float64 values at X the logarithms of the law's lower and upper tail at each, two float64 words a value at LOGS,
    under the line's parameter row (`censored_block`'s words): the rows stand ROW float32 words apart from PAR on, 0 for one row
    of all lines. NaN for a parameter outside its domain. The two tails of a value are two turns of the one loop, so an Apple
    kernel holds the law's logarithm once (`_tail_log`)."""
    var n = p(q, 1)
    var nb = p(q, 3)
    var line = t // nb
    var b = t - line * nb
    var par = p(q, 2) + line * p(q, 4)
    var s1 = _get_d(f, par)
    var s2 = _get_d(f, par + 2)
    var loc = _get_d(f, par + 4)
    var scale = _get_d(f, par + 6)
    var s3 = _get_d(f, par + 8)
    var s4 = D64_ZERO
    comptime if dist_fourth(DIST):
        s4 = _get_d(f, par + 10)
    var inside = dgt(scale, D64_ZERO) and T.ok[DIST](s1, s2, s3, s4)
    var word = D64_ZERO  # (an Apple kernel: `censored_block`'s word of the shapes, once a block)
    if inside:
        comptime if DIST >= ST_MORE:
            comptime if is_apple_gpu() and law_has_word(law_row(DIST)):
                word = T.word[DIST](s1, s2)
            elif is_apple_gpu() and law_row(DIST) == LAW_NCT:
                word = nct_norms(s1, s2)[1]
            loc = dist_loc[DIST](loc, scale, s1, s2, s3)
    var at = p(q, 0) + 2 * n * line
    var logs = p(q, 5) + 4 * n * line
    var z = D64_ZERO
    for k in range(2 * b * CENSORED_BLOCK, 2 * min(n, (b + 1) * CENSORED_BLOCK)):  # one block's values, each its two tails
        var upper = (k & 1) == 1
        if not upper:
            z = ddiv(dsub(_get_d(f, at + k), loc), scale)  # (value k / 2, two float32 words)
        var v = D64_NAN
        if inside:
            v = _tail_log[T, DIST](z, upper, s1, s2, s3, s4, word)
        _put_d(f, logs + 2 * k, v)


@always_inline
def place_block(t: Int, f: FP, q: IP):
    """q = [X, n, DST, nb, -, REC, ..]; t = block of the n rows of two float32 values at X: the float32 value that stands for
    each at DST, and as the record's first word how many rows are censored."""
    var censored = 0
    for i in range(t * CENSORED_BLOCK, min(p(q, 1), (t + 1) * CENSORED_BLOCK)):  # one block's rows
        var low = dfrom_f32(ld(f, p(q, 0) + 2 * i))
        var high = dfrom_f32(ld(f, p(q, 0) + 2 * i + 1))
        var v = low
        if not deq(low, high):
            censored += 1
            if deq(low, D64_NEG_INF):
                v = high
            elif not deq(high, D64_INF):
                v = dmul(D64_HALF, dadd(low, high))
        st(f, p(q, 2) + i, dto_f32(v))
    var rec = p(q, 5) + 2 * CENSORED_REC * t
    _put_d(f, rec, dfrom_int(censored))
    for j in range(1, CENSORED_REC):  # small-loop(the record's words)
        _put_d(f, rec + 2 * j, D64_ZERO)
