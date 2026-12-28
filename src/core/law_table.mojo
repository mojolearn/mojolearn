# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT A ROW READS OF A LAW, AS A TABLE OF FUNCTIONS (lane w969, 2026-12-27): `LawTable`, whose static methods are the reads by a
distribution's code DIST (core/law_codes.mojo), and what is made of them alone, scipy.stats' methods at a location and a scale
(`dist_eval_of`, out of core/special_tails_eval.mojo unchanged). The stages of a law's rows (x_prep/stats_rows.mojo,
x_prep/stats_censored.mojo) take the table as a compile-time parameter, so the unit that compiles them for one group of laws
compiles that group's file and no other's.

THE TABLES: `SixLaws` (core/law_six.mojo), `FurtherLaws` (core/law_further.mojo), `MapsOf[FirstMaps]` and `MapsOf[MoreMaps]`
(core/law_maps.mojo over core/law_maps_first.mojo and core/law_maps_more.mojo), `LastLaws` (core/law_last.mojo), each of the codes
FIRST .. END - 1; and `AllLaws` (core/special_tails_eval.mojo), every code, for the library that is one file and the units that
hold every law. A read that a group's laws have none of is refused where a caller names it, at compile time.

Everything here folds away: DIST and the table are compile-time words and each method is the inlined call of the law's own
function. No law's body, no state."""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, deq, dexp, dgt, disnan, dlog, dlt, dmin,
    dmul, dneg, dsub,
)
from core.law_codes import (
    ST_CDF, ST_ISF, ST_LEVY_STABLE, ST_LOGCDF, ST_LOGPDF, ST_LOGSF, ST_MORE, ST_PPF, ST_SF,
)
from core.law_words import _E_300, _LN2, _PI
from core.special_d64 import sd_log1p


trait LawTable:
    #: the codes the table answers: FIRST .. END - 1
    comptime FIRST: Int
    comptime END: Int

    # ---- every continuous law

    @staticmethod
    def ok[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> Bool: ...

    @staticmethod
    def lower[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64: ...

    @staticmethod
    def upper[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64: ...

    @staticmethod
    def cdf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64: ...

    @staticmethod
    def sf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64: ...

    @staticmethod
    def ppf[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64: ...

    @staticmethod
    def isf[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64: ...

    @staticmethod
    def logpdf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64: ...

    @staticmethod
    def log_tail[DIST: Int, LOWER: Bool](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64: ...

    # ---- the six standard laws alone (core/law_six.mojo `_std_tail_ask`)

    @staticmethod
    def tail_ask[DIST: Int](z: D64, s1: D64, s2: D64, upper: Bool, ask: Int) -> D64: ...

    # ---- the laws from ST_MORE on (`law_tail_side` .. `law_site_is_far`)

    @staticmethod
    def tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64: ...

    @staticmethod
    def log_tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64: ...

    @staticmethod
    def log_shape[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64: ...

    @staticmethod
    def logpdf_at[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64, s4: D64) -> D64: ...

    @staticmethod
    def log_of_tail[DIST: Int](v: D64, other: Bool, x: D64, s1: D64, s2: D64, s3: D64, side: Bool) -> D64: ...

    @staticmethod
    def tail_or_log[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool, log: Bool) -> D64: ...

    @staticmethod
    def tail_far[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool, far: Bool) -> D64: ...

    @staticmethod
    def beta_ask[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, norm: D64, side: Bool, asked: Bool, log: Bool, ask: Int,
                            mut done: Bool) -> D64: ...

    @staticmethod
    def beta_other[DIST: Int](x: D64, asked: Bool) -> Bool: ...

    @staticmethod
    def beta_is_far[DIST: Int](v: D64, other: Bool) -> Bool: ...

    @staticmethod
    def word[DIST: Int](s1: D64, s2: D64) -> D64: ...

    @staticmethod
    def shape_of_word[DIST: Int](word: D64) -> D64: ...

    @staticmethod
    def site_ask[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, word: D64, side: Bool, asked: Bool, log: Bool, far: Bool,
                            mut done: Bool) -> D64: ...

    @staticmethod
    def site_is_far[DIST: Int](v: D64, other: Bool, x: D64) -> Bool: ...

    # ---- the laws on whole numbers (core/discrete_d64.mojo)

    @staticmethod
    def count_ok[DIST: Int](s1: D64, s2: D64, s3: D64) -> Bool: ...

    @staticmethod
    def count_end[DIST: Int, UPPER: Bool](s1: D64, s2: D64, s3: D64) -> D64: ...

    @staticmethod
    def count_eval[DIST: Int, METHOD: Int, INLINED: Bool](x: D64, s1: D64, s2: D64, s3: D64, loc: D64) -> D64: ...


# ================================================================ a tail's logarithm from a word of the law


#: a tail below this is read from its own logarithm (`_far_log_tail`). ONE WORD FOR EVERY LAW (lane w961: Student's was
#: 5e-301, because the far logarithm's continued fraction lost 1e-4 of itself at 1e15 degrees of freedom and the tail's own
#: word did not; core/tails_d64.mojo `_d_beta_fraction` holds its digits at every shape now, and the word of its own and the
#: function that chose it are deleted. BITS CHANGE: stats.t's logcdf / logsf where the tail is in [5e-301, 1e-300).)
comptime _FAR_LEAST = bitcast[DType.uint64](Float64(1.0e-300))


@always_inline
def _std_far_done(far_log: D64, other: Bool) -> D64:
    """A tail's logarithm from the far logarithm of the tail that was read: itself, or for `other` (the tail read was the
    complement, below 1e-300) log1p of minus it, to the last denormal; where that complement is 0 outside the support,
    0: SciPy's wrapper places 0.0 there (log1p(-0.0) would be -0.0; lane w866)."""
    if not other:
        return far_log
    var w = dexp(far_log)
    if deq(w, D64_ZERO):
        return D64_ZERO
    return sd_log1p(dneg(w))


@always_inline
def law_tail_is_lost(v: D64) -> Bool:
    """`law_log_of_tail`'s rule: the logarithm of the tail v is the far one."""
    return not dgt(v, _E_300)


@always_inline
def law_log_is_high(v: D64) -> Bool:
    """The logarithm of a tail above one half: it is read from the other one's (`law_log_beside`)."""
    return dgt(v, dneg(_LN2))


@always_inline
def law_log_beside(v: D64) -> D64:
    """The logarithm of a tail from the other one's logarithm v."""
    return sd_log1p(dneg(dmin(D64_ONE, dexp(v))))


# ================================================================ scipy.stats' methods at a location and a scale


@always_inline
def dist_loc[DIST: Int](loc: D64, scale: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The location the standardized law is moved by: loc, but for levy_stable at alpha = 1 in Nolan's S1 parameterization, where a
    scaled law is moved by 2 beta scale log(scale) / pi too (scipy.stats.levy_stable)."""
    comptime if DIST == ST_LEVY_STABLE:
        if deq(s1, D64_ONE) and deq(s3, D64_ZERO):
            return dadd(loc, ddiv(dmul(dmul(D64_TWO, s2), dmul(scale, dlog(scale))), _PI))
        return loc
    else:
        return loc


def dist_eval_of[T: LawTable, DIST: Int, METHOD: Int](x: D64, s1: D64, s2: D64, loc_in: D64, scale: D64, s3: D64,
                                                      s4: D64) -> D64:
    """scipy.stats.<DIST>.<METHOD>(x, shapes, loc, scale) (core/special_tails_eval.mojo's module note), the law's reads through its
    table T; s3 is read where `dist_third` says, s4 where `dist_fourth` does."""
    if disnan(x) or disnan(loc_in) or disnan(scale) or not dgt(scale, D64_ZERO) or not T.ok[DIST](s1, s2, s3, s4):
        return D64_NAN
    var loc = dist_loc[DIST](loc_in, scale, s1, s2, s3)
    comptime if METHOD == ST_PPF or METHOD == ST_ISF:
        if dlt(x, D64_ZERO) or dgt(x, D64_ONE):
            return D64_NAN
        var v: D64
        comptime if METHOD == ST_PPF:
            if deq(x, D64_ZERO):
                v = T.lower[DIST](s1, s2, s3)
            elif deq(x, D64_ONE):
                v = T.upper[DIST](s1, s2, s3)
            else:
                v = T.ppf[DIST](x, s1, s2, s3, s4)
        else:
            if deq(x, D64_ONE):
                v = T.lower[DIST](s1, s2, s3)
            elif deq(x, D64_ZERO):
                v = T.upper[DIST](s1, s2, s3)
            else:
                v = T.isf[DIST](x, s1, s2, s3, s4)
        return dadd(loc, dmul(scale, v))
    else:
        var z = ddiv(dsub(x, loc), scale)
        comptime if DIST >= ST_MORE:
            if disnan(z):
                return D64_NAN  # (an infinite x beside an infinite loc or scale)
        comptime if METHOD == ST_CDF:
            return T.cdf[DIST](z, s1, s2, s3, s4)
        elif METHOD == ST_SF:
            return T.sf[DIST](z, s1, s2, s3, s4)
        elif METHOD == ST_LOGCDF or METHOD == ST_LOGSF:
            return T.log_tail[DIST, METHOD == ST_LOGCDF](z, s1, s2, s3, s4)
        else:
            var lp = dsub(T.logpdf[DIST](z, s1, s2, s3, s4), dlog(scale))
            comptime if METHOD == ST_LOGPDF:
                return lp
            else:
                if deq(lp, D64_NEG_INF):
                    return D64_ZERO
                if deq(lp, D64_INF):
                    return D64_INF
                return dexp(lp)
