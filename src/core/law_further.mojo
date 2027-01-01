# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE 36 LAWS OF core/contin_d64.mojo AS A ROW READS THEM (codes 13 .. 48 of core/law_codes.mojo; lane w969, 2026-12-27): `FurtherLaws`,
a table whose every read is the call that core/contin_laws.mojo made of that file for a row below CONT_COUNT, unchanged. The laws'
bodies stay where they are.

No state, no allocation, no launch."""
from core.contin_d64 import (
    CONT_COUNT, CONT_NCF, CONT_NCT, CONT_NCX2, CONT_TRUNCNORM, CONT_VONMISES, _log_of_tail, _mass_over_density, cont_beta_ask,
    cont_has_asks, cont_log_shape, cont_log_tail, cont_log_tail_side, cont_logpdf_at, cont_lower, cont_ok, cont_quantile, cont_tail,
    cont_tail_side, cont_upper, truncnorm_log_side, vm_ask, vm_whole,
)
from core.d64_words import (
    D64, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dexp, dge, dgt, dle, dlog, dlt, dmul,
)
from core.law_codes import (
    LAW_FURTHER_COUNT, LAW_NCF, LAW_NCT, LAW_NCX2, LAW_TRUNCNORM, LAW_VONMISES, ST_MAPS, ST_MORE,
)
from core.law_kinds import law_has_asks, law_row
from core.law_table import LawTable
from core.law_words import _E_300, _PI
from core.tails_d64 import D_BETA_VALUE


@always_inline
def check_further_rows():
    """core/law_codes.mojo's numbers of these laws are core/contin_d64.mojo's own (no code at run time)."""
    comptime assert (LAW_FURTHER_COUNT == CONT_COUNT and LAW_TRUNCNORM == CONT_TRUNCNORM and LAW_VONMISES == CONT_VONMISES
                     and LAW_NCT == CONT_NCT and LAW_NCX2 == CONT_NCX2 and LAW_NCF == CONT_NCF), (
        "core/law_codes.mojo: the rows it names of the first 36 are core/contin_d64.mojo's")
    comptime for dist in range(CONT_COUNT):
        comptime assert law_has_asks(dist) == cont_has_asks(dist), (
            "core/law_codes.mojo law_has_asks names other laws of the first 36 than core/contin_d64.mojo cont_has_asks")


def further_logpdf[ROW: Int](z: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The log density of the standardized law; -inf outside the support and at an infinite z."""
    check_further_rows()
    return cont_logpdf_at[ROW](z, s1, s2, s3, cont_log_shape[ROW](s1, s2))


@always_inline
def further_beta_ask[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, norm: D64, side: Bool, log: Bool, ask: Int) -> D64:
    """`law_beta_ask` (core/contin_laws.mojo) of nct and ncf, the row DIST; `norm` nct's second word of `nct_norms`."""
    if ask == D_BETA_VALUE and not log:
        if not dgt(x, cont_lower[DIST](s1, s2)):
            return D64_ONE if side else D64_ZERO
        if not dlt(x, cont_upper[DIST](s1, s2)):
            return D64_ZERO if side else D64_ONE
    return cont_beta_ask[DIST, True](x, s1, s2, s3, side, ask, norm)


@always_inline
def further_site_ask[DIST: Int](x: D64, s1: D64, s2: D64, word: D64, side: Bool, log: Bool, far: Bool, mut done: Bool) -> D64:
    """`law_site_ask` (core/contin_laws.mojo) of truncnorm and von Mises on the circle, the row DIST."""
    if not log:
        if not dgt(x, cont_lower[DIST](s1, s2)):
            return D64_ONE if side else D64_ZERO
        if not dlt(x, cont_upper[DIST](s1, s2)):
            return D64_ZERO if side else D64_ONE
    comptime if DIST == CONT_TRUNCNORM:
        var r = truncnorm_log_side(x, s1, s2, word, side)
        done = log
        return dadd(r, D64_ZERO) if log else dexp(r)
    else:
        comptime assert DIST == CONT_VONMISES, "core/law_further.mojo: a law without this site"
        return vm_ask(x, s1, word, side, far)


@always_inline
def further_site_is_far[DIST: Int](v: D64, other: Bool, x: D64) -> Bool:
    """`law_site_is_far` of the same two: the rules of `cont_log_tail` (von Mises: inside one turn, a tail not below 0)."""
    comptime if DIST == CONT_TRUNCNORM:
        return False
    else:
        return not other and dlt(v, _E_300) and dge(v, D64_ZERO) and dle(dabs(x), _PI)


struct FurtherLaws(LawTable):
    """Codes ST_MORE .. ST_MAPS - 1, the row `law_row`(DIST)."""
    comptime FIRST = ST_MORE
    comptime END = ST_MAPS

    @staticmethod
    @always_inline
    def ok[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> Bool:
        return cont_ok[law_row(DIST)](s1, s2, s3)

    @staticmethod
    @always_inline
    def lower[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        return cont_lower[law_row(DIST)](s1, s2)

    @staticmethod
    @always_inline
    def upper[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        return cont_upper[law_row(DIST)](s1, s2)

    @staticmethod
    @always_inline
    def cdf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return cont_tail[law_row(DIST), False](z, s1, s2, s3)

    @staticmethod
    @always_inline
    def sf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return cont_tail[law_row(DIST), True](z, s1, s2, s3)

    @staticmethod
    @always_inline
    def ppf[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return cont_quantile[law_row(DIST), False](q, s1, s2, s3)

    @staticmethod
    @always_inline
    def isf[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return cont_quantile[law_row(DIST), True](q, s1, s2, s3)

    @staticmethod
    @always_inline
    def logpdf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return further_logpdf[law_row(DIST)](z, s1, s2, s3)

    @staticmethod
    @always_inline
    def log_tail[DIST: Int, LOWER: Bool](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return cont_log_tail[law_row(DIST), not LOWER](z, s1, s2, s3)

    @staticmethod
    @always_inline
    def tail_ask[DIST: Int](z: D64, s1: D64, s2: D64, upper: Bool, ask: Int) -> D64:
        comptime assert DIST < ST_MORE, "core/law_further.mojo: a standard law's read"
        return D64_NAN

    @staticmethod
    @always_inline
    def tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
        return cont_tail_side[law_row(DIST)](x, s1, s2, s3, upper)

    @staticmethod
    @always_inline
    def log_tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
        return cont_log_tail_side[law_row(DIST)](x, s1, s2, s3, upper)

    @staticmethod
    @always_inline
    def log_shape[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return cont_log_shape[law_row(DIST)](s1, s2)

    @staticmethod
    @always_inline
    def logpdf_at[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64, s4: D64) -> D64:
        return cont_logpdf_at[law_row(DIST)](x, s1, s2, s3, shape)

    @staticmethod
    @always_inline
    def log_of_tail[DIST: Int](v: D64, other: Bool, x: D64, s1: D64, s2: D64, s3: D64, side: Bool) -> D64:
        return _log_of_tail[law_row(DIST)](v, other, x, s1, s2, s3, side)

    @staticmethod
    @always_inline
    def tail_or_log[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool, log: Bool) -> D64:
        comptime assert DIST >= ST_MAPS, "core/law_further.mojo: a law whose tail is no logarithm"
        return D64_NAN

    @staticmethod
    @always_inline
    def tail_far[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool, far: Bool) -> D64:
        comptime assert DIST >= ST_MAPS, "core/law_further.mojo: a law whose far logarithm is its own"
        return D64_NAN

    @staticmethod
    @always_inline
    def beta_ask[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, norm: D64, side: Bool, asked: Bool, log: Bool, ask: Int,
                            mut done: Bool) -> D64:
        return further_beta_ask[law_row(DIST)](x, s1, s2, s3, norm, side, log, ask)

    @staticmethod
    @always_inline
    def beta_other[DIST: Int](x: D64, asked: Bool) -> Bool:
        return False

    @staticmethod
    @always_inline
    def beta_is_far[DIST: Int](v: D64, other: Bool) -> Bool:
        return dlt(v, _E_300)

    @staticmethod
    @always_inline
    def word[DIST: Int](s1: D64, s2: D64) -> D64:
        comptime if law_row(DIST) == CONT_TRUNCNORM:
            return _mass_over_density(s1, s2)
        else:
            return vm_whole(s1)

    @staticmethod
    @always_inline
    def shape_of_word[DIST: Int](word: D64) -> D64:
        comptime if law_row(DIST) == CONT_TRUNCNORM:
            return word
        else:
            return dlog(dmul(D64_TWO, word))

    @staticmethod
    @always_inline
    def site_ask[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, word: D64, side: Bool, asked: Bool, log: Bool, far: Bool,
                            mut done: Bool) -> D64:
        return further_site_ask[law_row(DIST)](x, s1, s2, word, side, log, far, done)

    @staticmethod
    @always_inline
    def site_is_far[DIST: Int](v: D64, other: Bool, x: D64) -> Bool:
        return further_site_is_far[law_row(DIST)](v, other, x)

    @staticmethod
    @always_inline
    def count_ok[DIST: Int](s1: D64, s2: D64, s3: D64) -> Bool:
        comptime assert DIST < ST_MORE, "core/law_further.mojo: no law here is on whole numbers"
        return False

    @staticmethod
    @always_inline
    def count_end[DIST: Int, UPPER: Bool](s1: D64, s2: D64, s3: D64) -> D64:
        comptime assert DIST < ST_MORE, "core/law_further.mojo: no law here is on whole numbers"
        return D64_NAN

    @staticmethod
    @always_inline
    def count_eval[DIST: Int, METHOD: Int, INLINED: Bool](x: D64, s1: D64, s2: D64, s3: D64, loc: D64) -> D64:
        comptime assert DIST < ST_MORE, "core/law_further.mojo: no law here is on whole numbers"
        return D64_NAN
