# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT THE 56 MAPS HAVE IN COMMON (codes 49 .. 104 of core/law_codes.mojo; out of core/contin_laws.mojo, lane w969, 2026-12-27; the
statements are the ones that stood there): the tails at any x, their logarithms, the density and the quantile of the standardized
law, each a chain over the kinds of map (core/contin_laws.mojo THE LAWS ARE MAPS). A map's own arms are the methods of a `MapBodies`:
`FirstMaps` (core/law_maps_first.mojo, alpha .. jf_skew_t) and `MoreMaps` (core/law_maps_more.mojo, kappa3 .. wrapcauchy); the maps of
the gamma law, which stand in both halves, are core/law_gamma.mojo's.

`MapsOf[B]` is the table of one half that a row reads (core/law_table.mojo). A unit that holds one half's rows compiles this file,
core/law_gamma.mojo and that half's file: an edit of a map rebuilds no unit of the other half's rows, an edit here those of both.

No state, no allocation, no launch: bodies that inline into the host loop and every kernel."""
from std.sys.info import is_apple_gpu
from core.contin_d64 import SolvedLaw, gamma_low_quantile, quantile_solve, vm_whole
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dgt, disnan, dle, dlog, dlt,
    dmax, dmul, dneg, dsub,
)
from core.law_codes import (
    LAW_BURR, LAW_BURR12, LAW_DWEIBULL, LAW_EXPONNORM, LAW_FOLDNORM, LAW_GENGAMMA, LAW_INTEGRAL_FIRST, LAW_INVWEIBULL, LAW_KAPPA3,
    LAW_MIELKE, LAW_NAKAGAMI, LAW_PEARSON3, LAW_REL_BREITWIGNER, LAW_RICE, LAW_VONMISES_LINE, ST_MORE,
)
from core.law_kinds import (
    _far_is_even, _is_by_sides, _is_cut, _is_gamma_map, _is_round, _is_solved, _log_by_row, _one_site, _side, law_row,
)
from core.law_gamma import (
    _gamma_falls, _gamma_log_tail, _gamma_own_log, _gamma_quantile, _gamma_tail, _gamma_tail_far, _gamma_tail_side,
)
from core.law_table import LawTable
from core.law_words import (
    _E_300, _HALF_E_300, _LN2, _burr_shapes, _log_expm1, _log_ratio, _rate,
)
from core.special_d64 import sd_expm1, sd_log1mexp, sd_log1p
from core.tails_d64 import D_BETA_VALUE, d_gamma_inv_of


trait MapBodies:
    """One half of the maps: the arms of the chains below, each by the law's row DIST (core/law_codes.mojo LAW_*)."""
    #: the codes of its laws: FIRST .. END - 1
    comptime FIRST: Int
    comptime END: Int

    # ---- the domain and the support

    @staticmethod
    def ok[DIST: Int](s1: D64, s2: D64, s3: D64) -> Bool: ...

    @staticmethod
    def lower[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64: ...

    @staticmethod
    def upper[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64: ...

    # ---- the hazards (`_side` not 0): E(x), its logarithm where it is below 1e-300, x with E(x) = e = e^w

    @staticmethod
    def hazard[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64) -> D64: ...

    @staticmethod
    def hazard_log_of[DIST: Int](x: D64, e: D64, s1: D64, s2: D64) -> D64: ...

    @staticmethod
    def hazard_inverse[DIST: Int](w: D64, e: D64, s1: D64, s2: D64, s3: D64) -> D64: ...

    # ---- inside the support, of a map with no hazard and none of the gamma law's

    @staticmethod
    def inside[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
        """The lower or UPPER tail."""
        ...

    @staticmethod
    def inside_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
        """In an Apple kernel, the tail with the side a run-time word, of a law of `_one_site` or a cut hazard."""
        ...

    @staticmethod
    def log_inside[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
        """The logarithm of a tail of a law of `_log_by_row`."""
        ...

    @staticmethod
    def log_inside_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
        """In an Apple kernel, the same with the side a run-time word, of a cut hazard and von Mises on a line."""
        ...

    @staticmethod
    def far_log[DIST: Int, UPPER: Bool](x: D64, own: D64, s1: D64, s2: D64, s3: D64) -> D64:
        """The logarithm of a tail `own` that has left the float64 range (below 1e-300: lane w831), from the law's own logarithm
        there."""
        ...

    @staticmethod
    def rice_log_of[DIST: Int](v: D64, x: D64, s1: D64, side: Bool) -> D64:
        """rice's logarithm of the tail v of `side`, below 1e-300 (`maps_log_of_tail`)."""
        ...

    @staticmethod
    def beta_ask[DIST: Int](x: D64, s1: D64, s2: D64, side: Bool, asked: Bool, log: Bool, ask: Int, mut done: Bool) -> D64:
        """`law_beta_ask` inside the support."""
        ...

    @staticmethod
    def site_ask[DIST: Int](x: D64, s1: D64, word: D64, side: Bool, asked: Bool, log: Bool, far: Bool, mut done: Bool) -> D64:
        """`law_site_ask` inside the support."""
        ...

    # ---- the density

    @staticmethod
    def log_shape[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        """What the shape parameters alone put into the log density, 0 for a law that has no such word."""
        ...

    @staticmethod
    def density[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64) -> D64:
        """The log density at a finite x of the closed support."""
        ...

    # ---- the quantiles: a law's own, or the two sides of a law of `_is_by_sides` at a tail of at most a half

    @staticmethod
    def quantile[DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64, s3: D64) -> D64: ...

    @staticmethod
    def by_lower[DIST: Int](q: D64, s1: D64, s2: D64) -> D64: ...

    @staticmethod
    def by_upper[DIST: Int](q: D64, s1: D64, s2: D64) -> D64: ...


# ================================================================ the tails


@always_inline
def maps_tail_side[B: MapBodies, DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """`maps_tail` with the side a word: a law without a one-site form, and every law but in an Apple kernel, is the call of that
    side (a compile-time side folds to it)."""
    comptime if is_apple_gpu() and (_one_site(DIST) or _is_gamma_map(DIST) or _is_cut(DIST)):
        if not dgt(x, B.lower[DIST](s1, s2, s3)):
            return D64_ONE if upper else D64_ZERO
        if not dlt(x, B.upper[DIST](s1, s2, s3)):
            return D64_ZERO if upper else D64_ONE
        comptime if _is_gamma_map(DIST):
            return _gamma_tail_side[DIST](x, s1, s2, upper)
        else:
            return B.inside_side[DIST](x, s1, s2, s3, upper)  # (a cut hazard's `inside`, the side a word: lane w953 round 5)
    else:
        return maps_tail[B, DIST, True](x, s1, s2, s3) if upper else maps_tail[B, DIST, False](x, s1, s2, s3)


@always_inline
def _log_inside_side[B: MapBodies, DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """`maps_log_tail` of a law of `_one_site` inside its support, in an Apple kernel: the tail asked for, and where it is above 1/2
    the other one, are two turns at one site."""
    var side = upper
    var other = False
    var v = D64_ZERO
    for _ in range(2):  # small-loop(two tails of one value)
        v = B.inside_side[DIST](x, s1, s2, s3, side)
        if other or not dgt(v, D64_HALF):
            break
        other = True
        side = not upper
    return maps_log_of_tail[B, DIST](v, other, x, s1, s2, s3, side)


@always_inline
def maps_log_of_tail[B: MapBodies, DIST: Int](v: D64, other: Bool, x: D64, s1: D64, s2: D64, s3: D64, side: Bool) -> D64:
    """The logarithm asked for, of a law of `law_log_is_of_tail` inside its support, from the tail v of `side` that was read last:
    that tail's own, or for `other` log1p of less it."""
    if other:
        return sd_log1p(dneg(v))
    comptime if DIST == LAW_DWEIBULL:
        # (`maps_log_tail`'s own statement for a tail up to one half: the hazard itself, at any depth)
        return dneg(dadd(_LN2, _rate(s1, dabs(x)))) if not deq(x, D64_ZERO) else dneg(_LN2)
    else:
        if dgt(v, _E_300):
            return dlog(v)
        comptime if DIST == LAW_RICE:
            return B.rice_log_of[DIST](v, x, s1, side)
        elif DIST == LAW_PEARSON3:
            return _gamma_own_log[DIST](x, s1, s2, side)
        elif _far_is_even(DIST):
            return B.far_log[DIST, True](x, v, s1, s2, s3)
        else:
            return B.far_log[DIST, True](x, v, s1, s2, s3) if side else B.far_log[DIST, False](x, v, s1, s2, s3)


@always_inline
def maps_log_tail_side[B: MapBodies, DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """`maps_log_tail` with the side a word, as `maps_tail_side`."""
    comptime if is_apple_gpu() and (_one_site(DIST) or (_is_gamma_map(DIST) and DIST != LAW_PEARSON3) or _is_cut(DIST)
                                    or DIST == LAW_VONMISES_LINE):
        # (lane w953 round 5: `maps_log_tail`'s rows of the cut hazards and von Mises on a line are of one form for both sides)
        if not dgt(x, B.lower[DIST](s1, s2, s3)):
            return D64_ZERO if upper else D64_NEG_INF
        if not dlt(x, B.upper[DIST](s1, s2, s3)):
            return D64_NEG_INF if upper else D64_ZERO
        var r: D64
        comptime if _one_site(DIST):
            r = _log_inside_side[B, DIST](x, s1, s2, s3, upper)
        elif _is_gamma_map(DIST):
            r = _gamma_own_log[DIST](x, s1, s2, upper)
        else:
            r = B.log_inside_side[DIST](x, s1, s2, s3, upper)
        return dadd(r, D64_ZERO)  # (-0 as +0)
    else:
        return maps_log_tail[B, DIST, True](x, s1, s2, s3) if upper else maps_log_tail[B, DIST, False](x, s1, s2, s3)


def maps_tail[B: MapBodies, DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """P(X <= x), or P(X > x) for UPPER, at any x, each formed on its own side."""
    if not dgt(x, B.lower[DIST](s1, s2, s3)):
        return D64_ONE if UPPER else D64_ZERO
    if not dlt(x, B.upper[DIST](s1, s2, s3)):
        return D64_ZERO if UPPER else D64_ONE
    comptime SIDE = _side(DIST)
    comptime if SIDE != 0:
        var e = B.hazard[DIST](x, s1, s2, s3)
        comptime if UPPER == (SIDE == 1):
            return dexp(dneg(e))
        else:
            return dneg(sd_expm1(dneg(e)))
    elif _is_gamma_map(DIST):
        return _gamma_tail[DIST, UPPER](x, s1, s2)
    else:
        return B.inside[DIST, UPPER](x, s1, s2, s3)


def maps_log_tail[B: MapBodies, DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """log P(X <= x) or log P(X > x): the map's own logarithm where it has one, else the logarithm of the tail up to one half
    and log1p of the other tail above."""
    if not dgt(x, B.lower[DIST](s1, s2, s3)):
        return D64_ZERO if UPPER else D64_NEG_INF
    if not dlt(x, B.upper[DIST](s1, s2, s3)):
        return D64_NEG_INF if UPPER else D64_ZERO
    var r: D64
    comptime SIDE = _side(DIST)
    comptime if SIDE != 0:
        var e = B.hazard[DIST](x, s1, s2, s3)
        comptime if UPPER == (SIDE == 1):
            r = dneg(e)
        else:
            r = sd_log1mexp(e) if dgt(e, _E_300) else B.hazard_log_of[DIST](x, e, s1, s2)
    elif is_apple_gpu() and _one_site(DIST):
        r = _log_inside_side[B, DIST](x, s1, s2, s3, UPPER)
    elif _is_gamma_map(DIST):
        r = _gamma_log_tail[DIST, UPPER](x, s1, s2)
    elif _log_by_row(DIST, UPPER):
        r = B.log_inside[DIST, UPPER](x, s1, s2, s3)
    else:
        var own = maps_tail[B, DIST, UPPER](x, s1, s2, s3)
        if dgt(own, D64_HALF):
            r = sd_log1p(dneg(maps_tail[B, DIST, not UPPER](x, s1, s2, s3)))
        else:
            comptime if DIST == LAW_DWEIBULL:
                r = dneg(dadd(_LN2, _rate(s1, dabs(x)))) if not deq(x, D64_ZERO) else dneg(_LN2)
            else:
                r = dlog(own) if dgt(own, _E_300) else B.far_log[DIST, UPPER](x, own, s1, s2, s3)
    return dadd(r, D64_ZERO)  # (-0 as +0)


# ================================================================ the density


@always_inline
def maps_logpdf_at[B: MapBodies, DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64) -> D64:
    """`maps_logpdf` with the law's `log_shape` of the parameters given."""
    if disnan(x):
        return D64_NAN
    if (dlt(x, B.lower[DIST](s1, s2, s3)) or dgt(x, B.upper[DIST](s1, s2, s3)) or deq(dabs(x), D64_INF)):
        return D64_NEG_INF
    return B.density[DIST](x, s1, s2, s3, shape)


def maps_logpdf[B: MapBodies, DIST: Int](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The log density of the standardized law; -inf outside the support and at an infinite x."""
    return maps_logpdf_at[B, DIST](x, s1, s2, s3, B.log_shape[DIST](s1, s2, s3))


# ================================================================ the quantiles


struct _LawRow[B: MapBodies, DIST: Int](SolvedLaw):
    """Row DIST of the half B as core/contin_d64.mojo `quantile_solve` reads it."""
    comptime ASKS: Bool = False  # (their densities hold no large part of their tails)

    @staticmethod
    @always_inline
    def ask(x: D64, s1: D64, s2: D64, s3: D64, upper: Bool, density: Bool) -> D64:
        return D64_NAN

    @staticmethod
    @always_inline
    def tail(x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
        return maps_tail[Self.B, Self.DIST, True](x, s1, s2, s3) if upper else maps_tail[Self.B, Self.DIST, False](x, s1, s2, s3)

    @staticmethod
    @always_inline
    def log_shape(s1: D64, s2: D64, s3: D64) -> D64:
        return Self.B.log_shape[Self.DIST](s1, s2, s3)

    @staticmethod
    @always_inline
    def logpdf_at(x: D64, s1: D64, s2: D64, s3: D64, shape: D64) -> D64:
        return maps_logpdf_at[Self.B, Self.DIST](x, s1, s2, s3, shape)

    @staticmethod
    @always_inline
    def low_quantile(p: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
        return D64_NAN  # (none of these laws is piled at 0: core/contin_d64.mojo `quantile_solve` goes on)


def _law_solve[B: MapBodies, DIST: Int, UPPER: Bool](p: D64, s1: D64) -> D64:
    """x whose lower (or UPPER) tail is p, 0 < p <= 1/2, of exponnorm (over x) and of foldnorm, kstwobign and rel_breitwigner
    (over log x): core/contin_d64.mojo `quantile_solve` from the law's centre."""
    return _law_solve_side[B, DIST](p, s1, UPPER)


@always_inline
def _law_solve_side[B: MapBodies, DIST: Int](p: D64, s1: D64, upper: Bool) -> D64:
    """`_law_solve` with the side a word (core/contin_d64.mojo's module note, ONE SITE)."""
    comptime LOG = DIST != LAW_EXPONNORM
    var w = D64_ZERO
    var step = D64_ONE
    comptime if DIST == LAW_EXPONNORM:
        w = s1
        step = dadd(D64_ONE, s1)
    elif DIST == LAW_FOLDNORM or DIST == LAW_REL_BREITWIGNER:
        w = dlog(dmax(D64_ONE, s1))
    return quantile_solve[_LawRow[B, DIST], LOG](p, w, step, s1, D64_ZERO, D64_ZERO, upper)


def maps_quantile[B: MapBodies, DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """x whose lower tail (or, for UPPER, whose upper tail) is q, 0 < q < 1: the complement 1 - q is formed only where it is
    exact (q >= 1/2) or through log1p."""
    comptime SIDE = _side(DIST)
    comptime if SIDE != 0:
        var e = dneg(dlog(q)) if UPPER == (SIDE == 1) else dneg(sd_log1p(dneg(q)))
        return B.hazard_inverse[DIST](dlog(e), e, s1, s2, s3)
    elif _is_gamma_map(DIST):
        return _gamma_quantile[DIST, UPPER](q, s1, s2)
    elif _is_by_sides(DIST):
        var low = dle(q, D64_HALF)
        var p = q if low else dsub(D64_ONE, q)
        return B.by_upper[DIST](p, s1, s2) if low == UPPER else B.by_lower[DIST](p, s1, s2)
    elif _is_solved(DIST):
        comptime if is_apple_gpu():
            var asked = dle(q, D64_HALF)
            return _law_solve_side[B, DIST](q if asked else dsub(D64_ONE, q), s1, asked == UPPER)
        else:
            if dle(q, D64_HALF):
                return _law_solve[B, DIST, UPPER](q, s1)
            return _law_solve[B, DIST, not UPPER](dsub(D64_ONE, q), s1)
    else:
        return B.quantile[DIST, UPPER](q, s1, s2, s3)


def law_log_quantile[DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64) -> D64:
    """log x of `law_quantile` of an `is_power_law` law, so x - 1 keeps its digits (lane w831)."""
    comptime SIDE = _side(DIST)
    comptime if DIST == LAW_GENGAMMA or DIST == LAW_NAKAGAMI:
        var high = _gamma_falls[DIST](s1, s2) != UPPER
        var y = d_gamma_inv_of(s1, q, high)
        if dlt(y, _E_300):
            var ly = gamma_low_quantile[True](s1, q) if high else gamma_low_quantile[False](s1, q)
            return ddiv(ly, s2) if DIST == LAW_GENGAMMA else dmul(D64_HALF, dsub(ly, dlog(s1)))
        return ddiv(dlog(y), s2) if DIST == LAW_GENGAMMA else dmul(D64_HALF, _log_ratio(y, s1))
    else:
        var e = dneg(dlog(q)) if UPPER == (SIDE == 1) else dneg(sd_log1p(dneg(q)))
        comptime if DIST == LAW_BURR12:
            return ddiv(_log_expm1(ddiv(e, s2)), s1)
        elif DIST == LAW_INVWEIBULL:
            return dneg(ddiv(dlog(e), s1))
        elif DIST == LAW_KAPPA3:
            return ddiv(dsub(dlog(s1), _log_expm1(dmul(s1, e))), s1)
        else:
            comptime assert DIST == LAW_BURR or DIST == LAW_MIELKE, "a law that is no power"
            var cd = _burr_shapes[DIST](s1, s2)
            return dneg(ddiv(_log_expm1(ddiv(e, cd[1])), cd[0]))


# ================================================================ the table of one half


struct MapsOf[B: MapBodies](LawTable):
    """The codes of the half B, the row `law_row`(DIST): one table, the half its compile-time parameter. A law that a half has not is
    a compile-time refusal in its file."""
    comptime FIRST = Self.B.FIRST
    comptime END = Self.B.END

    @staticmethod
    @always_inline
    def ok[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> Bool:
        return Self.B.ok[law_row(DIST)](s1, s2, s3)

    @staticmethod
    @always_inline
    def lower[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        return Self.B.lower[law_row(DIST)](s1, s2, s3)

    @staticmethod
    @always_inline
    def upper[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        return Self.B.upper[law_row(DIST)](s1, s2, s3)

    @staticmethod
    @always_inline
    def cdf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return maps_tail[Self.B, law_row(DIST), False](z, s1, s2, s3)

    @staticmethod
    @always_inline
    def sf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return maps_tail[Self.B, law_row(DIST), True](z, s1, s2, s3)

    @staticmethod
    @always_inline
    def ppf[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return maps_quantile[Self.B, law_row(DIST), False](q, s1, s2, s3)

    @staticmethod
    @always_inline
    def isf[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return maps_quantile[Self.B, law_row(DIST), True](q, s1, s2, s3)

    @staticmethod
    @always_inline
    def logpdf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return maps_logpdf[Self.B, law_row(DIST)](z, s1, s2, s3)

    @staticmethod
    @always_inline
    def log_tail[DIST: Int, LOWER: Bool](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return maps_log_tail[Self.B, law_row(DIST), not LOWER](z, s1, s2, s3)

    @staticmethod
    @always_inline
    def tail_ask[DIST: Int](z: D64, s1: D64, s2: D64, upper: Bool, ask: Int) -> D64:
        comptime assert DIST < ST_MORE, "core/law_maps.mojo: a standard law's read"
        return D64_NAN

    @staticmethod
    @always_inline
    def tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
        return maps_tail_side[Self.B, law_row(DIST)](x, s1, s2, s3, upper)

    @staticmethod
    @always_inline
    def log_tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
        return maps_log_tail_side[Self.B, law_row(DIST)](x, s1, s2, s3, upper)

    @staticmethod
    @always_inline
    def log_shape[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return Self.B.log_shape[law_row(DIST)](s1, s2, s3)

    @staticmethod
    @always_inline
    def logpdf_at[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64, s4: D64) -> D64:
        return maps_logpdf_at[Self.B, law_row(DIST)](x, s1, s2, s3, shape)

    @staticmethod
    @always_inline
    def log_of_tail[DIST: Int](v: D64, other: Bool, x: D64, s1: D64, s2: D64, s3: D64, side: Bool) -> D64:
        return maps_log_of_tail[Self.B, law_row(DIST)](v, other, x, s1, s2, s3, side)

    @staticmethod
    @always_inline
    def tail_or_log[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool, log: Bool) -> D64:
        comptime assert law_row(DIST) >= LAW_INTEGRAL_FIRST, "core/law_maps.mojo: a map's tail is no logarithm"
        return D64_NAN

    @staticmethod
    @always_inline
    def tail_far[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool, far: Bool) -> D64:
        # pearson3 alone (`law_far_is_tail`)
        if not far:
            if not dgt(x, Self.B.lower[law_row(DIST)](s1, s2, s3)):
                return D64_ONE if upper else D64_ZERO
            if not dlt(x, Self.B.upper[law_row(DIST)](s1, s2, s3)):
                return D64_ZERO if upper else D64_ONE
        return _gamma_tail_far[law_row(DIST)](x, s1, s2, upper, far)

    @staticmethod
    @always_inline
    def beta_ask[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, norm: D64, side: Bool, asked: Bool, log: Bool, ask: Int,
                            mut done: Bool) -> D64:
        if ask == D_BETA_VALUE and not log:
            if not dgt(x, Self.B.lower[law_row(DIST)](s1, s2, s3)):
                return D64_ONE if side else D64_ZERO
            if not dlt(x, Self.B.upper[law_row(DIST)](s1, s2, s3)):
                return D64_ZERO if side else D64_ONE
        return Self.B.beta_ask[law_row(DIST)](x, s1, s2, side, asked, log, ask, done)

    @staticmethod
    @always_inline
    def beta_other[DIST: Int](x: D64, asked: Bool) -> Bool:
        comptime if _is_round(law_row(DIST)):
            return dgt(x, D64_ZERO) != asked
        else:
            return False

    @staticmethod
    @always_inline
    def beta_is_far[DIST: Int](v: D64, other: Bool) -> Bool:
        comptime if _is_round(law_row(DIST)):
            return not other and dlt(v, _HALF_E_300)
        else:
            return not other and dle(v, _E_300)

    @staticmethod
    @always_inline
    def word[DIST: Int](s1: D64, s2: D64) -> D64:
        comptime assert law_row(DIST) == LAW_VONMISES_LINE, "core/law_maps.mojo: a map with no word of its shapes"
        return vm_whole(s1)

    @staticmethod
    @always_inline
    def shape_of_word[DIST: Int](word: D64) -> D64:
        comptime assert law_row(DIST) == LAW_VONMISES_LINE, "core/law_maps.mojo: a map with no word of its shapes"
        return dlog(dmul(D64_TWO, word))

    @staticmethod
    @always_inline
    def site_ask[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, word: D64, side: Bool, asked: Bool, log: Bool, far: Bool,
                            mut done: Bool) -> D64:
        if not log:
            if not dgt(x, Self.B.lower[law_row(DIST)](s1, s2, s3)):
                return D64_ONE if side else D64_ZERO
            if not dlt(x, Self.B.upper[law_row(DIST)](s1, s2, s3)):
                return D64_ZERO if side else D64_ONE
        return Self.B.site_ask[law_row(DIST)](x, s1, word, side, asked, log, far, done)

    @staticmethod
    @always_inline
    def site_is_far[DIST: Int](v: D64, other: Bool, x: D64) -> Bool:
        return not other and not dgt(v, _E_300)

    @staticmethod
    @always_inline
    def count_ok[DIST: Int](s1: D64, s2: D64, s3: D64) -> Bool:
        comptime assert DIST < ST_MORE, "core/law_maps.mojo: no map is on whole numbers"
        return False

    @staticmethod
    @always_inline
    def count_end[DIST: Int, UPPER: Bool](s1: D64, s2: D64, s3: D64) -> D64:
        comptime assert DIST < ST_MORE, "core/law_maps.mojo: no map is on whole numbers"
        return D64_NAN

    @staticmethod
    @always_inline
    def count_eval[DIST: Int, METHOD: Int, INLINED: Bool](x: D64, s1: D64, s2: D64, s3: D64, loc: D64) -> D64:
        comptime assert DIST < ST_MORE, "core/law_maps.mojo: no map is on whole numbers"
        return D64_NAN
