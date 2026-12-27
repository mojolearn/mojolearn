# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DIAGNOSTIC ONLY (lane w953, 2026-12-26): BISECT UNIT FUNCTIONS FOR APPLE'S METAL LINKER. Nothing imports this file, no unit
holds it, nothing ships it and no test reads it; it is deleted when the repair of the incomplete beta has landed.

WHY. A kernel that holds the regularized incomplete beta (core/tails_d64.mojo `d_stdtr` and what it reaches) takes Apple's
air-lld past 4 GiB; the incomplete gamma alone takes 1.8 GiB (~/mojolearn-evidence/w952/runs/b-t, b-gamma). Each function below
is one kernel body for `tools/ops/metal_isolate.py --unit prep --prep-unit-fn "x_prep.diag_w953:<name>[values]"`, which writes
a kernel that calls it and nothing else and copies this file into its stage (no unit imports it). The commands, cheapest first,
and what each result means: ~/mojolearn-evidence/w953/RUN.txt. NEVER RUN: the kernels are compiled and linked, not launched;
the operand words are read from the stage's buffers only so that nothing folds at compile time.

THE UNIT OF SIZE in the notes below is one soft operation inlined (core/soft_f64.mojo add, sub, mul, div, fma, sqrt; `dlog`
counts 41 and `dexp` 15, the operations inside sf64_log and sf64_exp). Counted by reading, not measured.

  soft_sites[OP, N]            N sites of ONE soft operation (0 add, 1 mul, 2 div, 3 fma, 4 sqrt, 5 exp, 6 log): what one site of
                               each costs the linker
  soft_sites_called[OP, N]     the same through a `@no_inline` function: does Apple's linker keep a call
  temme_once / temme_four      core/tails_temme.mojo `temme_ck` (1,200 operations) at one site and at four: does a function
                               called from several sites cost once or once a site
  temme_four_called            four sites of a `@no_inline` function that holds it
  temme_table                  a stand-in for `temme_ck` as a table and one Horner loop (candidate 2)
  gammaln_sites[POS, N]        N sites of `sd_gammaln` (301 operations, 196 of them the reflection below 0), or for POS of
                               `dlgamma`, its body for positive arguments (candidate 3)
  gammaln_sites_called[N]      N sites of a `@no_inline` function that holds `sd_gammaln` (candidate 1 for a large routine)
  p_<part>                     ONE PART of the incomplete gamma or beta alone, the product's own function, called once
  pick[FORM, LEAVES]           the dispatcher `_d_beta_pick` copied here: FORM 0 the product's statements (each part at two
                               sites), FORM 1 each part at ONE site with the operands chosen before it (candidate 2, the same
                               operations on the same operands: the same bits). LEAVES chooses the parts that are real, the
                               others a two-addition stand-in: 1 `_d_basym`, 2 `_d_beta_large_small`, 4 `_d_beta_rest_series`,
                               8 the continued fraction with the prefix; 0 is the dispatcher alone, 15 all of it
  c1_bgrat_steps               `_d_bgrat_steps` with `_d_bgrat` at one site (candidate 2)
  c_upper_q_shared             `d_upper_gamma_q` with Temme's sum formed once for the value and for its logarithm (candidate 3)

The copies (`_pick_two_sites`, `_pick_one_site`, `_c1_*`, `_c_*`) are FOR THE BISECT ONLY: a second copy of an operation's math
is a defect in product code (AGENTS.md "One body per operation"); the repair that is chosen is made in core/tails_d64.mojo and
this file goes. No state, no allocation, no launch.
"""
from x_prep.common import FP, IP, p
from x_prep.stats_measures import _get_d, _put_d
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, dadd, dsub, dmul, ddiv, dfma, dsqrt, dexp, dlog, disnan, dlt, dle,
    dgt, dge, deq, dneg, dmax, dmin, dfloor, dto_int,
)
from core.d64_math import dlgamma
from core.special_d64 import sd_gammaln, sd_erfc, sd_log1p_core
from core.tails_temme import temme_ck, TEMME_K
from core.tails_d64 import (
    _q, _d_log1pmx, d_log_gamma_ratio, _d_gamma_log_front, _d_gamma_part, _d_gamma_q_series,
    _d_gamma_temme_band, d_gamma_temme_at, _d_temme_sum, d_upper_gamma_q, _d_part_of, _d_betacf, d_beta_log_front, _d_bgrat,
    _d_bgrat_steps, _d_beta_power_series, _d_beta_rest_series, _d_beta_large_small, _d_basym, _d_beta_pick, d_log_ndtr,
    d_norm_logpdf, d_stdtr, _HUNDRED, _FIFTEEN, _FORTY, _THREE_TENTHS, _QUARTER, _TINY, _NEG_TWO, _PI, _1_1, _2_5,
)

#: the operations of `soft_sites`
comptime SOFT_ADD = 0
comptime SOFT_MUL = 1
comptime SOFT_DIV = 2
comptime SOFT_FMA = 3
comptime SOFT_SQRT = 4
comptime SOFT_EXP = 5
comptime SOFT_LOG = 6


@always_inline
def _arg(f: FP, q: IP, k: Int) -> D64:
    """The k-th operand word of the kernel (a word of the stage's buffer: a run-time value, so no part folds away)."""
    return _get_d(f, p(q, 0) + 2 * k)


@always_inline
def _store(f: FP, q: IP, t: Int, v: D64):
    """The kernel's answer for item t (so no part is dead)."""
    _put_d(f, p(q, 1) + 2 * t, v)


# ---------------------------------------------------------------- one soft operation, N sites


@always_inline
def _soft_op[OP: Int](acc: D64, x: D64, y: D64) -> D64:
    comptime if OP == SOFT_ADD:
        return dadd(acc, x)
    elif OP == SOFT_MUL:
        return dmul(acc, x)
    elif OP == SOFT_DIV:
        return ddiv(acc, x)
    elif OP == SOFT_FMA:
        return dfma(acc, x, y)
    elif OP == SOFT_SQRT:
        return dsqrt(acc)
    elif OP == SOFT_EXP:
        return dexp(acc)
    else:
        return dlog(acc)


@no_inline
def _called_add(a: D64, b: D64) -> D64:
    return dadd(a, b)


@no_inline
def _called_mul(a: D64, b: D64) -> D64:
    return dmul(a, b)


@no_inline
def _called_div(a: D64, b: D64) -> D64:
    return ddiv(a, b)


@no_inline
def _called_fma(a: D64, b: D64, c: D64) -> D64:
    return dfma(a, b, c)


@no_inline
def _called_sqrt(a: D64) -> D64:
    return dsqrt(a)


@no_inline
def _called_exp(a: D64) -> D64:
    return dexp(a)


@no_inline
def _called_log(a: D64) -> D64:
    return dlog(a)


@always_inline
def _soft_op_called[OP: Int](acc: D64, x: D64, y: D64) -> D64:
    comptime if OP == SOFT_ADD:
        return _called_add(acc, x)
    elif OP == SOFT_MUL:
        return _called_mul(acc, x)
    elif OP == SOFT_DIV:
        return _called_div(acc, x)
    elif OP == SOFT_FMA:
        return _called_fma(acc, x, y)
    elif OP == SOFT_SQRT:
        return _called_sqrt(acc)
    elif OP == SOFT_EXP:
        return _called_exp(acc)
    else:
        return _called_log(acc)


def soft_sites[OP: Int, N: Int](t: Int, f: FP, q: IP):
    """N sites of soft operation OP, each on the last one's result (N soft operations; N x 15 for exp, N x 41 for log)."""
    var y = _arg(f, q, 4)
    var acc = _arg(f, q, 5)
    comptime for j in range(N):
        acc = _soft_op[OP](acc, _arg(f, q, j % 4), y)
    _store(f, q, t, acc)


def soft_sites_called[OP: Int, N: Int](t: Int, f: FP, q: IP):
    """`soft_sites` with each site a call of one `@no_inline` function: N calls and one body, if the linker keeps the call."""
    var y = _arg(f, q, 4)
    var acc = _arg(f, q, 5)
    comptime for j in range(N):
        acc = _soft_op_called[OP](acc, _arg(f, q, j % 4), y)
    _store(f, q, t, acc)


# ---------------------------------------------------------------- one large function, one site and four


def temme_once(t: Int, f: FP, q: IP):
    """`temme_ck` at one site, its row a run-time word: 600 products and 600 sums (1,200 operations)."""
    _store(f, q, t, temme_ck(p(q, 2), _arg(f, q, 0)))


def temme_four(t: Int, f: FP, q: IP):
    """`temme_ck` at four sites: 4,800 operations if each site is a copy, 1,200 if the function is kept and called."""
    var k = p(q, 2)
    var s = temme_ck(k, _arg(f, q, 0))
    s = dadd(s, temme_ck(k, _arg(f, q, 1)))
    s = dadd(s, temme_ck(k, _arg(f, q, 2)))
    s = dadd(s, temme_ck(k, _arg(f, q, 3)))
    _store(f, q, t, s)


@no_inline
def _called_temme_ck(k: Int, eta: D64) -> D64:
    return temme_ck(k, eta)


def temme_four_called(t: Int, f: FP, q: IP):
    """`temme_four` through one `@no_inline` function: 1,200 operations and four calls, if the linker keeps the call."""
    var k = p(q, 2)
    var s = _called_temme_ck(k, _arg(f, q, 0))
    s = dadd(s, _called_temme_ck(k, _arg(f, q, 1)))
    s = dadd(s, _called_temme_ck(k, _arg(f, q, 2)))
    s = dadd(s, _called_temme_ck(k, _arg(f, q, 3)))
    _store(f, q, t, s)


def temme_table(t: Int, f: FP, q: IP):
    """A STAND-IN for `temme_ck` written as a table (candidate 2): the row's 25 words put into an `Array` under the row's
    compare (here words of the buffer, in the product the row's constants), then ONE Horner loop: two soft sites in place of
    1,200, and 25 word stores and loads a call that the product does not pay today."""
    var k = p(q, 2)
    var eta = _arg(f, q, 0)
    var c = Array[UInt64, TEMME_K](fill=D64_ZERO)
    comptime for row in range(TEMME_K):
        if k == row:
            comptime for col in range(TEMME_K):
                c[col] = _arg(f, q, 4 + row * TEMME_K + col)
    var s = c[TEMME_K - 1]
    var at = TEMME_K - 2
    while at >= 0:  # small-loop(the row's Horner steps of one scalar: 24)
        s = dadd(dmul(s, eta), c[at])
        at -= 1
    _store(f, q, t, s)


# ---------------------------------------------------------------- log Gamma, N sites


@no_inline
def _called_gammaln(x: D64) -> D64:
    return sd_gammaln(x)


def gammaln_sites[POS: Bool, N: Int](t: Int, f: FP, q: IP):
    """N sites of `sd_gammaln` (inlined at every site today: 301 operations each), or for POS of `dlgamma` (105), which is
    `sd_gammaln` for a finite argument above 0: the form a caller that knows its argument is positive could take."""
    var acc = D64_ZERO
    comptime for j in range(N):
        comptime if POS:
            acc = dadd(acc, dlgamma(_arg(f, q, j)))
        else:
            acc = dadd(acc, sd_gammaln(_arg(f, q, j)))
    _store(f, q, t, acc)


def gammaln_sites_called[N: Int](t: Int, f: FP, q: IP):
    """N calls of one `@no_inline` function that holds `sd_gammaln`: 301 operations and N calls, if the linker keeps the call."""
    var acc = D64_ZERO
    comptime for j in range(N):
        acc = dadd(acc, _called_gammaln(_arg(f, q, j)))
    _store(f, q, t, acc)


# ---------------------------------------------------------------- the parts of the incomplete gamma, each alone


def p_log_gamma_ratio(t: Int, f: FP, q: IP):
    """`d_log_gamma_ratio` (about 950 operations: `sd_gammaln` twice, `_d_log1pmx` twice, `_d_stirling_tail` four times)."""
    _store(f, q, t, d_log_gamma_ratio(_arg(f, q, 0), _arg(f, q, 1)))


def p_gamma_log_front(t: Int, f: FP, q: IP):
    """`_d_gamma_log_front` (about 510)."""
    _store(f, q, t, _d_gamma_log_front(_arg(f, q, 0), _arg(f, q, 1)))


def p_gamma_p_series(t: Int, f: FP, q: IP):
    """`_d_gamma_part`, the series (about 590: the sum 7, the prefix 510, `_d_part_of` 73)."""
    _store(f, q, t, _d_gamma_part(_arg(f, q, 0), _arg(f, q, 1), True))


def p_gamma_q_cf(t: Int, f: FP, q: IP):
    """`_d_gamma_part`, the fraction (about 600)."""
    _store(f, q, t, _d_gamma_part(_arg(f, q, 0), _arg(f, q, 1), False))


def p_gamma_q_series(t: Int, f: FP, q: IP):
    """`_d_gamma_q_series` (about 480)."""
    _store(f, q, t, _d_gamma_q_series(_arg(f, q, 0), _arg(f, q, 1), _arg(f, q, 2)))


def p_log_ndtr(t: Int, f: FP, q: IP):
    """`d_log_ndtr` (about 760: `sd_erfc` at three sites under it), the normal tail every one of the eleven crashed kernels
    holds."""
    _store(f, q, t, d_log_ndtr(_arg(f, q, 0)))


def p_gamma_temme(t: Int, f: FP, q: IP):
    """`d_gamma_temme_at` (about 3,550: `temme_ck` twice, once for the value and once in `d_log_gamma_temme_at`, which also
    holds `d_log_ndtr`)."""
    _store(f, q, t, d_gamma_temme_at(_arg(f, q, 0), _arg(f, q, 1), p(q, 2) != 0))


def p_upper_gamma_q(t: Int, f: FP, q: IP):
    """`d_upper_gamma_q`, the whole Q(a, x) (about 5,270: Temme 3,550, the three series and fraction 1,670)."""
    _store(f, q, t, d_upper_gamma_q(_arg(f, q, 0), _arg(f, q, 1)))


# ---------------------------------------------------------------- the parts of the incomplete beta, each alone


def p_betacf(t: Int, f: FP, q: IP):
    """`_d_betacf`, the continued fraction (about 45)."""
    _store(f, q, t, _d_betacf(_arg(f, q, 0), _arg(f, q, 1), _arg(f, q, 2)))


def p_beta_log_front(t: Int, f: FP, q: IP):
    """`d_beta_log_front`, the prefix (about 4,170: `sd_gammaln` at five sites, `d_log_gamma_ratio` at two)."""
    _store(f, q, t, d_beta_log_front(_arg(f, q, 0), _arg(f, q, 1), _arg(f, q, 2), _arg(f, q, 3)))


def p_basym(t: Int, f: FP, q: IP):
    """`_d_basym`, the asymptotic expansion with its four coefficient arrays (about 490)."""
    _store(f, q, t, _d_basym(_arg(f, q, 0), _arg(f, q, 1), _arg(f, q, 2)))


def p_beta_power_series(t: Int, f: FP, q: IP):
    """`_d_beta_power_series` (about 1,320)."""
    _store(f, q, t, _d_beta_power_series(_arg(f, q, 0), _arg(f, q, 1), _arg(f, q, 2)))


def p_beta_rest_series(t: Int, f: FP, q: IP):
    """`_d_beta_rest_series` (about 1,170)."""
    _store(f, q, t, _d_beta_rest_series(_arg(f, q, 0), _arg(f, q, 1), _arg(f, q, 2)))


def p_bgrat(t: Int, f: FP, q: IP):
    """`_d_bgrat` (about 6,700: the whole Q(a, x) 5,270, `d_log_gamma_ratio` 950, its own 490)."""
    _store(f, q, t, _d_bgrat(_arg(f, q, 0), _arg(f, q, 1), _arg(f, q, 2), _arg(f, q, 3)))


def p_bgrat_steps(t: Int, f: FP, q: IP):
    """`_d_bgrat_steps` (about 17,600: `_d_bgrat` at TWO sites, the prefix once)."""
    _store(f, q, t, _d_bgrat_steps(_arg(f, q, 0), _arg(f, q, 1), _arg(f, q, 2), _arg(f, q, 3)))


def p_beta_large_small(t: Int, f: FP, q: IP):
    """`_d_beta_large_small` (about 19,000: `_d_bgrat_steps` and the power series)."""
    _store(f, q, t, _d_beta_large_small(_arg(f, q, 0), _arg(f, q, 1), _arg(f, q, 2), _arg(f, q, 3), p(q, 2) != 0))


def p_beta_pick(t: Int, f: FP, q: IP):
    """`_d_beta_pick`, the whole incomplete beta (about 49,800: `_d_beta_large_small` at TWO sites, so Q(a, x) four times)."""
    _store(f, q, t, _d_beta_pick(_arg(f, q, 0), _arg(f, q, 1), _arg(f, q, 2), _arg(f, q, 3), p(q, 2) != 0))


def p_stdtr(t: Int, f: FP, q: IP):
    """`d_stdtr` once (about 51,500): what run b-t's kernel holds, without the block's loop."""
    _store(f, q, t, d_stdtr(_arg(f, q, 0), _arg(f, q, 1)))


# ---------------------------------------------------------------- the dispatcher, its parts real or stand-ins


@always_inline
def _stub(a: D64, b: D64, c: D64) -> D64:
    """A cheap stand-in for a part: two additions of its operands."""
    return dadd(dadd(a, b), c)


@always_inline
def _leaf_basym[REAL: Bool](a: D64, b: D64, lam: D64) -> D64:
    comptime if REAL:
        return _d_basym(a, b, lam)
    else:
        return _stub(a, b, lam)


@always_inline
def _leaf_large_small[REAL: Bool, SINGLE: Bool](a: D64, b: D64, x: D64, y: D64, upper: Bool) -> D64:
    comptime if not REAL:
        return _stub(a, b, dadd(x, y))
    elif SINGLE:
        return _c1_beta_large_small(a, b, x, y, upper)
    else:
        return _d_beta_large_small(a, b, x, y, upper)


@always_inline
def _leaf_rest[REAL: Bool](a: D64, b: D64, x: D64) -> D64:
    comptime if REAL:
        return _d_beta_rest_series(a, b, x)
    else:
        return _stub(a, b, x)


@always_inline
def _leaf_tail[REAL: Bool](aa: D64, bb: D64, xx: D64, a: D64, b: D64, x: D64, y: D64) -> D64:
    """The continued fraction of (aa, bb, xx) over aa, times the prefix of (a, b, x, y): the product's statement."""
    comptime if REAL:
        return _d_part_of(ddiv(_d_betacf(aa, bb, xx), aa), d_beta_log_front(a, b, x, y))
    else:
        return _stub(aa, bb, dadd(xx, y))


def _pick_two_sites[LEAVES: Int](a: D64, b: D64, x: D64, y: D64, upper: Bool) -> D64:
    """core/tails_d64.mojo `_d_beta_pick`, statement for statement: each part at two sites, one a side of the mean."""
    comptime BASYM = LEAVES % 2 == 1
    comptime LARGE = (LEAVES // 2) % 2 == 1
    comptime REST = (LEAVES // 4) % 2 == 1
    comptime TAIL = (LEAVES // 8) % 2 == 1
    if dge(a, _HUNDRED) and dge(b, _HUNDRED):
        var lam = dsub(dmul(dadd(a, b), y), b) if dlt(y, x) else dsub(a, dmul(dadd(a, b), x))
        var band = dmul(_q(3, 100), dmin(a, b))
        if dge(lam, D64_ZERO):
            if dle(lam, band):
                var s = _leaf_basym[BASYM](a, b, lam)
                if not disnan(s):
                    return dsub(D64_ONE, s) if upper else s
        elif dle(dneg(lam), band):
            var s = _leaf_basym[BASYM](b, a, dneg(lam))
            if not disnan(s):
                return s if upper else dsub(D64_ONE, s)
    if dge(a, _FIFTEEN) and dlt(b, _FORTY) and dlt(y, _THREE_TENTHS):
        var s = _leaf_large_small[LARGE, False](a, b, x, y, upper)
        if not disnan(s):
            return s
    elif dge(b, _FIFTEEN) and dlt(a, _FORTY) and dlt(x, _THREE_TENTHS):
        var s = _leaf_large_small[LARGE, False](b, a, y, x, not upper)
        if not disnan(s):
            return s
    if dlt(x, ddiv(dadd(a, D64_ONE), dadd(dadd(a, b), D64_TWO))):
        if upper and dlt(a, _QUARTER):
            return _leaf_rest[REST](a, b, x)
        var lo = _leaf_tail[TAIL](a, b, x, a, b, x, y)
        return dsub(D64_ONE, lo) if upper else lo
    if not upper and dlt(b, _QUARTER):
        return _leaf_rest[REST](b, a, y)
    var hi = _leaf_tail[TAIL](b, a, y, a, b, x, y)
    return hi if upper else dsub(D64_ONE, hi)


def _pick_one_site[LEAVES: Int](a: D64, b: D64, x: D64, y: D64, upper: Bool) -> D64:
    """CANDIDATE 2: `_d_beta_pick` with each part at ONE site. The side of the mean chooses the operands (word selects) before
    the call; the compares are the product's, in its order, and each part runs on the operands it ran on: the same bits.
    What a caller pays beside the product's work: up to eleven selects of a word and three compares of two Bools a value."""
    comptime BASYM = LEAVES % 2 == 1
    comptime LARGE = (LEAVES // 2) % 2 == 1
    comptime REST = (LEAVES // 4) % 2 == 1
    comptime TAIL = (LEAVES // 8) % 2 == 1
    if dge(a, _HUNDRED) and dge(b, _HUNDRED):
        var lam = dsub(dmul(dadd(a, b), y), b) if dlt(y, x) else dsub(a, dmul(dadd(a, b), x))
        var band = dmul(_q(3, 100), dmin(a, b))
        var near = dge(lam, D64_ZERO)  # x at or below the mean (False for a NaN, whose compare below is False too)
        var mag = lam if near else dneg(lam)
        if dle(mag, band):
            var s = _leaf_basym[BASYM](a if near else b, b if near else a, mag)
            if not disnan(s):
                return dsub(D64_ONE, s) if upper == near else s
    var first = dge(a, _FIFTEEN) and dlt(b, _FORTY) and dlt(y, _THREE_TENTHS)
    var second = not first and dge(b, _FIFTEEN) and dlt(a, _FORTY) and dlt(x, _THREE_TENTHS)
    if first or second:
        var s = _leaf_large_small[LARGE, True](a if first else b, b if first else a, x if first else y, y if first else x,
                                               upper == first)
        if not disnan(s):
            return s
    var low = dlt(x, ddiv(dadd(a, D64_ONE), dadd(dadd(a, b), D64_TWO)))
    var aa = a if low else b
    var bb = b if low else a
    var xx = x if low else y
    if upper == low and dlt(aa, _QUARTER):
        return _leaf_rest[REST](aa, bb, xx)
    var v = _leaf_tail[TAIL](aa, bb, xx, a, b, x, y)
    return dsub(D64_ONE, v) if upper == low else v


def _c1_bgrat_steps(a: D64, b: D64, x: D64, y: D64) -> D64:
    """CANDIDATE 2: core/tails_d64.mojo `_d_bgrat_steps` with `_d_bgrat` at ONE site: the small shape's part and the count of
    steps are formed first (b itself and none for b <= 1), then the one call; the same bits."""
    var small = dle(b, D64_ONE)
    var n = 0
    var bbar = b
    if not small:
        var fb = dfloor(b)
        n = dto_int(fb)
        bbar = dsub(b, fb)
        if deq(bbar, D64_ZERO):
            n -= 1
            bbar = D64_ONE
    var base = _d_bgrat(a, bbar, x, y)
    if small or disnan(base):
        return base
    var term = ddiv(dexp(d_beta_log_front(a, bbar, x, y)), bbar)
    var steps = D64_ZERO
    var cc = bbar
    for _ in range(n):  # small-loop(the recurrence's steps of one scalar: fewer than 40)
        steps = dadd(steps, term)
        term = dmul(term, ddiv(dmul(y, dadd(a, cc)), dadd(cc, D64_ONE)))
        cc = dadd(cc, D64_ONE)
    return dadd(base, steps)


def _c1_beta_large_small(a: D64, b: D64, x: D64, y: D64, upper: Bool) -> D64:
    """core/tails_d64.mojo `_d_beta_large_small` over `_c1_bgrat_steps`."""
    var lam = dsub(dmul(dadd(a, b), y), b)
    if upper and dlt(lam, D64_ZERO):
        if dle(b, D64_ONE):
            return _d_beta_power_series(b, a, y)
        return D64_NAN
    var v = _c1_bgrat_steps(a, b, x, y)
    if disnan(v):
        return v
    return dsub(D64_ONE, v) if upper else v


def pick[FORM: Int, LEAVES: Int](t: Int, f: FP, q: IP):
    """The dispatcher of the incomplete beta: FORM 0 the product's two sites a part, FORM 1 one site a part; LEAVES the parts
    that are real (module note). Operations: [0, 0] about 40; [0, 1] 980 and [1, 1] 490; [0, 4] 2,330 and [1, 4] 1,170;
    [0, 8] 8,600 and [1, 8] 4,300; [0, 2] 37,900 and [1, 2] 12,200; [0, 15] 49,800 and [1, 15] 18,200."""
    var a = _arg(f, q, 0)
    var b = _arg(f, q, 1)
    var x = _arg(f, q, 2)
    var y = _arg(f, q, 3)
    var upper = p(q, 2) != 0
    comptime if FORM == 1:
        _store(f, q, t, _pick_one_site[LEAVES](a, b, x, y, upper))
    else:
        _store(f, q, t, _pick_two_sites[LEAVES](a, b, x, y, upper))


def c1_bgrat_steps(t: Int, f: FP, q: IP):
    """`_c1_bgrat_steps` (about 10,900 against `p_bgrat_steps`' 17,600)."""
    _store(f, q, t, _c1_bgrat_steps(_arg(f, q, 0), _arg(f, q, 1), _arg(f, q, 2), _arg(f, q, 3)))


# ---------------------------------------------------------------- Temme's sum formed once (candidate 3)


def _c_log_gamma_temme_from(a: D64, eta_abs: D64, total: D64, upper: Bool) -> D64:
    """core/tails_d64.mojo `d_log_gamma_temme_at` from the |eta| and the sum its caller has already formed: that function forms
    the same two words again from s (the same operations on the same operands)."""
    var root = dsqrt(a)
    var z = dmul(eta_abs, root)
    var level = d_log_ndtr(dneg(z))
    var share = dmul(ddiv(total, root), dexp(dsub(d_norm_logpdf(z), level)))
    return dadd(level, sd_log1p_core(share if upper else dneg(share)))


def _c_gamma_temme_at(a: D64, s: D64, upper: Bool) -> D64:
    """CANDIDATE 3: core/tails_d64.mojo `d_gamma_temme_at` with `temme_ck` at ONE site: the far-tail branch reads the sum and
    |eta| formed above it. The same bits; a value in that branch saves a logarithm's series, a square root and the 25 terms."""
    var e2 = dmul(_NEG_TWO, _d_log1pmx(s))  # eta^2 >= 0
    var eta_abs = dsqrt(e2)
    var eta = dneg(eta_abs) if dlt(s, D64_ZERO) else eta_abs
    var u = dmul(eta, dsqrt(dmul(D64_HALF, a)))
    var head = dmul(D64_HALF, sd_erfc(u if upper else dneg(u)))
    var total = _d_temme_sum(a, eta)
    var r = ddiv(dmul(dexp(dneg(dmul(D64_HALF, dmul(a, e2)))), total), dsqrt(dmul(dmul(D64_TWO, _PI), a)))
    var v = dadd(head, r) if upper else dsub(head, r)
    if dlt(v, _TINY):
        if dgt(s, D64_ZERO) == upper:
            return dexp(_c_log_gamma_temme_from(a, eta_abs, total, upper))
        return dmax(D64_ZERO, v)
    return D64_ONE if dgt(v, D64_ONE) else v


def _c_upper_gamma_q(a: D64, x: D64) -> D64:
    """core/tails_d64.mojo `d_upper_gamma_q` over `_c_gamma_temme_at`."""
    if not dgt(x, D64_ZERO):
        return D64_ONE
    if _d_gamma_temme_band(a, x):
        return _c_gamma_temme_at(a, ddiv(dsub(x, a), a), True)
    if dlt(x, dadd(a, D64_ONE)):
        if dle(x, _1_1):
            var level = dlog(x)
            var small = dle(dmul(a, dneg(level)), _2_5) if dle(x, D64_HALF) else dle(a, dmul(x, _1_1))
            if small:
                return _d_gamma_q_series(a, x, level)
        var lower = _d_gamma_part(a, x, True)
        return dsub(D64_ONE, lower) if dlt(lower, D64_ONE) else D64_ZERO
    var tail = _d_gamma_part(a, x, False)
    return tail if dlt(tail, D64_ONE) else D64_ONE


def c_upper_q_shared(t: Int, f: FP, q: IP):
    """`_c_upper_gamma_q` (about 4,030 against `p_upper_gamma_q`'s 5,270: `temme_ck` once, not twice)."""
    _store(f, q, t, _c_upper_gamma_q(_arg(f, q, 0), _arg(f, q, 1)))
