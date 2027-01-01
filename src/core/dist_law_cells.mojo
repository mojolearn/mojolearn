# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTRIBUTION OBJECTS, ONE UNIT OF A STEP (lane w805, 2026-12-23). A method of a law (core/dist_law_words.mojo) is a list
of steps over one room of 64-bit words: the base laws' densities, tails and quantiles are core/special_tails_eval.mojo's own
bodies, and what a transformation, a mixture, a search or a mean makes of them is a cell here. `law_cell[CELL]` is unit i of
the launch CELL; the host loop (core/dist_law_host.mojo) and the device kernel (core/dist_law_device.mojo) both call it, so
the columns run the same operations on the same words. The cell is a compile-time choice.

THE LAYOUTS. An array over a law's shape has B words, row major; one over the elements of an answer has n; `plan` is the place
of a plan of core/special_tails_eval.mojo whose operand 1 says which of the B an element belongs to (`_of`). A row is the place
of a word of the law: its B values stand there side by side. An array of T values a parameter is T runs of B.

THE FORMULAS (F, S = 1 - F the tails, f the density of X; the same letters with a dash for Y). A probability is carried with
its complement, each formed from the tail that is small, never as 1 less the other.
  y = l + s x   F'(y) = F(z), z = (y - l) / s, and S(z) for s < 0; f' = f(z) / |s|
  l < x <= u    F' = (F(z) - F(l)) / M, S' = (S(z) - S(u)) / M, M = F(u) - F(l), z held to [l, u]; f' = f / M inside
  r-th of n     F' = I_F(r, n - r + 1), S' = I_S(n - r + 1, r); f' = f F^(r-1) S^(n-r) / B(r, n - r + 1)
  |x|           F'(y) = F(y) - F(-y), S' = S(y) + F(-y); f' = f(y) + f(-y), y >= 0
  e^x           F'(y) = F(log y); f' = f(log y) / y, y > 0
  log x         F'(y) = F(e^y); f' = f(e^y) e^y
  1 / x         F'(y) = S(1 / y); f' = f(1 / y) / y^2, on the side of 0 where x is
  x^k           F'(y) = F(z), z = sign(y) |y|^(1/k); f' = f(z) |z| / (k |y|)
  a mixture     the weighted sums
A search halves the ordered words of the float64 numbers between the ends of the support 64 times: it ends at the least number
whose probability is reached, whatever the law. No state, no allocation, no launch."""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, D64_INF, D64_NEG_INF, D64_SIGN, dadd, dsub, dmul, ddiv, dexp,
    dlog, dsqrt, dneg, dabs, deq, dgt, dge, dle, dlt, dmax, dmin, dcanon, disnan, dfloor, dfrom_int, dto_int,
)
from core.contin_d64 import CONT_LAPLACE, CONT_LOGLAPLACE, CONT_TRIANG
from core.contin_laws import (
    LAW_CRYSTALBALL, LAW_DGAMMA, LAW_DWEIBULL, LAW_GENNORM, LAW_INTEGRAL_FIRST, LAW_IRWINHALL, LAW_KSONE, LAW_KSTWO,
    LAW_LAPLACE_ASYMMETRIC, LAW_TRAPEZOID,
)
from core.contin_laws_moments import (
    REST_APART, REST_ENDLESS, REST_LEAST, law_corner, law_has_corner, power_rest, quantile_node, quantile_place, rest_slope,
    QUANTILE_HIGH, QUANTILE_LOW,
)
from core.contin_moments import _ipow
from core.dist_law_words import (
    LawArgs, DLO_ABS, DLO_AFFINE, DLO_EXP, DLO_LOG, DLO_ORDER, DLO_POWER, DLO_RECIP, DLO_TRUNC, DLO_TRUNC_FAR,
)
from core.special_d64 import sd_log1mexp, sd_log1p, sd_logaddexp
from core.special_tails_eval import TailsP, _uniform_midpoint, ST_LAWS_LAST, ST_MORE
from core.tails_d64 import d_betainc, d_betaincinv, d_log_beta
from core.tails_plan import _operand, _operand_offset, TP_MODE, TP_OPS, TP_OP_WORDS

#: the nodes of a piece of a mean's integral (core/contin_laws_moments.mojo `quantile_node`)
comptime LAW_NODES = QUANTILE_LOW + QUANTILE_HIGH + 1
#: the sum of a block of a long sum
comptime LAW_SUM_BLOCK = 4096
comptime _LOG_HALF = UInt64(0xBFE62E42FEFA39EF)  # -log 2
comptime _FAINT = UInt64(0x05F0000000000000)  # 2^-928: below it the logarithm of a beta tail is taken from its series
comptime _END = UInt64(0x0C10000000000000)  # 2^-830: a node nearer an end of [0, 1] than this lies in a tail

# ---- the cells
comptime DLC_PUT = 0
comptime DLC_WORDS = 1
comptime DLC_ACROSS = 2
#: + a transformation's code (dist_law_words DLO_*)
comptime DLC_POINT = 10
comptime DLC_TAILS = 20
comptime DLC_LOGS = 30
comptime DLC_DENSITY = 40
comptime DLC_BACK = 50
comptime DLC_FORTH = 60
comptime DLC_BETWEEN = 70
comptime DLC_LOG_BETWEEN = 71
comptime DLC_TO_LOGS = 72
comptime DLC_EXP = 73
comptime DLC_MIX = 74
comptime DLC_LOG_MIX = 75
comptime DLC_ENDS = 76
comptime DLC_PAIR = 77
comptime DLC_LOG_PAIR = 78
comptime DLC_PICK = 79
comptime DLC_SEARCH = 80
comptime DLC_MIDDLE = 81
comptime DLC_HALVE = 82
comptime DLC_AT_ENDS = 83
comptime DLC_SORT = 84
comptime DLC_NODE = 85
comptime DLC_POWERS = 86
comptime DLC_SURPRISE = 87
comptime DLC_REDUCE = 88
comptime DLC_ABOUT = 89
comptime DLC_UPRIGHT = 90
comptime DLC_SIGNED = 91
comptime DLC_STANDARD = 92
comptime DLC_ROOT = 93
comptime DLC_PLUS = 94
comptime DLC_LOG = 95
comptime DLC_MERGE = 96
comptime DLC_RISING = 97
comptime DLC_UNIFORM = 98
comptime DLC_CHOOSE = 99
comptime DLC_HIST_TAILS = 100
comptime DLC_POINTS_TAILS = 101
comptime DLC_HIST_DENSITY = 102
comptime DLC_POINTS_MASS = 103
comptime DLC_HIST_QUANTILE = 104
comptime DLC_POINTS_QUANTILE = 105
comptime DLC_HIST_BUILD = 106
comptime DLC_POINTS_PLACE = 107
comptime DLC_POINTS_SUM = 108
comptime DLC_MASS = 109
comptime DLC_GRID = 110
comptime DLC_PEAK = 111
comptime DLC_HIST_MOMENT = 112
comptime DLC_POINTS_MOMENT = 113
comptime DLC_HIST_ENTROPY = 114
comptime DLC_POINTS_ENTROPY = 115
comptime DLC_HIST_EXPECT = 116
comptime DLC_POINTS_EXPECT = 117
comptime DLC_COUNT_UP = 118
comptime DLC_BLOCKS = 119
comptime DLC_FOLD = 120
comptime DLC_ATOM = 121
comptime DLC_NEXT_END = 122
comptime DLC_BINOM_MODE = 123
comptime DLC_AT_SCALE = 124
comptime DLC_INSIDE = 125
comptime DLC_NO_MASS = 126
#: a censored value as a row (low, high), and the numbers or rows of a block that a refusal is told by (lane w1280: a call whose
#: arrays lie on the device; core/censored_rows.mojo does the same over host memory)
comptime DLC_ROW = 127
comptime DLC_BREAKS = 128
#: each probability for the quantile of its smaller tail alone (`DLC_PICK` reads the one that was asked)
comptime DLC_SIDES = 129
#: how a value becomes a row: known; known to lie below it; above it; above, or below, it where its flag is set, else known; the
#: value and the other array's are the two ends; a row already. The last: a count as the int64 it is
comptime ROW_KNOWN = 0
comptime ROW_BELOW = 1
comptime ROW_ABOVE = 2
comptime ROW_FLAG_ABOVE = 3
comptime ROW_FLAG_BELOW = 4
comptime ROW_ENDS = 5
comptime ROW_ITSELF = 6
comptime ROW_COUNT = 7
#: what is counted: of numbers, a NaN, one that is not finite, one outside [0, 1]; of rows, a NaN, both ends infinite, the first above
#: the second, two ends that differ; of numbers again, one below 0, one above 0, and the logarithm of a mass whose exponential is
#: about to leave the float64 range (below -600)
comptime BREAKS_NAN = 0
comptime BREAKS_INFINITE = 1
comptime BREAKS_OUTSIDE = 2
comptime BREAKS_ROW_NAN = 3
comptime BREAKS_ROW_INFINITE = 4
comptime BREAKS_ROW_TURNED = 5
comptime BREAKS_ROW_CENSORED = 6
comptime BREAKS_NEGATIVE = 7
comptime BREAKS_POSITIVE = 8
comptime BREAKS_FAR = 9
comptime _FAR_MASS = UInt64(0xC082C00000000000)  # -600
#: + a row of `corner_law`
comptime DLC_CORNER = 130
comptime CORNER_LAWS = 12
comptime DLC_COUNT = DLC_CORNER + CORNER_LAWS


def corner_law(k: Int) -> Int:
    """(compile time, or once per call) The k-th continuous law whose density has a cusp or a jump inside its support."""
    if k == 0:
        return ST_MORE + LAW_CRYSTALBALL
    if k == 1:
        return ST_MORE + LAW_LAPLACE_ASYMMETRIC
    if k == 2:
        return ST_MORE + LAW_TRAPEZOID
    if k == 3:
        return ST_MORE + CONT_TRIANG
    if k == 4:
        return ST_MORE + CONT_LAPLACE
    if k == 5:
        return ST_MORE + CONT_LOGLAPLACE
    if k == 6:
        return ST_MORE + LAW_DGAMMA
    if k == 7:
        return ST_MORE + LAW_DWEIBULL
    if k == 8:
        return ST_MORE + LAW_GENNORM
    if k == 9:
        return _IRWINHALL
    if k == 10:
        return _KSONE
    return _KSTWO


# THE LAWS OF PIECES (lane w816). irwinhall, ksone and kstwo are polynomials between the multiples of a step that depends on their n,
# so their corners stand at numbers and not at probabilities. At a corner of the ORDER p the distribution function's p-th derivative
# is the first that jumps: irwinhall's order is n at every whole number, ksone's is j at j / n, kstwo's (the interval of j values
# whose bounds meet, or a bound that passes 0) j at j / (2 n) for an odd j and j / 2 for an even one. The corners up to the order
# PIECES_ORDER are taken; the rule of the nodes does not see one of a higher order. A law has the same number of words whatever its
# n: a corner that is not there stands at the upper end, where a piece has no width.
comptime PIECES_ORDER = 10
comptime _IRWINHALL = ST_LAWS_LAST + LAW_IRWINHALL - LAW_INTEGRAL_FIRST
comptime _KSONE = ST_LAWS_LAST + LAW_KSONE - LAW_INTEGRAL_FIRST
comptime _KSTWO = ST_LAWS_LAST + LAW_KSTWO - LAW_INTEGRAL_FIRST


def corner_placed(dist: Int) -> Bool:
    """The law's corners are numbers (`piece_corner`), not probabilities (compile time, or once per call)."""
    return dist == _IRWINHALL or dist == _KSONE or dist == _KSTWO


@always_inline
def piece_corner[DIST: Int](k: Int, n: D64) -> D64:
    """Corner k of a law of pieces with the parameter n, or the upper end of the support."""
    comptime if DIST == _IRWINHALL:
        var at = dfrom_int(k + 1)
        return at if dlt(at, n) and dle(n, dfrom_int(PIECES_ORDER)) else n
    elif DIST == _KSONE:
        var at = dfrom_int(k + 1)
        return ddiv(at, n) if dlt(at, n) else D64_ONE
    else:
        # 2 .. PIECES_ORDER, then the even ones up to twice that
        var at = dfrom_int(k + 2 if k < PIECES_ORDER - 1 else PIECES_ORDER + 2 * (k - PIECES_ORDER + 2))
        var twice = dmul(D64_TWO, n)
        return ddiv(at, twice) if dlt(at, twice) else D64_ONE


def corner_count(dist: Int) -> Int:
    """The places inside the support of the law `dist` where its density has a cusp or a jump (once per call)."""
    if dist == _IRWINHALL:
        return PIECES_ORDER - 1
    if dist == _KSONE:
        return PIECES_ORDER
    if dist == _KSTWO:
        return PIECES_ORDER - 1 + PIECES_ORDER // 2
    return 2 if dist == ST_MORE + LAW_TRAPEZOID else (1 if corner_row(dist) >= 0 else 0)


def corner_row(dist: Int) -> Int:
    """The law's row of `corner_law`, -1 for none (once per call)."""
    for k in range(CORNER_LAWS):  # small-loop(the table's rows)
        if corner_law(k) == dist:
            return k
    return -1


def law_cell_known(cell: Int) -> Bool:
    """(compile time) A code of this file with a body."""
    if cell == DLC_PUT or cell == DLC_WORDS or cell == DLC_ACROSS:
        return True
    if cell > DLC_POINT and cell <= DLC_POINT + DLO_POWER:
        return True
    if cell > DLC_TAILS and cell <= DLC_TAILS + DLO_POWER:
        var op = cell - DLC_TAILS
        return op == DLO_AFFINE or op == DLO_TRUNC or op == DLO_ORDER or op == DLO_ABS or op == DLO_RECIP
    if cell > DLC_LOGS and cell <= DLC_LOGS + DLO_POWER:
        var op = cell - DLC_LOGS
        return op == DLO_AFFINE or op == DLO_TRUNC or op == DLO_ORDER or op == DLO_ABS or op == DLO_RECIP
    if cell > DLC_DENSITY and cell <= DLC_DENSITY + DLO_POWER:
        return cell != DLC_DENSITY + DLO_TRUNC_FAR
    if cell > DLC_BACK and cell <= DLC_BACK + DLO_POWER:
        var op = cell - DLC_BACK
        return op == DLO_AFFINE or op == DLO_TRUNC or op == DLO_ORDER or op == DLO_RECIP
    if cell > DLC_FORTH and cell <= DLC_FORTH + DLO_POWER:
        return cell != DLC_FORTH + DLO_ORDER and cell != DLC_FORTH + DLO_TRUNC_FAR
    return cell >= DLC_BETWEEN and cell < DLC_COUNT


# ================================================================ small shared pieces


@always_inline
def _exp_of(x: D64) -> D64:
    """e^x, 0 at -inf and +inf at +inf."""
    if deq(x, D64_NEG_INF):
        return D64_ZERO
    if deq(x, D64_INF):
        return D64_INF
    return dexp(x)


@always_inline
def _of(w: TailsP, plan: Int, i: Int) -> Int:
    """Which of the law's parameters element i of the plan at `plan` belongs to."""
    var base = TP_OPS + TP_OP_WORDS
    return _operand_offset(w.unsafe_offset(plan), base, Int(w[unsafe_offset=plan + base + TP_MODE]), i)


@always_inline
def _log_less(a: D64, b: D64) -> D64:
    """log(e^a - e^b), -inf where a is not above b."""
    if disnan(a) or disnan(b):
        return D64_NAN
    if deq(b, D64_NEG_INF):
        return a
    if not dgt(a, b):
        return D64_NEG_INF
    return dadd(a, sd_log1mexp(dsub(a, b)))


@always_inline
def _between(f0: D64, s0: D64, f1: D64, s1: D64) -> D64:
    """F1 - F0, from the tails that are small."""
    return dsub(s0, s1) if dgt(f0, D64_HALF) else dsub(f1, f0)


@always_inline
def _log_between(f0: D64, s0: D64, f1: D64, s1: D64) -> D64:
    """log(F1 - F0) of the tails' logarithms."""
    return _log_less(s0, s1) if dgt(f0, _LOG_HALF) else _log_less(f1, f0)


@always_inline
def _unit(p: D64) -> D64:
    """p held to [0, 1] (NaN stays)."""
    if disnan(p):
        return p
    return dmax(D64_ZERO, dmin(D64_ONE, p))


@always_inline
def _whole(x: D64) -> Bool:
    return deq(dfloor(x), x) and not deq(dabs(x), D64_INF)


@always_inline
def _order_ok(r: D64, n: D64) -> Bool:
    return _whole(r) and _whole(n) and dge(r, D64_ONE) and dle(r, n)


def _log_beta_tail(a: D64, b: D64, lx: D64, ly: D64) -> D64:
    """log I_x(a, b) from log x and log(1 - x): the tail's logarithm (log1p of the other one where it is above 1/2), and
    where the tail is about to leave the float64 range its series x^a (1 - x)^b / (a B(a, b)) (1 + sum of the products of
    (a + b + k) x / (a + 1 + k)), whose terms fall there: x is far below the mean a / (a + b)."""
    if disnan(lx) or disnan(ly):
        return D64_NAN
    if deq(lx, D64_NEG_INF):
        return D64_NEG_INF
    if deq(ly, D64_NEG_INF):
        return D64_ZERO
    var x = _exp_of(lx)
    var y = _exp_of(ly)
    var tail = d_betainc(a, b, x, y)
    if dgt(tail, D64_HALF):
        return sd_log1p(dneg(d_betainc(b, a, y, x)))
    if dgt(tail, _FAINT):
        return dlog(tail)
    var total = D64_ONE
    var term = D64_ONE
    var whole = dadd(a, b)
    for k in range(4000):  # small-loop(the series' terms of one scalar)
        var at = dfrom_int(k)
        term = dmul(term, dmul(ddiv(dadd(whole, at), dadd(dadd(a, D64_ONE), at)), x))
        var next_total = dadd(total, term)
        if deq(next_total, total):
            break
        total = next_total
    var front = dsub(dadd(dmul(a, lx), dmul(b, ly)), dadd(dlog(a), d_log_beta(a, b)))
    return dadd(front, dlog(total))


@always_inline
def _key(x: D64) -> UInt64:
    """The place of a float64 number among all of them, a rising whole number."""
    return ~x if x & D64_SIGN != 0 else x | D64_SIGN


@always_inline
def _unkey(k: UInt64) -> D64:
    return k & ~D64_SIGN if k & D64_SIGN != 0 else ~k


# ================================================================ a transformation: a point back to its base


@always_inline
def _point[OP: Int](i: Int, a: LawArgs, w: TailsP):
    """i0 plan, i1 the transformation's row, i2 B, i3 the points y, i4 the answer z, i5 half (DLO_ABS: the elements of the
    answer above it are the points -y)."""
    var h = a.i5
    var at = i
    comptime if OP == DLO_ABS:
        at = i if i < h else i - h
    var y = w[unsafe_offset=a.i3 + at]
    var b = _of(w, a.i0, at)
    var p1 = w[unsafe_offset=a.i1 + a.i2 + b]
    var p2 = w[unsafe_offset=a.i1 + 2 * a.i2 + b]
    var z = y
    comptime if OP == DLO_AFFINE:
        z = ddiv(dsub(y, p1), p2)
        if deq(p2, D64_ZERO) or (deq(w[unsafe_offset=a.i1 + 3 * a.i2 + b], D64_ONE) and not dgt(p2, D64_ZERO)):
            z = D64_NAN
    elif OP == DLO_TRUNC or OP == DLO_TRUNC_FAR:
        z = dmin(p2, dmax(p1, y)) if dlt(p1, p2) and not disnan(y) else D64_NAN
    elif OP == DLO_ORDER:
        z = y if _order_ok(p1, p2) else D64_NAN
    elif OP == DLO_ABS:
        z = D64_NAN if disnan(y) else dmax(y, D64_ZERO)
        if i >= h:
            z = dneg(z)
    elif OP == DLO_EXP:
        z = dlog(y) if dgt(y, D64_ZERO) else (D64_NAN if disnan(y) else D64_NEG_INF)
    elif OP == DLO_LOG:
        z = _exp_of(y)
    elif OP == DLO_RECIP:
        var side = dgt(p1, D64_ZERO)
        if disnan(y):
            z = D64_NAN
        elif side:
            z = ddiv(D64_ONE, y) if dgt(y, D64_ZERO) else D64_INF
        else:
            z = ddiv(D64_ONE, y) if dlt(y, D64_ZERO) else D64_NEG_INF
    else:
        z = _signed_root(y, p1)
    w[unsafe_offset=a.i4 + i] = z


@always_inline
def _signed_root(y: D64, k: D64) -> D64:
    """sign(y) |y|^(1/k), a whole k >= 1: through the logarithm, then one Newton step."""
    var x = dabs(y)
    if deq(k, D64_ONE) or deq(x, D64_ZERO) or deq(x, D64_INF) or disnan(y):
        return y
    var t: D64
    if deq(k, D64_TWO):
        t = dsqrt(x)
    else:
        t = dexp(ddiv(dlog(x), k))
        var under = _ipow(t, dto_int(k) - 1)
        if dgt(under, D64_ZERO) and dlt(under, D64_INF):
            t = dsub(t, ddiv(dsub(t, ddiv(x, under)), k))
    return dneg(t) if dlt(y, D64_ZERO) else t


# ================================================================ a transformation: its tails


@always_inline
def _tails[OP: Int](i: Int, a: LawArgs, w: TailsP):
    """i0 plan, i1 the row, i2 B, i3 the points y, i4 F, i5 S (both from the base on the way in, the law's on the way out),
    i6 half (DLO_ABS)."""
    var b = _of(w, a.i0, i)
    var f = w[unsafe_offset=a.i4 + i]
    var s = w[unsafe_offset=a.i5 + i]
    var p1 = w[unsafe_offset=a.i1 + a.i2 + b]
    var p2 = w[unsafe_offset=a.i1 + 2 * a.i2 + b]
    comptime if OP == DLO_AFFINE:
        if dlt(p2, D64_ZERO):
            w[unsafe_offset=a.i4 + i] = s
            w[unsafe_offset=a.i5 + i] = f
    elif OP == DLO_RECIP:
        w[unsafe_offset=a.i4 + i] = s
        w[unsafe_offset=a.i5 + i] = f
    elif OP == DLO_TRUNC:
        var y = w[unsafe_offset=a.i3 + i]
        if disnan(f) or disnan(s):
            return
        if dle(y, p1) or dge(y, p2):
            w[unsafe_offset=a.i4 + i] = D64_ZERO if dle(y, p1) else D64_ONE
            w[unsafe_offset=a.i5 + i] = D64_ONE if dle(y, p1) else D64_ZERO
            return
        var fa = _exp_of(w[unsafe_offset=a.i1 + 3 * a.i2 + b])
        var sa = _exp_of(w[unsafe_offset=a.i1 + 4 * a.i2 + b])
        var fb = _exp_of(w[unsafe_offset=a.i1 + 5 * a.i2 + b])
        var sb = _exp_of(w[unsafe_offset=a.i1 + 6 * a.i2 + b])
        var mass = _exp_of(w[unsafe_offset=a.i1 + 7 * a.i2 + b])
        w[unsafe_offset=a.i4 + i] = _unit(ddiv(_between(fa, sa, f, s), mass))
        w[unsafe_offset=a.i5 + i] = _unit(ddiv(_between(f, s, fb, sb), mass))
    elif OP == DLO_ORDER:
        if disnan(f) or disnan(s):
            return
        var up = dadd(dsub(p2, p1), D64_ONE)
        w[unsafe_offset=a.i4 + i] = d_betainc(p1, up, f, s)
        w[unsafe_offset=a.i5 + i] = d_betainc(up, p1, s, f)
    else:
        var f1 = w[unsafe_offset=a.i4 + i + a.i6]
        var s1 = w[unsafe_offset=a.i5 + i + a.i6]
        w[unsafe_offset=a.i4 + i] = _between(f1, s1, f, s)
        w[unsafe_offset=a.i5 + i] = _unit(dadd(s, f1))


@always_inline
def _logs[OP: Int](i: Int, a: LawArgs, w: TailsP):
    """`_tails` of the tails' logarithms."""
    var b = _of(w, a.i0, i)
    var f = w[unsafe_offset=a.i4 + i]
    var s = w[unsafe_offset=a.i5 + i]
    var p1 = w[unsafe_offset=a.i1 + a.i2 + b]
    var p2 = w[unsafe_offset=a.i1 + 2 * a.i2 + b]
    comptime if OP == DLO_AFFINE:
        if dlt(p2, D64_ZERO):
            w[unsafe_offset=a.i4 + i] = s
            w[unsafe_offset=a.i5 + i] = f
    elif OP == DLO_RECIP:
        w[unsafe_offset=a.i4 + i] = s
        w[unsafe_offset=a.i5 + i] = f
    elif OP == DLO_TRUNC:
        var y = w[unsafe_offset=a.i3 + i]
        if disnan(f) or disnan(s):
            return
        if dle(y, p1) or dge(y, p2):
            w[unsafe_offset=a.i4 + i] = D64_NEG_INF if dle(y, p1) else D64_ZERO
            w[unsafe_offset=a.i5 + i] = D64_ZERO if dle(y, p1) else D64_NEG_INF
            return
        var mass = w[unsafe_offset=a.i1 + 7 * a.i2 + b]
        var low = _log_between(w[unsafe_offset=a.i1 + 3 * a.i2 + b], w[unsafe_offset=a.i1 + 4 * a.i2 + b], f, s)
        var high = _log_between(f, s, w[unsafe_offset=a.i1 + 5 * a.i2 + b], w[unsafe_offset=a.i1 + 6 * a.i2 + b])
        w[unsafe_offset=a.i4 + i] = dmin(D64_ZERO, dsub(low, mass))
        w[unsafe_offset=a.i5 + i] = dmin(D64_ZERO, dsub(high, mass))
    elif OP == DLO_ORDER:
        if disnan(f) or disnan(s):
            return
        var up = dadd(dsub(p2, p1), D64_ONE)
        w[unsafe_offset=a.i4 + i] = _log_beta_tail(p1, up, f, s)
        w[unsafe_offset=a.i5 + i] = _log_beta_tail(up, p1, s, f)
    else:
        var f1 = w[unsafe_offset=a.i4 + i + a.i6]
        var s1 = w[unsafe_offset=a.i5 + i + a.i6]
        w[unsafe_offset=a.i4 + i] = _log_between(f1, s1, f, s)
        var both = sd_logaddexp(s, f1)
        w[unsafe_offset=a.i5 + i] = both if disnan(both) else dmin(D64_ZERO, both)


@always_inline
def _density[OP: Int](i: Int, a: LawArgs, w: TailsP):
    """i0 plan, i1 the row, i2 B, i3 the points y, i4 the base's points z, i5 the log density, i6 half (DLO_ABS), i7 and i8 the
    logs of the base's tails (DLO_ORDER)."""
    var b = _of(w, a.i0, i)
    var y = w[unsafe_offset=a.i3 + i]
    var d = w[unsafe_offset=a.i5 + i]
    if disnan(y) or disnan(d):
        w[unsafe_offset=a.i5 + i] = D64_NAN
        return
    var p1 = w[unsafe_offset=a.i1 + a.i2 + b]
    var p2 = w[unsafe_offset=a.i1 + 2 * a.i2 + b]
    comptime if OP == DLO_AFFINE:
        d = dsub(d, dlog(dabs(p2)))
    elif OP == DLO_TRUNC:
        d = D64_NEG_INF if dlt(y, p1) or dgt(y, p2) else dsub(d, w[unsafe_offset=a.i1 + 7 * a.i2 + b])
    elif OP == DLO_ORDER:
        var below = dsub(p1, D64_ONE)
        var above = dsub(p2, p1)
        if dgt(below, D64_ZERO):
            d = dadd(d, dmul(below, w[unsafe_offset=a.i7 + i]))
        if dgt(above, D64_ZERO):
            d = dadd(d, dmul(above, w[unsafe_offset=a.i8 + i]))
        d = dsub(d, d_log_beta(p1, dadd(above, D64_ONE)))
    elif OP == DLO_ABS:
        d = D64_NEG_INF if dlt(y, D64_ZERO) else sd_logaddexp(d, w[unsafe_offset=a.i5 + i + a.i6])
    elif OP == DLO_EXP:
        d = dsub(d, w[unsafe_offset=a.i4 + i]) if dgt(y, D64_ZERO) and not deq(d, D64_NEG_INF) else D64_NEG_INF
    elif OP == DLO_LOG:
        d = D64_NEG_INF if deq(d, D64_NEG_INF) or deq(dabs(y), D64_INF) else dadd(d, y)
    elif OP == DLO_RECIP:
        var inside = dgt(y, D64_ZERO) if dgt(p1, D64_ZERO) else dlt(y, D64_ZERO)
        if not inside or deq(d, D64_NEG_INF):
            d = D64_NEG_INF
        else:
            d = dsub(d, dmul(D64_TWO, dlog(dabs(y))))
    else:
        if not deq(d, D64_NEG_INF):
            d = dadd(d, dsub(dmul(dsub(ddiv(D64_ONE, p1), D64_ONE), dlog(dabs(y))), dlog(p1)))
    w[unsafe_offset=a.i5 + i] = d


# ================================================================ a transformation: a probability back, a number forth


@always_inline
def _back[OP: Int](i: Int, a: LawArgs, w: TailsP):
    """i0 plan, i1 the row, i2 B, i3 the lower tail, i4 the upper one (the law's on the way in, the base's on the way out)."""
    var b = _of(w, a.i0, i)
    var p = w[unsafe_offset=a.i3 + i]
    var q = w[unsafe_offset=a.i4 + i]
    var p1 = w[unsafe_offset=a.i1 + a.i2 + b]
    var p2 = w[unsafe_offset=a.i1 + 2 * a.i2 + b]
    comptime if OP == DLO_AFFINE:
        if dlt(p2, D64_ZERO):
            w[unsafe_offset=a.i3 + i] = q
            w[unsafe_offset=a.i4 + i] = p
        elif not dgt(p2, D64_ZERO):
            w[unsafe_offset=a.i3 + i] = D64_NAN
    elif OP == DLO_RECIP:
        w[unsafe_offset=a.i3 + i] = q
        w[unsafe_offset=a.i4 + i] = p
    elif OP == DLO_TRUNC:
        var mass = _exp_of(w[unsafe_offset=a.i1 + 7 * a.i2 + b])
        w[unsafe_offset=a.i3 + i] = _unit(dadd(_exp_of(w[unsafe_offset=a.i1 + 3 * a.i2 + b]), dmul(p, mass)))
        w[unsafe_offset=a.i4 + i] = _unit(dadd(_exp_of(w[unsafe_offset=a.i1 + 6 * a.i2 + b]), dmul(q, mass)))
    else:
        if disnan(p) or not _order_ok(p1, p2):
            w[unsafe_offset=a.i3 + i] = D64_NAN
            return
        var up = dadd(dsub(p2, p1), D64_ONE)
        var low: D64
        var high: D64
        if dle(p, q):
            low = d_betaincinv(p1, up, p)
            high = d_betaincinv(up, p1, q) if dgt(low, D64_HALF) else dsub(D64_ONE, low)
        else:
            high = d_betaincinv(up, p1, q)
            low = d_betaincinv(p1, up, p) if dgt(high, D64_HALF) else dsub(D64_ONE, high)
        w[unsafe_offset=a.i3 + i] = low
        w[unsafe_offset=a.i4 + i] = high


@always_inline
def _forth[OP: Int](i: Int, a: LawArgs, w: TailsP):
    """i0 plan, i1 the row, i2 B, i3 the numbers: x, then y."""
    var b = _of(w, a.i0, i)
    var x = w[unsafe_offset=a.i3 + i]
    if disnan(x):
        return
    var p1 = w[unsafe_offset=a.i1 + a.i2 + b]
    var p2 = w[unsafe_offset=a.i1 + 2 * a.i2 + b]
    comptime if OP == DLO_AFFINE:
        x = dadd(p1, dmul(p2, x))
        if deq(w[unsafe_offset=a.i1 + 3 * a.i2 + b], D64_ONE) and not dgt(p2, D64_ZERO):
            x = D64_NAN
    elif OP == DLO_TRUNC:
        x = dmin(p2, dmax(p1, x)) if dlt(p1, p2) else D64_NAN
    elif OP == DLO_ABS:
        x = dabs(x)
    elif OP == DLO_EXP:
        x = _exp_of(x)
    elif OP == DLO_LOG:
        x = dlog(x) if dgt(x, D64_ZERO) else D64_NEG_INF
    elif OP == DLO_RECIP:
        if deq(x, D64_ZERO):
            x = D64_INF if dgt(p1, D64_ZERO) else D64_NEG_INF
        else:
            x = ddiv(D64_ONE, x)
    else:
        x = _ipow(x, dto_int(p1))
    w[unsafe_offset=a.i3 + i] = x


# ================================================================ mixtures, pairs, searches


@always_inline
def _put(i: Int, a: LawArgs, w: TailsP):
    """i0 plan (its operand 0 the array), i1 the array, i2 the answer: element i of the array, broadcast."""
    w[unsafe_offset=a.i2 + i] = dcanon(_operand(w.unsafe_offset(a.i0), 0, i, w.unsafe_offset(a.i1)))


@always_inline
def _words(i: Int, a: LawArgs, w: TailsP):
    """The words of a law made from another: i0 the plan of the new shape over the old one, i1 the old word of each new one (-1:
    none), i2 the constants, i3 the old law, i4 its B, i5 the new B, i6 the answer."""
    var word = i // a.i5
    var source = dto_int(w[unsafe_offset=a.i1 + word])
    w[unsafe_offset=a.i6 + i] = w[unsafe_offset=a.i2 + word] if source < 0 else w[unsafe_offset=a.i3 + source * a.i4 + _of(w, a.i0, i - word * a.i5)]


@always_inline
def _mix[LOG: Bool](i: Int, a: LawArgs, w: TailsP):
    """i0 plan, i1 the component's weight row, i2 the component's values, i3 the sum, i4 1 for the first component."""
    var v = w[unsafe_offset=a.i2 + i]
    var weight = w[unsafe_offset=a.i1 + _of(w, a.i0, i)]
    comptime if LOG:
        v = D64_NEG_INF if deq(weight, D64_ZERO) else dadd(v, dlog(weight))
        w[unsafe_offset=a.i3 + i] = v if a.i4 != 0 else sd_logaddexp(w[unsafe_offset=a.i3 + i], v)
    else:
        v = D64_ZERO if deq(weight, D64_ZERO) else dmul(v, weight)
        w[unsafe_offset=a.i3 + i] = v if a.i4 != 0 else dadd(w[unsafe_offset=a.i3 + i], v)


@always_inline
def _ends(i: Int, a: LawArgs, w: TailsP):
    """i0, i1 a component's ends, i2, i3 the law's, i4 1 for the first component."""
    var low = w[unsafe_offset=a.i0 + i]
    var high = w[unsafe_offset=a.i1 + i]
    if a.i4 == 0:
        low = D64_NAN if disnan(low) or disnan(w[unsafe_offset=a.i2 + i]) else dmin(low, w[unsafe_offset=a.i2 + i])
        high = D64_NAN if disnan(high) or disnan(w[unsafe_offset=a.i3 + i]) else dmax(high, w[unsafe_offset=a.i3 + i])
    w[unsafe_offset=a.i2 + i] = dcanon(low)
    w[unsafe_offset=a.i3 + i] = dcanon(high)


@always_inline
def _pair[LOG: Bool](i: Int, a: LawArgs, w: TailsP):
    """i0 the given probabilities (LOG: their logarithms), i1 the lower tails, i2 the upper ones, i3 1 when the upper tail is
    given."""
    var p = w[unsafe_offset=a.i0 + i]
    var other: D64
    comptime if LOG:
        if not dle(p, D64_ZERO):
            p = D64_NAN
        other = p if disnan(p) else sd_log1mexp(dneg(p))
    else:
        if not (dge(p, D64_ZERO) and dle(p, D64_ONE)):
            p = D64_NAN
        other = p if disnan(p) else dsub(D64_ONE, p)
    w[unsafe_offset=a.i1 + i] = p if a.i3 == 0 else other
    w[unsafe_offset=a.i2 + i] = other if a.i3 == 0 else p


@always_inline
def _halve(i: Int, a: LawArgs, w: TailsP):
    """i0, i1 the places the answer lies between, i2 the lower tail at their middle, i3 the upper one, i4 the lower tail wanted,
    i5 the upper one."""
    var low = w[unsafe_offset=a.i0 + i]
    var high = w[unsafe_offset=a.i1 + i]
    if low >= high:
        return
    var middle = low + ((high - low) >> 1)
    var reached = (dge(w[unsafe_offset=a.i2 + i], w[unsafe_offset=a.i4 + i]) if dle(w[unsafe_offset=a.i4 + i], w[unsafe_offset=a.i5 + i]) else dle(w[unsafe_offset=a.i3 + i], w[unsafe_offset=a.i5 + i]))
    if reached:
        w[unsafe_offset=a.i1 + i] = middle
    else:
        w[unsafe_offset=a.i0 + i] = middle + 1


@always_inline
def _at_ends(i: Int, a: LawArgs, w: TailsP):
    """The answer of a quantile: i0 plan, i1, i2 the ends of the support, i3 the given probabilities, i4 the numbers found, i5 0
    the lower tail was given, 1 the upper one, 2 the lower tail's logarithm, 3 the upper one's."""
    var b = _of(w, a.i0, i)
    var low = w[unsafe_offset=a.i1 + b]
    var high = w[unsafe_offset=a.i2 + b]
    var p = w[unsafe_offset=a.i3 + i]
    var none = D64_ZERO if a.i5 < 2 else D64_NEG_INF
    var all = D64_ONE if a.i5 < 2 else D64_ZERO
    var x = w[unsafe_offset=a.i4 + i]
    if disnan(low) or disnan(high) or not (dge(p, none) and dle(p, all)):
        x = D64_NAN
    elif deq(p, none):
        x = low if a.i5 % 2 == 0 else high
    elif deq(p, all):
        x = high if a.i5 % 2 == 0 else low
    elif not disnan(x):
        x = dmin(high, dmax(low, x))
    w[unsafe_offset=a.i4 + i] = dcanon(x)


# ================================================================ means


@always_inline
def _sort(i: Int, a: LawArgs, w: TailsP):
    """Parameter i's i1 corners at i0, rising (i2 B)."""
    for k in range(1, a.i1):  # small-loop(a law's corners)
        var v = w[unsafe_offset=a.i0 + k * a.i2 + i]
        var j = k - 1
        while j >= 0 and dgt(w[unsafe_offset=a.i0 + j * a.i2 + i], v):  # small-loop(the corners before it)
            w[unsafe_offset=a.i0 + (j + 1) * a.i2 + i] = w[unsafe_offset=a.i0 + j * a.i2 + i]
            j -= 1
        w[unsafe_offset=a.i0 + (j + 1) * a.i2 + i] = v


@always_inline
def _node(i: Int, a: LawArgs, w: TailsP):
    """A node of a mean over a component's probabilities: i0, i1 its tails at the corners, i2 B, i3 the lower tail, i4 the upper
    one, i5 the node's weight. Between two corners the lower tail up to 1/2 is one piece, the upper tail up to 1/2 another,
    each by the tanh-sinh rule core/contin_laws_moments.mojo states."""
    var run = i // a.i2
    var b = i - run * a.i2
    var piece = run // LAW_NODES
    var k = piece // 2
    var upper = piece % 2 == 1
    var from_tail = w[unsafe_offset=a.i1 + (k + 1) * a.i2 + b] if upper else w[unsafe_offset=a.i0 + k * a.i2 + b]
    var to_tail = w[unsafe_offset=a.i1 + k * a.i2 + b] if upper else w[unsafe_offset=a.i0 + (k + 1) * a.i2 + b]
    var width = dsub(dmin(to_tail, D64_HALF), from_tail)
    var p = D64_HALF
    var weight = D64_ZERO
    if dgt(width, D64_ZERO):
        var node = quantile_node(run % LAW_NODES - QUANTILE_LOW)
        p = quantile_place(from_tail, width, node[0])
        weight = dmul(width, node[1])
    var other = dsub(D64_ONE, p)
    w[unsafe_offset=a.i3 + i] = other if upper else p
    w[unsafe_offset=a.i4 + i] = p if upper else other
    w[unsafe_offset=a.i5 + i] = weight


@always_inline
def _past_nodes(b: Int, a: LawArgs, w: TailsP, tails: Int, t: Int) -> D64:
    """What lies past node t, the outermost of a tail whose probabilities stand at `tails`, in `_reduce`'s sum; NaN where it has no
    end."""
    var outer = w[unsafe_offset=a.i1 + t * a.i3 + b]
    var p = w[unsafe_offset=tails + t * a.i3 + b]
    var inner = t + REST_APART
    var apart = dlog(ddiv(w[unsafe_offset=tails + inner * a.i3 + b], p))
    if not dgt(apart, D64_ZERO):
        return D64_ZERO
    var slope = rest_slope(outer, w[unsafe_offset=a.i1 + inner * a.i3 + b], apart)
    if not dlt(slope, REST_ENDLESS):
        return D64_NAN
    var width = ddiv(w[unsafe_offset=a.i0 + t * a.i3 + b], quantile_node(-QUANTILE_LOW)[1])  # the piece's own
    return dmul(dmul(width, outer), power_rest(slope, dsub(dlog(p), dlog(width)), -QUANTILE_LOW))


@always_inline
def _reduce(b: Int, a: LawArgs, w: TailsP):
    """Parameter b's mean: i0 the weights, i1 the values, i2 their number a parameter, i3 B, i4 the rule's whole weight, i5 and
    i6 the nodes' tails, i7 a row that is NaN outside the domain, i8 the answer. The outermost node of a tail holds
    1e-293^(1 - n / c) of a mean of x^n under a density of the power -1 - c. Where that is a part of the mean at all, n / c is read
    from it and a node further in (`rest_slope`): below 1 what lies past the nodes is added (core/contin_laws_moments.mojo `power_rest`,
    lane w834: a mean beside its end was called infinite), and at 1 the mean is infinite (of no value where both tails are)."""
    if disnan(w[unsafe_offset=a.i7 + b]):
        w[unsafe_offset=a.i8 + b] = D64_NAN
        return
    var total = D64_ZERO
    var size = D64_ZERO
    var low = D64_ZERO
    var high = D64_ZERO
    var low_at = -1
    var high_at = -1
    for t in range(a.i2):  # small-loop(the rule's nodes)
        var weight = w[unsafe_offset=a.i0 + t * a.i3 + b]
        if deq(weight, D64_ZERO):
            continue
        var term = dmul(weight, w[unsafe_offset=a.i1 + t * a.i3 + b])
        total = dadd(total, term)
        size = dadd(size, dabs(term))
        if t % LAW_NODES == 0:
            if dlt(w[unsafe_offset=a.i5 + t * a.i3 + b], _END):
                low = term
                low_at = t
            elif dlt(w[unsafe_offset=a.i6 + t * a.i3 + b], _END):
                high = term
                high_at = t
    var far = dmul(REST_LEAST, size)
    var below = False
    var above = False
    if dgt(dabs(low), far):
        var rest = _past_nodes(b, a, w, a.i5, low_at)
        below = disnan(rest)
        if not below:
            total = dadd(total, rest)
    if dgt(dabs(high), far):
        var rest = _past_nodes(b, a, w, a.i6, high_at)
        above = disnan(rest)
        if not above:
            total = dadd(total, rest)
    var mean = ddiv(total, w[unsafe_offset=a.i4])
    if below or above:
        var way_low = D64_NEG_INF if dlt(low, D64_ZERO) else D64_INF
        var way_high = D64_NEG_INF if dlt(high, D64_ZERO) else D64_INF
        mean = way_low if below else way_high
        if below and above and way_low != way_high:
            mean = D64_NAN
    w[unsafe_offset=a.i8 + b] = dcanon(mean)


@always_inline
def _about(b: Int, a: LawArgs, w: TailsP):
    """E (x - c)^n, n = i6 at most 4, from i0 the mean, i1 the variance, i2 the skewness, i3 the excess kurtosis: i4 c, i5 the
    answer."""
    var mean = w[unsafe_offset=a.i0 + b]
    var var2 = w[unsafe_offset=a.i1 + b]
    var c = w[unsafe_offset=a.i4 + b]
    var shift = D64_ZERO if mean == c else dsub(mean, c)
    var still = deq(shift, D64_ZERO)
    var n = a.i6
    var r = D64_NAN if disnan(mean) else D64_ONE
    if n == 1:
        r = shift
    elif n == 2:
        r = var2 if still else dadd(var2, dmul(shift, shift))
    elif n >= 3:
        var skew = w[unsafe_offset=a.i2 + b]
        var third = D64_ZERO if deq(skew, D64_ZERO) else dmul(skew, dmul(var2, dsqrt(var2)))
        if n == 3:
            r = third if still else dadd(third, dmul(shift, dadd(dmul(dfrom_int(3), var2), dmul(shift, shift))))
        else:
            r = dmul(dadd(w[unsafe_offset=a.i3 + b], dfrom_int(3)), dmul(var2, var2))
            if not still:
                var square = dmul(shift, shift)
                r = dadd(r, dmul(dfrom_int(4), dmul(third, shift)))
                r = dadd(r, dmul(square, dadd(dmul(dfrom_int(6), var2), square)))
    w[unsafe_offset=a.i5 + b] = dcanon(r)


@always_inline
def _upright(b: Int, a: LawArgs, w: TailsP):
    """Shift and scale i1 (a transformation's row, -1: none; i2 B) as a law of a positive scale and a sign: y is the sign times
    a number whose shift i3 and scale i4 the summaries take; i5 the sign."""
    var loc = D64_ZERO
    var scale = D64_ONE
    if a.i1 >= 0:
        loc = w[unsafe_offset=a.i1 + a.i2 + b]
        scale = w[unsafe_offset=a.i1 + 2 * a.i2 + b]
        if deq(w[unsafe_offset=a.i1 + 3 * a.i2 + b], D64_ONE) and not dgt(scale, D64_ZERO):
            scale = D64_NAN
    var turned = dlt(scale, D64_ZERO)
    w[unsafe_offset=a.i3 + b] = dneg(loc) if turned else loc
    w[unsafe_offset=a.i4 + b] = dabs(scale)
    w[unsafe_offset=a.i5 + b] = dneg(D64_ONE) if turned else D64_ONE


# ================================================================ tables


@always_inline
def _edge_below(x: D64, w: TailsP, at: Int, n: Int, step: Int) -> Int:
    """The last of n rising numbers (at, at + step, ..) that is at most x, -1 for none."""
    var low = 0
    var high = n
    while low < high:  # small-loop(a binary search)
        var middle = (low + high) // 2
        if dle(w[unsafe_offset=at + middle * step], x):
            low = middle + 1
        else:
            high = middle
    return low - 1


@always_inline
def _hist_tails(i: Int, a: LawArgs, w: TailsP):
    """i0 plan, i1 the table, i2 B, i3 its bins, i4 the points, i5 F, i6 S."""
    var b = _of(w, a.i0, i)
    var z = w[unsafe_offset=a.i4 + i]
    var n = a.i3
    var at = a.i1 + b
    var f = D64_NAN
    var s = D64_NAN
    if not disnan(z):
        var k = _edge_below(z, w, at, n + 1, a.i2)
        if k < 0 or k >= n:
            f = D64_ZERO if k < 0 else D64_ONE
            s = D64_ONE if k < 0 else D64_ZERO
        else:
            var h = w[unsafe_offset=at + (n + 1 + k) * a.i2]
            f = _unit(dadd(w[unsafe_offset=at + (2 * n + 1 + k) * a.i2], dmul(h, dsub(z, w[unsafe_offset=at + k * a.i2]))))
            s = _unit(dadd(w[unsafe_offset=at + (3 * n + 3 + k) * a.i2], dmul(h, dsub(w[unsafe_offset=at + (k + 1) * a.i2], z))))
    w[unsafe_offset=a.i5 + i] = f
    w[unsafe_offset=a.i6 + i] = s


@always_inline
def _points_tails(i: Int, a: LawArgs, w: TailsP):
    """`_hist_tails` of a table of i3 points."""
    var b = _of(w, a.i0, i)
    var z = w[unsafe_offset=a.i4 + i]
    var at = a.i1 + b
    var f = D64_NAN
    var s = D64_NAN
    if not disnan(z):
        var k = _edge_below(z, w, at, a.i3, a.i2)
        f = D64_ZERO if k < 0 else w[unsafe_offset=at + (2 * a.i3 + k) * a.i2]
        s = D64_ONE if k < 0 else w[unsafe_offset=at + (3 * a.i3 + k) * a.i2]
    w[unsafe_offset=a.i5 + i] = f
    w[unsafe_offset=a.i6 + i] = s


@always_inline
def _hist_density(i: Int, a: LawArgs, w: TailsP):
    """i0 plan, i1 the table, i2 B, i3 its bins, i4 the points, i5 the log density (a bin holds its left edge, no bin the last
    one)."""
    var z = w[unsafe_offset=a.i4 + i]
    var at = a.i1 + _of(w, a.i0, i)
    var d = D64_NAN
    if not disnan(z):
        var k = _edge_below(z, w, at, a.i3 + 1, a.i2)
        d = D64_NEG_INF if k < 0 or k >= a.i3 else dlog(w[unsafe_offset=at + (a.i3 + 1 + k) * a.i2])
    w[unsafe_offset=a.i5 + i] = d


@always_inline
def _points_mass(i: Int, a: LawArgs, w: TailsP):
    """`_hist_density` of a table of points: the log of the mass at one, -inf elsewhere."""
    var z = w[unsafe_offset=a.i4 + i]
    var at = a.i1 + _of(w, a.i0, i)
    var d = D64_NAN
    if not disnan(z):
        var k = _edge_below(z, w, at, a.i3, a.i2)
        d = D64_NEG_INF
        if k >= 0 and deq(w[unsafe_offset=at + k * a.i2], z):
            d = dlog(w[unsafe_offset=at + (a.i3 + k) * a.i2])
    w[unsafe_offset=a.i5 + i] = d


@always_inline
def _first_reached(p: D64, q: D64, w: TailsP, below: Int, above: Int, n: Int, step: Int) -> Int:
    """The first of n places whose lower tail reaches p, read from the tail that is small (n - 1 where none does)."""
    var low = 0
    var high = n - 1
    var by_low = dle(p, q)
    while low < high:  # small-loop(a binary search)
        var middle = (low + high) // 2
        var reached = dge(w[unsafe_offset=below + middle * step], p) if by_low else dle(w[unsafe_offset=above + middle * step], q)
        if reached:
            high = middle
        else:
            low = middle + 1
    return low


@always_inline
def _hist_quantile(i: Int, a: LawArgs, w: TailsP):
    """i0 plan, i1 the table, i2 B, i3 its bins, i4 the lower tail, i5 the upper one, i6 the answer."""
    var p = w[unsafe_offset=a.i4 + i]
    var q = w[unsafe_offset=a.i5 + i]
    var at = a.i1 + _of(w, a.i0, i)
    var n = a.i3
    var x = D64_NAN
    if not disnan(p) and not disnan(q):
        var below = at + (2 * n + 1) * a.i2
        var above = at + (3 * n + 2) * a.i2
        var k = _first_reached(p, q, w, below, above, n + 1, a.i2)
        if k == 0:
            x = w[unsafe_offset=at]
        else:
            var h = w[unsafe_offset=at + (n + k) * a.i2]
            var left = w[unsafe_offset=at + (k - 1) * a.i2]
            var right = w[unsafe_offset=at + k * a.i2]
            if dle(p, q):
                x = dadd(left, ddiv(dsub(p, w[unsafe_offset=below + (k - 1) * a.i2]), h))
            else:
                x = dsub(right, ddiv(dsub(q, w[unsafe_offset=above + k * a.i2]), h))
            x = dmin(right, dmax(left, x))
    w[unsafe_offset=a.i6 + i] = x


@always_inline
def _points_quantile(i: Int, a: LawArgs, w: TailsP):
    """`_hist_quantile` of a table of i3 points: the first whose lower tail reaches p."""
    var p = w[unsafe_offset=a.i4 + i]
    var q = w[unsafe_offset=a.i5 + i]
    var at = a.i1 + _of(w, a.i0, i)
    var x = D64_NAN
    if not disnan(p) and not disnan(q):
        x = w[unsafe_offset=at + _first_reached(p, q, w, at + 2 * a.i3 * a.i2, at + 3 * a.i3 * a.i2, a.i3, a.i2) * a.i2]
    w[unsafe_offset=a.i6 + i] = x


@always_inline
def _hist_build(i: Int, a: LawArgs, w: TailsP):
    """Word i of a histogram's table: i0 the counts, i1 the edges, i2 the bins, i3 1 when the counts are densities, i4 the
    table."""
    var n = a.i2
    var total = D64_ZERO
    var part = D64_ZERO
    var region = 0 if i <= n else (1 if i <= 2 * n else (2 if i <= 3 * n + 1 else 3))
    var k = i if region == 0 else (i - n - 1 if region == 1 else (i - 2 * n - 1 if region == 2 else i - 3 * n - 2))
    if region == 0:
        w[unsafe_offset=a.i4 + i] = w[unsafe_offset=a.i1 + i]
        return
    for j in range(n):  # small-loop(the histogram's bins)
        var c = w[unsafe_offset=a.i0 + j]
        var mass = dmul(c, dsub(w[unsafe_offset=a.i1 + j + 1], w[unsafe_offset=a.i1 + j])) if a.i3 != 0 else c
        total = dadd(total, mass)
        if (region == 2 and j < k) or (region == 3 and j >= k):
            part = dadd(part, mass)
    if region == 1:
        var width = D64_ONE if a.i3 != 0 else dsub(w[unsafe_offset=a.i1 + k + 1], w[unsafe_offset=a.i1 + k])
        w[unsafe_offset=a.i4 + i] = ddiv(ddiv(w[unsafe_offset=a.i0 + k], width), total)
    elif (region == 2 and k == n) or (region == 3 and k == 0):
        w[unsafe_offset=a.i4 + i] = D64_ONE
    else:
        w[unsafe_offset=a.i4 + i] = ddiv(part, total)


@always_inline
def _points_place(i: Int, a: LawArgs, w: TailsP):
    """Point i of i2 (i0 the points, i1 their masses) written where it stands among the rising ones in the table i3."""
    var x = w[unsafe_offset=a.i0 + i]
    var rank = 0
    for j in range(a.i2):  # small-loop(the table's points)
        if dlt(w[unsafe_offset=a.i0 + j], x) or (j < i and deq(w[unsafe_offset=a.i0 + j], x)):
            rank += 1
    w[unsafe_offset=a.i3 + rank] = x
    w[unsafe_offset=a.i3 + a.i2 + rank] = w[unsafe_offset=a.i1 + i]


@always_inline
def _points_sum(i: Int, a: LawArgs, w: TailsP):
    """The lower tail at point i, or at i - i2 the upper one: i0 the table, i2 its points."""
    var n = a.i2
    var upper = i >= n
    var k = i - n if upper else i
    var total = D64_ZERO
    for j in range(k + 1 if upper else 0, n if upper else k + 1):  # small-loop(the table's points)
        total = dadd(total, w[unsafe_offset=a.i0 + n + j])
    if not upper and k == n - 1:
        total = D64_ONE
    w[unsafe_offset=a.i0 + 2 * n + i] = total


@always_inline
def _span(u0: D64, u1: D64, n: Int) -> D64:
    """The mean of u^n over [u0, u1]: the sum of u0^k u1^(n - k) over n + 1, by Horner."""
    var total = D64_ONE
    var power = D64_ONE
    for _ in range(n):  # small-loop(the moment's order)
        power = dmul(power, u0)
        total = dadd(dmul(total, u1), power)
    return ddiv(total, dfrom_int(n + 1))


@always_inline
def _table_moment[HIST: Bool](b: Int, a: LawArgs, w: TailsP):
    """E (y - c)^n of y = l + s x, x of a table: i0 the table, i1 B, i2 its bins or points, i3 l, i4 s, i5 c, i6 n, i7 the
    answer."""
    var at = a.i0 + b
    var loc = dsub(w[unsafe_offset=a.i3 + b], w[unsafe_offset=a.i5 + b])
    var scale = w[unsafe_offset=a.i4 + b]
    var n = a.i2
    var total = D64_ZERO
    for k in range(n):  # small-loop(the table's rows)
        var u0 = dadd(loc, dmul(scale, w[unsafe_offset=at + k * a.i1]))
        comptime if HIST:
            var u1 = dadd(loc, dmul(scale, w[unsafe_offset=at + (k + 1) * a.i1]))
            var mass = dmul(w[unsafe_offset=at + (n + 1 + k) * a.i1], dsub(w[unsafe_offset=at + (k + 1) * a.i1], w[unsafe_offset=at + k * a.i1]))
            total = dadd(total, dmul(mass, _span(u0, u1, a.i6)))
        else:
            total = dadd(total, dmul(w[unsafe_offset=at + (n + k) * a.i1], _ipow(u0, a.i6)))
    w[unsafe_offset=a.i7 + b] = dcanon(total)


@always_inline
def _table_entropy[HIST: Bool](b: Int, a: LawArgs, w: TailsP):
    """i0 the table, i1 B, i2 its bins or points, i4 the scale, i7 the answer."""
    var at = a.i0 + b
    var n = a.i2
    var total = D64_ZERO
    for k in range(n):  # small-loop(the table's rows)
        comptime if HIST:
            var h = w[unsafe_offset=at + (n + 1 + k) * a.i1]
            if dgt(h, D64_ZERO):
                total = dsub(total, dmul(dmul(h, dsub(w[unsafe_offset=at + (k + 1) * a.i1], w[unsafe_offset=at + k * a.i1])), dlog(h)))
        else:
            var p = w[unsafe_offset=at + (n + k) * a.i1]
            if dgt(p, D64_ZERO):
                total = dsub(total, dmul(p, dlog(p)))
    comptime if HIST:
        total = dadd(total, dlog(w[unsafe_offset=a.i4 + b]))
    w[unsafe_offset=a.i7 + b] = dcanon(total)


@always_inline
def _log_area(x: D64) -> D64:
    """x log x - x, 0 at 0."""
    return D64_ZERO if deq(x, D64_ZERO) else dsub(dmul(x, dlog(x)), x)


@always_inline
def _table_expect[HIST: Bool](b: Int, a: LawArgs, w: TailsP):
    """The integral of g(y) over [lb, ub], y = l + s x, x of a table: i0 the table, i1 B, i2 its rows, i3 l, i4 s, i5 lb, i6 ub,
    i7 g (0 y, 1 y^2, 2 log y), i8 1: over the probability of the range, i9 the answer."""
    var at = a.i0 + b
    var loc = w[unsafe_offset=a.i3 + b]
    var scale = w[unsafe_offset=a.i4 + b]
    var lb = w[unsafe_offset=a.i5 + b]
    var ub = w[unsafe_offset=a.i6 + b]
    var n = a.i2
    var total = D64_ZERO
    var held = D64_ZERO
    for k in range(n):  # small-loop(the table's rows)
        var y0 = dadd(loc, dmul(scale, w[unsafe_offset=at + k * a.i1]))
        comptime if HIST:
            var y1 = dadd(loc, dmul(scale, w[unsafe_offset=at + (k + 1) * a.i1]))
            var h = ddiv(w[unsafe_offset=at + (n + 1 + k) * a.i1], scale)
            y0 = dmax(y0, lb)
            y1 = dmin(y1, ub)
            if not dlt(y0, y1) or deq(h, D64_ZERO):
                continue
            var mass = dmul(h, dsub(y1, y0))
            held = dadd(held, mass)
            if a.i7 == 0:
                total = dadd(total, dmul(mass, _span(y0, y1, 1)))
            elif a.i7 == 1:
                total = dadd(total, dmul(mass, _span(y0, y1, 2)))
            else:
                total = D64_NAN if dlt(y0, D64_ZERO) else dadd(total, dmul(h, dsub(_log_area(y1), _log_area(y0))))
        else:
            if dlt(y0, lb) or dgt(y0, ub):
                continue
            var p = w[unsafe_offset=at + (n + k) * a.i1]
            held = dadd(held, p)
            var g = y0 if a.i7 == 0 else (dmul(y0, y0) if a.i7 == 1 else dlog(y0))
            total = dadd(total, dmul(p, g))
    if disnan(lb) or disnan(ub) or disnan(loc) or not dgt(scale, D64_ZERO):
        total = D64_NAN
    w[unsafe_offset=a.i9 + b] = dcanon(ddiv(total, held) if a.i8 != 0 else total)


# ================================================================ the mode


@always_inline
def _grid(i: Int, a: LawArgs, w: TailsP):
    """Probability i // B of i2 between those of i0 and i1 (B words each, i3 B): i4 the lower tail, i5 the upper one."""
    var j = i // a.i3
    var b = i - j * a.i3
    var low = w[unsafe_offset=a.i0 + b]
    var high = w[unsafe_offset=a.i1 + b]
    var p = high if j == a.i2 - 1 else dadd(low, dmul(dsub(high, low), ddiv(dfrom_int(j), dfrom_int(a.i2 - 1))))
    w[unsafe_offset=a.i4 + i] = p
    w[unsafe_offset=a.i5 + i] = dsub(D64_ONE, p)


@always_inline
def _peak(b: Int, a: LawArgs, w: TailsP):
    """The densest of i2 numbers of parameter b (the first of equal ones), and the grid's points beside it: i0, i1 the grid's
    ends in and out, i3 B, i4 the grid's lower tails, i5 the log densities, i6 the numbers, i7 the mode."""
    var best = -1
    var top = D64_NEG_INF
    for j in range(a.i2):  # small-loop(the grid's points)
        var d = w[unsafe_offset=a.i5 + j * a.i3 + b]
        if dgt(d, top):
            top = d
            best = j
    if best < 0:
        w[unsafe_offset=a.i7 + b] = D64_NAN
        return
    w[unsafe_offset=a.i7 + b] = dcanon(w[unsafe_offset=a.i6 + best * a.i3 + b])
    w[unsafe_offset=a.i0 + b] = w[unsafe_offset=a.i4 + max(best - 1, 0) * a.i3 + b]
    w[unsafe_offset=a.i1 + b] = w[unsafe_offset=a.i4 + min(best + 1, a.i2 - 1) * a.i3 + b]


# ================================================================ sums over a discrete law's numbers


@always_inline
def _blocks(i: Int, a: LawArgs, w: TailsP):
    """Block i // B of a sum: i0 the log masses, i1 the values, i2 their number a parameter, i3 B, i4 the answer. A number
    without mass adds nothing."""
    var block = i // a.i3
    var b = i - block * a.i3
    var total = D64_ZERO
    for t in range(block * LAW_SUM_BLOCK, min((block + 1) * LAW_SUM_BLOCK, a.i2)):  # small-loop(one block's numbers)
        var d = w[unsafe_offset=a.i0 + t * a.i3 + b]
        if not deq(d, D64_NEG_INF):
            total = dadd(total, dmul(dexp(d), w[unsafe_offset=a.i1 + t * a.i3 + b]))
    w[unsafe_offset=a.i4 + i] = total


@always_inline
def _fold(b: Int, a: LawArgs, w: TailsP):
    """The i1 blocks' sum of parameter b: i0 the blocks, i2 B, i3 a row that is NaN outside the domain, i4 the answer."""
    var total = D64_ZERO
    for t in range(a.i1):  # small-loop(the blocks)
        total = dadd(total, w[unsafe_offset=a.i0 + t * a.i2 + b])
    w[unsafe_offset=a.i4 + b] = D64_NAN if disnan(w[unsafe_offset=a.i3 + b]) else dcanon(total)


@always_inline
def _row(i: Int, a: LawArgs, w: TailsP):
    """Value i as a row (low, high): i0 the values, i1 the flags or the other ends, i2 the first row's place, i3 the kind (ROW_*)."""
    if a.i3 == ROW_COUNT:
        w[unsafe_offset=a.i2 + i] = UInt64(dto_int(w[unsafe_offset=a.i0 + i]))
        return
    var low: D64
    var high: D64
    if a.i3 == ROW_ITSELF:
        low = w[unsafe_offset=a.i0 + 2 * i]
        high = w[unsafe_offset=a.i0 + 2 * i + 1]
    else:
        low = w[unsafe_offset=a.i0 + i]
        high = low
        if a.i3 == ROW_ENDS:
            high = w[unsafe_offset=a.i1 + i]
        elif a.i3 == ROW_BELOW or (a.i3 == ROW_FLAG_BELOW and not deq(w[unsafe_offset=a.i1 + i], D64_ZERO)):
            low = D64_NEG_INF
        elif a.i3 == ROW_ABOVE or (a.i3 == ROW_FLAG_ABOVE and not deq(w[unsafe_offset=a.i1 + i], D64_ZERO)):
            high = D64_INF
    w[unsafe_offset=a.i2 + 2 * i] = low
    w[unsafe_offset=a.i2 + 2 * i + 1] = high


@always_inline
def _breaks(c: Int, a: LawArgs, w: TailsP):
    """How many numbers (or rows) of block c break a rule: i0 the numbers, i1 how many, i2 the rule (BREAKS_*), i3 the answer."""
    var found = 0
    for t in range(c * LAW_SUM_BLOCK, min((c + 1) * LAW_SUM_BLOCK, a.i1)):  # small-loop(one block's numbers)
        var broken: Bool
        if a.i2 <= BREAKS_OUTSIDE or a.i2 >= BREAKS_NEGATIVE:
            var v = w[unsafe_offset=a.i0 + t]
            if a.i2 == BREAKS_NEGATIVE:
                broken = dlt(v, D64_ZERO)
            elif a.i2 == BREAKS_POSITIVE:
                broken = dgt(v, D64_ZERO)
            elif a.i2 == BREAKS_FAR:
                broken = dlt(v, _FAR_MASS)
            elif a.i2 == BREAKS_OUTSIDE:
                broken = dlt(v, D64_ZERO) or dgt(v, D64_ONE)
            else:
                broken = disnan(v) or (a.i2 == BREAKS_INFINITE and deq(dabs(v), D64_INF))
        else:
            var low = w[unsafe_offset=a.i0 + 2 * t]
            var high = w[unsafe_offset=a.i0 + 2 * t + 1]
            if a.i2 == BREAKS_ROW_NAN:
                broken = disnan(low) or disnan(high)
            elif a.i2 == BREAKS_ROW_INFINITE:
                broken = deq(dabs(low), D64_INF) and deq(dabs(high), D64_INF)
            elif a.i2 == BREAKS_ROW_TURNED:
                broken = dgt(low, high)
            else:
                broken = not deq(low, high)
        found += 1 if broken else 0
    w[unsafe_offset=a.i3 + c] = dfrom_int(found)


# ================================================================ the rest: one line of arithmetic a cell


@always_inline
def _corner[ROW: Int](i: Int, a: LawArgs, w: TailsP):
    """The lower tail at corner i2 of a law, from its shape parameters: i0 their row, i1 B, i3 the answer, i4 the upper tail. Of a law
    of pieces (`corner_placed`) i3 holds the corner itself, and i4 is not read."""
    comptime DIST = corner_law(ROW)
    var s1 = w[unsafe_offset=a.i0 + i]
    var p = D64_HALF
    comptime if corner_placed(DIST):
        p = piece_corner[DIST](a.i2, s1)
    elif DIST == ST_MORE + CONT_TRIANG:
        p = s1
    elif law_has_corner(DIST - ST_MORE):
        p = law_corner[DIST - ST_MORE, False](a.i2, s1, w[unsafe_offset=a.i0 + a.i1 + i])
    w[unsafe_offset=a.i3 + i] = p
    w[unsafe_offset=a.i4 + i] = dsub(D64_ONE, p)


@always_inline
def law_cell[CELL: Int](i: Int, a: LawArgs, w: TailsP):
    """Unit i of the launch CELL over the room w (the functions above say what a cell's integers are)."""
    comptime if CELL == DLC_PUT:
        _put(i, a, w)
    elif CELL == DLC_WORDS:
        _words(i, a, w)
    elif CELL == DLC_ACROSS:
        # i0 plan, i1 a row, i2 the answer: the row's word of each element's parameter
        w[unsafe_offset=a.i2 + i] = w[unsafe_offset=a.i1 + _of(w, a.i0, i)]
    elif CELL > DLC_POINT and CELL <= DLC_POINT + DLO_POWER:
        _point[CELL - DLC_POINT](i, a, w)
    elif CELL > DLC_TAILS and CELL <= DLC_TAILS + DLO_POWER:
        _tails[CELL - DLC_TAILS](i, a, w)
    elif CELL > DLC_LOGS and CELL <= DLC_LOGS + DLO_POWER:
        _logs[CELL - DLC_LOGS](i, a, w)
    elif CELL > DLC_DENSITY and CELL <= DLC_DENSITY + DLO_POWER:
        _density[CELL - DLC_DENSITY](i, a, w)
    elif CELL > DLC_BACK and CELL <= DLC_BACK + DLO_POWER:
        _back[CELL - DLC_BACK](i, a, w)
    elif CELL > DLC_FORTH and CELL <= DLC_FORTH + DLO_POWER:
        _forth[CELL - DLC_FORTH](i, a, w)
    elif CELL == DLC_BETWEEN:
        # P(x < X <= y), negative where y < x: i0 F(x), i1 S(x), i2 F(y), i3 S(y), i4 the answer, i5 its complement
        var f0 = w[unsafe_offset=a.i0 + i]
        var s0 = w[unsafe_offset=a.i1 + i]
        var f1 = w[unsafe_offset=a.i2 + i]
        var s1 = w[unsafe_offset=a.i3 + i]
        var mass = _between(f0, s0, f1, s1)
        w[unsafe_offset=a.i4 + i] = dcanon(mass)
        w[unsafe_offset=a.i5 + i] = dcanon(dadd(f0, s1))
    elif CELL == DLC_LOG_BETWEEN:
        # `DLC_BETWEEN` of the tails' logarithms; NaN where y < x (the logarithm of a negative number)
        var f0 = w[unsafe_offset=a.i0 + i]
        var s0 = w[unsafe_offset=a.i1 + i]
        var f1 = w[unsafe_offset=a.i2 + i]
        var s1 = w[unsafe_offset=a.i3 + i]
        var turned = dgt(f0, f1) or dgt(s1, s0)
        w[unsafe_offset=a.i4 + i] = D64_NAN if turned else dcanon(_log_between(f0, s0, f1, s1))
        w[unsafe_offset=a.i5 + i] = dcanon(sd_logaddexp(f0, s1))
    elif CELL == DLC_TO_LOGS:
        # i0 F, i1 S: their logarithms, each from the tail that is small
        var f = w[unsafe_offset=a.i0 + i]
        var s = w[unsafe_offset=a.i1 + i]
        w[unsafe_offset=a.i0 + i] = dlog(f) if dle(f, s) else (D64_ZERO if deq(s, D64_ZERO) else sd_log1p(dneg(s)))
        w[unsafe_offset=a.i1 + i] = dlog(s) if dle(s, f) else (D64_ZERO if deq(f, D64_ZERO) else sd_log1p(dneg(f)))
    elif CELL == DLC_EXP:
        w[unsafe_offset=a.i1 + i] = dcanon(_exp_of(w[unsafe_offset=a.i0 + i]))
    elif CELL == DLC_MIX:
        _mix[False](i, a, w)
    elif CELL == DLC_LOG_MIX:
        _mix[True](i, a, w)
    elif CELL == DLC_ENDS:
        _ends(i, a, w)
    elif CELL == DLC_PAIR:
        _pair[False](i, a, w)
    elif CELL == DLC_LOG_PAIR:
        _pair[True](i, a, w)
    elif CELL == DLC_PICK:
        # i0 the lower tail, i1 the upper one, i2 the quantile by the lower tail, i3 by the upper one, i4 the answer
        var p = w[unsafe_offset=a.i0 + i]
        var q = w[unsafe_offset=a.i1 + i]
        w[unsafe_offset=a.i4 + i] = D64_NAN if disnan(p) or disnan(q) else (w[unsafe_offset=a.i2 + i] if dle(p, q) else w[unsafe_offset=a.i3 + i])
    elif CELL == DLC_SEARCH:
        # i0 plan, i1, i2 the ends of the support, i3, i4 their places among the float64 numbers
        var b = _of(w, a.i0, i)
        w[unsafe_offset=a.i3 + i] = _key(w[unsafe_offset=a.i1 + b])
        w[unsafe_offset=a.i4 + i] = _key(w[unsafe_offset=a.i2 + b])
    elif CELL == DLC_MIDDLE:
        # i0, i1 two places, i2 the number at their middle
        w[unsafe_offset=a.i2 + i] = _unkey(w[unsafe_offset=a.i0 + i] + ((w[unsafe_offset=a.i1 + i] - w[unsafe_offset=a.i0 + i]) >> 1))
    elif CELL == DLC_HALVE:
        _halve(i, a, w)
    elif CELL == DLC_AT_ENDS:
        _at_ends(i, a, w)
    elif CELL == DLC_SORT:
        _sort(i, a, w)
    elif CELL == DLC_NODE:
        _node(i, a, w)
    elif CELL == DLC_POWERS:
        # i0 plan, i1 the centres' row, i2 the numbers, i3 the answer, i4 the power
        w[unsafe_offset=a.i3 + i] = _ipow(dsub(w[unsafe_offset=a.i2 + i], w[unsafe_offset=a.i1 + _of(w, a.i0, i)]), a.i4)
    elif CELL == DLC_SURPRISE:
        # minus a log density, 0 where it is infinite (a node rounded onto an end of the support): i0, i1 the answer
        var d = w[unsafe_offset=a.i0 + i]
        w[unsafe_offset=a.i1 + i] = D64_ZERO if deq(dabs(d), D64_INF) else dneg(d)
    elif CELL == DLC_REDUCE:
        _reduce(i, a, w)
    elif CELL == DLC_ABOUT:
        _about(i, a, w)
    elif CELL == DLC_UPRIGHT:
        _upright(i, a, w)
    elif CELL == DLC_SIGNED:
        # i0 the signs, i1 the values, i2 the power of the sign
        if a.i2 % 2 == 1:
            w[unsafe_offset=a.i1 + i] = dcanon(dmul(w[unsafe_offset=a.i0 + i], w[unsafe_offset=a.i1 + i]))
    elif CELL == DLC_STANDARD:
        # a central moment of order i2 over the standard deviation to it: i0 the moments, i1 the variances
        w[unsafe_offset=a.i0 + i] = dcanon(ddiv(w[unsafe_offset=a.i0 + i], _ipow(dsqrt(w[unsafe_offset=a.i1 + i]), a.i2)))
    elif CELL == DLC_ROOT:
        w[unsafe_offset=a.i0 + i] = dcanon(dsqrt(w[unsafe_offset=a.i0 + i]))
    elif CELL == DLC_PLUS:
        # i0 the values, i1 a whole number added
        w[unsafe_offset=a.i0 + i] = dcanon(dadd(w[unsafe_offset=a.i0 + i], dfrom_int(a.i1)))
    elif CELL == DLC_LOG:
        # the logarithm, NaN of a negative number
        var v = w[unsafe_offset=a.i0 + i]
        w[unsafe_offset=a.i0 + i] = D64_NAN if disnan(v) or dlt(v, D64_ZERO) else dlog(v)
    elif CELL == DLC_MERGE:
        # one shift and scale after another: i0 the first one's row, i1 B, i2, i3 the second's shift and scale
        var loc = w[unsafe_offset=a.i0 + a.i1 + i]
        var scale = w[unsafe_offset=a.i0 + 2 * a.i1 + i]
        w[unsafe_offset=a.i0 + a.i1 + i] = dadd(w[unsafe_offset=a.i2 + i], dmul(w[unsafe_offset=a.i3 + i], loc))
        w[unsafe_offset=a.i0 + 2 * a.i1 + i] = dmul(w[unsafe_offset=a.i3 + i], scale)
    elif CELL == DLC_RISING:
        # the two ends i0, i1 the right way round
        var low = w[unsafe_offset=a.i0 + i]
        var high = w[unsafe_offset=a.i1 + i]
        if dgt(low, high):
            w[unsafe_offset=a.i0 + i] = high
            w[unsafe_offset=a.i1 + i] = low
    elif CELL == DLC_UNIFORM:
        # draw i2 + i of the stream whose seed word is at i0: i1 the lower tail, i3 the upper one
        var u = _uniform_midpoint(w[unsafe_offset=a.i0], a.i2 + i)
        w[unsafe_offset=a.i1 + i] = u
        w[unsafe_offset=a.i3 + i] = dsub(D64_ONE, u)
    elif CELL == DLC_CHOOSE:
        # a mixture's draw: component's number i2 where i0 lies from i4 up to i5 (words): i1 the draws of the component,
        # i3 the mixture's, i6 1 for the first component
        var u = w[unsafe_offset=a.i0 + i]
        if a.i6 != 0 or (dge(u, w[unsafe_offset=a.i4]) and dlt(u, w[unsafe_offset=a.i5])):
            w[unsafe_offset=a.i3 + i] = dcanon(w[unsafe_offset=a.i1 + i])
    elif CELL == DLC_HIST_TAILS:
        _hist_tails(i, a, w)
    elif CELL == DLC_POINTS_TAILS:
        _points_tails(i, a, w)
    elif CELL == DLC_HIST_DENSITY:
        _hist_density(i, a, w)
    elif CELL == DLC_POINTS_MASS:
        _points_mass(i, a, w)
    elif CELL == DLC_HIST_QUANTILE:
        _hist_quantile(i, a, w)
    elif CELL == DLC_POINTS_QUANTILE:
        _points_quantile(i, a, w)
    elif CELL == DLC_HIST_BUILD:
        _hist_build(i, a, w)
    elif CELL == DLC_POINTS_PLACE:
        _points_place(i, a, w)
    elif CELL == DLC_POINTS_SUM:
        _points_sum(i, a, w)
    elif CELL == DLC_MASS:
        # a truncation's words from the logs of the tails at its bounds: i0 its row, i1 B, i2 F and i3 S at both (the lower
        # bound's B words, then the upper one's)
        var fa = w[unsafe_offset=a.i2 + i]
        var sa = w[unsafe_offset=a.i3 + i]
        var fb = w[unsafe_offset=a.i2 + a.i1 + i]
        var sb = w[unsafe_offset=a.i3 + a.i1 + i]
        w[unsafe_offset=a.i0 + 3 * a.i1 + i] = fa
        w[unsafe_offset=a.i0 + 4 * a.i1 + i] = sa
        w[unsafe_offset=a.i0 + 5 * a.i1 + i] = fb
        w[unsafe_offset=a.i0 + 6 * a.i1 + i] = sb
        w[unsafe_offset=a.i0 + 7 * a.i1 + i] = _log_between(fa, sa, fb, sb)
    elif CELL == DLC_GRID:
        _grid(i, a, w)
    elif CELL == DLC_PEAK:
        _peak(i, a, w)
    elif CELL == DLC_HIST_MOMENT:
        _table_moment[True](i, a, w)
    elif CELL == DLC_POINTS_MOMENT:
        _table_moment[False](i, a, w)
    elif CELL == DLC_HIST_ENTROPY:
        _table_entropy[True](i, a, w)
    elif CELL == DLC_POINTS_ENTROPY:
        _table_entropy[False](i, a, w)
    elif CELL == DLC_HIST_EXPECT:
        _table_expect[True](i, a, w)
    elif CELL == DLC_POINTS_EXPECT:
        _table_expect[False](i, a, w)
    elif CELL == DLC_COUNT_UP:
        # number i // B from a parameter's first: i0 the first numbers, i1 B, i2 the answer
        var t = i // a.i1
        w[unsafe_offset=a.i2 + i] = dadd(w[unsafe_offset=a.i0 + i - t * a.i1], dfrom_int(t))
    elif CELL == DLC_BLOCKS:
        _blocks(i, a, w)
    elif CELL == DLC_FOLD:
        _fold(i, a, w)
    elif CELL == DLC_ATOM:
        # a discrete law's density: infinite where there is mass (i0 the log mass, i1 the answer, i2 1 for the logarithm)
        var d = w[unsafe_offset=a.i0 + i]
        var none = D64_NEG_INF if a.i2 != 0 else D64_ZERO
        w[unsafe_offset=a.i1 + i] = D64_NAN if disnan(d) else (none if deq(d, D64_NEG_INF) else D64_INF)
    elif CELL == DLC_NEXT_END:
        # the ends of |x| from those of x: i0, i1
        var low = w[unsafe_offset=a.i0 + i]
        var high = w[unsafe_offset=a.i1 + i]
        var astride = dlt(low, D64_ZERO) and dgt(high, D64_ZERO)
        var first = dabs(low)
        var second = dabs(high)
        if not disnan(low) and not disnan(high):
            w[unsafe_offset=a.i0 + i] = D64_ZERO if astride else dmin(first, second)
            w[unsafe_offset=a.i1 + i] = dmax(first, second)
    elif CELL == DLC_BINOM_MODE:
        # floor((n + 1) p), n where p is 1: i0 the row of n (p the next one), i1 B, i2 the answer
        var n = w[unsafe_offset=a.i0 + i]
        var p = w[unsafe_offset=a.i0 + a.i1 + i]
        w[unsafe_offset=a.i2 + i] = n if deq(p, D64_ONE) else dcanon(dfloor(dmul(dadd(n, D64_ONE), p)))
    elif CELL == DLC_AT_SCALE:
        # the number whose standardized place is half of i4: i0 a shift, i1 a scale, i2 a row that is NaN outside the domain,
        # i3 the answer
        var z = dmul(D64_HALF, dfrom_int(a.i4))
        w[unsafe_offset=a.i3 + i] = D64_NAN if disnan(w[unsafe_offset=a.i2 + i]) else dcanon(dadd(w[unsafe_offset=a.i0 + i], dmul(w[unsafe_offset=a.i1 + i], z)))
    elif CELL == DLC_INSIDE:
        # i0 a row, NaN where i1 is: i2 the answer
        w[unsafe_offset=a.i2 + i] = D64_NAN if disnan(w[unsafe_offset=a.i1 + i]) else w[unsafe_offset=a.i0 + i]
    elif CELL == DLC_NO_MASS:
        # a continuous law's mass at a point: i0 its log density (NaN where it has none), i1 the answer, i2 1 for the logarithm
        w[unsafe_offset=a.i1 + i] = D64_NAN if disnan(w[unsafe_offset=a.i0 + i]) else (D64_NEG_INF if a.i2 != 0 else D64_ZERO)
    elif CELL == DLC_ROW:
        _row(i, a, w)
    elif CELL == DLC_BREAKS:
        _breaks(i, a, w)
    elif CELL == DLC_SIDES:
        # i0 the lower tail, i1 the upper one: i2 the lower one where it is the smaller, i3 the upper one where that is, else NaN
        # (a base's quantile of NaN is NaN at once, so an element costs one inversion and not two)
        var p = w[unsafe_offset=a.i0 + i]
        var q = w[unsafe_offset=a.i1 + i]
        var known = not disnan(p) and not disnan(q)
        var lower = dle(p, q)
        w[unsafe_offset=a.i2 + i] = p if known and lower else D64_NAN
        w[unsafe_offset=a.i3 + i] = q if known and not lower else D64_NAN
    else:
        _corner[CELL - DLC_CORNER](i, a, w)
