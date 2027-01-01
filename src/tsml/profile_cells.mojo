# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF THE MATRIX PROFILE: for every window of m times of a series, how far its nearest other window is, each window less its
mean and over its deviation. With the correlation r of two windows that distance is sqrt(2 m (1 - r)), and r is made of their inner
product q, their means and v = 1 / (the root of the window's squared deviations):

    r(i, j) = (q(i, j) - m mean_i mean_j) v_i v_j,    q(i + 1, j + 1) = q(i, j) - x_i y_j + x_(i + m) y_(j + m),

the recurrence of STOMP (Zhu et al. 2016) down a diagonal of the distance matrix.

PARALLEL: a diagonal is cut in tiles of MP_ROWS rows. A thread makes the first product of its tile whole and the others by the
recurrence, so no rounding runs further than a tile. 1 - r, rounded to float32, is a word that orders as its own bits do; every window's
least is an atomic least over the threads, whose result does not depend on their order; a second pass over the same tiles takes, of the
places that have it, the least. A window that is constant has no deviation: it is at 0 from another constant one and at sqrt(m) from any
other.

WINDOWS AS THEY ARE: their distance is the root of the sum of |x - y|^p, and the sum follows along the diagonal by the same two terms, the
one that leaves and the one that enters.

Binary64 words, the same operations in the same order on the host and on every GPU. No launch, no allocation, no state."""
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_f32, dfrom_int, dgt, dle, dlt,
    dmax, dmin, dmul, dpow, dsqrt, dsub, dto_f32,
)
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from std.memory import bitcast
from tsml.words import (
    MP_ROWS, PQ_A, PQ_B, PQ_IA, PQ_IB, PQ_LEFT, PQ_LEFT_AT, PQ_M, PQ_MA, PQ_MB, PQ_NA, PQ_NB, PQ_POWER, PQ_RIGHT, PQ_RIGHT_AT, PQ_ZONE, SH_RUN,
    TK_MP_BEST, TK_MP_BLANK, TK_MP_DISTANCE, TK_MP_END, TK_MP_LIMIT, TK_MP_PICK, TK_MP_STATS, TK_MP_TAKE, TK_MP_WHERE,
)

#: the bits of an infinite float32: no neighbour; and a place that is none
comptime NO_NEIGHBOUR = 0x7F800000
comptime NO_PLACE = 2147483647
#: two windows whose 1 - r is below this are equal: the rounding of the products, not a distance (1e-14)
comptime _EQUAL = UInt64(0x3D06849B86A12B9B)


@always_inline
def _apart(product: D64, m: D64, mean_x: D64, over_x: D64, mean_y: D64, over_y: D64) -> D64:
    """1 - r of two windows (module note), 0 for equal ones."""
    if deq(over_x, D64_ZERO) or deq(over_y, D64_ZERO):
        return D64_ZERO if deq(over_x, over_y) else D64_HALF
    var r = dmul(dmul(dsub(product, dmul(m, dmul(mean_x, mean_y))), over_x), over_y)
    var apart = dsub(D64_ONE, r)
    return D64_ZERO if dlt(apart, _EQUAL) else apart


@always_inline
def _product(u: StepUInt64s, x: Int, y: Int, m: Int) -> D64:
    var acc = D64_ZERO
    for k in range(m):  # the window's times
        acc = dadd(acc, dmul(u.load(x + k), u.load(y + k)))
    return acc


@always_inline
def raw_of(bits: Int) -> Int:
    """The windows as they are: 1 by their squares, 2 by any power, from a step's bits 2 and 4; 0 less their means and over their
    deviations."""
    return 1 if (bits & 2) != 0 else (2 if (bits & 4) != 0 else 0)


@always_inline
def power_of[RAW: Int](a: D64, b: D64, p: D64) -> D64:
    """|a - b|^p."""
    var gap = dsub(a, b)
    comptime if RAW == 1:
        return dmul(gap, gap)
    else:
        return D64_ZERO if deq(gap, D64_ZERO) else dpow(dabs(gap), p)


@always_inline
def powers[RAW: Int](u: StepUInt64s, x: Int, y: Int, m: Int, p: D64) -> D64:
    """The sum of |x - y|^p over two windows."""
    var acc = D64_ZERO
    for k in range(m):  # the window's times
        acc = dadd(acc, power_of[RAW](u.load(x + k), u.load(y + k), p))
    return acc


@always_inline
def rooted[RAW: Int](sum: D64, over_p: D64) -> D64:
    """The distance of that sum."""
    comptime if RAW == 1:
        return dsqrt(sum)
    else:
        return D64_ZERO if deq(sum, D64_ZERO) else dpow(sum, over_p)


@always_inline
def _tile[WHERE: Bool, SELF: Bool, RAW: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """Tile a1 + t of the distance matrix: diagonal a2 + (tile % a3), rows from (tile // a3) MP_ROWS on. The description at a0. What is
    kept of two windows orders as their distance does: 1 - r, the sum of squares, or (RAW 2) the distance itself, whose powers may lie past
    float32's range."""
    var s = q.a0
    var item = q.a1 + t
    var block = item // q.a3
    var e = q.a2 + item - block * q.a3
    var na = Int(i.load(s + PQ_NA))
    var nb = Int(i.load(s + PQ_NB))
    var first = max(block * MP_ROWS, -e)
    var end = min(min((block + 1) * MP_ROWS, na), nb - e)
    if first >= end:
        return
    var m = Int(i.load(s + PQ_M))
    var times = dfrom_int(m)
    var x = Int(i.load(s + PQ_A))
    var y = Int(i.load(s + PQ_B)) + e
    var mean_x = Int(i.load(s + PQ_MA))
    var over_x = Int(i.load(s + PQ_IA))
    var mean_y = Int(i.load(s + PQ_MB)) + e
    var over_y = Int(i.load(s + PQ_IB)) + e
    var right = Int(i.load(s + PQ_RIGHT))
    var left = Int(i.load(s + PQ_LEFT)) + e
    var right_at = Int(i.load(s + PQ_RIGHT_AT))
    var left_at = Int(i.load(s + PQ_LEFT_AT)) + e
    var p = D64_TWO
    var over_p = D64_HALF
    comptime if RAW == 2:
        p = u.load(Int(i.load(s + PQ_POWER)))
        over_p = u.load(Int(i.load(s + PQ_POWER)) + 1)
    var product: D64  # (of windows as they are: the sum of the powers, which follows by the same two terms)
    comptime if RAW == 0:
        product = _product(u, x + first, y + first, m)
    else:
        product = powers[RAW](u, x + first, y + first, m, p)
    var most = product
    for r in range(first, end):  # the tile's rows
        var apart: D64
        comptime if RAW == 0:
            if r > first:
                product = dadd(dsub(product, dmul(u.load(x + r - 1), u.load(y + r - 1))), dmul(u.load(x + r + m - 1), u.load(y + r + m - 1)))
            apart = _apart(product, times, u.load(mean_x + r), u.load(over_x + r), u.load(mean_y + r), u.load(over_y + r))
        else:
            if r > first:
                product = dadd(dsub(product, power_of[RAW](u.load(x + r - 1), u.load(y + r - 1), p)),
                               power_of[RAW](u.load(x + r + m - 1), u.load(y + r + m - 1), p))
                most = dmax(most, product)
            # (below the rounding of the greatest sum of the tile two windows are equal)
            apart = D64_ZERO if dle(product, dmul(most, _EQUAL)) else product
            comptime if RAW == 2:
                apart = rooted[RAW](apart, over_p)
        var bits = bitcast[DType.int32](dto_f32(apart))
        comptime if WHERE:
            if bits == i.load(right + r):
                i.lower_to(right_at + r, Int32(r + e))
            comptime if SELF:
                if bits == i.load(left + r):
                    i.lower_to(left_at + r, Int32(r))
        else:
            i.lower_to(right + r, bits)
            comptime if SELF:
                i.lower_to(left + r, bits)


@always_inline
def _distance(apart: D64, m: Int) -> D64:
    return dsqrt(dmul(dmul(D64_TWO, dfrom_int(m)), apart))


@always_inline
def profile_step[KIND: Int, BITS: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """Item t of a step (tsml/words.mojo); each says its numbers."""
    comptime if KIND == TK_MP_STATS:  # window t, a1 times, of the series at a0: its mean to a2, its v to a3
        var sum = D64_ZERO
        for k in range(q.a1):  # the window's times
            sum = dadd(sum, u.load(q.a0 + t + k))
        var mean = ddiv(sum, dfrom_int(q.a1))
        var squares = D64_ZERO
        for k in range(q.a1):  # the window's times
            var gap = dsub(u.load(q.a0 + t + k), mean)
            squares = dadd(squares, dmul(gap, gap))
        u.store(q.a2 + t, mean)
        u.store(q.a3 + t, ddiv(D64_ONE, dsqrt(squares)) if dgt(squares, D64_ZERO) else D64_ZERO)
    elif KIND == TK_MP_BEST:
        _tile[False, (BITS & 1) != 0, raw_of(BITS)](t, q, i, u)
    elif KIND == TK_MP_WHERE:
        _tile[True, (BITS & 1) != 0, raw_of(BITS)](t, q, i, u)
    elif KIND == TK_MP_END:  # window t: its distance to a1, its neighbour's place to int a2, those before and after it to a3 and a4;
        # the description at a0
        var right = i.load(Int(i.load(q.a0 + PQ_RIGHT)) + t)
        var left = i.load(Int(i.load(q.a0 + PQ_LEFT)) + t)
        var right_at = i.load(Int(i.load(q.a0 + PQ_RIGHT_AT)) + t)
        var left_at = i.load(Int(i.load(q.a0 + PQ_LEFT_AT)) + t)
        if right_at == Int32(NO_PLACE):
            right_at = Int32(-1)
        if left_at == Int32(NO_PLACE):
            left_at = Int32(-1)
        var before = left_at >= Int32(0) and left <= right
        var least = left if before else right
        var kept = dfrom_f32(bitcast[DType.float32](least))
        comptime if raw_of(BITS) == 0:
            kept = _distance(kept, Int(i.load(q.a0 + PQ_M)))
        elif raw_of(BITS) == 1:
            kept = dsqrt(kept)
        u.store(q.a1 + t, kept)
        i.store(q.a2 + t, left_at if before else right_at)
        i.store(q.a3 + t, left_at)
        i.store(q.a4 + t, right_at)
    elif KIND == TK_MP_DISTANCE:  # the window at a0, a1 times, and window t of the series at a2, whose means are at a3 and v at a4; the
        # first's mean and v at a5; to a6. Bits 2 and 4: of the windows as they are, the power and its inverse at a5
        comptime if raw_of(BITS) != 0:
            comptime RAW = raw_of(BITS)
            u.store(q.a6 + t, rooted[RAW](powers[RAW](u, q.a0, q.a2 + t, q.a1, u.load(q.a5)), u.load(q.a5 + 1)))
            return
        var apart = _apart(_product(u, q.a0, q.a2 + t, q.a1), dfrom_int(q.a1), u.load(q.a5), u.load(q.a5 + 1), u.load(q.a3 + t),
                           u.load(q.a4 + t))
        u.store(q.a6 + t, _distance(apart, q.a1))
    elif KIND == TK_MP_PICK:  # run t of the a1 numbers at a0: its least finite one (bit 1: greatest) to a2, its place to int a3
        var best = D64_NEG_INF if BITS == 1 else D64_INF
        var which = -1
        for k in range(t * SH_RUN, min((t + 1) * SH_RUN, q.a1)):  # the run's numbers
            var x = u.load(q.a0 + k)
            if (x & D64_INF) != D64_INF and (dgt(x, best) if BITS == 1 else dlt(x, best)):
                best = x
                which = k
        u.store(q.a2 + t, best)
        i.store(q.a3 + t, Int32(which))
    elif KIND == TK_MP_TAKE:  # the best of a1 runs (numbers at a0, places at a2), where it is at most the word at a3 (bit 1: the greatest,
        # no limit): to word a4 and int a5; none: an infinity and -1. Bits 2: number t at a0 is none where int a2 + t is no place
        comptime if BITS == 2:
            if i.load(q.a2 + t) < Int32(0):
                u.store(q.a0 + t, D64_NAN)
            return
        var best = D64_NEG_INF if BITS == 1 else D64_INF
        var which = Int32(-1)
        for k in range(q.a1):  # the runs
            var x = u.load(q.a0 + k)
            if i.load(q.a2 + k) >= Int32(0) and (dgt(x, best) if BITS == 1 else dlt(x, best)):
                best = x
                which = i.load(q.a2 + k)
        comptime if BITS == 0:
            if not dle(best, u.load(q.a3)):
                best = D64_INF
                which = Int32(-1)
        u.store(q.a4, best)
        i.store(q.a5, which)
    elif KIND == TK_MP_BLANK:  # number t at a0 is out where it is within a1 of the place int a2 names
        var at = Int(i.load(q.a2))
        if at >= 0 and t >= at - q.a1 and t <= at + q.a1:
            u.store(q.a0 + t, D64_INF)
    else:
        comptime assert KIND == TK_MP_LIMIT  # of the a1 numbers at a0 that are finite, the greater of mean - 2 deviations and the least:
        # bits 0 a run's count, sum and least to a2 + 3 t; 1 their mean and least, and the count, to a3; 2 a run's squares to a2 + t; 3
        # the limit and the word at a4, to a3
        comptime if BITS == 0 or BITS == 2:
            var count = 0
            var sum = D64_ZERO
            var least = D64_INF
            for k in range(t * SH_RUN, min((t + 1) * SH_RUN, q.a1)):  # the run's numbers
                var x = u.load(q.a0 + k)
                if (x & D64_INF) == D64_INF:
                    continue
                comptime if BITS == 2:
                    var gap = dsub(x, u.load(q.a3))
                    sum = dadd(sum, dmul(gap, gap))
                else:
                    count += 1
                    sum = dadd(sum, x)
                    least = dmin(least, x)
            comptime if BITS == 2:
                u.store(q.a2 + t, sum)
            else:
                u.store(q.a2 + 3 * t, dfrom_int(count))
                u.store(q.a2 + 3 * t + 1, sum)
                u.store(q.a2 + 3 * t + 2, least)
        else:
            var runs = (q.a1 + SH_RUN - 1) // SH_RUN
            var count = D64_ZERO
            var sum = D64_ZERO
            var least = D64_INF
            for k in range(runs):  # the runs
                comptime if BITS == 3:
                    sum = dadd(sum, u.load(q.a2 + k))
                else:
                    count = dadd(count, u.load(q.a2 + 3 * k))
                    sum = dadd(sum, u.load(q.a2 + 3 * k + 1))
                    least = dmin(least, u.load(q.a2 + 3 * k + 2))
            comptime if BITS == 3:
                if dgt(u.load(q.a3 + 2), D64_ZERO):
                    var deviation = dsqrt(ddiv(sum, u.load(q.a3 + 2)))
                    u.store(q.a3, dadd(dmax(dsub(u.load(q.a3), dmul(D64_TWO, deviation)), u.load(q.a3 + 1)), u.load(q.a4)))
                else:
                    u.store(q.a3, D64_NEG_INF)
            else:
                u.store(q.a3, ddiv(sum, count) if dgt(count, D64_ZERO) else D64_ZERO)
                u.store(q.a3 + 1, least)
                u.store(q.a3 + 2, count)
