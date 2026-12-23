# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE MEASURES OF A SAMPLE'S SPREAD (lane w765b, 2026-12-23): scipy.stats.qmc `scale`, `discrepancy`,
`update_discrepancy` and `geometric_discrepancy`, in the prep lane's program model (x_prep/common.mojo).
x_prep/stats_space_entry.mojo stages them. Their op words are further rows of the summary statistics' kind of the stage table
(x_prep/stats_summary.mojo, x_prep/stage_split.mojo): no kind is added.

THE PAIRS. Every discrepancy is a sum over all pairs of points of a product over the coordinates, the same for (i, k) and
(k, i). Row i takes the pairs (i, i + h), h up to n / 2 round the end of the sample, so that each pair is met once, every row
does the same work, and the rows are independent; the rows' sums are added by a tree of a shape only n decides.
THE SPANNING TREE is Prim's: a step relaxes every point outside the tree against the point last added, SJ_BLOCK points a
unit, each naming its nearest, and one unit takes the nearest of those (a tie: the lower point). A distance of 0 is no edge.
THE TRANSPORT (scipy.stats.wasserstein_distance_nd, staged by x_prep/stats_shares_entry.mojo beside the distance of one
dimension) is the linear program of the mass moved between every two points; a unit an entry of its cost, one unit its
solution, whose pivots each wait for the last.

Every product is pinned (`dmul`), a NaN answer is the one quiet NaN word. No state, no allocation, no launch.
"""
from x_prep.common import FP, IP, p, raw, st, ldi, sti
from x_prep.stats_matrices import SZ_BASE, SZ_N
from x_prep.stats_measures import _dk, _get_d, _put_d
from x_prep.stats_summary import _ipow
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, dadd, dsub, dmul, ddiv, dsqrt, disnan, dlt, dgt, deq, dneg,
    dabs, dfrom_int, dfrom_f32, dmin, dmax,
)
from optimize.dual_simplex_body import opt_dual_simplex_iscratch, opt_dual_simplex_problem, opt_dual_simplex_scratch
from optimize.words import LI_FUN, LI_LEN, LI_STATUS, LP_SUCCESS, SF_LEN, SF_PRIMAL, SF_TOL
from optimize.words import SW_BATCH as LP_BATCH, SW_LEN as LP_PLAN, SW_MAX_ITER as LP_MAX_ITER, SW_MEQ as LP_MEQ, SW_N as LP_N

comptime SJ_BASE = SZ_BASE + SZ_N
comptime SJ_SCALE = SJ_BASE + 0
comptime SJ_INSIDE = SJ_BASE + 1
#: a row a method: SJ_ROW + SJD_*
comptime SJ_ROW = SJ_BASE + 2
comptime SJD_CENTERED = 0
comptime SJD_WRAP = 1
comptime SJD_MIXTURE = 2
comptime SJD_STAR = 3
comptime SJD_N = 4
comptime SJ_FOLD = SJ_ROW + SJD_N
comptime SJ_DISCREPANCY = SJ_FOLD + 1
comptime SJ_UPDATE_ROW = SJ_FOLD + 2
comptime SJ_UPDATE = SJ_FOLD + 3
comptime SJ_NEAREST = SJ_FOLD + 4
comptime SJ_LEAST = SJ_FOLD + 5
comptime SJ_RELAX = SJ_FOLD + 6
comptime SJ_TAKE = SJ_FOLD + 7
comptime SJ_SPECIAL = SJ_FOLD + 8
comptime SJ_TRANSPORT_COST = SJ_FOLD + 9
comptime SJ_TRANSPORT_SHARES = SJ_FOLD + 10
comptime SJ_TRANSPORT = SJ_FOLD + 11
comptime SJ_N = 2 + SJD_N + 12

#: THE METRICS of the geometric discrepancy
comptime SJM_EUCLIDEAN = 0
comptime SJM_SQEUCLIDEAN = 1
comptime SJM_CITYBLOCK = 2
comptime SJM_CHEBYSHEV = 3

#: rows of one unit of a fold, and points of one unit of a tree step
comptime SJ_BLOCK = 256


@always_inline
def _over(a: Int, b: Int) -> D64:
    """The constant a / b."""
    return ddiv(dfrom_int(a), dfrom_int(b))


def sj_scale_unit(t: Int, f: FP, q: IP):
    """q = [X, d, LOWER, LOWERS, UPPER, UPPERS, REVERSE, OUT, FLAG]; t = i d + j. The coordinate brought from [0, 1] to
    [lower, upper] (LOWERS, UPPERS 1: one bound for all), or (REVERSE) back; FLAG 1 for one outside the interval it comes
    from."""
    var j = t % p(q, 1)
    var x = _get_d(f, p(q, 0) + 2 * t)
    var a = _get_d(f, p(q, 2) + (2 * j if p(q, 3) > 1 else 0))
    var b = _get_d(f, p(q, 4) + (2 * j if p(q, 5) > 1 else 0))
    var bad: Bool
    var r: D64
    if p(q, 6) != 0:
        bad = disnan(x) or dlt(x, a) or dgt(x, b)
        r = ddiv(dsub(x, a), dsub(b, a))
    else:
        bad = dlt(x, D64_ZERO) or dgt(x, D64_ONE)
        r = dadd(dmul(x, dsub(b, a)), a)
    _put_d(f, p(q, 7) + 2 * t, r)
    st(f, p(q, 8) + t, Float32(1) if bad else Float32(0))


def sj_inside_unit(t: Int, f: FP, q: IP):
    """q = [X, FLAG]; t = coordinate: 1 for one outside [0, 1]."""
    var x = _get_d(f, p(q, 0) + 2 * t)
    st(f, p(q, 1) + t, Float32(1) if dlt(x, D64_ZERO) or dgt(x, D64_ONE) else Float32(0))


# ---------------------------------------------------------------- the discrepancies


@always_inline
def _single[METHOD: Int](x: D64) -> D64:
    """A point's own factor for one coordinate."""
    var z = dsub(x, D64_HALF)
    comptime if METHOD == SJD_CENTERED:
        return dadd(D64_ONE, dmul(D64_HALF, dsub(dabs(z), dmul(z, z))))
    elif METHOD == SJD_MIXTURE:
        return dsub(_over(5, 3), dmul(_over(1, 4), dadd(dabs(z), dmul(z, z))))
    elif METHOD == SJD_STAR:
        return dsub(D64_ONE, dmul(x, x))
    else:
        return D64_ONE


@always_inline
def _pair[METHOD: Int](x: D64, y: D64) -> D64:
    """A pair's factor for one coordinate."""
    var gap = dabs(dsub(x, y))
    var zx = dabs(dsub(x, D64_HALF))
    var zy = dabs(dsub(y, D64_HALF))
    comptime if METHOD == SJD_CENTERED:
        return dadd(D64_ONE, dmul(D64_HALF, dsub(dadd(zx, zy), gap)))
    elif METHOD == SJD_WRAP:
        return dsub(_over(3, 2), dmul(gap, dsub(D64_ONE, gap)))
    elif METHOD == SJD_MIXTURE:
        var r = dsub(_over(15, 8), dmul(_over(1, 4), dadd(zx, zy)))
        return dadd(dsub(r, dmul(_over(3, 4), gap)), dmul(D64_HALF, dmul(gap, gap)))
    else:
        return dsub(D64_ONE, dmax(x, y))


@always_inline
def _row[METHOD: Int](t: Int, f: FP, q: IP):
    """q = [X, n, d, OUT]; t = row i. The two sums of the row, binary64: of its own product, and of the products of the pairs
    (i, i + h), each pair standing for its two orders, with the pair (i, i)."""
    var n = p(q, 1)
    var d = p(q, 2)
    var x = p(q, 0) + 2 * t * d
    var own = D64_ONE
    var same = D64_ONE
    for j in range(d):  # the coordinates
        var v = _get_d(f, x + 2 * j)
        own = dmul(own, _single[METHOD](v))
        same = dmul(same, _pair[METHOD](v, v))
    var half = D64_ZERO
    var last = D64_ZERO
    for h in range(1, n // 2 + 1):  # the points up to half way round
        var k = t + h
        if k >= n:
            k -= n
        var y = p(q, 0) + 2 * k * d
        var v = D64_ONE
        for j in range(d):  # the coordinates
            v = dmul(v, _pair[METHOD](_get_d(f, x + 2 * j), _get_d(f, y + 2 * j)))
        if 2 * h == n:  # (met from both its ends)
            last = v
        else:
            half = dadd(half, v)
    _put_d(f, p(q, 3) + 4 * t, own)
    _put_d(f, p(q, 3) + 4 * t + 2, dadd(dadd(same, dmul(D64_TWO, half)), last))


def sj_fold_unit(t: Int, f: FP, q: IP):
    """q = [SRC, n, PARTS, OUT]; t = group. The sums of SJ_BLOCK records of PARTS binary64 words."""
    var n = p(q, 1)
    var parts = p(q, 2)
    for w in range(parts):  # small-loop(the parts)
        var s = D64_ZERO
        for i in range(t * SJ_BLOCK, min((t + 1) * SJ_BLOCK, n)):  # one group's records
            s = dadd(s, _get_d(f, p(q, 0) + 2 * (i * parts + w)))
        _put_d(f, p(q, 3) + 2 * (t * parts + w), s)


def sj_discrepancy_unit(t: Int, f: FP, q: IP):
    """q = [SUMS, n, d, METHOD, ITERATIVE, OUT]; t = 0. The discrepancy from its two sums, over n points or (ITERATIVE) as if
    there were one more; the star one is rooted."""
    var n = dfrom_int(p(q, 1) + (1 if p(q, 4) != 0 else 0))
    var d = p(q, 2)
    var one = _get_d(f, p(q, 0))
    var two = ddiv(_get_d(f, p(q, 0) + 2), dmul(n, n))
    var r: D64
    if p(q, 3) == SJD_WRAP:
        r = dsub(two, _ipow(_over(4, 3), d))
    elif p(q, 3) == SJD_STAR:
        r = dsub(_ipow(_over(1, 3), d), ddiv(dmul(dmul(D64_TWO, _ipow(D64_HALF, d)), one), n))
        r = dsqrt(dadd(r, two))
    else:
        var whole = _over(13, 12) if p(q, 3) == SJD_CENTERED else _over(19, 12)
        r = dadd(dsub(_ipow(whole, d), ddiv(dmul(D64_TWO, one), n)), two)
    _put_d(f, p(q, 5), r)


def sj_update_row_unit(t: Int, f: FP, q: IP):
    """q = [X, d, NEW, OUT]; t = row. The centered product of the row's point and the new one."""
    var d = p(q, 1)
    var v = D64_ONE
    for j in range(d):  # the coordinates
        v = dmul(v, _pair[SJD_CENTERED](_get_d(f, p(q, 0) + 2 * (t * d + j)), _get_d(f, p(q, 2) + 2 * j)))
    _put_d(f, p(q, 3) + 2 * t, v)


def sj_update_unit(t: Int, f: FP, q: IP):
    """q = [SUM, n, d, NEW, BEFORE, OUT]; t = 0. The centered discrepancy of the n points and the new one, from the one
    computed for n + 1 (`sj_discrepancy_unit` ITERATIVE)."""
    var n = dfrom_int(p(q, 1) + 1)
    var own = D64_ONE
    var same = D64_ONE
    for j in range(p(q, 2)):  # the coordinates
        var v = _get_d(f, p(q, 3) + 2 * j)
        own = dmul(own, _single[SJD_CENTERED](v))
        same = dmul(same, _pair[SJD_CENTERED](v, v))
    var r = dsub(_get_d(f, p(q, 4)), ddiv(dmul(D64_TWO, own), n))
    r = dadd(r, ddiv(dmul(D64_TWO, _get_d(f, p(q, 0))), dmul(n, n)))
    _put_d(f, p(q, 5), dadd(r, ddiv(same, dmul(n, n))))


# ---------------------------------------------------------------- the distances


@always_inline
def _distance(f: FP, x: Int, y: Int, d: Int, metric: Int) -> D64:
    var s = D64_ZERO
    for j in range(d):  # the coordinates
        var gap = dabs(dsub(_get_d(f, x + 2 * j), _get_d(f, y + 2 * j)))
        if metric == SJM_CITYBLOCK:
            s = dadd(s, gap)
        elif metric == SJM_CHEBYSHEV:
            s = gap if disnan(gap) else dmax(s, gap)
        else:
            s = dadd(s, dmul(gap, gap))
    return dsqrt(s) if metric == SJM_EUCLIDEAN else s


def sj_nearest_unit(t: Int, f: FP, q: IP):
    """q = [X, n, d, METRIC, OUT, FLAG]; t = row. The least distance above 0 of the row's pairs (i, i + h) (infinite: none; NaN
    where one is); FLAG 1 where a distance is 0."""
    var n = p(q, 1)
    var d = p(q, 2)
    var least = D64_INF
    var twins = False
    for h in range(1, n // 2 + 1):  # the points up to half way round
        var k = t + h
        if k >= n:
            k -= n
        var v = _distance(f, p(q, 0) + 2 * t * d, p(q, 0) + 2 * k * d, d, p(q, 3))
        if deq(v, D64_ZERO):
            twins = True
        elif disnan(v):
            least = D64_NAN
        else:
            least = dmin(least, v)  # (a NaN stays)
    _put_d(f, p(q, 4) + 2 * t, least)
    st(f, p(q, 5) + t, Float32(1) if twins else Float32(0))


def sj_least_unit(t: Int, f: FP, q: IP):
    """q = [SRC, n, OUT]; t = group. The least of SJ_BLOCK values, NaN where one is."""
    var least = D64_INF
    for i in range(t * SJ_BLOCK, min((t + 1) * SJ_BLOCK, p(q, 1))):  # one group's values
        var v = _get_d(f, p(q, 0) + 2 * i)
        least = v if disnan(v) else dmin(least, v)
    _put_d(f, p(q, 2) + 2 * t, least)


def sj_relax_unit(t: Int, f: FP, q: IP):
    """q = [X, n, d, METRIC, STEP, LAST, KEYS, BEST]; t = block. Every point of the block outside the tree held to its distance
    from the point LAST added (step 0: the tree is point 0 alone); BEST the block's nearest, (distance, point). A key of -1
    marks a point of the tree."""
    var d = p(q, 2)
    var first = p(q, 4) == 0
    var last = 0 if first else ldi(f, p(q, 5))
    var least = D64_INF
    var which = -1
    for i in range(t * SJ_BLOCK, min((t + 1) * SJ_BLOCK, p(q, 1))):  # one block's points
        var at = p(q, 6) + 2 * i
        var key = D64_INF if first else _get_d(f, at)
        if i == last:
            key = dneg(D64_ONE)
        elif not dlt(key, D64_ZERO):
            var v = _distance(f, p(q, 0) + 2 * i * d, p(q, 0) + 2 * last * d, d, p(q, 3))
            if dgt(v, D64_ZERO) and dlt(v, key):
                key = v
            if dlt(key, least):
                least = key
                which = i
        _put_d(f, at, key)
    _put_d(f, p(q, 7) + 4 * t, least)
    sti(f, p(q, 7) + 4 * t + 2, which)


def sj_take_unit(t: Int, f: FP, q: IP):
    """q = [BEST, BLOCKS, STEP, LAST, SUM]; t = 0. The nearest point of all blocks joins the tree, its edge the sum; NaN where
    no point is left within reach (points that coincide, or a NaN)."""
    var least = D64_INF
    var which = -1
    for b in range(p(q, 1)):  # the blocks
        var v = _get_d(f, p(q, 0) + 4 * b)
        if dlt(v, least):
            least = v
            which = ldi(f, p(q, 0) + 4 * b + 2)
    var s = D64_ZERO if p(q, 2) == 0 else _get_d(f, p(q, 4))
    _put_d(f, p(q, 4), dadd(s, least) if which >= 0 else D64_NAN)
    sti(f, p(q, 3), max(which, 0))


# ---------------------------------------------------------------- wasserstein_distance_nd


def sj_special_unit(t: Int, f: FP, q: IP):
    """q = [X, n, OUT]; t = value: 1 for an infinite one at OUT, for a NaN one at OUT + n."""
    var x = dfrom_f32(raw(f, p(q, 0) + t))
    st(f, p(q, 2) + t, Float32(1) if deq(dabs(x), D64_INF) else Float32(0))
    st(f, p(q, 2) + p(q, 1) + t, Float32(1) if disnan(x) else Float32(0))


@always_inline
def _transport_base(q: IP, k: Int) -> Int:
    """The program's word where the transport problem's binary64 words begin: the region's first even one (they are read
    through 8-byte pointers)."""
    return p(q, k) + (p(q, k) & 1)


@always_inline
def sj_transport_words(m: Int, n: Int) -> Int:
    """The words of the region of an m x n transport problem: its costs, rows, right side, bounds, point, dual and info rows,
    tolerances and workspace (binary64), then its plan and its integer workspace, and one to begin at an even place."""
    var size = m * n
    var rows = m + n - 1
    var words = 4 * size + size * rows + rows + 2 * rows + 4 * size + LI_LEN + SF_LEN + opt_dual_simplex_scratch(size, 0, rows)
    return 2 * words + LP_PLAN + opt_dual_simplex_iscratch(size, 0, rows) + 1


def sj_transport_cost_unit(t: Int, f: FP, q: IP):
    """q = [REGION, U, V, m, n, d]; t = i n + j, the mass moved from point i of U to point j of V: its cost, their distance;
    its place in the rows, row i and row m + j (the last column's row, which the others imply, is left out); its bounds, 0
    and none."""
    var m = p(q, 3)
    var n = p(q, 4)
    var i = t // n
    var j = t - i * n
    var size = m * n
    var rows = m + n - 1
    var s = D64_ZERO
    for k in range(p(q, 5)):  # the coordinates
        var gap = dsub(dfrom_f32(raw(f, p(q, 1) + i * p(q, 5) + k)), dfrom_f32(raw(f, p(q, 2) + j * p(q, 5) + k)))
        s = dadd(s, dmul(gap, gap))
    var base = _transport_base(q, 0)
    _put_d(f, base + 2 * t, dsqrt(s))
    for r in range(rows):  # the rows
        _put_d(f, base + 2 * (size + r * size + t), D64_ONE if r == i or r == m + j else D64_ZERO)
    var bounds = size + size * rows + rows
    _put_d(f, base + 2 * (bounds + t), D64_ZERO)
    _put_d(f, base + 2 * (bounds + size + t), D64_INF)


def sj_transport_shares_unit(t: Int, f: FP, q: IP):
    """q = [REGION, UW, VW, GIVEN, m, n, STATE]; t = 0. The rows' right side: each point's share of its distribution's weight
    (GIVEN 1: U's weights are given, 2: V's; else equal). STATE, two float32 words: a negative weight; a total that is not
    positive and finite."""
    var m = p(q, 4)
    var n = p(q, 5)
    var at = _transport_base(q, 0) + 2 * (m * n + m * n * (m + n - 1))
    var negative = False
    var none = False
    for side in range(2):  # small-loop(the two distributions)
        var count = m if side == 0 else n
        var given = (p(q, 3) >> side) & 1 != 0
        var total = dfrom_int(count)
        if given:
            total = D64_ZERO
            for i in range(count):  # the points
                var w = dfrom_f32(raw(f, p(q, 1 + side) + i))
                negative = negative or dlt(w, D64_ZERO)
                total = dadd(total, w)
            none = none or not (dgt(total, D64_ZERO) and dlt(total, D64_INF))
        for i in range(count if side == 0 else count - 1):  # the points
            var w = dfrom_f32(raw(f, p(q, 1 + side) + i)) if given else D64_ONE
            _put_d(f, at + 2 * ((m if side == 1 else 0) + i), ddiv(w, total))
    st(f, p(q, 6), Float32(1) if negative else Float32(0))
    st(f, p(q, 6) + 1, Float32(1) if none else Float32(0))


def sj_transport_unit(t: Int, f: FP, q: IP):
    """q = [REGION, m, n, OUT]; t = 0. The least cost of moving one distribution to the other, by the dual simplex method of
    linprog (optimize/dual_simplex_body.mojo, called, not copied); NaN where it did not end at an optimum."""
    var m = p(q, 1)
    var n = p(q, 2)
    var size = m * n
    var rows = m + n - 1
    var base = _transport_base(q, 0)
    var c = (f + base).bitcast[UInt64]()
    var aeq = c + size
    var beq = aeq + size * rows
    var lower = beq + rows
    var upper = lower + size
    var x = upper + size
    var dual = x + size
    var info = dual + 2 * rows + 4 * size
    var tolerance = info + LI_LEN
    var room = tolerance + SF_LEN
    var plan = (room + opt_dual_simplex_scratch(size, 0, rows)).bitcast[Int32]()
    for k in range(LP_PLAN):  # small-loop(the plan's words)
        plan[k] = Int32(0)
    plan[LP_N] = Int32(size)
    plan[LP_MEQ] = Int32(rows)
    plan[LP_BATCH] = Int32(1)
    plan[LP_MAX_ITER] = Int32(50 * (size + rows))  # (linprog's own limit)
    tolerance[SF_TOL] = _dk[1e-9]()
    tolerance[SF_PRIMAL] = _dk[1e-9]()
    opt_dual_simplex_problem(0, c, aeq, beq, aeq, beq, lower, upper, x, dual, info, plan, tolerance, room, plan + LP_PLAN)
    var solved = deq(info[LI_STATUS], dfrom_int(LP_SUCCESS))
    _put_d(f, p(q, 3), info[LI_FUN] if solved else D64_NAN)


# ---------------------------------------------------------------- the dispatch


@always_inline
def run_sj_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SJ_SCALE:
        sj_scale_unit(t, f, q)
    elif OP == SJ_INSIDE:
        sj_inside_unit(t, f, q)
    elif OP >= SJ_ROW and OP < SJ_ROW + SJD_N:
        _row[OP - SJ_ROW](t, f, q)
    elif OP == SJ_FOLD:
        sj_fold_unit(t, f, q)
    elif OP == SJ_DISCREPANCY:
        sj_discrepancy_unit(t, f, q)
    elif OP == SJ_UPDATE_ROW:
        sj_update_row_unit(t, f, q)
    elif OP == SJ_UPDATE:
        sj_update_unit(t, f, q)
    elif OP == SJ_NEAREST:
        sj_nearest_unit(t, f, q)
    elif OP == SJ_LEAST:
        sj_least_unit(t, f, q)
    elif OP == SJ_RELAX:
        sj_relax_unit(t, f, q)
    elif OP == SJ_TAKE:
        sj_take_unit(t, f, q)
    elif OP == SJ_SPECIAL:
        sj_special_unit(t, f, q)
    elif OP == SJ_TRANSPORT_COST:
        sj_transport_cost_unit(t, f, q)
    elif OP == SJ_TRANSPORT_SHARES:
        sj_transport_shares_unit(t, f, q)
    elif OP == SJ_TRANSPORT:
        sj_transport_unit(t, f, q)
