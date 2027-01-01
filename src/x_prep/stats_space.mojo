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
dimension) is the linear program of the mass moved between every two points: here a unit an entry of its cost and one its
shares; the optimizers solve it (optimize/seam_transport.mojo).

Every product is pinned (`dmul`), a NaN answer is the one quiet NaN word. No state, no allocation, no launch.
"""
from x_prep.common import FP, IP, p, raw, st, ldi, sti
from core.prep_stage_words import SJ_BASE
from x_prep.stats_measures import _get_d, _put_d
from x_prep.stats_summary import _ipow
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, dadd, dsub, dmul, ddiv, dsqrt, dlog, disnan, dlt, dgt, deq,
    dneg, dabs, dfrom_int, dfrom_f32, dmin, dmax, dw,
)
from core.discrepancy_d64 import cd_own, cd_pair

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
#: a row a class of metrics: SJ_NEAREST + SJC_*, SJ_RELAX + SJC_*
comptime SJ_NEAREST = SJ_FOLD + 4
comptime SJC_LENGTH = 0
comptime SJC_ANGLE = 1
comptime SJC_SHARE = 2
comptime SJC_ENTROPY = 3
comptime SJC_COUNTS = 4
comptime SJC_N = 5
comptime SJ_LEAST = SJ_NEAREST + SJC_N
comptime SJ_RELAX = SJ_LEAST + 1
comptime SJ_TAKE = SJ_RELAX + SJC_N
comptime SJ_SPECIAL = SJ_TAKE + 1
comptime SJ_TRANSPORT_COST = SJ_TAKE + 2
comptime SJ_TRANSPORT_SHARES = SJ_TAKE + 3
comptime SJ_LINE = SJ_TAKE + 4
comptime SJ_CROSS = SJ_TAKE + 5
comptime SJ_STRETCH = SJ_TAKE + 6
comptime SJ_N = SJ_STRETCH + 1 - SJ_BASE

#: THE METRICS of the geometric discrepancy, numbered as spatial.distance's (neighbors/impl/distance/detail/
#: distance_cells.mojo PD_*, whose bodies are float32: a discrepancy is SciPy's float64). minkowski's p is 2 and the variances
#: and the covariance are the sample's own (SciPy hands pdist the name alone), so minkowski, seuclidean and mahalanobis are the
#: euclidean distance, of the points as they are, of their columns over their deviations (SJ_STRETCH), of L^-1 x (stats_vectors.mojo
#: SH_SQUARE, L L' the covariance).
comptime SJM_EUCLIDEAN = 0
comptime SJM_SQEUCLIDEAN = 1
comptime SJM_CITYBLOCK = 2
comptime SJM_CHEBYSHEV = 3
comptime SJM_MINKOWSKI = 4
comptime SJM_COSINE = 5
comptime SJM_CORRELATION = 6
comptime SJM_CANBERRA = 7
comptime SJM_BRAYCURTIS = 8
comptime SJM_JENSENSHANNON = 9
comptime SJM_SEUCLIDEAN = 10
comptime SJM_MAHALANOBIS = 11
comptime SJM_HAMMING = 12
comptime SJM_JACCARD = 13
comptime SJM_DICE = 14
comptime SJM_ROGERSTANIMOTO = 15
comptime SJM_RUSSELLRAO = 16
comptime SJM_SOKALSNEATH = 17
comptime SJM_YULE = 18

#: rows of one unit of a fold, and points of one unit of a tree step
comptime SJ_BLOCK = 256


#: the constants of a pair's and a point's factors (read once a coordinate of every pair: words, not divisions)
comptime _THREE_HALVES = dw(1.5)
comptime _QUARTER = dw(0.25)
comptime _THREE_QUARTERS = dw(0.75)
comptime _FIFTEEN_EIGHTHS = dw(1.875)
comptime _FIVE_THIRDS = dw(1.6666666666666667)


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
    comptime if METHOD == SJD_CENTERED:
        return cd_own(x)
    elif METHOD == SJD_MIXTURE:
        var z = dsub(x, D64_HALF)
        return dsub(_FIVE_THIRDS, dmul(_QUARTER, dadd(dabs(z), dmul(z, z))))
    elif METHOD == SJD_STAR:
        return dsub(D64_ONE, dmul(x, x))
    else:
        return D64_ONE


@always_inline
def _pair[METHOD: Int](x: D64, y: D64) -> D64:
    """A pair's factor for one coordinate."""
    comptime if METHOD == SJD_CENTERED:
        return cd_pair(x, y)
    elif METHOD == SJD_WRAP:
        var gap = dabs(dsub(x, y))
        return dsub(_THREE_HALVES, dmul(gap, dsub(D64_ONE, gap)))
    elif METHOD == SJD_MIXTURE:
        var gap = dabs(dsub(x, y))
        var sides = dadd(dabs(dsub(x, D64_HALF)), dabs(dsub(y, D64_HALF)))
        var r = dsub(_FIFTEEN_EIGHTHS, dmul(_QUARTER, sides))
        return dadd(dsub(r, dmul(_THREE_QUARTERS, gap)), dmul(D64_HALF, dmul(gap, gap)))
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


def sj_class(metric: Int) -> Int:
    """The class (SJC_*) whose units take the metric's distance."""
    if metric <= SJM_CHEBYSHEV:
        return SJC_LENGTH
    if metric == SJM_COSINE or metric == SJM_CORRELATION:
        return SJC_ANGLE
    if metric == SJM_CANBERRA or metric == SJM_BRAYCURTIS:
        return SJC_SHARE
    return SJC_ENTROPY if metric == SJM_JENSENSHANNON else SJC_COUNTS


@always_inline
def _angle(f: FP, x: Int, y: Int, d: Int) -> D64:
    """1 less the inner product of two unit vectors (SJ_LINE), from 0 to 2; NaN for a vector that has no direction."""
    var s = D64_ZERO
    for j in range(d):  # the coordinates
        s = dadd(s, dmul(_get_d(f, x + 2 * j), _get_d(f, y + 2 * j)))
    var r = dsub(D64_ONE, s)
    return D64_NAN if disnan(r) else dmin(dmax(r, D64_ZERO), D64_TWO)


@always_inline
def _share(f: FP, x: Int, y: Int, d: Int, metric: Int) -> D64:
    """Canberra's sum of |a - b| / (|a| + |b|) (a term of 0 / 0 is 0), or Bray and Curtis' sum |a - b| over sum |a + b| (NaN for
    two rows of zeros)."""
    var s = D64_ZERO
    var whole = D64_ZERO
    for j in range(d):  # the coordinates
        var a = _get_d(f, x + 2 * j)
        var b = _get_d(f, y + 2 * j)
        var gap = dabs(dsub(a, b))
        if metric == SJM_BRAYCURTIS:
            s = dadd(s, gap)
            whole = dadd(whole, dabs(dadd(a, b)))
        elif not deq(dadd(dabs(a), dabs(b)), D64_ZERO):
            s = dadd(s, ddiv(gap, dadd(dabs(a), dabs(b))))
    if metric != SJM_BRAYCURTIS:
        return s
    return D64_NAN if deq(whole, D64_ZERO) else ddiv(s, whole)


@always_inline
def _entropy(f: FP, x: Int, y: Int, d: Int) -> D64:
    """Jensen and Shannon's distance of two rows of shares (SJ_LINE): the root of half the sum of a log(a / m) + b log(b / m),
    m their mean; NaN for a row that sums to 0."""
    var s = D64_ZERO
    for j in range(d):  # the coordinates
        var a = _get_d(f, x + 2 * j)
        var b = _get_d(f, y + 2 * j)
        if disnan(a) or disnan(b):
            return D64_NAN
        var m = dmul(D64_HALF, dadd(a, b))
        if dgt(a, D64_ZERO):
            s = dadd(s, dmul(a, dlog(ddiv(a, m))))
        if dgt(b, D64_ZERO):
            s = dadd(s, dmul(b, dlog(ddiv(b, m))))
    return dsqrt(dmax(dmul(D64_HALF, s), D64_ZERO))  # (rounding leaves a little below 0 for two equal rows)


@always_inline
def _counted(f: FP, x: Int, y: Int, d: Int, metric: Int) -> D64:
    """The metrics that count coordinates: hamming's share of those that differ, and those of true (not 0) and false ones, both,
    one and neither true being tt, tf + ft and ff (SciPy's formulas; 0 / 0 is NaN, but 0 for jaccard and yule)."""
    var unequal = 0
    var tt = 0
    var tf = 0
    var ft = 0
    for j in range(d):  # the coordinates
        var a = _get_d(f, x + 2 * j)
        var b = _get_d(f, y + 2 * j)
        unequal += 0 if deq(a, b) else 1
        var one = not deq(a, D64_ZERO)
        var other = not deq(b, D64_ZERO)
        tt += 1 if one and other else 0
        tf += 1 if one and not other else 0
        ft += 1 if other and not one else 0
    var odd = tf + ft
    var part = unequal
    var whole = d
    if metric == SJM_JACCARD:
        part = odd
        whole = max(tt + odd, 1)
    elif metric == SJM_DICE:
        part = odd
        whole = 2 * tt + odd
    elif metric == SJM_ROGERSTANIMOTO:
        part = 2 * odd
        whole = d + odd
    elif metric == SJM_RUSSELLRAO:
        part = d - tt
    elif metric == SJM_SOKALSNEATH:
        part = 2 * odd
        whole = tt + 2 * odd
    elif metric == SJM_YULE:
        part = 2 * tf * ft
        whole = 1 if part == 0 else tt * (d - tt - odd) + tf * ft
    return D64_NAN if whole == 0 else ddiv(dfrom_int(part), dfrom_int(whole))


@always_inline
def _distance[CLASS: Int](f: FP, x: Int, y: Int, d: Int, metric: Int) -> D64:
    """The distance of the points at x and y under a metric of CLASS."""
    comptime if CLASS == SJC_ANGLE:
        return _angle(f, x, y, d)
    elif CLASS == SJC_SHARE:
        return _share(f, x, y, d, metric)
    elif CLASS == SJC_ENTROPY:
        return _entropy(f, x, y, d)
    elif CLASS == SJC_COUNTS:
        return _counted(f, x, y, d, metric)
    else:
        return _length(f, x, y, d, metric)


def sj_line_unit(t: Int, f: FP, q: IP):
    """q = [X, d, FORM, OUT]; t = point. The point over its length (FORM 0), less its own mean first (1), or over its sum (2);
    NaN where that is 0."""
    var d = p(q, 1)
    var x = p(q, 0) + 2 * t * d
    var mean = D64_ZERO
    var s = D64_ZERO
    if p(q, 2) != 0:
        for j in range(d):  # the coordinates
            s = dadd(s, _get_d(f, x + 2 * j))
    if p(q, 2) != 2:
        mean = ddiv(s, dfrom_int(d))
        s = D64_ZERO
        for j in range(d):  # the coordinates
            var v = dsub(_get_d(f, x + 2 * j), mean)
            s = dadd(s, dmul(v, v))
        s = dsqrt(s)
    for j in range(d):  # the coordinates
        var v = dsub(_get_d(f, x + 2 * j), mean)
        _put_d(f, p(q, 3) + 2 * (t * d + j), D64_NAN if deq(s, D64_ZERO) else ddiv(v, s))


def sj_cross_unit(t: Int, f: FP, q: IP):
    """q = [X, n, d, SUMS, DIAGONAL, BLOCK, OUT]; t = b w + e, w = d (DIAGONAL: the variances alone) or d^2. The part of the
    covariance's entry e, over n - 1, from the BLOCK rows of block b; SUMS the columns'."""
    var n = p(q, 1)
    var d = p(q, 2)
    var w = d if p(q, 4) != 0 else d * d
    var b = t // w
    var e = t - b * w
    var i = e if p(q, 4) != 0 else e // d
    var j = e if p(q, 4) != 0 else e - i * d
    var one = ddiv(_get_d(f, p(q, 3) + 2 * i), dfrom_int(n))
    var other = ddiv(_get_d(f, p(q, 3) + 2 * j), dfrom_int(n))
    var s = D64_ZERO
    for r in range(b * p(q, 5), min((b + 1) * p(q, 5), n)):  # one block's rows
        var row = p(q, 0) + 2 * r * d
        s = dadd(s, dmul(dsub(_get_d(f, row + 2 * i), one), dsub(_get_d(f, row + 2 * j), other)))
    _put_d(f, p(q, 6) + 2 * t, ddiv(s, dfrom_int(n - 1)))


def sj_stretch_unit(t: Int, f: FP, q: IP):
    """q = [X, d, VARIANCES, OUT]; t = i d + j. The coordinate over its column's deviation (NaN in a column of one value, whose
    distances SciPy's are 0 / 0)."""
    var v = _get_d(f, p(q, 2) + 2 * (t % p(q, 1)))
    _put_d(f, p(q, 3) + 2 * t, ddiv(_get_d(f, p(q, 0) + 2 * t), dsqrt(v)) if dgt(v, D64_ZERO) else D64_NAN)


@always_inline
def _length(f: FP, x: Int, y: Int, d: Int, metric: Int) -> D64:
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


@always_inline
def _nearest[CLASS: Int](t: Int, f: FP, q: IP):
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
        var v = _distance[CLASS](f, p(q, 0) + 2 * t * d, p(q, 0) + 2 * k * d, d, p(q, 3))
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


@always_inline
def _relax[CLASS: Int](t: Int, f: FP, q: IP):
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
            var v = _distance[CLASS](f, p(q, 0) + 2 * i * d, p(q, 0) + 2 * last * d, d, p(q, 3))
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


def sj_transport_cost_unit(t: Int, f: FP, q: IP):
    """q = [OUT, U, V, n, d]; t = i n + j, the mass moved from point i of U to point j of V: its cost, their distance."""
    var n = p(q, 3)
    var d = p(q, 4)
    var i = t // n
    var j = t - i * n
    var s = D64_ZERO
    for k in range(d):  # the coordinates
        var gap = dsub(dfrom_f32(raw(f, p(q, 1) + i * d + k)), dfrom_f32(raw(f, p(q, 2) + j * d + k)))
        s = dadd(s, dmul(gap, gap))
    _put_d(f, p(q, 0) + 2 * t, dsqrt(s))


def sj_transport_shares_unit(t: Int, f: FP, q: IP):
    """q = [OUT, UW, VW, GIVEN, m, n, STATE]; t = 0. The program's right side: the m points' shares of the first distribution's
    weight, then the shares of all points of the second but the last (GIVEN 1: U's weights are given, 2: V's; else equal).
    STATE, two float32 words: a negative weight; a total that is not positive and finite."""
    var m = p(q, 4)
    var n = p(q, 5)
    var at = p(q, 0)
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
    elif OP >= SJ_NEAREST and OP < SJ_NEAREST + SJC_N:
        _nearest[OP - SJ_NEAREST](t, f, q)
    elif OP == SJ_LEAST:
        sj_least_unit(t, f, q)
    elif OP >= SJ_RELAX and OP < SJ_RELAX + SJC_N:
        _relax[OP - SJ_RELAX](t, f, q)
    elif OP == SJ_LINE:
        sj_line_unit(t, f, q)
    elif OP == SJ_CROSS:
        sj_cross_unit(t, f, q)
    elif OP == SJ_STRETCH:
        sj_stretch_unit(t, f, q)
    elif OP == SJ_TAKE:
        sj_take_unit(t, f, q)
    elif OP == SJ_SPECIAL:
        sj_special_unit(t, f, q)
    elif OP == SJ_TRANSPORT_COST:
        sj_transport_cost_unit(t, f, q)
    elif OP == SJ_TRANSPORT_SHARES:
        sj_transport_shares_unit(t, f, q)
