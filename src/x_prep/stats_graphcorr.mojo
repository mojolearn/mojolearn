# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE MULTISCALE GRAPH CORRELATION (lane w810, 2026-12-24): scipy.stats.multiscale_graphcorr in the prep lane's program
model (x_prep/common.mojo). x_prep/stats_graphcorr_entry.mojo stages them; their op words are rows of x_prep/stats_nulls.mojo's table
(SN_MGC + GC_*).

THE STATISTIC (C. Shen, C. E. Priebe, J. T. Vogelstein, "From distance correlation to multiscale graph correlation", JASA 115 (2020);
SciPy's form). A and B are the n x n distance matrices, each column less n / (n - 1) times its mean and 0 on the diagonal; R(A) and R(B)
their columns' dense ranks. The local covariance at the scale (k, l) is the sum of A[i, j] B[j, i] over the pairs with R(A)[i, j] <= k and
R(B)[j, i] <= l, less the product of the two sums of A and of B over their own pairs, over n^2; the local correlation is it over the root
of the two local variances, 1 where it is above 1 and 0 where a variance is not above 0. The statistic is the correlation at the last
scale, or the largest one inside the largest connected region of correlations above a threshold where that region is wide enough.

THE STORAGE. A matrix is held by columns: line j is column j, so A[i, j] is word j n + i. The ranks of a column, where each rank
starts among its sorted values (ST) and the rows in that order (O) are found once; a permutation of y's observations moves B's rows and
columns together, so it changes neither them nor any variance: a replicate reads B through its row of places.

THE WORK of a replicate: n^2 pairs in n units (a unit a scale k: row k of the map, its own pairs alone, summed along l), n units down the
columns, one unit for the region (every replicate at once). NOTHING IS ADDED BY TWO UNITS TO ONE WORD, so every sum has one order.

THE NUMBERS are binary64 words. No state, no allocation, no launch.
"""
from x_prep.common import FP, IP, ldi, p, sti
from x_prep.stats_measures import _get_d, _put_d
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NEG_INF, dabs, dadd, ddiv, deq, dfrom_int, dge, dgt, disnan, dlt, dmax, dmul, dsqrt, dsub,
)

comptime GC_CHECK = 0
comptime GC_CHECKED = 1
comptime GC_DISTANCE = 2
comptime GC_RANK = 3
comptime GC_CENTRE = 4
comptime GC_MARGIN = 5
comptime GC_FOLD = 6
comptime GC_RUN = 7
comptime GC_ROW = 8
comptime GC_COLUMN = 9
comptime GC_SCALE = 10
comptime GC_PVALUE = 11
comptime GC_PACK = 12
#: (lane w815) a distance by its name other than Euclid's: `gc_named_unit`
comptime GC_NAMED = 13
comptime GC_N = 14

#: values a checking unit reads (a launch-cost size)
comptime GC_CHUNK = 1024
#: GC_DISTANCE's forms
comptime GC_EUCLIDEAN = 0
comptime GC_GIVEN = 1
comptime GC_LABELS = 2
#: GC_NAMED's forms (lane w815): compute_distance by a name of scipy.spatial.distance (the schema's spellings are these numbers)
comptime GC_SQEUCLIDEAN = 3
comptime GC_CITYBLOCK = 4
comptime GC_CHEBYSHEV = 5


def gc_check_unit(t: Int, f: FP, q: IP):
    """q = [X, count, REC]; t = block: 2 where it holds a NaN, 1 an infinity, else 0."""
    var worst = 0
    for i in range(t * GC_CHUNK, min(p(q, 1), (t + 1) * GC_CHUNK)):  # one block's values
        var v = _get_d(f, p(q, 0) + 2 * i)
        if disnan(v):
            worst = 2
        elif not deq(dsub(v, v), D64_ZERO):
            worst = max(worst, 1)
    sti(f, p(q, 2) + t, worst)


def gc_checked_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, DST]; t = 0: the largest of the blocks' words."""
    var worst = 0
    for b in range(p(q, 1)):  # the blocks
        worst = max(worst, ldi(f, p(q, 0) + b))
    sti(f, p(q, 2), worst)


def gc_distance_unit(t: Int, f: FP, q: IP):
    """q = [X, n, d, FORM, SPLIT, DST]; t = j n + i: the distance of the observations i and j: Euclid's between rows of d values
    (GC_EUCLIDEAN), the word X[i, j] of a matrix given (GC_GIVEN), or that of two samples' labels, 0 below SPLIT and 1 from it on
    (GC_LABELS)."""
    var n = p(q, 1)
    var j = t // n
    var i = t - j * n
    var r = D64_ZERO
    if p(q, 3) == GC_LABELS:
        r = D64_ONE if (i < p(q, 4)) != (j < p(q, 4)) else D64_ZERO
    elif p(q, 3) == GC_GIVEN:
        r = _get_d(f, p(q, 0) + 2 * (i * n + j))
    else:
        var d = p(q, 2)
        for k in range(d):  # the columns
            var gap = dsub(_get_d(f, p(q, 0) + 2 * (i * d + k)), _get_d(f, p(q, 0) + 2 * (j * d + k)))
            r = dadd(r, dmul(gap, gap))
        r = dsqrt(r)
    _put_d(f, p(q, 5) + 2 * t, r)


def gc_named_unit(t: Int, f: FP, q: IP):
    """(lane w815) q = [X, n, d, FORM, -, DST]; t = j n + i: a distance of scipy.spatial.distance's by its name between the
    observations i and j, rows of d values: the sum of the squared gaps (GC_SQEUCLIDEAN), of their sizes (GC_CITYBLOCK), or the
    largest of them (GC_CHEBYSHEV), over binary64 words in the columns' order. A kind of its own, so GC_DISTANCE's pairs pay no
    compare for it; the form is told apart once a pair, outside the loop over the columns."""
    var n = p(q, 1)
    var j = t // n
    var i = t - j * n
    var d = p(q, 2)
    var at = p(q, 0)
    var r = D64_ZERO
    if p(q, 3) == GC_SQEUCLIDEAN:
        for k in range(d):  # the columns
            var gap = dsub(_get_d(f, at + 2 * (i * d + k)), _get_d(f, at + 2 * (j * d + k)))
            r = dadd(r, dmul(gap, gap))
    elif p(q, 3) == GC_CITYBLOCK:
        for k in range(d):  # the columns
            r = dadd(r, dabs(dsub(_get_d(f, at + 2 * (i * d + k)), _get_d(f, at + 2 * (j * d + k)))))
    else:
        for k in range(d):  # the columns
            r = dmax(r, dabs(dsub(_get_d(f, at + 2 * (i * d + k)), _get_d(f, at + 2 * (j * d + k)))))
    _put_d(f, p(q, 5) + 2 * t, r)


def gc_rank_unit(t: Int, f: FP, q: IP):
    """q = [D, SORTED, n, WORK, R, ST, O, COUNT]; t = column j: each value's dense rank from 0 (R, n words a line), the first sorted place of
    each rank (ST, n + 1 words a line, n past the last one), the rows in rank order (O) and how many ranks there are. WORK: 2 n words a
    line."""
    var n = p(q, 2)
    var sorted_ = p(q, 1) + 2 * t * n
    var rank_at = p(q, 3) + 2 * t * n
    var next_ = rank_at + n
    var start = p(q, 5) + t * (n + 1)
    var last = -1
    var before = D64_ZERO
    for i in range(n):  # the sorted column
        var v = _get_d(f, sorted_ + 2 * i)
        if i == 0 or not deq(v, before):
            last += 1
            sti(f, start + last, i)
            sti(f, next_ + last, i)
        sti(f, rank_at + i, last)
        before = v
    for k in range(last + 1, n + 1):  # the ranks no value has
        sti(f, start + k, n)
    sti(f, p(q, 7) + t, last + 1)
    for i in range(n):  # the column in its own order
        var v = _get_d(f, p(q, 0) + 2 * (t * n + i))
        var lo = 0
        var hi = n
        while lo < hi:  # small-loop(a search of one sorted line: at most 13 steps)
            var mid = (lo + hi) // 2
            if dlt(_get_d(f, sorted_ + 2 * mid), v):
                lo = mid + 1
            else:
                hi = mid
        var r = ldi(f, rank_at + lo)
        sti(f, p(q, 4) + t * n + i, r)
        var place = ldi(f, next_ + r)
        sti(f, p(q, 6) + t * n + place, i)
        sti(f, next_ + r, place + 1)


def gc_centre_unit(t: Int, f: FP, q: IP):
    """q = [D, n, C]; t = column j: the column less n / (n - 1) times its mean, 0 on the diagonal."""
    var n = p(q, 1)
    var line = 2 * t * n
    var total = D64_ZERO
    for i in range(n):  # the column
        total = dadd(total, _get_d(f, p(q, 0) + line + 2 * i))
    var centre = ddiv(total, dfrom_int(n - 1))
    for i in range(n):  # the column
        _put_d(f, p(q, 2) + line + 2 * i, D64_ZERO if i == t else dsub(_get_d(f, p(q, 0) + line + 2 * i), centre))


def gc_margin_unit(t: Int, f: FP, q: IP):
    """q = [C, R, n, HE, HV]; t = column j: its share of the sum at each rank, and of the products C[i, j] C[j, i] at the larger of the two
    ranks (n words a line each)."""
    var n = p(q, 2)
    var sums = p(q, 3) + 2 * t * n
    var squares = p(q, 4) + 2 * t * n
    for k in range(n):  # the ranks
        _put_d(f, sums + 2 * k, D64_ZERO)
        _put_d(f, squares + 2 * k, D64_ZERO)
    for i in range(n):  # the column
        var a = _get_d(f, p(q, 0) + 2 * (t * n + i))
        var k = ldi(f, p(q, 1) + t * n + i)
        _put_d(f, sums + 2 * k, dadd(_get_d(f, sums + 2 * k), a))
        var both = max(k, ldi(f, p(q, 1) + i * n + t))
        var term = dmul(a, _get_d(f, p(q, 0) + 2 * (i * n + t)))
        _put_d(f, squares + 2 * both, dadd(_get_d(f, squares + 2 * both), term))


def gc_fold_unit(t: Int, f: FP, q: IP):
    """q = [HE, HV, n, E, V]; t = rank: the columns' shares summed."""
    var n = p(q, 2)
    var one = D64_ZERO
    var two = D64_ZERO
    for j in range(n):  # the columns
        one = dadd(one, _get_d(f, p(q, 0) + 2 * (j * n + t)))
        two = dadd(two, _get_d(f, p(q, 1) + 2 * (j * n + t)))
    _put_d(f, p(q, 3) + 2 * t, one)
    _put_d(f, p(q, 4) + 2 * t, two)


def gc_run_unit(t: Int, f: FP, q: IP):
    """q = [E, V, n, COUNT, SCALES]; t = 0: E and V up to each rank, V less E^2 / n^2 (the local variances), and the largest number of ranks a
    column has: the scales of this matrix."""
    var n = p(q, 2)
    var square = dmul(dfrom_int(n), dfrom_int(n))
    var one = D64_ZERO
    var two = D64_ZERO
    var most = 0
    for k in range(n):  # the ranks
        one = dadd(one, _get_d(f, p(q, 0) + 2 * k))
        two = dadd(two, _get_d(f, p(q, 1) + 2 * k))
        _put_d(f, p(q, 0) + 2 * k, one)
        _put_d(f, p(q, 1) + 2 * k, dsub(two, ddiv(dmul(one, one), square)))
        most = max(most, ldi(f, p(q, 3) + k))
    sti(f, p(q, 4), most)


def gc_row_unit(t: Int, f: FP, q: IP):
    """q = [IDX, CX, ST, O, CY, RY, n, MAP, SCALES]; t = r n + k: row k of replicate r's map: the products over the pairs of x's rank k, each at
    y's rank of the pair r puts there, summed along l. SCALES: x's scales; the rows past them are not read."""
    var n = p(q, 6)
    var r = t // n
    var k = t - r * n
    if k >= ldi(f, p(q, 8)):
        return
    var idx = p(q, 0) + r * n
    var row = p(q, 7) + 2 * (r * n * n + k * n)
    for l in range(n):  # the row
        _put_d(f, row + 2 * l, D64_ZERO)
    for j in range(n):  # the columns
        var start = p(q, 2) + j * (n + 1) + k
        var oj = ldi(f, idx + j)
        for e in range(ldi(f, start), ldi(f, start + 1)):  # the pairs of this rank (one, where no distances are equal)
            var i = ldi(f, p(q, 3) + j * n + e)
            var place = ldi(f, idx + i) * n + oj  # B[j, i] of the replicate: column i, row j
            var l = ldi(f, p(q, 5) + place)
            var term = dmul(_get_d(f, p(q, 1) + 2 * (j * n + i)), _get_d(f, p(q, 4) + 2 * place))
            _put_d(f, row + 2 * l, dadd(_get_d(f, row + 2 * l), term))
    var total = _get_d(f, row)
    for l in range(1, n):  # the row, summed along
        total = dadd(total, _get_d(f, row + 2 * l))
        _put_d(f, row + 2 * l, total)


def gc_column_unit(t: Int, f: FP, q: IP):
    """q = [EX, VX, EY, VY, n, MAP, XSCALES, YSCALES]; t = r n + l: column l of replicate r's map summed down, each word then the local
    correlation (the module note)."""
    var n = p(q, 4)
    var r = t // n
    var l = t - r * n
    if l >= ldi(f, p(q, 7)):
        return
    var square = dmul(dfrom_int(n), dfrom_int(n))
    var mean = ddiv(_get_d(f, p(q, 2) + 2 * l), square)
    var spread = _get_d(f, p(q, 3) + 2 * l)
    var at = p(q, 5) + 2 * (r * n * n + l)
    var total = D64_ZERO
    for k in range(ldi(f, p(q, 6))):  # x's scales
        var cell = at + 2 * k * n
        total = dadd(total, _get_d(f, cell))
        var own = _get_d(f, p(q, 1) + 2 * k)
        var c = D64_ZERO
        if dgt(own, D64_ZERO) and dgt(spread, D64_ZERO):
            c = ddiv(dsub(total, dmul(_get_d(f, p(q, 0) + 2 * k), mean)), dsqrt(dmul(own, spread)))
            if dgt(c, D64_ONE):
                c = D64_ONE
        _put_d(f, cell, c)


@always_inline
def _root(f: FP, parent: Int, start: Int) -> Int:
    """The first cell of `start`'s region, the path halved on the way."""
    var c = start
    while True:  # small-loop(the path of a union-find)
        var up = ldi(f, parent + c)
        if up == c:
            return c
        var above = ldi(f, parent + up)
        sti(f, parent + c, above)
        c = above


@always_inline
def _joined(f: FP, parent: Int, one: Int, two: Int):
    """The regions of two cells made one, its root the earlier of theirs."""
    var a = _root(f, parent, one)
    var b = _root(f, parent, two)
    if a < b:
        sti(f, parent + b, a)
    elif b < a:
        sti(f, parent + a, b)


def gc_scale_unit(t: Int, f: FP, q: IP):
    """q = [MAP, n, XSCALES, YSCALES, THRESHOLD, PARENT, SIZE, STAT, PLACE]; t = replicate: its statistic, and (line 0; PLACE -1: not
    wanted) its scale, two int64 words from 1, and the map's two extents: the correlation at the last scale, or the largest one of the largest region of cells above both it and the
    threshold (cells joined by their edges; of equal regions the one met first), where that region has at least
    ceil(0.02 max(m, n)) min(m, n) cells: then the last such cell. PARENT and SIZE: n^2 int words a line."""
    var n = p(q, 1)
    var m = ldi(f, p(q, 2))
    var w = ldi(f, p(q, 3))
    var cells = p(q, 0) + 2 * t * n * n
    var stat = _get_d(f, cells + 2 * ((m - 1) * n + w - 1))
    var place = (m - 1) * w + w - 1
    if m > 1 and w > 1:
        var parent = p(q, 5) + t * n * n
        var size = p(q, 6) + t * n * n
        var bar = dmax(_get_d(f, p(q, 4)), stat)
        for c in range(m * w):  # the cells, row by row
            var k = c // w
            var l = c - k * w
            sti(f, size + c, 0)
            if not dgt(_get_d(f, cells + 2 * (k * n + l)), bar):
                sti(f, parent + c, -1)
                continue
            sti(f, parent + c, c)
            if l > 0 and ldi(f, parent + c - 1) >= 0:
                _joined(f, parent, c - 1, c)
            if k > 0 and ldi(f, parent + c - w) >= 0:
                _joined(f, parent, c - w, c)
        var best = -1
        var most = 0
        for c in range(m * w):  # the cells: each counted at its region's first one
            if ldi(f, parent + c) >= 0:
                var root = _root(f, parent, c)
                sti(f, size + root, ldi(f, size + root) + 1)
        for c in range(m * w):  # the cells: the largest region, the first of equal ones
            if ldi(f, size + c) > most:
                most = ldi(f, size + c)
                best = c
        if best >= 0 and most >= ((2 * max(m, w) + 99) // 100) * min(m, w):
            stat = D64_NEG_INF
            for c in range(m * w):  # the cells: the region's largest value, its last place
                if ldi(f, parent + c) >= 0 and _root(f, parent, c) == best:
                    var v = _get_d(f, cells + 2 * ((c // w) * n + c % w))
                    if dge(v, stat):
                        stat = v
                        place = c
    _put_d(f, p(q, 7) + 2 * t, stat)
    if t == 0 and p(q, 8) >= 0:
        _put_d(f, p(q, 8), UInt64(place // w + 1))
        _put_d(f, p(q, 8) + 2, UInt64(place % w + 1))
        sti(f, p(q, 8) + 4, m)
        sti(f, p(q, 8) + 5, w)


def gc_pvalue_unit(t: Int, f: FP, q: IP):
    """q = [STAT, reps, DST]; t = 0: (1 + how many replicates' statistics reach the observed one, line 0) / (1 + reps)."""
    var own = _get_d(f, p(q, 0))
    var count = 1
    for r in range(1, p(q, 1) + 1):  # the replicates
        if dge(_get_d(f, p(q, 0) + 2 * r), own):
            count += 1
    _put_d(f, p(q, 2), ddiv(dfrom_int(count), dfrom_int(1 + p(q, 1))))


def gc_pack_unit(t: Int, f: FP, q: IP):
    """q = [MAP, n, XSCALES, YSCALES, DST]; t < n^2: cell t of the observed map without the words past its scales."""
    var w = ldi(f, p(q, 3))
    if t < ldi(f, p(q, 2)) * w:
        _put_d(f, p(q, 4) + 2 * t, _get_d(f, p(q, 0) + 2 * ((t // w) * p(q, 1) + t % w)))


@always_inline
def run_gc_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == GC_CHECK:
        gc_check_unit(t, f, q)
    elif OP == GC_CHECKED:
        gc_checked_unit(t, f, q)
    elif OP == GC_DISTANCE:
        gc_distance_unit(t, f, q)
    elif OP == GC_RANK:
        gc_rank_unit(t, f, q)
    elif OP == GC_CENTRE:
        gc_centre_unit(t, f, q)
    elif OP == GC_MARGIN:
        gc_margin_unit(t, f, q)
    elif OP == GC_FOLD:
        gc_fold_unit(t, f, q)
    elif OP == GC_RUN:
        gc_run_unit(t, f, q)
    elif OP == GC_ROW:
        gc_row_unit(t, f, q)
    elif OP == GC_COLUMN:
        gc_column_unit(t, f, q)
    elif OP == GC_SCALE:
        gc_scale_unit(t, f, q)
    elif OP == GC_PVALUE:
        gc_pvalue_unit(t, f, q)
    elif OP == GC_PACK:
        gc_pack_unit(t, f, q)
    elif OP == GC_NAMED:
        gc_named_unit(t, f, q)
