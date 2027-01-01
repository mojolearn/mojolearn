# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MICRO-CLUSTERS OF A STREAM: the online step of CluStream and of DenStream, a record of at most q summaries of rows that lay close together.
What is made of the summaries afterwards, k-means over their centres by their weights or DBSCAN, is the library's own KMeans and DBSCAN.

  CluStream   C. C. Aggarwal, J. Han, J. Wang and P. S. Yu, A Framework for Clustering Evolving Data Streams, VLDB 2003. The first q rows begin a
              micro-cluster each. A later row goes to the nearest one where it lies within `factor` times the root of the mean squared distance of its
              rows from their centre (of one row alone: within the distance to the nearest other centre). Else it begins one of its own, in the
              place of the one whose newest rows are older than the window, or, where there is none such, in that of two that are joined: the two
              nearest. HOW NEW a micro-cluster is: the mean time of its rows, or, of 2 q rows or more, the time above which a normal law of its
              rows' times leaves q / 2 of n: about the mean of its last q.
  DenStream   F. Cao, M. Ester, W. Qian and A. Zhou, Density-Based Clustering over an Evolving Data Stream with Noise, SDM 2006. A row's weight fades
              as 2^(-lambda age). A row goes to the nearest potential micro-cluster where the radius with it, the root of the mean squared distance
              from the centre, stays at most epsilon; else to the nearest outlier one by the same rule, which becomes a potential one at a weight above
              beta mu; else it begins an outlier one. Every T = ceil(log2(beta mu / (beta mu - 1)) / lambda) units of time a potential one below beta
              mu goes, and an outlier one below (2^(-lambda (age + T)) - 1) / (2^(-lambda T) - 1).

A summary is a weight, a centre and the sum of squared distances from it, folded a row at a time (Welford); fading scales the weight and the sum and
leaves the centre. SERIAL BY NATURE: where a row goes depends on what the rows before it left, so one unit takes the rows in their order, and a batch
leaves the same bits as its rows one by one. The rows that are only asked for their nearest micro-cluster are side by side. No allocation, no state
outside the record."""
from core.d64_words import (
    D64, D64_INF, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, dexp, dfrom_int, dgt, dle, dlt, dmul, dneg, dsqrt, dsub,
)
from core.special_d64 import sd_ndtri
from optimize.word_column import WordP
from streaming.words import TH_HEAD, put_place, put_rows_behind, put_whole, rows_behind, whole

comptime MICRO_MAGIC = 23283
# ---- the head, as long as a tree's, so one read tells which model a record is
comptime MS_KIND = 1
comptime MS_D = 2          # (TH_D's place)
comptime MS_Q = 3
comptime MS_ROWS = 4       # the rows ever learned: `rows_behind`, with MS_ROWS_HIGH
comptime MS_ROWS_HIGH = 5
comptime MS_FACTOR = 6
comptime MS_WINDOW = 7
comptime MS_FADE = 8       # lambda ln 2
comptime MS_LEAST = 9      # beta mu
comptime MS_EPSILON = 10
comptime MS_SPEED = 11     # the rows of a unit of time
comptime MS_PERIOD = 12    # T

comptime MK_CLUSTREAM = 1
comptime MK_DENSTREAM = 2

# ---- a micro-cluster, then its centre
comptime MU_STATE = 0
comptime MU_WEIGHT = 1
comptime MU_SPREAD = 2     # the sum of squared distances from the centre
comptime MU_TIME = 3       # the mean time of its rows; DenStream's: when it was last faded
comptime MU_TIMES = 4      # the sum of squares about that mean
comptime MU_BORN = 5
comptime MU_HEAD = 6

comptime MT_FREE = 0
comptime MT_HELD = 1       # a CluStream's, or a potential one
comptime MT_OUTLIER = 2


def micro_words(d: Int, q: Int) -> Int:
    return TH_HEAD + q * (MU_HEAD + d)


@always_inline
def _micro(r: WordP, k: Int) -> WordP:
    return r.unsafe_offset(TH_HEAD + k * (MU_HEAD + whole(r, MS_D)))


@always_inline
def _apart(a: WordP, b: WordP, d: Int) -> D64:
    """The square of the distance of two rows."""
    var sum = D64_ZERO
    for f in range(d):  # the features
        var e = dsub(a[unsafe_offset=f], b[unsafe_offset=f])
        sum = dadd(sum, dmul(e, e))
    return sum


@always_inline
def _nearest(r: WordP, x: WordP, d: Int, q: Int, state: Int, but: Int) -> Int:
    """The micro-cluster of `state` (MT_FREE: of any) whose centre is nearest to x, the first of equal ones, but for `but`; -1: none."""
    var best = -1
    var least = D64_INF
    for k in range(q):  # the micro-clusters
        var mu = _micro(r, k)
        var own = whole(mu, MU_STATE)
        if k == but or own == MT_FREE or (state != MT_FREE and own != state):
            continue
        var e = _apart(mu.unsafe_offset(MU_HEAD), x, d)
        if best < 0 or dlt(e, least):
            best = k
            least = e
    return best


@always_inline
def _begun(mu: WordP, x: WordP, d: Int, state: Int, time: D64):
    """A micro-cluster of the row x alone."""
    put_whole(mu, MU_STATE, state)
    mu[unsafe_offset=MU_WEIGHT] = D64_ONE
    mu[unsafe_offset=MU_SPREAD] = D64_ZERO
    mu[unsafe_offset=MU_TIME] = time
    mu[unsafe_offset=MU_TIMES] = D64_ZERO
    mu[unsafe_offset=MU_BORN] = time
    for f in range(d):  # the features
        mu[unsafe_offset=MU_HEAD + f] = x[unsafe_offset=f]


@always_inline
def _joined_to(mu: WordP, weight: D64, spread: D64, centre: WordP, d: Int):
    """`weight` rows about `centre`, whose squared distances from it sum to `spread`, into the micro-cluster `mu`."""
    var n = mu[unsafe_offset=MU_WEIGHT]
    var all = dadd(n, weight)
    var share = ddiv(weight, all)
    var apart = _apart(mu.unsafe_offset(MU_HEAD), centre, d)
    mu[unsafe_offset=MU_SPREAD] = dadd(dadd(mu[unsafe_offset=MU_SPREAD], spread), dmul(dmul(n, share), apart))
    mu[unsafe_offset=MU_WEIGHT] = all
    for f in range(d):  # the features
        var c = mu[unsafe_offset=MU_HEAD + f]
        mu[unsafe_offset=MU_HEAD + f] = dadd(c, dmul(share, dsub(centre[unsafe_offset=f], c)))


# ---------------------------------------------------------------- CluStream


@always_inline
def _times_joined(mu: WordP, n: D64, weight: D64, time: D64, times: D64):
    """The times of `weight` rows, of mean `time` and sum of squares `times`, to those of the n rows that `mu` had."""
    var share = ddiv(weight, dadd(n, weight))
    var e = dsub(time, mu[unsafe_offset=MU_TIME])
    mu[unsafe_offset=MU_TIMES] = dadd(dadd(mu[unsafe_offset=MU_TIMES], times), dmul(dmul(n, share), dmul(e, e)))
    mu[unsafe_offset=MU_TIME] = dadd(mu[unsafe_offset=MU_TIME], dmul(share, e))


@always_inline
def _newness(mu: WordP, q: Int) -> D64:
    """How new the micro-cluster's last rows are (module note)."""
    var n = mu[unsafe_offset=MU_WEIGHT]
    if dlt(n, dfrom_int(2 * q)):
        return mu[unsafe_offset=MU_TIME]
    var above = sd_ndtri(ddiv(dfrom_int(q), dmul(D64_TWO, n)))  # (of a half or less, so at most 0)
    return dsub(mu[unsafe_offset=MU_TIME], dmul(above, dsqrt(ddiv(mu[unsafe_offset=MU_TIMES], n))))


@always_inline
def _place_made(r: WordP, d: Int, q: Int, time: D64) -> Int:
    """The place of a micro-cluster that is too old, or of the second of the two nearest, which are joined."""
    var oldest = 0
    var least = D64_INF
    for k in range(q):  # the micro-clusters
        var newest = _newness(_micro(r, k), q)
        if dlt(newest, least):
            least = newest
            oldest = k
    if dlt(least, dsub(time, r[unsafe_offset=MS_WINDOW])):
        return oldest
    var one = 0
    var other = 1
    var apart = D64_INF
    for k in range(q):  # the pairs
        for l in range(k + 1, q):
            var e = _apart(_micro(r, k).unsafe_offset(MU_HEAD), _micro(r, l).unsafe_offset(MU_HEAD), d)
            if dlt(e, apart):
                apart = e
                one = k
                other = l
    var mu = _micro(r, one)
    var its = _micro(r, other)
    _times_joined(mu, mu[unsafe_offset=MU_WEIGHT], its[unsafe_offset=MU_WEIGHT], its[unsafe_offset=MU_TIME], its[unsafe_offset=MU_TIMES])
    _joined_to(mu, its[unsafe_offset=MU_WEIGHT], its[unsafe_offset=MU_SPREAD], its.unsafe_offset(MU_HEAD), d)
    return other


@always_inline
def _clustream_row(r: WordP, x: WordP, d: Int, q: Int, rows: Int) -> Int:
    """One row; where it went."""
    var time = dfrom_int(rows + 1)
    if rows < q:
        _begun(_micro(r, rows), x, d, MT_HELD, time)
        return rows
    var k = _nearest(r, x, d, q, MT_FREE, -1)
    var mu = _micro(r, k)
    var centre = mu.unsafe_offset(MU_HEAD)
    var n = mu[unsafe_offset=MU_WEIGHT]
    var factor = r[unsafe_offset=MS_FACTOR]
    var most: D64
    if dgt(n, D64_ONE):
        most = dmul(dmul(factor, factor), ddiv(mu[unsafe_offset=MU_SPREAD], n))
    else:
        most = _apart(_micro(r, _nearest(r, centre, d, q, MT_FREE, k)).unsafe_offset(MU_HEAD), centre, d)
    if dle(_apart(centre, x, d), most):
        _times_joined(mu, n, D64_ONE, time, D64_ZERO)
        _joined_to(mu, D64_ONE, D64_ZERO, x, d)
        return k
    var made = _place_made(r, d, q, time)
    _begun(_micro(r, made), x, d, MT_HELD, time)
    return made


# ---------------------------------------------------------------- DenStream


@always_inline
def _fade(r: WordP, age: D64) -> D64:
    """What is left of a weight after `age` units of time: 2^(-lambda age)."""
    return dexp(dneg(dmul(r[unsafe_offset=MS_FADE], age)))


@always_inline
def _taken_within(r: WordP, k: Int, x: WordP, d: Int, time: D64) -> Bool:
    """The row x into micro-cluster k where its radius with it is at most epsilon; whether it was."""
    if k < 0:
        return False
    var mu = _micro(r, k)
    var left = _fade(r, dsub(time, mu[unsafe_offset=MU_TIME]))
    var n = dmul(mu[unsafe_offset=MU_WEIGHT], left)
    var spread = dmul(mu[unsafe_offset=MU_SPREAD], left)
    var all = dadd(n, D64_ONE)
    var wide = ddiv(dadd(spread, dmul(ddiv(n, all), _apart(mu.unsafe_offset(MU_HEAD), x, d))), all)
    var epsilon = r[unsafe_offset=MS_EPSILON]
    if dgt(wide, dmul(epsilon, epsilon)):
        return False
    mu[unsafe_offset=MU_WEIGHT] = n
    mu[unsafe_offset=MU_SPREAD] = spread
    mu[unsafe_offset=MU_TIME] = time
    _joined_to(mu, D64_ONE, D64_ZERO, x, d)
    return True


@always_inline
def _faint_dropped(r: WordP, q: Int, time: D64):
    """The micro-clusters whose weight is too small by now are free."""
    var period = r[unsafe_offset=MS_PERIOD]
    for k in range(q):  # the micro-clusters
        var mu = _micro(r, k)
        var state = whole(mu, MU_STATE)
        if state == MT_FREE:
            continue
        var least = r[unsafe_offset=MS_LEAST]
        if state == MT_OUTLIER:
            var age = dsub(time, mu[unsafe_offset=MU_BORN])
            least = ddiv(dsub(D64_ONE, _fade(r, dadd(age, period))), dsub(D64_ONE, _fade(r, period)))
        if dlt(dmul(mu[unsafe_offset=MU_WEIGHT], _fade(r, dsub(time, mu[unsafe_offset=MU_TIME]))), least):
            put_whole(mu, MU_STATE, MT_FREE)


@always_inline
def _room_found(r: WordP, q: Int, time: D64) -> Int:
    """A free place, the lowest; where there is none that of the faintest outlier, or of the faintest of all where there is no outlier."""
    var best = -1
    var faintest = D64_INF
    var outlier = False
    for k in range(q):  # the micro-clusters
        var mu = _micro(r, k)
        var state = whole(mu, MU_STATE)
        if state == MT_FREE:
            return k
        var n = dmul(mu[unsafe_offset=MU_WEIGHT], _fade(r, dsub(time, mu[unsafe_offset=MU_TIME])))
        var is_outlier = state == MT_OUTLIER
        if best < 0 or (is_outlier and not outlier) or (is_outlier == outlier and dlt(n, faintest)):
            best = k
            faintest = n
            outlier = is_outlier
    return best


@always_inline
def _denstream_row(r: WordP, x: WordP, d: Int, q: Int, rows: Int) -> Int:
    """One row; where it went."""
    var speed = whole(r, MS_SPEED)
    var unit = rows // speed
    var time = dfrom_int(unit)
    if rows > 0 and rows % speed == 0 and unit % whole(r, MS_PERIOD) == 0:
        _faint_dropped(r, q, time)
    var k = _nearest(r, x, d, q, MT_HELD, -1)
    if _taken_within(r, k, x, d, time):
        return k
    k = _nearest(r, x, d, q, MT_OUTLIER, -1)
    if _taken_within(r, k, x, d, time):
        if dgt(_micro(r, k)[unsafe_offset=MU_WEIGHT], r[unsafe_offset=MS_LEAST]):
            put_whole(_micro(r, k), MU_STATE, MT_HELD)
        return k
    k = _room_found(r, q, time)
    _begun(_micro(r, k), x, d, MT_OUTLIER, time)
    return k


# ---------------------------------------------------------------- the launches


@always_inline
def micro_learned(r: WordP, xs: WordP, n: Int, told: WordP):
    """SC_MICRO_LEARN. n rows, in order, into the record; where each went, plain integers."""
    var d = whole(r, MS_D)
    var q = whole(r, MS_Q)
    var clustream = whole(r, MS_KIND) == MK_CLUSTREAM
    var behind = rows_behind(r, MS_ROWS, MS_ROWS_HIGH)
    for i in range(n):  # the rows, in order (module note)
        var x = xs.unsafe_offset(i * d)
        put_place(told, i, _clustream_row(r, x, d, q, behind + i) if clustream else _denstream_row(r, x, d, q, behind + i))
    put_rows_behind(r, MS_ROWS, MS_ROWS_HIGH, behind + n)


@always_inline
def micro_of_row(r: WordP, xs: WordP, row: Int) -> Int:
    """SC_MICRO_NEAREST. The micro-cluster whose centre is nearest to a row; a DenStream's potential ones are asked first. 0 where there is none."""
    var d = whole(r, MS_D)
    var q = whole(r, MS_Q)
    var x = xs.unsafe_offset(row * d)
    var k = _nearest(r, x, d, q, MT_HELD, -1)
    if k < 0:
        k = _nearest(r, x, d, q, MT_FREE, -1)
    return max(k, 0)


@always_inline
def micro_told(r: WordP, k: Int, centres: WordP, weights: WordP, radii: WordP, kinds: WordP):
    """SC_MICRO_TELL. Micro-cluster k: its centre, its weight by now, its radius and what it is; 0 everywhere at a free place."""
    var d = whole(r, MS_D)
    var mu = _micro(r, k)
    var state = whole(mu, MU_STATE)
    var held = state != MT_FREE
    for f in range(d):  # the features
        centres[unsafe_offset=k * d + f] = mu[unsafe_offset=MU_HEAD + f] if held else D64_ZERO
    var n = mu[unsafe_offset=MU_WEIGHT]
    radii[unsafe_offset=k] = dsqrt(ddiv(mu[unsafe_offset=MU_SPREAD], n)) if held else D64_ZERO
    if held and whole(r, MS_KIND) == MK_DENSTREAM:
        var now = dfrom_int((rows_behind(r, MS_ROWS, MS_ROWS_HIGH) - 1) // whole(r, MS_SPEED))
        n = dmul(n, _fade(r, dsub(now, mu[unsafe_offset=MU_TIME])))
    weights[unsafe_offset=k] = n if held else D64_ZERO
    put_place(kinds, k, state)
