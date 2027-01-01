# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MICRO-CLUSTERS OF A STREAM: the online step of CluStream and of DenStream, a record of at most q summaries of rows that lay close together, and
what is laid out of them for the clustering that follows (THE GROUPS below): that one is the library's own KMeans or DBSCAN (streaming/macro.mojo).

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
              With n_samples_init = N the first N rows wait in the record, behind the micro-clusters, and begin it together: each of them in turn
              that is not taken yet and has more than beta mu rows that are not within epsilon of it, itself among them, makes a potential
              micro-cluster of these; the rows that are left over are forgotten.

THE GROUPS, asked at any time. CluStream: k-means of the centres by their weights, as they are, or (time_gap) as they were at the last row whose number
it divides, a picture that stands in the record behind the micro-clusters. DenStream: a potential micro-cluster of a weight above mu is a core one; core
ones within 2 epsilon of each other are of one group, which is DBSCAN of the core ones alone with one point a neighbourhood; another potential one is of
the group of the nearest core one within 2 epsilon, and else of none, as the outliers are.

A summary is a weight, a centre and the sum of squared distances from it, folded a row at a time (Welford); fading scales the weight and the sum and
leaves the centre. SERIAL BY NATURE: where a row goes depends on what the rows before it left, so one unit takes the rows in their order, and a batch
leaves the same bits as its rows one by one. The rows that are only asked for their nearest micro-cluster are side by side, and so are the distances
of the rows that wait, each from all of them. No allocation, no state
outside the record."""
from std.bit import count_trailing_zeros, pop_count

from core.d64_words import (
    D64, D64_INF, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, dexp, dfrom_int, dgt, dle, dlt, dmul, dneg, dsqrt, dsub,
)
from core.special_d64 import sd_ndtri
from optimize.word_column import WordP
from streaming.words import TH_HEAD, put_place, put_rows_behind, put_whole, rows_behind, whole

#: the record's mark and version: 23283 was one without the groups' settings, whose waiting rows did not say where they went, and is refused
comptime MICRO_MAGIC = 23293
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
comptime MS_GROUPS = 13    # n_macro_clusters
comptime MS_SEED_LOW = 14  # of its k-means (`seed_of`)
comptime MS_SEED_HIGH = 15
comptime MS_GAP = 16       # time_gap; 0: none
comptime MS_INIT = 17      # n_samples_init; 0: none
comptime MS_MU = 18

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

#: in the place of a micro-cluster or a group: -1 as an answer's int64
comptime NO_GROUP = ~UInt64(0)


def micro_words(d: Int, q: Int) -> Int:
    """A record's head and its micro-clusters."""
    return TH_HEAD + q * (MU_HEAD + d)


def micro_behind(d: Int, q: Int, gap: Int, init: Int) -> Int:
    """What stands behind them: a picture of them, or the first rows, each behind a word that says whether it is taken."""
    return (q * (MU_HEAD + d) if gap > 0 else 0) + init * (d + 1)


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


@always_inline
def _waits(r: WordP, x: WordP, d: Int, q: Int, at: Int):
    """Row `at` of the first ones: it waits in the record."""
    var own = r.unsafe_offset(TH_HEAD + q * (MU_HEAD + d) + at * (d + 1))
    for f in range(d):  # the features
        own[unsafe_offset=1 + f] = x[unsafe_offset=f]


#: the rows one word of the neighbours says of: a 32-bit count of bits is one every column has
comptime NEAR_ROWS = 32


@always_inline
def near_words(init: Int) -> Int:
    """The words that say which of `init` rows lie near one of them, a bit a row."""
    return (init + NEAR_ROWS - 1) // NEAR_ROWS


@always_inline
def micro_near(r: WordP, i: Int, near: WordP):
    """SC_MICRO_NEAR. Which of the rows that waited lie within epsilon of row i of them, to its words of `near`."""
    var d = whole(r, MS_D)
    var init = whole(r, MS_INIT)
    var rows = r.unsafe_offset(TH_HEAD + whole(r, MS_Q) * (MU_HEAD + d))
    var own = rows.unsafe_offset(i * (d + 1) + 1)
    var epsilon = r[unsafe_offset=MS_EPSILON]
    var most = dmul(epsilon, epsilon)
    var each = near_words(init)
    for at in range(each):  # the words
        var bits = UInt64(0)
        for j in range(at * NEAR_ROWS, min((at + 1) * NEAR_ROWS, init)):  # the rows of the word
            if dle(_apart(own, rows.unsafe_offset(j * (d + 1) + 1), d), most):
                bits |= UInt64(1) << UInt64(j - at * NEAR_ROWS)
        near[unsafe_offset=i * each + at] = bits


@always_inline
def micro_first(r: WordP, near: WordP):
    """SC_MICRO_FIRST. The micro-clusters of the rows that waited (module note), by what `near` says of them; behind it a bit a row that is not taken
    yet. The word before a row then says where it went: 1 + its micro-cluster, -1 where that one had to make room for a later one, 0 for none. SERIAL:
    what a row finds around it depends on what the ones before it took."""
    var d = whole(r, MS_D)
    var q = whole(r, MS_Q)
    var init = whole(r, MS_INIT)
    var time = dfrom_int((init - 1) // whole(r, MS_SPEED))
    var rows = r.unsafe_offset(TH_HEAD + q * (MU_HEAD + d))
    var each = near_words(init)
    var free = near.unsafe_offset(init * each)
    for at in range(each):  # the words: no row is taken
        free[unsafe_offset=at] = (UInt64(1) << UInt64(min(init - at * NEAR_ROWS, NEAR_ROWS))) - UInt64(1)
    for i in range(init):  # the rows that waited, in order
        var bit = UInt64(1) << UInt64(i % NEAR_ROWS)
        if (free[unsafe_offset=i // NEAR_ROWS] & bit) == UInt64(0):
            continue
        var its = near.unsafe_offset(i * each)
        var around = 0
        for at in range(each):  # those near it that are not taken, itself among them
            around += Int(pop_count((its[unsafe_offset=at] & free[unsafe_offset=at]).cast[DType.uint32]()))
        if not dgt(dfrom_int(around), r[unsafe_offset=MS_LEAST]):
            continue
        var k = _room_found(r, q, time)
        var mu = _micro(r, k)
        if whole(mu, MU_STATE) != MT_FREE:
            for j in range(init):  # the rows of the one that makes room
                if whole(rows, j * (d + 1)) == 1 + k:
                    put_whole(rows, j * (d + 1), -1)
        _begun(mu, rows.unsafe_offset(i * (d + 1) + 1), d, MT_HELD, time)
        put_whole(rows, i * (d + 1), 1 + k)
        free[unsafe_offset=i // NEAR_ROWS] = free[unsafe_offset=i // NEAR_ROWS] & ~bit
        for at in range(each):  # the words
            var left = its[unsafe_offset=at] & free[unsafe_offset=at]
            free[unsafe_offset=at] = free[unsafe_offset=at] & ~left
            while left != UInt64(0):  # its neighbours, in order
                var j = at * NEAR_ROWS + Int(count_trailing_zeros(left.cast[DType.uint32]()))
                left &= left - UInt64(1)
                _joined_to(mu, D64_ONE, D64_ZERO, rows.unsafe_offset(j * (d + 1) + 1), d)
                put_whole(rows, j * (d + 1), 1 + k)


# ---------------------------------------------------------------- the launches


@always_inline
def micro_learned(r: WordP, xs: WordP, n: Int, told: WordP):
    """SC_MICRO_LEARN. n rows, in order, into the record; where each went, plain integers (-1: it waits). Behind the last row that waits the driver
    asks for the micro-clusters of them all (SC_MICRO_NEAR, SC_MICRO_FIRST) before it goes on."""
    var d = whole(r, MS_D)
    var q = whole(r, MS_Q)
    var clustream = whole(r, MS_KIND) == MK_CLUSTREAM
    var behind = rows_behind(r, MS_ROWS, MS_ROWS_HIGH)
    var init = whole(r, MS_INIT)
    var i = 0
    while i < n and behind + i < init:  # the rows that wait
        _waits(r, xs.unsafe_offset(i * d), d, q, behind + i)
        told[unsafe_offset=i] = NO_GROUP
        i += 1
    var gap = whole(r, MS_GAP)
    while i < n:  # the stretches between two pictures: one where none is taken
        var upto = n if gap == 0 else min(n, i + gap - (behind + i) % gap)
        for j in range(i, upto):  # the rows, in order (module note)
            var x = xs.unsafe_offset(j * d)
            put_place(told, j, _clustream_row(r, x, d, q, behind + j) if clustream else _denstream_row(r, x, d, q, behind + j))
        if gap > 0 and (behind + upto) % gap == 0:
            var held = q * (MU_HEAD + d)
            for k in range(held):  # the micro-clusters' words
                r[unsafe_offset=TH_HEAD + held + k] = r[unsafe_offset=TH_HEAD + k]
        i = upto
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
    radii[unsafe_offset=k] = dsqrt(ddiv(mu[unsafe_offset=MU_SPREAD], mu[unsafe_offset=MU_WEIGHT])) if held else D64_ZERO
    weights[unsafe_offset=k] = _weight_now(r, mu)
    put_place(kinds, k, state)


@always_inline
def left_now(r: WordP, mu: WordP) -> D64:
    """What is left by the last row of the weight a micro-cluster's words hold: 1 of a CluStream's, which does not fade."""
    if whole(r, MS_KIND) != MK_DENSTREAM:
        return D64_ONE
    var now = dfrom_int((rows_behind(r, MS_ROWS, MS_ROWS_HIGH) - 1) // whole(r, MS_SPEED))
    return _fade(r, dsub(now, mu[unsafe_offset=MU_TIME]))


@always_inline
def _weight_now(r: WordP, mu: WordP) -> D64:
    """The weight of a micro-cluster, a DenStream's faded to the last row; 0 at a free place."""
    if whole(mu, MU_STATE) == MT_FREE:
        return D64_ZERO
    return dmul(mu[unsafe_offset=MU_WEIGHT], left_now(r, mu))


# ---------------------------------------------------------------- the groups (streaming/macro.mojo)


@always_inline
def _is_point(r: WordP, mu: WordP) -> Bool:
    """Whether a micro-cluster is a point of the clustering that follows: a CluStream's, or a core one."""
    if whole(r, MS_KIND) == MK_CLUSTREAM:
        return whole(mu, MU_STATE) != MT_FREE
    return whole(mu, MU_STATE) == MT_HELD and dgt(_weight_now(r, mu), r[unsafe_offset=MS_MU])


@always_inline
def micro_restored(u: Int, r: WordP):
    """SC_MACRO_PICTURE. Word u of the picture in the place of the micro-clusters'."""
    r[unsafe_offset=TH_HEAD + u] = r[unsafe_offset=TH_HEAD + whole(r, MS_Q) * (MU_HEAD + whole(r, MS_D)) + u]


@always_inline
def micro_packed(r: WordP, k: Int, points: WordP, weights: WordP, ranks: WordP):
    """SC_MACRO_PACK. Micro-cluster k, where it is a point, behind the points before it: its centre and its weight, and 1 + its rank to `ranks` + k (0: it
    is none)."""
    var mu = _micro(r, k)
    put_place(ranks, k, 0)
    if not _is_point(r, mu):
        return
    var rank = 0
    for l in range(k):  # the micro-clusters before it
        if _is_point(r, _micro(r, l)):
            rank += 1
    var d = whole(r, MS_D)
    for f in range(d):  # the features
        points[unsafe_offset=rank * d + f] = mu[unsafe_offset=MU_HEAD + f]
    weights[unsafe_offset=rank] = _weight_now(r, mu)
    put_place(ranks, k, 1 + rank)


@always_inline
def micro_points(ranks: WordP, q: Int, to: WordP):
    """SC_MACRO_COUNT. How many points there are: the largest of `ranks`."""
    var most = 0
    for k in range(q):  # the micro-clusters
        most = max(most, Int(ranks[unsafe_offset=k]))
    put_place(to, 0, most)


@always_inline
def micro_grouped(r: WordP, k: Int, ranks: WordP, labels: WordP, to: WordP):
    """SC_MACRO_LABEL. The group of micro-cluster k, by the points' `labels`: a point's own; of another potential one that of the nearest point within 2
    epsilon; -1: none."""
    var rank = Int(ranks[unsafe_offset=k])
    if rank > 0:
        to[unsafe_offset=k] = labels[unsafe_offset=rank - 1]
        return
    to[unsafe_offset=k] = NO_GROUP
    var mu = _micro(r, k)
    if whole(r, MS_KIND) == MK_CLUSTREAM or whole(mu, MU_STATE) != MT_HELD:
        return
    var d = whole(r, MS_D)
    var reach = dmul(D64_TWO, r[unsafe_offset=MS_EPSILON])
    var least = dmul(reach, reach)
    for l in range(whole(r, MS_Q)):  # the points, the first of equally near ones
        var other = Int(ranks[unsafe_offset=l])
        if other == 0:
            continue
        var e = _apart(_micro(r, l).unsafe_offset(MU_HEAD), mu.unsafe_offset(MU_HEAD), d)
        if dlt(e, least) or (dle(e, least) and to[unsafe_offset=k] == NO_GROUP):
            least = e
            to[unsafe_offset=k] = labels[unsafe_offset=other - 1]


@always_inline
def group_told(r: WordP, g: Int, groups: WordP, centres: WordP, weights: WordP):
    """SC_MACRO_TELL. Group g: the mean of its micro-clusters' centres by their weights, and the sum of these."""
    var d = whole(r, MS_D)
    var q = whole(r, MS_Q)
    var total = D64_ZERO
    for f in range(d):  # the features
        centres[unsafe_offset=g * d + f] = D64_ZERO
    for k in range(q):  # the micro-clusters
        if Int(groups[unsafe_offset=k]) != g:
            continue
        var mu = _micro(r, k)
        var n = _weight_now(r, mu)
        total = dadd(total, n)
        for f in range(d):  # the features
            centres[unsafe_offset=g * d + f] = dadd(centres[unsafe_offset=g * d + f], dmul(n, mu[unsafe_offset=MU_HEAD + f]))
    weights[unsafe_offset=g] = total
    if not dgt(total, D64_ZERO):
        return  # (k-means of fewer places than groups leaves one without a micro-cluster)
    for f in range(d):  # the features
        centres[unsafe_offset=g * d + f] = ddiv(centres[unsafe_offset=g * d + f], total)


@always_inline
def group_of_row(r: WordP, xs: WordP, row: Int, groups: WordP, to: WordP):
    """SC_MACRO_NEAREST. The group of the micro-cluster that is nearest to a row (`micro_of_row`); -1: none."""
    to[unsafe_offset=row] = groups[unsafe_offset=micro_of_row(r, xs, row)]
