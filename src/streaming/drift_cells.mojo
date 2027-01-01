# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DRIFT DETECTORS AND THE RUNNING QUANTILE, one value at a time: each `*_fold` takes one value into a record (streaming/words.mojo) and says
whether the stream changed there. A host task's turn and a device thread run the same ones; the trees of streaming/tree_cells.mojo call `adwin_fold`.

SERIAL BY NATURE, AND WHAT IS NOT. What a detector holds after a value decides what the next value is compared with, and a change empties it, so the
values of one stream are folded in their order by one unit. The streams are independent, a unit each: that is the parallel axis.

  ADWIN         A. Bifet and R. Gavalda, Learning from Time-Changing Data with Adaptive Windowing, SDM 2007: the window is a list of buckets, at most
                `max_buckets` of each size 2^l, and is cut from its oldest end while two parts of it differ by more than
                    sqrt(2 m v ln(2 ln(W) / delta)) + 2/3 m ln(2 ln(W) / delta),   m = 1 / (n0 - least + 1) + 1 / (n1 - least + 1),
                v the window's variance, W its width, n0 and n1 the parts' sizes. What is left of the window is kept.
  DDM           J. Gama, P. Medas, G. Castillo and P. Rodrigues, Learning with Drift Detection, SBIA 2004: p + s against the least p + s.
  EDDM          M. Baena-Garcia et al., Early Drift Detection Method, 2006: the mean and the deviation of the distance between two errors. The
                paper decides once 30 ERRORS have come, which estimate the law of the distances: warm_start counts errors, and the largest
                value is looked for among those estimates, from the warm_start-th error on.
  Page-Hinkley  E. S. Page, Continuous Inspection Schemes, 1954, with a fading factor.
  KSWIN         C. Raab, M. Heusinger and F.-M. Schleif, Reactive Soft Prototype Computing for Concept Drift Streams, 2020: the newest values of the
                window against as many drawn from the older ones, by the distance of Kolmogorov and Smirnov.
  the quantile  R. Jain and I. Chlamtac, The P^2 Algorithm for Dynamic Calculation of Quantiles and Histograms Without Storing Observations, 1985.

All but ADWIN begin again with the value after a change. No allocation, no state outside the record."""
from core.d64_words import (
    D64, D64_INF, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dge, dgt, dle, dlog, dlt, dmax, dmul, dsqrt, dsub,
    dto_int,
)
from optimize.word_column import WordP
from randstreams.stream import rs_permutation_half, rs_permutation_walk, rs_stream
from streaming.words import (
    AD_BUCKETS, AD_CLOCK, AD_COUNTS, AD_DELTA, AD_GRACE, AD_LEAST, AD_LEVELS, AD_MOST, AD_TICK, AD_TOTAL, AD_USED, AD_VARIANCE, AD_WIDTH, DD_DRIFT_AT, DD_N,
    DD_P, DD_P_LEAST, DD_SUM_LEAST, DD_S_LEAST, DD_WARM, DD_WARN_AT, DK_ADWIN, DK_DDM, DK_EDDM, DK_KSWIN, DK_PAGE_HINKLEY, DK_QUANTILE, DT_DRIFT,
    DT_FOUND, DT_WARN, ED_ALPHA, ED_BETA, ED_ERRORS, ED_LARGEST, ED_LAST, ED_MEAN, ED_N, ED_SQUARES, ED_WARM, KW_CRITICAL, KW_DISTANCE, KW_FILL, KW_FIRST,
    KW_RING, KW_ROWS, KW_ROWS_HIGH, KW_SEED_HIGH, KW_SEED_LOW, KW_STAT, KW_WINDOW, PH_ALPHA, PH_DELTA, PH_DOWN, PH_DOWN_MOST, PH_LEAST, PH_MEAN, PH_MODE,
    PH_N, PH_THRESHOLD, PH_UP, PH_UP_LEAST, QT_HEIGHT, QT_LEN, QT_N, QT_PLACE, QT_Q, QT_WANTED, adwin_words, put_place, put_rows_behind, put_whole,
    rows_behind, seed_of, whole,
)

comptime _THREE = UInt64(0x4008000000000000)


# ---------------------------------------------------------------- ADWIN


@always_inline
def adwin_begin(r: WordP, delta: D64, clock: Int, most: Int, least: Int, grace: Int):
    """An empty window; the words before AD_DELTA are its owner's."""
    for k in range(AD_DELTA, adwin_words(most)):  # the record
        r[unsafe_offset=k] = D64_ZERO
    r[unsafe_offset=AD_DELTA] = delta
    put_whole(r, AD_CLOCK, clock)
    put_whole(r, AD_MOST, most)
    put_whole(r, AD_LEAST, least)
    put_whole(r, AD_GRACE, grace)
    put_whole(r, AD_USED, 1)


@always_inline
def adwin_mean(r: WordP) -> D64:
    """The mean of the window, 0 of an empty one."""
    var width = whole(r, AD_WIDTH)
    return ddiv(r[unsafe_offset=AD_TOTAL], dfrom_int(width)) if width > 0 else D64_ZERO


@always_inline
def _between(n: D64, m: D64, of_n: D64, of_m: D64) -> D64:
    """n m / (n + m) times the square of the difference of the means of two parts with these totals."""
    var e = dsub(ddiv(of_n, n), ddiv(of_m, m))
    return ddiv(dmul(dmul(n, m), dmul(e, e)), dadd(n, m))


@always_inline
def _adwin_forget(r: WordP):
    """The oldest bucket leaves the window."""
    var used = whole(r, AD_USED)
    var l = used - 1
    var count = whole(r, AD_COUNTS + l)
    var row = r.unsafe_offset(AD_BUCKETS + 2 * l * (whole(r, AD_MOST) + 1))
    var size = 1 << l
    var left = whole(r, AD_WIDTH) - size
    var total = dsub(r[unsafe_offset=AD_TOTAL], row[unsafe_offset=0])
    var variance = D64_ZERO
    if left > 0:
        var apart = _between(dfrom_int(size), dfrom_int(left), row[unsafe_offset=0], total)
        variance = dmax(dsub(r[unsafe_offset=AD_VARIANCE], dadd(row[unsafe_offset=1], apart)), D64_ZERO)
    else:
        total = D64_ZERO
    put_whole(r, AD_WIDTH, left)
    r[unsafe_offset=AD_TOTAL] = total
    r[unsafe_offset=AD_VARIANCE] = variance
    for k in range(2 * (count - 1)):  # the level's other buckets
        row[unsafe_offset=k] = row[unsafe_offset=k + 2]
    put_whole(r, AD_COUNTS + l, count - 1)
    while used > 1 and whole(r, AD_COUNTS + used - 1) == 0:  # the levels that are empty now
        used -= 1
    put_whole(r, AD_USED, used)


@always_inline
def _adwin_take(r: WordP, x: D64):
    """x as a bucket of one; a level of more than AD_MOST buckets hands its two oldest on as one of twice the size."""
    var most = whole(r, AD_MOST)
    var width = whole(r, AD_WIDTH) + 1
    if width > 1:
        r[unsafe_offset=AD_VARIANCE] = dadd(r[unsafe_offset=AD_VARIANCE], _between(D64_ONE, dfrom_int(width - 1), x, r[unsafe_offset=AD_TOTAL]))
    r[unsafe_offset=AD_TOTAL] = dadd(r[unsafe_offset=AD_TOTAL], x)
    put_whole(r, AD_WIDTH, width)
    var value = x
    var squares = D64_ZERO
    var l = 0
    while True:  # the levels that are full
        var count = whole(r, AD_COUNTS + l)
        var row = r.unsafe_offset(AD_BUCKETS + 2 * l * (most + 1))
        row[unsafe_offset=2 * count] = value
        row[unsafe_offset=2 * count + 1] = squares
        put_whole(r, AD_COUNTS + l, count + 1)
        if l + 1 > whole(r, AD_USED):
            put_whole(r, AD_USED, l + 1)
        if count + 1 <= most:
            return
        if l == AD_LEVELS - 1:
            _adwin_forget(r)  # (a window of most 2^24 values holds no more: its oldest ones go)
            return
        var size = dfrom_int(1 << l)
        value = dadd(row[unsafe_offset=0], row[unsafe_offset=2])
        squares = dadd(dadd(row[unsafe_offset=1], row[unsafe_offset=3]), _between(size, size, row[unsafe_offset=0], row[unsafe_offset=2]))
        for k in range(2 * (count - 1)):  # the level's other buckets
            row[unsafe_offset=k] = row[unsafe_offset=k + 4]
        put_whole(r, AD_COUNTS + l, count - 1)
        l += 1


@always_inline
def _adwin_parts_differ(r: WordP) -> Bool:
    """Whether the window falls into an older and a newer part, between two buckets, whose means differ by more than the bound."""
    var most = whole(r, AD_MOST)
    var least = whole(r, AD_LEAST)
    var width = whole(r, AD_WIDTH)
    var spread = ddiv(r[unsafe_offset=AD_VARIANCE], dfrom_int(width))
    var log_term = dlog(ddiv(dmul(D64_TWO, dlog(dfrom_int(width))), r[unsafe_offset=AD_DELTA]))
    var n0 = 0
    var older = D64_ZERO
    var newer = r[unsafe_offset=AD_TOTAL]
    for back in range(whole(r, AD_USED)):  # the levels, the oldest first
        var l = whole(r, AD_USED) - 1 - back
        var row = r.unsafe_offset(AD_BUCKETS + 2 * l * (most + 1))
        for k in range(whole(r, AD_COUNTS + l)):  # its buckets, the oldest first
            n0 += 1 << l
            var n1 = width - n0
            older = dadd(older, row[unsafe_offset=2 * k])
            newer = dsub(newer, row[unsafe_offset=2 * k])
            if n0 < least or n1 < least or n1 < 1:
                continue
            var m = dadd(ddiv(D64_ONE, dfrom_int(n0 - least + 1)), ddiv(D64_ONE, dfrom_int(n1 - least + 1)))
            var bound = dadd(dsqrt(dmul(dmul(dmul(D64_TWO, m), spread), log_term)), dmul(ddiv(D64_TWO, _THREE), dmul(m, log_term)))
            if dgt(dabs(dsub(ddiv(older, dfrom_int(n0)), ddiv(newer, dfrom_int(n1)))), bound):
                return True
    return False


@always_inline
def adwin_fold(r: WordP, x: D64) -> Bool:
    """One value into the window; True where it was cut."""
    _adwin_take(r, x)
    var tick = whole(r, AD_TICK) + 1
    put_whole(r, AD_TICK, tick)
    if tick % whole(r, AD_CLOCK) != 0 or whole(r, AD_WIDTH) <= whole(r, AD_GRACE):
        return False
    var cut = False
    while whole(r, AD_WIDTH) > 1 and _adwin_parts_differ(r):  # a bucket less each time
        _adwin_forget(r)
        cut = True
    return cut


@always_inline
def adwin_pulled(r: WordP, x: D64, behind: Int, in_mean: D64, in_total: D64, in_variance: D64) -> D64:
    """The gradient in a value with `behind` values after it, of a number whose gradients in the window's mean, total and variance (its sum of
    squares) are given; `r` the window after them all. Which values are still in it is a decision: 0 for one that is not."""
    var width = whole(r, AD_WIDTH)
    if behind >= width:
        return D64_ZERO
    var off = dsub(x, adwin_mean(r))
    return dadd(dadd(ddiv(in_mean, dfrom_int(width)), in_total), dmul(in_variance, dmul(D64_TWO, off)))


# ---------------------------------------------------------------- the errors' detectors


@always_inline
def ddm_fold(r: WordP, x: D64):
    """One 0 or 1 (1 an error)."""
    if whole(r, DT_DRIFT) != 0:
        r[unsafe_offset=DD_N] = D64_ZERO
        r[unsafe_offset=DD_P] = D64_ZERO
        r[unsafe_offset=DD_P_LEAST] = D64_INF
        r[unsafe_offset=DD_S_LEAST] = D64_INF
        r[unsafe_offset=DD_SUM_LEAST] = D64_INF
    r[unsafe_offset=DT_DRIFT] = D64_ZERO
    r[unsafe_offset=DT_WARN] = D64_ZERO
    var n = whole(r, DD_N) + 1
    put_whole(r, DD_N, n)
    var p = dadd(r[unsafe_offset=DD_P], ddiv(dsub(x, r[unsafe_offset=DD_P]), dfrom_int(n)))
    r[unsafe_offset=DD_P] = p
    if n <= whole(r, DD_WARM):
        return
    var s = dsqrt(dmax(ddiv(dmul(p, dsub(D64_ONE, p)), dfrom_int(n)), D64_ZERO))
    var both = dadd(p, s)
    if dle(both, r[unsafe_offset=DD_SUM_LEAST]):
        r[unsafe_offset=DD_P_LEAST] = p
        r[unsafe_offset=DD_S_LEAST] = s
        r[unsafe_offset=DD_SUM_LEAST] = both
    var low = r[unsafe_offset=DD_P_LEAST]
    var step = r[unsafe_offset=DD_S_LEAST]
    if dgt(both, dadd(low, dmul(r[unsafe_offset=DD_DRIFT_AT], step))):
        r[unsafe_offset=DT_DRIFT] = D64_ONE
    elif dgt(both, dadd(low, dmul(r[unsafe_offset=DD_WARN_AT], step))):
        r[unsafe_offset=DT_WARN] = D64_ONE


@always_inline
def eddm_fold(r: WordP, x: D64):
    """One 0 or 1 (1 an error): the first error's distance is from the beginning."""
    if whole(r, DT_DRIFT) != 0:
        for k in range(ED_N, ED_LARGEST + 1):  # what was counted
            r[unsafe_offset=k] = D64_ZERO
        r[unsafe_offset=DT_WARN] = D64_ZERO
    r[unsafe_offset=DT_DRIFT] = D64_ZERO
    var n = whole(r, ED_N) + 1
    put_whole(r, ED_N, n)
    if deq(x, D64_ZERO):
        return  # (a warning stands until the next error)
    r[unsafe_offset=DT_WARN] = D64_ZERO
    var errors = whole(r, ED_ERRORS) + 1
    put_whole(r, ED_ERRORS, errors)
    var distance = dfrom_int(n - whole(r, ED_LAST))
    put_whole(r, ED_LAST, n)
    var e = dsub(distance, r[unsafe_offset=ED_MEAN])
    var mean = dadd(r[unsafe_offset=ED_MEAN], ddiv(e, dfrom_int(errors)))
    r[unsafe_offset=ED_MEAN] = mean
    var squares = dadd(r[unsafe_offset=ED_SQUARES], dmul(e, dsub(distance, mean)))
    r[unsafe_offset=ED_SQUARES] = squares
    if errors < whole(r, ED_WARM):
        return
    var far = dadd(mean, dmul(D64_TWO, dsqrt(ddiv(squares, dfrom_int(errors)))))
    if dgt(far, r[unsafe_offset=ED_LARGEST]):
        r[unsafe_offset=ED_LARGEST] = far
        return
    var share = ddiv(far, r[unsafe_offset=ED_LARGEST])
    if dlt(share, r[unsafe_offset=ED_BETA]):
        r[unsafe_offset=DT_DRIFT] = D64_ONE
    elif dlt(share, r[unsafe_offset=ED_ALPHA]):
        r[unsafe_offset=DT_WARN] = D64_ONE


# ---------------------------------------------------------------- the values' detectors


@always_inline
def page_hinkley_fold(r: WordP, x: D64):
    """One number: the faded sums of x - mean - delta and x - mean + delta against the least and the largest they had."""
    if whole(r, DT_DRIFT) != 0:
        for k in range(PH_N, PH_DOWN + 1):  # what was summed
            r[unsafe_offset=k] = D64_ZERO
        r[unsafe_offset=PH_UP_LEAST] = D64_INF
        r[unsafe_offset=PH_DOWN_MOST] = D64_NEG_INF
    r[unsafe_offset=DT_DRIFT] = D64_ZERO
    var n = whole(r, PH_N) + 1
    put_whole(r, PH_N, n)
    var mean = dadd(r[unsafe_offset=PH_MEAN], ddiv(dsub(x, r[unsafe_offset=PH_MEAN]), dfrom_int(n)))
    r[unsafe_offset=PH_MEAN] = mean
    var e = dsub(x, mean)
    var fade = r[unsafe_offset=PH_ALPHA]
    var up = dsub(dadd(dmul(fade, r[unsafe_offset=PH_UP]), e), r[unsafe_offset=PH_DELTA])
    var down = dadd(dadd(dmul(fade, r[unsafe_offset=PH_DOWN]), e), r[unsafe_offset=PH_DELTA])
    r[unsafe_offset=PH_UP] = up
    r[unsafe_offset=PH_DOWN] = down
    if dlt(up, r[unsafe_offset=PH_UP_LEAST]):
        r[unsafe_offset=PH_UP_LEAST] = up
    if dgt(down, r[unsafe_offset=PH_DOWN_MOST]):
        r[unsafe_offset=PH_DOWN_MOST] = down
    if n < whole(r, PH_LEAST):
        return
    var mode = whole(r, PH_MODE)
    var level = r[unsafe_offset=PH_THRESHOLD]
    var rose = mode != 2 and dgt(dsub(up, r[unsafe_offset=PH_UP_LEAST]), level)
    var fell = mode != 1 and dgt(dsub(r[unsafe_offset=PH_DOWN_MOST], down), level)
    if rose or fell:
        r[unsafe_offset=DT_DRIFT] = D64_ONE


@always_inline
def kswin_fold(r: WordP, x: D64, stream: Int, own: WordP):
    """One number into the ring of the last `window_size`; where it is full, the newest `stat_size` against as many drawn, none twice, from the older
    ones by stream `stream`'s words at this row. The distance is a whole number of steps of 1 / stat_size. `own`: 2 stat_size words."""
    var window = whole(r, KW_WINDOW)
    var stat = whole(r, KW_STAT)
    var ring = r.unsafe_offset(KW_RING)
    var first = whole(r, KW_FIRST)
    var fill = whole(r, KW_FILL)
    var rows = rows_behind(r, KW_ROWS, KW_ROWS_HIGH)
    put_rows_behind(r, KW_ROWS, KW_ROWS_HIGH, rows + 1)
    r[unsafe_offset=DT_DRIFT] = D64_ZERO
    if fill == window:
        first = (first + 1) % window
        fill -= 1
    ring[unsafe_offset=(first + fill) % window] = x
    fill += 1
    if fill == window:
        var older = window - stat
        var half = rs_permutation_half(UInt64(older))
        var draws = rs_stream(seed_of(r, KW_SEED_LOW, KW_SEED_HIGH), (UInt64(stream) << 32) | (UInt64(rows) & 0xFFFFFFFF))
        for j in range(stat):  # the two samples
            var at = Int(rs_permutation_walk(draws, UInt64(older), half, UInt64(j)))
            own[unsafe_offset=j] = ring[unsafe_offset=(first + at) % window]
            own[unsafe_offset=stat + j] = ring[unsafe_offset=(first + older + j) % window]
        var distance = 0
        for j in range(2 * stat):  # the steps of the two distributions
            var ahead = 0
            var level = own[unsafe_offset=j]
            for k in range(stat):  # how many of each are at most it
                if dle(own[unsafe_offset=k], level):
                    ahead += 1
                if dle(own[unsafe_offset=stat + k], level):
                    ahead -= 1
            distance = max(distance, ahead if ahead > 0 else -ahead)
        put_whole(r, KW_DISTANCE, distance)
        if distance >= whole(r, KW_CRITICAL):
            r[unsafe_offset=DT_DRIFT] = D64_ONE
            first = (first + older) % window  # the newest stat_size values stay
            fill = stat
    put_whole(r, KW_FIRST, first)
    put_whole(r, KW_FILL, fill)


# ---------------------------------------------------------------- the quantile


@always_inline
def _marker_turned(h: WordP, at: WordP, wanted: WordP, k: Int) -> SIMD[DType.uint64, 4]:
    """Where marker k of the three in the middle goes: its height, which way its place moves (1, -1, or 0: it stays), and how the height moves with
    the heights above and below it, u and v: by u of the one above, -v of the one below and 1 - u + v of its own (what a fold does not read)."""
    var e = dsub(wanted[unsafe_offset=k], at[unsafe_offset=k])
    var above = dsub(at[unsafe_offset=k + 1], at[unsafe_offset=k])
    var below = dsub(at[unsafe_offset=k], at[unsafe_offset=k - 1])
    var goes_up = dge(e, D64_ONE) and dgt(above, D64_ONE)
    var goes_down = dle(e, dsub(D64_ZERO, D64_ONE)) and dgt(below, D64_ONE)
    if not goes_up and not goes_down:
        return SIMD[DType.uint64, 4](h[unsafe_offset=k], D64_ZERO, D64_ZERO, D64_ZERO)
    var d = D64_ONE if goes_up else dsub(D64_ZERO, D64_ONE)
    var rise = ddiv(dsub(h[unsafe_offset=k + 1], h[unsafe_offset=k]), above)
    var fall = ddiv(dsub(h[unsafe_offset=k], h[unsafe_offset=k - 1]), below)
    var share = ddiv(d, dadd(above, below))
    var moved = dadd(h[unsafe_offset=k], dmul(share, dadd(dmul(dadd(below, d), rise), dmul(dsub(above, d), fall))))
    if dlt(h[unsafe_offset=k - 1], moved) and dlt(moved, h[unsafe_offset=k + 1]):
        return SIMD[DType.uint64, 4](moved, d, ddiv(dmul(share, dadd(below, d)), above), ddiv(dmul(share, dsub(above, d)), below))
    if goes_up:  # the line
        return SIMD[DType.uint64, 4](dadd(h[unsafe_offset=k], rise), d, ddiv(D64_ONE, above), D64_ZERO)
    return SIMD[DType.uint64, 4](dsub(h[unsafe_offset=k], fall), d, D64_ZERO, dsub(D64_ZERO, ddiv(D64_ONE, below)))


@always_inline
def _marker_cell(h: WordP, x: D64) -> Int:
    """Between which two markers x falls, the outer ones taken as far as they must go: 0 to 3."""
    if dlt(x, h[unsafe_offset=0]):
        return 0
    var cell = 0
    while cell < 3 and dge(x, h[unsafe_offset=cell + 1]):  # four cells
        cell += 1
    return cell


@always_inline
def quantile_pulled(r: WordP, x: D64, bar: WordP) -> D64:
    """The fold of x into the record r, backwards: r is the record BEFORE it, which is used up; `bar`, the gradients of a number in the five heights after
    it, becomes that in the five before it, and the gradient in x is answered. Which cell x fell into and which way each marker went are decisions,
    held: a height that x replaced has the gradient 0, one that moved hands its own on by the slopes of its parabola or its line."""
    var h = r.unsafe_offset(QT_HEIGHT)
    var n = whole(r, QT_N)
    if n < 5:
        var k = n
        while k > 0 and dgt(h[unsafe_offset=k - 1], x):  # where the fold puts it
            k -= 1
        var given = bar[unsafe_offset=k]
        for j in range(k, n):  # the heights it pushed one place up
            bar[unsafe_offset=j] = bar[unsafe_offset=j + 1]
        bar[unsafe_offset=n] = D64_ZERO
        return given
    var outer = -1
    if dlt(x, h[unsafe_offset=0]):
        outer = 0
    elif dge(x, h[unsafe_offset=4]):
        outer = 4
    var slopes = quantile_fold(r, x)
    for back in range(3):  # the three in the middle, the last one first
        var k = 3 - back
        var u = slopes[2 * (k - 1)]
        var v = slopes[2 * (k - 1) + 1]
        var given = bar[unsafe_offset=k]
        bar[unsafe_offset=k + 1] = dadd(bar[unsafe_offset=k + 1], dmul(u, given))
        bar[unsafe_offset=k - 1] = dsub(bar[unsafe_offset=k - 1], dmul(v, given))
        bar[unsafe_offset=k] = dmul(dadd(dsub(D64_ONE, u), v), given)
    if outer < 0:
        return D64_ZERO
    var given = bar[unsafe_offset=outer]
    bar[unsafe_offset=outer] = D64_ZERO
    return given


@always_inline
def quantile_bar(r: WordP, g: D64, bar: WordP):
    """The gradients in the five heights of a number whose gradient in the estimate of r is g."""
    for k in range(5):  # the markers
        bar[unsafe_offset=k] = D64_ZERO
    if whole(r, QT_N) > 0:
        bar[unsafe_offset=_estimate_at(r)] = g


@always_inline
def quantile_back(s: Int, r: WordP, x: WordP, kept: WordP, bar: WordP, to: WordP, first: Int, count: Int, streams: Int, way: Int):
    """SC_QUANTILE_BACK. Stream s's values first .. first + count. `way` 0: in their order, the record as it stands before each of them kept (a QT_LEN
    words a value and stream at `kept`), then folded. 1: from the last to the first, each one's gradient to `to`. The state is the record alone."""
    for i in range(first, first + count):  # the stream's values: serial by nature (module note)
        var j = i if way == 0 else 2 * first + count - 1 - i
        var own = kept.unsafe_offset((j * streams + s) * QT_LEN)
        if way == 0:
            for k in range(QT_LEN):  # the record
                own[unsafe_offset=k] = r[unsafe_offset=k]
            _ = quantile_fold(r, x[unsafe_offset=j * streams + s])
        else:
            to[unsafe_offset=j * streams + s] = quantile_pulled(own, x[unsafe_offset=j * streams + s], bar.unsafe_offset(5 * s))


@always_inline
def quantile_fold(r: WordP, x: D64) -> SIMD[DType.uint64, 8]:
    """One number: the five markers' heights, places and wanted places. Answers u and v of each of the three in the middle (`_marker_turned`)."""
    var h = r.unsafe_offset(QT_HEIGHT)
    var n = whole(r, QT_N)
    var slopes = SIMD[DType.uint64, 8](D64_ZERO)
    put_whole(r, QT_N, n + 1)
    if n < 5:
        var k = n
        while k > 0 and dgt(h[unsafe_offset=k - 1], x):  # the first five, in order
            h[unsafe_offset=k] = h[unsafe_offset=k - 1]
            k -= 1
        h[unsafe_offset=k] = x
        return slopes
    var at = r.unsafe_offset(QT_PLACE)
    var wanted = r.unsafe_offset(QT_WANTED)
    var cell = _marker_cell(h, x)
    if dlt(x, h[unsafe_offset=0]):
        h[unsafe_offset=0] = x
    elif dge(x, h[unsafe_offset=4]):
        h[unsafe_offset=4] = x
    var q = r[unsafe_offset=QT_Q]
    for k in range(5):  # the markers
        if k > cell:
            at[unsafe_offset=k] = dadd(at[unsafe_offset=k], D64_ONE)
        var step = D64_ZERO
        if k == 1:
            step = ddiv(q, D64_TWO)
        elif k == 2:
            step = q
        elif k == 3:
            step = ddiv(dadd(D64_ONE, q), D64_TWO)
        elif k == 4:
            step = D64_ONE
        wanted[unsafe_offset=k] = dadd(wanted[unsafe_offset=k], step)
    for k in range(1, 4):  # the three in the middle
        var turned = _marker_turned(h, at, wanted, k)
        h[unsafe_offset=k] = turned[0]
        at[unsafe_offset=k] = dadd(at[unsafe_offset=k], turned[1])
        slopes[2 * (k - 1)] = turned[2]
        slopes[2 * (k - 1) + 1] = turned[3]
    return slopes


@always_inline
def _estimate_at(r: WordP) -> Int:
    """Which of the five heights is the estimate: the middle one; of fewer than six numbers the one at place floor(q n)."""
    var n = whole(r, QT_N)
    var k = 2
    if n <= 5:
        k = min(dto_int(dmul(r[unsafe_offset=QT_Q], dfrom_int(n))), n - 1)
    return k


@always_inline
def quantile_value(r: WordP) -> D64:
    """The estimate; 0 of no number."""
    if whole(r, QT_N) == 0:
        return D64_ZERO
    return r[unsafe_offset=QT_HEIGHT + _estimate_at(r)]


# ---------------------------------------------------------------- one stream of a launch


@always_inline
def detect_rows[KIND: Int](s: Int, r: WordP, x: WordP, flags: WordP, warnings: WordP, first: Int, count: Int, streams: Int, own: WordP):
    """SC_DETECT. Stream s's values first .. first + count, in order, into its record r; each one's flag, plain integers."""
    for i in range(first, first + count):  # the stream's values: serial by nature (module note)
        var value = x[unsafe_offset=i * streams + s]
        comptime if KIND == DK_ADWIN:
            put_whole(r, DT_DRIFT, 1 if adwin_fold(r, value) else 0)
        elif KIND == DK_DDM:
            ddm_fold(r, value)
        elif KIND == DK_EDDM:
            eddm_fold(r, value)
        elif KIND == DK_PAGE_HINKLEY:
            page_hinkley_fold(r, value)
        elif KIND == DK_KSWIN:
            kswin_fold(r, value, s, own)
        elif KIND == DK_QUANTILE:
            _ = quantile_fold(r, value)
        var drift = whole(r, DT_DRIFT)
        if drift != 0:
            put_whole(r, DT_FOUND, whole(r, DT_FOUND) + 1)
        put_place(flags, i * streams + s, drift)
        put_place(warnings, i * streams + s, whole(r, DT_WARN))
