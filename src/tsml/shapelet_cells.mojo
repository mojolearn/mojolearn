# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF SHAPELETS: short series s_k whose distance to a series x,

    d(x, s) = the least, over the windows of x as long as s, of the mean over its l times of |x_(p + j) - s_j|^2,

is a feature of x (Ye and Keogh 2009). d moves with the numbers of the window where it is least and with the shapelet's, so a classifier
on these features learns the shapelets with its own weights (Grabocka, Schilling, Wistuba and Schmidt-Thieme 2014). A shapelet, like a
series, ends before its trailing rows of NaN. A thread makes one distance, or one number of a gradient. Binary64 words, the same
operations in the same order on the host and on every GPU. No launch, no allocation, no state."""
from core.d64_words import (
    D64, D64_INF, D64_NAN, D64_TWO, D64_ZERO, dadd, ddiv, deq, dexp, dfrom_int, dlog, dlt, dmax, dmul, dsub,
)
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from randstreams.stream import rs_integer_at, rs_stream
from tsml.dp_cells import squared_gap
from tsml.words import (
    HQ_D, HQ_K, HQ_L, HQ_LS, HQ_LX, HQ_S, HQ_T, HQ_WHERE, HQ_X, SH_RUN, TF_SHORT, TK_SH_BACK_S, TK_SH_BACK_X, TK_SH_DRAW, TK_SH_ERROR,
    TK_SH_LOGIT, TK_SH_NEAR, TK_SH_SLOPE,
)


@always_inline
def shapelet_step[KIND: Int, BITS: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """Item t of a step (tsml/words.mojo); each says its numbers. a0 is the description but where said otherwise."""
    comptime if KIND == TK_SH_NEAR:  # series a2 + t // K and shapelet t % K, to word a1 + t; where, to its int
        var s = q.a0
        var count = Int(i.load(s + HQ_K))
        var d = Int(i.load(s + HQ_D))
        var row = t // count
        var k = t - row * count
        var series = q.a2 + row
        var x = Int(i.load(s + HQ_X)) + series * Int(i.load(s + HQ_T)) * d
        var shape = Int(i.load(s + HQ_S)) + k * Int(i.load(s + HQ_L)) * d
        var m = Int(i.load(Int(i.load(s + HQ_LX)) + series))
        var l = Int(i.load(Int(i.load(s + HQ_LS)) + k))
        var least = D64_INF
        var where_ = 0
        if l > m:
            i.raise_to(TF_SHORT, Int32(1))
        for p in range(m - l + 1):  # the windows
            var acc = squared_gap(u, x + p * d, shape, l * d)
            if dlt(acc, least):
                least = acc
                where_ = p
        u.store(q.a1 + t, ddiv(least, dfrom_int(l)))
        i.store(Int(i.load(s + HQ_WHERE)) + t, Int32(where_))
    elif KIND == TK_SH_BACK_S:  # run t % a4 of number t // a4 of the shapelets' gradient, to a1 + t; the distances' at a2, of a3 series
        # from series a5 on
        var s = q.a0
        var count = Int(i.load(s + HQ_K))
        var d = Int(i.load(s + HQ_D))
        var number = t // q.a4
        var run = t - number * q.a4
        var each = Int(i.load(s + HQ_L)) * d
        var k = number // each
        var cell = number - k * each
        var l = Int(i.load(Int(i.load(s + HQ_LS)) + k))
        var acc = D64_ZERO
        if cell < l * d:
            var own = u.load(Int(i.load(s + HQ_S)) + number)
            var wide = Int(i.load(s + HQ_T)) * d
            for n in range(run * SH_RUN, min((run + 1) * SH_RUN, q.a3)):  # the run's series
                var g = u.load(q.a2 + n * count + k)
                if deq(g, D64_ZERO):
                    continue
                var p = Int(i.load(Int(i.load(s + HQ_WHERE)) + n * count + k))
                var x = u.load(Int(i.load(s + HQ_X)) + (q.a5 + n) * wide + p * d + cell)
                acc = dadd(acc, dmul(g, dsub(own, x)))
            acc = ddiv(dmul(D64_TWO, acc), dfrom_int(l))
        u.store(q.a1 + t, acc)
    elif KIND == TK_SH_BACK_X:  # number t of the series' gradient, to a1 + t; the distances' at a2
        var s = q.a0
        var count = Int(i.load(s + HQ_K))
        var d = Int(i.load(s + HQ_D))
        var wide = Int(i.load(s + HQ_T)) * d
        var n = t // wide
        var cell = t - n * wide
        var acc = D64_ZERO
        if cell < Int(i.load(Int(i.load(s + HQ_LX)) + n)) * d:
            var own = u.load(Int(i.load(s + HQ_X)) + t)
            for k in range(count):  # the shapelets
                var g = u.load(q.a2 + n * count + k)
                var at = cell - Int(i.load(Int(i.load(s + HQ_WHERE)) + n * count + k)) * d
                var l = Int(i.load(Int(i.load(s + HQ_LS)) + k))
                if deq(g, D64_ZERO) or at < 0 or at >= l * d:
                    continue
                var gap = dsub(own, u.load(Int(i.load(s + HQ_S)) + k * Int(i.load(s + HQ_L)) * d + at))
                acc = dadd(acc, ddiv(dmul(dmul(D64_TWO, g), gap), dfrom_int(l)))
        u.store(q.a1 + t, acc)
    elif KIND == TK_SH_LOGIT:  # class t % a4 of series t // a4: the distances at a0, rows of a3; the weights at a1, (a3, a4); the biases
        # at a2; to a5
        var row = t // q.a4
        var c = t - row * q.a4
        var acc = u.load(q.a2 + c)
        for k in range(q.a3):  # the shapelets
            acc = dadd(acc, dmul(u.load(q.a0 + row * q.a3 + k), u.load(q.a1 + k * q.a4 + c)))
        u.store(q.a5 + t, acc)
    elif KIND == TK_SH_ERROR:  # row t of the scores at a0, a1 classes: the softmax to a2, less 1 at the label int a3 + t and over the a4
        # rows (bits 1: the softmax itself; 2: the first class of the greatest score alone, to int a2 + t); the row's loss to a5 + t
        var row = q.a0 + t * q.a1
        var top = u.load(row)
        comptime if BITS == 2:
            var best = 0
            for c in range(1, q.a1):  # the classes
                if dlt(top, u.load(row + c)):
                    top = u.load(row + c)
                    best = c
            i.store(q.a2 + t, Int32(best))
            return
        for c in range(1, q.a1):  # the classes
            top = dmax(top, u.load(row + c))
        var total = D64_ZERO
        for c in range(q.a1):  # the classes
            var e = dexp(dsub(u.load(row + c), top))
            u.store(q.a2 + t * q.a1 + c, e)
            total = dadd(total, e)
        for c in range(q.a1):  # the classes
            var at = q.a2 + t * q.a1 + c
            var share = ddiv(u.load(at), total)
            comptime if BITS == 1:
                u.store(at, share)
            else:
                var own = Int(i.load(q.a3 + t)) == c
                u.store(at, ddiv(dsub(share, dfrom_int(1 if own else 0)), dfrom_int(q.a4)))
                if own:
                    u.store(q.a5 + t, dsub(dadd(top, dlog(total)), u.load(row + c)))
    elif KIND == TK_SH_SLOPE:  # run t % a5 of number t // a5 of the weights' gradient, (a3 + 1, a4), the last row the biases'; the
        # distances at a0, the errors at a1, a6 series; to a2
        var number = t // q.a5
        var run = t - number * q.a5
        var k = number // q.a4
        var c = number - k * q.a4
        var acc = D64_ZERO
        for n in range(run * SH_RUN, min((run + 1) * SH_RUN, q.a6)):  # the run's series
            var e = u.load(q.a1 + n * q.a4 + c)
            acc = dadd(acc, e if k == q.a3 else dmul(e, u.load(q.a0 + n * q.a3 + k)))
        u.store(q.a2 + t, acc)
    else:
        comptime assert KIND == TK_SH_DRAW  # shapelet t: a window of one of the a1 series, by stream t of the seed a2; the description's
        # shapelets are written, NaN after the length
        var s = q.a0
        var d = Int(i.load(s + HQ_D))
        var wide = Int(i.load(s + HQ_L))
        var l = Int(i.load(Int(i.load(s + HQ_LS)) + t))
        var draws = rs_stream(UInt64(q.a2), UInt64(t))
        var n = Int(rs_integer_at(draws, UInt64(0), Int64(0), UInt64(q.a1)))
        var m = Int(i.load(Int(i.load(s + HQ_LX)) + n))
        var p = Int(rs_integer_at(draws, UInt64(1), Int64(0), UInt64(max(m - l + 1, 1))))
        var x = Int(i.load(s + HQ_X)) + (n * Int(i.load(s + HQ_T)) + p) * d
        var to = Int(i.load(s + HQ_S)) + t * wide * d
        for k in range(wide * d):  # the shapelet's numbers
            u.store(to + k, u.load(x + k) if k < min(l, m) * d else D64_NAN)
