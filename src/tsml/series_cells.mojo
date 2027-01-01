# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OVER WHOLE SERIES: a series scaled by its own numbers or resampled along straight lines, its padding left out; the nearest
of a row of distances and their vote; the classes of a list of labels; the centers a clustering begins from. Binary64 words, the same
operations in the same order on the host and on every GPU. No launch, no allocation, no state."""
from core.d64_words import (
    D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_ZERO, dadd, ddiv, deq, dfrom_f32, dfrom_int, dgt, dle, dlt, dmax, dmin, dmul, dsqrt,
    dsub, dto_int,
)
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from formats.list_words import OT_FOLD
from formats.sparse_make_body import sort_key
from randstreams.stream import rs_stream, rs_u32_at, rs_unit
from tsml.words import (
    TK_KM_COPY, TK_KM_DRAW, TK_KM_LENGTH, TK_KM_NEAREST, TK_KM_SPREAD, TK_KN_NEAR, TK_KN_VOTE, TK_LB_CODE, TK_LB_KEY, TK_SC_APPLY,
    TK_SC_PAIR, TK_SC_PART, TK_SC_RESIZE, TK_SC_STATS,
)

#: what makes an int32 label a number that is not below 0
comptime _LABEL_ZERO = 2147483648


@always_inline
def series_step[KIND: Int, BITS: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """Item t of a step (tsml/words.mojo); each says its numbers."""
    comptime if KIND == TK_SC_STATS:  # coordinate t % a2 of series t // a2 at a0, (.., a1, a2), lengths at int a3: its mean and deviation
        # to a4 + 2 t (bit 1: its least, and how far its greatest is from it); a spread of 0 is answered 1
        var series = t // q.a2
        var x = q.a0 + series * q.a1 * q.a2 + t - series * q.a2
        var m = Int(i.load(q.a3 + series))
        var from_ = D64_ZERO
        var spread = D64_ZERO
        comptime if BITS == 1:
            var least = D64_INF
            var most = D64_NEG_INF
            for k in range(m):  # the series' times
                least = dmin(least, u.load(x + k * q.a2))
                most = dmax(most, u.load(x + k * q.a2))
            from_ = least
            spread = dsub(most, least)
        else:
            var sum = D64_ZERO
            for k in range(m):  # the series' times
                sum = dadd(sum, u.load(x + k * q.a2))
            from_ = ddiv(sum, dfrom_int(m))
            var squares = D64_ZERO
            for k in range(m):  # the series' times
                var gap = dsub(u.load(x + k * q.a2), from_)
                squares = dadd(squares, dmul(gap, gap))
            spread = dsqrt(ddiv(squares, dfrom_int(m)))
        u.store(q.a4 + 2 * t, from_)
        u.store(q.a4 + 2 * t + 1, D64_ONE if deq(spread, D64_ZERO) else spread)
    elif KIND == TK_SC_APPLY:  # number t of the set at a0, (.., a1, a2), lengths at int a3, its two numbers at a4: (x - first) / second,
        # times the word at a5 and plus the one after it; to a6. Padding stays NaN. Bit 1: a coordinate's two numbers are all series'
        var each = q.a1 * q.a2
        var series = t // each
        var cell = t - series * each
        if cell >= Int(i.load(q.a3 + series)) * q.a2:
            u.store(q.a6 + t, D64_NAN)
            return
        var own = q.a4 + 2 * ((0 if BITS == 1 else series * q.a2) + cell % q.a2)
        var z = ddiv(dsub(u.load(q.a0 + t), u.load(own)), u.load(own + 1))
        u.store(q.a6 + t, dadd(dmul(z, u.load(q.a5)), u.load(q.a5 + 1)))
    elif KIND == TK_SC_RESIZE:  # number t of the answer, (.., a4, a2), at a5, of the set at a0, (.., a1, a2), lengths at int a3
        var each = q.a4 * q.a2
        var series = t // each
        var cell = t - series * each
        var time = cell // q.a2
        var k = cell - time * q.a2
        var m = Int(i.load(q.a3 + series))
        var x = q.a0 + series * q.a1 * q.a2 + k
        var place = D64_ZERO
        if q.a4 > 1:
            place = ddiv(dfrom_int(time * (m - 1)), dfrom_int(q.a4 - 1))
        var low = dto_int(place)
        var a = u.load(x + low * q.a2)
        var b = u.load(x + min(low + 1, m - 1) * q.a2)
        u.store(q.a5 + t, dadd(a, dmul(dsub(b, a), dsub(place, dfrom_int(low)))))
    elif KIND == TK_SC_PART:  # coordinate t // a5 of series t % a5 of the set at a0, (.., a1, a2), lengths at int a3; to a4 + t: its sum
        # (bits 1: its squares about the word a6 + 2 (t // a5); 2: its greatest; 3: the greatest of its numbers negated; 4: its times)
        var k = t // q.a5
        var series = t - k * q.a5
        var m = Int(i.load(q.a3 + series))
        comptime if BITS == 4:
            u.store(q.a4 + t, dfrom_int(m))
        else:
            var x = q.a0 + series * q.a1 * q.a2 + k
            var part = D64_NEG_INF if BITS >= 2 else D64_ZERO
            for j in range(m):  # the series' times
                var v = u.load(x + j * q.a2)
                comptime if BITS == 0:
                    part = dadd(part, v)
                elif BITS == 1:
                    var gap = dsub(v, u.load(q.a6 + 2 * k))
                    part = dadd(part, dmul(gap, gap))
                elif BITS == 2:
                    part = dmax(part, v)
                else:
                    part = dmax(part, dsub(D64_ZERO, v))
            u.store(q.a4 + t, part)
    elif KIND == TK_SC_PAIR:  # coordinate t's two numbers at a2 + 2 t: the sum at a0 + t over the count at a1 to the first (bits 1: the
        # root of the squares at a0 + t over the count to the second; 2: both, its least, negated at a0 + t, and how far its greatest,
        # at a1 + t, is from it); a spread of 0 is answered 1
        comptime if BITS == 0:
            u.store(q.a2 + 2 * t, ddiv(u.load(q.a0 + t), u.load(q.a1)))
        else:
            var spread = D64_ZERO
            comptime if BITS == 1:
                spread = dsqrt(ddiv(u.load(q.a0 + t), u.load(q.a1)))
            else:
                var least = dsub(D64_ZERO, u.load(q.a0 + t))
                u.store(q.a2 + 2 * t, least)
                spread = dsub(u.load(q.a1 + t), least)
            u.store(q.a2 + 2 * t + 1, D64_ONE if deq(spread, D64_ZERO) else spread)
    elif KIND == TK_KN_NEAR:  # row t of the distances at a0, a1 numbers: the a2 least, in order, to a3; their places to int a4
        var row = q.a0 + t * q.a1
        var last = D64_NEG_INF
        var last_at = -1
        for j in range(q.a2):  # the neighbours
            var best = D64_INF
            var which = -1
            for k in range(q.a1):  # the row's numbers: the least after (last, last_at) by value and then by place
                var x = u.load(row + k)
                if dlt(x, last) or (deq(x, last) and k <= last_at):
                    continue
                if which < 0 or dlt(x, best):
                    best = x
                    which = k
            u.store(q.a3 + t * q.a2 + j, best)
            i.store(q.a4 + t * q.a2 + j, Int32(which))
            last = best
            last_at = which
    elif KIND == TK_KN_VOTE:  # query t, its a1 neighbours' distances at a0 and places at int a2, the series' classes at int a3, a4 classes:
        # their shares to a5 + a4 t, the first of the greatest's number to int a6 + t (bit 1: a neighbour weighs 1 / its distance, and
        # one at 0 takes all; where the nearest is at infinity, no alignment being in the band, they all are, and each has one vote)
        var own = t * q.a1
        var to = q.a5 + t * q.a4
        for c in range(q.a4):  # the classes
            u.store(to + c, D64_ZERO)
        var touching = deq(u.load(q.a0 + own), D64_ZERO)  # (they are in order)
        var beyond = deq(u.load(q.a0 + own), D64_INF)
        var total = D64_ZERO
        for j in range(q.a1):  # the neighbours
            var w = D64_ONE
            comptime if BITS == 1:
                var d = u.load(q.a0 + own + j)
                if touching:
                    w = D64_ONE if deq(d, D64_ZERO) else D64_ZERO
                elif not beyond:
                    w = ddiv(D64_ONE, d)
            var c = to + Int(i.load(q.a3 + Int(i.load(q.a2 + own + j))))
            u.store(c, dadd(u.load(c), w))
            total = dadd(total, w)
        var best = 0
        for c in range(q.a4):  # the classes
            u.store(to + c, ddiv(u.load(to + c), total))
            if dgt(u.load(to + c), u.load(to + best)):
                best = c
        i.store(q.a6 + t, Int32(best))
    elif KIND == TK_KM_DRAW:  # a place of the a1 weights at a0 by their runs' sums at a2, draw a4 of stream 0 of the seed a3; to int a5
        var runs = (q.a1 + OT_FOLD - 1) // OT_FOLD
        var total = D64_ZERO
        for k in range(runs):  # the runs
            total = dadd(total, u.load(q.a2 + k))
        var share = dfrom_f32(rs_unit(rs_u32_at(rs_stream(UInt64(q.a3), UInt64(0)), UInt64(q.a4))))
        var place = 0
        if not dgt(total, D64_ZERO):  # every series is a center already: any of them
            place = min(dto_int(dmul(share, dfrom_int(q.a1))), q.a1 - 1)
        else:
            var left = dmul(share, total)
            var run = 0
            while run < runs - 1 and dle(u.load(q.a2 + run), left):  # the runs before the place
                left = dsub(left, u.load(q.a2 + run))
                run += 1
            place = run * OT_FOLD
            var end = min(place + OT_FOLD, q.a1)
            var kept = place
            while place < end:  # the run's weights
                var w = u.load(q.a0 + place)
                if dgt(w, D64_ZERO):
                    kept = place
                    if dlt(left, w):
                        break
                left = dsub(left, w)
                place += 1
            place = kept
        i.store(q.a5, Int32(place))
    elif KIND == TK_KM_NEAREST:  # series t: the lesser of the word at a0 and the square of the word at a1; bit 1: the word itself, not
        # below 0
        var d = u.load(q.a1 + t)
        comptime if BITS == 1:
            d = dmax(d, D64_ZERO)
        else:
            d = dmul(d, d)
        u.store(q.a0 + t, dmin(u.load(q.a0 + t), d))
    elif KIND == TK_KM_COPY:  # number t of the center at a1, a2 numbers, of the series int a3 names at a0
        u.store(q.a1 + t, u.load(q.a0 + Int(i.load(q.a3)) * q.a2 + t))
    elif KIND == TK_KM_LENGTH:  # int a1 + t: of the ints at a0 the one int a2 + t names (bits 1: the t-th; 2: t itself; 3: the t-th a2 times)
        comptime if BITS == 2:
            i.store(q.a1 + t, Int32(t))
        elif BITS == 3:
            i.store(q.a1 + t, i.load(q.a0 + t) * Int32(q.a2))
        else:
            i.store(q.a1 + t, i.load(q.a0 + (t if BITS == 1 else Int(i.load(q.a2 + t)))))
    elif KIND == TK_LB_KEY:  # word a1 + t: the key of the label int a0 + t
        u.store(q.a1 + t, sort_key(Int(i.load(q.a0 + t)) + _LABEL_ZERO))
    elif KIND == TK_LB_CODE:  # the label at place t of the order int a1, the distinct ones before it at int a2: its class to int a3, and
        # the class' label to int a4
        var own = Int(i.load(q.a1 + t))
        var code = Int(i.load(q.a2 + t + 1)) - 1
        i.store(q.a3 + own, Int32(code))
        if Int(i.load(q.a2 + t)) == code:
            i.store(q.a4 + code, i.load(q.a0 + own))
    else:
        comptime assert KIND == TK_KM_SPREAD  # number t of the centers' gradient at a0, rows of a1, over its row's mass, the last of the
        # a1 + 1 sums at a2; to a3
        var row = t // q.a1
        var mass = u.load(q.a2 + row * (q.a1 + 1) + q.a1)
        u.store(q.a3 + t, ddiv(u.load(q.a0 + t), mass) if dgt(mass, D64_ZERO) else D64_ZERO)
