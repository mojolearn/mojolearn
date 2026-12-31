# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STEPS OF THE SAMPLERS, one item each (core/step_run.mojo `StepBody`): the host column and the device kernel call `item`, over
the call's int32 words `i` and 64-bit words `u`. sampling/words.mojo gives the table's words and the steps' numbers; each step says
below which of StepInts' numbers it reads (a place in `u` unless it says i).

THE DRAWS. Draw e of a seed is stream (DRAW_PURPOSE, e) of randstreams/stream.mojo, whose block r gives the two uniforms of round r,
(2 k + 1) / 2^53 for 52 bits k each. A rejection tries round 0, 1, .. of the draw's own stream and answers the first that is
accepted, so which draws are still open, how they are grouped and where they run changes no answer.

No allocation, no state."""
from core.d64_words import (
    D64, D64_INF, D64_NAN, D64_ONE, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dexp, dfrom_int, dge, dgt, dle, dlt, dmax, dmin,
    disnan, dmul, dneg, dsub, dto_int,
)
from core.special_d64 import sd_expm1, sd_log1p
from core.step_run import StepBody, StepInts
from randstreams.stream import rs_block, rs_stream_words
from std.memory import bitcast
from usermodel.eval import um_forward, um_header, um_jacobian_column, um_ref
from usermodel.words import UH_OUT
from sampling.words import (
    BLOCK, DRAW_PURPOSE, RULE_POINTS, S_ALIAS, S_ALIAS_DRAW, S_BELOW, S_CANDIDATE, S_CDF, S_EXCESS, S_FLAGGED, S_GAP, S_GATHER,
    S_GUIDE, S_GUIDED, S_HAT_PPF, S_IDENTITY, S_JUDGE, S_LINE, S_LIST, S_MOVED, S_NODES, S_NUMBERS, S_PARTIAL, S_PPF, S_PROGRAM, S_RUNNING,
    S_SHIFTED, S_SUM, S_TANGENTS, S_TIMES, S_UNIFORM, S_WHOLE, S_WORST, S_WORST_OF, S_WRONG, S_ZERO, T_A, T_AREA, T_B, T_C, T_COUNT,
    T_D, T_FIRST, T_FORM, T_GUIDE, T_HEAD, T_HIGH, T_KIND, T_LAST, T_LOW, T_ORDER, TABLE_HAT, TWO_M53, rule_node, rule_weight,
)

comptime _HALF = UInt64(0x3FE0000000000000)

#: what a round leaves of a draw (i words)
comptime DRAW_DONE = Int32(0)
comptime DRAW_ASKS = Int32(1)   # the density at its candidate decides
comptime DRAW_AGAIN = Int32(2)


@fieldwise_init
struct Two(ImplicitlyCopyable, Movable):
    var a: D64
    var b: D64


@always_inline
def _uniform(lo: UInt32, hi: UInt32) -> D64:
    return dmul(dfrom_int(Int(2 * ((UInt64(lo) << 20) | (UInt64(hi) >> 12)) + 1)), TWO_M53)


@always_inline
def draw_uniforms(seed_lo: Int32, seed_hi: Int32, draw: Int, round: Int) -> Two:
    """The two uniforms of round `round` of draw `draw` (module note)."""
    var s = rs_stream_words(bitcast[DType.uint32](seed_lo), bitcast[DType.uint32](seed_hi), UInt32(draw), DRAW_PURPOSE)
    var w = rs_block(s, UInt64(round))
    return Two(_uniform(w[0], w[1]), _uniform(w[2], w[3]))


@always_inline
def _count[ou: MutOrigin, //](u: MutPointer[UInt64, ou], word: Int) -> Int:
    return dto_int(u[unsafe_offset=word])


@always_inline
def _guided[ou: MutOrigin, //](u: MutPointer[UInt64, ou], below: Int, n: Int, guide: Int, g: Int, x: D64) -> Int:
    """The piece whose probabilities hold x: below[k] <= x <= below[k + 1], `below` n + 1 rising words."""
    var k = min(max(dto_int(dmul(x, dfrom_int(g))), 0), g - 1)
    var j = dto_int(u[unsafe_offset=guide + k])
    while j < n - 1 and dlt(u[unsafe_offset=below + j + 1], x):  # small-loop(the guide leaves about one step)
        j += 1
    while j > 0 and dlt(x, u[unsafe_offset=below + j]):  # small-loop(as above: x g rounded up)
        j -= 1
    return j


# ---------------------------------------------------------------- the inverse in pieces


@always_inline
def inverse_piece[ou: MutOrigin, //](u: MutPointer[UInt64, ou], table: Int, piece: Int, v: D64) -> Two:
    """The number and its derivative in the probability, v above the piece's lower probability (sampling/words.mojo)."""
    var n = _count(u, table + T_COUNT)
    var order = _count(u, table + T_ORDER)
    var g = _count(u, table + T_GUIDE)
    var at = table + T_HEAD + 2 * n + 1 + g + piece * (2 * order - 1)
    var c = at + order - 1
    var p = u[unsafe_offset=c + order - 1]
    var slope = D64_ZERO
    for k in range(order - 2, -1, -1):  # small-loop(a polynomial's terms)
        var step = dsub(v, u[unsafe_offset=at + k])
        slope = dadd(p, dmul(step, slope))
        p = dadd(u[unsafe_offset=c + k], dmul(step, p))
    return Two(dadd(u[unsafe_offset=table + T_HEAD + n + 1 + piece], dmul(v, p)), dadd(p, dmul(v, slope)))


@always_inline
def inverse_at[ou: MutOrigin, //](u: MutPointer[UInt64, ou], table: Int, x: D64) -> Two:
    """The quantile of the probability x and its derivative: the domain's ends at 0 and 1, NaN outside."""
    if not (dge(x, D64_ZERO) and dle(x, D64_ONE)):
        return Two(D64_NAN, D64_NAN)
    if deq(x, D64_ZERO):
        return Two(u[unsafe_offset=table + T_LOW], D64_INF)
    if deq(x, D64_ONE):
        return Two(u[unsafe_offset=table + T_HIGH], D64_INF)
    var n = _count(u, table + T_COUNT)
    var g = _count(u, table + T_GUIDE)
    var below = table + T_HEAD
    var piece = _guided(u, below, n, below + 2 * n + 1, g, x)
    return inverse_piece(u, table, piece, dsub(x, u[unsafe_offset=below + piece]))


def _inverse_cdf[ou: MutOrigin, //](u: MutPointer[UInt64, ou], table: Int, z: D64) -> D64:
    """The probability whose quantile is z: the root of the piece's polynomial, by Newton's steps inside a bracket."""
    if disnan(z):
        return D64_NAN
    var n = _count(u, table + T_COUNT)
    var below = table + T_HEAD
    var starts = below + n + 1
    if dle(z, u[unsafe_offset=starts]):
        return D64_ZERO
    if dge(z, u[unsafe_offset=table + T_LAST]):
        return D64_ONE
    var first = 0
    var last = n - 1
    while first < last:  # small-loop(a binary search of the pieces)
        var middle = (first + last + 1) // 2
        if dle(u[unsafe_offset=starts + middle], z):
            first = middle
        else:
            last = middle - 1
    var low = D64_ZERO
    var high = dsub(u[unsafe_offset=below + first + 1], u[unsafe_offset=below + first])
    var v = dmul(_HALF, high)
    for _ in range(100):  # small-loop(the steps of one root: a bisection's 60 at most, Newton's five as a rule)
        var p = inverse_piece(u, table, first, v)
        var off = dsub(p.a, z)
        if deq(off, D64_ZERO):
            break
        if dlt(off, D64_ZERO):
            low = v
        else:
            high = v
        var next = dsub(v, ddiv(off, p.b))
        if not (dgt(next, low) and dlt(next, high)):
            next = dmul(_HALF, dadd(low, high))
        if deq(next, v) or deq(next, low) or deq(next, high):
            break
        v = next
    return dadd(u[unsafe_offset=below + first], v)


# ---------------------------------------------------------------- the transformed density


@always_inline
def hat_height(form: Int, y: D64) -> D64:
    """The hat where its tangent is at y: 1 / y^2 of T(f) = -1 / sqrt(f), e^y of the logarithm."""
    return dexp(y) if form != 0 else ddiv(D64_ONE, dmul(y, y))


@always_inline
def hat_area(form: Int, y0: D64, y1: D64, slope: D64, width: D64) -> D64:
    """The hat's area over an interval of `width` at whose ends the tangent is y0 and y1 (one of them may be minus infinity,
    where the width is infinite)."""
    if form == 0:
        if deq(y0, dneg(D64_INF)) or deq(y1, dneg(D64_INF)):
            var y = y1 if deq(y0, dneg(D64_INF)) else y0
            return ddiv(D64_ONE, dmul(dabs(slope), dneg(y)))
        return ddiv(width, dmul(y0, y1))
    # from the higher end, e^top (1 - e^(-|slope| width)) / |slope|: a difference of the two exponentials is 0 for a slope of rounding's size
    var top = dmax(y0, y1)
    var fall = dneg(dabs(slope))
    var drop = dmul(fall, width)
    if not dlt(drop, D64_ZERO):
        return dmul(width, dexp(top))
    return dmul(dexp(top), ddiv(sd_expm1(drop), fall))


@always_inline
def hat_place(form: Int, y: D64, slope: D64, area: D64) -> D64:
    """How far from an interval's higher end, where the tangent is y and changes by `slope`, 0 or less, going in, the hat holds `area`;
    infinite where rounding makes `area` all there is on that side."""
    if form == 0:
        return ddiv(dmul(area, dmul(y, y)), dmax(dsub(D64_ONE, dmul(area, dmul(slope, y))), D64_ZERO))
    var flat = dmul(area, dexp(dneg(y)))
    if deq(slope, D64_ZERO):
        return flat
    return ddiv(sd_log1p(dmax(dmul(flat, slope), dneg(D64_ONE))), slope)


@always_inline
def _hat_point[ou: MutOrigin, //](u: MutPointer[UInt64, ou], table: Int, x: D64, mut j: Int) -> D64:
    """The number below which the hat holds the share x of its area, and its interval j."""
    var n = _count(u, table + T_COUNT)
    var below = table + T_HEAD
    var ends = below + n + 1
    var p = ends + n + 1
    j = _guided(u, below, n, p + 4 * n, _count(u, table + T_GUIDE), x)
    var form = _count(u, table + T_FORM)
    var touch = u[unsafe_offset=p + j]
    var t = u[unsafe_offset=p + n + j]
    var slope = u[unsafe_offset=p + 2 * n + j]
    var low = u[unsafe_offset=ends + j]
    var high = u[unsafe_offset=ends + j + 1]
    var whole = u[unsafe_offset=table + T_A]
    if dgt(slope, D64_ZERO):  # the tangent is highest at the upper end (the lower one may be infinite): from there
        var y = dadd(t, dmul(slope, dsub(high, touch)))
        var rest = dmul(dsub(u[unsafe_offset=below + j + 1], x), whole)
        return dmax(dsub(high, hat_place(form, y, dneg(slope), dmax(rest, D64_ZERO))), low)
    var y = dadd(t, dmul(slope, dsub(low, touch)))
    var area = dmul(dsub(x, u[unsafe_offset=below + j]), whole)
    var at = dadd(low, hat_place(form, y, slope, dmax(area, D64_ZERO)))
    return dmin(at, high)


# ---------------------------------------------------------------- a rejection's round


@always_inline
def _candidate[oi: MutOrigin, ou: MutOrigin, //](t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]):
    """a0 the table, a1 the candidates, a2 the heights f is held against, a3 the round, a4 (i) the open draws, a5 (i) what the round
    leaves of them, a6 the number of the range's first draw, a7 the answers; i[0], i[1] the seed."""
    var own = Int(i[unsafe_offset=q.a4 + t])
    var r = draw_uniforms(i[unsafe_offset=0], i[unsafe_offset=1], q.a6 + own, q.a3)
    var x: D64
    var h: D64
    var state = DRAW_ASKS
    if _count(u, q.a0 + T_KIND) == TABLE_HAT:
        var j = 0
        x = _hat_point(u, q.a0, r.a, j)
        var n = _count(u, q.a0 + T_COUNT)
        var p = q.a0 + T_HEAD + 2 * n + 2
        var y = dadd(u[unsafe_offset=p + n + j], dmul(u[unsafe_offset=p + 2 * n + j], dsub(x, u[unsafe_offset=p + j])))
        h = dmul(r.b, hat_height(_count(u, q.a0 + T_FORM), y))
        if dle(r.b, u[unsafe_offset=p + 3 * n + j]):  # under the squeeze: no density is needed
            state = DRAW_DONE
            u[unsafe_offset=q.a7 + own] = dcanon(x)
    else:
        var high = dmul(r.a, u[unsafe_offset=q.a0 + T_A])
        var low = u[unsafe_offset=q.a0 + T_B]
        var across = dadd(low, dmul(r.b, dsub(u[unsafe_offset=q.a0 + T_C], low)))
        x = dadd(ddiv(across, high), u[unsafe_offset=q.a0 + T_D])
        h = dmul(high, high)
        if not (dge(x, u[unsafe_offset=q.a0 + T_LOW]) and dle(x, u[unsafe_offset=q.a0 + T_HIGH])):
            state = DRAW_AGAIN
    u[unsafe_offset=q.a1 + t] = x
    u[unsafe_offset=q.a2 + t] = h
    i[unsafe_offset=q.a5 + t] = state


@always_inline
def _judge[oi: MutOrigin, ou: MutOrigin, //](t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]):
    """a0 the heights, a1 the densities, a2 the candidates, a3 the answers, a4 (i) the open draws, a5 (i) their states, a6 (i) the
    round's places whose density was asked, -1: every one."""
    var at = t if q.a6 < 0 else Int(i[unsafe_offset=q.a6 + t])
    if i[unsafe_offset=q.a5 + at] != DRAW_ASKS:
        return
    if dle(u[unsafe_offset=q.a0 + at], u[unsafe_offset=q.a1 + t]):
        u[unsafe_offset=q.a3 + Int(i[unsafe_offset=q.a4 + at])] = dcanon(u[unsafe_offset=q.a2 + at])
        i[unsafe_offset=q.a5 + at] = DRAW_DONE
    else:
        i[unsafe_offset=q.a5 + at] = DRAW_AGAIN


# ---------------------------------------------------------------- a list of probabilities


@always_inline
def _first_from[ou: MutOrigin, //](u: MutPointer[UInt64, ou], rising: Int, n: Int, x: D64, above: Bool) -> Int:
    """The first k with rising[k] >= x (`above`: > x), n where there is none."""
    var low = 0
    var high = n
    while low < high:  # small-loop(a binary search)
        var middle = (low + high) // 2
        var v = u[unsafe_offset=rising + middle]
        if (above and dgt(v, x)) or (not above and dge(v, x)):
            high = middle
        else:
            low = middle + 1
    return low


@always_inline
def _alias[ou: MutOrigin, //](t: Int, q: StepInts, u: MutPointer[UInt64, ou]):
    """a0 the loads (the probabilities times the buckets), a1 the running sum of what the light ones lack, a2 of what the heavy ones
    have over 1, a3 the buckets, a4 the shares, a5 the aliases. The filling that takes the light buckets in order, each from the first
    heavy one that still has something over, and a heavy one that has given too much from the next heavy one: its state after any number of
    them is a difference of the two sums, so each bucket finds its own (A. J. Walker's table, built with two prefix sums; L.
    Huebschle-Schneider, P. Sanders, Parallel weighted random sampling, 2019)."""
    var load = u[unsafe_offset=q.a0 + t]
    var share = D64_ONE
    var other = t
    if dlt(load, D64_ONE):
        var before = u[unsafe_offset=q.a1 + t - 1] if t > 0 else D64_ZERO
        var j = _first_from(u, q.a2, q.a3, before, deq(before, D64_ZERO))
        if j < q.a3:
            share = load
            other = j
    elif dgt(load, D64_ONE):
        var over = u[unsafe_offset=q.a2 + t]
        var k = _first_from(u, q.a1, q.a3, over, True)
        var j = _first_from(u, q.a2, q.a3, over, True)
        if k < q.a3 and j < q.a3:
            share = dmin(dmax(dsub(dadd(D64_ONE, over), u[unsafe_offset=q.a1 + k]), D64_ZERO), D64_ONE)
            other = j
    u[unsafe_offset=q.a4 + t] = share
    u[unsafe_offset=q.a5 + t] = dfrom_int(other)


struct SamplingBody(StepBody):
    @staticmethod
    @always_inline
    def item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        comptime if STEP == S_PROGRAM or STEP == S_TANGENTS:
            # a program at x: a0 x, a1 the answers, a2 the program, a3 its other numbers (a4 of them), a5 the scratch, a6 its words an
            # item. S_TANGENTS: the a4 derivatives in those numbers, one behind another, in a scratch of twice the words
            var plan = u.unsafe_offset(q.a2).unsafe_origin_cast[MutAnyOrigin]()
            var each = q.a6 if STEP == S_PROGRAM else 2 * q.a6
            var scratch = u.unsafe_offset(q.a5 + t * each).unsafe_origin_cast[MutAnyOrigin]()
            scratch[unsafe_offset=0] = u[unsafe_offset=q.a0 + t]
            for k in range(q.a4):  # small-loop(the program's other numbers)
                scratch[unsafe_offset=1 + k] = u[unsafe_offset=q.a3 + k]
            um_forward[DType.uint64](plan, scratch)
            comptime if STEP == S_PROGRAM:
                u[unsafe_offset=q.a1 + t] = um_ref[DType.uint64](plan, scratch, um_header[DType.uint64](plan, UH_OUT))[unsafe_offset=0]
            else:
                var tangent = scratch.unsafe_offset(q.a6)
                for k in range(q.a4):  # small-loop(as above)
                    um_jacobian_column[DType.uint64](
                        plan, scratch, tangent, 1 + k, u.unsafe_offset(q.a1 + t * q.a4 + k).unsafe_origin_cast[MutAnyOrigin]())
        elif STEP == S_UNIFORM:
            # a0 the uniforms, a1 the number of the range's first draw
            u[unsafe_offset=q.a0 + t] = draw_uniforms(i[unsafe_offset=0], i[unsafe_offset=1], q.a1 + t, 0).a
        elif STEP == S_PPF:
            # a0 the probabilities, a1 the numbers, a2 the table, a3 loc, then scale, a4 the derivatives (-1: none)
            var z = inverse_at(u, q.a2, u[unsafe_offset=q.a0 + t])
            u[unsafe_offset=q.a1 + t] = dcanon(dadd(u[unsafe_offset=q.a3], dmul(u[unsafe_offset=q.a3 + 1], z.a)))
            if q.a4 >= 0:
                u[unsafe_offset=q.a4 + t] = z.b
        elif STEP == S_CDF:
            # a0 the numbers, a1 the probabilities, a2 the table, a3 loc, then scale
            var z = ddiv(dsub(u[unsafe_offset=q.a0 + t], u[unsafe_offset=q.a3]), u[unsafe_offset=q.a3 + 1])
            u[unsafe_offset=q.a1 + t] = _inverse_cdf(u, q.a2, z)
        elif STEP == S_NUMBERS:
            # a0 the numbers a1, a1 + 1, ..
            u[unsafe_offset=q.a0 + t] = dfrom_int(q.a1 + t)
        elif STEP == S_CANDIDATE:
            _candidate(t, q, i, u)
        elif STEP == S_JUDGE:
            _judge(t, q, i, u)
        elif STEP == S_IDENTITY:
            # (i) a0 the list 0, 1, ..
            i[unsafe_offset=q.a0 + t] = Int32(t)
        elif STEP == S_GATHER:
            # a0 the words, a1 those of the list a2 (i)
            u[unsafe_offset=q.a1 + t] = u[unsafe_offset=q.a0 + Int(i[unsafe_offset=q.a2 + t])]
        elif STEP == S_FLAGGED:
            # a0 (i) the states of a2 places, a1 the state counted, a3 the count of each block
            var held = 0
            for k in range(t * BLOCK, min((t + 1) * BLOCK, q.a2)):  # one block
                held += 1 if Int(i[unsafe_offset=q.a0 + k]) == q.a1 else 0
            u[unsafe_offset=q.a3 + t] = dfrom_int(held)
        elif STEP == S_SUM:
            # a0 the words (a1 of them, a3 apart), a2 the sum of each block
            var held = D64_ZERO
            for k in range(t * BLOCK, min((t + 1) * BLOCK, q.a1)):  # one block
                held = dadd(held, u[unsafe_offset=q.a0 + k * q.a3])
            u[unsafe_offset=q.a2 + t] = held
        elif STEP == S_BELOW:
            # a0 what stands before each block of the a2 words at a1, which become what stands before each of them
            var held = u[unsafe_offset=q.a0 + t]
            for k in range(t * BLOCK, min((t + 1) * BLOCK, q.a2)):  # one block
                var own = u[unsafe_offset=q.a1 + k]
                u[unsafe_offset=q.a1 + k] = held
                held = dadd(held, own)
        elif STEP == S_LIST:
            # a0 what stands before each block, a1 (i) the states of a3 places, a2 the state listed, a4 (i) the list of their places, or of
            # the words at a5 (i, when >= 0) of those places
            var to = dto_int(u[unsafe_offset=q.a0 + t])
            for k in range(t * BLOCK, min((t + 1) * BLOCK, q.a3)):  # one block
                if Int(i[unsafe_offset=q.a1 + k]) == q.a2:
                    i[unsafe_offset=q.a4 + to] = Int32(k) if q.a5 < 0 else i[unsafe_offset=q.a5 + k]
                    to += 1
        elif STEP == S_RUNNING:
            # a0 what stands before each block of the a2 words at a1, a3 the sums up to and with each word
            var held = u[unsafe_offset=q.a0 + t]
            for k in range(t * BLOCK, min((t + 1) * BLOCK, q.a2)):  # one block
                held = dadd(held, u[unsafe_offset=q.a1 + k])
                u[unsafe_offset=q.a3 + k] = held
        elif STEP == S_WRONG:
            # a0 the a1 words, a2 how many of each block are negative or not finite
            var held = 0
            for k in range(t * BLOCK, min((t + 1) * BLOCK, q.a1)):  # one block
                var v = u[unsafe_offset=q.a0 + k]
                held += 0 if dge(v, D64_ZERO) and dlt(v, D64_INF) else 1
            u[unsafe_offset=q.a2 + t] = dfrom_int(held)
        elif STEP == S_EXCESS:
            # a0 the a1 probabilities, a2 the buckets, a3 their sum, a4 what each bucket lacks, a5 what it has over 1, a6 its load
            var load = D64_ZERO
            if t < q.a1:
                load = ddiv(dmul(u[unsafe_offset=q.a0 + t], dfrom_int(q.a2)), u[unsafe_offset=q.a3])
            u[unsafe_offset=q.a6 + t] = load
            u[unsafe_offset=q.a4 + t] = dmax(dsub(D64_ONE, load), D64_ZERO)
            u[unsafe_offset=q.a5 + t] = dmax(dsub(load, D64_ONE), D64_ZERO)
        elif STEP == S_ALIAS:
            _alias(t, q, u)
        elif STEP == S_GUIDE:
            # a0 the a1 running sums, a2 the guide's length, a3 their last, a4 the guide
            var x = ddiv(dmul(dfrom_int(t), u[unsafe_offset=q.a3]), dfrom_int(q.a2))
            u[unsafe_offset=q.a4 + t] = dfrom_int(min(_first_from(u, q.a0, q.a1, x, False), q.a1 - 1))
        elif STEP == S_ALIAS_DRAW:
            # a0 the table, a1 the draws (int64 words), a2 the number of the range's first draw
            var r = draw_uniforms(i[unsafe_offset=0], i[unsafe_offset=1], q.a2 + t, 0)
            var n = _count(u, q.a0 + T_COUNT)
            var j = min(dto_int(dmul(r.a, dfrom_int(n))), n - 1)
            if not dlt(r.b, u[unsafe_offset=q.a0 + T_HEAD + j]):
                j = _count(u, q.a0 + T_HEAD + n + j)
            u[unsafe_offset=q.a1 + t] = bitcast[DType.uint64](Int64(_count(u, q.a0 + T_FIRST) + j))
        elif STEP == S_GUIDED:
            # a0 the probabilities, a1 the numbers, a2 the table, a3 whether they are int64 words
            var p = u[unsafe_offset=q.a0 + t]
            var j = 0
            var inside = dge(p, D64_ZERO) and dle(p, D64_ONE)
            if inside:
                var n = _count(u, q.a2 + T_COUNT)
                var g = _count(u, q.a2 + T_GUIDE)
                var sums = q.a2 + T_HEAD
                var x = dmul(p, u[unsafe_offset=q.a2 + T_AREA])
                j = dto_int(u[unsafe_offset=sums + n + min(dto_int(dmul(p, dfrom_int(g))), g - 1)])
                while j < n - 1 and dlt(u[unsafe_offset=sums + j], x):  # small-loop(the guide leaves about one step)
                    j += 1
                while j > 0 and dge(u[unsafe_offset=sums + j - 1], x):  # small-loop(p g rounded up)
                    j -= 1
            var number = _count(u, q.a2 + T_FIRST) + j
            if q.a3 != 0:
                u[unsafe_offset=q.a1 + t] = bitcast[DType.uint64](Int64(number))
            else:  # (at 0 one below the first number, as the quantile of every discrete distribution of scipy.stats)
                u[unsafe_offset=q.a1 + t] = dfrom_int(number - 1 if dle(p, D64_ZERO) else number) if inside else D64_NAN
        elif STEP == S_GAP:
            # a0, a1 two numbers, a2 their distance; a3: over the second's size where that is smaller
            var other = u[unsafe_offset=q.a1 + t]
            var gap = dabs(dsub(u[unsafe_offset=q.a0 + t], other))
            if q.a3 != 0 and dgt(dabs(other), D64_ONE):
                gap = ddiv(gap, dabs(other))
            u[unsafe_offset=q.a2 + t] = gap
        elif STEP == S_WORST or STEP == S_WORST_OF:
            # a0 the a1 words (S_WORST_OF: pairs), a2 the largest and the sum of each block, a pair
            var most = D64_ZERO
            var held = D64_ZERO
            for k in range(t * BLOCK, min((t + 1) * BLOCK, q.a1)):  # one block
                var v = u[unsafe_offset=q.a0 + (k if STEP == S_WORST else 2 * k)]
                most = v if (disnan(v) or dgt(v, most)) else most
                held = dadd(held, v if STEP == S_WORST else u[unsafe_offset=q.a0 + 2 * k + 1])
            u[unsafe_offset=q.a2 + 2 * t] = D64_NAN if disnan(held) else most
            u[unsafe_offset=q.a2 + 2 * t + 1] = held
        elif STEP == S_HAT_PPF:
            # a0 the shares of the hat's area, a1 the numbers, a2 the table, a3 the derivatives, the area over the hat there (-1: none)
            var x = u[unsafe_offset=q.a0 + t]
            var j = 0
            var z = _hat_point(u, q.a2, x, j) if dge(x, D64_ZERO) and dle(x, D64_ONE) else D64_NAN
            u[unsafe_offset=q.a1 + t] = dcanon(z)
            if q.a3 >= 0:
                var n = _count(u, q.a2 + T_COUNT)
                var p = q.a2 + T_HEAD + 2 * n + 2 + j
                var y = dadd(u[unsafe_offset=p + n], dmul(u[unsafe_offset=p + 2 * n], dsub(z, u[unsafe_offset=p])))
                u[unsafe_offset=q.a3 + t] = ddiv(u[unsafe_offset=q.a2 + T_A], hat_height(_count(u, q.a2 + T_FORM), y))
        elif STEP == S_TIMES:
            # a0, a1 the factors, a2 the products, a3 a number of all of them
            u[unsafe_offset=q.a2 + t] = dmul(dmul(u[unsafe_offset=q.a0 + t], u[unsafe_offset=q.a1 + t]), u[unsafe_offset=q.a3])
        elif STEP == S_NODES or STEP == S_PARTIAL:
            # the rule's nodes over a whole piece (S_NODES), or over the part of its own piece below quantile e: a0 the nodes, a1 the table,
            # a2 the quantiles, a3 their probabilities
            var e = t // RULE_POINTS
            var n = _count(u, q.a1 + T_COUNT)
            var starts = q.a1 + T_HEAD + n + 1
            var piece = e
            var high: D64
            comptime if STEP == S_NODES:
                high = u[unsafe_offset=starts + e + 1] if e < n - 1 else u[unsafe_offset=q.a1 + T_LAST]
            else:
                piece = _guided(u, q.a1 + T_HEAD, n, starts + n, _count(u, q.a1 + T_GUIDE), u[unsafe_offset=q.a3 + e])
                high = u[unsafe_offset=q.a2 + e]
            var low = u[unsafe_offset=starts + piece]
            var half = dmul(_HALF, dsub(high, low))
            u[unsafe_offset=q.a0 + t] = dadd(dadd(low, half), dmul(half, rule_node(t - e * RULE_POINTS)))
        elif STEP == S_WHOLE:
            # a0 the derivatives in a2 numbers at the nodes of S_NODES, a1 the table, a3 the integral of number t's up to each piece
            var n = _count(u, q.a1 + T_COUNT)
            var starts = q.a1 + T_HEAD + n + 1
            var held = D64_ZERO
            for piece in range(n):  # the pieces of a table: a few hundred
                u[unsafe_offset=q.a3 + t * (n + 1) + piece] = held
                var high = u[unsafe_offset=starts + piece + 1] if piece < n - 1 else u[unsafe_offset=q.a1 + T_LAST]
                var half = dmul(_HALF, dsub(high, u[unsafe_offset=starts + piece]))
                for k in range(RULE_POINTS):  # small-loop(the rule)
                    held = dadd(held, dmul(half, dmul(rule_weight(k), u[unsafe_offset=q.a0 + (piece * RULE_POINTS + k) * q.a2 + t])))
            u[unsafe_offset=q.a3 + t * (n + 1) + n] = held
        elif STEP == S_MOVED:
            # the gradient's term of draw e in number k of a6 (t = e a6 + k): a0 the terms, a1 the table, a2 the quantiles, a3 their
            # probabilities, a4 the derivatives at the nodes of S_PARTIAL, a5 the integrals of S_WHOLE, a7 the gradient times dx / du
            var e = t // q.a6
            var k = t - e * q.a6
            var n = _count(u, q.a1 + T_COUNT)
            var starts = q.a1 + T_HEAD + n + 1
            var x = u[unsafe_offset=q.a3 + e]
            var piece = _guided(u, q.a1 + T_HEAD, n, starts + n, _count(u, q.a1 + T_GUIDE), x)
            var half = dmul(_HALF, dsub(u[unsafe_offset=q.a2 + e], u[unsafe_offset=starts + piece]))
            var held = u[unsafe_offset=q.a5 + k * (n + 1) + piece]
            for r in range(RULE_POINTS):  # small-loop(the rule)
                held = dadd(held, dmul(half, dmul(rule_weight(r), u[unsafe_offset=q.a4 + (e * RULE_POINTS + r) * q.a6 + k])))
            var moved = dsub(held, dmul(x, u[unsafe_offset=q.a5 + k * (n + 1) + n]))
            u[unsafe_offset=q.a0 + t] = dneg(dmul(u[unsafe_offset=q.a7 + e], ddiv(moved, u[unsafe_offset=q.a1 + T_AREA])))
        elif STEP == S_SHIFTED:
            # a law's term: a0 the terms (a5 apart), a1 the gradient times dx / du, a2, a3 the probabilities on both sides, a4 their distance
            var moved = ddiv(dsub(u[unsafe_offset=q.a2 + t], u[unsafe_offset=q.a3 + t]), u[unsafe_offset=q.a4])
            u[unsafe_offset=q.a0 + t * q.a5] = dneg(dmul(u[unsafe_offset=q.a1 + t], moved))
        elif STEP == S_ZERO:
            u[unsafe_offset=q.a0 + t] = D64_ZERO
        elif STEP == S_LINE:
            # a0 the numbers, a1 a line of them: the word at a2, and the one behind it times each
            u[unsafe_offset=q.a1 + t] = dadd(u[unsafe_offset=q.a2], dmul(u[unsafe_offset=q.a2 + 1], u[unsafe_offset=q.a0 + t]))
