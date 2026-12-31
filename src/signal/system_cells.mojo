# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MATRICES OF A LINEAR SYSTEM, ONE BODY FOR THE HOST AND THE DEVICE (lane w1281, 2026-12-31): the steps that signal/lti_fn.mojo
and signal/system_sums.mojo make a sampled system, a simulation's tables and the arithmetic of systems of, over one run of float64
words (signal/design_run.mojo `DesignRun`, which runs `system_cell[CELL]` for element e on the host's cores or on one GPU thread
each). A product, a sum or a scaling is an element a thread; an elimination is a step for each pivot, a row a thread. Every
product is pinned and every sum runs with its index ascending. Row-major.

The numbers of `StepArgs` each cell reads are named at the cell; "at" is a word's place. Nothing here allocates, launches or keeps
state."""
from core.d64_words import (
    D64, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dgt, dle, dlt, dmax, dmul, dneg, dsub,
)
from core.special_elem_d64 import sx_sincos
from signal.design_cells import StepArgs
from signal.design_words import CW, DW, cw_add, cw_div, cw_mul
from signal.form_cells import FH_BY, FH_GAIN, FH_NORM, FH_ROOTS, FH_STATUS, FS_SINGULAR, form_in_order

comptime SC_FIRST = 224
comptime SC_TIMES = 224
comptime SC_PLUS = 225
comptime SC_SCALED = 226
comptime SC_UNIT = 227
comptime SC_TURNED = 228
comptime SC_PIVOT = 229
comptime SC_BELOW = 230
comptime SC_BACK = 231
comptime SC_NORM = 232
comptime SC_BLOCK = 233
comptime SC_HOLD = 234
comptime SC_HELD = 235
comptime SC_ORDER_KIND = 236
comptime SC_LEAD = 237
comptime SC_MOVED = 238
comptime SC_SLOWEST = 239
comptime SC_SIDE = 240
comptime SC_DIVISOR = 241
comptime SC_RAISED = 242
comptime SC_MOST = 243
comptime SC_BACKWARDS = 244
comptime SC_JOINED = 245
comptime SC_TALLY = 246
comptime SC_UNEVEN = 247
comptime SC_BY = 248
comptime SC_ABOVE = 249
comptime SC_ORDER_PLACE = 250
comptime SC_POLES = 251
comptime SC_VECTORS = 252
comptime SC_ORDER_FACTS = 253

#: the flags one element of SC_TALLY counts
comptime TALLY_RUN = 256


@always_inline
def _pivot(w: DW, a: StepArgs):
    """SC_PIVOT, step i4 of a^-1 b by elimination with the largest pivot (of equals the first): i0 a (i1 x i1), i2 b (i1 x i3), a's row
    of it brought up; a pivot of 0 or no number is a singular matrix (the head's FH_STATUS)."""
    var n = a.i1
    var m = a.i3
    var k = a.i4
    var best = k
    for i in range(k + 1, n):  # the rows below
        if dgt(dabs(w[unsafe_offset=a.i0 + i * n + k]), dabs(w[unsafe_offset=a.i0 + best * n + k])):
            best = i
    var pivot = w[unsafe_offset=a.i0 + best * n + k]
    if deq(pivot, D64_ZERO) or not deq(pivot, pivot):
        w[unsafe_offset=FH_STATUS] = UInt64(FS_SINGULAR)
    if best == k:
        return
    for j in range(n):  # a row
        var v = w[unsafe_offset=a.i0 + k * n + j]
        w[unsafe_offset=a.i0 + k * n + j] = w[unsafe_offset=a.i0 + best * n + j]
        w[unsafe_offset=a.i0 + best * n + j] = v
    for j in range(m):  # a row
        var v = w[unsafe_offset=a.i2 + k * m + j]
        w[unsafe_offset=a.i2 + k * m + j] = w[unsafe_offset=a.i2 + best * m + j]
        w[unsafe_offset=a.i2 + best * m + j] = v


@always_inline
def _below(e: Int, w: DW, a: StepArgs):
    """SC_BELOW, row i4 + 1 + e of the same step: less its multiple of the pivot's row."""
    var n = a.i1
    var m = a.i3
    var k = a.i4
    var i = k + 1 + e
    var f = ddiv(w[unsafe_offset=a.i0 + i * n + k], w[unsafe_offset=a.i0 + k * n + k])
    if deq(f, D64_ZERO):
        return
    for j in range(k, n):  # a row
        w[unsafe_offset=a.i0 + i * n + j] = dsub(w[unsafe_offset=a.i0 + i * n + j], dmul(f, w[unsafe_offset=a.i0 + k * n + j]))
    for j in range(m):  # a row
        w[unsafe_offset=a.i2 + i * m + j] = dsub(w[unsafe_offset=a.i2 + i * m + j], dmul(f, w[unsafe_offset=a.i2 + k * m + j]))


@always_inline
def _back(j: Int, w: DW, a: StepArgs):
    """SC_BACK, right side j solved, the last unknown first: i0 .. i3 as SC_PIVOT's."""
    var n = a.i1
    var m = a.i3
    for k in range(n - 1, -1, -1):  # the unknowns
        var s = w[unsafe_offset=a.i2 + k * m + j]
        for i in range(k + 1, n):  # the unknowns after it
            s = dsub(s, dmul(w[unsafe_offset=a.i0 + k * n + i], w[unsafe_offset=a.i2 + i * m + j]))
        w[unsafe_offset=a.i2 + k * m + j] = ddiv(s, w[unsafe_offset=a.i0 + k * n + k])


@always_inline
def _norm(w: DW, a: StepArgs):
    """SC_NORM, the largest row sum of the sizes of the i1 x i1 matrix at i0, times d0, into FH_NORM; one that is no number stays."""
    var norm = D64_ZERO
    for i in range(a.i1):  # the rows
        var s = D64_ZERO
        for j in range(a.i1):  # a row
            s = dadd(s, dabs(dmul(w[unsafe_offset=a.i0 + i * a.i1 + j], a.d0)))
        norm = dmax(norm, s) if deq(s, s) else s
        if not deq(norm, norm):
            break
    w[unsafe_offset=FH_NORM] = norm


@always_inline
def _hold(e: Int, w: DW, a: StepArgs):
    """SC_HOLD, entry e of the matrix whose exponential steps a continuous system: [[A dt, B dt, 0], [0, 0, 1], [0, 0, 0]], without its
    last columns for an input held between the samples. i0 A, i1 B, i2 states, i3 inputs, i4 the matrix's size, i5 where; d0 dt."""
    var i = e // a.i4
    var j = e - i * a.i4
    var n = a.i2
    var m = a.i3
    var v = D64_ZERO
    if i < n:
        if j < n:
            v = dmul(w[unsafe_offset=a.i0 + i * n + j], a.d0)
        elif j < n + m:
            v = dmul(w[unsafe_offset=a.i1 + i * m + j - n], a.d0)
    elif a.i4 > n + m and j == i + m:
        v = D64_ONE
    w[unsafe_offset=a.i5 + e] = v


@always_inline
def _held(e: Int, w: DW, a: StepArgs):
    """SC_HELD, word e of the step x' = a x + b0 u + b1 u' read off that exponential: i0 it, i1 its size, i2 states, i3 inputs, i4
    where: a, b0, b1 one after another."""
    var n = a.i2
    var m = a.i3
    var v: D64
    if e < n * n:
        v = w[unsafe_offset=a.i0 + (e // n) * a.i1 + e % n]
    else:
        var k = e - n * n
        var late_part = k >= n * m
        if late_part:
            k -= n * m
        var i = k // m
        var j = k - i * m
        var late = D64_ZERO
        if a.i1 > n + m:
            late = w[unsafe_offset=a.i0 + i * a.i1 + n + m + j]
        v = late if late_part else dsub(w[unsafe_offset=a.i0 + i * a.i1 + n + j], late)
    w[unsafe_offset=a.i4 + e] = v


@always_inline
def _lead(w: DW, a: StepArgs):
    """SC_LEAD, the gain of a sampled system: the first of the i1 numerator words at i0 that is not 0, the last at least (without
    normalize's threshold of 1e-14, under which the whole numerator of a fast sampling lies)."""
    var at = 0
    while at < a.i1 - 1 and deq(w[unsafe_offset=a.i0 + at], D64_ZERO):  # the leading zeros
        at += 1
    w[unsafe_offset=FH_GAIN] = w[unsafe_offset=a.i0 + at]
    w[unsafe_offset=FH_GAIN + 1] = D64_ZERO


@always_inline
def _side_moved(w: DW, src: Int, count: Int, dt: D64, alpha: D64, dst: Int, mut lead: CW) -> Bool:
    """Each root r under s = (z - 1) / (dt (alpha z + 1 - alpha)): (1 + (1 - alpha) dt r) / (1 - alpha dt r), and `lead` the product of the
    1 - alpha dt r. False: one of these is 0, a root at infinity."""
    lead = CW(D64_ONE, D64_ZERO)
    var late = dmul(alpha, dt)
    var soon = dmul(dsub(D64_ONE, alpha), dt)
    for i in range(count):  # a system's roots
        var re = w[unsafe_offset=src + 2 * i]
        var im = w[unsafe_offset=src + 2 * i + 1]
        var below = CW(dsub(D64_ONE, dmul(late, re)), dneg(dmul(late, im)))
        if deq(below.re, D64_ZERO) and deq(below.im, D64_ZERO):
            return False
        lead = cw_mul(lead, below)
        var made = cw_div(CW(dadd(D64_ONE, dmul(soon, re)), dmul(soon, im)), below)
        w[unsafe_offset=dst + 2 * i] = made.re
        w[unsafe_offset=dst + 2 * i + 1] = made.im
    return True


@always_inline
def _copied(w: DW, src: Int, dst: Int, count: Int):
    for i in range(2 * count):  # a system's roots
        w[unsafe_offset=dst + i] = w[unsafe_offset=src + i]


@always_inline
def _moved(w: DW, a: StepArgs):
    """SC_MOVED: the sampled system's poles from the given ones, e^(p dt), or what the bilinear transform makes of each, and with the
    transform its zeros and gain too: the ones FC_ROOTS found are the roots of the multiplied out polynomials, whose digits a dozen poles
    near 1, those of a fast sampling, use up (SciPy's are those; lane w831). In the same order. i0 the given zeros, i1 of them, i2 the
    given poles, i3 of them, the given gain behind them, i4 the zeros and i5 the poles found (the head's counts), i6 a room of i3 pairs,
    i7 the bilinear transform; d0 dt, d1 alpha."""
    var np = a.i3
    if np == 0 or np != Int(w[unsafe_offset=FH_ROOTS + 1]):
        return
    if a.i7 == 0:
        for i in range(np):  # a system's poles
            var wave = sx_sincos(dmul(w[unsafe_offset=a.i2 + 2 * i + 1], a.d0))
            var size = dexp(dmul(w[unsafe_offset=a.i2 + 2 * i], a.d0))
            w[unsafe_offset=a.i5 + 2 * i] = dmul(size, wave[1])
            w[unsafe_offset=a.i5 + 2 * i + 1] = dmul(size, wave[0])
        form_in_order(w, a.i5, np)
        return
    var below = CW(D64_ONE, D64_ZERO)
    if not _side_moved(w, a.i2, np, a.d0, a.d1, a.i6, below):
        return
    form_in_order(w, a.i6, np)
    _copied(w, a.i6, a.i5, np)
    var above = CW(D64_ONE, D64_ZERO)
    if not _side_moved(w, a.i0, a.i1, a.d0, a.d1, a.i6, above):
        return
    var gain = dmul(w[unsafe_offset=a.i2 + 2 * np], cw_div(above, below).re)
    var zeros = a.i1
    for _ in range(np - a.i1):  # the zeros at infinity: dt (alpha z + 1 - alpha) each
        gain = dmul(gain, a.d0)
        if dgt(a.d1, D64_ZERO):
            gain = dmul(gain, a.d1)
            w[unsafe_offset=a.i6 + 2 * zeros] = ddiv(dsub(a.d1, D64_ONE), a.d1)
            w[unsafe_offset=a.i6 + 2 * zeros + 1] = D64_ZERO
            zeros += 1
    form_in_order(w, a.i6, zeros)
    _copied(w, a.i6, a.i4, zeros)
    w[unsafe_offset=FH_ROOTS] = UInt64(zeros)
    w[unsafe_offset=FH_GAIN] = gain


@always_inline
def _slowest(w: DW, a: StepArgs):
    """SC_SLOWEST, the least size of the real parts of the poles at i0 (the head's count), their time put back by FH_BY; into FH_NORM."""
    var least = D64_ZERO
    for i in range(Int(w[unsafe_offset=FH_ROOTS + 1])):  # a system's modes
        var size = dabs(ddiv(w[unsafe_offset=a.i0 + 2 * i], w[unsafe_offset=FH_BY]))
        if i == 0 or dlt(size, least):
            least = size
    w[unsafe_offset=FH_NORM] = least


@always_inline
def _divisor(w: DW, a: StepArgs):
    """SC_DIVISOR, the recurrence of a polynomial's divisor as a simulation's table: the state is the last quotient terms. i0 the i1
    divisor's words, i2 the state's size n, i3 where: a (n x n), b0 (n), b1 (n), c (n) and d, one after another."""
    var n = a.i2
    for i in range(n * n + 3 * n + 1):  # the table
        w[unsafe_offset=a.i3 + i] = D64_ZERO
    var first = w[unsafe_offset=a.i0]
    var b0 = a.i3 + n * n
    var c = b0 + 2 * n
    for j in range(a.i1 - 1):  # the divisor's terms
        var v = ddiv(dneg(w[unsafe_offset=a.i0 + j + 1]), first)
        w[unsafe_offset=a.i3 + j] = v
        w[unsafe_offset=c + j] = v
        if j > 0:
            w[unsafe_offset=a.i3 + j * n + j - 1] = D64_ONE
    var over = ddiv(D64_ONE, first)
    w[unsafe_offset=b0] = over
    w[unsafe_offset=c + n] = over


@always_inline
def _pair_put(w: DW, at: Int, i: Int, re: D64, im: D64):
    w[unsafe_offset=at + 2 * i] = re
    w[unsafe_offset=at + 2 * i + 1] = im


#: what a pole is to the order (the low two bits of its word; how often it occurs stands above them): no place of its own (one above
#: the axis, or one whose conjugate is not given), a real one, the one below the axis of a pair
comptime ORDER_NONE = 0
comptime ORDER_REAL = 1
comptime ORDER_PAIR = 2


@always_inline
def order_words(n: Int) -> Int:
    """The words behind the ordered poles of FQ_ORDER (signal/form_steps.mojo): three that the host reads, then a pole's own."""
    return 3 + n


@always_inline
def _order_kind(e: Int, w: DW, a: StepArgs):
    """SC_ORDER_KIND, pole e of the i1 poles at i0: ORDER_* and how often it occurs, behind the three words at i3."""
    var re = w[unsafe_offset=a.i0 + 2 * e]
    var im = w[unsafe_offset=a.i0 + 2 * e + 1]
    var same = 0
    var paired = False
    for l in range(a.i1):  # the poles
        if deq(w[unsafe_offset=a.i0 + 2 * l], re):
            var other = w[unsafe_offset=a.i0 + 2 * l + 1]
            same += 1 if deq(other, im) else 0
            paired = paired or deq(other, dneg(im))
    var kind = ORDER_NONE
    if deq(im, D64_ZERO):
        kind = ORDER_REAL
    elif dlt(im, D64_ZERO) and paired:
        kind = ORDER_PAIR
    w[unsafe_offset=a.i3 + 3 + e] = UInt64(kind + 4 * same)


@always_inline
def _order_place(e: Int, w: DW, a: StepArgs):
    """SC_ORDER_PLACE, place_poles' order of the i1 poles at i0, at i2: the real ones rising, then the pairs, rising by the one below the
    axis, which stands first; equal ones as they are given. Pole e counts those before it."""
    var kind = Int(w[unsafe_offset=a.i3 + 3 + e]) & 3
    if kind == ORDER_NONE:
        return
    var re = w[unsafe_offset=a.i0 + 2 * e]
    var im = w[unsafe_offset=a.i0 + 2 * e + 1]
    var reals = 0
    var before = 0
    for l in range(a.i1):  # the poles
        var other = Int(w[unsafe_offset=a.i3 + 3 + l]) & 3
        reals += 1 if other == ORDER_REAL else 0
        if other != kind:
            continue
        var v = w[unsafe_offset=a.i0 + 2 * l]
        var u = w[unsafe_offset=a.i0 + 2 * l + 1]
        var level = deq(v, re) and deq(u, im)
        if dlt(v, re) or (deq(v, re) and dlt(u, im)) or (level and l < e):
            before += 1
    if kind == ORDER_REAL:
        _pair_put(w, a.i2, before, re, D64_ZERO)
        return
    _pair_put(w, a.i2, reals + 2 * before, re, im)
    _pair_put(w, a.i2, reals + 2 * before + 1, re, dneg(im))


@always_inline
def _order_facts(w: DW, a: StepArgs):
    """SC_ORDER_FACTS, at i3 three whole numbers: the poles placed (fewer or more than i1 where a complex one has no conjugate of its
    own), the real ones, and how often the most frequent one occurs."""
    var reals = 0
    var pairs = 0
    var most = 0
    for l in range(a.i1):  # the poles
        var word = Int(w[unsafe_offset=a.i3 + 3 + l])
        if word & 3 == ORDER_NONE:
            continue
        reals += 1 if word & 3 == ORDER_REAL else 0
        pairs += 1 if word & 3 == ORDER_PAIR else 0
        most = max(most, word // 4)
    w[unsafe_offset=a.i3] = UInt64(reals + 2 * pairs)
    w[unsafe_offset=a.i3 + 1] = UInt64(reals)
    w[unsafe_offset=a.i3 + 2] = UInt64(most)


@always_inline
def system_cell[CELL: Int](e: Int, w: DW, a: StepArgs):
    """Element e of the step CELL (module note)."""
    comptime if CELL == SC_TIMES:
        # (rows x i3) at i0 times (i3 x i4) at i1, into i2
        var i = e // a.i4
        var j = e - i * a.i4
        var s = D64_ZERO
        for l in range(a.i3):  # the inner index
            s = dadd(s, dmul(w[unsafe_offset=a.i0 + i * a.i3 + l], w[unsafe_offset=a.i1 + l * a.i4 + j]))
        w[unsafe_offset=a.i2 + e] = s
    elif CELL == SC_PLUS:
        # i0 and d0 times i1, into i2
        w[unsafe_offset=a.i2 + e] = dadd(w[unsafe_offset=a.i0 + e], dmul(a.d0, w[unsafe_offset=a.i1 + e]))
    elif CELL == SC_SCALED:
        # i0 times d0, into i1
        w[unsafe_offset=a.i1 + e] = dmul(w[unsafe_offset=a.i0 + e], a.d0)
    elif CELL == SC_UNIT:
        # the unit matrix of size i1 at i0
        w[unsafe_offset=a.i0 + e] = D64_ONE if e % (a.i1 + 1) == 0 else D64_ZERO
    elif CELL == SC_TURNED:
        # the i1 x i2 matrix at i0 turned over, into i3
        w[unsafe_offset=a.i3 + e] = w[unsafe_offset=a.i0 + (e % a.i1) * a.i2 + e // a.i1]
    elif CELL == SC_PIVOT:
        _pivot(w, a)
    elif CELL == SC_BELOW:
        _below(e, w, a)
    elif CELL == SC_BACK:
        _back(e, w, a)
    elif CELL == SC_NORM:
        _norm(w, a)
    elif CELL == SC_BLOCK:
        # the matrix of i1 columns at i0, times d0, into the block at i2 of a matrix of i3 columns
        w[unsafe_offset=a.i2 + (e // a.i1) * a.i3 + e % a.i1] = dmul(a.d0, w[unsafe_offset=a.i0 + e])
    elif CELL == SC_HOLD:
        _hold(e, w, a)
    elif CELL == SC_HELD:
        _held(e, w, a)
    elif CELL == SC_LEAD:
        _lead(w, a)
    elif CELL == SC_MOVED:
        _moved(w, a)
    elif CELL == SC_SLOWEST:
        _slowest(w, a)
    elif CELL == SC_SIDE:
        # response e at i0: one below 0 with an imaginary part of 0, at the frequency 0 (the words at i1), takes the sign that part has
        # just above 0, the response at i2
        var h = a.i0 + 2 * e
        if (deq(w[unsafe_offset=a.i1 + e], D64_ZERO) and deq(w[unsafe_offset=h + 1], D64_ZERO)
                and dlt(w[unsafe_offset=h], D64_ZERO)):
            w[unsafe_offset=h + 1] = dneg(D64_ZERO) if dlt(w[unsafe_offset=a.i2 + 1], D64_ZERO) else D64_ZERO
    elif CELL == SC_DIVISOR:
        _divisor(w, a)
    elif CELL == SC_MOST:
        # the largest size of the i1 words at i0, into FH_NORM; one that is no number stays
        var most = D64_ZERO
        for i in range(a.i1):  # a system's numbers
            var size = dabs(w[unsafe_offset=a.i0 + i])
            if not deq(size, size):
                most = size
                break
            most = dmax(most, size)
        w[unsafe_offset=FH_NORM] = most
    elif CELL == SC_BACKWARDS:
        # the i2 words at i0, the last first, at i1
        w[unsafe_offset=a.i1 + a.i2 - 1 - e] = w[unsafe_offset=a.i0 + e]
    elif CELL == SC_JOINED:
        # coefficient e of b (the i1 pairs at i0) times a (the i3 pairs at i2) conjugated and turned round, at i4
        var sum = CW(D64_ZERO, D64_ZERO)
        for i in range(max(0, e - a.i3 + 1), min(a.i1, e + 1)):  # b's coefficients
            var at = a.i2 + 2 * (a.i3 - 1 - (e - i))
            var other = CW(w[unsafe_offset=at], dneg(w[unsafe_offset=at + 1]))
            sum = cw_add(sum, cw_mul(CW(w[unsafe_offset=a.i0 + 2 * i], w[unsafe_offset=a.i0 + 2 * i + 1]), other))
        w[unsafe_offset=a.i4 + 2 * e] = sum.re
        w[unsafe_offset=a.i4 + 2 * e + 1] = sum.im
    elif CELL == SC_BY:
        # i0 times the word at i2, or (i3) 1 over it, into i1
        var by = w[unsafe_offset=a.i2]
        if a.i3 != 0:
            by = ddiv(D64_ONE, by)
        w[unsafe_offset=a.i1 + e] = dmul(w[unsafe_offset=a.i0 + e], by)
    elif CELL == SC_ORDER_KIND:
        _order_kind(e, w, a)
    elif CELL == SC_ORDER_PLACE:
        _order_place(e, w, a)
    elif CELL == SC_ORDER_FACTS:
        _order_facts(w, a)
    elif CELL == SC_POLES:
        # pole e of A - B K, from place_poles' (the i1 real ones at i0, each a pair's real part; then the first of each
        # conjugate pair), as the pair e at i2
        var first = e if e < a.i1 else a.i1 + (e - a.i1) // 2 * 2
        var im = D64_ZERO
        if e >= a.i1:
            im = w[unsafe_offset=a.i0 + 2 * first + 1]
            if first != e:
                im = dneg(im)
        w[unsafe_offset=a.i2 + 2 * e] = w[unsafe_offset=a.i0 + 2 * first]
        w[unsafe_offset=a.i2 + 2 * e + 1] = im
    elif CELL == SC_VECTORS:
        # entry e of the i1 x i1 eigenvectors as a pair at i3: from the words at i0, i2 columns of real poles and then the real
        # and imaginary columns of each pair; or (i4) the unit matrix
        var k = e % a.i1
        var re = D64_ONE if e // a.i1 == k else D64_ZERO
        var im = D64_ZERO
        if a.i4 == 0:
            var first = k if k < a.i2 else a.i2 + (k - a.i2) // 2 * 2
            re = w[unsafe_offset=a.i0 + e - k + first]
            if k >= a.i2:
                im = w[unsafe_offset=a.i0 + e - k + first + 1]
                if k == first:
                    im = dneg(im)
        w[unsafe_offset=a.i3 + 2 * e] = re
        w[unsafe_offset=a.i3 + 2 * e + 1] = im
    elif CELL == SC_ABOVE:
        # whether each of the i1 words at i0 is above 0 (1), at i2
        var above = UInt64(1)
        for i in range(a.i1):  # the numbers
            if not dgt(w[unsafe_offset=a.i0 + i], D64_ZERO):
                above = 0
        w[unsafe_offset=a.i2] = above
    elif CELL == SC_UNEVEN:
        # whether a pair of the i1 taps at i0, counted from both ends, differs (1), at i2: |h' - h| <= d0 + d1 |h| holds for a pair
        var uneven = UInt64(0)
        for i in range(a.i1 // 2):  # the taps
            var tap = w[unsafe_offset=a.i0 + i]
            if not dle(dabs(dsub(w[unsafe_offset=a.i0 + a.i1 - 1 - i], tap)), dadd(a.d0, dmul(a.d1, dabs(tap)))):
                uneven = 1
        w[unsafe_offset=a.i2] = uneven
    elif CELL == SC_TALLY:
        # run e of the i1 flags at i0: how many are 1 and how many 2, two whole numbers at i2
        var ones = 0
        var twos = 0
        for i in range(e * TALLY_RUN, min((e + 1) * TALLY_RUN, a.i1)):  # the run's flags
            ones += 1 if deq(w[unsafe_offset=a.i0 + i], D64_ONE) else 0
            twos += 1 if deq(w[unsafe_offset=a.i0 + i], D64_TWO) else 0
        w[unsafe_offset=a.i2 + 2 * e] = UInt64(ones)
        w[unsafe_offset=a.i2 + 2 * e + 1] = UInt64(twos)
    else:
        comptime assert CELL == SC_RAISED, "signal/system_cells.mojo: no such step"
        # word e at i0 behind i1 zeros, as the pair at i2 (a polynomial led by zeros)
        w[unsafe_offset=a.i2 + 2 * e] = D64_ZERO if e < a.i1 else w[unsafe_offset=a.i0 + e - a.i1]
        w[unsafe_offset=a.i2 + 2 * e + 1] = D64_ZERO
