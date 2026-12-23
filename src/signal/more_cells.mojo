# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE ELEMENT OF AN ANSWER OF scipy.signal's WINDOWS, WIENER FILTER, PEAKS, LINEAR SYSTEMS AND SEQUENCES (lane w752b,
2026-12-23), written once beside signal/samples_cells.mojo: signal/samples_run.mojo calls `more_cell[OP]` from the host's
tasks and from the one kernel, one thread an element, so every column makes the same words. The operands are three tables
of float64 words (a, b, c) and one of integers (q); the comment at each operation says what they hold.

  MC_WINDOW        one point of a window of signal/windows.mojo's codes (signal/design_words.mojo `win_value_unit`)
  MC_COSINE_SUM    one point of the windows that are sums of cosines about their middle: general_cosine, taylor, chebwin
  MC_NOISE         the sum of the local variances of one run of points (the Wiener filter's noise estimate)
  MC_WIENER        one point of the Wiener filter
  MC_*_COUNT       how many of a run of FLAG_RUN places are found (peaks, or relative extremes)
  MC_*_PLACE       the e-th place found: the run that holds it by the runs' sums (a binary search), then its place there
  MC_BASES         a peak's left and right base; MC_PROMINENCE its prominence; MC_WIDTH where the width's line meets x
  MC_FORCED        a linear system's state after one block of steps from rest
  MC_SIMULATE      an output, or a state, of a linear system at one step, from its block's first state
  MC_LEVEL         a response's size in decibels and its angle; MC_LINEAR a table read between its rows
  MC_COHERENCE     |Pxy|^2 / (Pxx Pyy) at one frequency of one line
  MC_REMAINDER     one term of a division's remainder
  MC_REGISTER_BIT  one bit of a shift register's sequence, by the powers of its step

THE BLOCKS OF A SIMULATION. x_{n+1} = A x_n + B0 u_n + B1 u_{n+1} is a chain by definition. Every block of LTI_BLOCK steps
is run from rest (MC_FORCED), the blocks' first states are carried through A^LTI_BLOCK on the host (one small product a
block), and every step is then run from its own block's first state: the same order of operations on every column.

Nothing here allocates, launches or keeps state."""
from std.bit import pop_count
from std.memory import bitcast
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, ddiv, deq, dfrom_int, dge, dgt, dle, dlog, dlt, dmul, dsub
from signal.design_words import CW, DW, cw_abs, dcos_sin, win_value_unit
from x_fft.r2r_body import datan2_words

comptime MIntPtr = MutPointer[Int64, MutAnyOrigin]

#: the first operation of this module (signal/samples_run.mojo)
comptime MC_FIRST = 64
comptime MC_WINDOW = 64
comptime MC_COSINE_SUM = 65
comptime MC_NOISE = 66
comptime MC_WIENER = 67
comptime MC_PEAK_COUNT = 68
comptime MC_PEAK_PLACE = 69
comptime MC_EXTREME_COUNT = 70
comptime MC_EXTREME_PLACE = 71
comptime MC_BASES = 72
comptime MC_PROMINENCE = 73
comptime MC_WIDTH = 74
comptime MC_FORCED = 75
comptime MC_SIMULATE = 76
comptime MC_REGISTER_BIT = 77
comptime MC_COHERENCE = 78
comptime MC_REMAINDER = 79
comptime MC_LEVEL = 80
comptime MC_LINEAR = 81

comptime _DECIBELS = bitcast[DType.uint64](Float64(8.685889638065035))  # 20 / log 10

#: the places one count covers, and the points one noise sum covers
comptime FLAG_RUN = 256
comptime NOISE_RUN = 1024
#: the steps of a simulation's block, and the most states a cell holds in its frame
comptime LTI_BLOCK = 64
comptime LTI_MAX_STATES = 64

#: the comparisons of argrelextrema
comptime CMP_GREATER = 0
comptime CMP_LESS = 1
comptime CMP_GREATER_EQUAL = 2
comptime CMP_LESS_EQUAL = 3


@always_inline
def _whole(v: Int) -> D64:
    """A whole number as the word an int64 answer stores."""
    return Int64(v).cast[DType.uint64]()


# ---------------------------------------------------------------- windows


@always_inline
def _cosine_sum(e: Int, a: DW, c: DW, q: MIntPtr) -> CW:
    """sum_k a_k cos(2 pi k t / D), t = 2 e - (m - 1): q[0] terms, q[1] D, q[2] m; divided by c[0]."""
    var terms = Int(q.unsafe_load(0))
    var turn = Int(q.unsafe_load(1))
    var t = 2 * e - (Int(q.unsafe_load(2)) - 1)
    var sum = D64_ZERO
    for k in range(terms):  # the terms, in order
        var at = (k * t) % turn
        if at < 0:
            at += turn
        sum = dadd(sum, dmul(a.unsafe_load(k), dcos_sin(at, turn).re))
    return CW(ddiv(sum, c.unsafe_load(0)), D64_ZERO)


# ---------------------------------------------------------------- the Wiener filter


@always_inline
def _local(e: Int, a: DW, q: MIntPtr) -> CW:
    """The mean and the variance of the window around point e, zeros past the edges. q: the axes nd, the window's size,
    then nd extents and nd window lengths; the window's elements in row-major order."""
    var nd = Int(q.unsafe_load(0))
    var size = Int(q.unsafe_load(1))
    var sum = D64_ZERO
    var squares = D64_ZERO
    for k in range(size):  # the window
        var rest = e
        var kept = k
        var at = 0
        var stride = 1
        var inside = True
        for d in range(nd - 1, -1, -1):  # the axes, last first
            var n = Int(q.unsafe_load(2 + d))
            var w = Int(q.unsafe_load(2 + nd + d))
            var i = rest % n - w // 2 + kept % w
            rest = rest // n
            kept = kept // w
            if i < 0 or i >= n:
                inside = False
            at += i * stride
            stride *= n
        if inside:
            var v = a.unsafe_load(at)
            sum = dadd(sum, v)
            squares = dadd(squares, dmul(v, v))
    var count = dfrom_int(size)
    var mean = ddiv(sum, count)
    return CW(mean, dsub(ddiv(squares, count), dmul(mean, mean)))


@always_inline
def _wiener(e: Int, a: DW, c: DW, q: MIntPtr) -> CW:
    var s = _local(e, a, q)
    var noise = c.unsafe_load(0)
    if dlt(s.im, noise):
        return CW(s.re, D64_ZERO)
    var kept = dsub(D64_ONE, ddiv(noise, s.im))
    return CW(dadd(dmul(dsub(a.unsafe_load(e), s.re), kept), s.re), D64_ZERO)


# ---------------------------------------------------------------- the places found


@always_inline
def _peak_right(i: Int, a: DW, n: Int) -> Int:
    """The last sample of the plateau that starts at i, when it is a local maximum; else -1."""
    if i < 1 or i >= n - 1:
        return -1
    var v = a.unsafe_load(i)
    if not dlt(a.unsafe_load(i - 1), v):
        return -1
    var ahead = i + 1
    while ahead < n - 1 and deq(a.unsafe_load(ahead), v):  # the plateau
        ahead += 1
    return ahead - 1 if dlt(a.unsafe_load(ahead), v) else -1


@always_inline
def _compared(x: D64, y: D64, how: Int) -> Bool:
    if how == CMP_GREATER:
        return dgt(x, y)
    if how == CMP_LESS:
        return dlt(x, y)
    if how == CMP_GREATER_EQUAL:
        return dge(x, y)
    return dle(x, y)


@always_inline
def _extreme(e: Int, a: DW, q: MIntPtr) -> Int:
    """e when its value compares with every neighbour within the order along the axis, else -1. q[1] the axis's length,
    q[2] the values interleaved, q[3] the comparison, q[4] the order, q[5] 1: the axis wraps (0: its end repeats)."""
    var n = Int(q.unsafe_load(1))
    var inner = Int(q.unsafe_load(2))
    var how = Int(q.unsafe_load(3))
    var wraps = q.unsafe_load(5) != 0
    var i = (e // inner) % n
    var base = e - i * inner
    var v = a.unsafe_load(e)
    for shift in range(1, Int(q.unsafe_load(4)) + 1):  # the neighbours
        var up = i + shift
        var down = i - shift
        if wraps:
            up = up % n
            down = down % n
            down = down + n if down < 0 else down
        else:
            up = min(up, n - 1)
            down = max(down, 0)
        if not (_compared(v, a.unsafe_load(base + up * inner), how)
                and _compared(v, a.unsafe_load(base + down * inner), how)):
            return -1
    return e


@always_inline
def _found[PEAKS: Bool](i: Int, a: DW, q: MIntPtr) -> Int:
    comptime if PEAKS:
        return _peak_right(i, a, Int(q.unsafe_load(0)))
    else:
        return _extreme(i, a, q)


@always_inline
def _count[PEAKS: Bool](e: Int, a: DW, q: MIntPtr) -> CW:
    """q[0]: the places; run e's."""
    var total = Int(q.unsafe_load(0))
    var n = 0
    for i in range(e * FLAG_RUN, min((e + 1) * FLAG_RUN, total)):  # the run's places
        if _found[PEAKS](i, a, q) >= 0:
            n += 1
    return CW(_whole(n), D64_ZERO)


@always_inline
def _place[PEAKS: Bool](e: Int, a: DW, q: MIntPtr) -> CW:
    """The e-th place and what `_found` answers there; q[6] runs, then from q[8] how many are found before each run."""
    var lo = 0
    var hi = Int(q.unsafe_load(6))
    while hi - lo > 1:  # the last run that starts at or before e
        var mid = (lo + hi) // 2
        if Int(q.unsafe_load(8 + mid)) <= e:
            lo = mid
        else:
            hi = mid
    var left = e - Int(q.unsafe_load(8 + lo))
    var total = Int(q.unsafe_load(0))
    for i in range(lo * FLAG_RUN, min((lo + 1) * FLAG_RUN, total)):  # the run's places
        var r = _found[PEAKS](i, a, q)
        if r >= 0:
            if left == 0:
                return CW(_whole(i), _whole(r))
            left -= 1
    return CW(_whole(-1), _whole(-1))


# ---------------------------------------------------------------- a peak's properties


@always_inline
def _base(a: DW, peak: Int, end: Int, step: Int) -> Int:
    """The place of the least value between a peak and the first higher sample, or `end`; the nearest one of equals."""
    var top = a.unsafe_load(peak)
    var least = top
    var base = peak
    var i = peak
    while (i >= end if step < 0 else i <= end):  # outwards from the peak
        var v = a.unsafe_load(i)
        if not dle(v, top):
            break
        if dlt(v, least):
            least = v
            base = i
        i += step
    return base


@always_inline
def _bases(e: Int, a: DW, q: MIntPtr) -> CW:
    """q[0] the samples, q[1] the window (below 2: none), then the peaks from q[2]. (left base, right base)"""
    var n = Int(q.unsafe_load(0))
    var window = Int(q.unsafe_load(1))
    var peak = Int(q.unsafe_load(2 + e))
    var first = 0
    var last = n - 1
    if window >= 2:
        first = max(peak - window // 2, 0)
        last = min(peak + window // 2, n - 1)
    return CW(_whole(_base(a, peak, first, -1)), _whole(_base(a, peak, last, 1)))


@always_inline
def _prominence(e: Int, a: DW, q: MIntPtr) -> CW:
    var peak = Int(q.unsafe_load(2 + e))
    var at = _bases(e, a, q)
    var left = a.unsafe_load(Int(at.re))
    var right = a.unsafe_load(Int(at.im))
    return CW(dsub(a.unsafe_load(peak), right if dlt(left, right) else left), D64_ZERO)


@always_inline
def _width(e: Int, a: DW, b: DW, q: MIntPtr) -> CW:
    """b: a height a peak; q[1] the peaks' count, then the peaks, the left and the right bases from q[2]. Where the line
    at that height first meets x on either side, by linear interpolation."""
    var peaks = Int(q.unsafe_load(1))
    var peak = Int(q.unsafe_load(2 + e))
    var first = Int(q.unsafe_load(2 + peaks + e))
    var last = Int(q.unsafe_load(2 + 2 * peaks + e))
    var height = b.unsafe_load(e)
    var i = peak
    while i > first and dlt(height, a.unsafe_load(i)):  # to the left
        i -= 1
    var left = dfrom_int(i)
    var v = a.unsafe_load(i)
    if dlt(v, height):
        left = dadd(left, ddiv(dsub(height, v), dsub(a.unsafe_load(i + 1), v)))
    i = peak
    while i < last and dlt(height, a.unsafe_load(i)):  # to the right
        i += 1
    var right = dfrom_int(i)
    v = a.unsafe_load(i)
    if dlt(v, height):
        right = dsub(right, ddiv(dsub(height, v), dsub(a.unsafe_load(i - 1), v)))
    return CW(left, right)


# ---------------------------------------------------------------- a linear system


@always_inline
def _advance(mut x: Array[UInt64, LTI_MAX_STATES], a: DW, b: DW, s: Int, m: Int, first: Int, steps: Int):
    """`steps` steps from step `first`. a: A (s x s), B0 and B1 (s x m), row-major; b: the inputs, m a step."""
    var next = Array[UInt64, LTI_MAX_STATES](fill=UInt64(0))
    for n in range(first, first + steps):  # the steps, in order
        for i in range(s):  # the states
            var v = D64_ZERO
            for j in range(s):  # the states before
                v = dadd(v, dmul(a.unsafe_load(i * s + j), x[j]))
            for j in range(m):  # the inputs
                v = dadd(v, dmul(a.unsafe_load(s * s + i * m + j), b.unsafe_load(n * m + j)))
                v = dadd(v, dmul(a.unsafe_load(s * s + s * m + i * m + j), b.unsafe_load((n + 1) * m + j)))
            next[i] = v
        for i in range(s):  # the states
            x[i] = next[i]


@always_inline
def _forced(e: Int, a: DW, b: DW, q: MIntPtr) -> CW:
    """State e % s after block e // s from rest. q: s states, m inputs."""
    var s = Int(q.unsafe_load(0))
    var block = e // s
    var x = Array[UInt64, LTI_MAX_STATES](fill=UInt64(0))
    _advance(x, a, b, s, Int(q.unsafe_load(1)), block * LTI_BLOCK, LTI_BLOCK)
    return CW(x[e - block * s], D64_ZERO)


@always_inline
def _simulate(e: Int, a: DW, b: DW, c: DW, q: MIntPtr) -> CW:
    """Column e % cols at step e // cols: the outputs C x + D u (q[3] 0), or the states (1). q: s states, m inputs, cols,
    the kind. a: `_advance`'s, then C (cols x s) and D (cols x m); c: each block's first state."""
    var s = Int(q.unsafe_load(0))
    var m = Int(q.unsafe_load(1))
    var cols = Int(q.unsafe_load(2))
    var n = e // cols
    var col = e - n * cols
    var block = n // LTI_BLOCK
    var x = Array[UInt64, LTI_MAX_STATES](fill=UInt64(0))
    for i in range(s):  # the states
        x[i] = c.unsafe_load(block * s + i)
    _advance(x, a, b, s, m, block * LTI_BLOCK, n - block * LTI_BLOCK)
    if q.unsafe_load(3) != 0:
        return CW(x[col], D64_ZERO)
    var at = s * s + 2 * s * m
    var v = D64_ZERO
    for j in range(s):  # the states
        v = dadd(v, dmul(a.unsafe_load(at + col * s + j), x[j]))
    at += cols * s
    for j in range(m):  # the inputs
        v = dadd(v, dmul(a.unsafe_load(at + col * m + j), b.unsafe_load(n * m + j)))
    return CW(v, D64_ZERO)


@always_inline
def _linear(e: Int, a: DW, b: DW, c: DW, q: MIntPtr) -> CW:
    """Column e % q[1] at the time (e // q[1]) c[0], on the line through the two given times around it (past the ends, the
    first or the last two). a: q[0] times, ascending; b: their values, q[1] a time."""
    var count = Int(q.unsafe_load(0))
    var cols = Int(q.unsafe_load(1))
    var row = e // cols
    var col = e - row * cols
    var t = dmul(dfrom_int(row), c.unsafe_load(0))
    var lo = 0
    var hi = count - 1
    while hi - lo > 1:  # the last given time at or before t
        var mid = (lo + hi) // 2
        if dle(a.unsafe_load(mid), t):
            lo = mid
        else:
            hi = mid
    var t0 = a.unsafe_load(lo)
    var v0 = b.unsafe_load(lo * cols + col)
    var rise = dsub(b.unsafe_load((lo + 1) * cols + col), v0)
    var share = ddiv(dsub(t, t0), dsub(a.unsafe_load(lo + 1), t0))
    return CW(dadd(v0, dmul(rise, share)), D64_ZERO)


@always_inline
def _register_bit(e: Int, a: DW, q: MIntPtr) -> CW:
    """The register's first bit after its steps. a: the start's bits as one word, then for each power 2^p of the step one
    word a row (q[0] bits, q[1] powers): new bit i is the parity of the row and the old bits; q[2] the steps before
    element 0."""
    var bits = Int(q.unsafe_load(0))
    var steps = e + Int(q.unsafe_load(2))
    var state = a.unsafe_load(0)
    for p in range(Int(q.unsafe_load(1))):  # the powers of the step
        if (steps >> p) & 1 == 1:
            var made = UInt64(0)
            for i in range(bits):  # the rows
                var parity = pop_count(state & a.unsafe_load(1 + p * bits + i)) & UInt64(1)
                made |= parity << UInt64(i)
            state = made
    return CW(state & UInt64(1), D64_ZERO)


@always_inline
def _coherence(e: Int, a: DW, b: DW, q: MIntPtr) -> CW:
    """|Pxy|^2 / Pxx / Pyy. a: Pxy, complex; b: Pxx, then Pyy from q[1]; q[0] the axes, from q[2] their lengths, then each
    axis's steps in Pxx and Pyy (0: repeated)."""
    var axes = Int(q.unsafe_load(0))
    var rest = e
    var i = 0
    var j = Int(q.unsafe_load(1))
    for d in range(axes - 1, -1, -1):  # the axes, last first
        var n = Int(q.unsafe_load(2 + d))
        var at = rest % n
        rest = rest // n
        i += at * Int(q.unsafe_load(2 + axes + 2 * d))
        j += at * Int(q.unsafe_load(3 + axes + 2 * d))
    var re = a.unsafe_load(2 * e)
    var im = a.unsafe_load(2 * e + 1)
    var power = dadd(dmul(re, re), dmul(im, im))
    return CW(ddiv(ddiv(power, b.unsafe_load(i)), b.unsafe_load(j)), D64_ZERO)


@always_inline
def _remainder(e: Int, a: DW, b: DW, c: DW, q: MIntPtr) -> CW:
    """a[e] less the convolution of c (q[0] terms) and b (q[1] terms) there, c's terms in order."""
    var v = a.unsafe_load(e)
    var terms = Int(q.unsafe_load(1))
    for j in range(Int(q.unsafe_load(0))):  # the divisor's terms
        if e - j >= 0 and e - j < terms:
            v = dsub(v, dmul(c.unsafe_load(j), b.unsafe_load(e - j)))
    return CW(v, D64_ZERO)


@always_inline
def more_cell[OP: Int](e: Int, a: DW, b: DW, c: DW, q: MIntPtr) -> CW:
    """Element e of the answer (module note)."""
    comptime if OP == MC_WINDOW:
        # q: the code, its parameters' count, 1 when the centre is None, the length, 1 for a symmetric window; c: p0, p1
        var w = win_value_unit(e, Int(q.unsafe_load(0)), c.unsafe_load(0), c.unsafe_load(1), Int(q.unsafe_load(1)),
                               q.unsafe_load(2) != 0, Int(q.unsafe_load(3)), q.unsafe_load(4) != 0)
        return CW(w, D64_ZERO)
    elif OP == MC_COSINE_SUM:
        return _cosine_sum(e, a, c, q)
    elif OP == MC_NOISE:
        # the points are counted after the window's lengths
        var nd = Int(q.unsafe_load(0))
        var total = Int(q.unsafe_load(2 + 2 * nd))
        var sum = D64_ZERO
        for i in range(e * NOISE_RUN, min((e + 1) * NOISE_RUN, total)):  # the run's points, in order
            sum = dadd(sum, _local(i, a, q).im)
        return CW(sum, D64_ZERO)
    elif OP == MC_WIENER:
        return _wiener(e, a, c, q)
    elif OP == MC_PEAK_COUNT:
        return _count[True](e, a, q)
    elif OP == MC_PEAK_PLACE:
        return _place[True](e, a, q)
    elif OP == MC_EXTREME_COUNT:
        return _count[False](e, a, q)
    elif OP == MC_EXTREME_PLACE:
        return _place[False](e, a, q)
    elif OP == MC_BASES:
        return _bases(e, a, q)
    elif OP == MC_PROMINENCE:
        return _prominence(e, a, q)
    elif OP == MC_WIDTH:
        return _width(e, a, b, q)
    elif OP == MC_FORCED:
        return _forced(e, a, b, q)
    elif OP == MC_SIMULATE:
        return _simulate(e, a, b, c, q)
    elif OP == MC_LEVEL:
        # a: a complex response; its size in decibels and its angle in radians
        var h = CW(a.unsafe_load(2 * e), a.unsafe_load(2 * e + 1))
        return CW(dmul(_DECIBELS, dlog(cw_abs(h))), datan2_words(h.im, h.re))
    elif OP == MC_LINEAR:
        return _linear(e, a, b, c, q)
    elif OP == MC_COHERENCE:
        return _coherence(e, a, b, q)
    elif OP == MC_REMAINDER:
        return _remainder(e, a, b, c, q)
    else:
        comptime assert OP == MC_REGISTER_BIT, "signal/more_cells.mojo: unknown operation"
        return _register_bit(e, a, q)
