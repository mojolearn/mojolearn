# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE ELEMENT OF AN ANSWER OF scipy.signal's WINDOWS, WIENER FILTER, PEAKS, LINEAR SYSTEMS AND SEQUENCES (lane w752b,
2026-12-23), written once beside signal/samples_cells.mojo: signal/samples_run.mojo calls `more_cell[OP]` from the host's
tasks and from the one kernel, one thread an element, so every column makes the same words. The operands are three tables
of float64 words (a, b, c) and one of integers (q); the comment at each operation says what they hold.

  MC_WINDOW        one point of a window of signal/windows.mojo's codes (signal/design_words.mojo `win_value_unit`)
  MC_COSINE_SUM    one point of the windows that are sums of cosines about their middle: general_cosine, taylor, chebwin
  MC_CHEBYSHEV     one sample of the Chebyshev polynomial whose transform is chebwin
  MC_TOP, MC_SHARE the greatest of a run of points; a point over the greatest of all (chebwin)
  MC_SUM, MC_DERIVED  the sum of a run of points; one point of the Kaiser-Bessel derived window, by the runs' sums
  MC_NOISE         the sum of the local variances of one run of points (the Wiener filter's noise estimate)
  MC_WIENER        one point of the Wiener filter
  MC_*_COUNT       how many of a run of FLAG_RUN places are found (peaks, or relative extremes)
  MC_*_PLACE       the e-th place found: the run that holds it by the runs' sums (a binary search), then its place there
  MC_BASES         a peak's left and right base; MC_WIDTH where the width's line meets x
  MC_LEVEL         a response's size in decibels and its angle; MC_LINEAR a table read between its rows
  MC_TURNS         the whole turns a run of angles takes back; MC_UNWRAPPED a size, and its angle without jumps, in degrees
  MC_COHERENCE     |Pxy|^2 / (Pxx Pyy) at one frequency of one line
  MC_REMAINDER     one term of a division's remainder
  MC_REGISTER_BIT  one bit of a shift register's sequence, by the powers of its step
  MC_TAKEN         the sample at one place of a list of places (what a peak's host steps read of a signal on the device)
  MC_IMPULSE       one word at one place, zero elsewhere
  MC_ROOT, MC_SPIRAL, MC_ARC  one point of a chirp transform: a root of one, a power of a ratio, a frequency's place
  MC_PRODUCT, MC_RADIAL  one tap of a filter of two dimensions: the product of two filters' taps, or one filter read at
                   the place's distance from the middle
  MC_COMB_*        a window's samples a whole number of steps apart added up: their squared sizes, or against another window
  MC_DUAL, MC_DUAL_CLOSEST  one sample of the canonical dual window, and of the dual window closest to another one
  MC_DUAL_ABOVE, MC_DUAL_BELOW  the two sums of that window's best factor over one run of samples
  MC_STATE_RESPONSE  the frequency response of a system of matrices at one point (`state_response`)

THE BLOCKS OF A SIMULATION. x_{n+1} = A x_n + B0 u_n + B1 u_{n+1} is a chain by definition. Every block of LTI_BLOCK steps
is run from rest (`forced_block`); the blocks' first states, a chain over the blocks, are a scan of those with the powers of
A^LTI_BLOCK, one launch each time the reach doubles (`carried_state`, signal/samples_run.mojo `carry_run`); then every block
is run from its first state, one thread a block (`simulate_block`): the same order of operations on every column.

Nothing here allocates, launches or keeps state."""
from std.bit import pop_count
from std.memory import bitcast
from core.atan_d64 import datan2_words
from core.d64_math import D64_PI, dcosh, dcospi, dsinpi
from core.d64_words import (
    D64, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dfrom_int, dge, dgt, dle, dlog, dlt, dmax, dmul,
    dneg, dsqrt, dsub, dto_int,
)
from core.special_d64 import sd_log1p_core
from core.special_elem_d64 import sx_sincos
from signal.design_words import (
    CW, DW, cw_abs, cw_abs2, cw_add, cw_conj, cw_div, cw_get, cw_mul, cw_set, cw_sub, dcos_sin, win_value_unit,
)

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
comptime MC_WIDTH = 73
comptime MC_REGISTER_BIT = 74
comptime MC_COHERENCE = 75
comptime MC_REMAINDER = 76
comptime MC_LEVEL = 77
comptime MC_LINEAR = 78
comptime MC_IMPULSE = 79
comptime MC_TURNS = 80
comptime MC_UNWRAPPED = 81
comptime MC_CHEBYSHEV = 82
comptime MC_TOP = 83
comptime MC_SHARE = 84
comptime MC_SUM = 85
comptime MC_DERIVED = 86
comptime MC_ROOT = 87
comptime MC_SPIRAL = 88
comptime MC_ARC = 89
comptime MC_PRODUCT = 90
comptime MC_RADIAL = 91
comptime MC_COMB_POWER = 92
comptime MC_COMB_CROSS = 93
comptime MC_DUAL = 94
comptime MC_DUAL_ABOVE = 95
comptime MC_DUAL_BELOW = 96
comptime MC_DUAL_CLOSEST = 97
comptime MC_STATE_RESPONSE = 98  # no cell of `more_cell`: `state_response`, which holds words of its own
#: the samples of a window one unit of MC_DUAL_ABOVE / MC_DUAL_BELOW adds
comptime DUAL_RUN = 256

comptime _DECIBELS = bitcast[DType.uint64](Float64(8.685889638065035))  # 20 / log 10
comptime _TWO_PI = bitcast[DType.uint64](Float64(6.283185307179586))
comptime _DEGREES = bitcast[DType.uint64](Float64(180.0))

comptime MC_TAKEN = 99

#: the places one count covers, and the points one noise sum covers
comptime FLAG_RUN = 256
comptime NOISE_RUN = 1024
#: the steps of a simulation's block, and the most states a cell holds in its frame (a frame is reserved for every thread of
#: a device, so it stays about a kilobyte; more states are held in the run's buffer)
comptime LTI_BLOCK = 64
comptime LTI_FRAME_STATES = 64
#: what one item of signal/samples_run.mojo `blocks_run` is: a block's last states from rest, a block's steps, or a point of a
#: state space's frequency response
comptime BLOCK_FORCED = 0
comptime BLOCK_STEPS = 1
comptime BLOCK_RESPONSE = 2
#: the most axes of an array (core/fn_entry_kit.mojo FN_SHAPE_WORDS - 1)
comptime MC_MAX_AXES = 8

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


@always_inline
def _chebyshev(k: Int, c: DW, q: MIntPtr) -> CW:
    """The Chebyshev polynomial of degree m - 1 at x = beta cos(pi k / m). c[0] beta; q[0] m."""
    var m = Int(q.unsafe_load(0))
    var order = dfrom_int(m - 1)
    var x = dmul(c.unsafe_load(0), dcos_sin(k, 2 * m).re)
    var size = dabs(x)
    var v: D64
    if dgt(size, D64_ONE):
        # cosh(order acosh |x|), acosh |x| = log1p(p + sqrt(p (|x| + 1))), p = |x| - 1; an odd degree keeps the sign
        var past = dsub(size, D64_ONE)
        v = dcosh(dmul(order, sd_log1p_core(dadd(past, dsqrt(dmul(past, dadd(size, D64_ONE)))))))
        if dlt(x, D64_ZERO) and m % 2 == 0:
            v = dneg(v)
    else:
        # cos(order acos x), acos x the angle of (x, sqrt(1 - x^2)), in half turns for the cosine
        var angle = datan2_words(dsqrt(dmul(dsub(D64_ONE, x), dadd(D64_ONE, x))), x)
        v = dcospi(ddiv(dmul(order, angle), D64_PI))
    return CW(v, D64_ZERO)


@always_inline
def _derived(e: Int, a: DW, c: DW, q: MIntPtr) -> CW:
    """sqrt(S_i / S_h) at i = e, or as far from the other end: S_i the sum of a's first i + 1 points. q[0] the window's
    length 2 h; c: the sum of a before each run of FLAG_RUN points, then S_h."""
    var length = Int(q.unsafe_load(0))
    var i = min(e, length - 1 - e)
    var run = i // FLAG_RUN
    var sum = D64_ZERO
    for j in range(run * FLAG_RUN, i + 1):  # the run's points, in order
        sum = dadd(sum, a.unsafe_load(j))
    var whole = c.unsafe_load((length // 2 + FLAG_RUN) // FLAG_RUN)
    return CW(dsqrt(ddiv(dadd(c.unsafe_load(run), sum), whole)), D64_ZERO)


# ---------------------------------------------------------------- the Wiener filter


@always_inline
def _local(e: Int, a: DW, q: MIntPtr) -> CW:
    """The mean and the variance of the window around point e, zeros past the edges. q: the axes nd, the window's size,
    then nd extents and nd window lengths; the window's elements in row-major order."""
    var nd = Int(q.unsafe_load(0))
    var size = Int(q.unsafe_load(1))
    var sum = D64_ZERO
    var squares = D64_ZERO
    # the part of the window that lies on the array: its first place and its lengths on each axis, once a point
    var low = Array[Int, MC_MAX_AXES](fill=0)
    var long = Array[Int, MC_MAX_AXES](fill=1)
    var strides = Array[Int, MC_MAX_AXES](fill=1)
    var rest = e
    var stride = 1
    var lines = 1
    for d in range(nd - 1, -1, -1):  # the axes, last first
        var n = Int(q.unsafe_load(2 + d))
        var w = Int(q.unsafe_load(2 + nd + d))
        var first = rest % n - w // 2
        rest = rest // n
        low[d] = max(first, 0)
        long[d] = min(first + w, n) - low[d]
        strides[d] = stride
        stride *= n
        if d < nd - 1:
            lines *= long[d]
    var inner = long[nd - 1]
    for line in range(lines):  # the window's lines along the last axis, in row-major order
        var place = line
        var at = low[nd - 1]
        for d in range(nd - 2, -1, -1):  # the other axes, last first
            at += (low[d] + place % long[d]) * strides[d]
            place = place // long[d]
        for j in range(inner):  # the line
            var v = a.unsafe_load(at + j)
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


# THE STATES of a step and of the one after it, 2 s words, are held in the cell's own frame where they fit
# (LTI_FRAME_STATES) and past that (WIDE, chosen once a launch by signal/lti_fn.mojo) in `own`, the block's words of the
# run's buffer: the same steps in the same order, whatever holds them.


@always_inline
def _held[WIDE: Bool](frame: Array[UInt64, 2 * LTI_FRAME_STATES], own: DW, at: Int) -> D64:
    comptime if WIDE:
        return own[unsafe_offset=at]
    else:
        return frame[at]


@always_inline
def _hold[WIDE: Bool](mut frame: Array[UInt64, 2 * LTI_FRAME_STATES], own: DW, at: Int, v: D64):
    comptime if WIDE:
        own[unsafe_offset=at] = v
    else:
        frame[at] = v


@always_inline
def _advance[WIDE: Bool](mut frame: Array[UInt64, 2 * LTI_FRAME_STATES], own: DW, now: Int, then: Int, a: DW, b: DW, s: Int,
                         m: Int, n: Int):
    """Step n: the states at `then` from those at `now`. a: A (s x s), B0 and B1 (s x m), row-major; b: the inputs, m a
    step."""
    for i in range(s):  # the states
        var v = D64_ZERO
        for j in range(s):  # the states before
            v = dadd(v, dmul(a.unsafe_load(i * s + j), _held[WIDE](frame, own, now + j)))
        for j in range(m):  # the inputs
            v = dadd(v, dmul(a.unsafe_load(s * s + i * m + j), b.unsafe_load(n * m + j)))
            v = dadd(v, dmul(a.unsafe_load(s * s + s * m + i * m + j), b.unsafe_load((n + 1) * m + j)))
        _hold[WIDE](frame, own, then + i, v)


@always_inline
def forced_block[WIDE: Bool](block: Int, a: DW, b: DW, q: MIntPtr, dst: DW, own: DW):
    """The state after a block of steps from rest: two steps a turn, so no state is copied. q: s states, m inputs; `own`:
    WIDE's 2 s words."""
    var s = Int(q.unsafe_load(0))
    var m = Int(q.unsafe_load(1))
    var frame = Array[UInt64, 2 * LTI_FRAME_STATES](fill=UInt64(0))
    comptime if WIDE:
        for i in range(s):  # the states
            own[unsafe_offset=i] = D64_ZERO
    var first = block * LTI_BLOCK
    for n in range(first, first + LTI_BLOCK, 2):  # the block's steps, in order (LTI_BLOCK is even)
        _advance[WIDE](frame, own, 0, s, a, b, s, m, n)
        _advance[WIDE](frame, own, s, 0, a, b, s, m, n + 1)
    for i in range(s):  # the states
        dst.unsafe_store(block * s + i, _held[WIDE](frame, own, i))


@always_inline
def carried_state(e: Int, p: DW, f: DW, s: Int, reach: Int) -> D64:
    """State e of the blocks' rows (s states a row) after one step of their scan: row b's own part and `reach` rows' of the
    ones before it, f[b] + p f[b - reach], p the system's power over `reach` blocks. A state at rest adds nothing, however
    large its column of the power is."""
    var v = f.unsafe_load(e)
    var row = e // s
    if row < reach:
        return v
    var line = (e - row * s) * s
    var from_at = (row - reach) * s
    for j in range(s):  # the states of the row before
        var x = f.unsafe_load(from_at + j)
        if x << 1 != 0:
            v = dadd(v, dmul(p.unsafe_load(line + j), x))
    return v


@always_inline
def simulate_block[WIDE: Bool](block: Int, a: DW, b: DW, c: DW, q: MIntPtr, dst: DW, states: DW, own: DW):
    """Every step of a block: its outputs C x + D u at dst and (q[4] 1) its states at `states`, a row a step. q: s
    states, m inputs, the outputs, the steps of the whole simulation; a: `_advance`'s, then C (outputs x s) and D (outputs
    x m); c: each block's first state; `own`: WIDE's 2 s words."""
    var s = Int(q.unsafe_load(0))
    var m = Int(q.unsafe_load(1))
    var cols = Int(q.unsafe_load(2))
    var count = Int(q.unsafe_load(3))
    var kept = q.unsafe_load(4) != 0
    var gain = s * s + 2 * s * m
    var through = gain + cols * s
    var frame = Array[UInt64, 2 * LTI_FRAME_STATES](fill=UInt64(0))
    var now = 0
    for i in range(s):  # the states
        _hold[WIDE](frame, own, i, c.unsafe_load(block * s + i))
    var first = block * LTI_BLOCK
    for n in range(first, min(first + LTI_BLOCK, count)):  # the block's steps, in order
        if n > first:
            _advance[WIDE](frame, own, now, s - now, a, b, s, m, n - 1)
            now = s - now
        for col in range(cols):  # the outputs
            var v = D64_ZERO
            for j in range(s):  # the states
                v = dadd(v, dmul(a.unsafe_load(gain + col * s + j), _held[WIDE](frame, own, now + j)))
            for j in range(m):  # the inputs
                v = dadd(v, dmul(a.unsafe_load(through + col * m + j), b.unsafe_load(n * m + j)))
            dst.unsafe_store(n * cols + col, dcanon(v))
        if kept:
            for i in range(s):  # the states
                states.unsafe_store(n * s + i, dcanon(_held[WIDE](frame, own, now + i)))


@always_inline
def state_response(e: Int, a: DW, c: DW, q: MIntPtr, own: DW) -> CW:
    """C (z I - H)^-1 B + D at z = i c[e], or at z = exp(i c[e]) where q[1] is 1. q[0]: n states. a: H (n x n, zero below its
    first subdiagonal) by columns, then B (n), C (n) and D; `own`: 4 n words.

    M = z I - H is made triangular from its last row up, by one combination of two neighbouring columns a row, the larger
    entry of the row the pivot: the column that is finished gives the next unknown of M' x = B, its part of the sum, and
    what B is after it, and is not needed again. So a point holds one column and the right side, n complex numbers each."""
    var n = Int(q.unsafe_load(0))
    var given = n * n               # B
    var taken = given + n           # C
    var sum = CW(a.unsafe_load(taken + n), D64_ZERO)
    if n == 0:
        return sum
    var z = CW(D64_ZERO, c.unsafe_load(e))
    if q.unsafe_load(1) != 0:
        var sc = sx_sincos(c.unsafe_load(e))
        z = CW(sc[1], sc[0])
    var right = own.unsafe_offset(2 * n)
    for i in range(n):  # the states
        cw_set(own, i, CW(dneg(a.unsafe_load((n - 1) * n + i)), D64_ZERO))
        cw_set(right, i, CW(a.unsafe_load(given + i), D64_ZERO))
    cw_set(own, n - 1, cw_add(cw_get(own, n - 1), z))
    var weight = CW(a.unsafe_load(taken + n - 1), D64_ZERO)  # C's combination of the column held
    for j in range(n - 1, 0, -1):  # the rows, the last first
        var next = (j - 1) * n                              # column j - 1 of H; row j's entry of it in M is `low`
        var low = CW(dneg(a.unsafe_load(next + j)), D64_ZERO)
        var pivot = cw_get(own, j)
        var other = CW(a.unsafe_load(taken + j - 1), D64_ZERO)
        if dge(cw_abs2(pivot), dmul(low.re, low.re)):
            # the column held is finished; what is left of its neighbour is held
            var f = cw_div(low, pivot)
            var x = cw_div(cw_get(right, j), pivot)
            for i in range(j):  # the rows above
                var v = cw_get(own, i)
                cw_set(right, i, cw_sub(cw_get(right, i), cw_mul(x, v)))
                cw_set(own, i, cw_sub(CW(dneg(a.unsafe_load(next + i)), D64_ZERO), cw_mul(f, v)))
            cw_set(own, j - 1, cw_add(cw_get(own, j - 1), z))
            sum = cw_add(sum, cw_mul(x, weight))
            weight = cw_sub(other, cw_mul(f, weight))
        else:
            # the neighbour is finished; what is left of the column held is held on
            var f = cw_div(pivot, low)
            var x = cw_div(cw_get(right, j), low)
            for i in range(j):  # the rows above
                var u = CW(dneg(a.unsafe_load(next + i)), D64_ZERO)
                cw_set(right, i, cw_sub(cw_get(right, i), cw_mul(x, u)))
                cw_set(own, i, cw_sub(cw_get(own, i), cw_mul(f, u)))
            cw_set(right, j - 1, cw_sub(cw_get(right, j - 1), cw_mul(x, z)))
            cw_set(own, j - 1, cw_sub(cw_get(own, j - 1), cw_mul(f, z)))
            sum = cw_add(sum, cw_mul(x, other))
            weight = cw_sub(weight, cw_mul(f, other))
    return cw_add(sum, cw_mul(cw_div(cw_get(right, 0), cw_get(own, 0)), weight))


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
def _turn_back(i: Int, a: DW) -> Int:
    """The turn that takes angle i back within half a turn of the one before it (numpy.unwrap): -1, 0 or 1. a:
    MC_LEVEL's pairs, their angles in [-pi, pi]."""
    var jump = dsub(a.unsafe_load(2 * i + 1), a.unsafe_load(2 * i - 1))
    if dgt(jump, D64_PI):
        return -1
    return 1 if dlt(jump, dneg(D64_PI)) else 0


@always_inline
def _unwrapped(e: Int, a: DW, q: MIntPtr) -> CW:
    """The size as it is, and the angle with every turn up to it taken back, in degrees. q[1 + r]: the turns before run r."""
    var run = e // FLAG_RUN
    var turns = Int(q.unsafe_load(1 + run))
    for i in range(max(run * FLAG_RUN, 1), e + 1):  # the run's angles up to it
        turns += _turn_back(i, a)
    var angle = dadd(a.unsafe_load(2 * e + 1), dmul(_TWO_PI, dfrom_int(turns)))
    return CW(a.unsafe_load(2 * e), ddiv(dmul(angle, _DEGREES), D64_PI))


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
def _spiral(e: Int, a: DW, c: DW) -> CW:
    """c[0], c[1] times ratio^-e. a: 1, then the squarings of 1 / ratio, complex: the product of those of e's bits, so
    little error adds up along the spiral."""
    var v = CW(c.unsafe_load(0), c.unsafe_load(1))
    var left = e
    var at = 1
    while left != 0:  # the bits of e, the lowest first
        if left & 1 == 1:
            v = cw_mul(v, CW(a.unsafe_load(2 * at), a.unsafe_load(2 * at + 1)))
        left >>= 1
        at += 1
    return v


@always_inline
def _from_middle(i: Int, count: Int) -> D64:
    """Place i of `count` equal steps from -1 to 1."""
    if count == 1:
        return dneg(D64_ONE)
    return dadd(dneg(D64_ONE), ddiv(dmul(D64_TWO, dfrom_int(i)), dfrom_int(count - 1)))


@always_inline
def _radial(e: Int, a: DW, q: MIntPtr) -> CW:
    """a: q[2] taps over [0, 1]; the value at the distance of the place (e % q[0], e // q[0]) from the middle of q[0] x
    q[1] places, on the line between two taps; past 1 the last tap (numpy.interp)."""
    var inner = Int(q.unsafe_load(0))
    var n = Int(q.unsafe_load(2))
    var y = _from_middle(e // inner, Int(q.unsafe_load(1)))
    var x = _from_middle(e % inner, inner)
    var r = dsqrt(dadd(dmul(x, x), dmul(y, y)))
    if dge(r, D64_ONE) or n == 1:
        return CW(a.unsafe_load(n - 1), D64_ZERO)
    var at = dmul(r, dfrom_int(n - 1))
    var k = min(dto_int(at), n - 2)
    var v = a.unsafe_load(k)
    return CW(dadd(v, dmul(dsub(at, dfrom_int(k)), dsub(a.unsafe_load(k + 1), v))), D64_ZERO)


@always_inline
def _comb[CROSS: Bool](e: Int, a: DW, q: MIntPtr) -> CW:
    """a: a window of q[0] complex samples, then a second one; the sum over the samples e, e + q[1], .. of the window's
    squared size, or (CROSS) of its conjugate times the second window's."""
    var m = Int(q.unsafe_load(0))
    var total = CW(D64_ZERO, D64_ZERO)
    var i = e
    while i < m:  # the samples a whole number of steps apart, ascending
        var w = cw_get(a, i)
        comptime if CROSS:
            total = cw_add(total, cw_mul(cw_conj(w), cw_get(a, m + i)))
        else:
            total = CW(dadd(total.re, cw_abs2(w)), D64_ZERO)
        i += Int(q.unsafe_load(1))
    return total


@always_inline
def _dual_at(i: Int, a: DW, b: DW, q: MIntPtr) -> CW:
    """Sample i of the canonical dual window: the window over its comb's power (b, q[1] words)."""
    var w = cw_get(a, i)
    var power = b.unsafe_load(i % Int(q.unsafe_load(1)))
    return CW(ddiv(w.re, power), ddiv(w.im, power))


@always_inline
def _dual_part(i: Int, a: DW, b: DW, q: MIntPtr) -> CW:
    """Sample i of the second window's part that is a dual window's: the dual times the comb's cross sum (b past q[1])."""
    var hop = Int(q.unsafe_load(1))
    return cw_mul(_dual_at(i, a, b, q), cw_get(b.unsafe_offset(hop), i % hop))


@always_inline
def _dual_run[BELOW: Bool](e: Int, a: DW, b: DW, q: MIntPtr) -> CW:
    """Over the DUAL_RUN samples of run e: the sum of the part's conjugate times the dual, or (BELOW) of the part's squared
    size."""
    var total = CW(D64_ZERO, D64_ZERO)
    for i in range(e * DUAL_RUN, min((e + 1) * DUAL_RUN, Int(q.unsafe_load(0)))):  # the run's samples, ascending
        var part = _dual_part(i, a, b, q)
        comptime if BELOW:
            total = CW(dadd(total.re, cw_abs2(part)), D64_ZERO)
        else:
            total = cw_add(total, cw_mul(cw_conj(part), _dual_at(i, a, b, q)))
    return total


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
    elif OP == MC_WIDTH:
        return _width(e, a, b, q)
    elif OP == MC_TAKEN:
        return CW(a.unsafe_load(Int(q.unsafe_load(e))), D64_ZERO)  # q: the places
    elif OP == MC_IMPULSE:
        # q[0] the place; c[0] the word there (a float64 word, or a whole number's), 0 being zero in both
        return CW(c.unsafe_load(0) if e == Int(q.unsafe_load(0)) else D64_ZERO, D64_ZERO)
    elif OP == MC_CHEBYSHEV:
        return _chebyshev(e, c, q)
    elif OP == MC_TOP or OP == MC_SUM:
        # q[0]: a's points; run e's greatest, or their sum in order
        var first = e * FLAG_RUN
        var v = a.unsafe_load(first)
        for i in range(first + 1, min(first + FLAG_RUN, Int(q.unsafe_load(0)))):  # the run's points, in order
            comptime if OP == MC_SUM:
                v = dadd(v, a.unsafe_load(i))
            else:
                v = dmax(v, a.unsafe_load(i))
        return CW(v, D64_ZERO)
    elif OP == MC_SHARE:
        return CW(ddiv(a.unsafe_load(e), c.unsafe_load(0)), D64_ZERO)
    elif OP == MC_DERIVED:
        return _derived(e, a, c, q)
    elif OP == MC_TURNS:
        # a: MC_LEVEL's pairs, q[0] of them; the turns run e's angles take back, as a float64 word: an integer word below 0
        # is a NaN's pattern, which the store writes as the one NaN (signal.bode's phase read 3e21 past 256 frequencies)
        var turns = 0
        for i in range(max(e * FLAG_RUN, 1), min((e + 1) * FLAG_RUN, Int(q.unsafe_load(0)))):  # the run's angles
            turns += _turn_back(i, a)
        return CW(dfrom_int(turns), D64_ZERO)
    elif OP == MC_UNWRAPPED:
        return _unwrapped(e, a, q)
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
    elif OP == MC_ROOT:
        # c: the first point, complex; q[0] the count of the points
        var turns = ddiv(dmul(D64_TWO, dfrom_int(e)), dfrom_int(Int(q.unsafe_load(0))))
        return cw_mul(CW(c.unsafe_load(0), c.unsafe_load(1)), CW(dcospi(turns), dsinpi(turns)))
    elif OP == MC_SPIRAL:
        return _spiral(e, a, c)
    elif OP == MC_ARC:
        # c: the first frequency, the step and fs; each angle from its own frequency
        var f = dadd(c.unsafe_load(0), dmul(c.unsafe_load(1), dfrom_int(e)))
        var turns = dmul(D64_TWO, ddiv(f, c.unsafe_load(2)))
        return CW(dcospi(turns), dsinpi(turns))
    elif OP == MC_PRODUCT:
        # a: a column of taps, b: a row of q[0]
        var cols = Int(q.unsafe_load(0))
        return CW(dmul(a.unsafe_load(e // cols), b.unsafe_load(e % cols)), D64_ZERO)
    elif OP == MC_RADIAL:
        return _radial(e, a, q)
    elif OP == MC_COMB_POWER:
        return _comb[False](e, a, q)
    elif OP == MC_COMB_CROSS:
        return _comb[True](e, a, q)
    elif OP == MC_DUAL:
        return _dual_at(e, a, b, q)
    elif OP == MC_DUAL_ABOVE:
        return _dual_run[False](e, a, b, q)
    elif OP == MC_DUAL_BELOW:
        return _dual_run[True](e, a, b, q)
    elif OP == MC_DUAL_CLOSEST:
        # c: the factor of the second window
        var away = cw_sub(cw_get(a, Int(q.unsafe_load(0)) + e), _dual_part(e, a, b, q))
        return cw_add(_dual_at(e, a, b, q), cw_mul(cw_get(c, 0), away))
    else:
        comptime assert OP == MC_REGISTER_BIT, "signal/more_cells.mojo: unknown operation"
        return _register_bit(e, a, q)
