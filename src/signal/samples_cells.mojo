# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE ELEMENT OF AN ANSWER OF scipy.signal's RESPONSES, 2-D CONVOLUTIONS, SMOOTHERS AND WAVEFORMS (lane w752,
2026-12-23), written once: signal/samples_run.mojo calls `sample_cell[OP]` from the host's tasks and from the one kernel,
one thread an element, so every column makes the same words. The arithmetic is float64 words (core/d64_words.mojo says how
a GPU without float64 does it), every sum in one stated order.

THE OPERANDS of a call are three tables of float64 words (a, b, c) and one of integers (q); the comment at each operation
says what they hold. A cell answers a pair of words: a complex number, or a number and a word the operation names.

  SA_RESPONSE_*   the frequency response at c[e] radians a sample (or a second): two Horner sums and one quotient, and of
                  a system of states (.._STATES_..) one Hessenberg elimination
  SA_DELAY        the group delay, and 1 where it is singular, 2 where its denominator is near zero
  SA_CONVOLVE2D   one point of a 2-D convolution or correlation: the kernel's rows in order, each left to right
  SA_SAVGOL       one point of a Savitzky-Golay filter: the window left to right
  SA_CHIRP_* ...  one sample of a waveform; its angle is kept in half turns until the sine and cosine, whose reduction
                  is exact there (core/d64_math.mojo)

Nothing here allocates, launches or keeps state."""
from std.memory import bitcast
from core.d64_math import D64_PI, dcospi, dsinpi
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dexp, dfloor, dfma, dfrom_int, dge, dgt,
    dle, dlog, dlt, dmul, dneg, dsub,
)
from core.special_d64 import sd_expm1, sd_log1p_core
from core.special_elem_d64 import sx_sincos
from signal.design_words import CW, DW, cw_abs, cw_add, cw_div, cw_get, cw_mul, cw_scale, cw_sub

comptime SIntPtr = MutPointer[Int64, MutAnyOrigin]

comptime SA_RESPONSE_DIGITAL = 0
comptime SA_RESPONSE_ANALOG = 1
comptime SA_RESPONSE_SECTIONS = 2
comptime SA_RESPONSE_ROOTS_DIGITAL = 3
comptime SA_RESPONSE_ROOTS_ANALOG = 4
comptime SA_DELAY = 5
comptime SA_CONVOLVE2D = 6
comptime SA_SAVGOL = 8
comptime SA_CHIRP_LINEAR = 9
comptime SA_CHIRP_QUADRATIC = 10
comptime SA_CHIRP_QUADRATIC_END = 11
comptime SA_CHIRP_LOGARITHMIC = 12
comptime SA_CHIRP_HYPERBOLIC = 13
comptime SA_SWEEP_POLY = 14
comptime SA_PULSE = 15
comptime SA_PULSE_ENVELOPE = 16
comptime SA_SAWTOOTH = 17
comptime SA_SQUARE = 18
comptime SA_RESPONSE_STATES_DIGITAL = 19
comptime SA_RESPONSE_STATES_ANALOG = 20

#: the most states of a system whose response is solved for at each frequency (two rows of them in a thread's frame)
comptime RESPONSE_STATES = 64

#: how a line or a plane goes on past its edges
comptime EDGE_FILL = 0
comptime EDGE_WRAP = 1
comptime EDGE_SYMMETRIC = 2
comptime EDGE_MIRROR = 3
comptime EDGE_NEAREST = 4
comptime EDGE_FIT = 5

comptime _TWO_PI = UInt64(0x401921FB54442D18)
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _SMALL = bitcast[DType.uint64](Float64(2.220446049250313e-15))  # SciPy's 10 epsilons
comptime _LARGEST = UInt64(0x7FEFFFFFFFFFFFFF)


@always_inline
def _real(v: D64) -> CW:
    return CW(v, D64_ZERO)


@always_inline
def edge_index(i: Int, n: Int, edge: Int) -> Int:
    """The element that stands at place i of a line of n; -1: the fill value."""
    if i >= 0 and i < n:
        return i
    if edge == EDGE_NEAREST:
        return 0 if i < 0 else n - 1
    if edge == EDGE_WRAP:
        var r = i % n
        return r + n if r < 0 else r
    if edge == EDGE_SYMMETRIC:  # d c b a | a b c d | d c b a
        var r = i % (2 * n)
        r = r + 2 * n if r < 0 else r
        return r if r < n else 2 * n - 1 - r
    if edge == EDGE_MIRROR:  # d c b | a b c d | c b a
        if n == 1:
            return 0
        var period = 2 * n - 2
        var r = i % period
        r = r + period if r < 0 else r
        return r if r < n else period - r
    return -1


# ---------------------------------------------------------------- the frequency responses


@always_inline
def _ascending[PAIRS: Bool](c: DW, at: Int, count: Int, z: CW) -> CW:
    """sum c[at + n] z^n, from the highest power; PAIRS: complex coefficients, two words each."""
    var v = CW(D64_ZERO, D64_ZERO)
    for i in range(count - 1, -1, -1):  # the coefficients
        v = cw_mul(v, z)
        comptime if PAIRS:
            v = cw_add(v, cw_get(c, at + i))
        else:
            v = CW(dadd(v.re, c.unsafe_load(at + i)), v.im)
    return v


@always_inline
def _descending(c: DW, count: Int, s: CW) -> CW:
    """The polynomial whose first (complex) coefficient is of the highest power."""
    var v = CW(D64_ZERO, D64_ZERO)
    for i in range(count):  # the coefficients
        v = cw_mul(v, s)
        v = cw_add(v, cw_get(c, i))
    return v


@always_inline
def _from_roots(roots: DW, count: Int, s: CW) -> CW:
    var v = CW(D64_ONE, D64_ZERO)
    for i in range(count):  # the roots
        v = cw_mul(v, cw_sub(s, CW(roots.unsafe_load(2 * i), roots.unsafe_load(2 * i + 1))))
    return v


@always_inline
def _of_states(a: DW, n: Int, s: CW) -> CW:
    """d + c (s - H)^-1 b of n <= RESPONSE_STATES states: a holds H, n x n upper Hessenberg, then b, c and d (lane w834: through the
    transfer function's coefficients a dozen modes lose their digits). The states are eliminated in order from the last equation
    y = d + c x: only two rows of s - H reach a column, the row the steps before have left and H's next one, and the one with the
    larger number there is the pivot, so a row and y's own are all that is kept."""
    var row = Array[UInt64, 2 * RESPONSE_STATES](fill=D64_ZERO)
    var out_row = Array[UInt64, 2 * RESPONSE_STATES](fill=D64_ZERO)
    var b = n * n
    var last = CW(a.unsafe_load(b + 2 * n), D64_ZERO)
    if n == 0:
        return last
    for j in range(n):  # the states
        row[2 * j] = dneg(a.unsafe_load(j))
        out_row[2 * j] = a.unsafe_load(b + n + j)
    row[0] = dadd(row[0], s.re)
    row[1] = s.im
    var side = CW(a.unsafe_load(b), D64_ZERO)
    for k in range(n - 1):  # the states but the last
        var here = CW(row[2 * k], row[2 * k + 1])
        var next = CW(dneg(a.unsafe_load((k + 1) * n + k)), D64_ZERO)
        var turned = dgt(dabs(next.re), dadd(dabs(here.re), dabs(here.im)))
        var pivot = next if turned else here
        var down = cw_div(here if turned else next, pivot)
        var out_share = cw_div(CW(out_row[2 * k], out_row[2 * k + 1]), pivot)
        var next_side = CW(a.unsafe_load(b + k + 1), D64_ZERO)
        var pivot_side = next_side if turned else side
        last = cw_add(last, cw_mul(out_share, pivot_side))
        side = cw_sub(side if turned else next_side, cw_mul(down, pivot_side))
        for j in range(k + 1, n):  # the states after it
            var own = CW(row[2 * j], row[2 * j + 1])
            var below = CW(dneg(a.unsafe_load((k + 1) * n + j)), D64_ZERO)
            if j == k + 1:
                below = cw_add(below, s)
            var top = below if turned else own
            var rest = cw_sub(own if turned else below, cw_mul(down, top))
            row[2 * j] = rest.re
            row[2 * j + 1] = rest.im
            var left = cw_sub(CW(out_row[2 * j], out_row[2 * j + 1]), cw_mul(out_share, top))
            out_row[2 * j] = left.re
            out_row[2 * j + 1] = left.im
    var at = n - 1
    var end = cw_mul(CW(out_row[2 * at], out_row[2 * at + 1]), side)
    return cw_add(cw_div(end, CW(row[2 * at], row[2 * at + 1])), last)


@always_inline
def _delay(e: Int, a: DW, c: DW, q: SIntPtr) -> CW:
    """a: the convolution of b with the denominator conjugated and reversed (q[0] complex terms); q[1]: the denominator's
    length less one."""
    var sc = sx_sincos(c.unsafe_load(e))
    var z = CW(sc[1], dneg(sc[0]))
    var count = Int(q.unsafe_load(0))
    var num = CW(D64_ZERO, D64_ZERO)
    var den = CW(D64_ZERO, D64_ZERO)
    for i in range(count - 1, -1, -1):  # the terms, from the highest power
        var t = cw_get(a, i)
        num = cw_mul(num, z)
        num = cw_add(num, cw_scale(t, dfrom_int(i)))
        den = cw_mul(den, z)
        den = cw_add(den, t)
    var size = cw_abs(den)
    var gd = cw_div(num, den).re
    if not dle(dabs(gd), _LARGEST):
        return CW(D64_ZERO, D64_ONE)
    return CW(dsub(gd, dfrom_int(Int(q.unsafe_load(1)))), D64_TWO if dlt(size, _SMALL) else D64_ZERO)


# ---------------------------------------------------------------- the 2-D convolution


@always_inline
def _convolve2d(e: Int, a: DW, b: DW, c: DW, q: SIntPtr) -> CW:
    """a: in1, rows q[0] x q[1]; b: in2, q[2] x q[3]; the answer q[4] x q[5], read backwards when q[9]; q[6], q[7] the
    place in in1 of the kernel's first element at the answer's first; q[8] 1: the kernel runs backwards over in1 (a
    convolution), 0: forwards (a correlation); q[10] the edge; c[0] the fill value."""
    var r1 = Int(q.unsafe_load(0))
    var c1 = Int(q.unsafe_load(1))
    var r2 = Int(q.unsafe_load(2))
    var c2 = Int(q.unsafe_load(3))
    var cols = Int(q.unsafe_load(5))
    var at = Int(q.unsafe_load(4)) * cols - 1 - e if q.unsafe_load(9) != 0 else e
    var row = at // cols
    var top = row + Int(q.unsafe_load(6))
    var left = at - row * cols + Int(q.unsafe_load(7))
    var step = -1 if q.unsafe_load(8) != 0 else 1
    var edge = Int(q.unsafe_load(10))
    var fill = c.unsafe_load(0)
    var sum = D64_ZERO
    var bottom = top + step * (r2 - 1)
    var right = left + step * (c2 - 1)
    if min(top, bottom) >= 0 and max(top, bottom) < r1 and min(left, right) >= 0 and max(left, right) < c1:
        # the whole kernel lies on the array: no element's place is folded
        for i in range(r2):  # the kernel's rows
            var line = (top + step * i) * c1 + left
            for j in range(c2):  # the kernel's columns
                sum = dadd(sum, dmul(a.unsafe_load(line + step * j), b.unsafe_load(i * c2 + j)))
        return _real(sum)
    for i in range(r2):  # the kernel's rows
        var y = edge_index(top + step * i, r1, edge)
        for j in range(c2):  # the kernel's columns
            var x = edge_index(left + step * j, c1, edge)
            var v = fill if y < 0 or x < 0 else a.unsafe_load(y * c1 + x)
            sum = dadd(sum, dmul(v, b.unsafe_load(i * c2 + j)))
    return _real(sum)


# ---------------------------------------------------------------- the smoothers


@always_inline
def _savgol(e: Int, a: DW, b: DW, c: DW, q: SIntPtr) -> CW:
    """a: lines of q[0] values, q[1] interleaved; q[2] the window; q[3] the edge; b: the window's weights for each place
    in it, a row a place, then those of the middle; c[0] the fill value."""
    var n = Int(q.unsafe_load(0))
    var inner = Int(q.unsafe_load(1))
    var window = Int(q.unsafe_load(2))
    var edge = Int(q.unsafe_load(3))
    var r = e // inner
    var line = r // n
    var i = r - line * n
    var base = line * n * inner + (e - r * inner)
    var half = window // 2
    var row = window
    var start = i - half + (1 if window % 2 == 0 else 0)
    if edge == EDGE_FIT:
        # the first and the last half window take the polynomial of the first and the last window
        if i < half:
            row = i
            start = 0
        elif i >= n - half:
            row = i - (n - window)
            start = n - window
    var sum = D64_ZERO
    for j in range(window):  # the window, left to right
        var x = edge_index(start + j, n, edge)
        var v = c.unsafe_load(0) if x < 0 else a.unsafe_load(base + x * inner)
        sum = dadd(sum, dmul(b.unsafe_load(row * window + j), v))
    return _real(sum)


# ---------------------------------------------------------------- the waveforms


@always_inline
def _turned(cycles: D64, half_turns: D64) -> CW:
    """(cos, sin) of 2 pi cycles + pi half_turns."""
    var x = dadd(dmul(D64_TWO, cycles), half_turns)
    return CW(dcospi(x), dsinpi(x))


@always_inline
def _phase_mod(t: D64) -> D64:
    """t modulo 2 pi, in [0, 2 pi)."""
    var turns = dfloor(ddiv(t, _TWO_PI))
    var r = dfma(dneg(turns), _TWO_PI, t)
    if dlt(r, D64_ZERO):
        r = dadd(r, _TWO_PI)
    if dge(r, _TWO_PI):
        r = dsub(r, _TWO_PI)
    return r


@always_inline
def sample_cell[OP: Int](e: Int, a: DW, b: DW, c: DW, q: SIntPtr) -> CW:
    """Element e of the answer (module note)."""
    comptime if OP == SA_RESPONSE_DIGITAL:
        # a: b's q[0] complex coefficients, b: a's q[1], both in powers of z^-1
        var sc = sx_sincos(c.unsafe_load(e))
        var z = CW(sc[1], dneg(sc[0]))
        return cw_div(_ascending[True](a, 0, Int(q.unsafe_load(0)), z), _ascending[True](b, 0, Int(q.unsafe_load(1)), z))
    elif OP == SA_RESPONSE_ANALOG:
        var s = CW(D64_ZERO, c.unsafe_load(e))
        return cw_div(_descending(a, Int(q.unsafe_load(0)), s), _descending(b, Int(q.unsafe_load(1)), s))
    elif OP == SA_RESPONSE_SECTIONS:
        # a: q[0] sections of six
        var sc = sx_sincos(c.unsafe_load(e))
        var z = CW(sc[1], dneg(sc[0]))
        var h = CW(D64_ONE, D64_ZERO)
        for s in range(Int(q.unsafe_load(0))):  # the sections, in order
            h = cw_mul(h, cw_div(_ascending[False](a, 6 * s, 3, z), _ascending[False](a, 6 * s + 3, 3, z)))
        return h
    elif OP == SA_RESPONSE_ROOTS_DIGITAL or OP == SA_RESPONSE_ROOTS_ANALOG:
        # a: q[0] zeros, b: q[1] poles, complex; c: the frequencies, then the gain at q[2]
        var s = CW(D64_ZERO, c.unsafe_load(e))
        comptime if OP == SA_RESPONSE_ROOTS_DIGITAL:
            var sc = sx_sincos(c.unsafe_load(e))
            s = CW(sc[1], sc[0])
        var num = cw_scale(_from_roots(a, Int(q.unsafe_load(0)), s), c.unsafe_load(Int(q.unsafe_load(2))))
        return cw_div(num, _from_roots(b, Int(q.unsafe_load(1)), s))
    elif OP == SA_RESPONSE_STATES_DIGITAL or OP == SA_RESPONSE_STATES_ANALOG:
        # a: H, b, c and d of q[0] states
        var s = CW(D64_ZERO, c.unsafe_load(e))
        comptime if OP == SA_RESPONSE_STATES_DIGITAL:
            var sc = sx_sincos(c.unsafe_load(e))
            s = CW(sc[1], sc[0])
        return _of_states(a, Int(q.unsafe_load(0)), s)
    elif OP == SA_DELAY:
        return _delay(e, a, c, q)
    elif OP == SA_CONVOLVE2D:
        return _convolve2d(e, a, b, c, q)
    elif OP == SA_SAVGOL:
        return _savgol(e, a, b, c, q)
    elif OP == SA_SAWTOOTH or OP == SA_SQUARE:
        # c: the width (the duty)
        var width = c.unsafe_load(0)
        if not (dge(width, D64_ZERO) and dle(width, D64_ONE)):
            return _real(D64_NAN)
        var r = _phase_mod(a.unsafe_load(e))
        var rising = dlt(r, dmul(dmul(width, D64_TWO), D64_PI))
        comptime if OP == SA_SQUARE:
            return _real(D64_ONE if rising else dneg(D64_ONE))
        else:
            if rising:
                return _real(dsub(ddiv(r, dmul(D64_PI, width)), D64_ONE))
            return _real(ddiv(dsub(dmul(D64_PI, dadd(width, D64_ONE)), r), dmul(D64_PI, dsub(D64_ONE, width))))
    elif OP == SA_PULSE or OP == SA_PULSE_ENVELOPE:
        # c: the envelope's rate and the centre frequency; a pulse answers its two quadratures
        var t = a.unsafe_load(e)
        var envelope = dexp(dneg(dmul(dmul(c.unsafe_load(0), t), t)))
        comptime if OP == SA_PULSE_ENVELOPE:
            return _real(envelope)
        else:
            return cw_scale(_turned(dmul(c.unsafe_load(1), t), D64_ZERO), envelope)
    elif OP == SA_SWEEP_POLY:
        # b: the integrated polynomial, q[0] coefficients, highest power first; c: the phase in half turns
        var t = a.unsafe_load(e)
        var v = D64_ZERO
        for i in range(Int(q.unsafe_load(0))):  # the coefficients
            v = dadd(dmul(v, t), b.unsafe_load(i))
        return _turned(v, c.unsafe_load(0))
    else:
        # the chirps: c holds the phase in half turns, f0, t1, f1 and the method's rate
        var t = a.unsafe_load(e)
        var f0 = c.unsafe_load(1)
        var rate = c.unsafe_load(4)
        var cycles: D64
        comptime if OP == SA_CHIRP_LINEAR:
            cycles = dadd(dmul(f0, t), dmul(dmul(dmul(D64_HALF, rate), t), t))
        elif OP == SA_CHIRP_QUADRATIC:
            cycles = dadd(dmul(f0, t), ddiv(dmul(rate, dmul(dmul(t, t), t)), _THREE))
        elif OP == SA_CHIRP_QUADRATIC_END:
            var t1 = c.unsafe_load(2)
            # (t1 - t)^3 - t1^3 = -t (3 t1 (t1 - t) + t^2)
            var cubes = dneg(dmul(t, dadd(dmul(_THREE, dmul(t1, dsub(t1, t))), dmul(t, t))))
            cycles = dadd(dmul(c.unsafe_load(3), t), ddiv(dmul(rate, cubes), _THREE))
        elif OP == SA_CHIRP_LOGARITHMIC:
            # rate: t1 / log(f1 / f0), so (f1 / f0)^(t / t1) - 1 is expm1(t / rate): nothing cancels at f1 beside f0
            cycles = dmul(dmul(rate, f0), sd_expm1(ddiv(t, rate)))
        else:
            comptime assert OP == SA_CHIRP_HYPERBOLIC, "signal/samples_cells.mojo: unknown operation"
            # rate: the time at which the frequency is infinite
            var part = ddiv(t, rate)
            var level = (sd_log1p_core(dneg(part)) if dlt(dabs(part), D64_HALF)
                         else dlog(dabs(dsub(D64_ONE, part))))
            cycles = dmul(dneg(dmul(rate, f0)), level)
        return _turned(cycles, c.unsafe_load(0))
