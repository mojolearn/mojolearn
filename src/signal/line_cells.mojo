# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE LINE, OR ONE POINT, OF scipy.signal's SPLINE FILTERS, SMOOTHER AND WAVELET ROWS (lane w804, 2026-12-23), written
once: signal/design_run.mojo runs `line_cell[CELL]` for element e on the host's cores or on one GPU thread each, over one
buffer of float64 words, so every column makes the same words (core/d64_words.mojo says how a GPU without float64 does
it). A line of a recursive filter, or the smoother's banded solve, is a chain: its steps follow one another on the one
thread that has it, and the lines go side by side.

The numbers of `StepArgs` each cell reads are named at the cell. Nothing here allocates, launches or keeps state."""
from cholesky.trsm_cell import trsm_term_d64
from core.atan_d64 import datan2_words
from core.d64_math import dcospi, dsinpi
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dexp, dfloor, dfrom_int, dgt, dle, dlog, dlt, dmul, dneg,
    dsqrt, dsub, dto_int, dw,
)
from signal.design_cells import StepArgs
from signal.design_words import DW

comptime LC_FIRST = 64
comptime LC_MIRROR_ONE = 64
comptime LC_MIRROR_TWO = 65
comptime LC_CUBIC_AT = 66
comptime LC_QUADRATIC_AT = 67
comptime LC_BELL = 68
comptime LC_STRENGTH = 69
comptime LC_SMOOTH = 70
comptime LC_POLYNOMIAL = 71
comptime LC_RICKER = 72
comptime LC_ADMITTED = 73

#: the samples one element of LC_ADMITTED looks at, and what it says of them: the first that may not be there
comptime ADMITTED_RUN = 1024
comptime ADMITTED_WEIGHT = UInt64(1)
comptime ADMITTED_SAMPLE = UInt64(2)
comptime ADMITTED_WEIGHED = UInt64(3)

#: the words LC_SMOOTH leaves at i5: the smoothest answer's status (0 solved, 1 a pivot not positive), the criterion
comptime SMOOTH_WORDS = 2


@always_inline
def _mirrored(k: Int, n: Int) -> Int:
    """The sample k + 1 places before the first of n (after the last, counted from it): the line turned back at each end."""
    var r = k % (2 * n)
    return r if r < n else 2 * n - 1 - r


@always_inline
def _mirror_one(e: Int, w: DW, a: StepArgs):
    """Line e of c0 / ((1 - z / Z) (1 - z Z)) over a signal mirrored at both ends (scipy.signal.symiirorder1): i0 the
    source, i1 the answer, i2 the line's length, i3 the step between its elements, i4 between lines; d0 z, d1 c0, d2 the
    size of a power of z that ends the first element's sum (above 0)."""
    var src = a.i0 + e * a.i4
    var dst = a.i1 + e * a.i4
    var power = a.d0
    var y = w.unsafe_load(src)
    var past = 0
    while True:  # the mirrored past, as far back as it counts
        y = dadd(y, dmul(power, w.unsafe_load(src + _mirrored(past, a.i2) * a.i3)))
        if dle(dabs(power), a.d2):
            break
        power = dmul(power, a.d0)
        past += 1
    w.unsafe_store(dst, y)
    for k in range(1, a.i2):  # forward: each follows the one before it
        y = dadd(w.unsafe_load(src + k * a.i3), dmul(a.d0, y))
        w.unsafe_store(dst + k * a.i3, y)
    y = dmul(ddiv(a.d1, dsub(D64_ONE, a.d0)), y)
    w.unsafe_store(dst + (a.i2 - 1) * a.i3, y)
    for k in range(a.i2 - 2, -1, -1):  # backward
        y = dadd(dmul(a.d1, w.unsafe_load(dst + k * a.i3)), dmul(a.d0, y))
        w.unsafe_store(dst + k * a.i3, y)


@always_inline
def _mirror_two(e: Int, w: DW, a: StepArgs):
    """Line e of the second-order pair of scipy.signal.symiirorder2: the integers as `_mirror_one`; d0 a2 = 2 r cos(omega),
    d1 a3 = -r^2, d2 cs, d3 the size of a power of r that ends a sum, d4 r; at i5 the first two values of the whole
    filter's impulse response, whose others follow by the filter's own recurrence."""
    var n = a.i2
    var src = a.i0 + e * a.i4
    var dst = a.i1 + e * a.i4
    # forward: y[0] = sum h(j) x(-j), y[1] = sum h(j) x(1 - j), the past mirrored: x(-j) = x(j - 1)
    var h0 = a.d2
    var h1 = dmul(a.d2, a.d0)
    var first = w.unsafe_load(src)
    var y0 = dmul(h0, first)
    var y1 = dmul(h1, first)
    if n > 1:
        y1 = dadd(dmul(h0, w.unsafe_load(src + a.i3)), y1)
    var before = h1  # h(k + 1)
    var after = dadd(dmul(a.d0, h1), dmul(a.d1, h0))  # h(k + 2)
    if n == 1:
        y1 = dadd(y1, dmul(h0, first))
    var size = a.d4
    var past = 0
    while True:  # the mirrored past, as far back as it counts
        var x = w.unsafe_load(src + _mirrored(past, n) * a.i3)
        y0 = dadd(y0, dmul(before, x))
        y1 = dadd(y1, dmul(after, x))
        if dle(size, a.d3):
            break
        size = dmul(size, a.d4)
        var later = dadd(dmul(a.d0, after), dmul(a.d1, before))
        before = after
        after = later
        past += 1
    # the answer's last two values, from the whole response over the source mirrored at its end
    var s0 = w.unsafe_load(a.i5)
    var s1 = w.unsafe_load(a.i5 + 1)
    var last = D64_ZERO
    var one_before = D64_ZERO
    var sb = s1  # |k - 1| at k = 0
    var sk = s0  # k
    var sn = s1  # k + 1
    var sm = dadd(dmul(a.d0, s1), dmul(a.d1, s0))  # k + 2
    size = D64_ONE
    past = 0
    while True:  # from the end, turned back at the start and so on
        var x = w.unsafe_load(src + (n - 1 - _mirrored(past, n)) * a.i3)
        last = dadd(last, dmul(dadd(sk, sn), x))
        one_before = dadd(one_before, dmul(dadd(sb, sm), x))
        size = dmul(size, a.d4)
        if dle(size, a.d3):
            break
        var later = dadd(dmul(a.d0, sm), dmul(a.d1, sn))
        sb = sk
        sk = sn
        sn = sm
        sm = later
        past += 1
    w.unsafe_store(dst, y0)
    if n > 1:
        w.unsafe_store(dst + a.i3, y1)
    for k in range(2, n):  # forward
        var y = dadd(dmul(a.d2, w.unsafe_load(src + k * a.i3)), dadd(dmul(a.d0, y1), dmul(a.d1, y0)))
        w.unsafe_store(dst + k * a.i3, y)
        y0 = y1
        y1 = y
    w.unsafe_store(dst + (n - 1) * a.i3, last)
    if n > 1:
        w.unsafe_store(dst + (n - 2) * a.i3, one_before)
    for k in range(n - 3, -1, -1):  # backward
        var y = dadd(dmul(a.d2, w.unsafe_load(dst + k * a.i3)), dadd(dmul(a.d0, one_before), dmul(a.d1, last)))
        w.unsafe_store(dst + k * a.i3, y)
        last = one_before
        one_before = y


@always_inline
def _cubic(t: D64) -> D64:
    """The cubic B-spline of knots -2 .. 2 at |t| = t."""
    var u = dsub(D64_TWO, t)
    if dle(u, D64_ZERO):
        return D64_ZERO
    var sixth = ddiv(dmul(dmul(u, u), u), dfrom_int(6))
    if dlt(t, D64_ONE):
        var v = dsub(D64_ONE, t)
        return dsub(sixth, ddiv(dmul(dmul(v, v), v), dw(1.5)))
    return sixth


@always_inline
def _quadratic(t: D64) -> D64:
    """The quadratic B-spline of knots -3/2 .. 3/2 at |t| = t."""
    if dle(t, D64_HALF):
        return dsub(dw(0.75), dmul(t, t))
    var u = dsub(dw(1.5), t)
    return D64_ZERO if dle(u, D64_ZERO) else dmul(D64_HALF, dmul(u, u))


@always_inline
def _spline_at[QUADRATIC: Bool](e: Int, w: DW, a: StepArgs):
    """The spline of the i1 coefficients at i0 at the point w[i2 + e], into w[i3 + e]: d0 the first sample's place, d1 the
    spacing. Outside the samples the point is taken back by mirroring at the ends, as often as needed."""
    var n = a.i1
    var x = ddiv(dsub(w.unsafe_load(a.i2 + e), a.d0), a.d1)
    var end = dfrom_int(n - 1)
    if dlt(x, D64_ZERO):
        x = dneg(x)
    if dgt(x, end):
        if n == 1:
            x = D64_ZERO
        else:
            var period = dadd(end, end)
            x = dsub(x, dmul(period, dfloor(ddiv(x, period))))
            if dgt(x, end):
                x = dsub(period, x)
    var j0: Int
    var count = 3 if QUADRATIC else 4
    if QUADRATIC:
        j0 = dto_int(dfloor(dsub(x, dw(1.5)))) + 1
    else:
        j0 = dto_int(dfloor(x)) - 1
    var total = D64_ZERO
    for i in range(count):  # the basis functions over the point
        var j = j0 + i
        var at = 0 if j < 0 else (n - 1 if j > n - 1 else j)
        var t = dabs(dsub(x, dfrom_int(j)))
        total = dadd(total, dmul(w.unsafe_load(a.i0 + at), _quadratic(t) if QUADRATIC else _cubic(t)))
    w.unsafe_store(a.i3 + e, total)


@always_inline
def _bell(e: Int, w: DW, a: StepArgs):
    """d0 exp(-x^2 d1) at x = w[i0 + e], into w[i1 + e]."""
    var x = w.unsafe_load(a.i0 + e)
    w.unsafe_store(a.i1 + e, dmul(a.d0, dexp(dneg(dmul(dmul(x, x), a.d1)))))


@always_inline
def _strength(e: Int, w: DW, a: StepArgs):
    """The size and angle of the mean of exp(2 pi i t / period) over the i1 events t at i0, for period e of those at i2, into
    the pair e at i3."""
    var period = w.unsafe_load(a.i2 + e)
    var re = D64_ZERO
    var im = D64_ZERO
    for k in range(a.i1):  # the events, in order
        var half_turns = dmul(D64_TWO, ddiv(w.unsafe_load(a.i0 + k), period))
        re = dadd(re, dcospi(half_turns))
        im = dadd(im, dsinpi(half_turns))
    var count = dfrom_int(a.i1)
    re = ddiv(re, count)
    im = ddiv(im, count)
    w.unsafe_store(a.i3 + 2 * e, dsqrt(dadd(dmul(re, re), dmul(im, im))))
    w.unsafe_store(a.i3 + 2 * e + 1, datan2_words(im, re))


@always_inline
def _penalty(w: DW, c: Int, p: Int, n: Int, i: Int, j: Int) -> D64:
    """(D'D)[i, j], j <= i, of the order-p difference matrix of n columns, whose coefficients are the p + 1 words at c."""
    var total = D64_ZERO
    var first = i - p if i > p else 0
    var last = j if j < n - p - 1 else n - p - 1
    for r in range(first, last + 1):  # the difference's rows over both columns
        total = dadd(total, dmul(w.unsafe_load(c + i - r), w.unsafe_load(c + j - r)))
    return total


@always_inline
def _smooth(e: Int, w: DW, a: StepArgs):
    """Candidate e of Whittaker's smoother: (W + lamb D'D) x = W y by the band's L diag(d) L'. i0 y, i1 the weights (0:
    ones), i2 the coefficients of D (p + 1 words), i3 the candidates' lambs, i4 n, i5 the candidates' words (SMOOTH_WORDS
    each, then n of x, n of d and n p of L), i6 p. The second word is (n - p) log(r^2 / lamb) + log|W + lamb D'D|, which
    is least where the restricted likelihood is greatest."""
    var n = a.i4
    var p = a.i6
    var status = a.i5 + e * (SMOOTH_WORDS + n * (p + 2))
    var x = status + SMOOTH_WORDS
    var d = x + n
    var l = d + n
    var lamb = w.unsafe_load(a.i3 + e)
    var logs = D64_ZERO
    for i in range(n):  # the rows, each after the p before it
        var weight = w.unsafe_load(a.i1 + i) if a.i1 != 0 else D64_ONE
        var pivot = dadd(dmul(lamb, _penalty(w, a.i2, p, n, i, i)), weight)
        var z = dmul(weight, w.unsafe_load(a.i0 + i))
        for k in range(p if p < i else i, 0, -1):  # the band, left to right
            var v = dmul(lamb, _penalty(w, a.i2, p, n, i, i - k))
            for m in range(k + 1, (p if p < i else i) + 1):  # the columns before it
                v = trsm_term_d64(dmul(w.unsafe_load(l + i * p + m - 1), w.unsafe_load(d + i - m)),
                                  w.unsafe_load(l + (i - k) * p + m - k - 1), v)
            v = ddiv(v, w.unsafe_load(d + i - k))
            w.unsafe_store(l + i * p + k - 1, v)
            pivot = trsm_term_d64(dmul(v, w.unsafe_load(d + i - k)), v, pivot)
            z = trsm_term_d64(v, w.unsafe_load(x + i - k), z)
        if not dgt(pivot, D64_ZERO):
            w.unsafe_store(status, D64_ONE)
            return
        w.unsafe_store(d + i, pivot)
        w.unsafe_store(x + i, z)
        logs = dadd(logs, dlog(pivot))
    for i in range(n - 1, -1, -1):  # back, each after the p behind it
        var v = ddiv(w.unsafe_load(x + i), w.unsafe_load(d + i))
        for k in range(1, (p if p < n - 1 - i else n - 1 - i) + 1):
            v = trsm_term_d64(w.unsafe_load(l + (i + k) * p + k - 1), w.unsafe_load(x + i + k), v)
        w.unsafe_store(x + i, v)
    var misfit = D64_ZERO
    var rough = D64_ZERO
    for i in range(n):
        var r = dsub(w.unsafe_load(a.i0 + i), w.unsafe_load(x + i))
        var weight = w.unsafe_load(a.i1 + i) if a.i1 != 0 else D64_ONE
        misfit = dadd(misfit, dmul(weight, dmul(r, r)))
        if i + p < n:
            var s = D64_ZERO
            for m in range(p + 1):  # one difference
                s = dadd(s, dmul(w.unsafe_load(a.i2 + m), w.unsafe_load(x + i + m)))
            rough = dadd(rough, dmul(s, s))
    var r2 = dadd(misfit, dmul(lamb, rough))
    w.unsafe_store(status, D64_ZERO)
    w.unsafe_store(status + 1,dadd(dmul(dfrom_int(n - p), dsub(dlog(r2), dlog(lamb))), logs))


@always_inline
def _unbounded(v: D64) -> Bool:
    """An infinity or a NaN."""
    return (v >> 52) & 0x7FF == 0x7FF


@always_inline
def _admitted(e: Int, w: DW, a: StepArgs):
    """Run e of a smoother's samples on the device, looked at as the host's loop looks at a host array (signal/line_run.mojo
    `whittaker`): i0 y, i1 the weights (0: ones), i4 n, i5 the answers, two words a run: 0 or the first refusal
    (ADMITTED_*), and the greatest weight. A sample without a bound whose weight is 0 becomes 0."""
    var first = e * ADMITTED_RUN
    var refused = UInt64(0)
    var heaviest = w.unsafe_load(a.i1 + first) if a.i1 != 0 else D64_ONE
    for i in range(first, min(first + ADMITTED_RUN, a.i4)):  # the run's samples, in order
        var free = False
        if a.i1 != 0:
            var weight = w.unsafe_load(a.i1 + i)
            if _unbounded(weight):
                refused = ADMITTED_WEIGHT
                break
            free = weight << 1 == 0
            if dgt(weight, heaviest):
                heaviest = weight
        if _unbounded(w.unsafe_load(a.i0 + i)):
            if not free:
                refused = ADMITTED_SAMPLE if a.i1 == 0 else ADMITTED_WEIGHED
                break
            w.unsafe_store(a.i0 + i, D64_ZERO)
    w.unsafe_store(a.i5 + 2 * e, refused)
    w.unsafe_store(a.i5 + 2 * e + 1, heaviest)


@always_inline
def _polynomial(e: Int, w: DW, a: StepArgs):
    """The weighted least-squares polynomial of degree p - 1 through y, the smoother's limit: i0 y, i1 the weights (0:
    ones), i3 the answer (n), i4 n, i5 the basis (p rows of n), i6 p. The basis is made orthogonal twice over."""
    var n = a.i4
    for i in range(n):
        w.unsafe_store(a.i3 + i, D64_ZERO)
    for j in range(a.i6):  # the degrees, each after those below it
        var row = a.i5 + j * n
        for i in range(n):
            var t = dsub(ddiv(dmul(D64_TWO, dfrom_int(i)), dfrom_int(n - 1 if n > 1 else 1)), D64_ONE)
            w.unsafe_store(row + i, D64_ONE if j == 0 else dmul(t, w.unsafe_load(row - n + i)))
        for _ in range(2):
            for q in range(j):  # less its part along each lower one
                var dot = D64_ZERO
                for i in range(n):
                    var v = dmul(w.unsafe_load(row + i), w.unsafe_load(a.i5 + q * n + i))
                    dot = dadd(dot, dmul(v, w.unsafe_load(a.i1 + i)) if a.i1 != 0 else v)
                for i in range(n):
                    w.unsafe_store(row + i, dsub(w.unsafe_load(row + i), dmul(dot, w.unsafe_load(a.i5 + q * n + i))))
        var norm = D64_ZERO
        var along = D64_ZERO
        for i in range(n):
            var b = w.unsafe_load(row + i)
            var wb = dmul(b, w.unsafe_load(a.i1 + i)) if a.i1 != 0 else b
            norm = dadd(norm, dmul(wb, b))
            along = dadd(along, dmul(wb, w.unsafe_load(a.i0 + i)))
        if not dgt(norm, D64_ZERO):
            continue
        var size = dsqrt(norm)
        var share = ddiv(along, norm)
        for i in range(n):
            var b = w.unsafe_load(row + i)
            w.unsafe_store(a.i3 + i, dadd(w.unsafe_load(a.i3 + i), dmul(share, b)))
            w.unsafe_store(row + i, ddiv(b, size))


@always_inline
def _ricker(e: Int, w: DW, a: StepArgs):
    """Point e % n of row e // n of the wavelet transform by the Mexican hat (find_peaks_cwt): i0 the signal, i1 its length
    n, i2 the rows' widths, i3 the rows' lengths in points, i4 the answer."""
    var n = a.i1
    var row = e // n
    var col = e % n
    var width = w.unsafe_load(a.i2 + row)
    var points = w.unsafe_load(a.i3 + row)
    var count = -dto_int(dfloor(dneg(points)))
    var middle = ddiv(dsub(points, D64_ONE), D64_TWO)
    var square = dmul(width, width)
    var total = D64_ZERO
    var start = (count - 1) // 2
    for j in range(count):  # the wavelet reversed, left to right
        var at = col + start - j
        if at < 0 or at >= n:
            continue
        var v = dsub(dfrom_int(count - 1 - j), middle)
        var share = ddiv(dmul(v, v), square)
        total = dadd(total, dmul(w.unsafe_load(a.i0 + at),
                                 dmul(dsub(D64_ONE, share), dexp(dneg(dmul(D64_HALF, share))))))
    # 2 / (sqrt(3 width) pi^(1/4))
    var height = ddiv(D64_TWO, dmul(dsqrt(dmul(dfrom_int(3), width)), dw(1.3313353638003897)))
    w.unsafe_store(a.i4 + e, dmul(height, total))


@always_inline
def line_cell[CELL: Int](e: Int, w: DW, a: StepArgs):
    """Element e of the step CELL (module note)."""
    comptime if CELL == LC_MIRROR_ONE:
        _mirror_one(e, w, a)
    elif CELL == LC_MIRROR_TWO:
        _mirror_two(e, w, a)
    elif CELL == LC_CUBIC_AT:
        _spline_at[False](e, w, a)
    elif CELL == LC_QUADRATIC_AT:
        _spline_at[True](e, w, a)
    elif CELL == LC_BELL:
        _bell(e, w, a)
    elif CELL == LC_STRENGTH:
        _strength(e, w, a)
    elif CELL == LC_SMOOTH:
        _smooth(e, w, a)
    elif CELL == LC_POLYNOMIAL:
        _polynomial(e, w, a)
    elif CELL == LC_ADMITTED:
        _admitted(e, w, a)
    else:
        comptime assert CELL == LC_RICKER, "signal/line_cells.mojo: no such step"
        _ricker(e, w, a)
