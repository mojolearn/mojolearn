# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TREND FILTERING along an axis (lane w1332; S.-J. Kim, K. Koh, S. Boyd and D. Gorinevsky, SIAM Review 51, 2009, 339-360): of each curve y the x with
the least

    |x - y|^2 / 2 + alpha |M x|_1,

row i of M the difference of order k = order + 1 of the slopes (x[j + 1] - x[j]) / (t[j + 1] - t[j]) from j = i on: with order 0 the slopes are
constant but for a few jumps, with order 1 they are straight lines but for a few bends. No row crosses from one trajectory into the next.

ITS DUAL: x = y - M'z, z the least of |M'z - y|^2 / 2 with every |z[i]| <= alpha. AN INTERIOR POINT for it holds the slacks d1 = alpha - z, d2 =
alpha + z and the multipliers m1, m2, all above 0, with M M'z - M y + m1 - m2 = 0, which z = 0 and m1 - m2 = M y give at the start and every step
keeps. A step solves

    (M M' + m1 / d1 + m2 / d2) dz = (m1 - m2) - s / d1 + s / d2,    s the products m d it aims at,

and goes at most 0.995 of the way to where a slack or a multiplier is 0. The sum G of all the products m d is at least the gap of the two
problems, and |x - its least|^2 / 2 at most that gap: a curve is done where G <= 1e-22 |y - y[0]|^2.

THE SYSTEM of a curve has b = k + 1 = order + 2 diagonals on each side: blocks of b rows, each coupled with the one before and the one behind.
CYCLIC REDUCTION solves it: every second block that is left is taken into its two neighbours, all of them at once, until one is left, and back.
So a launch's units are blocks of every curve, and no unit goes along a curve.

THE WAY BACK. A row at whose end z stands on a bound (M x is not 0 there) holds z still; on the others M x = 0. So x moves as the projection of y on
the curves with M x = 0 in those rows, P = I - M'(M M')^-1 M over them, its own transpose: the same system, with the held rows left out.

float64 words in one fixed order; a curve is never read for another, so neither their number in a launch nor the column changes a bit. State: none."""
from core.d64_words import (
    D64, D64_INF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, dfma, dfrom_int, dgt, dlt, dmax, dmin, dmul, dneg, dsqrt, dsub, dw,
)
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from sindy.cells import PW, _int, _span
from sindy.words import (
    SC_FINITE, SC_TREND_BACK, SC_TREND_BLOCK, SC_TREND_END, SC_TREND_EVEN, SC_TREND_GAP, SC_TREND_GAP_JOIN, SC_TREND_HELD, SC_TREND_MOVE,
    SC_TREND_ODD, SC_TREND_OPEN, SC_TREND_ROWS, SC_TREND_ROW_PRODUCTS, SC_TREND_SIDE, SC_TREND_SIDE_JOIN, SC_TREND_START, SC_TREND_STEP,
    SC_TREND_STEP_JOIN, TH_ALPHA, TH_B, TH_BLOCKS, TH_COORDS, TH_DST, TH_FIRST, TH_GRAM, TH_HELD, TH_INNER, TH_LEN, TH_LINE, TH_N, TH_OPEN, TH_PARTS,
    TH_ROWS, TH_SPANS, TH_SRC, TH_STATE, TH_SYSTEM, TL_AIM, TL_COUNT, TL_LEN, TL_NEXT, TL_SIDE, TL_STEP, TL_TOL, TR_D1, TR_D2, TR_LEN, TR_M1, TR_M2,
    TR_Z, sindy_run_length, sindy_runs,
)

comptime _SHARE = dw(0.995)
comptime _MOST_SHARE = dw(0.5)
comptime _LEAST_SHARE = dw(0.01)
comptime _FIRST_SHARE = dw(0.1)
comptime _DONE = dw(1.0e-22)
#: the steps after which a curve is refused: an interior point of a quadratic program takes 10 to 40
comptime TREND_STEPS = 120
#: the words of the curves that are solved together; which ones are changes no number
comptime _ROOM = 1 << 24


# ---------------------------------------------------------------- the cells


@always_inline
def _wide(b: Int) -> Int:
    """A block's words: its diagonal part D, what couples it to the block before (E) and behind (F), its right side."""
    return b * (3 * b + 1)


@always_inline
def _place(h: PW, line: Int, i: Int) -> Int:
    """Where sample i of the part's curve `line` stands in a field."""
    var inner = _int(h, TH_INNER)
    var all = _int(h, TH_FIRST) + line
    var outer = all // inner
    return (outer * _int(h, TH_N) + i) * inner + all - outer * inner


@always_inline
def _rows(i: Int, h: PW, w: PW):
    """SC_TREND_ROWS. Row i of M, b + 1 numbers from sample i on; zeros where it would leave its trajectory."""
    var b = _int(h, TH_B)
    var t = w.unsafe_offset(_int(h, TH_COORDS))
    var dst = w.unsafe_offset(_int(h, TH_ROWS) + i * (b + 1))
    for p in range(b + 1):  # small-loop(at most 6)
        dst[unsafe_offset=p] = D64_ZERO
    var low = 0
    var high = 0
    _span(i, w.unsafe_offset(_int(h, TH_SPANS)), low, high)
    if i + b >= high:
        return
    var k = b - 1
    var number = 1  # the binomial coefficient of k over p
    for p in range(k + 1):  # small-loop(the slopes of the difference)
        var c = ddiv(dfrom_int(number if (k - p) % 2 == 0 else -number), dsub(t[unsafe_offset=i + p + 1], t[unsafe_offset=i + p]))
        dst[unsafe_offset=p] = dsub(dst[unsafe_offset=p], c)
        dst[unsafe_offset=p + 1] = dadd(dst[unsafe_offset=p + 1], c)
        number = number * (k - p) // (p + 1)


@always_inline
def _row_products(i: Int, h: PW, w: PW):
    """SC_TREND_ROW_PRODUCTS. Row i of M times the rows i, i - 1, .., i - b; 0 at the first place says that M has no row i."""
    var b = _int(h, TH_B)
    var m = w.unsafe_offset(_int(h, TH_ROWS))
    var dst = w.unsafe_offset(_int(h, TH_GRAM) + i * (b + 1))
    for j in range(b + 1):  # small-loop(the rows before)
        var s = D64_ZERO
        if j <= i:
            for p in range(b + 1 - j):  # small-loop(the samples both hold)
                s = dfma(m[unsafe_offset=i * (b + 1) + p], m[unsafe_offset=(i - j) * (b + 1) + p + j], s)
        dst[unsafe_offset=j] = s


@always_inline
def _times(h: PW, w: PW, line: Int, i: Int) -> D64:
    """Row i of M times the curve at the source, less its number at i, which no difference sees: of a constant curve 0 exactly."""
    var b = _int(h, TH_B)
    var m = w.unsafe_offset(_int(h, TH_ROWS) + i * (b + 1))
    var src = w.unsafe_offset(_int(h, TH_SRC))
    var here = src[unsafe_offset=_place(h, line, i)]
    var s = D64_ZERO
    for p in range(1, b + 1):  # small-loop(the row)
        if i + p < _int(h, TH_N):
            s = dfma(m[unsafe_offset=p], dsub(src[unsafe_offset=_place(h, line, i + p)], here), s)
    return s


@always_inline
def _has(h: PW, w: PW, i: Int) -> Bool:
    """Whether M has a row i."""
    return i < _int(h, TH_N) and w[unsafe_offset=_int(h, TH_GRAM) + i * (_int(h, TH_B) + 1)] != D64_ZERO


@always_inline
def _side(u: Int, h: PW, w: PW):
    """SC_TREND_SIDE. Run g of curve l (u = l runs + g): M y into the state, its largest size and the sum of (y - y[0])^2 into the run's two."""
    var n = _int(h, TH_N)
    var runs = sindy_runs(n)
    var each = sindy_run_length(n)
    var line = u // runs
    var g = u - line * runs
    var src = w.unsafe_offset(_int(h, TH_SRC))
    var first = src[unsafe_offset=_place(h, line, 0)]
    var largest = D64_ZERO
    var total = D64_ZERO
    for i in range(g * each, min((g + 1) * each, n)):  # the run
        var q = _times(h, w, line, i)
        w[unsafe_offset=_int(h, TH_STATE) + (line * n + i) * TR_LEN + TR_M1] = q
        largest = dmax(largest, dabs(q))
        var rest = dsub(src[unsafe_offset=_place(h, line, i)], first)
        total = dfma(rest, rest, total)
    w[unsafe_offset=_int(h, TH_PARTS) + 2 * u] = largest
    w[unsafe_offset=_int(h, TH_PARTS) + 2 * u + 1] = total


@always_inline
def _side_join(line: Int, h: PW, w: PW):
    """SC_TREND_SIDE_JOIN. The curve's largest |M y|, the gap at which it is done, and the first share."""
    var runs = sindy_runs(_int(h, TH_N))
    var parts = w.unsafe_offset(_int(h, TH_PARTS) + 2 * line * runs)
    var own = w.unsafe_offset(_int(h, TH_LINE) + line * TL_LEN)
    var largest = D64_ZERO
    var total = D64_ZERO
    for g in range(runs):  # the runs
        largest = dmax(largest, parts[unsafe_offset=2 * g])
        total = dadd(total, parts[unsafe_offset=2 * g + 1])
    own[unsafe_offset=TL_SIDE] = largest
    own[unsafe_offset=TL_TOL] = dmul(_DONE, total)
    own[unsafe_offset=TL_NEXT] = _FIRST_SHARE


@always_inline
def _start(u: Int, h: PW, w: PW):
    """SC_TREND_START. Row i of curve l (u = l n + i) at z = 0: m1 - m2 is M y (at the place of m1), the smaller of the two the curve's largest."""
    var n = _int(h, TH_N)
    var line = u // n
    var s = w.unsafe_offset(_int(h, TH_STATE) + u * TR_LEN)
    var q = s[unsafe_offset=TR_M1]
    s[unsafe_offset=TR_D1] = h[unsafe_offset=TH_ALPHA]
    s[unsafe_offset=TR_D2] = h[unsafe_offset=TH_ALPHA]
    s[unsafe_offset=TR_Z] = D64_ZERO
    s[unsafe_offset=TR_M1] = D64_ZERO
    s[unsafe_offset=TR_M2] = D64_ZERO
    if _has(h, w, u - line * n):
        var more = w[unsafe_offset=_int(h, TH_LINE) + line * TL_LEN + TL_SIDE]
        s[unsafe_offset=TR_M1] = dadd(dmax(q, D64_ZERO), more)
        s[unsafe_offset=TR_M2] = dadd(dmax(dneg(q), D64_ZERO), more)


@always_inline
def _gap(u: Int, h: PW, w: PW):
    """SC_TREND_GAP. Run g of curve l: the sum of the products, and how many rows there are."""
    var n = _int(h, TH_N)
    var runs = sindy_runs(n)
    var each = sindy_run_length(n)
    var line = u // runs
    if w[unsafe_offset=_int(h, TH_OPEN) + line] == UInt64(0):
        return
    var g = u - line * runs
    var total = D64_ZERO
    var count = 0
    for i in range(g * each, min((g + 1) * each, n)):  # the run
        if not _has(h, w, i):
            continue
        var s = w.unsafe_offset(_int(h, TH_STATE) + (line * n + i) * TR_LEN)
        total = dfma(s[unsafe_offset=TR_M1], s[unsafe_offset=TR_D1], total)
        total = dfma(s[unsafe_offset=TR_M2], s[unsafe_offset=TR_D2], total)
        count += 1
    w[unsafe_offset=_int(h, TH_PARTS) + 2 * u] = total
    w[unsafe_offset=_int(h, TH_PARTS) + 2 * u + 1] = UInt64(count)


@always_inline
def _gap_join(line: Int, h: PW, w: PW):
    """SC_TREND_GAP_JOIN. Whether the curve goes on (a gap that is no number ends it: its x is none either), and what its products aim at."""
    var at = _int(h, TH_OPEN) + line
    if w[unsafe_offset=at] == UInt64(0):
        return
    var runs = sindy_runs(_int(h, TH_N))
    var parts = w.unsafe_offset(_int(h, TH_PARTS) + 2 * line * runs)
    var own = w.unsafe_offset(_int(h, TH_LINE) + line * TL_LEN)
    var total = D64_ZERO
    var count = 0
    for g in range(runs):  # the runs
        total = dadd(total, parts[unsafe_offset=2 * g])
        count += _int(parts, 2 * g + 1)
    if not dgt(total, own[unsafe_offset=TL_TOL]):
        w[unsafe_offset=at] = UInt64(0)
        return
    own[unsafe_offset=TL_COUNT] = UInt64(count)
    own[unsafe_offset=TL_AIM] = ddiv(dmul(own[unsafe_offset=TL_NEXT], total), dfrom_int(2 * count))


@always_inline
def _near(h: PW, w: PW, i: Int, j: Int) -> D64:
    """Entry (i, j) of M M'."""
    var b = _int(h, TH_B)
    var high = max(i, j)
    var apart = high - min(i, j)
    return w[unsafe_offset=_int(h, TH_GRAM) + high * (b + 1) + apart] if apart <= b and high < _int(h, TH_N) else D64_ZERO


@always_inline
def _block(u: Int, a: QuadArgs, h: PW, w: PW):
    """SC_TREND_BLOCK. Block e of curve l (u = l blocks + e) of a step's system; i1 1: of the way back's, in which a row that is held, or that M
    has not, stands alone with the right side 0."""
    var n = _int(h, TH_N)
    var b = _int(h, TH_B)
    var blocks = _int(h, TH_BLOCKS)
    var line = u // blocks
    if w[unsafe_offset=_int(h, TH_OPEN) + line] == UInt64(0):
        return
    var e = u - line * blocks
    var back = a.i1 != 0
    var dst = w.unsafe_offset(_int(h, TH_SYSTEM) + u * _wide(b))
    var held = w.unsafe_offset(_int(h, TH_HELD) + (_int(h, TH_FIRST) + line) * n)
    var aim = w[unsafe_offset=_int(h, TH_LINE) + line * TL_LEN + TL_AIM]
    for r in range(b):  # small-loop(the block's rows)
        var i = e * b + r
        var some = _has(h, w, i) and not (back and held[unsafe_offset=i] != UInt64(0))
        for c in range(3 * b):  # small-loop(the columns of D, of E and of F)
            var which = c // b
            var j = (e + (0 if which == 0 else (-1 if which == 1 else 1))) * b + c - which * b
            var v = D64_ZERO
            if some and j >= 0 and j < n and not (back and held[unsafe_offset=j] != UInt64(0)):
                v = _near(h, w, i, j)
            dst[unsafe_offset=(which * b + r) * b + c - which * b] = v
        var right = D64_ZERO
        if not some:
            dst[unsafe_offset=r * b + r] = D64_ONE
        elif back:
            right = _times(h, w, line, i)
        else:
            var s = w.unsafe_offset(_int(h, TH_STATE) + (line * n + i) * TR_LEN)
            var d1 = s[unsafe_offset=TR_D1]
            var d2 = s[unsafe_offset=TR_D2]
            var more = dadd(ddiv(s[unsafe_offset=TR_M1], d1), ddiv(s[unsafe_offset=TR_M2], d2))
            dst[unsafe_offset=r * b + r] = dadd(dst[unsafe_offset=r * b + r], more)
            right = dadd(dsub(dsub(s[unsafe_offset=TR_M1], s[unsafe_offset=TR_M2]), ddiv(aim, d1)), ddiv(aim, d2))
        dst[unsafe_offset=3 * b * b + r] = right


@always_inline
def _solved(d: PW, b: Int, x: PW, step: Int):
    """x, b numbers `step` apart, divided by the matrix whose Cholesky factor is the lower triangle of d."""
    for r in range(b):  # small-loop(the rows)
        var s = x[unsafe_offset=r * step]
        for c in range(r):  # small-loop(as above)
            s = dsub(s, dmul(d[unsafe_offset=r * b + c], x[unsafe_offset=c * step]))
        x[unsafe_offset=r * step] = ddiv(s, d[unsafe_offset=r * b + r])
    for back in range(b):  # small-loop(the rows, the last first)
        var r = b - 1 - back
        var s = x[unsafe_offset=r * step]
        for c in range(r + 1, b):  # small-loop(as above)
            s = dsub(s, dmul(d[unsafe_offset=c * b + r], x[unsafe_offset=c * step]))
        x[unsafe_offset=r * step] = ddiv(s, d[unsafe_offset=r * b + r])


@always_inline
def _odd(u: Int, a: QuadArgs, h: PW, w: PW):
    """SC_TREND_ODD. Block i1 + e i2 of curve l (u = l i3 + e) is taken out: its D factored, its E, F and right side divided by it."""
    var b = _int(h, TH_B)
    var line = u // a.i3
    if w[unsafe_offset=_int(h, TH_OPEN) + line] == UInt64(0):
        return
    var e = a.i1 + (u - line * a.i3) * a.i2
    var d = w.unsafe_offset(_int(h, TH_SYSTEM) + (line * _int(h, TH_BLOCKS) + e) * _wide(b))
    for c in range(b):  # small-loop(the columns)
        for r in range(c, b):  # small-loop(the rows from the diagonal on)
            var s = d[unsafe_offset=r * b + c]
            for k in range(c):  # small-loop(the columns before)
                s = dsub(s, dmul(d[unsafe_offset=r * b + k], d[unsafe_offset=c * b + k]))
            d[unsafe_offset=r * b + c] = dsqrt(s) if r == c else ddiv(s, d[unsafe_offset=c * b + c])
    for c in range(2 * b):  # small-loop(the columns of E, then of F)
        _solved(d, b, d.unsafe_offset(b * b + c // b * b * b + c % b), b)
    _solved(d, b, d.unsafe_offset(3 * b * b), 1)


@always_inline
def _less(dst: PW, x: PW, y: PW, b: Int, wide: Int, fresh: Bool):
    """dst, a table of b rows of `wide` columns, less (`fresh`: 0 less) the b by b table x times y."""
    for r in range(b):  # small-loop(the rows)
        for c in range(wide):  # small-loop(the columns)
            var s = D64_ZERO if fresh else dst[unsafe_offset=r * wide + c]
            for k in range(b):  # small-loop(as above)
                s = dsub(s, dmul(x[unsafe_offset=r * b + k], y[unsafe_offset=k * wide + c]))
            dst[unsafe_offset=r * wide + c] = s


@always_inline
def _even(u: Int, a: QuadArgs, h: PW, w: PW, scr: PW):
    """SC_TREND_EVEN. Block e i2 of curve l (u = l i3 + e) stays: its neighbours i1 before and behind, taken out, go into it, and it is coupled with
    theirs."""
    var b = _int(h, TH_B)
    var line = u // a.i3
    if w[unsafe_offset=_int(h, TH_OPEN) + line] == UInt64(0):
        return
    var e = (u - line * a.i3) * a.i2
    var wide = _wide(b)
    var d = w.unsafe_offset(_int(h, TH_SYSTEM) + (line * _int(h, TH_BLOCKS) + e) * wide)
    var square = b * b
    for which in range(2):  # small-loop(the one before, the one behind)
        var other = e - a.i1 if which == 0 else e + a.i1
        var mine = d.unsafe_offset((1 + which) * square)
        if other < 0 or other >= _int(h, TH_BLOCKS):
            continue  # (it is coupled with none there: zeros)
        var near = w.unsafe_offset(_int(h, TH_SYSTEM) + (line * _int(h, TH_BLOCKS) + other) * wide)
        _less(d, mine, near.unsafe_offset((2 - which) * square), b, b, False)
        _less(d.unsafe_offset(3 * square), mine, near.unsafe_offset(3 * square), b, 1, False)
        _less(scr, mine, near.unsafe_offset((1 + which) * square), b, b, True)
        for k in range(square):  # small-loop(at most 25)
            mine[unsafe_offset=k] = scr[unsafe_offset=k]


@always_inline
def _back(u: Int, a: QuadArgs, h: PW, w: PW):
    """SC_TREND_BACK. Block i1 + e i2 of curve l (u = l i3 + e), taken out before, from its two neighbours i1 away, which are known."""
    var b = _int(h, TH_B)
    var line = u // a.i3
    if w[unsafe_offset=_int(h, TH_OPEN) + line] == UInt64(0):
        return
    var e = a.i1 + (u - line * a.i3) * a.i2
    var wide = _wide(b)
    var d = w.unsafe_offset(_int(h, TH_SYSTEM) + (line * _int(h, TH_BLOCKS) + e) * wide)
    var square = b * b
    for which in range(2):  # small-loop(the one before, the one behind)
        var other = e - a.i1 if which == 0 else e + a.i1
        if other < 0 or other >= _int(h, TH_BLOCKS):
            continue
        var near = w.unsafe_offset(_int(h, TH_SYSTEM) + (line * _int(h, TH_BLOCKS) + other) * wide)
        _less(d.unsafe_offset(3 * square), d.unsafe_offset((1 + which) * square), near.unsafe_offset(3 * square), b, 1, False)


@always_inline
def _unknown(h: PW, line: Int, i: Int) -> Int:
    """Where the system's unknown i of a curve stands."""
    var b = _int(h, TH_B)
    var e = i // b
    return _int(h, TH_SYSTEM) + (line * _int(h, TH_BLOCKS) + e) * _wide(b) + 3 * b * b + i - e * b


@always_inline
def _moves(s: PW, dz: D64, aim: D64, mut m1: D64, mut m2: D64):
    """What the multipliers of a row move by."""
    m1 = dsub(ddiv(dfma(s[unsafe_offset=TR_M1], dz, aim), s[unsafe_offset=TR_D1]), s[unsafe_offset=TR_M1])
    m2 = dsub(ddiv(dsub(aim, dmul(s[unsafe_offset=TR_M2], dz)), s[unsafe_offset=TR_D2]), s[unsafe_offset=TR_M2])


@always_inline
def _until(v: D64, by: D64, most: D64) -> D64:
    """How many times `by` takes v to 0, at most `most`."""
    return dmin(most, ddiv(v, dneg(by))) if dlt(by, D64_ZERO) else most


@always_inline
def _step(u: Int, h: PW, w: PW):
    """SC_TREND_STEP. Run g of curve l: the longest step that leaves its slacks and multipliers at 0 or above."""
    var n = _int(h, TH_N)
    var runs = sindy_runs(n)
    var each = sindy_run_length(n)
    var line = u // runs
    if w[unsafe_offset=_int(h, TH_OPEN) + line] == UInt64(0):
        return
    var g = u - line * runs
    var aim = w[unsafe_offset=_int(h, TH_LINE) + line * TL_LEN + TL_AIM]
    var most = D64_INF
    for i in range(g * each, min((g + 1) * each, n)):  # the run
        if not _has(h, w, i):
            continue
        var s = w.unsafe_offset(_int(h, TH_STATE) + (line * n + i) * TR_LEN)
        var dz = w[unsafe_offset=_unknown(h, line, i)]
        var m1 = D64_ZERO
        var m2 = D64_ZERO
        _moves(s, dz, aim, m1, m2)
        most = _until(s[unsafe_offset=TR_D1], dneg(dz), most)
        most = _until(s[unsafe_offset=TR_D2], dz, most)
        most = _until(s[unsafe_offset=TR_M1], m1, most)
        most = _until(s[unsafe_offset=TR_M2], m2, most)
    w[unsafe_offset=_int(h, TH_PARTS) + 2 * u] = most


@always_inline
def _step_join(line: Int, h: PW, w: PW):
    """SC_TREND_STEP_JOIN. The curve's step, and the share of the gap the next one aims at: the square of what this one left undone."""
    if w[unsafe_offset=_int(h, TH_OPEN) + line] == UInt64(0):
        return
    var runs = sindy_runs(_int(h, TH_N))
    var parts = w.unsafe_offset(_int(h, TH_PARTS) + 2 * line * runs)
    var own = w.unsafe_offset(_int(h, TH_LINE) + line * TL_LEN)
    var most = D64_INF
    for g in range(runs):  # the runs
        most = dmin(most, parts[unsafe_offset=2 * g])
    var step = dmin(D64_ONE, dmul(_SHARE, most))
    var left = dsub(D64_ONE, step)
    own[unsafe_offset=TL_STEP] = step
    own[unsafe_offset=TL_NEXT] = dmin(_MOST_SHARE, dmax(_LEAST_SHARE, dmul(left, left)))


@always_inline
def _move(u: Int, h: PW, w: PW):
    """SC_TREND_MOVE. Row i of curve l (u = l n + i) takes the step."""
    var n = _int(h, TH_N)
    var line = u // n
    if w[unsafe_offset=_int(h, TH_OPEN) + line] == UInt64(0) or not _has(h, w, u - line * n):
        return
    var own = w.unsafe_offset(_int(h, TH_LINE) + line * TL_LEN)
    var s = w.unsafe_offset(_int(h, TH_STATE) + u * TR_LEN)
    var dz = w[unsafe_offset=_unknown(h, line, u - line * n)]
    var step = own[unsafe_offset=TL_STEP]
    var m1 = D64_ZERO
    var m2 = D64_ZERO
    _moves(s, dz, own[unsafe_offset=TL_AIM], m1, m2)
    s[unsafe_offset=TR_M1] = dfma(step, m1, s[unsafe_offset=TR_M1])
    s[unsafe_offset=TR_M2] = dfma(step, m2, s[unsafe_offset=TR_M2])
    s[unsafe_offset=TR_D1] = dfma(step, dneg(dz), s[unsafe_offset=TR_D1])
    s[unsafe_offset=TR_D2] = dfma(step, dz, s[unsafe_offset=TR_D2])
    s[unsafe_offset=TR_Z] = dfma(step, dz, s[unsafe_offset=TR_Z])


@always_inline
def _end(u: Int, a: QuadArgs, h: PW, w: PW):
    """SC_TREND_END. Sample i of curve l (u = l n + i): the source less M' times z; i1 1: times the way back's unknowns."""
    var n = _int(h, TH_N)
    var b = _int(h, TH_B)
    var line = u // n
    var i = u - line * n
    var at = _place(h, line, i)
    var v = w[unsafe_offset=_int(h, TH_SRC) + at]
    for p in range(b + 1):  # small-loop(the rows that hold the sample, the last first)
        var r = i - p
        if r < 0 or not _has(h, w, r):
            continue
        var z = w[unsafe_offset=_unknown(h, line, r) if a.i1 != 0 else _int(h, TH_STATE) + (line * n + r) * TR_LEN + TR_Z]
        v = dsub(v, dmul(w[unsafe_offset=_int(h, TH_ROWS) + r * (b + 1) + p], z))
    w[unsafe_offset=_int(h, TH_DST) + at] = v


@always_inline
def _held(u: Int, h: PW, w: PW):
    """SC_TREND_HELD. Whether row i of curve l (u = l n + i) is held on the way back: its bound weighs more in the last system than M M' does."""
    var n = _int(h, TH_N)
    var line = u // n
    var i = u - line * n
    var dst = _int(h, TH_HELD) + _int(h, TH_FIRST) * n + u
    w[unsafe_offset=dst] = UInt64(1)
    if _has(h, w, i):
        var s = w.unsafe_offset(_int(h, TH_STATE) + u * TR_LEN)
        var more = dadd(ddiv(s[unsafe_offset=TR_M1], s[unsafe_offset=TR_D1]), ddiv(s[unsafe_offset=TR_M2], s[unsafe_offset=TR_D2]))
        if not dgt(more, _near(h, w, i, i)):
            w[unsafe_offset=dst] = UInt64(0)


@always_inline
def trend_cell[CELL: Int](u: Int, a: QuadArgs, w: PW, scr: PW):
    """Unit u of the launch CELL; i0 where the head stands (sindy/words.mojo TH_*)."""
    var h = w.unsafe_offset(a.i0)
    comptime if CELL == SC_TREND_ROWS:
        _rows(u, h, w)
    elif CELL == SC_TREND_ROW_PRODUCTS:
        _row_products(u, h, w)
    elif CELL == SC_TREND_OPEN:
        w[unsafe_offset=_int(h, TH_OPEN) + u] = UInt64(1)
    elif CELL == SC_TREND_SIDE:
        _side(u, h, w)
    elif CELL == SC_TREND_SIDE_JOIN:
        _side_join(u, h, w)
    elif CELL == SC_TREND_START:
        _start(u, h, w)
    elif CELL == SC_TREND_GAP:
        _gap(u, h, w)
    elif CELL == SC_TREND_GAP_JOIN:
        _gap_join(u, h, w)
    elif CELL == SC_TREND_BLOCK:
        _block(u, a, h, w)
    elif CELL == SC_TREND_ODD:
        _odd(u, a, h, w)
    elif CELL == SC_TREND_EVEN:
        _even(u, a, h, w, scr)
    elif CELL == SC_TREND_BACK:
        _back(u, a, h, w)
    elif CELL == SC_TREND_STEP:
        _step(u, h, w)
    elif CELL == SC_TREND_STEP_JOIN:
        _step_join(u, h, w)
    elif CELL == SC_TREND_MOVE:
        _move(u, h, w)
    elif CELL == SC_TREND_END:
        _end(u, a, h, w)
    else:
        comptime assert CELL == SC_TREND_HELD, "sindy/trend.mojo: no such launch"
        _held(u, h, w)


# ---------------------------------------------------------------- the driver


struct SindyTrend(ImplicitlyCopyable, Movable):
    """Trend filtering of the curves of a field: n samples, `inner` numbers behind each. The places are a run's, laid out before its column."""

    var n: Int
    var inner: Int
    var lines: Int
    var b: Int
    var alpha: Float64
    var coords: Int
    var spans: Int
    var head: Int
    var rows: Int
    var gram: Int
    var held: Int
    #: of the curves solved together
    var some: Int
    var state: Int
    var system: Int
    var line: Int
    var open: Int
    var parts: Int
    var found: Int

    def __init__(out self, order: Int, alpha: Float64, n: Int, inner: Int, count: Int, coords: Int, spans: Int):
        """Without places: of a method that does not take it."""
        self.n = n
        self.inner = inner
        self.lines = count // max(n, 1)
        self.b = order + 2
        self.alpha = alpha
        self.coords = coords
        self.spans = spans
        self.head = 0
        self.rows = 0
        self.gram = 0
        self.held = 0
        self.some = 0
        self.state = 0
        self.system = 0
        self.line = 0
        self.open = 0
        self.parts = 0
        self.found = 0

    def blocks(self) -> Int:
        return (self.n + self.b - 1) // self.b

    def words(mut self, first: Int) -> Int:
        """Lays its places out from `first` on; how many words they are."""
        var n = self.n
        var runs = sindy_runs(n)
        var each = n * TR_LEN + self.blocks() * _wide(self.b) + TL_LEN + 1 + 2 * runs
        self.some = min(max(_ROOM // each, 1), self.lines)
        self.head = first
        self.rows = self.head + TH_LEN
        self.gram = self.rows + n * (self.b + 1)
        self.held = self.gram + n * (self.b + 1)
        self.state = self.held + n * self.lines
        self.system = self.state + self.some * n * TR_LEN
        self.line = self.system + self.some * self.blocks() * _wide(self.b)
        self.open = self.line + self.some * TL_LEN
        self.parts = self.open + self.some
        self.found = self.parts + 2 * runs * self.some
        return self.found + sindy_runs(self.some) - first

    def _head(self, src: Int, dst: Int, first: Int) -> List[UInt64]:
        var h = List[UInt64](length=TH_LEN, fill=UInt64(0))
        h[TH_N] = UInt64(self.n)
        h[TH_B] = UInt64(self.b)
        h[TH_INNER] = UInt64(self.inner)
        h[TH_FIRST] = UInt64(first)
        h[TH_BLOCKS] = UInt64(self.blocks())
        h[TH_COORDS] = UInt64(self.coords)
        h[TH_SPANS] = UInt64(self.spans)
        h[TH_ROWS] = UInt64(self.rows)
        h[TH_GRAM] = UInt64(self.gram)
        h[TH_STATE] = UInt64(self.state)
        h[TH_SYSTEM] = UInt64(self.system)
        h[TH_LINE] = UInt64(self.line)
        h[TH_OPEN] = UInt64(self.open)
        h[TH_PARTS] = UInt64(self.parts)
        h[TH_HELD] = UInt64(self.held)
        h[TH_SRC] = UInt64(src)
        h[TH_DST] = UInt64(dst)
        h[TH_ALPHA] = dw(self.alpha)
        return h^

    def make[C: WordColumn](self, mut c: C) raises:
        """The rows of the differences and their products, which every curve shares. After the axis' places."""
        c.put(self.head, self._head(0, 0, 0))
        c.run[SC_TREND_ROWS](self.n, 0, 0, 8 * self.b, QuadArgs(self.head))
        c.run[SC_TREND_ROW_PRODUCTS](self.n, 0, 0, 2 * self.b * self.b, QuadArgs(self.head))

    def _solve[C: WordColumn](self, mut c: C, count: Int) raises:
        """The systems of `count` curves."""
        var blocks = self.blocks()
        var b = self.b
        var work = 8 * b * b * b
        var apart = 1
        while apart < blocks:  # driver-loop: over the rounds of the cyclic reduction
            var out_ = (blocks - apart + 2 * apart - 1) // (2 * apart)
            var stay = (blocks + 2 * apart - 1) // (2 * apart)
            c.run[SC_TREND_ODD](count * out_, 0, 0, work, QuadArgs(self.head, apart, 2 * apart, out_))
            c.run[SC_TREND_EVEN](count * stay, b * b, 0, work, QuadArgs(self.head, apart, 2 * apart, stay))
            apart *= 2
        c.run[SC_TREND_ODD](count, 0, 0, work, QuadArgs(self.head, 0, 1, 1))
        while apart > 1:  # driver-loop: over the rounds, the last first
            apart //= 2
            var out_ = (blocks - apart + 2 * apart - 1) // (2 * apart)
            c.run[SC_TREND_BACK](count * out_, 0, 0, 4 * b * b, QuadArgs(self.head, apart, 2 * apart, out_))

    def smooth[C: WordColumn](self, mut c: C, src: Int, dst: Int) raises:
        """The field at `src` filtered into `dst`; which rows are held stays for `back`."""
        var n = self.n
        var b = self.b
        var runs = sindy_runs(n)
        var each = sindy_run_length(n)
        var first = 0
        while first < self.lines:  # driver-loop: over the parts of the curves
            var count = min(self.some, self.lines - first)
            c.put(self.head, self._head(src, dst, first))
            var a = QuadArgs(self.head)
            c.run[SC_TREND_OPEN](count, 0, 0, 1, a)
            c.run[SC_TREND_SIDE](count * runs, 0, 0, 4 * b * each, a)
            c.run[SC_TREND_SIDE_JOIN](count, 0, 0, 2 * runs, a)
            c.run[SC_TREND_START](count * n, 0, 0, 8, a)
            var steps = 0
            while True:  # driver-loop: over the steps of the interior point
                c.run[SC_TREND_GAP](count * runs, 0, 0, 4 * each, a)
                c.run[SC_TREND_GAP_JOIN](count, 0, 0, 2 * runs, a)
                if self._open(c, count) == 0:
                    break
                if steps == TREND_STEPS:
                    raise Error("RuntimeError: mojolearn.sindy.SINDyDerivative: the trend filter of a curve did not come to rest in "
                                + String(TREND_STEPS) + " steps of its interior point: scale x, t and alpha nearer to 1")
                c.run[SC_TREND_BLOCK](count * self.blocks(), 0, 0, 16 * b * b, QuadArgs(self.head, 0))
                self._solve(c, count)
                c.run[SC_TREND_STEP](count * runs, 0, 0, 16 * each, a)
                c.run[SC_TREND_STEP_JOIN](count, 0, 0, runs, a)
                c.run[SC_TREND_MOVE](count * n, 0, 0, 16, a)
                steps += 1
            c.run[SC_TREND_END](count * n, 0, 0, 4 * b, QuadArgs(self.head, 0))
            c.run[SC_TREND_HELD](count * n, 0, 0, 8, a)
            first += count

    def back[C: WordColumn](self, mut c: C, src: Int, dst: Int) raises:
        """The transposed product of `smooth`'s slope at the field it was last given, which is the slope itself."""
        var n = self.n
        var b = self.b
        var first = 0
        while first < self.lines:  # driver-loop: over the parts of the curves
            var count = min(self.some, self.lines - first)
            c.put(self.head, self._head(src, dst, first))
            c.run[SC_TREND_OPEN](count, 0, 0, 1, QuadArgs(self.head))
            c.run[SC_TREND_BLOCK](count * self.blocks(), 0, 0, 16 * b * b, QuadArgs(self.head, 1))
            self._solve(c, count)
            c.run[SC_TREND_END](count * n, 0, 0, 4 * b, QuadArgs(self.head, 1))
            first += count

    def _open[C: WordColumn](self, mut c: C, count: Int) raises -> Int:
        """How many curves go on. Waits, and reads a word a run."""
        var runs = sindy_runs(count)
        c.run[SC_FINITE](runs, 0, 0, sindy_run_length(count), QuadArgs(self.open, count, self.found, 1))
        var each = c.take(self.found, runs)
        var total = 0
        for k in range(runs):  # small-loop(the runs: at most 1024)
            total += Int(each[k])
        return total
