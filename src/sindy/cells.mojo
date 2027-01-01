# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ARITHMETIC OVER THE SAMPLES, one function a launch: `sindy_cell` is the one function a host task's turn and a device
thread run (sindy/column.mojo). A unit is one sample, one number of a field, one run of a sum or one
entry of a matrix. The regressions, a target a unit: sindy/regress.mojo. The mathematics: docs/families/sindy.md.

A FEATURE is a product of factors: a whole power of an input, f(number * input) for an operation f of a saved program's
language, or a number a saved program answers (sindy/words.mojo FT_*, FA_*). So one body evaluates every library, and one takes a
gradient back.

A DERIVATIVE ALONG AN AXIS is a band: every sample has a window and its weights, so the derivative, the smoothing before it and
the transposed product of either are one pair of bodies.

float64 words in one fixed order (core/d64_words.mojo). No allocation, no state. `scr`: the unit's own words."""
from std.atomic import Atomic
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dfma, dfrom_int, dlt, dmul, dneg, dsub,
)
from optimize.quad_words import QuadArgs
from randstreams.stream import rs_integer_at, rs_permutation_at, rs_stream
from sindy.words import (
    FA_POWER, FA_PROGRAM, FA_UNARY, FT_FACTOR, FT_FACTOR_AT, FT_FEATURES, FT_INPUTS, FT_LEN, FT_OUTPUTS, FT_PROGRAMS, FT_PROGRAM_AT, FT_SLOTS,
    PR_COUNT, PR_FIRST, PR_INPUTS, PR_INPUTS_AT, PR_LEN, PR_PLAN, SC_APPLY, SC_APPLY_BACK, SC_BAND, SC_CENTRE, SC_COLUMN, SC_COUNT, SC_DRAW,
    SC_FEATURES, SC_FEATURE_PULL, SC_FINITE, SC_GRAM, SC_GRAM_SUM, SC_KEEP, SC_MAP, SC_NEXT, SC_PLACES, SC_TURN, SC_PRODUCT, SC_PULL_ROWS,
    SC_SCORE, SC_SCORE_END, SC_SCORE_PULL, SC_SHARE, WN_BOUNDARY, WN_COUNT, WN_FIRST, WN_LEN, WN_LOW, WN_SIZE, sindy_run_length,
)
from usermodel.eval import um_adjoints_zeroed, um_backward, um_forward, um_header, um_ref, um_unary, um_unary_slope
from usermodel.words import UH_NIN, UH_OUT, uh_in_size, uh_in_slot

comptime PW = MutPointer[UInt64, MutAnyOrigin]

comptime _INF_BITS = UInt64(0x7FF0000000000000)


@always_inline
def _int(w: PW, at: Int) -> Int:
    return Int(w[unsafe_offset=at])


@always_inline
def _power(x: D64, e: Int) -> D64:
    """x to the whole power e >= 0, by e products."""
    var v = D64_ONE
    for _ in range(e):  # the exponent: a library's degree
        v = dmul(v, x)
    return v


# ---------------------------------------------------------------- the features


@always_inline
def _programs(t: PW, plan: PW, z: PW, answers: PW, own: PW):
    """Every program of the library at one sample: its numbers behind those of the ones before."""
    for k in range(_int(t, FT_PROGRAMS)):  # the library's programs
        var row = t.unsafe_offset(_int(t, FT_PROGRAM_AT) + k * PR_LEN)
        var one = plan.unsafe_offset(_int(row, PR_PLAN))
        _load(t, row, one, z, own)
        um_forward[DType.uint64](one, own)
        var answer = um_ref[DType.uint64](one, own, um_header[DType.uint64](one, UH_OUT))
        for e in range(_int(row, PR_COUNT)):  # its numbers
            answers[unsafe_offset=_int(row, PR_FIRST) + e] = answer[unsafe_offset=e]


@always_inline
def _load(t: PW, row: PW, one: PW, z: PW, own: PW):
    """The chosen inputs of a sample into a program's own words, in the order of its inputs."""
    var chosen = t.unsafe_offset(_int(row, PR_INPUTS_AT))
    var at = 0
    for k in range(um_header[DType.uint64](one, UH_NIN)):  # the program's inputs
        var n = um_header[DType.uint64](one, uh_in_size(k))
        var slot = um_header[DType.uint64](one, uh_in_slot(k))
        for e in range(n):  # the input's words
            own[unsafe_offset=slot + e] = z[unsafe_offset=_int(chosen, at + e)]
        at += n


@always_inline
def _factor(f: PW, z: PW, answers: PW) -> D64:
    """A factor's value."""
    var code = _int(f, 0)
    if code == FA_PROGRAM:
        return answers[unsafe_offset=_int(f, 2)]
    var x = z[unsafe_offset=_int(f, 1)]
    if code == FA_POWER:
        return _power(x, _int(f, 2))
    return um_unary[DType.uint64](code - FA_UNARY, dmul(f[unsafe_offset=2], x), D64_ZERO)


@always_inline
def _factor_slope(f: PW, z: PW) -> D64:
    """The derivative of a power or a function in its input."""
    var x = z[unsafe_offset=_int(f, 1)]
    if _int(f, 0) == FA_POWER:
        var e = _int(f, 2)
        return dmul(dfrom_int(e), _power(x, e - 1)) if e > 0 else D64_ZERO
    var number = f[unsafe_offset=2]
    var inner = dmul(number, x)
    var op = _int(f, 0) - FA_UNARY
    var y = um_unary[DType.uint64](op, inner, D64_ZERO)
    return dmul(number, um_unary_slope[DType.uint64](op, inner, y, D64_ZERO))


@always_inline
def _features(u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """SC_FEATURES. Sample u: i0 the table of inputs, i1 that of features, i2 the library's."""
    var t = w.unsafe_offset(a.i2)
    _row(t, plan, w.unsafe_offset(a.i0 + u * _int(t, FT_INPUTS)), w.unsafe_offset(a.i1 + u * _int(t, FT_FEATURES)), scr)


@always_inline
def _row(t: PW, plan: PW, z: PW, dst: PW, scr: PW):
    """The features `dst` of the inputs z."""
    var p = _int(t, FT_FEATURES)
    _programs(t, plan, z, scr, scr.unsafe_offset(_int(t, FT_OUTPUTS)))
    var factors = t.unsafe_offset(_int(t, FT_FACTOR_AT))
    for f in range(p):  # the features
        var v = D64_ONE
        for k in range(_int(t, FT_LEN + f), _int(t, FT_LEN + f + 1)):  # its factors
            v = dmul(v, _factor(factors.unsafe_offset(k * FT_FACTOR), z, scr))
        dst[unsafe_offset=f] = v


@always_inline
def _map(a: QuadArgs, plan: PW, w: PW, scr: PW):
    """SC_MAP. A discrete-time model from its first state: row s + 1 of the i3 rows at i2 is the features of row s, and of row s of the i6
    controls at i5, times the coefficients at i1; i0 the library's table, i4 the states. One state follows from the one before, so one unit
    makes them all."""
    var t = w.unsafe_offset(a.i0)
    var p = _int(t, FT_FEATURES)
    var z = scr
    var theta = z.unsafe_offset(_int(t, FT_INPUTS))
    var own = theta.unsafe_offset(p)
    for s in range(a.i3 - 1):  # the steps
        var here = w.unsafe_offset(a.i2 + s * a.i4)
        for j in range(a.i4):  # the state
            z[unsafe_offset=j] = here[unsafe_offset=j]
        for j in range(a.i6):  # the controls
            z[unsafe_offset=a.i4 + j] = w[unsafe_offset=a.i5 + s * a.i6 + j]
        _row(t, plan, z, theta, own)
        for j in range(a.i4):  # the next state
            var c = w.unsafe_offset(a.i1 + j * p)
            var v = D64_ZERO
            for k in range(p):  # the features
                v = dfma(theta[unsafe_offset=k], c[unsafe_offset=k], v)
            here[unsafe_offset=a.i4 + j] = v


@always_inline
def _turned(u: Int, a: QuadArgs, w: PW):
    """SC_TURN. Number u of the table of i2 columns at i1, the transposed one of the i2 rows at i0 of i3 columns each; and so for each
    further table of i2 i3 numbers behind it."""
    var table = u - u % (a.i2 * a.i3)
    var line = (u - table) // a.i2
    w[unsafe_offset=a.i1 + u] = w[unsafe_offset=a.i0 + table + (u - table - line * a.i2) * a.i3 + line]


@always_inline
def _feature_pull(u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """SC_FEATURE_PULL. Sample u: i0 the table of inputs, i1 the gradient in the features, i2 the library's table, i3 the
    gradient in the inputs."""
    var t = w.unsafe_offset(a.i2)
    var p = _int(t, FT_FEATURES)
    var d = _int(t, FT_INPUTS)
    var outputs = _int(t, FT_OUTPUTS)
    var z = w.unsafe_offset(a.i0 + u * d)
    var given = w.unsafe_offset(a.i1 + u * p)
    var dst = w.unsafe_offset(a.i3 + u * d)
    var reached = scr.unsafe_offset(outputs)
    var own = reached.unsafe_offset(outputs)
    var held = own.unsafe_offset(_int(t, FT_SLOTS))  # a feature's factors
    _programs(t, plan, z, scr, own)
    for j in range(d):  # the inputs
        dst[unsafe_offset=j] = D64_ZERO
    for e in range(outputs):  # the programs' numbers
        reached[unsafe_offset=e] = D64_ZERO
    var factors = t.unsafe_offset(_int(t, FT_FACTOR_AT))
    for f in range(p):  # the features
        var first = _int(t, FT_LEN + f)
        var last = _int(t, FT_LEN + f + 1)
        if last - first > 1:  # (each factor once: the slopes below read all but their own)
            for o in range(first, last):  # the factors
                held[unsafe_offset=o - first] = _factor(factors.unsafe_offset(o * FT_FACTOR), z, scr)
        for k in range(first, last):  # the factor whose slope is taken
            var g = given[unsafe_offset=f]
            for o in range(first, last):  # the others
                if o != k:
                    g = dmul(g, held[unsafe_offset=o - first])
            var own_factor = factors.unsafe_offset(k * FT_FACTOR)
            if _int(own_factor, 0) == FA_PROGRAM:
                var place = _int(own_factor, 2)
                reached[unsafe_offset=place] = dadd(reached[unsafe_offset=place], g)
            else:
                var j = _int(own_factor, 1)
                dst[unsafe_offset=j] = dfma(g, _factor_slope(own_factor, z), dst[unsafe_offset=j])
    var programs = _int(t, FT_PROGRAMS)
    for k in range(programs):  # the programs, each run again (the words of the last one are the unit's: one alone is not)
        var row = t.unsafe_offset(_int(t, FT_PROGRAM_AT) + k * PR_LEN)
        var one = plan.unsafe_offset(_int(row, PR_PLAN))
        var answer = um_header[DType.uint64](one, UH_OUT)
        if answer < 0:
            continue  # (its answer is a constant)
        if programs > 1:
            _load(t, row, one, z, own)
            um_forward[DType.uint64](one, own)
        var adjoint = um_adjoints_zeroed[DType.uint64](one, own)
        for e in range(_int(row, PR_COUNT)):  # what reached its numbers
            adjoint[unsafe_offset=answer + e] = reached[unsafe_offset=_int(row, PR_FIRST) + e]
        um_backward[DType.uint64](one, own)
        var chosen = t.unsafe_offset(_int(row, PR_INPUTS_AT))
        var at = 0
        for i in range(um_header[DType.uint64](one, UH_NIN)):  # the program's inputs
            var n = um_header[DType.uint64](one, uh_in_size(i))
            var slot = um_header[DType.uint64](one, uh_in_slot(i))
            for e in range(n):  # the input's words
                var j = _int(chosen, at + e)
                dst[unsafe_offset=j] = dadd(dst[unsafe_offset=j], adjoint[unsafe_offset=slot + e])
            at += n


# ---------------------------------------------------------------- derivatives along an axis


@always_inline
def _span(u: Int, spans: PW, mut low: Int, mut high: Int):
    """The trajectory sample u lies in: spans is their count, then where each begins, then the end."""
    var k = 0
    var above = _int(spans, 0)
    while k + 1 < above:  # bisection: the last trajectory that begins at u or before it
        var middle = (k + above) // 2
        if u >= _int(spans, 1 + middle):
            k = middle
        else:
            above = middle
    low = _int(spans, 1 + k)
    high = _int(spans, 2 + k)


@always_inline
def _band(u: Int, a: QuadArgs, w: PW, scr: PW):
    """SC_BAND. Sample u of the axis: its window (WN_*) at i3 and i8 weights at i2. i0 the places along the axis, i1 the
    trajectories. i9 0: the finite difference of order i6 over i4 places around the sample, or, where they do not fit, over
    the first or the last i5 of the trajectory (i7: the axis is a circle instead, the step across its seam that of its
    start); the weights by B. Fornberg's recurrence (Math. Comp. 51, 1988, 699-706), for any spacing; NaN for a sample whose
    next one is not later, so times that do not rise are never fitted. i9 1: the smoothing window of i4 samples, its weights the row
    of the table at i5 (sindy/asked.mojo `savgol_table`) of the sample's place in it."""
    var low = 0
    var high = 0
    _span(u, w.unsafe_offset(a.i1), low, high)
    var count = high - low
    var size = a.i4
    var first = u - low - (size - 1) // 2
    var boundary = first < 0 or first + size > count
    if boundary and a.i7 == 0:
        if a.i9 == 0:
            size = a.i5
        first = 0 if 2 * (u - low) < count else count - size
    var row = w.unsafe_offset(a.i3 + u * WN_LEN)
    row[unsafe_offset=WN_FIRST] = UInt64(first + count if first < 0 else first)
    row[unsafe_offset=WN_LOW] = UInt64(low)
    row[unsafe_offset=WN_COUNT] = UInt64(count)
    row[unsafe_offset=WN_SIZE] = UInt64(size)
    row[unsafe_offset=WN_BOUNDARY] = UInt64(1 if boundary and a.i7 == 0 else 0)
    var dst = w.unsafe_offset(a.i2 + u * a.i8)
    for k in range(a.i8):  # the weights
        dst[unsafe_offset=k] = D64_ZERO
    if a.i9 != 0:
        var own = w.unsafe_offset(a.i5 + (u - low - first) * size)
        for k in range(size):  # the window
            dst[unsafe_offset=k] = own[unsafe_offset=k]
        return
    var places = w.unsafe_offset(a.i0)
    var here = places[unsafe_offset=u]
    if u + 1 < high and not dlt(here, places[unsafe_offset=u + 1]):
        for k in range(size):  # the weights
            dst[unsafe_offset=k] = D64_NAN
        return
    var around = D64_ZERO
    if a.i7 != 0:
        around = dadd(dsub(places[unsafe_offset=high - 1], places[unsafe_offset=low]),
                      dsub(places[unsafe_offset=low + 1], places[unsafe_offset=low]))
    var m = a.i6
    var c = scr.unsafe_offset(size)
    for k in range(size):  # the window's places, from the sample
        var at = first + k
        var turn = D64_ZERO
        if at < 0:
            at += count
            turn = dneg(around)
        elif at >= count:
            at -= count
            turn = around
        scr[unsafe_offset=k] = dadd(dsub(places[unsafe_offset=low + at], here), turn)
    for k in range(size * (m + 1)):  # the recurrence's table, a row a place
        c[unsafe_offset=k] = D64_ZERO
    c[unsafe_offset=0] = D64_ONE
    var c1 = D64_ONE
    var c4 = scr[unsafe_offset=0]
    for i in range(1, size):  # one more place
        var most = min(i, m)
        var c2 = D64_ONE
        var c5 = c4
        c4 = scr[unsafe_offset=i]
        for j in range(i):  # the places before
            var c3 = dsub(scr[unsafe_offset=i], scr[unsafe_offset=j])
            c2 = dmul(c2, c3)
            if j == i - 1:
                for back in range(most):  # the orders, the highest first
                    var k = most - back
                    var part = dsub(dmul(dfrom_int(k), c[unsafe_offset=(i - 1) * (m + 1) + k - 1]), dmul(c5, c[unsafe_offset=(i - 1) * (m + 1) + k]))
                    c[unsafe_offset=i * (m + 1) + k] = ddiv(dmul(c1, part), c2)
                c[unsafe_offset=i * (m + 1)] = dneg(ddiv(dmul(c1, dmul(c5, c[unsafe_offset=(i - 1) * (m + 1)])), c2))
            for back in range(most):  # the orders, the highest first
                var k = most - back
                var at = j * (m + 1) + k
                c[unsafe_offset=at] = ddiv(dsub(dmul(c4, c[unsafe_offset=at]), dmul(dfrom_int(k), c[unsafe_offset=at - 1])), c3)
            c[unsafe_offset=j * (m + 1)] = ddiv(dmul(c4, c[unsafe_offset=j * (m + 1)]), c3)
        c1 = c2
    for k in range(size):  # the weights
        dst[unsafe_offset=k] = c[unsafe_offset=k * (m + 1) + m]


@always_inline
def _apply(u: Int, a: QuadArgs, w: PW):
    """SC_APPLY. Number u of a field whose axis has i5 samples and i6 numbers behind each: i0 the field, i1 the answer, i2 the
    weights, i4 a window's words of them, i3 the windows."""
    var r = u % a.i6
    var line = u // a.i6
    var i = line % a.i5
    var base = (line - i) * a.i6 + r
    var row = w.unsafe_offset(a.i3 + i * WN_LEN)
    var weights = w.unsafe_offset(a.i2 + i * a.i4)
    var count = _int(row, WN_COUNT)
    var s = D64_ZERO
    for k in range(_int(row, WN_SIZE)):  # the window
        var at = _int(row, WN_FIRST) + k
        if at >= count:
            at -= count
        s = dfma(weights[unsafe_offset=k], w[unsafe_offset=a.i0 + base + (_int(row, WN_LOW) + at) * a.i6], s)
    w[unsafe_offset=a.i1 + u] = s


@always_inline
def _apply_back(u: Int, a: QuadArgs, w: PW):
    """SC_APPLY_BACK. `_apply`'s transposed product: number u gets, from every sample whose window holds it, that sample's
    number times the weight. i7: the axis is a circle, so every sample of the trajectory is asked."""
    var r = u % a.i6
    var line = u // a.i6
    var j = line % a.i5
    var base = (line - j) * a.i6 + r
    var here = w.unsafe_offset(a.i3 + j * WN_LEN)
    var low = _int(here, WN_LOW)
    var count = _int(here, WN_COUNT)
    var own = j - low
    var begin = 0 if a.i7 != 0 else max(own - a.i4 + 1, 0)
    var end = count if a.i7 != 0 else min(own + a.i4, count)
    var s = D64_ZERO
    for i in range(begin, end):  # the samples near enough
        var row = w.unsafe_offset(a.i3 + (low + i) * WN_LEN)
        var k = own - _int(row, WN_FIRST)
        if k < 0 and a.i7 != 0:
            k += count
        if k >= 0 and k < _int(row, WN_SIZE):
            s = dfma(w[unsafe_offset=a.i2 + (low + i) * a.i4 + k], w[unsafe_offset=a.i0 + base + (low + i) * a.i6], s)
    w[unsafe_offset=a.i1 + u] = s


@always_inline
def _column(u: Int, a: QuadArgs, w: PW):
    """SC_COLUMN. Number u of i6 columns: from column i5 on of the table at i0 (i2 columns) to column i4 on of the one at i1 (i3
    columns), or (i7) added to what stands there."""
    var line = u // a.i6
    var c = u - line * a.i6
    var v = w[unsafe_offset=a.i0 + line * a.i2 + a.i5 + c]
    var at = a.i1 + line * a.i3 + a.i4 + c
    w[unsafe_offset=at] = dadd(w[unsafe_offset=at], v) if a.i7 != 0 else v


@always_inline
def _place(u: Int, a: QuadArgs, w: PW):
    """SC_PLACES. Place u of an axis from 0 in steps of the number at i1, into i0."""
    w[unsafe_offset=a.i0 + u] = dmul(dfrom_int(u), w[unsafe_offset=a.i1])


@always_inline
def _next(u: Int, a: QuadArgs, w: PW):
    """SC_NEXT. Sample u's next state, i3 numbers of the table at i0 into the one at i1; at i2 1, and 0 (and zeros) for the last
    sample of a trajectory (i4)."""
    var low = 0
    var high = 0
    _span(u, w.unsafe_offset(a.i4), low, high)
    var some = u + 1 < high
    for j in range(a.i3):  # the state
        w[unsafe_offset=a.i1 + u * a.i3 + j] = w[unsafe_offset=a.i0 + (u + 1) * a.i3 + j] if some else D64_ZERO
    w[unsafe_offset=a.i2 + u] = UInt64(1 if some else 0)


@always_inline
def _keep(u: Int, a: QuadArgs, w: PW):
    """SC_KEEP. Of number u of a field (i5 samples of the axis, i6 numbers behind each; i3 the windows) whether its window is
    whole: at i1 1 or 0, or, i1 being 0, NaN into the field at i0 where it is not."""
    var i = (u // a.i6) % a.i5
    var whole = _int(w, a.i3 + i * WN_LEN + WN_BOUNDARY) == 0
    if a.i1 != 0:
        w[unsafe_offset=a.i1 + u] = UInt64(1 if whole else 0)
    elif not whole:
        w[unsafe_offset=a.i0 + u] = D64_NAN


# ---------------------------------------------------------------- sums over the samples


@always_inline
def _draw(u: Int, a: QuadArgs, w: PW):
    """SC_DRAW. The sample that stands at place u % i5 of model i1 + u // i5's own: of i2 samples, drawn with replacement (i3) or without, by
    the model's stream of the seed at i4."""
    var m = u // a.i5
    var place = UInt64(u - m * a.i5)
    var s = rs_stream(w[unsafe_offset=a.i4], UInt64(a.i1 + m))
    if a.i3 != 0:
        w[unsafe_offset=a.i0 + u] = UInt64(Int(rs_integer_at(s, place, Int64(0), UInt64(a.i2))))
    else:
        w[unsafe_offset=a.i0 + u] = rs_permutation_at(s, UInt64(a.i2), place)


@always_inline
def _counted(u: Int, a: QuadArgs, w: PW):
    """SC_COUNT. i3 0: sample u's count at i1 cleared. i3 1: the sample at place u of a model's own (i0) counted once more, unless the word of
    it at i2 (0: none) says it does not count. Whole numbers, so the order the units come in does not matter; a count is the low half of
    its word."""
    if a.i3 == 0:
        w[unsafe_offset=a.i1 + u] = UInt64(0)
        return
    var i = _int(w, a.i0 + u)
    if a.i2 == 0 or w[unsafe_offset=a.i2 + i] != UInt64(0):
        _ = Atomic.fetch_add(w.unsafe_offset(a.i1 + i).unsafe_bitcast[Int32](), Int32(1))


@always_inline
def _gram(u: Int, a: QuadArgs, w: PW):
    """SC_GRAM. Row r of run g (u = g (i3 + i4) + r) of Z' Z, its lower triangle: Z the i3 features at i0 and the i4 targets at i1,
    side by side. i5 samples; i6: a word a sample, 0 where it does not count (0: all do); i7: the samples' numbers (0: their own). i8: the
    runs of a matrix, where several follow one another, each of its own i5 numbers at i7 (0: one matrix)."""
    var side = a.i3 + a.i4
    var g = u // side
    var r = u - g * side
    var each = sindy_run_length(a.i5)
    var dst = w.unsafe_offset(a.i2 + u * side)
    for c in range(side):  # the row
        dst[unsafe_offset=c] = D64_ZERO
    var numbers = a.i7
    if a.i8 != 0:
        var m = g // a.i8
        g -= m * a.i8
        numbers += m * a.i5
    for k in range(g * each, min((g + 1) * each, a.i5)):  # the run
        var i = _int(w, numbers + k) if numbers != 0 else k
        if a.i6 != 0 and w[unsafe_offset=a.i6 + i] == UInt64(0):
            continue
        var x = w.unsafe_offset(a.i0 + i * a.i3)
        var y = w.unsafe_offset(a.i1 + i * a.i4)
        var v = x[unsafe_offset=r] if r < a.i3 else y[unsafe_offset=r - a.i3]
        for c in range(r + 1):  # the columns up to the diagonal
            dst[unsafe_offset=c] = dfma(v, x[unsafe_offset=c] if c < a.i3 else y[unsafe_offset=c - a.i3], dst[unsafe_offset=c])


@always_inline
def _gram_sum(u: Int, a: QuadArgs, w: PW):
    """SC_GRAM_SUM. Entry u of the matrices of i2 rows at i1, one behind another: each the sum over its i3 runs, which stand so at i0; both
    triangles."""
    var m = u // (a.i2 * a.i2)
    var e = u - m * a.i2 * a.i2
    var r = e // a.i2
    var c = e - r * a.i2
    var at = m * a.i3 * a.i2 * a.i2 + max(r, c) * a.i2 + min(r, c)
    var s = D64_ZERO
    for g in range(a.i3):  # the runs
        s = dadd(s, w[unsafe_offset=a.i0 + g * a.i2 * a.i2 + at])
    w[unsafe_offset=a.i1 + u] = s


@always_inline
def _product(u: Int, a: QuadArgs, w: PW):
    """SC_PRODUCT. Sample u's i4 answers at i2: its i3 features (i0) times the coefficients (i1, a row an answer)."""
    var x = w.unsafe_offset(a.i0 + u * a.i3)
    for j in range(a.i4):  # the answers
        var c = w.unsafe_offset(a.i1 + j * a.i3)
        var s = D64_ZERO
        for k in range(a.i3):  # the features
            s = dfma(x[unsafe_offset=k], c[unsafe_offset=k], s)
        w[unsafe_offset=a.i2 + u * a.i4 + j] = s


@always_inline
def _pull_rows(u: Int, a: QuadArgs, w: PW):
    """SC_PULL_ROWS. With l the adjoint unknowns (i2) and c the coefficients they belong to (i3), a row a target of i6 numbers:
    the gradient in sample u's targets, x l (i5), and in its features, (y - x c) l - (x l) c over the i7 targets (i4). i0 the
    features, i1 the targets, i8 how often each sample counts (0: once each). i9 (0: none): a row a target of what each feature's number
    is multiplied by besides, where the regression read the features' lengths."""
    var x = w.unsafe_offset(a.i0 + u * a.i6)
    var dst = w.unsafe_offset(a.i4 + u * a.i6)
    for k in range(a.i6):  # the features
        dst[unsafe_offset=k] = D64_ZERO
    var times = 1 if a.i8 == 0 else _int(w, a.i8 + u)
    var counts = times != 0
    for j in range(a.i7):  # the targets
        var l = w.unsafe_offset(a.i2 + j * a.i6)
        var c = w.unsafe_offset(a.i3 + j * a.i6)
        var along = D64_ZERO
        var value = D64_ZERO
        for k in range(a.i6):  # the features
            along = dfma(x[unsafe_offset=k], l[unsafe_offset=k], along)
            value = dfma(x[unsafe_offset=k], c[unsafe_offset=k], value)
        if not counts:
            along = D64_ZERO
        w[unsafe_offset=a.i5 + u * a.i7 + j] = along
        if not counts:
            continue
        var rest = dsub(w[unsafe_offset=a.i1 + u * a.i7 + j], value)
        for k in range(a.i6):  # the features
            var part = dsub(dmul(rest, l[unsafe_offset=k]), dmul(along, c[unsafe_offset=k]))
            dst[unsafe_offset=k] = dadd(dst[unsafe_offset=k], part)
        if a.i9 != 0:
            var own = w.unsafe_offset(a.i9 + j * a.i6)
            for k in range(a.i6):  # the features
                dst[unsafe_offset=k] = dfma(x[unsafe_offset=k], own[unsafe_offset=k], dst[unsafe_offset=k])
        if times > 1:
            w[unsafe_offset=a.i5 + u * a.i7 + j] = dmul(dfrom_int(times), along)
    if times > 1:
        for k in range(a.i6):  # the features
            dst[unsafe_offset=k] = dmul(dfrom_int(times), dst[unsafe_offset=k])


@always_inline
def _score(u: Int, a: QuadArgs, w: PW):
    """SC_SCORE. Run u of i4 samples of i3 targets, into i2: with i6 0 the sums of the targets (i1) and how many samples count
    (i5); else, i6 the means, the sums of (target - answer)^2, the answers at i0, and of (target - mean)^2."""
    var each = sindy_run_length(a.i4)
    var q = a.i3
    var dst = w.unsafe_offset(a.i2 + u * 2 * q)
    for j in range(2 * q):  # the sums
        dst[unsafe_offset=j] = D64_ZERO
    for i in range(u * each, min((u + 1) * each, a.i4)):  # the run
        if a.i5 != 0 and w[unsafe_offset=a.i5 + i] == UInt64(0):
            continue
        for j in range(q):  # the targets
            var y = w[unsafe_offset=a.i1 + i * q + j]
            if a.i6 == 0:
                dst[unsafe_offset=j] = dadd(dst[unsafe_offset=j], y)
                dst[unsafe_offset=q + j] = dadd(dst[unsafe_offset=q + j], D64_ONE)
                continue
            var rest = dsub(y, w[unsafe_offset=a.i0 + i * q + j])
            var wide = dsub(y, w[unsafe_offset=a.i6 + j])
            dst[unsafe_offset=j] = dfma(rest, rest, dst[unsafe_offset=j])
            dst[unsafe_offset=q + j] = dfma(wide, wide, dst[unsafe_offset=q + j])


@always_inline
def _score_end(u: Int, a: QuadArgs, w: PW):
    """SC_SCORE_END. From the i3 runs at i0 of i2 targets: i4 0, target u's mean into i1 + u; i4 1, the mean over the targets of
    1 - (rest / spread) into i1, a target of no spread counting 1 where nothing is left and else 0; i4 2, target u's rest and spread into
    i1 + u and i1 + i2 + u."""
    var q = a.i2
    if a.i4 == 2:
        for side in range(2):  # the rest, the spread
            var s = D64_ZERO
            for g in range(a.i3):  # the runs
                s = dadd(s, w[unsafe_offset=a.i0 + g * 2 * q + side * q + u])
            w[unsafe_offset=a.i1 + side * q + u] = s
        return
    var s = D64_ZERO
    for j in range(u if a.i4 == 0 else 0, u + 1 if a.i4 == 0 else q):  # the targets
        var first = D64_ZERO
        var second = D64_ZERO
        for g in range(a.i3):  # the runs
            first = dadd(first, w[unsafe_offset=a.i0 + g * 2 * q + j])
            second = dadd(second, w[unsafe_offset=a.i0 + g * 2 * q + q + j])
        if a.i4 == 0:
            w[unsafe_offset=a.i1 + u] = ddiv(first, second)
            return
        if dlt(D64_ZERO, second):
            s = dadd(s, dsub(D64_ONE, ddiv(first, second)))
        elif not dlt(D64_ZERO, first):
            s = dadd(s, D64_ONE)
    w[unsafe_offset=a.i1] = ddiv(s, dfrom_int(q))


@always_inline
def _score_pull(u: Int, a: QuadArgs, w: PW):
    """SC_SCORE_PULL. The gradient, times the number at i8, of the score in sample u's i3 answers (i4) and targets (i5): i0 the answers, i1
    the targets, i2 each target's rest and spread, i6 the means, i7 the samples that count. A target of no spread moves nothing."""
    var q = a.i3
    var counts = a.i7 == 0 or w[unsafe_offset=a.i7 + u] != UInt64(0)
    for j in range(q):  # the targets
        var spread = w[unsafe_offset=a.i2 + q + j]
        var by_answer = D64_ZERO
        var by_target = D64_ZERO
        if counts and dlt(D64_ZERO, spread):
            var y = w[unsafe_offset=a.i1 + u * q + j]
            var each = ddiv(dmul(D64_TWO, w[unsafe_offset=a.i8]), dmul(dfrom_int(q), spread))
            by_answer = dmul(each, dsub(y, w[unsafe_offset=a.i0 + u * q + j]))
            var part = ddiv(w[unsafe_offset=a.i2 + j], spread)
            by_target = dsub(dmul(dmul(each, part), dsub(y, w[unsafe_offset=a.i6 + j])), by_answer)
        w[unsafe_offset=a.i4 + u * q + j] = by_answer
        w[unsafe_offset=a.i5 + u * q + j] = by_target


@always_inline
def _centre(u: Int, a: QuadArgs, w: PW, scr: PW):
    """SC_CENTRE. Coefficient u of i2 models of i3 numbers each at i0: their mean (i4) or median into i1."""
    if a.i4 != 0:
        var s = D64_ZERO
        for m in range(a.i2):  # the models
            s = dadd(s, w[unsafe_offset=a.i0 + m * a.i3 + u])
        w[unsafe_offset=a.i1 + u] = ddiv(s, dfrom_int(a.i2))
        return
    for m in range(a.i2):  # the models, each put in its place
        var v = w[unsafe_offset=a.i0 + m * a.i3 + u]
        var at = m
        while at > 0 and dlt(v, scr[unsafe_offset=at - 1]):  # the larger ones before
            scr[unsafe_offset=at] = scr[unsafe_offset=at - 1]
            at -= 1
        scr[unsafe_offset=at] = v
    var middle = a.i2 // 2
    var v = scr[unsafe_offset=middle]
    if a.i2 % 2 == 0:
        v = dmul(D64_HALF, dadd(scr[unsafe_offset=middle - 1], v))
    w[unsafe_offset=a.i1 + u] = v


@always_inline
def _shared(u: Int, a: QuadArgs, w: PW):
    """SC_SHARE. The gradient at i1 in coefficient u of `_centre`'s answer, handed to the i3 models of i4 numbers each whose coefficients are at
    i0, into i2: of the mean (i5) an equal part to each; of the median all of it to the model in the middle, or half to each of the
    two, in the order `_centre` puts them (of equals the earlier model first)."""
    var given = w[unsafe_offset=a.i1 + u]
    var middle = a.i3 // 2
    for m in range(a.i3):  # the models
        var part = D64_ZERO
        if a.i5 != 0:
            part = ddiv(given, dfrom_int(a.i3))
        else:
            var v = w[unsafe_offset=a.i0 + m * a.i4 + u]
            var place = 0
            for o in range(a.i3):  # those before it
                var other = w[unsafe_offset=a.i0 + o * a.i4 + u]
                if dlt(other, v) or (o < m and not dlt(v, other)):
                    place += 1
            if place == middle:
                part = given if a.i3 % 2 == 1 else dmul(D64_HALF, given)
            elif place == middle - 1 and a.i3 % 2 == 0:
                part = dmul(D64_HALF, given)
        w[unsafe_offset=a.i2 + m * a.i4 + u] = part


@always_inline
def _finite(u: Int, a: QuadArgs, w: PW):
    """SC_FINITE. Run u of i1 words at i0, into i2: how many are not finite numbers, or (i3) how many are not 0."""
    var each = sindy_run_length(a.i1)
    var found = 0
    for k in range(u * each, min((u + 1) * each, a.i1)):  # the run
        var v = w[unsafe_offset=a.i0 + k]
        if (v != UInt64(0)) if a.i3 != 0 else (dabs(v) >= _INF_BITS):
            found += 1
    w[unsafe_offset=a.i2 + u] = UInt64(found)


@always_inline
def sindy_cell[CELL: Int](u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """Unit u of the launch CELL."""
    comptime if CELL == SC_FEATURES:
        _features(u, a, plan, w, scr)
    elif CELL == SC_FEATURE_PULL:
        _feature_pull(u, a, plan, w, scr)
    elif CELL == SC_BAND:
        _band(u, a, w, scr)
    elif CELL == SC_COUNT:
        _counted(u, a, w)
    elif CELL == SC_SHARE:
        _shared(u, a, w)
    elif CELL == SC_APPLY:
        _apply(u, a, w)
    elif CELL == SC_APPLY_BACK:
        _apply_back(u, a, w)
    elif CELL == SC_COLUMN:
        _column(u, a, w)
    elif CELL == SC_NEXT:
        _next(u, a, w)
    elif CELL == SC_KEEP:
        _keep(u, a, w)
    elif CELL == SC_DRAW:
        _draw(u, a, w)
    elif CELL == SC_GRAM:
        _gram(u, a, w)
    elif CELL == SC_GRAM_SUM:
        _gram_sum(u, a, w)
    elif CELL == SC_PRODUCT:
        _product(u, a, w)
    elif CELL == SC_PULL_ROWS:
        _pull_rows(u, a, w)
    elif CELL == SC_SCORE:
        _score(u, a, w)
    elif CELL == SC_SCORE_END:
        _score_end(u, a, w)
    elif CELL == SC_MAP:
        _map(a, plan, w, scr)
    elif CELL == SC_TURN:
        _turned(u, a, w)
    elif CELL == SC_SCORE_PULL:
        _score_pull(u, a, w)
    elif CELL == SC_PLACES:
        _place(u, a, w)
    elif CELL == SC_CENTRE:
        _centre(u, a, w, scr)
    else:
        comptime assert CELL == SC_FINITE, "no such launch"
        _finite(u, a, w)
