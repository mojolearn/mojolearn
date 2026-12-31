# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE METHODS THAT PUT THE POINTS IN ORDER: analyze.rbd_fast and its gradient, analyze.delta and analyze.pawn (sensitivity/cells_order.mojo
has the mathematics of each step). An order is a merge sort of every line at once, a launch a doubling of the runs.

A BOOTSTRAP sorts each replicate's points again, so a call holds the lines of some replicates at a time (`_span`), as many as keep its
arrays below _HELD numbers, and writes their indices behind those before; which replicates share a part changes no number.

CARE: once per call; the loops here are over the parts of the bootstrap and the doublings of a sort. No state."""
from core.d64_words import D64_ONE, dadd, dceil_int, ddiv, dexp, dfrom_int, dmul, dpow, dsub, dw
from core.fn_entry_kit import FnF64Ptr, FnIntPtr
from sensitivity.admit import (
    SA_GRAD, SA_X, SQ_LEVELS, SQ_METHOD, SensDraws, SensGiven, SensProblem, sens_points, sens_refused, sens_values, sens_whole,
)
from sensitivity.analyses import SensAnswer, sens_mean, sens_sums, sens_twiddles, sens_waves
from sensitivity.run import SensCall
from sensitivity.words import (
    SC_ACROSS, SC_ALONG, SC_BACK, SC_BESIDE, SC_CLASS, SC_CLASS_GAP, SC_COUNT, SC_DELTA, SC_DENSITY, SC_DENSITY_OF, SC_EDGE, SC_EXTREME,
    SC_FIRST, SC_FOLD, SC_GAP, SC_KEYS, SC_LARGEST, SC_LESS, SC_MERGE, SC_PLACES, SC_PUT, SC_RANKED, SC_SUMMARY, SC_TAKE, SC_UNBIAS,
    SC_WAVE_INDEX, SC_WAVE_PULL, SC_WITHIN, SENS_BLOCK, SENS_GRID, sens_blocks,
)

#: the numbers the arrays of one part of a bootstrap hold together, about
comptime _HELD = 33554432
#: what analyze.delta is asked (the schema's spellings)
comptime _DELTA_ALL = 0
comptime _DELTA_DELTA = 1
comptime _DELTA_SOBOL = 2


def _span(replicates: Int, each: Int) -> Int:
    """The replicates of one part."""
    return max(1, min(replicates, _HELD // max(each, 1)))


def _ordered[DEVICE: Bool](mut call: SensCall[DEVICE], x: Int, n: Int, d: Int, first: Int, count: Int, draws: Int, key: UInt64) raises -> Int:
    """The places of the points of replicates first .. first + count - 1 in the order of each of the d columns of x."""
    var lines = count * d
    var keys = call.room(lines * n)
    call.run[SC_KEYS](lines * n, 32, call.says([UInt64(n), UInt64(d), UInt64(first), UInt64(draws), key]), x, 0, 0, keys)
    var words = (lines * n + 1) // 2  # (int32 places, two a word)
    var here = call.room(words)
    var there = call.room(words)
    call.run[SC_PLACES](lines * n, 1, call.says([UInt64(n)]), 0, 0, 0, here)
    var width = 1
    while width < n:  # driver-loop: over the doublings of the sorted runs
        call.run[SC_MERGE](lines * n, 64, call.says([UInt64(n), UInt64(width)]), here, keys, 0, there)
        var made = there
        there = here
        here = made
        width *= 2
    return here


# ---------------------------------------------------------------- rbd_fast


def _curves_admitted(q: FnIntPtr, n: Int, who: String) raises -> Int:
    """The harmonics M of rbd_fast."""
    var harmonics = sens_whole(q, SQ_LEVELS, 1, String("M"), who)
    if n <= 2 * harmonics:
        raise sens_refused(who, "M=" + String(harmonics) + " frequencies need more than " + String(2 * harmonics) + " points, got " + String(n))
    return harmonics


def analyze_rbd_fast[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    var who = String("analyze.rbd_fast")
    var problem = SensProblem(a, q, who)
    problem.ungrouped(who)
    var d = problem.d
    var x = sens_points(a, q, SA_X, d, String("X"), who)
    var n = x.x.dims[0]
    var y = sens_values(a, q, n, who)
    var draws = SensDraws(q, f, who)
    var harmonics = _curves_admitted(q, n, who)
    var made = SensAnswer([String("S1"), String("S1_conf")], x.there and y.there)
    var call = SensCall[DEVICE]()
    var points = call.given(x.x.address, x.count(), x.there)
    var values = call.given(y.x.address, n, y.there)
    var wave = sens_twiddles(call, n)
    var whole = draws.count + 1
    var indices = call.room(whole * d)
    # the answers' arrays before the parts': a part's are let go behind them
    var firsts = made.ask(call, 0, [d])
    var widths = made.ask(call, 1, [d])
    var held = len(call.kept)
    var most = _span(whole, 4 * d * n)
    var first = 0
    while first < whole:  # driver-loop: over the parts of the bootstrap
        var count = min(most, whole - first)
        var order = _ordered(call, points, n, d, first, count, draws.count, draws.key)
        var curves = call.room(count * d * n)
        var p = call.says([UInt64(n), UInt64(d), UInt64(first), UInt64(draws.count), draws.key])
        call.run[SC_ALONG, 1](count * d * n, 32, p, values, order, 0, curves)
        var sums = sens_waves(call, curves, count * d, n, 1, 0, harmonics, 0, UInt64(0), wave, who)
        var part = call.room(count * d)
        call.run[SC_WAVE_INDEX, 2](count * d, 8 * harmonics, call.says([UInt64(n), UInt64(0), UInt64(harmonics)]), sums, 0, 0, part)
        call.run[SC_PUT](count * d, 1, call.says([UInt64(first * d)]), part, 0, 0, indices)
        call.drop(held)
        first += count
    call.run[SC_TAKE](d, 1, call.says([UInt64(draws.count * d), UInt64(1)]), indices, 0, 0, firsts)
    made.spread(call, widths, d, indices, 0, d, draws)
    made.end(call, result)


def rbd_fast_backward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """rbd_fast_backward(problem, X, Y, grad_S1, M): the gradient in Y of a number whose gradient in S1 is given."""
    var who = String("analyze.rbd_fast_backward")
    var problem = SensProblem(a, q, who)
    problem.ungrouped(who)
    var d = problem.d
    var x = sens_points(a, q, SA_X, d, String("X"), who)
    var n = x.x.dims[0]
    var y = sens_values(a, q, n, who)
    var g = SensGiven(a, q, SA_GRAD)
    if g.count() != d:
        raise sens_refused(who, "grad_S1 holds one number for each of the " + String(d) + " variables, got " + String(g.count()))
    var harmonics = _curves_admitted(q, n, who)
    var made = SensAnswer([String("grad_Y")], x.there and y.there and g.there)
    var call = SensCall[DEVICE]()
    var points = call.given(x.x.address, x.count(), x.there)
    var values = call.given(y.x.address, n, y.there)
    var given = call.given(g.x.address, d, g.there)
    var wave = sens_twiddles(call, n)
    var order = _ordered(call, points, n, d, 0, 1, 0, UInt64(0))
    var curves = call.room(d * n)
    call.run[SC_ALONG, 1](d * n, 8, call.says([UInt64(n), UInt64(d), UInt64(0), UInt64(0), UInt64(0)]), values, order, 0, curves)
    var sums = sens_waves(call, curves, d, n, 1, 0, harmonics, 0, UInt64(0), wave, who)
    var pulls = call.room(d * n)
    call.run[SC_WAVE_PULL](d * n, 128 * harmonics, call.says([UInt64(n), UInt64(harmonics)]), curves, sums, given, pulls)
    var back = call.room(d * n)
    call.run[SC_BACK](d * n, 2, call.says([UInt64(n)]), pulls, order, 0, back)
    var dst = made.ask(call, 0, y.x.dims)
    call.run[SC_ACROSS](n, d, call.says([UInt64(n), UInt64(d)]), back, 0, 0, dst)
    made.end(call, result)


# ---------------------------------------------------------------- delta


def _classes_of(n: Int) -> Int:
    """The classes delta cuts n points into (Plischke, Borgonovo and Smith 2013): ceil(n^(2 / (7 + tanh((1500 - n) / 500)))), at most 48.
    By the library's own functions, so that no host's rounding moves the count."""
    var at = ddiv(dfrom_int(1500 - n), dw(500.0))
    var slope = D64_ONE  # tanh, 1 or -1 past where e^(2 at) leaves float64's digits
    if n > 1500 + 10000:
        slope = dw(-1.0)
    elif n < 1500:
        var fall = dexp(dmul(dw(-2.0), at))
        slope = ddiv(dsub(D64_ONE, fall), dadd(D64_ONE, fall))
    else:
        var rise = dexp(dmul(dw(2.0), at))
        slope = ddiv(dsub(rise, D64_ONE), dadd(rise, D64_ONE))
    var power = dpow(dfrom_int(n), ddiv(dw(2.0), dadd(dw(7.0), slope)))
    return max(1, min(min(dceil_int(power), 48), n))


def _ends[DEVICE: Bool](mut call: SensCall[DEVICE], values: Int, n: Int) raises -> Int:
    """The least and the largest of n numbers, side by side."""
    var made = call.room(2)
    for side in range(2):  # small-loop(the two ends)
        var here = values
        var left = n
        while left > 1:  # driver-loop: over the levels of the reduction
            var fewer = (left + SENS_BLOCK - 1) // SENS_BLOCK
            var next = call.room(fewer)
            var p = call.says([UInt64(left)])
            if side == 0:
                call.run[SC_EXTREME, 0](fewer, SENS_BLOCK, p, here, 0, 0, next)
            else:
                call.run[SC_EXTREME, 1](fewer, SENS_BLOCK, p, here, 0, 0, next)
            here = next
            left = fewer
        call.run[SC_PUT](1, 1, call.says([UInt64(side)]), here, 0, 0, made)
    return made


def analyze_delta[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    var who = String("analyze.delta")
    var problem = SensProblem(a, q, who)
    problem.ungrouped(who)
    var d = problem.d
    var x = sens_points(a, q, SA_X, d, String("X"), who)
    var n = x.x.dims[0]
    if n < 4:
        raise sens_refused(who, "at least 4 points are needed for a density, got " + String(n))
    var y = sens_values(a, q, n, who)
    var draws = SensDraws(q, f, who)
    var method = q[unsafe_offset=SQ_METHOD]
    var of_delta = method != _DELTA_SOBOL
    var of_first = method != _DELTA_DELTA
    var classes = _classes_of(n)
    var made = SensAnswer([String("delta"), String("delta_conf"), String("S1"), String("S1_conf")], x.there and y.there)
    var call = SensCall[DEVICE]()
    var points = call.given(x.x.address, x.count(), x.there)
    var given = call.given(y.x.address, n, y.there)
    # Y less its mean: a density moves with its numbers, and its squares keep their digits
    var values = call.room(n)
    call.run[SC_LESS](n, 1, call.says([UInt64(n)]), given, sens_mean(call, given, 1, n, who), 0, values)
    var beside = call.room(2 * n)
    call.run[SC_BESIDE](2 * n, 1, call.says([UInt64(n)]), values, 0, 0, beside)
    var sums = sens_sums(call, beside, 2, n, draws.count, draws.key, 0, who)
    var ends = _ends(call, values, n)
    var whole = draws.count + 1
    var deltas = call.room(whole * d)
    var firsts = call.room(whole * d)
    var held = len(call.kept)
    var nb = sens_blocks(n)
    var most = _span(whole, d * (3 * n + classes * SENS_GRID) + SENS_GRID * nb)
    var first = 0
    while first < whole:  # driver-loop: over the parts of the bootstrap
        var count = min(most, whole - first)
        var lines = count * d
        var order = _ordered(call, points, n, d, first, count, draws.count, draws.key)
        var along = call.room(lines * n + 2)  # (and the grid's two ends behind them)
        var p = call.says([UInt64(n), UInt64(d), UInt64(first), UInt64(draws.count), draws.key])
        call.run[SC_ALONG, 0](lines * n, 32, p, values, order, 0, along)
        call.run[SC_PUT](2, 1, call.says([UInt64(lines * n)]), ends, 0, 0, along)
        var cut = call.room(2 * lines * classes)
        call.run[SC_CLASS](lines * classes, 4 * (n // classes), call.says([UInt64(n), UInt64(classes)]), along, 0, 0, cut)
        if of_first:
            var of = call.says([UInt64(n), UInt64(classes), UInt64(d), UInt64(first)])
            call.run[SC_FIRST](lines, 8 * classes, of, cut, sums, 0, firsts)
        if of_delta:
            var parts = call.room(count * SENS_GRID * nb)
            var at = call.says([UInt64(n), UInt64(nb), UInt64(first), UInt64(draws.count), draws.key])
            call.run[SC_DENSITY](count * SENS_GRID * nb, 128 * min(n, SENS_BLOCK), at, values, sums, ends, parts)
            var bumps = parts
            if nb > 1:
                bumps = call.room(count * SENS_GRID)
                call.run[SC_FOLD](count * SENS_GRID, nb, call.says([UInt64(nb)]), parts, 0, 0, bumps)
            var density = call.room(count * SENS_GRID)
            call.run[SC_DENSITY_OF](count * SENS_GRID, 256, call.says([UInt64(n), UInt64(first)]), bumps, sums, 0, density)
            var gaps = call.room(lines * classes * SENS_GRID)
            var by = call.says([UInt64(n), UInt64(classes), UInt64(d), UInt64(lines * n)])
            call.run[SC_CLASS_GAP](lines * classes * SENS_GRID, 128 * (n // classes), by, along, cut, density, gaps)
            var into = call.says([UInt64(classes), UInt64(d), UInt64(first), UInt64(lines * n)])
            call.run[SC_DELTA](lines, 2 * classes * SENS_GRID, into, gaps, along, 0, deltas)
        call.drop(held)
        first += count
    if of_delta:
        var dst = made.ask(call, 0, [d])
        call.run[SC_UNBIAS](d, whole, call.says([UInt64(draws.count), UInt64(d)]), deltas, 0, 0, dst)
        made.interval(call, 1, d, deltas, 0, d, draws)
    if of_first:
        made.take(call, 2, d, firsts, draws.count * d)
        made.interval(call, 3, d, firsts, 0, d, draws)
    made.end(call, result)


# ---------------------------------------------------------------- pawn


def analyze_pawn[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    var who = String("analyze.pawn")
    var problem = SensProblem(a, q, who)
    problem.ungrouped(who)
    var d = problem.d
    var x = sens_points(a, q, SA_X, d, String("X"), who)
    var n = x.x.dims[0]
    var y = sens_values(a, q, n, who)
    var classes = sens_whole(q, SQ_LEVELS, 1, String("S"), who)
    if classes > n:
        raise sens_refused(who, "S=" + String(classes) + " classes of " + String(n) + " points would leave classes empty")
    var made = SensAnswer([String("minimum"), String("mean"), String("median"), String("maximum"), String("CV")], x.there and y.there)
    var call = SensCall[DEVICE]()
    var points = call.given(x.x.address, x.count(), x.there)
    var values = call.given(y.x.address, n, y.there)
    var by_x = _ordered(call, points, n, d, 0, 1, 0, UInt64(0))
    var by_y = _ordered(call, values, n, 1, 0, 1, 0, UInt64(0))
    var p = call.says([UInt64(n), UInt64(d), UInt64(classes)])
    var edges = call.room(d * (classes + 1))
    call.run[SC_EDGE](d * (classes + 1), 8, p, points, by_x, 0, edges)
    var ranked = call.room(n)
    call.run[SC_RANKED](n, 4, call.says([UInt64(n)]), values, by_y, 0, ranked)
    var within = call.room(d * n)
    call.run[SC_WITHIN](d * n, 2 * classes, p, points, edges, ranked, within)
    var nb = sens_blocks(n)
    var parts = d * classes * nb
    var counted = call.says([UInt64(n), UInt64(classes), UInt64(nb)])
    var counts = call.room(parts)
    call.run[SC_COUNT](parts, min(n, SENS_BLOCK), counted, within, 0, 0, counts)
    var gaps = call.room(parts)
    call.run[SC_GAP](parts, 8 * min(n, SENS_BLOCK) + nb, counted, within, counts, ranked, gaps)
    var largest = call.room(d * classes)
    call.run[SC_LARGEST](d * classes, nb, call.says([UInt64(nb)]), gaps, 0, 0, largest)
    var one = call.says([UInt64(classes)])
    comptime for KIND in range(5):
        var dst = made.ask(call, KIND, [d])
        call.run[SC_SUMMARY, KIND](d, classes * (classes if KIND == 2 else 4), one, largest, 0, 0, dst)
    made.end(call, result)
