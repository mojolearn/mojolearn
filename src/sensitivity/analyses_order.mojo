# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE METHODS THAT PUT THE POINTS IN ORDER: analyze.rbd_fast and analyze.delta, each with its gradient, and analyze.pawn
(sensitivity/cells_order.mojo and cells_pull.mojo have the mathematics of each step). An order is a merge sort of every line at once, a
launch a doubling of the runs.

A BOOTSTRAP sorts each replicate's points again, so a call holds the lines of some replicates at a time (`sens_span`), as many as keep its
arrays below _HELD numbers, and writes their indices behind those before; which replicates share a part changes no number.

CARE: once per call; the loops here are over the parts of the bootstrap and the doublings of a sort. No state."""
from core.cell_call import CellCall
from core.d64_words import D64_ONE, dadd, dceil_int, ddiv, dexp, dfrom_int, dmul, dpow, dsub, dw
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, fn_shape_text
from sensitivity.admit import (
    SA_GRAD, SA_X, SQ_LEVELS, SQ_METHOD, SensDraws, SensGiven, SensProblem, sens_points, sens_refused, sens_values, sens_whole,
)
from sensitivity.analyses import SensAnswer, sens_mean, sens_sums, sens_twiddles, sens_waves
from sensitivity.cells import SensCells
from sensitivity.cells_pull import PULL_WORDS
from sensitivity.words import (
    SC_ACROSS, SC_ALONG, SC_BACK, SC_BESIDE, SC_CLASS, SC_CLASS_GAP, SC_COUNT, SC_DELTA, SC_DENSITY, SC_DENSITY_OF, SC_EDGE, SC_EXTREME,
    SC_FIRST, SC_FOLD, SC_GAP, SC_KEYS, SC_LARGEST, SC_LESS, SC_MERGE, SC_OVER, SC_PLACES, SC_PULL_ACROSS, SC_PULL_ADD, SC_PULL_BUMP, SC_PULL_CLASS,
    SC_PULL_END, SC_PULL_GATHER, SC_PULL_MEANS, SC_PULL_MEANS_AT, SC_PULL_POINTS, SC_PULL_SHARED, SC_PULL_SIDES, SC_PULL_SIGN, SC_PULL_STEP,
    SC_PULL_TIED, SC_PULL_VALUE, SC_PULL_WHOLE, SC_PUT, SC_RANKED, SC_SUMMARY, SC_TAKE, SC_UNBIAS, SC_WAVE_INDEX, SC_WAVE_PULL, SC_WITHIN,
    SENS_BLOCK, SENS_GRID, sens_blocks, wave_lines,
)

#: the numbers the arrays of one part of a bootstrap hold together, about
comptime _HELD = 33554432
#: what analyze.delta is asked (the schema's spellings)
comptime _DELTA_ALL = 0
comptime _DELTA_DELTA = 1
comptime _DELTA_SOBOL = 2


def sens_span(replicates: Int, each: Int) -> Int:
    """The replicates of one part."""
    return max(1, min(replicates, _HELD // max(each, 1)))


def _ordered[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], x: Int, n: Int, d: Int, first: Int, count: Int, draws: Int,
                           key: UInt64) raises -> Int:
    """The places of the points of replicates first .. first + count - 1 in the order of each of the d columns of x."""
    var lines = count * d
    var keys = call.room(lines * n)
    call.run[SC_KEYS](lines * n, 32, call.says([UInt64(n), UInt64(d), UInt64(first), UInt64(draws), key]), x, 0, 0, keys)
    return sens_sorted(call, keys, lines, n)


def sens_sorted[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], keys: Int, lines: Int, n: Int) raises -> Int:
    """The places 0 .. n - 1 of each line of n whole numbers in the order of the numbers, equal ones by their place: int32, two a word."""
    var words = (lines * n + 1) // 2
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
    var call = CellCall[SensCells, DEVICE]()
    var points = call.given(x.x.address, x.count(), x.there)
    var values = call.given(y.x.address, n, y.there)
    var wave = sens_twiddles(call, n)
    var whole = draws.count + 1
    var indices = call.room(whole * d)
    # the answers' arrays before the parts': a part's are let go behind them
    var firsts = made.ask(call, 0, [d])
    var widths = made.ask(call, 1, [d])
    var held = len(call.kept)
    var most = sens_span(whole, 4 * d * n)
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
        first += count
        if first < whole:  # (the call's end lets go of the last part's: no wait for it here)
            call.drop(held)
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
    var call = CellCall[SensCells, DEVICE]()
    var points = call.given(x.x.address, x.count(), x.there)
    var values = call.given(y.x.address, n, y.there)
    var given = call.given(g.x.address, d, g.there)
    var wave = sens_twiddles(call, n)
    var order = _ordered(call, points, n, d, 0, 1, 0, UInt64(0))
    var curves = call.room(d * n)
    call.run[SC_ALONG, 1](d * n, 8, call.says([UInt64(n), UInt64(d), UInt64(0), UInt64(0), UInt64(0)]), values, order, 0, curves)
    var sums = sens_waves(call, curves, d, n, 1, 0, harmonics, 0, UInt64(0), wave, who)
    var shares = call.room(d * wave_lines(0, harmonics))  # the sums over n, once a curve and not at every place of it
    call.run[SC_OVER](d * wave_lines(0, harmonics), 1, call.says([dfrom_int(n)]), sums, 0, 0, shares)
    var pulls = call.room(d * n)
    call.run[SC_WAVE_PULL](d * n, 16 * harmonics, call.says([UInt64(n), UInt64(harmonics)]), curves, shares, given, pulls, wave)
    var back = call.room(d * n)
    call.run[SC_BACK, 1](d * n, 2, call.says([UInt64(n)]), pulls, order, 0, back)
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


def _ends[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], values: Int, n: Int) raises -> Int:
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


struct _DeltaSample(Movable):
    """What analyze.delta and its gradient read of a call: the sample's arrays by their numbers in the call, and its extents."""
    var n: Int
    var d: Int
    var classes: Int
    var draws: Int
    var key: UInt64
    var points: Int
    var values: Int
    var sums: Int
    var ends: Int

    def __init__[DEVICE: Bool](out self, mut call: CellCall[SensCells, DEVICE], x: SensGiven, y: SensGiven, d: Int, draws: SensDraws,
                               who: String) raises:
        self.n = x.x.dims[0]
        self.d = d
        self.classes = _classes_of(self.n)
        self.draws = draws.count
        self.key = draws.key
        self.points = call.given(x.x.address, x.count(), x.there)
        var given = call.given(y.x.address, self.n, y.there)
        # Y less its mean: a density moves with its numbers, and its squares keep their digits
        self.values = call.room(self.n)
        call.run[SC_LESS](self.n, 1, call.says([UInt64(self.n)]), given, sens_mean(call, given, 1, self.n, who), 0, self.values)
        var beside = call.room(2 * self.n)
        call.run[SC_BESIDE](2 * self.n, 1, call.says([UInt64(self.n)]), self.values, 0, 0, beside)
        self.sums = sens_sums(call, beside, 2, self.n, draws.count, draws.key, 0, who)
        self.ends = _ends(call, self.values, self.n)

    def says[DEVICE: Bool](self, mut call: CellCall[SensCells, DEVICE], first: Int) raises -> Int:
        """The points' words of a part's steps."""
        return call.says([UInt64(self.n), UInt64(self.d), UInt64(first), UInt64(self.draws), self.key])


def _with_shares(var words: List[UInt64]) -> List[UInt64]:
    """The words of SC_PULL_BUMP: behind a part's, each grid point's share of the way, which every point's sums over the grid read."""
    for g in range(SENS_GRID):  # small-loop(the grid)
        words.append(ddiv(dfrom_int(g), dfrom_int(SENS_GRID - 1)))
    return words^


struct _DeltaPart(Movable):
    """Some replicates' lines: the places of their points in the order of each variable, Y along them with the grid's ends behind, and the
    classes' sums."""
    var first: Int
    var count: Int
    var lines: Int
    var order: Int
    var along: Int
    var cut: Int

    def __init__[DEVICE: Bool](out self, mut call: CellCall[SensCells, DEVICE], s: _DeltaSample, first: Int, count: Int) raises:
        var n = s.n
        self.first = first
        self.count = count
        self.lines = count * s.d
        self.order = _ordered(call, s.points, n, s.d, first, count, s.draws, s.key)
        self.along = call.room(self.lines * n + 2)
        call.run[SC_ALONG, 0](self.lines * n, 32, s.says(call, first), s.values, self.order, 0, self.along)
        call.run[SC_PUT](2, 1, call.says([UInt64(self.lines * n)]), s.ends, 0, 0, self.along)
        self.cut = call.room(2 * self.lines * s.classes)
        call.run[SC_CLASS](self.lines * s.classes, 4 * (n // s.classes), call.says([UInt64(n), UInt64(s.classes)]), self.along, 0, 0, self.cut)

    def gaps[KIND: Int, DEVICE: Bool](self, mut call: CellCall[SensCells, DEVICE], s: _DeltaSample) raises -> Int:
        """Each class's density less that of all Y at the grid's points (KIND: SC_CLASS_GAP's)."""
        var n = s.n
        var nb = sens_blocks(n)
        var units = self.count * SENS_GRID
        var parts = call.room(units * nb)
        var at = call.says([UInt64(n), UInt64(nb), UInt64(self.first), UInt64(s.draws), s.key])
        call.run[SC_DENSITY](units * nb, 128 * min(n, SENS_BLOCK), at, s.values, s.sums, s.ends, parts)
        var bumps = parts
        if nb > 1:
            bumps = call.room(units)
            call.run[SC_FOLD](units, nb, call.says([UInt64(nb)]), parts, 0, 0, bumps)
        var density = call.room(units)
        call.run[SC_DENSITY_OF](units, 256, call.says([UInt64(n), UInt64(self.first)]), bumps, s.sums, 0, density)
        var made = call.room(self.lines * s.classes * SENS_GRID)
        var by = call.says([UInt64(n), UInt64(s.classes), UInt64(s.d), UInt64(self.lines * n)])
        call.run[SC_CLASS_GAP, KIND](self.lines * s.classes * SENS_GRID, 128 * (n // s.classes), by, self.along, self.cut, density, made)
        return made


def _delta_points(a: FnIntPtr, q: FnIntPtr, d: Int, who: String) raises -> SensGiven:
    """X of analyze.delta and its gradient."""
    var x = sens_points(a, q, SA_X, d, String("X"), who)
    if x.x.dims[0] < 4:
        raise sens_refused(who, "at least 4 points are needed for a density, got " + String(x.x.dims[0]))
    return x^


def analyze_delta[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    var who = String("analyze.delta")
    var problem = SensProblem(a, q, who)
    problem.ungrouped(who)
    var d = problem.d
    var x = _delta_points(a, q, d, who)
    var n = x.x.dims[0]
    var y = sens_values(a, q, n, who)
    var draws = SensDraws(q, f, who)
    var method = q[unsafe_offset=SQ_METHOD]
    var of_delta = method != _DELTA_SOBOL
    var of_first = method != _DELTA_DELTA
    var made = SensAnswer([String("delta"), String("delta_conf"), String("S1"), String("S1_conf")], x.there and y.there)
    var call = CellCall[SensCells, DEVICE]()
    var s = _DeltaSample(call, x, y, d, draws, who)
    var classes = s.classes
    var whole = draws.count + 1
    var deltas = call.room(whole * d)
    var firsts = call.room(whole * d)
    var held = len(call.kept)
    var most = sens_span(whole, d * (3 * n + classes * SENS_GRID) + SENS_GRID * sens_blocks(n))
    var first = 0
    while first < whole:  # driver-loop: over the parts of the bootstrap
        var part = _DeltaPart(call, s, first, min(most, whole - first))
        if of_first:
            var of = call.says([UInt64(n), UInt64(classes), UInt64(d), UInt64(first)])
            call.run[SC_FIRST](part.lines, 8 * classes, of, part.cut, s.sums, 0, firsts)
        if of_delta:
            var gaps = part.gaps[0](call, s)
            var into = call.says([UInt64(classes), UInt64(d), UInt64(first), UInt64(part.lines * n)])
            call.run[SC_DELTA](part.lines, 2 * classes * SENS_GRID, into, gaps, part.along, 0, deltas)
        first += part.count
        if first < whole:  # (as in analyze_rbd_fast)
            call.drop(held)
    if of_delta:
        var dst = made.ask(call, 0, [d])
        call.run[SC_UNBIAS](d, whole, call.says([UInt64(draws.count), UInt64(d)]), deltas, 0, 0, dst)
        made.interval(call, 1, d, deltas, 0, d, draws)
    if of_first:
        made.take(call, 2, d, firsts, draws.count * d)
        made.interval(call, 3, d, firsts, 0, d, draws)
    made.end(call, result)


def delta_backward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """delta_backward(problem, X, Y, grad, num_resamples, seed, method): the gradient in Y of a number whose gradients in delta and in S1 are
    the two rows of grad (sensitivity/cells_pull.mojo THE DERIVATIVE). The replicates are the forward's, drawn again from the seed."""
    var who = String("analyze.delta_backward")
    var problem = SensProblem(a, q, who)
    problem.ungrouped(who)
    var d = problem.d
    var x = _delta_points(a, q, d, who)
    var n = x.x.dims[0]
    var y = sens_values(a, q, n, who)
    var g = SensGiven(a, q, SA_GRAD)
    if g.x.rank() != 2 or g.x.dims[0] != 2 or g.x.dims[1] != d:
        raise sens_refused(who, "grad has two rows, the gradients in delta and in S1, of a number for each of the " + String(d)
            + " variables, got shape " + fn_shape_text(g.x.dims))
    var draws = SensDraws(q, who)
    var method = q[unsafe_offset=SQ_METHOD]
    var of_delta = method != _DELTA_SOBOL
    var made = SensAnswer([String("grad_Y")], x.there and y.there and g.there)
    var call = CellCall[SensCells, DEVICE]()
    var s = _DeltaSample(call, x, y, d, draws, who)
    var given = call.given(g.x.address, 2 * d, g.there)
    var classes = s.classes
    var whole = draws.count + 1
    var own = call.room(n)  # each point's own part, over the parts so far
    var sides = call.room(6)  # what the lower and the upper end take, how many points stand on each, and the two ends
    var held = len(call.kept)
    var most = sens_span(whole, d * (8 * n + 2 * classes * SENS_GRID) + 7 * n)
    # (S1 is of the sample itself, which stands behind the draws)
    var start = 0 if of_delta else draws.count
    var first = start
    while first < whole:  # driver-loop: over the parts of the bootstrap
        var part = _DeltaPart(call, s, first, min(most, whole - first))
        var lines = part.lines
        var count = part.count
        var fresh = UInt64(1 if first == start else 0)
        var cut_words = call.says(_with_shares([UInt64(n), UInt64(classes), UInt64(lines * n)]))
        var pulls = call.room(lines * n)
        var density = 0
        if of_delta:
            var gaps = part.gaps[1](call, s)
            var signs = call.room(lines * classes * SENS_GRID)
            var by = call.says([UInt64(n), UInt64(classes), UInt64(d), UInt64(first), UInt64(draws.count), UInt64(lines * n)])
            call.run[SC_PULL_SIGN](lines * classes * SENS_GRID, 16, by, gaps, part.along, given, signs)
            var shared = call.room(count * SENS_GRID + 2)  # (and the grid's ends)
            call.run[SC_PULL_SHARED](count * SENS_GRID, d * classes, call.says([UInt64(classes), UInt64(d)]), signs, 0, 0, shared)
            call.run[SC_PUT](2, 1, call.says([UInt64(count * SENS_GRID)]), s.ends, 0, 0, shared)
            var bumps = call.room(3 * lines * n)
            call.run[SC_PULL_BUMP, 0](lines * n, 128 * SENS_GRID, cut_words, part.along, part.cut, signs, bumps)
            var words = call.room(PULL_WORDS * lines * classes)
            call.run[SC_PULL_CLASS](lines * classes, 8 * (n // classes), cut_words, bumps, part.cut, 0, words)
            var steps = call.room(lines)
            call.run[SC_PULL_STEP](lines, 2 * classes * SENS_GRID, cut_words, gaps, signs, part.along, steps)
            var all_bumps = call.room(3 * count * n)
            var all_says: List[UInt64] = [UInt64(n), UInt64(d), UInt64(first), UInt64(draws.count), s.key, UInt64(count * SENS_GRID)]
            call.run[SC_PULL_BUMP, 1](count * n, 128 * SENS_GRID, call.says(_with_shares(all_says^)), s.values, s.sums, shared, all_bumps)
            var all_sums = sens_sums(call, all_bumps, 3 * count, n, 0, UInt64(0), 0, who)
            var all_words = call.room(PULL_WORDS * count)
            call.run[SC_PULL_WHOLE](count, 64, call.says([UInt64(n), UInt64(first)]), all_sums, s.sums, 0, all_words)
            call.run[SC_PULL_VALUE, 0](lines * n, 8, cut_words, bumps, words, part.along, pulls)
            density = call.room(count * n)
            call.run[SC_PULL_VALUE, 1](count * n, 32, s.says(call, first), all_bumps, all_words, s.values, density)
            # what the ends take
            var each = lines * classes + count + lines
            var taken = call.room(2 * each)
            call.run[SC_PULL_SIDES](2 * each, 2, call.says([UInt64(lines * classes), UInt64(count), UInt64(lines)]), words, all_words, steps, taken)
            call.run[SC_PULL_ADD](2, 1, call.says([fresh]), sens_sums(call, taken, 2, each, 0, UInt64(0), 0, who), 0, 0, sides)
        else:
            call.run[SC_LESS](lines * n, 1, call.says([UInt64(1)]), part.along, part.along, 0, pulls)  # (each number less itself: 0)
        if method != _DELTA_DELTA and first + count == whole:
            var line = lines - d
            var means = call.room(d * (classes + 2))
            var of = call.says([UInt64(n), UInt64(classes), UInt64(draws.count), UInt64(d), UInt64(line)])
            call.run[SC_PULL_MEANS](d, 16 * classes, of, part.cut, s.sums, given, means)
            call.run[SC_PULL_MEANS_AT](d * n, 8, call.says([UInt64(n), UInt64(classes), UInt64(line)]), part.along, means, 0, pulls)
        # from the orders to the places of each draw, and from those to the points
        var back = call.room(lines * n)
        call.run[SC_BACK, 0](lines * n, 2, call.says([UInt64(n)]), pulls, part.order, 0, back)
        var places = call.room(count * n)
        call.run[SC_PULL_ACROSS](count * n, d, call.says([UInt64(n), UInt64(d), UInt64(1 if of_delta else 0)]), back, density, 0, places)
        var keys = call.room(count * n)
        call.run[SC_PULL_POINTS](count * n, 32, s.says(call, first), 0, 0, 0, keys)
        var by_point = sens_sorted(call, keys, count, n)
        call.run[SC_PULL_GATHER](n, 32 * count, call.says([UInt64(n), UInt64(count), fresh]), places, by_point, keys, own)
        first += count
        if first < whole:  # (as in analyze_rbd_fast)
            call.drop(held)
    var dst = made.ask(call, 0, y.x.dims)
    if of_delta:
        var stand = call.room(2 * n)
        call.run[SC_PULL_TIED](2 * n, 1, call.says([UInt64(n)]), s.values, s.ends, 0, stand)
        call.run[SC_PUT](2, 1, call.says([UInt64(2)]), sens_sums(call, stand, 2, n, 0, UInt64(0), 0, who), 0, 0, sides)
        call.run[SC_PUT](2, 1, call.says([UInt64(4)]), s.ends, 0, 0, sides)
        call.run[SC_PULL_END](n, 4, 0, own, s.values, sides, dst)
    else:
        call.run[SC_TAKE](n, 1, call.says([UInt64(0), UInt64(1)]), own, 0, 0, dst)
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
    var made = SensAnswer([String("minimum"), String("mean"), String("median"), String("maximum"), String("CV"), String("stdev")],
                          x.there and y.there)
    var call = CellCall[SensCells, DEVICE]()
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
    comptime for KIND in range(6):
        var dst = made.ask(call, KIND, [d])
        call.run[SC_SUMMARY, KIND](d, classes * (classes if KIND == 2 else 4), one, largest, 0, 0, dst)
    made.end(call, result)
