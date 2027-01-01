# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""analyze.hdmr, ITS GRADIENT AND ITS EMULATOR (sensitivity/cells_hdmr.mojo and cells_hdmr_points.mojo have the mathematics of each step): the splines once at every point; then, for
each draw of the bootstrap at once, a least squares an order, the terms at the draw's points, and the indices from their sums.

A call holds some draws at a time (sensitivity/analyses_order.mojo `sens_span`); which draws share a part changes no number.

CARE: once per call; the loops here are over the parts of the bootstrap and the three orders. No loop over data here. No state."""
from core.cell_call import CellCall
from core.d64_words import D64, D64_ZERO, dfrom_int, dw
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, fn_shape_text
from core.special_d64 import sd_ndtri
from core.tails_d64 import d_fdtri
from sensitivity.admit import (
    SA_GRAD, SA_X, SA_Y, SENS_MOST, SF_DELTA, SF_LEVEL, SQ_GRADIENT, SQ_LEVELS, SQ_N, SQ_RESAMPLES, SQ_SECOND, SensGiven, SensProblem, sens_key, sens_points,
    sens_refused, sens_seed, sens_values, sens_whole,
)
from sensitivity.analyses import SensAnswer, sens_mean, sens_sums
from sensitivity.analyses_order import sens_sorted, sens_span
from sensitivity.cells import SensCells
from sensitivity.words import (
    HL_OF_DRAW, HL_OF_TERM, SC_ACROSS, SC_CONF, SC_FOLD, SC_HD_BASIS, SC_HD_BASIS_SLOPE, SC_HD_EMULATE, SC_HD_EMULATE_SLOPE, SC_HD_ENDS,
    SC_HD_EM_JOIN, SC_HD_EM_POINTS, SC_HD_EM_PULL, SC_HD_ENDS_GIVE, SC_HD_FACTOR, SC_HD_GRAM, SC_HD_INDEX, SC_HD_KEYS, SC_HD_LEFT, SC_HD_LINES, SC_HD_MEAN, SC_HD_MOVE, SC_HD_PULL,
    SC_HD_PULL_SHARED, SC_HD_PUT, SC_HD_RANGE, SC_HD_RANGE_JOIN, SC_HD_REST, SC_HD_SIDE, SC_HD_SLOPE, SC_HD_SOLVE,
    SC_HD_TERM, SC_HD_TEST, SC_HD_VALUES, SC_HD_WEIGHT, SC_LESS, SC_OVER, SC_PLACES, SC_PULL_ADD, SC_PUT, SC_TAKE, SENS_BLOCK, sens_blocks,
)

comptime _ORDERS = 3


struct _Plan(Movable):
    """A call's settings and the extents of each order's least squares."""
    var n: Int
    var d: Int
    var orders: Int
    var intervals: Int
    var draws: Int
    var rows: Int
    var penalty: D64
    var key: UInt64
    #: by order: the size of a system, the systems of a draw, the terms, where the first of them stands (and after the last order all of them)
    var sizes: List[Int]
    var systems: List[Int]
    var terms: List[Int]
    var firsts: List[Int]

    def __init__(out self, q: FnIntPtr, f: FnF64Ptr, d: Int, n: Int, who: String) raises:
        self.n = n
        self.d = d
        var asked = sens_whole(q, SQ_SECOND, 1, String("maxorder"), who)
        if asked > _ORDERS:
            raise sens_refused(who, "maxorder is 1, 2 or 3, got " + String(asked))
        self.orders = min(asked, d)
        self.intervals = sens_whole(q, SQ_LEVELS, 1, String("m"), who)
        self.draws = sens_whole(q, SQ_RESAMPLES, 1, String("K"), who)
        self.rows = q[unsafe_offset=SQ_N]
        if self.rows == 0:
            self.rows = n if self.draws == 1 else n // 2
        if self.rows > n or self.rows < 2 or (self.draws == 1 and self.rows != n):
            raise sens_refused(who, "a draw of the bootstrap holds R of the " + String(n) + " points, from 2 to all of them, and the one of K=1 all; got "
                + String(self.rows))
        var penalty = f[unsafe_offset=SF_DELTA]
        if not (penalty > 0.0):
            raise sens_refused(who, "lambdax must be above 0, got " + String(penalty) + ": the splines of a variable add up to a constant, so without a "
                + "penalty the functions of two variables are not told apart")
        self.penalty = dw(penalty)
        self.key = sens_key(sens_seed(q, who), 0)
        var own = self.intervals + 3
        self.sizes = [d * own, own * own, own * own * own]
        self.systems = [1, d * (d - 1) // 2, d * (d - 1) * (d - 2) // 6]
        self.terms = [d, d * (d - 1) // 2, d * (d - 1) * (d - 2) // 6]
        self.firsts = [0]
        for order in range(_ORDERS):  # small-loop(the orders)
            if order >= self.orders:
                self.terms[order] = 0
            self.firsts.append(self.firsts[order] + self.terms[order])
            if order < self.orders and self.systems[order] * sens_blocks(self.rows) > SENS_MOST // (self.sizes[order] * self.sizes[order]):
                raise sens_refused(who, "the functions of " + String(order + 1) + " of " + String(d) + " variables have too many coefficients for one "
                    + "call: ask a smaller maxorder or m")

    def whole(self) -> Int:
        """The terms in all."""
        return self.firsts[_ORDERS]

    def emulator(self) -> Int:
        """The numbers of the emulator: Y's mean, each variable's range, the coefficients (sensitivity/cells_hdmr_points.mojo)."""
        var many = 1 + 2 * self.d
        for order in range(self.orders):  # small-loop(the orders)
            many += self.systems[order] * self.sizes[order]
        return many

    def held(self) -> Int:
        """The numbers one draw holds, about."""
        var many = (2 * HL_OF_TERM * self.whole() + 16) * self.rows + 2 * self.n
        for order in range(self.orders):  # small-loop(the orders)
            many += 2 * self.systems[order] * self.sizes[order] * self.sizes[order] * sens_blocks(self.rows)
        return many

    def words(self, order: Int, own: Bool, first: Int, terms: Int) -> List[UInt64]:
        """THE FIT'S WORDS of an order (sensitivity/words.mojo HW_*)."""
        return [UInt64(self.n), UInt64(self.d), UInt64(self.intervals + 3), UInt64(self.rows), UInt64(self.sizes[order]),
                UInt64(self.systems[order]), UInt64(sens_blocks(self.rows)), UInt64(1 if own else 0), UInt64(first), UInt64(terms)]

    def ends(self) -> List[UInt64]:
        """The words of the steps that name a term's variables."""
        return [UInt64(self.rows), UInt64(self.whole()), UInt64(self.d), UInt64(self.firsts[1]), UInt64(self.firsts[2])]


def _ranges[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], plan: _Plan, points: Int) raises -> Int:
    """The least and the largest number of every variable."""
    var nb = sens_blocks(plan.n)
    var parts = call.room(2 * plan.d * nb)
    call.run[SC_HD_RANGE](plan.d * nb, min(plan.n, SENS_BLOCK), call.says([UInt64(plan.n), UInt64(plan.d), UInt64(nb)]), points, 0, 0, parts)
    var ranges = call.room(2 * plan.d)
    call.run[SC_HD_RANGE_JOIN](plan.d, nb, call.says([UInt64(nb)]), parts, 0, 0, ranges)
    return ranges


def _splines[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], n: Int, d: Int, intervals: Int, points: Int, ranges: Int, slopes: Bool) raises -> Int:
    """The B-splines of every variable at each of n points; `slopes`: behind them, their slopes."""
    var units = n * d * (intervals + 3)
    var made = call.room(2 * units if slopes else units)
    call.run[SC_HD_BASIS](units, 16, call.says([UInt64(d), UInt64(intervals)]), points, ranges, 0, made)
    if slopes:
        call.run[SC_HD_BASIS_SLOPE](units, 16, call.says([UInt64(d), UInt64(intervals), UInt64(units)]), points, ranges, 0, made)
    return made


def _folded[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], parts: Int, many: Int, nb: Int) raises -> Int:
    """The sums of `many` runs of nb blocks."""
    if nb == 1:
        return parts
    var sums = call.room(many)
    call.run[SC_FOLD](many, nb, call.says([UInt64(nb)]), parts, 0, 0, sums)
    return sums


struct _Fit(Movable):
    """The fits of some draws: arrays of the call."""
    var count: Int
    var splines: Int
    #: the points of each draw's rows, among the places of all of them
    var order: Int
    var factors: List[Int]
    #: by order: the coefficients of its systems, and what the orders before it left of Y
    var solved: List[Int]
    var lefts: List[Int]
    #: the mean of each draw's Y; the terms at the rows, the lines that are summed and their sums
    var means: Int
    var terms: Int
    var lines: Int
    var sums: Int

    def __init__[DEVICE: Bool](out self, mut call: CellCall[SensCells, DEVICE], plan: _Plan, splines: Int, values: Int, first: Int, count: Int,
                               who: String) raises:
        var n = plan.n
        var rows = plan.rows
        var whole = plan.whole()
        self.count = count
        self.splines = splines
        self.factors = List[Int]()
        self.solved = List[Int]()
        self.lefts = List[Int]()
        if plan.draws == 1:
            self.order = call.room((n + 1) // 2)
            call.run[SC_PLACES](n, 1, call.says([UInt64(n)]), 0, 0, 0, self.order)
        else:
            var keys = call.room(count * n)
            call.run[SC_HD_KEYS](count * n, 32, call.says([UInt64(n), UInt64(first), plan.key]), 0, 0, 0, keys)
            self.order = sens_sorted(call, keys, count, n)
        var taken = call.room(count * rows)
        call.run[SC_HD_VALUES](count * rows, 1, call.says([UInt64(n), UInt64(rows)]), values, self.order, 0, taken)
        self.means = sens_mean(call, taken, count, rows, who)
        var y = call.room(count * rows)
        call.run[SC_LESS](count * rows, 1, call.says([UInt64(rows)]), taken, self.means, 0, y)
        var terms = call.room(count * whole * rows)
        self.terms = terms
        var left = y  # what the orders so far leave of Y
        comptime for KIND in range(1, _ORDERS + 1):
            if KIND <= plan.orders:
                var size = plan.sizes[KIND - 1]
                var systems = count * plan.systems[KIND - 1]
                var nb = sens_blocks(rows)
                var parts = call.room(systems * size * size * nb)
                call.run[SC_HD_GRAM, KIND](systems * size * size * nb, 8 * KIND * min(rows, SENS_BLOCK), call.says(plan.words(KIND - 1, False, 0, 0)),
                                           splines, self.order, 0, parts)
                var factor = _folded(call, parts, systems * size * size, nb)
                call.run[SC_HD_FACTOR](systems, size * size * size, call.says([UInt64(size), plan.penalty]), 0, 0, 0, factor)
                self.factors.append(factor)
                self.lefts.append(left)
                var solved = _projected[KIND](call, plan, count, splines, self.order, factor, left, False, terms, plan.firsts[KIND - 1], whole)
                self.solved.append(solved)
                if KIND < plan.orders:
                    var rest = call.room(count * rows)
                    var of = call.says([UInt64(rows), UInt64(plan.terms[KIND - 1]), UInt64(plan.firsts[KIND - 1]), UInt64(whole)])
                    call.run[SC_HD_REST, 0](count * rows, plan.terms[KIND - 1], of, terms, left, 0, rest)
                    left = rest
        var together = call.room(count * rows)
        call.run[SC_HD_REST, 2](count * rows, whole, call.says([UInt64(rows), UInt64(whole), UInt64(0), UInt64(whole)]), terms, 0, 0, together)
        var each = HL_OF_TERM * whole + HL_OF_DRAW
        self.lines = call.room(count * each * rows)
        call.run[SC_HD_LINES](count * each * rows, 2, call.says([UInt64(rows), UInt64(whole)]), terms, y, together, self.lines)
        self.sums = sens_sums(call, self.lines, count * each, rows, 0, UInt64(0), 0, who)


def _projected[KIND: Int, DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], plan: _Plan, count: Int, splines: Int, order: Int, factor: Int,
                                        v: Int, own: Bool, dst: Int, first: Int, among: Int) raises -> Int:
    """The functions of an order of v, a line a draw, in their places among a draw's `among` terms of dst; `own`: each term has its own line of v,
    at the same places there. Answers their coefficients."""
    var rows = plan.rows
    var size = plan.sizes[KIND - 1]
    var systems = count * plan.systems[KIND - 1]
    var nb = sens_blocks(rows)
    var words = call.says(plan.words(KIND - 1, own, first, among))
    var parts = call.room(systems * size * nb)
    call.run[SC_HD_SIDE, KIND](systems * size * nb, 8 * KIND * min(rows, SENS_BLOCK), words, splines, order, v, parts)
    var solved = _folded(call, parts, systems * size, nb)
    call.run[SC_HD_SOLVE](systems, 4 * size * size, call.says([UInt64(size)]), factor, 0, 0, solved)
    var lines = count * plan.terms[KIND - 1] * rows
    call.run[SC_HD_TERM, KIND](lines, 4 * KIND * size, words, splines, order, solved, dst)
    return solved


def _slopes[KIND: Int, DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], plan: _Plan, fit: _Fit, bars: Int, pulled: Int, turned: Int,
                                     fresh: Bool, dst: Int) raises:
    """What an order's splines give the points of each draw (sensitivity/cells_hdmr_points.mojo THE GRADIENT IN X), added into dst: `bars` the
    gradients in its terms, `pulled` and `turned` their fits by the order's factors and the coefficients of those."""
    var rows = plan.rows
    var terms = plan.terms[KIND - 1]
    var count = fit.count
    var lines = call.room(2 * count * terms * rows)
    var cost = terms if KIND == 1 else 2
    for half in range(2):  # small-loop(the gradients less their fit, what is left of Y less its fit)
        var says = call.says([UInt64(rows), UInt64(terms), UInt64(plan.whole()), UInt64(plan.firsts[KIND - 1]), UInt64(half)])
        call.run[SC_HD_LEFT, KIND](count * terms * rows, cost, says, bars if half == 0 else fit.lefts[KIND - 1],
                                   pulled if half == 0 else fit.terms, 0, lines)
    var many = count * plan.systems[KIND - 1] * plan.sizes[KIND - 1]
    var both = call.room(2 * many)
    call.run[SC_PUT](many, 1, call.says([UInt64(0)]), fit.solved[KIND - 1], 0, 0, both)
    call.run[SC_PUT](many, 1, call.says([UInt64(many)]), turned, 0, 0, both)
    var words = plan.words(KIND - 1, False, 0, 0)
    words.append(UInt64(1 if fresh else 0))
    words.append(UInt64(many))
    call.run[SC_HD_SLOPE, KIND](count * plan.n * plan.d, 8 * KIND * plan.systems[KIND - 1] * plan.sizes[KIND - 1], call.says(words^), fit.splines,
                                fit.order, lines, dst, both)


def _points_given[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], plan: _Plan, own: Int, points: Int, ranges: Int, dst: Int) raises:
    """The gradient in X, from what its splines gave each point: with the shares of the ends of the ranges, over their widths."""
    var nb = sens_blocks(plan.n)
    var parts = call.room(4 * plan.d * nb)
    call.run[SC_HD_ENDS](4 * plan.d * nb, 4 * min(plan.n, SENS_BLOCK), call.says([UInt64(plan.n), UInt64(plan.d), UInt64(nb)]), own, points, ranges,
                         parts)
    var sums = _folded(call, parts, 4 * plan.d, nb)
    call.run[SC_HD_ENDS_GIVE](plan.n * plan.d, 4, call.says([UInt64(plan.d)]), own, points, sums, dst, ranges)


def _across[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], values: Int, count: Int, many: Int, fresh: Bool, total: Int) raises:
    """`many` numbers of each of `count` draws, added over the draws into total."""
    var part = call.room(many)
    call.run[SC_HD_MEAN, 1](many, count, call.says([UInt64(count), UInt64(many)]), values, 0, 0, part)
    call.run[SC_PULL_ADD](many, 1, call.says([UInt64(1 if fresh else 0)]), part, 0, 0, total)


def _over_draws[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], total: Int, many: Int, draws: Int, dst: Int, place: Int) raises:
    """The means of sums over the draws, from `place` of dst on."""
    var means = call.room(many)
    call.run[SC_OVER](many, 1, call.says([dfrom_int(draws)]), total, 0, 0, means)
    call.run[SC_PUT](many, 1, call.says([UInt64(place)]), means, 0, 0, dst)


def analyze_hdmr[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    var who = String("analyze.hdmr")
    var problem = SensProblem(a, q, who)
    problem.ungrouped(who)
    var d = problem.d
    var x = sens_points(a, q, SA_X, d, String("X"), who)
    var n = x.x.dims[0]
    var y = sens_values(a, q, n, who)
    var plan = _Plan(q, f, d, n, who)
    var level = f[unsafe_offset=SF_LEVEL]
    if not (level > 0.0 and level < 1.0):
        raise sens_refused(who, "alpha must be between 0 and 1, got " + String(level))
    var whole = plan.whole()
    # the least F of a term that counts, an order (sensitivity/cells_hdmr.mojo `_test`)
    var test: List[UInt64] = [UInt64(plan.rows), UInt64(whole), UInt64(plan.firsts[1]), UInt64(plan.firsts[2])]
    for order in range(_ORDERS):  # small-loop(the orders)
        # (a function of one variable has the splines of its own)
        var size = plan.intervals + 3 if order == 0 else plan.sizes[order]
        test.append(UInt64(size))
        if order >= plan.orders:
            test.append(D64_ZERO)
            continue
        if plan.rows <= size:
            raise sens_refused(who, "a function of " + String(order + 1) + " variables has " + String(size) + " coefficients, and a draw holds "
                + String(plan.rows) + " points: give more points, or a smaller maxorder or m")
        test.append(d_fdtri(dfrom_int(size), dfrom_int(plan.rows - size), dw(level)))
    var names: List[String] = [String("Sa"), String("Sa_conf"), String("Sb"), String("Sb_conf"), String("S"), String("S_conf"), String("ST"),
                               String("ST_conf"), String("select"), String("Sa_sum"), String("Sa_sum_conf"), String("Sb_sum"),
                               String("Sb_sum_conf"), String("S_sum"), String("S_sum_conf"), String("Em")]
    var made = SensAnswer(names^, x.there and y.there)
    var call = CellCall[SensCells, DEVICE]()
    var points = call.given(x.x.address, x.count(), x.there)
    var values = call.given(y.x.address, n, y.there)
    var ranges = _ranges(call, plan, points)
    var splines = _splines(call, n, d, plan.intervals, points, ranges, False)
    var each = 3 * whole + d + 3  # (Sa, Sb and S of the terms, ST of the variables, the three sums)
    var numbers = call.room(plan.draws * each)
    var flags = call.room(plan.draws * whole)
    # the draws' sums of what the emulator holds the means of: Y's mean, and each order's coefficients
    var middle = call.room(1)
    var totals = List[Int]()
    for order in range(plan.orders):  # small-loop(the orders)
        totals.append(call.room(plan.systems[order] * plan.sizes[order]))
    var held = len(call.kept)
    var most = sens_span(plan.draws, plan.held())
    var first = 0
    while first < plan.draws:  # driver-loop: over the parts of the bootstrap
        var count = min(most, plan.draws - first)
        var fit = _Fit(call, plan, splines, values, first, count, who)
        var own = call.room(count * each)
        call.run[SC_HD_INDEX](count * each, 32 * whole, call.says(plan.ends()), fit.sums, 0, 0, own)
        call.run[SC_PUT](count * each, 1, call.says([UInt64(first * each)]), own, 0, 0, numbers)
        var told = call.room(count * whole)
        call.run[SC_HD_TEST](count * whole, 16, call.says(test.copy()), fit.sums, 0, 0, told)
        call.run[SC_PUT](count * whole, 1, call.says([UInt64(first * whole)]), told, 0, 0, flags)
        _across(call, fit.means, count, 1, first == 0, middle)
        for order in range(plan.orders):  # small-loop(the orders)
            _across(call, fit.solved[order], count, plan.systems[order] * plan.sizes[order], first == 0, totals[order])
        first += count
        if first < plan.draws:  # (the call's end lets go of the last part's: no wait for it here)
            call.drop(held)
    var means = call.room(each)
    call.run[SC_HD_MEAN, 0](each, plan.draws, call.says([UInt64(plan.draws), UInt64(each)]), numbers, 0, 0, means)
    var widths = call.room(each)
    var spread = call.says([UInt64(plan.draws), UInt64(0), UInt64(1), UInt64(each), sd_ndtri(dw(0.5 + level / 2.0))])
    call.run[SC_CONF](each, 8 * plan.draws, spread, numbers, 0, 0, widths)
    for which in range(3):  # small-loop(Sa, Sb and S)
        made.take(call, 2 * which, whole, means, which * whole)
        made.take(call, 2 * which + 1, whole, widths, which * whole)
        made.take(call, 9 + 2 * which, 1, means, 3 * whole + d + which)
        made.take(call, 10 + 2 * which, 1, widths, 3 * whole + d + which)
    made.take(call, 6, d, means, 3 * whole)
    made.take(call, 7, d, widths, 3 * whole)
    var select = made.ask(call, 8, [whole], True)
    call.run[SC_HD_MEAN, 2](whole, plan.draws, call.says([UInt64(plan.draws), UInt64(whole)]), flags, 0, 0, select)
    var emulator = made.ask(call, 15, [plan.emulator()])
    call.run[SC_PUT](2 * d, 1, call.says([UInt64(1)]), ranges, 0, 0, emulator)
    _over_draws(call, middle, 1, plan.draws, emulator, 0)
    var place = 1 + 2 * d
    for order in range(plan.orders):  # small-loop(the orders)
        var many = plan.systems[order] * plan.sizes[order]
        _over_draws(call, totals[order], many, plan.draws, emulator, place)
        place += many
    made.end(call, result)


struct _Emulator(Movable):
    """An emulator and the points it is asked at, as they were given."""
    var em: SensGiven
    var x: SensGiven
    var n: Int
    var d: Int
    var orders: Int
    var intervals: Int
    var many: Int

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, who: String) raises:
        self.em = SensGiven(a, q, SA_Y)
        self.x = SensGiven(a, q, SA_X)
        if self.x.x.rank() != 2 or self.x.x.dims[0] < 1 or self.x.x.dims[1] < 1:
            raise sens_refused(who, "X has a row for each point and a column for each variable, got shape " + fn_shape_text(self.x.x.dims))
        self.n = self.x.x.dims[0]
        self.d = self.x.x.dims[1]
        var d = self.d
        var asked = sens_whole(q, SQ_SECOND, 1, String("maxorder"), who)
        if asked > _ORDERS:
            raise sens_refused(who, "maxorder is 1, 2 or 3, got " + String(asked))
        self.orders = min(asked, d)
        self.intervals = sens_whole(q, SQ_LEVELS, 1, String("m"), who)
        var own = self.intervals + 3
        self.many = 1 + 2 * d + d * own
        if self.orders > 1:
            self.many += d * (d - 1) // 2 * own * own
        if self.orders > 2:
            self.many += d * (d - 1) * (d - 2) // 6 * own * own * own
        if self.em.x.rank() != 1 or self.em.count() != self.many:
            raise sens_refused(who, "Em of " + String(d) + " variables with maxorder=" + String(asked) + " and m=" + String(self.intervals) + " holds "
                + String(self.many) + " numbers, got shape " + fn_shape_text(self.em.x.dims) + ": give Em, maxorder and m as analyze.hdmr had them")


def hdmr_emulate_backward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """hdmr_emulate_backward(Em, X, grad, maxorder, m): the gradients in Em and in X of a number whose gradient in hdmr_emulate's Y is grad."""
    var who = String("analyze.hdmr_emulate_backward")
    var e = _Emulator(a, q, who)
    var n = e.n
    var d = e.d
    var g = SensGiven(a, q, SA_GRAD)
    if g.x.rank() != 1 or g.count() != n:
        raise sens_refused(who, "grad has a number for each of the " + String(n) + " points, got shape " + fn_shape_text(g.x.dims))
    var names: List[String] = [String("grad_Em"), String("grad_X")]
    var made = SensAnswer(names^, e.x.there and e.em.there and g.there)
    var call = CellCall[SensCells, DEVICE]()
    var points = call.given(e.x.x.address, n * d, e.x.there)
    var emulator = call.given(e.em.x.address, e.many, e.em.there)
    var given = call.given(g.x.address, n, g.there)
    var ranges = call.room(2 * d)
    call.run[SC_TAKE](2 * d, 1, call.says([UInt64(1), UInt64(1)]), emulator, 0, 0, ranges)
    var splines = _splines(call, n, d, e.intervals, points, ranges, True)
    var nb = sens_blocks(n)
    var says = call.says([UInt64(d), UInt64(e.intervals + 3), UInt64(e.orders), UInt64(n), UInt64(nb)])
    var slopes = call.room(n * d)
    call.run[SC_HD_EMULATE_SLOPE](n * d, 4 * e.many, says, splines, emulator, 0, slopes)
    var in_em = made.ask(call, 0, [e.many])
    var in_points = made.ask(call, 1, [n, d])
    call.run[SC_HD_EM_POINTS](n * d, 1, call.says([UInt64(d)]), slopes, given, 0, in_points)
    var numbers = e.many - 2 * d  # the mean and the coefficients
    var parts = call.room(numbers * nb)
    call.run[SC_HD_EM_PULL](numbers * nb, 4 * min(n, SENS_BLOCK), says, splines, given, 0, parts)
    var sums = _folded(call, parts, numbers, nb)
    # (the first two of the four sums of `_ends`: the shares of the least numbers and of the largest)
    var ends = call.room(2 * d * nb)
    call.run[SC_HD_ENDS](2 * d * nb, 4 * min(n, SENS_BLOCK), call.says([UInt64(n), UInt64(d), UInt64(nb)]), in_points, points, ranges, ends)
    var of_ends = _folded(call, ends, 2 * d, nb)
    call.run[SC_HD_EM_JOIN](e.many, 1, call.says([UInt64(d)]), sums, of_ends, 0, in_em)
    made.end(call, result)


def hdmr_emulate[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """hdmr_emulate(Em, X, maxorder, m, gradient): the expansion analyze.hdmr fitted, at the points X; `gradient`: its slopes there too."""
    var e = _Emulator(a, q, String("analyze.hdmr_emulate"))
    var n = e.n
    var d = e.d
    var sloped = q[unsafe_offset=SQ_GRADIENT] != 0
    var names: List[String] = [String("Y")]
    if sloped:
        names.append(String("dYdX"))
    var made = SensAnswer(names^, e.x.there and e.em.there)
    var call = CellCall[SensCells, DEVICE]()
    var points = call.given(e.x.x.address, n * d, e.x.there)
    var emulator = call.given(e.em.x.address, e.many, e.em.there)
    var ranges = call.room(2 * d)
    call.run[SC_TAKE](2 * d, 1, call.says([UInt64(1), UInt64(1)]), emulator, 0, 0, ranges)
    var splines = _splines(call, n, d, e.intervals, points, ranges, sloped)
    var says = call.says([UInt64(d), UInt64(e.intervals + 3), UInt64(e.orders), UInt64(n)])
    var dst = made.ask(call, 0, [n])
    call.run[SC_HD_EMULATE](n, 4 * e.many, says, splines, emulator, 0, dst)
    if sloped:
        var slopes = made.ask(call, 1, [n, d])
        call.run[SC_HD_EMULATE_SLOPE](n * d, 4 * e.many, says, splines, emulator, 0, slopes)
    made.end(call, result)


def hdmr_backward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """hdmr_backward(problem, X, Y, grad, maxorder, m, K, R, lambdax, seed, points): the gradient in Y of a number whose gradients in Sa, Sb, S
    and ST are the four rows of grad; `points`: that in X too. The draws are the forward's, drawn again from the seed, and so are the fits."""
    var who = String("analyze.hdmr_backward")
    var problem = SensProblem(a, q, who)
    problem.ungrouped(who)
    var d = problem.d
    var x = sens_points(a, q, SA_X, d, String("X"), who)
    var n = x.x.dims[0]
    var y = sens_values(a, q, n, who)
    var plan = _Plan(q, f, d, n, who)
    var rows = plan.rows
    var whole = plan.whole()
    var g = SensGiven(a, q, SA_GRAD)
    if g.x.rank() != 2 or g.x.dims[0] != 4 or g.x.dims[1] != whole:
        raise sens_refused(who, "grad has four rows, the gradients in Sa, Sb, S and ST, of a number for each of the " + String(whole)
            + " terms (ST has " + String(d) + ", and zeros behind them), got shape " + fn_shape_text(g.x.dims))
    var in_points = q[unsafe_offset=SQ_GRADIENT] != 0
    var names: List[String] = [String("grad_Y")]
    if in_points:
        names.append(String("grad_X"))
    var made = SensAnswer(names^, x.there and y.there and g.there)
    var call = CellCall[SensCells, DEVICE]()
    var points = call.given(x.x.address, x.count(), x.there)
    var values = call.given(y.x.address, n, y.there)
    var given = call.given(g.x.address, 4 * whole, g.there)
    var ranges = _ranges(call, plan, points)
    var splines = _splines(call, n, d, plan.intervals, points, ranges, in_points)
    var total = call.room(n)
    var moved = call.room(n * d if in_points else 1)  # what the splines give each number of X, over the draws
    var held = len(call.kept)
    var most = sens_span(plan.draws, 2 * plan.held() + (2 * whole * rows + 2 * n * d if in_points else 0))
    var first = 0
    while first < plan.draws:  # driver-loop: over the parts of the bootstrap
        var count = min(most, plan.draws - first)
        var fit = _Fit(call, plan, splines, values, first, count, who)
        var weights = call.room(count * (3 * whole + 1))
        var named = plan.ends()
        named.append(UInt64(plan.draws))
        call.run[SC_HD_WEIGHT](count * (3 * whole + 1), 32, call.says(named^), fit.sums, given, 0, weights)
        var of = call.says([UInt64(rows), UInt64(whole)])
        var every = count * (HL_OF_TERM * whole + HL_OF_DRAW)
        var means = call.room(every)  # of the lines, once and not at every row
        call.run[SC_OVER](every, 1, call.says([dfrom_int(rows)]), fit.sums, 0, 0, means)
        var bars = call.room(count * whole * rows)  # the gradients in the terms at the rows
        call.run[SC_HD_PULL](count * whole * rows, 16, of, fit.lines, means, weights, bars)
        var shared = call.room(count * rows)
        call.run[SC_HD_PULL_SHARED, 0](count * rows, 4 * whole, of, fit.lines, means, weights, shared)
        var all_terms = call.says([UInt64(rows), UInt64(whole), UInt64(0), UInt64(whole)])
        call.run[SC_HD_MOVE, 0](count * whole * rows, 1, all_terms, 0, shared, 0, bars)
        var by_draw = call.room(count * n * d if in_points else 1)
        var bar = -1  # the gradient in what stands before the order looked at
        comptime for back in range(_ORDERS):
            comptime KIND = _ORDERS - back
            if KIND <= plan.orders:
                var terms = plan.terms[KIND - 1]
                var place = plan.firsts[KIND - 1]
                if bar >= 0:  # (the orders after it take what it leaves)
                    call.run[SC_HD_MOVE, 1](count * terms * rows, 1, call.says([UInt64(rows), UInt64(terms), UInt64(place), UInt64(whole)]), 0, bar, 0,
                                            bars)
                var pulled = call.room(count * whole * rows)
                var turned = _projected[KIND](call, plan, count, splines, fit.order, fit.factors[KIND - 1], bars, True, pulled, place, whole)
                if in_points:
                    _slopes[KIND](call, plan, fit, bars, pulled, turned, KIND == plan.orders, by_draw)
                var before = call.room(count * rows)
                var sum_of = call.says([UInt64(rows), UInt64(terms), UInt64(place), UInt64(whole)])
                if bar >= 0:
                    call.run[SC_HD_REST, 1](count * rows, terms, sum_of, pulled, bar, 0, before)
                else:
                    call.run[SC_HD_REST, 2](count * rows, terms, sum_of, pulled, 0, 0, before)
                bar = before
        var direct = call.room(count * rows)
        call.run[SC_HD_PULL_SHARED, 1](count * rows, 4 * whole, of, fit.lines, means, weights, direct)
        call.run[SC_HD_MOVE, 0](count * rows, 1, call.says([UInt64(rows), UInt64(1), UInt64(0), UInt64(1)]), 0, direct, 0, bar)
        # Y stands there less the draw's mean
        var centred = call.room(count * rows)
        call.run[SC_LESS](count * rows, 1, call.says([UInt64(rows)]), bar, sens_mean(call, bar, count, rows, who), 0, centred)
        var placed = call.room(count * n)
        call.run[SC_HD_PUT](count * n, 1, call.says([UInt64(n), UInt64(rows)]), centred, fit.order, 0, placed)
        var part = call.room(n)
        call.run[SC_ACROSS](n, count, call.says([UInt64(n), UInt64(count)]), placed, 0, 0, part)
        call.run[SC_PULL_ADD](n, 1, call.says([UInt64(1 if first == 0 else 0)]), part, 0, 0, total)
        if in_points:
            _across(call, by_draw, count, n * d, first == 0, moved)
        first += count
        if first < plan.draws:  # (as in analyze_hdmr)
            call.drop(held)
    var dst = made.ask(call, 0, y.x.dims)
    call.run[SC_TAKE](n, 1, call.says([UInt64(0), UInt64(1)]), total, 0, 0, dst)
    if in_points:
        var given_points = made.ask(call, 1, x.x.dims)
        _points_given(call, plan, moved, points, ranges, given_points)
    made.end(call, result)
