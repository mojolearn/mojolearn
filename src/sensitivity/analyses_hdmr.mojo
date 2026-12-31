# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""analyze.hdmr AND ITS GRADIENT (sensitivity/cells_hdmr.mojo has the mathematics of each step): the splines once at every point; then, for
each draw of the bootstrap at once, a least squares an order, the terms at the draw's points, and the indices from their sums.

A call holds some draws at a time (sensitivity/analyses_order.mojo `sens_span`); which draws share a part changes no number.

CARE: once per call; the loops here are over the parts of the bootstrap and the three orders. No loop over data here. No state."""
from core.cell_call import CellCall
from core.d64_words import D64, D64_ZERO, dfrom_int, dw
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, fn_shape_text
from core.special_d64 import sd_ndtri
from core.tails_d64 import d_fdtri
from sensitivity.admit import (
    SA_GRAD, SA_X, SENS_MOST, SF_DELTA, SF_LEVEL, SQ_LEVELS, SQ_N, SQ_RESAMPLES, SQ_SECOND, SensGiven, SensProblem, sens_key, sens_points,
    sens_refused, sens_seed, sens_values, sens_whole,
)
from sensitivity.analyses import SensAnswer, sens_mean, sens_sums
from sensitivity.analyses_order import sens_sorted, sens_span
from sensitivity.cells import SensCells
from sensitivity.words import (
    HL_OF_DRAW, HL_OF_TERM, SC_ACROSS, SC_CONF, SC_FOLD, SC_HD_BASIS, SC_HD_FACTOR, SC_HD_GRAM, SC_HD_INDEX, SC_HD_KEYS, SC_HD_LINES,
    SC_HD_MEAN, SC_HD_MOVE, SC_HD_PULL, SC_HD_PULL_SHARED, SC_HD_PUT, SC_HD_RANGE, SC_HD_RANGE_JOIN, SC_HD_REST, SC_HD_SIDE, SC_HD_SOLVE,
    SC_HD_TERM, SC_HD_TEST, SC_HD_VALUES, SC_HD_WEIGHT, SC_LESS, SC_PLACES, SC_PULL_ADD, SC_PUT, SC_TAKE, SENS_BLOCK, sens_blocks,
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


def _splines[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], plan: _Plan, points: Int) raises -> Int:
    """The B-splines of every variable at every point."""
    var nb = sens_blocks(plan.n)
    var parts = call.room(2 * plan.d * nb)
    call.run[SC_HD_RANGE](plan.d * nb, min(plan.n, SENS_BLOCK), call.says([UInt64(plan.n), UInt64(plan.d), UInt64(nb)]), points, 0, 0, parts)
    var ranges = call.room(2 * plan.d)
    call.run[SC_HD_RANGE_JOIN](plan.d, nb, call.says([UInt64(nb)]), parts, 0, 0, ranges)
    var units = plan.n * plan.d * (plan.intervals + 3)
    var made = call.room(units)
    call.run[SC_HD_BASIS](units, 16, call.says([UInt64(plan.d), UInt64(plan.intervals)]), points, ranges, 0, made)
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
    #: the terms at the rows, the lines that are summed and their sums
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
        if plan.draws == 1:
            self.order = call.room((n + 1) // 2)
            call.run[SC_PLACES](n, 1, call.says([UInt64(n)]), 0, 0, 0, self.order)
        else:
            var keys = call.room(count * n)
            call.run[SC_HD_KEYS](count * n, 32, call.says([UInt64(n), UInt64(first), plan.key]), 0, 0, 0, keys)
            self.order = sens_sorted(call, keys, count, n)
        var taken = call.room(count * rows)
        call.run[SC_HD_VALUES](count * rows, 1, call.says([UInt64(n), UInt64(rows)]), values, self.order, 0, taken)
        var y = call.room(count * rows)
        call.run[SC_LESS](count * rows, 1, call.says([UInt64(rows)]), taken, sens_mean(call, taken, count, rows, who), 0, y)
        var terms = call.room(count * whole * rows)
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
                _projected[KIND](call, plan, count, splines, self.order, factor, left, False, terms, plan.firsts[KIND - 1], whole)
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
                                        v: Int, own: Bool, dst: Int, first: Int, among: Int) raises:
    """The functions of an order of v, a line a draw, in their places among a draw's `among` terms of dst; `own`: each term has its own line of v,
    at the same places there."""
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
                               String("Sb_sum_conf"), String("S_sum"), String("S_sum_conf")]
    var made = SensAnswer(names^, x.there and y.there)
    var call = CellCall[SensCells, DEVICE]()
    var points = call.given(x.x.address, x.count(), x.there)
    var values = call.given(y.x.address, n, y.there)
    var splines = _splines(call, plan, points)
    var each = 3 * whole + d + 3  # (Sa, Sb and S of the terms, ST of the variables, the three sums)
    var numbers = call.room(plan.draws * each)
    var flags = call.room(plan.draws * whole)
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
        call.drop(held)
        first += count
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
    var select = made.ask(call, 8, [whole])
    call.run[SC_HD_MEAN, 1](whole, plan.draws, call.says([UInt64(plan.draws), UInt64(whole)]), flags, 0, 0, select)
    made.end(call, result)


def hdmr_backward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """hdmr_backward(problem, X, Y, grad, maxorder, m, K, R, lambdax, seed): the gradient in Y of a number whose gradients in Sa, Sb, S and ST
    are the four rows of grad. The draws are the forward's, drawn again from the seed, and so are the fits."""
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
    var made = SensAnswer([String("grad_Y")], x.there and y.there and g.there)
    var call = CellCall[SensCells, DEVICE]()
    var points = call.given(x.x.address, x.count(), x.there)
    var values = call.given(y.x.address, n, y.there)
    var given = call.given(g.x.address, 4 * whole, g.there)
    var splines = _splines(call, plan, points)
    var total = call.room(n)
    var held = len(call.kept)
    var most = sens_span(plan.draws, 2 * plan.held())
    var first = 0
    while first < plan.draws:  # driver-loop: over the parts of the bootstrap
        var count = min(most, plan.draws - first)
        var fit = _Fit(call, plan, splines, values, first, count, who)
        var weights = call.room(count * (3 * whole + 1))
        var named = plan.ends()
        named.append(UInt64(plan.draws))
        call.run[SC_HD_WEIGHT](count * (3 * whole + 1), 32, call.says(named^), fit.sums, given, 0, weights)
        var of = call.says([UInt64(rows), UInt64(whole)])
        var bars = call.room(count * whole * rows)  # the gradients in the terms at the rows
        call.run[SC_HD_PULL](count * whole * rows, 24, of, fit.lines, fit.sums, weights, bars)
        var shared = call.room(count * rows)
        call.run[SC_HD_PULL_SHARED, 0](count * rows, 8 * whole, of, fit.lines, fit.sums, weights, shared)
        var all_terms = call.says([UInt64(rows), UInt64(whole), UInt64(0), UInt64(whole)])
        call.run[SC_HD_MOVE, 0](count * whole * rows, 1, all_terms, 0, shared, 0, bars)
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
                _projected[KIND](call, plan, count, splines, fit.order, fit.factors[KIND - 1], bars, True, pulled, place, whole)
                var before = call.room(count * rows)
                var sum_of = call.says([UInt64(rows), UInt64(terms), UInt64(place), UInt64(whole)])
                if bar >= 0:
                    call.run[SC_HD_REST, 1](count * rows, terms, sum_of, pulled, bar, 0, before)
                else:
                    call.run[SC_HD_REST, 2](count * rows, terms, sum_of, pulled, 0, 0, before)
                bar = before
        var direct = call.room(count * rows)
        call.run[SC_HD_PULL_SHARED, 1](count * rows, 8 * whole, of, fit.lines, fit.sums, weights, direct)
        call.run[SC_HD_MOVE, 0](count * rows, 1, call.says([UInt64(rows), UInt64(1), UInt64(0), UInt64(1)]), 0, direct, 0, bar)
        # Y stands there less the draw's mean
        var centred = call.room(count * rows)
        call.run[SC_LESS](count * rows, 1, call.says([UInt64(rows)]), bar, sens_mean(call, bar, count, rows, who), 0, centred)
        var placed = call.room(count * n)
        call.run[SC_HD_PUT](count * n, 1, call.says([UInt64(n), UInt64(rows)]), centred, fit.order, 0, placed)
        var part = call.room(n)
        call.run[SC_ACROSS](n, count, call.says([UInt64(n), UInt64(count)]), placed, 0, 0, part)
        call.run[SC_PULL_ADD](n, 1, call.says([UInt64(1 if first == 0 else 0)]), part, 0, 0, total)
        call.drop(held)
        first += count
    var dst = made.ask(call, 0, y.x.dims)
    call.run[SC_TAKE](n, 1, call.says([UInt64(0), UInt64(1)]), total, 0, 0, dst)
    made.end(call, result)
