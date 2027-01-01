# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE INDICES THAT ARE SUMS (SALib's analyze package): sobol, morris, dgsm, ff, fast and rbd_fast, with the gradient of the last;
sensitivity/analyses_order.mojo has delta and pawn, and what puts the points in order.

ONE FORM FOR ALL: the terms of an index are lines of numbers, one a point (SC_SOBOL_TERM, SC_EFFECT, SC_SLOPE); a line's sum is taken for
the sample and for every replicate of the bootstrap, in blocks, in one launch (SC_DRAWN, SC_FOLD); an index of a replicate is made of
its sums as the sample's is; and an interval is the normal quantile times the replicates' standard deviation (SC_CONF).

THE BOOTSTRAP draws the points of the method again: for sobol the N points with all their rows, for morris the trajectories, for dgsm
the points with their steps, for fast the points of each curve at their own place on it.

CARE: once per call; no loop over data here. No state."""
from core.cell_call import CellCall
from core.d64_words import ddiv, dfrom_int
from core.device_lent import LentAnswers
from core.fn_entry_kit import FN_F64, FN_I64, FnF64Ptr, FnIntPtr, FnResult
from sensitivity.admit import (
    SA_GRAD, SA_X, SENS_MOST, SQ_KEEP, SQ_LEVELS, SQ_SCALED, SQ_SECOND, SensDraws, SensGiven, SensProblem, sens_design_width, sens_points,
    sens_refused, sens_values, sens_whole,
)
from sensitivity.cells import SensCells
from sensitivity.words import (
    SC_CONF, SC_CONTRAST, SC_DGSM, SC_DGSM_STD, SC_DRAWN, SC_EFFECT, SC_FOLD, SC_LESS, SC_LONE, SC_OVER, SC_PAIRS, SC_PUT, SC_ROOT, SC_SCALED,
    SC_SLOPE, SC_SOBOL_INDEX, SC_SOBOL_TERM, SC_TAKE, SC_TURN, SC_TWIDDLE, SC_WAVE, SC_WAVE_INDEX, sens_blocks, wave_lines,
)


def sens_mint(mut fields: FnResult, result: Int) raises:
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


def sens_room(units: Int, each: Int, who: String) raises:
    """The refusal of a call whose sums pass the words of one array."""
    if each > 0 and units > SENS_MOST // each:
        raise sens_refused(who, "the bootstrap of this sample is too large for one call: ask fewer num_resamples")


def sens_sums[DEVICE: Bool, KIND: Int = 0](mut call: CellCall[SensCells, DEVICE], terms: Int, lines: Int, n: Int, draws: Int, key: UInt64,
                                           about: Int, who: String) raises -> Int:
    """The sums of the lines of `terms` for each of `draws` replicates and then for the sample: draws + 1 rows of `lines`."""
    var nb = sens_blocks(n)
    var many = (draws + 1) * lines
    sens_room(many, nb, who)
    var parts = call.room(many * nb)
    var p = call.says([UInt64(lines), UInt64(n), UInt64(nb), UInt64(draws), key])
    call.run[SC_DRAWN, KIND](many * nb, 32 * min(n, 1024), p, terms, about, 0, parts)
    if nb == 1:
        return parts
    var sums = call.room(many)
    call.run[SC_FOLD](many, nb, call.says([UInt64(nb)]), parts, 0, 0, sums)
    return sums


def sens_mean[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], values: Int, lines: Int, n: Int, who: String) raises -> Int:
    """The mean of each line of n numbers."""
    var sums = sens_sums(call, values, lines, n, 0, UInt64(0), 0, who)
    var mean = call.room(lines)
    call.run[SC_OVER](lines, 1, call.says([dfrom_int(n)]), sums, 0, 0, mean)
    return mean


struct SensAnswer(Movable):
    """The fields of an analysis, on the device where the call was lent its arrays."""
    var fields: FnResult
    var answers: LentAnswers

    def __init__(out self, var names: List[String], there: Bool):
        var dtypes = List[Int](length=len(names), fill=FN_F64)
        self.answers = LentAnswers(there)
        self.fields = FnResult(names^, dtypes^)

    def ask[DEVICE: Bool](mut self, mut call: CellCall[SensCells, DEVICE], which: Int, shape: List[Int],
                            whole: Bool = False) raises -> Int:
        """Field `which` as an array of the call; `whole`: of whole numbers, int64, which its step writes as such words."""
        var count = 1
        for k in range(len(shape)):  # small-loop(the field's axes)
            count *= shape[k]
        if whole:
            self.fields.dtypes[which] = FN_I64
        var dtype = self.fields.dtypes[which]
        var address = self.answers.alloc(self.fields, which, shape)
        return call.asked(address, count, self.answers.there, dtype)

    def take[DEVICE: Bool](mut self, mut call: CellCall[SensCells, DEVICE], which: Int, count: Int, src: Int, first: Int) raises:
        """Field `which`: `count` numbers of an array from place `first` on."""
        var dst = self.ask(call, which, [count])
        call.run[SC_TAKE](count, 1, call.says([UInt64(first), UInt64(1)]), src, 0, 0, dst)

    def interval[DEVICE: Bool](mut self, mut call: CellCall[SensCells, DEVICE], which: Int, count: Int, src: Int, first: Int, step: Int,
                               draws: SensDraws) raises:
        """Field `which`: the intervals of `count` indices side by side from place `first` on, `step` numbers a replicate."""
        var dst = self.ask(call, which, [count])
        self.spread(call, dst, count, src, first, step, draws)

    def spread[DEVICE: Bool](self, mut call: CellCall[SensCells, DEVICE], dst: Int, count: Int, src: Int, first: Int, step: Int,
                             draws: SensDraws) raises:
        var p = call.says([UInt64(draws.count), UInt64(first), UInt64(1), UInt64(step), draws.quantile])
        call.run[SC_CONF](count, 8 * draws.count, p, src, 0, 0, dst)

    def end[DEVICE: Bool](mut self, mut call: CellCall[SensCells, DEVICE], result: Int) raises:
        call.finish()
        self.answers.give(self.fields)
        sens_mint(self.fields, result)


# ---------------------------------------------------------------- sobol


def analyze_sobol[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    var who = String("analyze.sobol")
    var problem = SensProblem(a, q, who)
    var groups = problem.groups
    var second = q[unsafe_offset=SQ_SECOND] != 0
    var step = (2 * groups if second else groups) + 2
    var y = sens_values(a, q, 0, who)
    var draws = SensDraws(q, f, who)
    if y.count() % step != 0:
        raise sens_refused(who, "Y has " + String(y.count()) + " values, no multiple of the " + String(step) + " rows a point of sample.sobol has "
            + "with calc_second_order=" + (String("True") if second else String("False")) + " and " + String(groups) + " groups of variables")
    var n = y.count() // step
    var pairs = groups * (groups - 1) // 2 if second else 0
    var lines = 2 + 2 * groups + pairs
    var many = 2 * groups + pairs
    sens_room(lines, n, who)
    sens_room(draws.count + 1, many, who)
    var names: List[String] = [String("S1"), String("S1_conf"), String("ST"), String("ST_conf"), String("S2"), String("S2_conf"),
                               String("S1_conf_all"), String("ST_conf_all")]
    var made = SensAnswer(names^, y.there)
    var call = CellCall[SensCells, DEVICE]()
    var values = call.given(y.x.address, y.count(), y.there)
    var mean = sens_mean(call, values, 1, y.count(), who)
    var terms = call.room(lines * n)
    call.run[SC_SOBOL_TERM](lines * n, 16, call.says([UInt64(n), UInt64(step), UInt64(groups)]), values, mean, 0, terms)
    var sums = sens_sums(call, terms, lines, n, draws.count, draws.key, 0, who)
    var indices = call.room((draws.count + 1) * many)
    call.run[SC_SOBOL_INDEX]((draws.count + 1) * many, 24, call.says([UInt64(n), UInt64(groups), UInt64(lines), UInt64(many)]), sums, 0, 0,
                             indices)
    var last = draws.count * many
    made.take(call, 0, groups, indices, last)
    made.interval(call, 1, groups, indices, 0, many, draws)
    made.take(call, 2, groups, indices, last + groups)
    made.interval(call, 3, groups, indices, groups, many, draws)
    if second:
        var p = call.says([UInt64(groups)])
        var s2 = made.ask(call, 4, [groups, groups])
        var s2_conf = made.ask(call, 5, [groups, groups])
        # (one group has no pair: the cell reads none)
        var own = call.room(pairs)
        call.run[SC_TAKE](pairs, 1, call.says([UInt64(last + 2 * groups), UInt64(1)]), indices, 0, 0, own)
        call.run[SC_PAIRS](groups * groups, 2, p, own, 0, 0, s2)
        var widths = call.room(pairs)
        made.spread(call, widths, pairs, indices, 2 * groups, many, draws)
        call.run[SC_PAIRS](groups * groups, 2, p, widths, 0, 0, s2_conf)
    if q[unsafe_offset=SQ_KEEP] != 0:
        for order in range(2):  # small-loop(S1 and ST)
            # each replicate's groups side by side: `many` numbers a replicate, of which the order's are taken
            var kept = made.ask(call, 6 + order, [draws.count, groups])
            call.run[SC_TAKE, 1](draws.count * groups, 2, call.says([UInt64(order * groups), UInt64(many), UInt64(groups)]), indices, 0, 0, kept)
    made.end(call, result)


# ---------------------------------------------------------------- morris


def analyze_morris[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    var who = String("analyze.morris")
    var problem = SensProblem(a, q, who)
    var d = problem.d
    var groups = problem.groups
    var x = sens_points(a, q, SA_X, d, String("X"), who)
    var y = sens_values(a, q, x.x.dims[0], who)
    var draws = SensDraws(q, f, who)
    var levels = sens_whole(q, SQ_LEVELS, 2, String("num_levels"), who)
    if levels % 2 != 0:
        raise sens_refused(who, "num_levels must be even, as in sample.morris, got " + String(levels))
    var width = groups + 1
    if x.x.dims[0] % width != 0:
        raise sens_refused(who, "X has " + String(x.x.dims[0]) + " rows, no multiple of the " + String(width) + " points of a trajectory over "
            + String(groups) + " groups of variables")
    var n = x.x.dims[0] // width
    var names: List[String] = [String("mu"), String("mu_star"), String("sigma"), String("mu_star_conf")]
    var made = SensAnswer(names^, x.there and y.there)
    var call = CellCall[SensCells, DEVICE]()
    var table = call.says(problem.words())
    var points = call.given(x.x.address, x.count(), x.there)
    var values = call.given(y.x.address, y.count(), y.there)
    var effects = call.room(groups * n)
    var delta = ddiv(dfrom_int(levels // 2), dfrom_int(levels - 1))  # (sample.morris' step: half the levels)
    var by = call.says([UInt64(d), UInt64(groups), UInt64(n), delta])
    if q[unsafe_offset=SQ_SCALED] != 0:
        # (Sin and Gernaey 2009) the effect over the step in the variable's own units, times the deviation of X's column over Y's
        if problem.grouped():
            raise sens_refused(who, "scaled effects are of one variable each, and the variables of this problem are in groups")
        var rows = x.x.dims[0]
        var beside = call.room((d + 1) * rows)
        call.run[SC_TURN](d * rows, 1, call.says([UInt64(rows), UInt64(d)]), points, 0, 0, beside)
        call.run[SC_PUT](rows, 1, call.says([UInt64(d * rows)]), values, 0, 0, beside)
        var middle = sens_mean(call, beside, d + 1, rows, who)
        var spreads = call.room(d + 1)
        var about = sens_sums[DEVICE, 2](call, beside, d + 1, rows, 0, UInt64(0), middle, who)
        call.run[SC_ROOT](d + 1, 4, call.says([dfrom_int(rows)]), about, 0, 0, spreads)
        var plain = call.room(d * n)
        call.run[SC_EFFECT, 1](d * n, 4 * d * d, by, points, values, table, plain)
        call.run[SC_SCALED](d * n, 2, call.says([UInt64(n), UInt64(d)]), plain, spreads, 0, effects)
    else:
        call.run[SC_EFFECT](groups * n, 4 * groups * d, by, points, values, table, effects)
    var mean = sens_mean(call, effects, groups, n, who)
    var sizes = sens_sums[DEVICE, 1](call, effects, groups, n, draws.count, draws.key, 0, who)
    var over = call.says([dfrom_int(n)])
    var stars = call.room((draws.count + 1) * groups)
    call.run[SC_OVER]((draws.count + 1) * groups, 1, over, sizes, 0, 0, stars)
    var squares = sens_sums[DEVICE, 2](call, effects, groups, n, 0, UInt64(0), mean, who)
    var sigma = call.room(groups)
    call.run[SC_ROOT](groups, 4, call.says([dfrom_int(n - 1)]), squares, 0, 0, sigma)
    var lone = call.says([UInt64(d)])
    var mu_answer = made.ask(call, 0, [groups])
    call.run[SC_LONE](groups, d, lone, mean, table, 0, mu_answer)
    made.take(call, 1, groups, stars, draws.count * groups)
    var sigma_answer = made.ask(call, 2, [groups])
    call.run[SC_LONE](groups, d, lone, sigma, table, 0, sigma_answer)
    made.interval(call, 3, groups, stars, 0, groups, draws)
    made.end(call, result)


# ---------------------------------------------------------------- dgsm


def analyze_dgsm[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """dgsm(problem, X, Y, ..): the slopes are the differences sample.finite_diff's rows give, or (gradient) those the caller has: a
    row for each value of Y."""
    var who = String("analyze.dgsm")
    var problem = SensProblem(a, q, who)
    problem.ungrouped(who)
    var d = problem.d
    var given = a[unsafe_offset=SA_GRAD] != 0
    if given == (a[unsafe_offset=SA_X] != 0):
        raise sens_refused(who, "give X, the points of sample.finite_diff, or gradient, the model's own slopes at each point, one of the two")
    var x = sens_points(a, q, SA_GRAD if given else SA_X, d, String("gradient") if given else String("X"), who)
    var y = sens_values(a, q, x.x.dims[0], who)
    var draws = SensDraws(q, f, who)
    var width = 1 if given else d + 1
    if x.x.dims[0] % width != 0:
        raise sens_refused(who, "X has " + String(x.x.dims[0]) + " rows, no multiple of the " + String(width) + " a point of sample.finite_diff has")
    var n = x.x.dims[0] // width
    var lines = 2 * d + 2
    sens_room(lines, n, who)
    var names: List[String] = [String("vi"), String("vi_std"), String("dgsm"), String("dgsm_conf")]
    var made = SensAnswer(names^, x.there and y.there)
    var call = CellCall[SensCells, DEVICE]()
    var table = call.says(problem.words())
    var points = call.given(x.x.address, x.count(), x.there)
    var values = call.given(y.x.address, y.count(), y.there)
    var base = values
    if not given:
        base = call.room(n)
        call.run[SC_TAKE](n, 1, call.says([UInt64(0), UInt64(width)]), values, 0, 0, base)
    var mean = sens_mean(call, base, 1, n, who)
    var terms = call.room(lines * n)
    call.run[SC_SLOPE](lines * n, 16, call.says([UInt64(n), UInt64(d), UInt64(1 if given else 0)]), points, values, mean, terms)
    var sums = sens_sums(call, terms, lines, n, draws.count, draws.key, 0, who)
    var bounds = call.room((draws.count + 1) * d)
    call.run[SC_DGSM]((draws.count + 1) * d, 24, call.says([UInt64(n), UInt64(d), UInt64(lines)]), sums, table, 0, bounds)
    var own = call.room(2 * d)
    call.run[SC_TAKE](2 * d, 1, call.says([UInt64(draws.count * lines), UInt64(1)]), sums, 0, 0, own)
    var vi = made.ask(call, 0, [d])
    call.run[SC_OVER](d, 1, call.says([dfrom_int(n)]), own, 0, 0, vi)
    var vi_std = made.ask(call, 1, [d])
    call.run[SC_DGSM_STD](d, 8, call.says([UInt64(n), UInt64(d)]), own, 0, 0, vi_std)
    made.take(call, 2, d, bounds, draws.count * d)
    made.interval(call, 3, d, bounds, 0, d, draws)
    made.end(call, result)


# ---------------------------------------------------------------- ff


def analyze_ff[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    var who = String("analyze.ff")
    var problem = SensProblem(a, q, who)
    problem.ungrouped(who)
    problem.bounded(who, String("a two-level design takes every variable at its ends"))
    var d = problem.d
    # X as sample.ff answers it, with the dummy columns behind the variables', or without them
    var asked = SensGiven(a, q, SA_X)
    var wide = sens_design_width(d)
    if asked.x.rank() == 2 and asked.x.dims[1] == d:
        wide = d
    var x = sens_points(a, q, SA_X, wide, String("X"), who)
    var rows = x.x.dims[0]
    var y = sens_values(a, q, rows, who)
    var pairs = d * (d - 1) // 2 if q[unsafe_offset=SQ_SECOND] != 0 else 0
    var names: List[String] = [String("ME"), String("IE")]
    var made = SensAnswer(names^, x.there and y.there)
    var call = CellCall[SensCells, DEVICE]()
    var table = call.says(problem.words())
    var points = call.given(x.x.address, x.count(), x.there)
    var values = call.given(y.x.address, rows, y.there)
    var nb = sens_blocks(rows)
    sens_room(d + pairs, nb, who)
    var parts = call.room((d + pairs) * nb)
    var p = call.says([UInt64(rows), UInt64(d), UInt64(nb), UInt64(wide)])
    call.run[SC_CONTRAST]((d + pairs) * nb, 8 * min(rows, 1024), p, points, values, table, parts)
    var sums = call.room(d + pairs)
    call.run[SC_FOLD](d + pairs, nb, call.says([UInt64(nb)]), parts, 0, 0, sums)
    var effects = call.room(d + pairs)
    call.run[SC_OVER](d + pairs, 1, call.says([dfrom_int(rows)]), sums, 0, 0, effects)
    made.take(call, 0, d, effects, 0)
    if q[unsafe_offset=SQ_SECOND] != 0:
        made.take(call, 1, pairs, effects, d)
    made.end(call, result)


# ---------------------------------------------------------------- fast, and the sums of a curve


def sens_waves[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], curves: Int, count: Int, n: Int, omega: Int, low: Int, harmonics: Int,
                             draws: Int, key: UInt64, wave: Int, who: String) raises -> Int:
    """The sums of `count` curves of n points (sensitivity/cells.mojo `_wave`) for each replicate and for the sample."""
    var nb = sens_blocks(n)
    var many = (draws + 1) * count * wave_lines(low, harmonics)
    sens_room(many, nb, who)
    var parts = call.room(many * nb)
    var p = call.says([UInt64(n), UInt64(count), UInt64(omega), UInt64(low), UInt64(harmonics), UInt64(nb), UInt64(draws), key])
    call.run[SC_WAVE](many * nb, 32 * min(n, 1024), p, curves, wave, 0, parts)
    if nb == 1:
        return parts
    var sums = call.room(many)
    call.run[SC_FOLD](many, nb, call.says([UInt64(nb)]), parts, 0, 0, sums)
    return sums


def sens_twiddles[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], n: Int) raises -> Int:
    var wave = call.room(2 * n)
    call.run[SC_TWIDDLE](2 * n, 64, call.says([UInt64(n)]), 0, 0, 0, wave)
    return wave


def analyze_fast[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    var who = String("analyze.fast")
    var problem = SensProblem(a, q, who)
    problem.ungrouped(who)
    var d = problem.d
    var y = sens_values(a, q, 0, who)
    var draws = SensDraws(q, f, who)
    var harmonics = sens_whole(q, SQ_LEVELS, 1, String("M"), who)
    if y.count() % d != 0:
        raise sens_refused(who, "Y has " + String(y.count()) + " values, no multiple of the " + String(d) + " variables, each of which has a curve")
    var n = y.count() // d
    if n <= 4 * harmonics * harmonics:
        raise sens_refused(who, "a curve holds more than 4 M^2 points, " + String(4 * harmonics * harmonics) + " for M=" + String(harmonics)
            + "; Y has " + String(n) + " for each variable")
    var omega = (n - 1) // (2 * harmonics)
    var names: List[String] = [String("S1"), String("ST"), String("S1_conf"), String("ST_conf")]
    var made = SensAnswer(names^, y.there)
    var call = CellCall[SensCells, DEVICE]()
    var values = call.given(y.x.address, y.count(), y.there)
    # each curve less its mean, so that the points a replicate leaves out do not bring the mean in at every frequency
    var mean = sens_mean(call, values, d, n, who)
    var curves = call.room(d * n)
    call.run[SC_LESS](d * n, 1, call.says([UInt64(n)]), values, mean, 0, curves)
    var wave = sens_twiddles(call, n)
    var sums = sens_waves(call, curves, d, n, omega, omega // 2, harmonics, draws.count, draws.key, wave, who)
    var p = call.says([UInt64(n), UInt64(omega // 2), UInt64(harmonics)])
    var many = (draws.count + 1) * d
    var firsts = call.room(many)
    var totals = call.room(many)
    call.run[SC_WAVE_INDEX, 0](many, 8 * harmonics, p, sums, 0, 0, firsts)
    call.run[SC_WAVE_INDEX, 1](many, 4 * omega, p, sums, 0, 0, totals)
    made.take(call, 0, d, firsts, draws.count * d)
    made.take(call, 1, d, totals, draws.count * d)
    made.interval(call, 2, d, firsts, 0, d, draws)
    made.interval(call, 3, d, totals, 0, d, draws)
    made.end(call, result)
