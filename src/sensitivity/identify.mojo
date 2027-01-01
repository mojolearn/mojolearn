# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CAN THE OBSERVATIONS DETERMINE THE PARAMETERS: fisher_information, sensitivity_rank, parameter_correlation, confidence_region,
profile_likelihood and identifiability (Raue and others 2009 for the last two). The steps are sensitivity/cells_identify.mojo's and
cells_profile.mojo's, where the mathematics stands; the request is sensitivity/identify_entry.mojo's.

A MODEL is an array of its derivatives, whoever made them (evaluate, integrate.forward_sensitivity, a recorded Session), or a saved
program, whose own derivatives are taken (evaluate.mojo `SensModel`).

A PROFILE'S ROUNDS. K parameters at G numbers each and the fit itself are K G + 1 problems, and a round is the same few launches for all of
them: the model with its Jacobian at every problem's point, the blocks of their normal equations and the sums of these, the judgement and the
next points. Two rounds are the starts; then each fourth round every problem looks at its neighbour's numbers, after which ONE number is
read, how many problems go on. So the host waits once in four rounds, at most maxiter / 4 times, and the loop below is over rounds alone.
THE READ DECIDES NO NUMBER OF THE ANSWER, only how many launches are made, which the device can not decide. It follows a round in which every
problem has just looked at its neighbour. If none goes on then, none took its neighbour's numbers, so each stands as it did before it
looked: a further step leaves a problem that has ended as it is, a further look finds the same neighbours, and every round left would change
nothing. The fourth round is a part of the method, the same for every problem; no number depends on which problems share a launch.

CARE: every array of a round and every step's numbers are made once, before the first round. No state."""
from std.math import ceildiv, isinf, isnan
from core.cell_call import CellCall
from core.d64_words import D64_INF, D64_NEG_INF, D64_ONE, dsub, dw
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, field_text, fn_numbers, fn_shape_text
from core.special_d64 import sd_ndtri
from core.tails_d64 import d_chdtri
from optimize.points_asked_cells import PA_LEAST_TOL
from sensitivity.admit import SENS_MOST, SensGiven, sens_refused
from sensitivity.analyses import SensAnswer, sens_mint
from sensitivity.cells import SensCells
from sensitivity.cells_profile import PL_REPORTS
from sensitivity.evaluate import SensModel
from sensitivity.words import (
    PL_ALONG, PL_BESIDE, PL_PLAIN, PL_STEP, SC_FOLD, SC_ID_AXES, SC_ID_BESIDE, SC_ID_COVARIANCE, SC_ID_GRAM, SC_ID_JOIN, SC_ID_LEAF,
    SC_ID_MIRROR, SC_ID_SINGULAR, SC_ID_WHITEN, SC_PL_END, SC_PL_GRID, SC_PL_JUDGE, SC_PL_LEFT, SC_PL_POINT, SC_PL_PROPOSE, SC_PL_REPORT,
    SC_PL_RISE, SC_PL_SLOPE, SC_PL_STATUS, SC_PUT, SC_TAKE, id_answers, id_lines, pl_state, sens_blocks,
)

# ---- the request (array k's rank at int 10 k, its extents behind it, its dtype at 10 k + 9)
comptime IA_JAC = 0
comptime IA_SIGMA = 1
comptime IA_X = 2
comptime IA_SCALE = 3
comptime IA_UPPER = 4
comptime IA_WHICH = 5
comptime IQ_FUNC = 60
comptime IQ_AXIS = 61
comptime IQ_NUM = 62
comptime IQ_ROUNDS = 63
comptime IQ_KNOWN = 64
comptime IQ_THERE = 65
comptime IQ_REACH = 66
comptime IF_LEVEL = 0
comptime IF_RTOL = 1
comptime IF_TOL = 2
comptime IF_REACH = 3

#: each so many rounds the problems look at their neighbours, and the host at how many go on
comptime _LOOK = 4


def _share(f: FnF64Ptr, slot: Int, name: String, who: String) raises -> Float64:
    """A number of the request between 0 and 1."""
    var value = f[unsafe_offset=slot]
    if not (value > 0.0 and value < 1.0):
        raise sens_refused(who, name + " must be between 0 and 1, got " + String(value))
    return value


def _above(f: FnF64Ptr, slot: Int, name: String, who: String) raises -> Float64:
    var value = f[unsafe_offset=slot]
    if not (value > 0.0) or isinf(value):
        raise sens_refused(who, name + " must be a number above 0, got " + String(value))
    return value


def _numbers(a: FnIntPtr, q: FnIntPtr, slot: Int, d: Int, name: String, who: String) raises -> SensGiven:
    """An array of one number a parameter."""
    var x = SensGiven(a, q, slot)
    if not x.x.given():
        raise sens_refused(who, "give " + name + ", one number for each of the " + String(d) + " parameters")
    if x.x.rank() != 1 or x.count() != d:
        raise sens_refused(who, name + " holds one number for each of the " + String(d) + " parameters, got shape " + fn_shape_text(x.x.dims))
    return x^


def _part[DEVICE: Bool](mut made: SensAnswer, mut call: CellCall[SensCells, DEVICE], which: Int, shape: List[Int], src: Int,
                        first: Int, whole: Bool = False) raises -> Int:
    """Field `which`: the numbers of an array from place `first` on; `whole`: they are int64 words there."""
    var dst = made.ask(call, which, shape, whole)
    var count = 1
    for k in range(len(shape)):  # small-loop(the field's axes)
        count *= shape[k]
    call.run[SC_TAKE](count, 1, call.says([UInt64(first), UInt64(1)]), src, 0, 0, dst)
    return dst


@fieldwise_init
struct _Normal(ImplicitlyCopyable, Movable):
    """The normal equations of `problems` problems of m residuals: the arrays and the steps' numbers, made once (`_normal`)."""
    var problems: Int
    var m: Int
    var lines: Int
    var nb: Int
    var p: Int
    var fold: Int
    var parts: Int
    var sums: Int

    def run[DEVICE: Bool, KIND: Int](self, mut call: CellCall[SensCells, DEVICE], slopes: Int, rest: Int) raises:
        """KIND as SC_ID_GRAM's, `lines` with it."""
        var units = self.problems * self.lines
        call.run[SC_ID_GRAM, KIND](units * self.nb, 2 * min(self.m, 1024), self.p, slopes, rest, 0, self.parts)
        if self.nb > 1:
            call.run[SC_FOLD](units, self.nb, self.fold, self.parts, 0, 0, self.sums)


def _normal[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], problems: Int, m: Int, d: Int, lines: Int, who: String) raises -> _Normal:
    """The arrays of the normal equations of `problems` problems in d parameters, `lines` numbers each."""
    var nb = sens_blocks(m)
    if problems * lines > SENS_MOST // nb:
        raise sens_refused(who, "the normal equations of " + String(problems) + " problems in " + String(d)
            + " parameters hold more than 2147483647 numbers")
    var p = call.says([UInt64(m), UInt64(d), UInt64(nb)])
    var parts = call.room(problems * lines * nb)
    if nb == 1:
        return _Normal(problems, m, lines, nb, p, 0, parts, parts)
    var fold = call.says([UInt64(nb)])
    var sums = call.room(problems * lines)
    return _Normal(problems, m, lines, nb, p, fold, parts, sums)


struct _Derivatives[DEVICE: Bool](Movable):
    """The derivatives a call was given, or takes of its program: `rows` observations in d parameters."""
    var raw: Int
    var rows: Int
    var d: Int
    var after: Int
    var there: Bool
    #: the program, alive until the call's `finish`
    var model: List[SensModel[Self.DEVICE]]

    def __init__(out self, mut call: CellCall[SensCells, Self.DEVICE], a: FnIntPtr, q: FnIntPtr, who: String) raises:
        var func = q[unsafe_offset=IQ_FUNC]
        var jac = SensGiven(a, q, IA_JAC)
        self.model = List[SensModel[Self.DEVICE]]()
        self.after = 1
        if jac.x.given() == (func != 0):
            raise sens_refused(who, "give jac, the derivatives of the observations in the parameters, or func and x, a saved program and the "
                + "parameters at which its own derivatives are taken, one of the two")
        if func != 0:
            if q[unsafe_offset=IQ_AXIS] != -1:
                raise sens_refused(who, "axis names the axis of jac that counts the parameters; the derivatives of func have them last: leave it out")
            var model = SensModel[Self.DEVICE](func, String("mojolearn.sensitivity.") + who, True)
            self.d = model.d
            self.rows = model.m
            var x = _numbers(a, q, IA_X, self.d, String("x"), who)
            self.there = x.there or q[unsafe_offset=IQ_THERE] != 0
            if self.rows > SENS_MOST // self.d:
                raise sens_refused(who, "the derivatives hold more than 2147483647 numbers")
            var given = call.given(x.x.address, x.count(), x.there)
            self.raw = call.room(self.rows * self.d)
            var values = call.room(self.rows)
            model.at(call, 1, given, values, self.raw, True)
            self.model.append(model^)
            return
        if a[unsafe_offset=IA_X] != 0:
            raise sens_refused(who, "x is the point at which func's derivatives are taken; jac has them already")
        var rank = jac.x.rank()
        var axis = q[unsafe_offset=IQ_AXIS]
        if rank < 2 or jac.count() < 1:
            raise sens_refused(who, "jac has a row for each observation and a column for each parameter, got shape " + fn_shape_text(jac.x.dims))
        if axis < -rank or axis >= rank:
            raise sens_refused(who, "axis " + String(axis) + " is none of jac's " + String(rank) + " axes")
        if axis < 0:
            axis += rank
        self.d = jac.x.dims[axis]
        self.rows = jac.count() // self.d
        for k in range(axis + 1, rank):  # small-loop(jac's axes)
            self.after *= jac.x.dims[k]
        self.there = jac.there
        self.raw = call.given(jac.x.address, jac.count(), jac.there)

    def scaled(self, mut call: CellCall[SensCells, Self.DEVICE], a: FnIntPtr, q: FnIntPtr, who: String, beside: Int) raises -> Int:
        """Each observation's derivatives over its standard deviation, times the parameters' scales, a row an observation, with `beside`
        more words behind them; the array itself where there is nothing to do (`beside` below 0)."""
        var sigma = SensGiven(a, q, IA_SIGMA)
        var scale = SensGiven(a, q, IA_SCALE)
        var deviations = 0
        var scales = 0
        if sigma.x.given():
            if sigma.count() != 1 and sigma.count() != self.rows:
                raise sens_refused(who, "sigma holds one standard deviation, or one for each of the " + String(self.rows)
                    + " observations, got shape " + fn_shape_text(sigma.x.dims))
            deviations = call.given(sigma.x.address, sigma.count(), sigma.there)
        if scale.x.given():
            var own = _numbers(a, q, IA_SCALE, self.d, String("x_scale"), who)
            scales = call.given(own.x.address, self.d, own.there)
        if beside < 0 and deviations == 0 and scales == 0 and self.after == 1:
            return self.raw
        var count = self.rows * self.d
        var made = call.room(count + max(beside, 0))
        var p = call.says([UInt64(self.d), UInt64(self.after), UInt64(sigma.count()), UInt64(1 if scales != 0 else 0)])
        call.run[SC_ID_WHITEN](count, 4, p, self.raw, deviations, scales, made)
        return made


def fisher_information[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """fisher_information(jac, sigma, func, x, axis): F = J' diag(1 / sigma^2) J, (P, P)."""
    var who = String("fisher_information")
    var call = CellCall[SensCells, DEVICE]()
    var given = _Derivatives[DEVICE](call, a, q, who)
    var d = given.d
    var made = SensAnswer([String("fisher")], given.there)
    var rows = given.scaled(call, a, q, who, -1)
    var normal = _normal(call, 1, given.rows, d, d * d, who)
    normal.run[DEVICE, 0](call, rows, 0)
    var fisher = made.ask(call, 0, [d, d])
    call.run[SC_ID_MIRROR](d * d, 1, call.says([UInt64(d)]), normal.sums, 0, 0, fisher)
    made.end(call, result)
    _ = given^  # (its program is read until the wait above)


def sensitivity_rank[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """sensitivity_rank(jac, sigma, func, x, axis, x_scale, rtol): the singular values, Vh, null_share and the rank."""
    var who = String("sensitivity_rank")
    var rtol = _share(f, IF_RTOL, String("rtol"), who)
    var call = CellCall[SensCells, DEVICE]()
    var given = _Derivatives[DEVICE](call, a, q, who)
    var d = given.d
    var leaf = max(4 * d, 64)
    var leaves = ceildiv(given.rows, leaf)
    var triangles = 0
    var left = leaves
    while True:  # small-loop(the levels of the tree)
        triangles += left
        if left == 1:
            break
        left = (left + 1) // 2
    if triangles * d * d > SENS_MOST - given.rows * d:
        raise sens_refused(who, "the factors of " + String(given.rows) + " observations in " + String(d) + " parameters hold more than "
            + "2147483647 numbers")
    var names: List[String] = [String("singular_values"), String("Vh"), String("null_share"), String("rank")]
    var made = SensAnswer(names^, given.there)
    var work = given.scaled(call, a, q, who, triangles * d * d)
    var at = given.rows * d
    call.run[SC_ID_LEAF](leaves, 8 * leaf * d * d, call.says([UInt64(given.rows), UInt64(d), UInt64(leaf), UInt64(at)]), 0, 0, 0, work)
    left = leaves
    while left > 1:  # driver-loop: over the levels of the tree of triangles
        var to = at + left * d * d
        var p = call.says([UInt64(d), UInt64(left), UInt64(at), UInt64(to)])
        left = (left + 1) // 2
        call.run[SC_ID_JOIN](left, 16 * d * d * d, p, 0, 0, 0, work)
        at = to
    var answers = call.room(d * d + 2 * d + 1)
    call.run[SC_ID_SINGULAR](1, 64 * d * d * d, call.says([UInt64(d), dw(rtol), UInt64(at)]), work, 0, 0, answers, call.room(2 * d * d))
    _ = _part(made, call, 0, [d], answers, 0)
    _ = _part(made, call, 1, [d, d], answers, d)
    _ = _part(made, call, 2, [d], answers, d + d * d)
    _ = _part(made, call, 3, [1], answers, 2 * d + d * d, True)
    made.end(call, result)
    _ = given^  # (its program is read until the wait above)


def _covariance[DEVICE: Bool, KIND: Int](mut call: CellCall[SensCells, DEVICE], d: Int, fisher: Int, rtol: Float64) raises -> Int:
    """The answers of SC_ID_COVARIANCE, KIND as its own."""
    var made = call.room(id_answers(d))
    call.run[SC_ID_COVARIANCE, KIND](1, 64 * d * d * d, call.says([UInt64(d), dw(rtol * rtol)]), fisher, 0, 0, made, call.room(2 * d * d))
    return made


def _fisher_given(a: FnIntPtr, q: FnIntPtr, who: String) raises -> SensGiven:
    var fisher = SensGiven(a, q, IA_JAC)
    if fisher.x.rank() != 2 or fisher.x.dims[0] != fisher.x.dims[1] or fisher.count() < 1:
        raise sens_refused(who, "fisher is a matrix of a row and a column for each parameter, as fisher_information answers it, got shape "
            + fn_shape_text(fisher.x.dims))
    return fisher^


def parameter_correlation[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """parameter_correlation(fisher, rtol): (P, P)."""
    var who = String("parameter_correlation")
    var fisher = _fisher_given(a, q, who)
    var d = fisher.x.dims[0]
    var rtol = _share(f, IF_RTOL, String("rtol"), who)
    var made = SensAnswer([String("correlation")], fisher.there)
    var call = CellCall[SensCells, DEVICE]()
    var matrix = call.given(fisher.x.address, d * d, fisher.there)
    var answers = _covariance[DEVICE, 1](call, d, matrix, rtol)
    _ = _part(made, call, 0, [d, d], answers, d * d)
    made.end(call, result)


def confidence_region[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """confidence_region(fisher, x, conf_level, rtol): each parameter's interval, and the ellipsoid of all of them."""
    var who = String("confidence_region")
    var fisher = _fisher_given(a, q, who)
    var d = fisher.x.dims[0]
    var x = _numbers(a, q, IA_X, d, String("x"), who)
    var level = _share(f, IF_LEVEL, String("conf_level"), who)
    var rtol = _share(f, IF_RTOL, String("rtol"), who)
    var names: List[String] = [String("conf_low"), String("conf_high"), String("standard_errors"), String("covariance"), String("directions"),
                               String("lengths")]
    var made = SensAnswer(names^, fisher.there or x.there)
    var call = CellCall[SensCells, DEVICE]()
    var matrix = call.given(fisher.x.address, d * d, fisher.there)
    var centre = call.given(x.x.address, d, x.there)
    var answers = _covariance[DEVICE, 1](call, d, matrix, rtol)
    var errors = _part(made, call, 2, [d], answers, 2 * d * d)
    var factor = call.says([sd_ndtri(dw(0.5 + level / 2.0))])
    call.run[SC_ID_BESIDE, 0](d, 2, factor, centre, errors, 0, made.ask(call, 0, [d]))
    call.run[SC_ID_BESIDE, 1](d, 2, factor, centre, errors, 0, made.ask(call, 1, [d]))
    _ = _part(made, call, 3, [d, d], answers, 0)
    var axes = call.room(d * d + d)
    var p = call.says([UInt64(d), dw(rtol * rtol), d_chdtri(dw(Float64(d)), dsub(D64_ONE, dw(level)))])
    call.run[SC_ID_AXES](1, 64 * d * d * d, p, matrix, 0, 0, axes, call.room(2 * d * d))
    _ = _part(made, call, 4, [d, d], axes, 0)
    _ = _part(made, call, 5, [d], axes, d * d)
    made.end(call, result)


# ---------------------------------------------------------------- the profiles


struct _Profile[DEVICE: Bool](Movable):
    """The profiles of a call, run (module note, A PROFILE'S ROUNDS). Every member but the counts is an array of the call."""
    var model: SensModel[Self.DEVICE]
    var d: Int
    var k: Int
    var g: Int
    var there: Bool
    var p: Int
    #: x, then the normal equations there
    var base: Int
    #: the answers of SC_ID_COVARIANCE at x
    var covariance: Int
    var grid: Int
    var state: Int

    def __init__(out self, mut call: CellCall[SensCells, Self.DEVICE], a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, who: String, rise: UInt64,
                 rtol: Float64) raises:
        self.model = SensModel[Self.DEVICE](q[unsafe_offset=IQ_FUNC], String("mojolearn.sensitivity.") + who, True)
        var d = self.model.d
        var m = self.model.m
        self.d = d
        var x = _numbers(a, q, IA_X, d, String("x"), who)
        var tol = _share(f, IF_TOL, String("tol"), who)
        if self.model.asked:
            tol = max(tol, PA_LEAST_TOL)  # (a replayed program's numbers are float32)
        var reach = 0.0  # (none asked: the steps take the width the curvature gives)
        if q[unsafe_offset=IQ_REACH] != 0:
            reach = _above(f, IF_REACH, String("reach"), who)
        var rounds = q[unsafe_offset=IQ_ROUNDS]
        if rounds < 1:
            raise sens_refused(who, "maxiter must be at least 1, got " + String(rounds))
        var which = _which(a, q, d, who)
        self.k = len(which)
        var given = SensGiven(a, q, IA_SIGMA)
        self.g = q[unsafe_offset=IQ_NUM]
        if given.x.given():
            var rank = given.x.rank()
            var rows = given.x.dims[0] if rank == 2 else 1
            if rank < 1 or rank > 2 or rows != self.k or given.x.dims[rank - 1] < 3:
                raise sens_refused(who, "grid has a row for each of the " + String(self.k) + " profiled parameters, of 3 numbers or more, "
                    + "ascending; got shape " + fn_shape_text(given.x.dims))
            self.g = given.x.dims[rank - 1]
        elif self.g < 3 or self.g % 2 == 0:
            raise sens_refused(who, "num is an odd number, 3 or more, so that x itself is in the middle, got " + String(self.g))
        var points = self.k * self.g
        var problems = points + 1
        if problems > SENS_MOST // (m * d) or problems > SENS_MOST // pl_state(d):
            raise sens_refused(who, String(problems) + " problems of " + String(m) + " residuals in " + String(d) + " parameters hold more than "
                + "2147483647 numbers: profile fewer parameters at a time, or ask fewer points")
        self.there = x.there or given.there or q[unsafe_offset=IQ_THERE] != 0
        var words: List[UInt64] = [UInt64(d), UInt64(self.k), UInt64(self.g), UInt64(m), dw(tol), rise,
                                   UInt64(1 if q[unsafe_offset=IQ_KNOWN] != 0 else 0), dw(reach)]
        for j in range(len(which)):  # small-loop(the profiled parameters)
            words.append(UInt64(which[j]))
        self.p = call.says(words^)
        var bounds = _bounds(call, a, q, d, who)
        # ---- x itself: the normal equations there, and the covariance, which says how wide a grid is
        var at_x = call.given(x.x.address, d, x.there)
        self.base = call.room(d + id_lines(d))
        call.run[SC_PUT](d, 1, call.says([UInt64(0)]), at_x, 0, 0, self.base)
        var first_y = call.room(m)
        var first_slopes = call.room(m * d)
        self.model.at(call, 1, at_x, first_y, first_slopes, True)
        var first = _normal(call, 1, m, d, id_lines(d), who)
        first.run[Self.DEVICE, 1](call, first_slopes, first_y)
        call.run[SC_PUT](id_lines(d), 1, call.says([UInt64(d)]), first.sums, 0, 0, self.base)
        self.covariance = _covariance[Self.DEVICE, 0](call, d, first.sums, rtol)
        if given.x.given():
            self.grid = call.given(given.x.address, points, given.there)
        else:
            self.grid = call.room(points)
            call.run[SC_PL_GRID](points, 16, self.p, self.covariance, self.base, bounds, self.grid)
        # ---- the rounds
        self.state = call.room(problems * pl_state(d))
        var next = call.room(problems * d)
        var y = call.room(problems * m)
        var slopes = call.room(problems * m * d)
        var nb = sens_blocks(problems)
        var parts = call.room(nb)
        var left = call.room(1) if nb > 1 else parts
        var fold = call.says([UInt64(nb)])
        var normal = _normal(call, problems, m, d, id_lines(d), who)
        var work = 8 * d * d * d + 16
        call.run[SC_PL_PROPOSE, PL_ALONG](problems, work, self.p, self.grid, self.base, bounds, self.state, next)
        self._judged(call, problems, next, y, slopes, normal)
        call.run[SC_PL_PROPOSE, PL_PLAIN](problems, d, self.p, self.grid, self.base, bounds, self.state, next)
        self._judged(call, problems, next, y, slopes, normal)
        for turn in range(rounds):  # driver-loop: over the rounds of the optimizer
            if turn % _LOOK != _LOOK - 1:
                call.run[SC_PL_PROPOSE, PL_STEP](problems, work, self.p, self.grid, self.base, bounds, self.state, next)
                self._judged(call, problems, next, y, slopes, normal)
                continue
            call.run[SC_PL_PROPOSE, PL_BESIDE](problems, d, self.p, self.grid, self.base, bounds, self.state, next)
            self._judged(call, problems, next, y, slopes, normal)
            if turn == rounds - 1:
                break  # (nothing is left to decide: no read)
            call.run[SC_PL_LEFT](nb, min(problems, 1024), self.p, self.state, 0, 0, parts)
            if nb > 1:
                call.run[SC_FOLD](1, nb, fold, parts, 0, 0, left)
            if call.home(left)[0] == 0.0:
                break

    def _judged(mut self, mut call: CellCall[SensCells, Self.DEVICE], problems: Int, next: Int, y: Int, slopes: Int, normal: _Normal) raises:
        """The model at every problem's point, its normal equations and what each problem makes of them."""
        self.model.at(call, problems, next, y, slopes, True)
        normal.run[Self.DEVICE, 1](call, slopes, y)
        call.run[SC_PL_JUDGE](problems, 4 * id_lines(self.d), self.p, normal.sums, next, 0, self.state)

    def ends(self, mut call: CellCall[SensCells, Self.DEVICE], rises: Int, low: Int, high: Int) raises:
        """The ends of each interval, from the rises."""
        call.run[SC_PL_END, 0](self.k, 8 * self.g, self.p, rises, self.grid, 0, low)
        call.run[SC_PL_END, 1](self.k, 8 * self.g, self.p, rises, self.grid, 0, high)


def _which(a: FnIntPtr, q: FnIntPtr, d: Int, who: String) raises -> List[Int]:
    """The profiled parameters: `parameters`, or all."""
    var made = List[Int]()
    if a[unsafe_offset=IA_WHICH] == 0:
        for j in range(d):  # admission: the parameters
            made.append(j)
        return made^
    var given = SensGiven(a, q, IA_WHICH)
    if given.x.rank() != 1 or given.count() < 1:
        raise sens_refused(who, "parameters is a list of the parameters' numbers, got shape " + fn_shape_text(given.x.dims))
    var numbers = fn_numbers(given.x.address, given.count())
    for k in range(len(numbers)):  # admission: the parameters
        if not (numbers[k] >= 0.0 and numbers[k] < Float64(d)) or numbers[k] != Float64(Int(numbers[k])):
            raise sens_refused(who, "parameters holds whole numbers from 0 to " + String(d - 1) + ", got " + String(numbers[k]))
        made.append(Int(numbers[k]))
    return made^


def _ordered(a: FnIntPtr, q: FnIntPtr, d: Int, who: String) raises:
    """The refusal of a lower bound that is not at most its upper one, where the host has both. Of bounds that lie on the device, which are
    not read here, such a parameter has no number, and its profile neither (sensitivity/cells_profile.mojo `_within`)."""
    if a[unsafe_offset=IA_SCALE] == 0 or a[unsafe_offset=IA_UPPER] == 0:
        return
    var low = _numbers(a, q, IA_SCALE, d, String("bounds_lower"), who)
    var high = _numbers(a, q, IA_UPPER, d, String("bounds_upper"), who)
    if low.there or high.there:
        return
    var lows = fn_numbers(low.x.address, d)
    var highs = fn_numbers(high.x.address, d)
    for j in range(d):  # admission: the parameters
        if not (lows[j] <= highs[j]):
            raise sens_refused(who, "bounds_lower holds " + String(lows[j]) + " for parameter " + String(j) + " and bounds_upper " + String(highs[j])
                + ": a lower bound is at most the upper one")


def _bounds[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], a: FnIntPtr, q: FnIntPtr, d: Int, who: String) raises -> Int:
    """The d lower bounds, then the d upper ones; infinite where none are given."""
    _ordered(a, q, d, who)
    var made = call.room(2 * d)
    for side in range(2):  # small-loop(the two)
        var slot = IA_SCALE if side == 0 else IA_UPPER
        var name = String("bounds_lower") if side == 0 else String("bounds_upper")
        var src: Int
        if a[unsafe_offset=slot] != 0:
            var given = _numbers(a, q, slot, d, name, who)
            src = call.given(given.x.address, d, given.there)
        else:
            src = call.says(List[UInt64](length=d, fill=D64_NEG_INF if side == 0 else D64_INF))
        call.run[SC_PUT](d, 1, call.says([UInt64(side * d)]), src, 0, 0, made)
    return made


def profile_likelihood[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """profile_likelihood(func, x, parameters, grid, ..): the grid, the rises, the intervals, and what stands at each point."""
    var who = String("profile_likelihood")
    var level = _share(f, IF_LEVEL, String("conf_level"), who)
    var rtol = _share(f, IF_RTOL, String("rtol"), who)
    var rise = d_chdtri(D64_ONE, dsub(D64_ONE, dw(level)))
    var call = CellCall[SensCells, DEVICE]()
    var run = _Profile[DEVICE](call, a, q, f, who, rise, rtol)
    var d = run.d
    var k = run.k
    var g = run.g
    var names: List[String] = [String("grid"), String("profile"), String("conf_low"), String("conf_high"), String("slope"),
                               String("optima"), String("status"), String("x"), String("cost"), String("threshold")]
    var made = SensAnswer(names^, run.there)
    _ = _part(made, call, 0, [k, g], run.grid, 0)
    var rises = made.ask(call, 1, [k, g])
    call.run[SC_PL_RISE](k * g, 32, run.p, run.state, 0, 0, rises)
    var low = made.ask(call, 2, [k])
    var high = made.ask(call, 3, [k])
    run.ends(call, rises, low, high)
    call.run[SC_PL_SLOPE](k * g, 4, run.p, run.state, 0, 0, made.ask(call, 4, [k, g]))
    call.run[SC_PL_POINT](k * g * d, 1, run.p, run.state, 0, 0, made.ask(call, 5, [k, g, d]))
    call.run[SC_PL_STATUS](k * g, 1, run.p, run.state, 0, 0, made.ask(call, 6, [k, g], True))
    var fit = k * g * pl_state(d)  # (the last problem holds no parameter)
    _ = _part(made, call, 7, [d], run.state, fit + id_lines(d))
    _ = _part(made, call, 8, [1], run.state, fit + id_lines(d) - 1)
    var threshold = call.says([rise])
    _ = _part(made, call, 9, [1], threshold, 0)
    made.end(call, result)
    _ = run^  # (its program is read until the wait above)


def _verdict(j: Int, told: List[Float64], tol: Float64, mut reason: String) -> String:
    """Parameter j's verdict from its numbers of SC_PL_REPORT, and why, in one sentence."""
    var at = j * PL_REPORTS
    var share = told[at]
    var low = told[at + 2]
    var high = told[at + 3]
    var partner = Int(told[at + 4]) if told[at + 4] >= 0.0 else -1
    if isnan(share) or isnan(low) or isnan(high):
        reason = String("the model or its derivatives have no finite numbers at x")
        return String("undetermined")
    var sides = String("on both sides")
    if not isinf(low):
        sides = String("above")
    elif not isinf(high):
        sides = String("below")
    if not isinf(low) and not isinf(high):
        reason = String("the profile rises past the threshold on both sides")
        if share > tol:
            reason += ", though at x itself a direction that holds the parameter moves no residual"
        return String("identifiable")
    if told[at + 6] == 0.0:
        reason = String("no residual changes with it at x, and its profile stays under the threshold ") + sides
        return String("structurally suspect")
    if share > tol:
        reason = String("a direction that holds it moves no residual at x")
        if partner >= 0 and told[at + 5] != 0.0:
            reason += String(", so only a combination with x[") + String(partner) + "] is determined"
        reason += String("; its profile stays under the threshold ") + sides
        return String("structurally suspect")
    reason = String("its profile stays under the threshold ") + sides + " as far as the grid goes: the observations are too few or too noisy"
    return String("practically unidentifiable")


def identifiability[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """identifiability(func, x, ..): a verdict and its reason for each parameter, and the numbers they rest on. The verdicts are texts, so
    the seven numbers a parameter they are made from come to the host, in one copy."""
    var who = String("identifiability")
    var level = _share(f, IF_LEVEL, String("conf_level"), who)
    var rtol = _share(f, IF_RTOL, String("rtol"), who)
    var call = CellCall[SensCells, DEVICE]()
    var run = _Profile[DEVICE](call, a, q, f, who, d_chdtri(D64_ONE, dsub(D64_ONE, dw(level))), rtol)
    var d = run.d
    var names: List[String] = [String("conf_low"), String("conf_high"), String("standard_errors"), String("null_share"), String("partner"),
                               String("partner_correlation"), String("rank")]
    var made = SensAnswer(names^, run.there)
    var rises = call.room(d * run.g)
    call.run[SC_PL_RISE](d * run.g, 32, run.p, run.state, 0, 0, rises)
    var ends = call.room(2 * d)
    var low = made.ask(call, 0, [d])
    var high = made.ask(call, 1, [d])
    run.ends(call, rises, low, high)
    call.run[SC_PUT](d, 1, call.says([UInt64(0)]), low, 0, 0, ends)
    call.run[SC_PUT](d, 1, call.says([UInt64(d)]), high, 0, 0, ends)
    var report = call.room(d * PL_REPORTS)
    var errors = made.ask(call, 2, [d])
    _ = _part(made, call, 3, [d], run.covariance, 2 * d * d + d)
    call.run[SC_PL_REPORT](d, 2 * d, run.p, run.covariance, ends, run.base, report, made.ask(call, 4, [d], True))
    call.run[SC_TAKE](d, 1, call.says([UInt64(1), UInt64(PL_REPORTS)]), report, 0, 0, errors)
    call.run[SC_TAKE](d, 1, call.says([UInt64(5), UInt64(PL_REPORTS)]), report, 0, 0, made.ask(call, 5, [d]))
    _ = _part(made, call, 6, [1], run.covariance, 2 * d * d + 2 * d, True)
    var told = call.home(report)
    var verdicts = List[String](capacity=d)
    var reasons = List[String](capacity=d)
    for j in range(d):  # small-loop(the parameters: their texts)
        var reason = String("")
        verdicts.append(_verdict(j, told, rtol * rtol, reason))
        reasons.append(reason^)
    call.finish()
    _ = run^  # (its program is read until the wait above)
    made.answers.give(made.fields)
    made.fields.fields.append(field_text(String("verdict"), verdicts))
    made.fields.fields.append(field_text(String("reason"), reasons))
    sens_mint(made.fields, result)
