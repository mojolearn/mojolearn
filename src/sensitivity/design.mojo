# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH MEASUREMENTS TELL MOST ABOUT A MODEL'S PARAMETERS: design.optimality, design.select, design.expected_information_gain and its
gradient. The steps are sensitivity/cells_design.mojo's and cells_gain.mojo's, where the mathematics stands; the request is
sensitivity/design_entry.mojo's; the derivatives of a model and the sums of their squares are sensitivity/identify.mojo's, a problem a
candidate. Candidates are held as their rows, N r d numbers, and no N d^2 ones are made.

A SELECTION'S ROUNDS. Each pick and each round of exchanges is the same few launches over all the candidates, the scores in ranges whose
scratch fits (optimize/words.mojo `opt_range`), and the choice stays on the device: the host waits once in four rounds, for one number.

CARE: every array and every step's numbers are made once, before the loops over the picks and the rounds. No state."""
from std.math import ceildiv
from core.cell_call import CellCall
from core.d64_words import D64_ONE, dw
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, fn_shape_text
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from optimize.words import opt_range
from sensitivity.admit import SENS_MOST, SensGiven, sens_key, sens_refused, sens_whole
from sensitivity.analyses import SensAnswer, sens_sums
from sensitivity.cells import SensCells
from sensitivity.design_words import (
    DC_A, DC_D, DC_E, SC_DS_BASES, SC_DS_BEST, SC_DS_CLEAR, SC_DS_DIAGONAL, SC_DS_FACTOR, SC_DS_OPTIMAL, SC_DS_SCORE, SC_DS_STAND,
    SC_DS_START, SC_DS_SWAP, SC_DS_TAKE, SC_DS_TOTAL, SC_DS_TURN, SC_EG_BACK, SC_EG_CENTRE, SC_EG_GAIN, SC_EG_NOISE, SC_EG_OWN, SC_EG_SCALED,
    SC_EG_TO_SIGMA, SC_EG_TO_WEIGHTS, SC_EG_TO_Y, SC_EG_WEIGHTS, ds_base, ds_counts, ds_scratch, ds_score_scratch, ds_state,
)
from sensitivity.identify import IA_JAC, IA_SIGMA, IQ_AXIS, _Derivatives, _normal, _share
from sensitivity.words import SC_FOLD, SC_PUT, SC_TAKE, sens_blocks

# ---- the request (array k's rank at int 10 k, its extents behind it, its dtype at 10 k + 9; what `_Derivatives` reads is where
# sensitivity/identify.mojo has it)
comptime DA_GRAD = 2
comptime DA_WEIGHTS = 3
comptime DA_PRIOR = 4
comptime DQ_COUNT = 62
comptime DQ_ROUNDS = 63
comptime DQ_AGAIN = 64
comptime DQ_THERE = 65
comptime DQ_KIND = 66
comptime DQ_SEED = 67
comptime DQ_SEED_GIVEN = 68
comptime DQ_CANDIDATES = 69
comptime DQ_CANDIDATES_GIVEN = 70
comptime DF_TOL = 0
comptime DF_RIDGE = 1

#: each so many rounds the host looks whether exchanges go on
comptime _LOOK = 4


def _matrix(a: FnIntPtr, q: FnIntPtr, slot: Int, d: Int, name: String, who: String) raises -> SensGiven:
    """A matrix of a row and a column for each of the d parameters."""
    var x = SensGiven(a, q, slot)
    if x.x.rank() != 2 or x.x.dims[0] != d or x.x.dims[1] != d:
        raise sens_refused(who, name + " has a row and a column for each of the " + String(d) + " parameters, got shape "
            + fn_shape_text(x.x.dims))
    return x^


def _criterion[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], kind: Int, many: Int, d: Int, matrices: Int, dst: Int) raises:
    """The criterion of each of `many` matrices."""
    var p = call.says([UInt64(d)])
    var work = call.room(many * ds_scratch(d))
    var each = 8 * d * d * d + 16
    if kind == DC_D:
        call.run[SC_DS_OPTIMAL, DC_D](many, each, p, matrices, 0, 0, dst, work)
    elif kind == DC_A:
        call.run[SC_DS_OPTIMAL, DC_A](many, each, p, matrices, 0, 0, dst, work)
    else:
        call.run[SC_DS_OPTIMAL, DC_E](many, 8 * each, p, matrices, 0, 0, dst, work)


def optimality[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """optimality(fisher, criterion): a number for each matrix of a stack."""
    var who = String("design.optimality")
    var fisher = SensGiven(a, q, IA_JAC)
    var rank = fisher.x.rank()
    if rank < 2 or fisher.x.dims[rank - 1] != fisher.x.dims[rank - 2] or fisher.x.dims[rank - 1] < 1:
        raise sens_refused(who, "fisher is a matrix of a row and a column for each parameter, or a stack of them, got shape "
            + fn_shape_text(fisher.x.dims))
    var d = fisher.x.dims[rank - 1]
    var many = fisher.count() // (d * d)
    if many > SENS_MOST // ds_scratch(d):
        raise sens_refused(who, "the matrices hold more than 1073741823 numbers: ask fewer at a time")
    var shape = List[Int]()
    for k in range(rank - 2):  # small-loop(the stack's axes)
        shape.append(fisher.x.dims[k])
    var made = SensAnswer([String("value")], fisher.there)
    var call = CellCall[SensCells, DEVICE]()
    var matrices = call.given(fisher.x.address, fisher.count(), fisher.there)
    var dst = made.ask(call, 0, shape)
    _criterion(call, q[unsafe_offset=DQ_KIND], many, d, matrices, dst)
    made.end(call, result)


# ---------------------------------------------------------------- select


struct _Scores(Movable):
    """A launch set that scores `units` candidates: the ranges' numbers, made once."""
    var units: Int
    var most: Int
    var numbers: List[Int]
    var blocks: Int
    var of_best: Int

    def __init__[DEVICE: Bool](out self, mut call: CellCall[SensCells, DEVICE], own: _Selection, kind: Int, apart: Bool) raises:
        """`apart`: every place has a base of its own, k n units; else one base, n units."""
        self.units = own.k * own.n if apart else own.n
        self.most = opt_range(2 * ds_score_scratch(kind, own.r, own.d), self.units)
        self.numbers = List[Int]()
        var first = 0
        while first < self.units:  # driver-loop: over the ranges of a launch set (one unless it is huge)
            self.numbers.append(call.says([UInt64(first), UInt64(own.n), UInt64(own.d), UInt64(1 if own.again else 0), UInt64(1 if apart else 0),
                                           UInt64(own.k), UInt64(own.r)]))
            first += self.most
        self.blocks = sens_blocks(self.units)
        self.of_best = call.says([UInt64(self.units), UInt64(self.blocks), UInt64(own.k), UInt64(own.n), UInt64(own.d), UInt64(own.r),
                                  dw(own.tol)])

    def run[DEVICE: Bool, KIND: Int](self, call: CellCall[SensCells, DEVICE], own: _Selection, bases: Int, scores: Int, scratch: Int) raises:
        """Every unit's score, and behind them the best of each block."""
        var work = 4 * own.r * own.d * (own.d + own.r)
        if KIND != DC_D or own.r == 0:
            work = (64 if KIND == DC_E else 8) * own.d * own.d * own.d
        for part in range(len(self.numbers)):  # driver-loop: over the ranges of a launch set (one unless it is huge)
            call.run[SC_DS_SCORE, KIND](min(self.most, self.units - part * self.most), work + 16, self.numbers[part], bases, own.info, own.state,
                                        scores, scratch)
        call.run[SC_DS_BEST](self.blocks, 1024, self.of_best, 0, 0, 0, scores)


struct _Selection(ImplicitlyCopyable, Movable):
    """The arrays of one selection (sensitivity/cells_design.mojo A SELECTION), made once."""
    var n: Int
    var d: Int
    var k: Int
    #: a candidate's rows; 0: `info` holds each one's matrix
    var r: Int
    var info: Int
    var start: Int
    var state: Int
    var again: Bool
    var tol: Float64

    def __init__(out self, n: Int, d: Int, k: Int, r: Int, info: Int, start: Int, state: Int, again: Bool, tol: Float64):
        self.n = n
        self.d = d
        self.k = k
        self.r = r
        self.info = info
        self.start = start
        self.state = state
        self.again = again
        self.tol = tol

    def factored[DEVICE: Bool, KIND: Int](self, call: CellCall[SensCells, DEVICE], of_factor: Int, count: Int, bases: Int) raises:
        """What the scores beside each base read of it."""
        comptime if KIND != DC_E:
            call.run[SC_DS_FACTOR, KIND](count, 8 * self.d * self.d * self.d + 16, of_factor, 0, 0, 0, bases)

    def picks[DEVICE: Bool, KIND: Int](self, mut call: CellCall[SensCells, DEVICE], base: Int, count: Int) raises:
        """The next `count` places filled, one after another: each by the best candidate beside those before it."""
        if count < 1:
            return
        var d = self.d
        var scoring = _Scores(call, self, KIND, False)
        var scores = call.room(scoring.units + scoring.blocks)
        var scratch = call.room(scoring.most * ds_score_scratch(KIND, self.r, d))
        var of_factor = call.says([UInt64(d)])
        self.factored[DEVICE, KIND](call, of_factor, 1, base)
        for _ in range(count):  # driver-loop: over the places (each pick depends on those before it)
            scoring.run[DEVICE, KIND](call, self, base, scores, scratch)
            call.run[SC_DS_TAKE, KIND](1, scoring.blocks + 1024 + 8 * d * d * d, scoring.of_best, scores, self.info, 0, self.state, base)

    def rounds[DEVICE: Bool, KIND: Int](self, mut call: CellCall[SensCells, DEVICE], most: Int) raises:
        """At most `most` exchanges, the best of all k n each time, until none is for the better."""
        if most < 1:
            return
        var d = self.d
        var k = self.k
        var scoring = _Scores(call, self, KIND, True)
        var bases = call.room(k * ds_base(d))
        var scores = call.room(scoring.units + scoring.blocks)
        var scratch = call.room(scoring.most * ds_score_scratch(KIND, self.r, d))
        var work = call.room(ds_scratch(d))
        var of_bases = call.says([UInt64(k), UInt64(d), UInt64(self.r)])
        var of_factor = call.says([UInt64(d)])
        var going = call.room(1)
        var of_going = call.says([UInt64(ds_counts(k, self.n) + 3), UInt64(1)])
        var sums = (k * max(self.r, 1) + 64 * d) * d * d
        call.run[SC_DS_STAND, KIND](1, sums, scoring.of_best, 0, self.info, self.start, self.state, work)
        for turn in range(most):  # driver-loop: over the exchanges
            call.run[SC_DS_BASES](k * d * d, k * max(self.r, 1), of_bases, self.state, self.info, self.start, bases)
            self.factored[DEVICE, KIND](call, of_factor, k, bases)
            scoring.run[DEVICE, KIND](call, self, bases, scores, scratch)
            call.run[SC_DS_SWAP, KIND](1, scoring.blocks + 1024 + sums, scoring.of_best, scores, self.info, self.start, self.state, work)
            # (the read decides no number of the answer: a round that made no exchange leaves the same set, and so would every one left)
            if turn % _LOOK == _LOOK - 1 and turn < most - 1:
                call.run[SC_TAKE](1, 1, of_going, self.state, 0, 0, going)
                if call.home(going)[0] == 0.0:
                    break

    def whole[DEVICE: Bool, KIND: Int](self, mut call: CellCall[SensCells, DEVICE], first: Int, most: Int) raises:
        """The picks, the first `first` of them by log det, and the exchanges, by KIND."""
        var d = self.d
        var base = call.room(ds_base(d))
        call.run[SC_PUT](d * d, 1, call.says([UInt64(0)]), self.start, 0, 0, base)
        self.picks[DEVICE, DC_D](call, base, first)
        self.picks[DEVICE, KIND](call, base, self.k - first)
        self.rounds[DEVICE, KIND](call, most)


def _candidate_rows[DEVICE: Bool](mut call: CellCall[SensCells, DEVICE], a: FnIntPtr, q: FnIntPtr, given: _Derivatives[DEVICE], rows: Int,
                                  mut n: Int, mut each: Int, who: String) raises -> Int:
    """The rows with each candidate's side by side: n candidates of `each` observations. A program's values are a candidate each."""
    n = given.rows
    each = 1
    if a[unsafe_offset=IA_JAC] == 0:
        if q[unsafe_offset=DQ_CANDIDATES_GIVEN] != 0:
            raise sens_refused(who, "candidate_axis is an axis of jac; each value of func is a candidate of its own")
        return rows
    var jac = SensGiven(a, q, IA_JAC)
    var rank = jac.x.rank()
    var axis = q[unsafe_offset=IQ_AXIS]
    if axis < 0:
        axis += rank
    var own = 1 if axis == 0 else 0
    if q[unsafe_offset=DQ_CANDIDATES_GIVEN] != 0:
        own = q[unsafe_offset=DQ_CANDIDATES]
        if own < -rank or own >= rank or own == axis or own + rank == axis:
            raise sens_refused(who, "candidate_axis " + String(own) + " is none of jac's axes beside the parameters' " + String(axis)
                + ", got shape " + fn_shape_text(jac.x.dims))
        if own < 0:
            own += rank
    n = jac.x.dims[own]
    var before = 1
    var after = 1
    for k in range(rank):  # small-loop(jac's axes)
        if k == axis or k == own:
            continue
        if k < own:
            before *= jac.x.dims[k]
        else:
            after *= jac.x.dims[k]
    each = before * after
    if before == 1:
        return rows
    var turned = call.room(given.rows * given.d)
    var p = call.says([UInt64(before), UInt64(n), UInt64(after), UInt64(given.d)])
    call.run[SC_DS_TURN](given.rows * given.d, 2, p, rows, 0, 0, turned)
    return turned


def select[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """select(jac, k, sigma, ..): the places, the criterion, the matrix, the exchanges and whether they ended."""
    var who = String("design.select")
    if q[unsafe_offset=DQ_COUNT] == 0:  # (none given, too)
        raise sens_refused(who, "give k, how many measurements to take, 1 or more")
    var k = sens_whole(q, DQ_COUNT, 1, String("k"), who)
    var most = sens_whole(q, DQ_ROUNDS, 0, String("maxiter"), who)
    var tol = _share(f, DF_TOL, String("tol"), who)
    var ridge = _share(f, DF_RIDGE, String("ridge"), who)
    var again = q[unsafe_offset=DQ_AGAIN] != 0
    var kind = q[unsafe_offset=DQ_KIND]
    var call = CellCall[SensCells, DEVICE]()
    var given = _Derivatives[DEVICE](call, a, q, who)
    var d = given.d
    var prior = a[unsafe_offset=DA_PRIOR] != 0
    var rows = given.scaled(call, a, q, who, -1)
    var n = 0
    var each = 0
    rows = _candidate_rows(call, a, q, given, rows, n, each, who)
    if k > n and not again:
        raise sens_refused(who, "k is " + String(k) + " and there are " + String(n) + " candidates, each of which is taken once: give "
            + "replace=True to measure one again")
    if d > SENS_MOST // ds_base(d) or k > SENS_MOST // max(n + sens_blocks(n), ds_base(d)):
        raise sens_refused(who, String(k) + " places and " + String(n) + " candidates of " + String(d) + " parameters hold more than "
            + "2147483647 numbers: select among fewer candidates at a time")
    var there = given.there
    var before = 0
    if prior:
        var matrix = _matrix(a, q, DA_PRIOR, d, String("prior"), who)
        there = there or matrix.there
        before = call.given(matrix.x.address, d * d, matrix.there)
    # a candidate as its rows, or, of more rows than parameters, as its matrix: the smaller of the two
    var info = rows
    var r = each
    if each > d:
        var normal = _normal(call, n, each, d, d * d, who)
        normal.run[DEVICE, 0](call, rows, 0)
        info = normal.sums
        r = 0
    var nb = sens_blocks(n)
    var diagonal = call.room(d * nb)
    call.run[SC_DS_DIAGONAL](d * nb, min(n, 1024) * max(r, 1), call.says([UInt64(n), UInt64(d), UInt64(r), UInt64(nb)]), info, 0, 0, diagonal)
    if nb > 1:
        var parts = diagonal
        diagonal = call.room(d)
        call.run[SC_FOLD](d, nb, call.says([UInt64(nb)]), parts, 0, 0, diagonal)
    var start = call.room(d * d)
    var of_start = call.says([UInt64(n), UInt64(d), dw(ridge)])
    if prior:
        call.run[SC_DS_START, 1](d * d, 4, of_start, diagonal, before, 0, start)
    else:
        call.run[SC_DS_START, 0](d * d, 4, of_start, diagonal, 0, 0, start)
    var state = call.room(ds_state(k, n))
    call.run[SC_DS_CLEAR](ds_state(k, n), 1, 0, 0, 0, 0, state)
    var own = _Selection(n, d, k, r, info, start, state, again, tol)
    if kind == DC_A:
        own.whole[DEVICE, DC_A](call, 0, most)
    elif kind == DC_E:
        # the smallest eigenvalue of a set that sees fewer directions than there are parameters is 0 whatever the set: until then, without
        # a prior, the picks are log det's, and so is all of a set that can never see them
        if prior:
            own.whole[DEVICE, DC_E](call, 0, most)
        elif each < d and k < ceildiv(d, each):
            own.whole[DEVICE, DC_D](call, 0, most)
        else:
            own.whole[DEVICE, DC_E](call, min(k, ceildiv(d, each)), most)
    else:
        own.whole[DEVICE, DC_D](call, 0, most)
    var names: List[String] = [String("indices"), String("value"), String("fisher"), String("exchanges"), String("converged")]
    var made = SensAnswer(names^, there)
    call.run[SC_TAKE](k, 1, call.says([UInt64(0), UInt64(1)]), state, 0, 0, made.ask(call, 0, [k], True))
    var fisher = made.ask(call, 2, [d, d])
    var of_total = call.says([UInt64(k), UInt64(d), UInt64(r)])
    if prior:
        call.run[SC_DS_TOTAL, 1](d * d, k * max(r, 1), of_total, info, before, state, fisher)
    else:
        call.run[SC_DS_TOTAL, 0](d * d, k * max(r, 1), of_total, info, 0, state, fisher)
    var scalar = List[Int]()
    var value = made.ask(call, 1, scalar)
    _criterion(call, kind, 1, d, fisher, value)
    var counts = ds_counts(k, n)
    call.run[SC_TAKE](1, 1, call.says([UInt64(counts + 1), UInt64(1)]), state, 0, 0, made.ask(call, 3, scalar, True))
    call.run[SC_TAKE](1, 1, call.says([UInt64(counts + 2), UInt64(1)]), state, 0, 0, made.ask(call, 4, scalar, True))
    made.end(call, result)
    _ = given^  # (its program is read until the wait above)


# ---------------------------------------------------------------- the information gain


struct _Gain[DEVICE: Bool](Movable):
    """The arrays of a gain (sensitivity/cells_gain.mojo), and its two bounds' shares and sums made."""
    var designs: Int
    var s: Int
    var m: Int
    var k: Int
    var units: Int
    var errors: Int
    var there: Bool
    var p: Int
    var sigma: Int
    var pack: Int
    var scaled: Int
    var noise: Int
    var shares: Int
    var logs: Int

    def __init__(out self, mut call: CellCall[SensCells, Self.DEVICE], a: FnIntPtr, q: FnIntPtr, who: String) raises:
        var y = SensGiven(a, q, IA_JAC)
        var rank = y.x.rank()
        if rank < 2 or rank > 3 or y.count() < 1:
            raise sens_refused(who, "Y has an axis for the designs, one for the samples of the parameters and, where a design has more than one "
                + "observation, one for these; got shape " + fn_shape_text(y.x.dims))
        self.designs = y.x.dims[0]
        self.s = y.x.dims[1]
        self.m = y.x.dims[2] if rank == 3 else 1
        self.k = sens_whole(q, DQ_COUNT, 1, String("num_draws"), who)
        if self.k > SENS_MOST // (2 * self.m + 2) or self.designs * self.s > SENS_MOST // ((2 * self.m + 2) * self.k):
            raise sens_refused(who, String(self.k) + " draws of " + String(self.designs * self.s) + " samples hold more than 2147483647 numbers: "
                + "ask fewer designs at a time, or fewer draws")
        self.units = self.designs * self.s * self.k
        var sigma = SensGiven(a, q, IA_SIGMA)
        self.errors = sigma.count() if sigma.x.given() else 1
        if self.errors != 1 and self.errors != self.m:
            raise sens_refused(who, "sigma holds one standard deviation, or one for each of the " + String(self.m)
                + " observations of a design, got shape " + fn_shape_text(sigma.x.dims))
        var weights = SensGiven(a, q, DA_WEIGHTS)
        if weights.x.given() and (weights.x.rank() != 1 or weights.count() != self.s):
            raise sens_refused(who, "log_weights holds one number for each of the " + String(self.s) + " samples, got shape "
                + fn_shape_text(weights.x.dims))
        self.there = y.there or sigma.there or weights.there
        var seed = UInt64(q[unsafe_offset=DQ_SEED])
        if q[unsafe_offset=DQ_SEED_GIVEN] == 0:
            seed = seed_of_none(SEED_NONE_SAMPLER, String("mojolearn.sensitivity.") + who)
        self.p = call.says([UInt64(self.designs), UInt64(self.s), UInt64(self.m), UInt64(self.k), UInt64(self.errors), sens_key(seed, 0)])
        var predictions = call.given(y.x.address, y.count(), y.there)
        if sigma.x.given():
            self.sigma = call.given(sigma.x.address, self.errors, sigma.there)
        else:
            self.sigma = call.says([D64_ONE])
        self.pack = call.room(2 * self.s + self.designs)
        if weights.x.given():
            call.run[SC_EG_WEIGHTS, 1](1, 32 * self.s, self.p, call.given(weights.x.address, self.s, weights.there), 0, 0, self.pack)
        else:
            call.run[SC_EG_WEIGHTS, 0](1, 16 * self.s, self.p, 0, 0, 0, self.pack)
        self.scaled = call.room(y.count())
        call.run[SC_EG_SCALED](y.count(), 2, self.p, predictions, self.sigma, 0, self.scaled)
        self.noise = call.room(self.s * self.k * self.m)
        call.run[SC_EG_NOISE](self.s * self.k * self.m, 64, self.p, 0, 0, 0, self.noise)
        self.shares = call.room(2 * self.units)
        self.logs = call.room(2 * self.units)
        call.run[SC_EG_GAIN](self.units, self.s * (4 * self.m + 32), self.p, self.scaled, self.noise, self.pack, self.shares, self.logs)


def expected_information_gain[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """expected_information_gain(Y, sigma, log_weights, num_draws, seed): the lower and the upper bound, a number a design each."""
    var who = String("design.expected_information_gain")
    var call = CellCall[SensCells, DEVICE]()
    var run = _Gain[DEVICE](call, a, q, who)
    var made = SensAnswer([String("lower"), String("upper")], run.there)
    var sums = sens_sums(call, run.shares, 2 * run.designs, run.s * run.k, 0, UInt64(0), 0, who)
    made.take(call, 0, run.designs, sums, 0)
    made.take(call, 1, run.designs, sums, run.designs)
    made.end(call, result)


def _pulled[DEVICE: Bool, KIND: Int](mut call: CellCall[SensCells, DEVICE], run: _Gain[DEVICE], mut made: SensAnswer, y_shape: List[Int],
                                     of_sigma: Bool, of_weights: Bool, who: String) raises:
    """The gradients of bound KIND."""
    var s = run.s
    var m = run.m
    var each = s * (8 * m + 32)
    var own = call.room(2 * run.units * m)
    call.run[SC_EG_OWN, KIND](run.units, each, run.p, run.scaled, run.noise, run.pack, own, run.logs)
    var back = call.room(run.designs * s * (m + 1))
    call.run[SC_EG_BACK, KIND](run.designs * s, run.k * each, run.p, run.scaled, run.noise, run.pack, back, run.logs)
    call.run[SC_EG_TO_Y](run.designs * s * m, 2 * run.k, run.p, own, back, run.pack, made.ask(call, 0, y_shape), run.sigma)
    if of_sigma:
        var count = run.units * m
        var parts = call.room(count)
        call.run[SC_EG_TO_SIGMA](count, 4, run.p, own, run.sigma, run.pack, parts)
        made.take(call, 1, run.errors, sens_sums(call, parts, run.errors, count // run.errors, 0, UInt64(0), 0, who), 0)
    if of_weights:
        var lines = call.room(s * run.designs)
        call.run[SC_EG_TO_WEIGHTS, KIND](s * run.designs, run.k, run.p, run.shares, back, run.pack, lines)
        var slopes = sens_sums(call, lines, s, run.designs, 0, UInt64(0), 0, who)
        var whole = sens_sums(call, slopes, 1, s, 0, UInt64(0), 0, who)
        call.run[SC_EG_CENTRE](s, 2, run.p, slopes, whole, run.pack, made.ask(call, 2, [s]))


def gain_backward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """expected_information_gain_backward(Y, grad, sigma, log_weights, num_draws, seed, bound)."""
    var who = String("design.expected_information_gain_backward")
    var call = CellCall[SensCells, DEVICE]()
    var run = _Gain[DEVICE](call, a, q, who)
    var grad = SensGiven(a, q, DA_GRAD)
    if grad.x.rank() != 1 or grad.count() != run.designs:
        raise sens_refused(who, "grad holds one number for each of the " + String(run.designs) + " designs, got shape "
            + fn_shape_text(grad.x.dims))
    call.run[SC_PUT](run.designs, 1, call.says([UInt64(2 * run.s)]), call.given(grad.x.address, run.designs, grad.there), 0, 0, run.pack)
    var made = SensAnswer([String("grad_Y"), String("grad_sigma"), String("grad_log_weights")], run.there or grad.there)
    var predictions = SensGiven(a, q, IA_JAC)
    var shape = predictions.x.dims.copy()
    var of_sigma = a[unsafe_offset=IA_SIGMA] != 0
    var of_weights = a[unsafe_offset=DA_WEIGHTS] != 0
    if q[unsafe_offset=DQ_KIND] == 1:
        _pulled[DEVICE, 1](call, run, made, shape, of_sigma, of_weights, who)
    else:
        _pulled[DEVICE, 0](call, run, made, shape, of_sigma, of_weights, who)
    made.end(call, result)
