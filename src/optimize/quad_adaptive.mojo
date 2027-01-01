# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ADAPTIVE INTEGRATIONS (lane w751: scipy.integrate's quad, nquad, quad_vec, cubature) and the rules applied once
(fixed_quad, qmc_quad), each written against a column (optimize/quad_column.mojo).

A ROUND evaluates every interval or box that waits, at every node of its rule, in one launch, and sums them in a
second; the driver reads one answer a cell and chooses the next cells. The host holds the intervals and their order,
never a value of the integrand.

NESTED INTEGRALS. The integral over x0 is a function of x1, x2, ..: a round of the integration over x1 asks for it at
all its nodes at once, so all of those inner integrations run side by side, their rounds shared, each with its own
intervals and stopping test (scipy runs them one after another: the same intervals, the same answers).

THE ROUNDING OF THE VALUES is float64's (usermodel/eval.mojo over 64-bit words): the default tolerances are met. quad
and quad_vec end at rounding by QUADPACK's and scipy's own tests; cubature, which has none in scipy, ends where its error
is under 10 eps (2.2e-15) times the integral of |f| and the tolerance asks for less than eps times it, and answers
'not_converged' there, as scipy does after its last cut.

THE HOST READS of a round: one a rule it uses (two at most: SUM_WORDS words an interval and output), whatever the
number of its intervals; the error sums are the driver's."""
from std.math import floor
from max.gpu.host import DeviceBuffer  # lane w1318: args that lie on the device
from core.d64_words import dcanon, dlog, dsqrt64, dv, dw
from core.host_parallel import host_parallelize
from optimize.quad_column import QUAD_MOST_VALUES, QuadColumn
from optimize.quad_rules import QuadRule, genz_malik_rule, gk_half, gk_rule, trapezoid_rule
from optimize.quad_weights import (
    CC_NODES, GK_NODES, WAVE_NODES, WEIGHT_CAUCHY, WEIGHT_COS, WEIGHT_NONE, WEIGHT_SIN, QuadWeight, WaveMoments,
    cc_cosines, cc_nodes, gk_nodes, quad_wave_row, quad_weight_block, quad_weight_checks, quad_weight_words,
)
from optimize.quad_words import (
    CELL_DIM, QC_ANSWER_QMC, QC_ANSWER_SCALED, QC_AT, QC_KEPT_WEIGHT, QR_PRODUCT, QUAD_KEPT_NODES, QUAD_PRODUCT_KEPT, QUAD_RUN, QC_LEGENDRE, QC_LOG_LIFT, QC_LOG_PEAK, QC_POINTS, QC_RUN, QC_SAMPLE, QC_SUM, QR_CELL, QR_ONES,
    QR_TABLE, QT_BOTH, QT_DOWN, QT_FOLD, QT_NONE, QT_UP, RUN_WORDS, SUM_WORDS, QuadArgs, quad_runs,
)
from optimize.quadpack import (
    QP_EPS, QP_HUGE, QP_TINY, QagState, QawState, QawfState, QuadPart, qp_difference_part, qp_gk_part, qp_mul,
)
from randstreams.qmc import QmcTable


@fieldwise_init
struct QuadProgram(ImplicitlyCopyable, Movable):
    """A lowered program among a column's plans: its place, the words one evaluation holds, its inputs' and its
    output's word counts."""

    var at: Int
    var slots: Int
    var inputs: Int
    var outputs: Int


@always_inline
def _infinite(x: Float64) -> Bool:
    return abs(x) > QP_HUGE


@fieldwise_init
struct RulePlace(ImplicitlyCopyable, Movable):
    """A rule among a column's work words."""

    var kind: Int
    var n: Int
    var n1: Int
    var d: Int
    var at: Int


def put_rule[C: QuadColumn](mut c: C, mut end: Int, var rule: QuadRule) raises -> RulePlace:
    """The rule behind the words a column keeps, whose end moves past it."""
    var place = RulePlace(rule.kind, rule.n, rule.n1, rule.d, end)
    var count = len(rule.words)
    c.room(end, end + count)
    var words = List[UInt64]()
    swap(words, rule.words)  # (a field leaves its struct by a swap, so the struct stays whole)
    c.put(end, words^)
    end += count
    comptime if QUAD_PRODUCT_KEPT:
        if place.kind == QR_PRODUCT and place.n <= QUAD_KEPT_NODES:
            c.room(end, end + 2 * place.n)
            c.run[QC_KEPT_WEIGHT](2 * place.n, 0, 6 * place.d,
                                  QuadArgs(i2=place.d, i4=place.n, i6=place.kind, i7=place.n1, i8=place.at))
            end += 2 * place.n
    return place


def cell_words(mut cells: List[UInt64], centre: Float64, half: Float64, shift: Float64, change: Int):
    cells.append(dw(centre))
    cells.append(dw(half))
    cells.append(dw(shift))
    cells.append(UInt64(change))


def _sums[C: QuadColumn](mut c: C, a: QuadArgs, count: Int) raises -> List[UInt64]:
    _sums_made(c, a, count)
    return c.take(a.i12, count * a.i5 * SUM_WORDS)


def _sums_made[C: QuadColumn](mut c: C, a: QuadArgs, count: Int) raises:
    """`_sums`' launches: the sums stay in the column's words, from a.i12 on."""
    var n = a.i4
    var outs = count * a.i5
    var runs = quad_runs(n)
    if runs > 1:
        c.run[QC_RUN](outs * runs, 0, 6 * (n // runs) * a.i2, a)
    c.run[QC_SUM](outs, 0, 6 * (n if runs == 1 else runs), a)


def quad_cells_sums[C: QuadColumn](mut c: C, end: Int, rule: RulePlace, program: QuadProgram, tail: Int,
                                   var cells: List[UInt64], var weights: List[UInt64]) raises -> List[UInt64]:
    """SUM_WORDS words a cell and output: the program at every node of every cell, summed. `end`: where the words the
    column keeps end; `weights`: the cells' own rule words (QR_CELL)."""
    var stride = CELL_DIM * rule.d + tail
    var count = len(cells) // stride
    var most = max(QUAD_MOST_VALUES // (rule.n * program.outputs), 1)
    if count <= most:
        return _part_sums(c, end, rule, program, tail, count, cells^, weights^)
    var answers = List[UInt64](capacity=count * program.outputs * SUM_WORDS)
    var own = len(weights) // count
    var first = 0
    while first < count:  # driver-loop: over the parts of a round of more values than are held at once
        var stop = min(first + most, count)
        var part = List[UInt64](capacity=(stop - first) * stride)
        part.extend(Span(cells)[first * stride : stop * stride])
        var part_weights = List[UInt64](capacity=(stop - first) * own)
        part_weights.extend(Span(weights)[first * own : stop * own])
        answers.extend(_part_sums(c, end, rule, program, tail, stop - first, part^, part_weights^))
        first = stop
    return answers^


def _part_sums[C: QuadColumn](mut c: C, end: Int, rule: RulePlace, program: QuadProgram, tail: Int, count: Int,
                              var cells: List[UInt64], var weights: List[UInt64]) raises -> List[UInt64]:
    var a = _part_put(c, end, rule, program, tail, count, cells^, weights^)
    c.run[QC_POINTS](count * rule.n, program.slots, 8 * program.slots, a)
    return _sums(c, a, count)


def _part_put[C: QuadColumn](mut c: C, end: Int, rule: RulePlace, program: QuadProgram, tail: Int, count: Int,
                             var cells: List[UInt64], var weights: List[UInt64]) raises -> QuadArgs:
    """The cells and their own rule words in the column, behind `end`, and the launch's integers: the sums' place is i12."""
    var n = rule.n
    var m = program.outputs
    var weights_at = end + len(cells)
    var values_at = weights_at + len(weights)
    var runs_at = values_at + count * n * m
    var runs = quad_runs(n)
    var sums_at = runs_at + (count * m * runs * RUN_WORDS if runs > 1 else 0)
    c.room(end, sums_at + count * m * SUM_WORDS)
    c.put(end, cells^)
    c.put(weights_at, weights^)
    return QuadArgs(end, values_at, rule.d, tail, n, m, rule.kind, rule.n1, rule.at, program.at, runs_at, weights_at,
                    sums_at)


def quad_values_sums[C: QuadColumn](mut c: C, end: Int, rule: RulePlace, var values: List[UInt64],
                                    var weights: List[UInt64]) raises -> List[UInt64]:
    """The same sums of values the driver has: the inner integrals at the nodes of an outer one. `weights`: the cells' own
    rule words (QR_CELL)."""
    var count = len(values) // rule.n
    var weights_at = end + len(values)
    var sums_at = weights_at + len(weights)
    c.room(end, sums_at + count * SUM_WORDS)
    c.put(end, values^)
    if len(weights) > 0:
        c.put(weights_at, weights^)
    return _sums(c, QuadArgs(0, end, 1, 0, rule.n, 1, rule.kind, rule.n1, rule.at, 0, 0, weights_at, sums_at), count)


def quad_program_at[C: QuadColumn](mut c: C, end: Int, program: QuadProgram, var inputs: List[UInt64]) raises -> List[UInt64]:
    """The program at rows of inputs given in full."""
    var count = len(inputs) // max(program.inputs, 1)
    var out_at = end + len(inputs)
    c.room(end, out_at + count * program.outputs)
    c.put(end, inputs^)
    c.run[QC_AT](count, program.slots, 8 * program.slots,
                 QuadArgs(i0=end, i1=out_at, i3=program.inputs, i5=program.outputs, i9=program.at))
    return c.take(out_at, count * program.outputs)


def gk_parts(sums: List[UInt64], half: List[Float64], which: List[Int], owner: List[Int], m: Int,
             mut parts: List[QuadPart]):
    """The Gauss-Kronrod answers of the intervals `which` of a round, at their places in it. `sums` holds m answers of
    the program an interval; with two, integration t is of answer t."""
    for k in range(len(half)):  # driver-loop: over a round's intervals
        var at = SUM_WORDS * (k * m + owner[which[k]] % m)
        parts[which[k]] = qp_gk_part(dv(sums[at]), dv(sums[at + 1]), dv(sums[at + 2]), dv(sums[at + 3]), half[k])


# ---------------------------------------------------------------- quad with a weight


struct WeightedRounds(Movable):
    """What the rounds of a weighted integral share: the program and its args, the weight, the two rules among the
    column's words, and the evaluations made for each of the program's answers (two of a complex integrand). Every
    integration of a call that is not done has its intervals in each round. `mirrored`: the program is read at -x."""

    var program: QuadProgram
    var args: List[UInt64]
    var weight: QuadWeight
    var mirrored: Bool
    var waves: WaveMoments
    var cc: RulePlace
    var gk: RulePlace
    var end: Int
    var neval: List[Int]
    # the round
    var ask: List[Float64]
    var owner: List[Int]
    var first: List[Int]

    def __init__(out self, program: QuadProgram, var args: List[UInt64], weight: QuadWeight, mirrored: Bool):
        self.program = program
        self.args = args^
        self.weight = weight
        self.mirrored = mirrored
        self.waves = WaveMoments(List[Float64]())
        self.cc = RulePlace(QR_CELL, CC_NODES, CC_NODES, 1, 0)
        self.gk = RulePlace(QR_CELL, GK_NODES, GK_NODES, 1, 0)
        self.end = 0
        self.neval = List[Int](length=program.outputs, fill=0)
        self.ask = List[Float64]()
        self.owner = List[Int]()
        self.first = List[Int]()

    def open[C: QuadColumn](mut self, mut c: C) raises:
        """The rules into the column's words; an oscillation's moments need one more rule, read back once."""
        if self.weight.wave():
            legendre_rule(c, WAVE_NODES)
            var words = c.take(0, 2 * WAVE_NODES)
            for k in range(len(words)):  # small-loop(the rule's 128 numbers)
                self.waves.nodes.append(dv(words[k]))
        var end = 0
        self.cc = put_rule(c, end, QuadRule(QR_CELL, CC_NODES, CC_NODES, 1, cc_nodes()))
        self.gk = put_rule(c, end, QuadRule(QR_CELL, GK_NODES, GK_NODES, 1, gk_nodes()))
        self.end = end

    def reuse(mut self, width: Float64, count: Int, moments: List[Float64], columns: Int):
        """scipy's wopts (lane w795): the moments of `count` halvings of a range of `width`, a column a halving of the
        25 rows, as an earlier call's infodict holds them (momcom, chebmo); they are not made again."""
        var turn = qp_mul(self.weight.p, qp_mul(0.5, width))
        for l in range(count):  # small-loop(the halvings)
            self.waves.turns.append(turn)
            for e in range(CC_NODES):  # admission: the 25 moments
                self.waves.rows.append(moments[e * columns + l])
            turn = qp_mul(0.5, turn)

    def clear(mut self):
        self.ask.clear()
        self.owner.clear()
        self.first.clear()

    def gather(mut self, asked: List[Float64], t: Int):
        """The intervals integration t asks for (none: it is done)."""
        self.first.append(len(self.owner))
        for k in range(len(asked) // 2):  # small-loop(its one or two intervals)
            self.ask.append(asked[2 * k])
            self.ask.append(asked[2 * k + 1])
            self.owner.append(t)

    def parts[C: QuadColumn](mut self, mut c: C, output: List[Int], mut measures: List[Float64]) raises -> List[QuadPart]:
        """The answers of the round's intervals, `output` the program's answer each integration is of; in `measures` the
        integral of |f| over each (an oscillation's: the mean of |f| by the rule's |weights|, times the length)."""
        var count = len(self.owner)
        var m = self.program.outputs
        var found = List[QuadPart](length=count, fill=QuadPart(0.0, 0.0, 0.0, 0.0))
        measures = List[Float64](length=count, fill=0.0)
        for turn in range(2):  # small-loop(the two rules)
            var rule = self.cc if turn == 0 else self.gk
            var cells = List[UInt64]()
            var weights = List[UInt64]()
            var which = List[Int]()
            var half = List[Float64]()
            for k in range(count):  # driver-loop: over a round's intervals
                var lo = self.ask[2 * k]
                var hi = self.ask[2 * k + 1]
                if self.weight.nodes(lo, hi) != rule.n:
                    continue
                which.append(k)
                var h = qp_mul(0.5, hi - lo)
                var centre = qp_mul(0.5, lo + hi)
                half.append(h)
                if self.mirrored:
                    cell_words(cells, -centre, -h, 0.0, QT_NONE)
                else:
                    cell_words(cells, centre, h, 0.0, QT_NONE)
                cells.extend(Span(self.args))
                weights.extend(quad_weight_words(self.weight, lo, hi, self.waves))
                self.neval[output[self.owner[k]]] += rule.n
            if len(which) == 0:
                continue
            if turn == 0 and self.weight.wave():
                for i in range(len(which)):  # driver-loop: over a round's intervals
                    var sum = Float64(0.0)
                    for j in range(rule.n):  # small-loop(the 25 weights)
                        sum += abs(dv(weights[(3 * i + 1) * rule.n + j]))
                    measures[which[i]] = qp_mul(2.0, half[i]) / sum
            var s = quad_cells_sums(c, self.end, rule, self.program, len(self.args), cells^, weights^)
            for i in range(len(which)):  # driver-loop: over a round's intervals
                var k = which[i]
                var at = SUM_WORDS * (i * m + output[self.owner[k]])
                if turn == 0:
                    found[k] = qp_difference_part(dv(s[at]), dv(s[at + 1]), dv(s[at + 2]))
                    measures[k] = qp_mul(measures[k], found[k].size)
                else:
                    found[k] = qp_gk_part(dv(s[at]), dv(s[at + 1]), dv(s[at + 2]), dv(s[at + 3]), half[i])
                    measures[k] = found[k].size
        return found^


def quad_weighted[C: QuadColumn](mut c: C, mut rounds: WeightedRounds, eps_abs: Float64, eps_rel: Float64,
                                 limit: Int) raises -> List[QawState]:
    """scipy's `quad` with weight 'cauchy' or 'alg*' over [weight.a, weight.b], one integration an answer of the
    program."""
    var w = rounds.weight
    var states = List[QawState]()
    var output = List[Int]()
    for e in range(rounds.program.outputs):  # small-loop(the program's one or two answers)
        states.append(QawState(w.a, w.b, w.kind == WEIGHT_CAUCHY, w.p, eps_abs, eps_rel, limit))
        output.append(e)
    var measures = List[Float64]()
    while True:  # driver-loop: over the rounds
        rounds.clear()
        for t in range(len(states)):  # small-loop(the integrations)
            rounds.gather(states[t].asked, t)
        if len(rounds.owner) == 0:
            return states^
        var parts = rounds.parts(c, output, measures)
        for t in range(len(states)):  # small-loop(the integrations)
            if not states[t].done:
                states[t].take(parts, rounds.first[t])


def quad_waves[C: QuadColumn](mut c: C, mut rounds: WeightedRounds, mut states: List[QagState],
                              output: List[Int]) raises:
    """Integrations of f times the oscillation, side by side until all are done; `output`: the program's answer each is
    of."""
    var measures = List[Float64]()
    while True:  # driver-loop: over the rounds
        rounds.clear()
        for t in range(len(states)):  # driver-loop: over the integrations
            rounds.gather(states[t].asked, t)
        if len(rounds.owner) == 0:
            return
        var parts = rounds.parts(c, output, measures)
        for t in range(len(states)):  # driver-loop: over the integrations
            if states[t].done:
                continue
            if not states[t].started:
                states[t].measure = measures[rounds.first[t]]
            states[t].take(parts, rounds.first[t])


#: The cycles integrated side by side: the first three are always needed, a later group is of four.
comptime _FIRST_CYCLES = 3
comptime _CYCLES = 4


def quad_fourier[C: QuadColumn](mut c: C, mut rounds: WeightedRounds, eps_abs: Float64, limit: Int,
                                limlst: Int) raises -> List[QawfState]:
    """scipy's `quad` with weight 'cos' or 'sin' from weight.a to infinity, one sum of cycles an answer of the program.
    A cycle integrated beside the last one needed is left out of the answer; its evaluations are counted."""
    var omega = rounds.weight.p
    var cycle = qp_mul(2.0 * floor(omega) + 1.0, 3.141592653589793) / omega
    var sums = List[QawfState]()
    for _ in range(rounds.program.outputs):  # small-loop(the program's one or two answers)
        sums.append(QawfState(eps_abs, limlst))
    var made = 0
    var group = _FIRST_CYCLES
    while made < limlst:  # driver-loop: over the groups of cycles
        var states = List[QagState]()
        var output = List[Int]()
        for e in range(len(sums)):  # small-loop(the program's one or two answers)
            if sums[e].done:
                continue
            for g in range(group):  # small-loop(the cycles of a group)
                var asked: List[Float64] = [rounds.weight.a + qp_mul(Float64(made + g), cycle),
                                            rounds.weight.a + qp_mul(Float64(made + g + 1), cycle)]
                states.append(QagState(asked^, False, sums[e].tolerance(g), 0.0, limit, True, omega))
                output.append(e)
        if len(states) == 0:
            break
        quad_waves(c, rounds, states, output)
        for t in range(len(states)):  # small-loop(the cycles of a group, in their order)
            if not sums[output[t]].done:
                sums[output[t]].take(states[t])
        made += group
        group = min(_CYCLES, limlst - made)
    return sums^


# ---------------------------------------------------------------- quad and nquad


@fieldwise_init
struct QuadLimit(ImplicitlyCopyable, Movable):
    """One end of the range of one variable: a number, or an output of a program. `form` LIMIT_LATER: the program reads
    the later variables, the outermost first (dblquad's and tplquad's); LIMIT_ALL: every variable, then args
    (nquad's)."""

    var form: Int
    var value: Float64
    var program: QuadProgram
    var output: Int


comptime LIMIT_NUMBER = 0
comptime LIMIT_LATER = 1
comptime LIMIT_ALL = 2


struct QuadOwn(Copyable, Movable):
    """One variable's own settings in nquad (lane w795: scipy's opts as a list): its tolerances, its limit, its break
    points, ascending, and its weight (WEIGHT_*) with wvar's numbers and limlst."""

    var eps_abs: Float64
    var eps_rel: Float64
    var limit: Int
    var points: List[Float64]
    var weight: Int
    var wvar: List[Float64]
    var limlst: Int

    def __init__(out self, eps_abs: Float64, eps_rel: Float64, limit: Int):
        self.eps_abs = eps_abs
        self.eps_rel = eps_rel
        self.limit = limit
        self.points = List[Float64]()
        self.weight = WEIGHT_NONE
        self.wvar = List[Float64]()
        self.limlst = 50


def _ask_weighted(weight: QuadWeight, asked: List[Float64], s: Int, mut which: List[List[Int]], mut first: List[Int],
                  mut owner: List[Int], mut ask: List[Float64]):
    """The intervals state s asks for, behind the round's others, each among those of its rule."""
    first.append(len(owner))
    for k in range(len(asked) // 2):  # small-loop(its one or two intervals)
        which[0 if weight.nodes(asked[2 * k], asked[2 * k + 1]) == CC_NODES else 1].append(len(owner))
        owner.append(s)
        ask.append(asked[2 * k])
        ask.append(asked[2 * k + 1])


struct WeightedLevel(Movable):
    """The integrations over a variable that has a weight, side by side (lane w1062): quad's, each over its own range. With
    'alg*' and 'cauchy' one QawState each (`poles`). With 'cos' and 'sin' a batch of QagStates (`waves`, `of` whose each
    is): one for a finite range, a group of cycles for one without an end, whose QawfState (`sums`) takes them in their
    order once the batch is done and asks for the next group."""

    var weights: List[QuadWeight]  # an integration
    var mirrored: List[Bool]       # the integrand is read at -x: from -inf to b is from -b to inf
    var sign: List[Float64]        # of the answer
    var endless: List[Bool]
    var result: List[Float64]
    var abserr: List[Float64]
    var codes: List[Int]
    var poles: List[QawState]
    var waves: List[QagState]
    var of: List[Int]
    var sums: List[QawfState]
    var limit: Int
    var limlst: Int
    var made: Int
    # the round: the intervals of each rule (0 Clenshaw and Curtis's, 1 Gauss and Kronrod's), the integrals of |f|
    var which: List[List[Int]]
    var measures: List[Float64]

    def __init__(out self, own: QuadOwn, lo: List[Float64], hi: List[Float64], where: String) raises:
        """quad's checks and first intervals for every range."""
        self.weights = List[QuadWeight]()
        self.mirrored = List[Bool]()
        self.sign = List[Float64]()
        self.endless = List[Bool]()
        self.result = List[Float64](length=len(lo), fill=0.0)
        self.abserr = List[Float64](length=len(lo), fill=0.0)
        self.codes = List[Int](length=len(lo), fill=0)
        self.poles = List[QawState]()
        self.waves = List[QagState]()
        self.of = List[Int]()
        self.sums = List[QawfState]()
        self.limit = own.limit
        self.limlst = own.limlst
        self.made = 0
        self.which = List[List[Int]]()
        self.which.append(List[Int]())
        self.which.append(List[Int]())
        self.measures = List[Float64]()
        var wave = own.weight == WEIGHT_COS or own.weight == WEIGHT_SIN
        for t in range(len(lo)):  # driver-loop: over the integrations of this level
            quad_weight_checks(where, own.weight, own.wvar, lo[t], hi[t], own.eps_abs, own.limit, 50, own.limlst)
            var a = min(lo[t], hi[t])
            var b = max(lo[t], hi[t])
            var turned = -1.0 if hi[t] < lo[t] else 1.0
            if not wave:
                self.weights.append(QuadWeight(own.weight, a, b, own.wvar[0],
                                               0.0 if own.weight == WEIGHT_CAUCHY else own.wvar[1]))
                self.mirrored.append(False)
                self.sign.append(turned)
                self.endless.append(False)
                self.poles.append(QawState(a, b, own.weight == WEIGHT_CAUCHY, own.wvar[0], own.eps_abs, own.eps_rel, own.limit))
                if a == b:  # scipy's answer without an evaluation
                    self.poles[t].done = True
                    self.poles[t].asked.clear()
                continue
            var omega = abs(own.wvar[0])
            var mirrored = _infinite(a) and a < 0.0 and a != b
            var endless = (mirrored or _infinite(b)) and a != b
            var start = -b if mirrored else a
            self.weights.append(QuadWeight(own.weight, start, start if endless else b, omega, 0.0))
            self.mirrored.append(mirrored)
            self.sign.append(-turned if own.weight == WEIGHT_SIN and (own.wvar[0] < 0.0) != mirrored else turned)
            self.endless.append(endless)
            self.sums.append(QawfState(own.eps_abs, own.limlst))
            if not endless or omega == 0.0:  # (sin(0) = 0: nothing; `QuadNest._open` makes cos(0) = 1 a plain integral)
                self.sums[t].done = True
            if not endless and a != b:
                var asked: List[Float64] = [a, b]
                self.waves.append(QagState(asked^, False, own.eps_abs, own.eps_rel, own.limit, True, omega))
                self.of.append(t)
        if wave:
            self._cycles(_FIRST_CYCLES)

    def _cycles(mut self, group: Int):
        """The next `group` cycles of every sum that is not done, into the batch."""
        for t in range(len(self.sums)):  # driver-loop: over the integrations of this level
            if self.sums[t].done:
                continue
            var omega = self.weights[t].p
            var cycle = qp_mul(2.0 * floor(omega) + 1.0, 3.141592653589793) / omega
            for g in range(group):  # small-loop(the cycles of a group)
                var asked: List[Float64] = [self.weights[t].a + qp_mul(Float64(self.made + g), cycle),
                                            self.weights[t].a + qp_mul(Float64(self.made + g + 1), cycle)]
                self.waves.append(QagState(asked^, False, self.sums[t].tolerance(g), 0.0, self.limit, True, omega))
                self.of.append(t)
        self.made += group

    def integration(self, o: Int) -> Int:
        """The integration that state o of the round is of."""
        return o if len(self.poles) > 0 else self.of[o]

    def gather(mut self, mut first: List[Int], mut owner: List[Int], mut ask: List[Float64]):
        """The intervals the states ask for, `owner` a state; none: every integration is done and has its answer."""
        self.which[0].clear()
        self.which[1].clear()
        for s in range(len(self.poles)):  # driver-loop: over the integrations of this level
            _ask_weighted(self.weights[s], self.poles[s].asked, s, self.which, first, owner, ask)
        while len(self.poles) == 0:  # driver-loop: over the batches that need no evaluation
            for s in range(len(self.waves)):  # driver-loop: over the batch
                _ask_weighted(self.weights[self.of[s]], self.waves[s].asked, s, self.which, first, owner, ask)
            if len(owner) > 0 or not self._next():
                break
            first.clear()

    def _next(mut self) -> Bool:
        """The batch is done: its answers taken, in order, and the next one opened; False: there is none."""
        for s in range(len(self.waves)):  # driver-loop: over the batch
            var t = self.of[s]
            if self.endless[t]:
                if not self.sums[t].done:
                    self.sums[t].take(self.waves[s])
                continue
            self.result[t] = self.waves[s].result
            self.abserr[t] = self.waves[s].abserr
            self.codes[t] = self.waves[s].ier
        self.waves.clear()
        self.of.clear()
        if self.made < self.limlst:
            self._cycles(min(_CYCLES, self.limlst - self.made))
        return len(self.waves) > 0

    def settle(mut self, parts: List[QuadPart], first: List[Int]) raises:
        """Each state takes its answers and chooses its next intervals."""
        var poles = List[QawState]()
        var waves = List[QagState]()
        var measures = List[Float64]()
        swap(poles, self.poles)  # (a task's words are the locals')
        swap(waves, self.waves)
        swap(measures, self.measures)
        var count = len(poles) + len(waves)

        def step(s: Int) {mut poles, mut waves, imm measures, imm parts, imm first}:
            if len(poles) > 0:
                if not poles[s].done:
                    poles[s].take(parts, first[s])
            elif not waves[s].done:
                if not waves[s].started:
                    waves[s].measure = measures[first[s]]
                waves[s].take(parts, first[s])

        host_parallelize(step, count, count * 2000)
        swap(poles, self.poles)
        swap(waves, self.waves)

    def finish(mut self):
        """Every integration's answer, error and code to `result`, `abserr` and `codes`."""
        for t in range(len(self.poles)):  # driver-loop: over the integrations of this level
            self.result[t] = self.poles[t].result
            self.abserr[t] = self.poles[t].abserr
            self.codes[t] = self.poles[t].ier
        for t in range(len(self.sums)):  # driver-loop: over the integrations of this level
            if self.endless[t]:
                self.result[t] = self.sums[t].result
                self.abserr[t] = self.sums[t].abserr
                self.codes[t] = self.sums[t].ier
        for t in range(len(self.result)):  # driver-loop: over the integrations of this level
            self.result[t] = qp_mul(self.sign[t], self.result[t])

    def nodes(self, turn: Int) -> List[Float64]:
        """The nodes of rule `turn`, in the order of its words."""
        var found = List[Float64]()
        if turn == 0:
            var cosines = cc_cosines()
            for j in range(CC_NODES):  # small-loop(the 25 nodes)
                found.append(cosines[j])
            return found^
        var half = gk_half(GK_NODES)
        for j in range(GK_NODES):  # small-loop(the 15 nodes)
            found.append(half[j] if j < 8 else -half[14 - j])
        return found^


struct QuadNest(Movable):
    """An integral over x0 (innermost) .. x_(d - 1): the integrand, the ends of each range, the tolerances of every
    level (`own`: each variable's own, x0's first; empty: the same for all), and what the integrations report. Over one
    variable the program may have two answers, a complex integrand's parts: an integration each, side by side."""

    var program: QuadProgram
    var ends: List[QuadLimit]  # 2 a variable
    var args: List[UInt64]
    var points: List[Float64]  # of the one variable of quad, sorted, inside the range
    var eps_abs: Float64
    var eps_rel: Float64
    var limit: Int
    var own: List[QuadOwn]
    var kept: Int
    var gk21: RulePlace
    var gk15: RulePlace
    var neval: List[Int]  # for each answer of the program
    var abserr: Float64
    var codes: Int  # a bit an error code met
    var cycle_codes: Int  # ... by a sum of cycles
    var points_ignored: Bool  # a weighted variable was given break points
    var last: List[QagState]  # the outermost integrations'
    var cc: RulePlace  # the rules of a weighted variable's intervals, and each variable's moments
    var gk: RulePlace
    var waves: List[WaveMoments]

    def __init__(out self, program: QuadProgram, var ends: List[QuadLimit], var args: List[UInt64], eps_abs: Float64,
                 eps_rel: Float64, limit: Int):
        self.program = program
        self.ends = ends^
        self.args = args^
        self.points = List[Float64]()
        self.eps_abs = eps_abs
        self.eps_rel = eps_rel
        self.limit = limit
        self.own = List[QuadOwn]()
        self.kept = 0
        self.gk21 = RulePlace(QR_TABLE, 21, 21, 1, 0)
        self.gk15 = RulePlace(QR_TABLE, 15, 15, 1, 0)
        self.neval = List[Int](length=program.outputs, fill=0)
        self.abserr = 0.0
        self.codes = 0
        self.cycle_codes = 0
        self.points_ignored = False
        self.last = List[QagState]()
        self.cc = RulePlace(QR_CELL, CC_NODES, CC_NODES, 1, 0)
        self.gk = RulePlace(QR_CELL, GK_NODES, GK_NODES, 1, 0)
        self.waves = List[WaveMoments]()

    def dims(self) -> Int:
        return len(self.ends) // 2

    def _weigh[C: QuadColumn](mut self, mut c: C) raises:
        """The rules of the weighted variables into the column's words, where there are any."""
        var some = False
        var wave = False
        for k in range(len(self.own)):  # small-loop(the variables)
            some = some or self.own[k].weight != WEIGHT_NONE
            wave = wave or self.own[k].weight == WEIGHT_COS or self.own[k].weight == WEIGHT_SIN
        if not some:
            return
        var nodes = List[Float64]()
        if wave:  # the rule that makes the moments, read back once
            legendre_rule(c, WAVE_NODES)
            var words = c.take(0, 2 * WAVE_NODES)
            for k in range(len(words)):  # small-loop(the rule's 128 numbers)
                nodes.append(dv(words[k]))
        for _ in range(len(self.own)):  # small-loop(the variables)
            self.waves.append(WaveMoments(nodes.copy()))
        self.cc = put_rule(c, self.kept, QuadRule(QR_CELL, CC_NODES, CC_NODES, 1, cc_nodes()))
        self.gk = put_rule(c, self.kept, QuadRule(QR_CELL, GK_NODES, GK_NODES, 1, gk_nodes()))

    def integrate[C: QuadColumn](mut self, mut c: C) raises -> List[Float64]:
        """The outermost integration, whose rounds wait for those of the integrations inside it: a stack of levels, the
        outermost first. One integral for each answer of the program."""
        self._weigh(c)
        self.gk21 = put_rule(c, self.kept, gk_rule(21, 1))
        self.gk15 = put_rule(c, self.kept, gk_rule(15, 1))
        var d = self.dims()
        var stack = List[QuadLevel](capacity=d)
        stack.append(self._open(c, d - 1, List[Float64](), self.program.outputs))
        while True:  # driver-loop: over the rounds of every level
            var k = len(stack) - 1
            stack[k].gather()
            if len(stack[k].owner) > 0:
                if stack[k].level > 0:  # the values are integrals over the variables inside
                    var inside = stack[k].inside()
                    var count = len(inside) // (d - stack[k].level)
                    stack.append(self._open(c, stack[k].level - 1, inside^, count))
                    continue
                var parts: List[QuadPart]
                if len(stack[k].weighted) == 0:
                    parts = self._leaf(c, stack[k])
                else:
                    parts = self._weighted(c, stack[k], List[Float64]())
                stack[k].settle(parts)
                continue
            var values = stack[k].values()
            if len(stack[k].weighted) > 0:
                ref own = stack[k].weighted[0]
                for t in range(stack[k].count):  # driver-loop: over the integrations of this level
                    self.abserr = max(self.abserr, own.abserr[t])
                    if own.endless[t]:
                        self.cycle_codes |= 1 << own.codes[t]
                    else:
                        self.codes |= 1 << own.codes[t]
            for t in range(len(stack[k].states)):  # driver-loop: over the integrations of this level
                self.abserr = max(self.abserr, stack[k].states[t].abserr)
                self.codes |= 1 << stack[k].states[t].ier
            if k == 0:
                swap(self.last, stack[0].states)
                return values^
            _ = stack.pop()
            var parts: List[QuadPart]
            if len(stack[k - 1].weighted) == 0:
                parts = self._outer(c, stack[k - 1], values)
            else:
                parts = self._weighted(c, stack[k - 1], values)
            stack[k - 1].settle(parts)

    def _end[C: QuadColumn](self, mut c: C, level: Int, side: Int, outer: List[Float64], count: Int) raises -> List[Float64]:
        """One end of the range of x_level for each of `count` choices of the later variables."""
        var own = self.ends[2 * level + side]
        if own.form == LIMIT_NUMBER:
            return List[Float64](length=count, fill=own.value)
        var later = self.dims() - 1 - level
        # nquad's program also takes this variable and those inside it, which have no value yet: it is asked with two
        # sets of stand-ins, and an end that differs between them depends on one. (Finite ones: a program answers all
        # its ranges in one array, where a NaN would reach every end through a product by 0.)
        var asked = 2 if own.form == LIMIT_ALL else 1
        var inputs = List[UInt64](capacity=asked * count * own.program.inputs)
        for turn in range(asked):  # small-loop(the stand-ins)
            for t in range(count):  # driver-loop: over the integrations of this level
                if own.form == LIMIT_LATER:
                    for k in range(later):  # small-loop(the later variables, outermost first)
                        inputs.append(dw(outer[t * later + later - 1 - k]))
                    continue
                for k in range(level + 1):  # small-loop(this variable and those inside it)
                    inputs.append(dw((0.38196601125 if turn == 0 else 0.7320508075688772) + 0.0625 * Float64(k)))
                for k in range(later):  # small-loop(the later variables)
                    inputs.append(dw(outer[t * later + k]))
                inputs.extend(Span(self.args))
        var words = quad_program_at(c, self.kept, own.program, inputs^)
        var width = own.program.outputs
        var ends = List[Float64](capacity=count)
        for t in range(count):  # driver-loop: over the integrations of this level
            var v = dv(words[t * width + own.output])
            if v != v:
                raise Error("ValueError: mojolearn.integrate: the range of variable " + String(level) + " is not a number")
            if asked == 2 and v != dv(words[(count + t) * width + own.output]):
                raise Error("ValueError: mojolearn.integrate: the range of variable " + String(level)
                            + " depends on that variable or on one inside it: it may depend on the later ones only")
            ends.append(v)
        return ends^

    def _open[C: QuadColumn](self, mut c: C, level: Int, var outer: List[Float64], count: Int) raises -> QuadLevel:
        """The integrations over x_level, one for each of `count` choices of the later variables (`outer`, x_(level + 1)
        first), each asking for its first interval."""
        var lo = self._end(c, level, 0, outer, count)
        var hi = self._end(c, level, 1, outer, count)
        if len(self.own) > 0:
            return self._open_own(level, outer^, count, lo, hi)
        var states = List[QagState](capacity=count)
        var change = List[Int](capacity=count)
        var shift = List[Float64](capacity=count)
        var sign = List[Float64](capacity=count)
        for t in range(count):  # driver-loop: over the integrations of this level
            var a = min(lo[t], hi[t])
            var b = max(lo[t], hi[t])
            sign.append(-1.0 if hi[t] < lo[t] else 1.0)
            var asked: List[Float64] = [a, b]
            var own = QT_NONE
            var from_ = Float64(0.0)
            if a != b and (_infinite(a) or _infinite(b)):
                asked = [0.0, 1.0]
                own = QT_FOLD
                if not _infinite(a):
                    own = QT_UP
                    from_ = a
                elif not _infinite(b):
                    own = QT_DOWN
                    from_ = b
            elif len(self.points) > 0:
                asked = [a]
                for k in range(len(self.points)):  # small-loop(quad's points)
                    asked.append(self.points[k])
                    asked.append(self.points[k])
                asked.append(b)
            change.append(own)
            shift.append(from_)
            states.append(QagState(asked^, len(self.points) > 0, self.eps_abs, self.eps_rel, self.limit))
            if a == b:  # scipy's answer without an evaluation
                states[t].done = True
                states[t].asked.clear()
        return QuadLevel(level, self.dims() - 1 - level, count, states^, outer^, change^, shift^, sign^)

    def _open_own(self, level: Int, var outer: List[Float64], count: Int, lo: List[Float64],
                  hi: List[Float64]) raises -> QuadLevel:
        """`_open` where every variable has settings of its own: x_level's tolerances and limit, and of its break points
        those inside each integration's range, as scipy's nquad hands them to quad."""
        ref mine = self.own[level]
        var states = List[QagState](capacity=count)
        var change = List[Int](capacity=count)
        var shift = List[Float64](capacity=count)
        var sign = List[Float64](capacity=count)
        var plain = mine.weight == WEIGHT_NONE
        if mine.weight == WEIGHT_COS and len(mine.wvar) == 1 and mine.wvar[0] == 0.0:  # cos(0) = 1: with an end at infinity the plain integral, as quad's
            for t in range(count):  # driver-loop: over the integrations of this level
                plain = plain or _infinite(lo[t]) or _infinite(hi[t])
            for t in range(count if plain else 0):  # driver-loop: over the integrations of this level
                quad_weight_checks("mojolearn.integrate.nquad", mine.weight, mine.wvar, lo[t], hi[t], mine.eps_abs, mine.limit, 50,
                                   mine.limlst)
        if not plain:
            var made = QuadLevel(level, self.dims() - 1 - level, count, states^, outer^, change^, shift^, sign^)
            made.weighted.append(WeightedLevel(mine, lo, hi, "mojolearn.integrate.nquad"))
            return made^
        for t in range(count):  # driver-loop: over the integrations of this level
            var a = min(lo[t], hi[t])
            var b = max(lo[t], hi[t])
            sign.append(-1.0 if hi[t] < lo[t] else 1.0)
            var asked = List[Float64]()
            var kind = QT_NONE
            var from_ = Float64(0.0)
            var cut = False
            if a != b and (_infinite(a) or _infinite(b)):
                if len(mine.points) > 0:
                    raise Error("ValueError: Infinity inputs cannot be used with break points.")
                asked.append(0.0)
                asked.append(1.0)
                kind = QT_FOLD
                if not _infinite(a):
                    kind = QT_UP
                    from_ = a
                elif not _infinite(b):
                    kind = QT_DOWN
                    from_ = b
            else:
                asked.append(a)
                for k in range(len(mine.points)):  # small-loop(the variable's points)
                    if mine.points[k] > a and mine.points[k] < b:
                        asked.append(mine.points[k])
                        asked.append(mine.points[k])
                        cut = True
                asked.append(b)
                if len(asked) // 2 > mine.limit:
                    raise Error("ValueError: Number of break points (" + String(len(asked) // 2 - 1)
                                + ") must be less than subinterval limit (" + String(mine.limit) + ")")
            change.append(kind)
            shift.append(from_)
            var relative = mine.eps_rel if mine.weight == WEIGHT_NONE or kind == QT_NONE else 0.0
            states.append(QagState(asked^, cut, mine.eps_abs, relative, mine.limit))
            if a == b:  # scipy's answer without an evaluation
                states[t].done = True
                states[t].asked.clear()
        return QuadLevel(level, self.dims() - 1 - level, count, states^, outer^, change^, shift^, sign^)

    def _weighted[C: QuadColumn](mut self, mut c: C, mut own: QuadLevel, found: List[Float64]) raises -> List[QuadPart]:
        """The answers of a round's intervals of a weighted variable's integrations, each by the rule of its weight
        (`WeightedRounds.parts`): of the program where the variable is x0, else of the integrals over the variables
        inside, `found` in the order `QuadLevel.inside` asked for them."""
        ref level = own.weighted[0]
        var answers = List[QuadPart](length=len(own.owner), fill=QuadPart(0.0, 0.0, 0.0, 0.0))
        var measures = List[Float64](length=len(own.owner), fill=0.0)
        var at = 0
        for turn in range(2):  # small-loop(the two rules)
            var rule = self.cc if turn == 0 else self.gk
            var count = len(level.which[turn])
            if count == 0:
                continue
            var half = List[Float64](capacity=count)
            var cells = List[UInt64](capacity=count * (CELL_DIM + own.later + len(self.args)))
            var kinds = List[QuadWeight](capacity=count)  # each interval's weight, its ends and its width's moments
            var ends = List[Float64](capacity=2 * count)
            var rows = List[Int](capacity=count)
            for i in range(count):  # driver-loop: over a round's intervals
                var k = level.which[turn][i]
                var t = level.integration(own.owner[k])
                var lo = own.ask[2 * k]
                var hi = own.ask[2 * k + 1]
                half.append(qp_mul(0.5, hi - lo))
                kinds.append(level.weights[t])
                ends.append(lo)
                ends.append(hi)
                rows.append(quad_wave_row(level.weights[t], lo, hi, self.waves[own.level]))
                if own.level > 0:
                    continue
                var side = -1.0 if level.mirrored[t] else 1.0
                cell_words(cells, qp_mul(side, qp_mul(0.5, lo + hi)), qp_mul(side, half[i]), 0.0, QT_NONE)
                for v in range(own.later):  # small-loop(the later variables)
                    cells.append(dw(own.outer[t * own.later + v]))
                cells.extend(Span(self.args))
                self.neval[0] += rule.n
            var weights = quad_weight_block(kinds, ends, rows, self.waves[own.level], rule.n)
            if turn == 0:  # an oscillation's |f|: the mean by the rule's |weights|, times the length
                for i in range(count):  # driver-loop: over a round's intervals
                    var sum = Float64(0.0)
                    for j in range(rule.n):  # small-loop(the 25 weights)
                        sum += abs(dv(weights[(3 * i + 1) * rule.n + j]))
                    measures[level.which[turn][i]] = qp_mul(2.0, half[i]) / sum
            var s: List[UInt64]
            if own.level == 0:
                s = quad_cells_sums(c, self.kept, rule, self.program, own.later + len(self.args), cells^, weights^)
            else:
                var values = List[UInt64](capacity=count * rule.n)
                for _ in range(count * rule.n):  # driver-loop: over the nodes' integrals
                    values.append(dw(found[at]))
                    at += 1
                s = quad_values_sums(c, self.kept, rule, values^, weights^)
            for i in range(count):  # driver-loop: over a round's intervals
                var k = level.which[turn][i]
                var from_ = SUM_WORDS * i
                if turn == 0:
                    answers[k] = qp_difference_part(dv(s[from_]), dv(s[from_ + 1]), dv(s[from_ + 2]))
                    measures[k] = qp_mul(measures[k], answers[k].size)
                else:
                    answers[k] = qp_gk_part(dv(s[from_]), dv(s[from_ + 1]), dv(s[from_ + 2]), dv(s[from_ + 3]), half[i])
                    measures[k] = answers[k].size
        swap(level.measures, measures)
        return answers^

    def _leaf[C: QuadColumn](mut self, mut c: C, own: QuadLevel) raises -> List[QuadPart]:
        """The answers of a round's intervals of the innermost integrations: the 21 node rule on a finite range, the 15
        node one on an infinite one."""
        var m = self.program.outputs
        var answers = List[QuadPart](length=len(own.owner), fill=QuadPart(0.0, 0.0, 0.0, 0.0))
        for turn in range(2):  # small-loop(the two rules)
            var rule = self.gk21 if turn == 0 else self.gk15
            ref which = own.which[turn]
            if len(which) == 0:
                continue
            var half = List[Float64](capacity=len(which))
            var cells = List[UInt64](capacity=len(which) * (CELL_DIM + own.later + len(self.args)))
            for i in range(len(which)):  # driver-loop: over a round's intervals
                var k = which[i]
                var t = own.owner[k]
                half.append(qp_mul(0.5, own.ask[2 * k + 1] - own.ask[2 * k]))
                cell_words(cells, qp_mul(0.5, own.ask[2 * k] + own.ask[2 * k + 1]), half[i], own.shift[t], own.change[t])
                for v in range(own.later):  # small-loop(the later variables)
                    cells.append(dw(own.outer[t * own.later + v]))
                cells.extend(Span(self.args))
                self.neval[t % m] += rule.n * (2 if own.change[t] == QT_FOLD else 1)
            gk_parts(quad_cells_sums(c, self.kept, rule, self.program, own.later + len(self.args), cells^,
                                     List[UInt64]()), half, which, own.owner, m, answers)
        return answers^

    def _outer[C: QuadColumn](self, mut c: C, own: QuadLevel, found: List[Float64]) raises -> List[QuadPart]:
        """The same answers when the values are the integrals over the variables inside, `found` in the order
        `QuadLevel.inside` asked for them (a weighted level's: `_weighted`)."""
        var answers = List[QuadPart](length=len(own.owner), fill=QuadPart(0.0, 0.0, 0.0, 0.0))
        var at = 0
        var node = 0
        for turn in range(2):  # small-loop(the two rules)
            var rule = self.gk21 if turn == 0 else self.gk15
            ref which = own.which[turn]
            if len(which) == 0:
                continue
            var half = List[Float64](capacity=len(which))
            var values = List[UInt64](capacity=len(which) * rule.n)
            for i in range(len(which)):  # driver-loop: over a round's intervals
                var k = which[i]
                half.append(qp_mul(0.5, own.ask[2 * k + 1] - own.ask[2 * k]))
                var fold = own.change[own.owner[k]] == QT_FOLD
                for _ in range(rule.n):  # small-loop(the rule's nodes)
                    var v = found[at]
                    at += 1
                    if fold:
                        v += found[at]
                        at += 1
                    values.append(dw(qp_mul(v, own.factor[node])))
                    node += 1
            gk_parts(quad_values_sums(c, self.kept, rule, values^, List[UInt64]()), half, which, own.owner, 1, answers)
        return answers^


struct QuadLevel(Movable):
    """The integrations over one variable that run side by side, and the intervals of their round."""

    var level: Int
    var later: Int  # the variables outside this one
    var count: Int
    var states: List[QagState]
    var outer: List[Float64]
    var change: List[Int]
    var shift: List[Float64]
    var sign: List[Float64]
    # the round: each integration's first interval, each interval's integration and ends, the intervals of each rule
    var first: List[Int]
    var owner: List[Int]
    var ask: List[Float64]
    var which: List[List[Int]]  # 0 the 21 node rule's, 1 the 15 node one's
    var factor: List[Float64]  # of the values at the nodes of an outer round
    var weighted: List[WeightedLevel]  # one where the variable has a weight, whose states these are then; else none

    def __init__(out self, level: Int, later: Int, count: Int, var states: List[QagState], var outer: List[Float64],
                 var change: List[Int], var shift: List[Float64], var sign: List[Float64]):
        self.level = level
        self.later = later
        self.count = count
        self.states = states^
        self.outer = outer^
        self.change = change^
        self.shift = shift^
        self.sign = sign^
        self.first = List[Int]()
        self.owner = List[Int]()
        self.ask = List[Float64]()
        self.which = List[List[Int]]()
        self.which.append(List[Int]())
        self.which.append(List[Int]())
        self.factor = List[Float64]()
        self.weighted = List[WeightedLevel]()

    def gather(mut self):
        """The intervals the integrations ask for (none: every one is done)."""
        self.first.clear()
        self.owner.clear()
        self.ask.clear()
        if len(self.weighted) > 0:
            self.weighted[0].gather(self.first, self.owner, self.ask)
            return
        self.which[0].clear()
        self.which[1].clear()
        for t in range(self.count):  # driver-loop: over the integrations of this level
            self.first.append(len(self.owner))
            for k in range(len(self.states[t].asked) // 2):  # small-loop(their one or two intervals, or the points')
                self.which[0 if self.change[t] == QT_NONE else 1].append(len(self.owner))
                self.owner.append(t)
                self.ask.append(self.states[t].asked[2 * k])
                self.ask.append(self.states[t].asked[2 * k + 1])

    def settle(mut self, parts: List[QuadPart]) raises:
        """Each integration takes its answers and chooses its next intervals."""
        if len(self.weighted) > 0:
            self.weighted[0].settle(parts, self.first)
            return
        var states = List[QagState]()
        var first = List[Int]()
        swap(states, self.states)  # (a task's words are the locals')
        swap(first, self.first)

        def step(t: Int) {mut states, imm parts, imm first}:
            if not states[t].done:
                states[t].take(parts, first[t])

        host_parallelize(step, self.count, self.count * 2000)
        swap(states, self.states)

    def values(mut self) -> List[Float64]:
        if len(self.weighted) > 0:
            self.weighted[0].finish()
            return self.weighted[0].result.copy()
        var v = List[Float64](capacity=self.count)
        for t in range(self.count):  # driver-loop: over the integrations of this level
            v.append(self.states[t].result * self.sign[t])
        return v^

    def inside(mut self) -> List[Float64]:
        """The integrations inside, one a node of the round's intervals (two on the whole line: x and -x): this variable,
        then the later ones."""
        var places = List[Float64]()
        if len(self.weighted) > 0:
            ref own = self.weighted[0]
            for turn in range(2):  # small-loop(the two rules)
                var nodes = own.nodes(turn)
                for i in range(len(own.which[turn])):  # driver-loop: over a round's intervals
                    var k = own.which[turn][i]
                    var t = own.integration(self.owner[k])
                    var side = -1.0 if own.mirrored[t] else 1.0
                    var centre = qp_mul(side, qp_mul(0.5, self.ask[2 * k] + self.ask[2 * k + 1]))
                    var half = qp_mul(side, qp_mul(0.5, self.ask[2 * k + 1] - self.ask[2 * k]))
                    for j in range(len(nodes)):  # small-loop(the rule's nodes)
                        places.append(centre + qp_mul(half, nodes[j]))
                        for v in range(self.later):  # small-loop(the later variables)
                            places.append(self.outer[t * self.later + v])
            return places^
        self.factor.clear()
        for turn in range(2):  # small-loop(the two rules)
            var n = 21 if turn == 0 else 15
            var table = gk_half(n)
            ref which = self.which[turn]
            for i in range(len(which)):  # driver-loop: over a round's intervals
                var k = which[i]
                var t = self.owner[k]
                var change = self.change[t]
                var centre = qp_mul(0.5, self.ask[2 * k] + self.ask[2 * k + 1])
                var half = qp_mul(0.5, self.ask[2 * k + 1] - self.ask[2 * k])
                for j in range(n):  # small-loop(the rule's nodes)
                    var u = centre + qp_mul(half, table[j] if j <= n // 2 else -table[n - 1 - j])
                    var x = u
                    var scale = Float64(1.0)
                    if change != QT_NONE:
                        x = (1.0 - u) / u
                        scale = 1.0 / u / u
                        if change == QT_UP:
                            x = self.shift[t] + x
                        elif change == QT_DOWN:
                            x = self.shift[t] - x
                    self.factor.append(scale)
                    for side in range(2 if change == QT_FOLD else 1):  # small-loop(x, and -x)
                        places.append(x if side == 0 else -x)
                        for v in range(self.later):  # small-loop(the later variables)
                            places.append(self.outer[t * self.later + v])
        return places^


# ---------------------------------------------------------------- quad_vec


comptime NORM_2 = 0
comptime NORM_MAX = 1
comptime QUAD_VEC_CONVERGED = 0
comptime QUAD_VEC_LIMIT = 1
comptime QUAD_VEC_ROUNDING = 2
comptime QUAD_VEC_VALUE = 3
#: The intervals one round halves at most (scipy's parallel_count).
comptime _TOGETHER = 128


struct QuadVecResult(Movable):
    var value: List[Float64]
    var error: Float64
    var status: Int
    var neval: Int
    var intervals: List[Float64]
    var integrals: List[Float64]
    var errors: List[Float64]

    def __init__(out self, m: Int):
        self.value = List[Float64](length=m, fill=0.0)
        self.error = 0.0
        self.status = QUAD_VEC_LIMIT
        self.neval = 0
        self.intervals = List[Float64]()
        self.integrals = List[Float64]()
        self.errors = List[Float64]()


def _norm(values: List[Float64], at: Int, m: Int, kind: Int) -> Float64:
    var v = Float64(0.0)
    if kind == NORM_MAX:
        for e in range(m):  # small-loop(the program's outputs)
            var x = abs(values[at + e])
            if x != x:
                return x
            v = max(v, x)
        return v
    for e in range(m):  # small-loop(the program's outputs)
        v += qp_mul(values[at + e], values[at + e])
    return dsqrt64(v)


struct _Heap(Movable):
    """The waiting regions, the largest error first (equal errors: the one made first)."""

    var ids: List[Int]

    def __init__(out self):
        self.ids = List[Int]()

    @staticmethod
    def _before(errors: List[Float64], i: Int, j: Int) -> Bool:
        if errors[i] == errors[j]:
            return i < j
        return errors[i] > errors[j]

    def push(mut self, errors: List[Float64], id: Int):
        self.ids.append(id)
        var k = len(self.ids) - 1
        while k > 0:  # driver-loop: over the heap's levels
            var up = (k - 1) // 2
            if not Self._before(errors, self.ids[k], self.ids[up]):
                break
            var held = self.ids[k]
            self.ids[k] = self.ids[up]
            self.ids[up] = held
            k = up

    def pop(mut self, errors: List[Float64]) -> Int:
        var top = self.ids[0]
        var last = self.ids.pop()
        var n = len(self.ids)
        if n == 0:
            return top
        self.ids[0] = last
        var k = 0
        while True:  # driver-loop: over the heap's levels
            var best = k
            for side in range(1, 3):  # small-loop(the two below)
                var under = 2 * k + side
                if under < n and Self._before(errors, self.ids[under], self.ids[best]):
                    best = under
            if best == k:
                break
            var held = self.ids[k]
            self.ids[k] = self.ids[best]
            self.ids[best] = held
            k = best
        return top


def quad_vec_run[C: QuadColumn](mut c: C, program: QuadProgram, args: List[UInt64], a_in: Float64, b_in: Float64,
                                eps_abs: Float64, eps_rel: Float64, norm: Int, limit: Int, points: List[Float64],
                                trapezoid: Bool, nodes: Int) raises -> QuadVecResult:
    """scipy's `quad_vec` with the rule of 21 or 15 Gauss-Kronrod nodes, or the trapezoid. The intervals of the largest
    errors, up to 128, are halved in one round."""
    var m = program.outputs
    var r = QuadVecResult(m)
    var a = a_in
    var b = b_in
    var change = QT_NONE
    var shift = Float64(0.0)
    var sign = Float64(1.0)
    var cuts = List[Float64]()
    if _infinite(a) or _infinite(b):
        if _infinite(a) and _infinite(b):
            change = QT_BOTH
            sign = -1.0 if b < a else 1.0
            cuts.append(0.0)
        else:
            shift = b if _infinite(a) else a
            var infinity = a if _infinite(a) else b
            change = QT_UP if infinity > 0.0 else QT_DOWN
            # (from a finite end to +inf, or from -inf to one, is the plain direction)
            sign = -1.0 if (infinity > 0.0) == _infinite(a) else 1.0
        for k in range(len(points)):  # small-loop(the points)
            var p = points[k]
            if change == QT_BOTH:
                cuts.append((-1.0 if p < 0.0 else 1.0) / (abs(p) + 1.0))
            else:
                var z = (p - shift if change == QT_UP else shift - p) + 1.0
                if z != 0.0:
                    cuts.append(1.0 / z)
        var same = a == b
        a = 1.0 if same else (-1.0 if change == QT_BOTH else 0.0)
        b = 1.0
    else:
        cuts = points.copy()
    var end = 0
    var rule = put_rule(c, end, trapezoid_rule() if trapezoid else gk_rule(nodes, 1))
    # the intervals: their ends, integrals and errors, in the order they were made
    var ends = List[Float64]()
    var areas = List[Float64]()
    var errors = List[Float64]()
    var ask = List[Float64]()
    var previous = a
    for _ in range(len(cuts)):  # small-loop(the points, ascending: the next above the last)
        var next = b
        for k in range(len(cuts)):  # small-loop(the points)
            if cuts[k] > previous and cuts[k] < next:
                next = cuts[k]
        if next == b:
            break
        ask.append(previous)
        ask.append(next)
        previous = next
    ask.append(previous)
    ask.append(b)
    var heap = _Heap()
    var total_error = Float64(0.0)
    var rounding = Float64(0.0)
    var halved = List[Int]()
    while True:  # driver-loop: over the rounds
        var count = len(ask) // 2
        var cells = List[UInt64](capacity=count * (CELL_DIM + len(args)))
        for k in range(count):  # driver-loop: over a round's intervals
            cell_words(cells, qp_mul(0.5, ask[2 * k] + ask[2 * k + 1]), qp_mul(0.5, ask[2 * k + 1] - ask[2 * k]), shift,
                       change)
            cells.extend(Span(args))
        var s = quad_cells_sums(c, end, rule, program, len(args), cells^, List[UInt64]())
        r.neval += count * rule.n
        for k in range(len(halved)):  # driver-loop: over the intervals halved
            var id = halved[k]
            for e in range(m):  # small-loop(the program's outputs)
                r.value[e] -= areas[id * m + e]
            total_error -= errors[id]
        var gap = List[Float64](length=m, fill=0.0)
        var spread = List[Float64](length=m, fill=0.0)
        var whole = List[Float64](length=m, fill=0.0)
        for k in range(count):  # driver-loop: over a round's intervals
            var h = qp_mul(0.5, ask[2 * k + 1] - ask[2 * k])
            for e in range(m):  # small-loop(the program's outputs)
                var at = SUM_WORDS * (k * m + e)
                var v = qp_mul(dv(s[at]), h)
                areas.append(v)
                r.value[e] += v
                gap[e] = qp_mul(dv(s[at]) - dv(s[at + 1]), h)
                whole[e] = qp_mul(dv(s[at + 2]), h)
                spread[e] = qp_mul(dv(s[at + 3]), h)
            var error = _norm(gap, 0, m, norm)
            var own = _norm(whole, 0, m, norm)
            var round_error: Float64
            if trapezoid:
                error = error / 3.0
                round_error = qp_mul(2e-16, own)
            else:
                var dabs_ = _norm(spread, 0, m, norm)
                if dabs_ != 0.0 and error != 0.0:
                    var ratio = qp_mul(200.0, error) / dabs_
                    error = qp_mul(dabs_, min(1.0, qp_mul(ratio, dsqrt64(ratio))))
                round_error = qp_mul(50.0 * QP_EPS, own)
                if round_error > QP_TINY:
                    error = max(error, round_error)
            errors.append(error)
            ends.append(ask[2 * k])
            ends.append(ask[2 * k + 1])
            total_error += error
            rounding += round_error
            heap.push(errors, len(errors) - 1)
        var asked = max(eps_abs, qp_mul(eps_rel, _norm(r.value, 0, m, norm))) / 8.0
        if len(halved) > 0:
            if len(heap.ids) >= 2:
                if total_error < asked:
                    r.status = QUAD_VEC_CONVERGED
                    break
                if total_error < rounding:
                    r.status = QUAD_VEC_ROUNDING
                    break
            if not (total_error <= QP_HUGE and rounding <= QP_HUGE):
                r.status = QUAD_VEC_VALUE
                break
        if len(heap.ids) >= limit:
            break
        ask.clear()
        halved.clear()
        var taken = Float64(0.0)
        while len(heap.ids) > 0 and len(halved) < _TOGETHER:  # driver-loop: over the intervals of the next round
            if len(halved) > 0 and taken > total_error - asked:
                break
            var id = heap.pop(errors)
            halved.append(id)
            taken += errors[id]
            var middle = qp_mul(0.5, ends[2 * id] + ends[2 * id + 1])
            ask.append(ends[2 * id])
            ask.append(middle)
            ask.append(middle)
            ask.append(ends[2 * id + 1])
    r.error = total_error + rounding
    for e in range(m):  # small-loop(the program's outputs)
        r.value[e] = r.value[e] * sign
    for k in range(len(heap.ids)):  # driver-loop: over the intervals left (PACK)
        var id = heap.ids[k]
        r.intervals.append(ends[2 * id])
        r.intervals.append(ends[2 * id + 1])
        r.errors.append(errors[id])
        for e in range(m):  # small-loop(the program's outputs)
            r.integrals.append(areas[id * m + e])
    return r^


# ---------------------------------------------------------------- cubature


comptime RULE_GK21 = 0
comptime RULE_GK15 = 1
comptime RULE_GENZ_MALIK = 2


struct CubatureResult(Movable):
    var value: List[Float64]
    var error: List[Float64]
    var converged: Bool
    var subdivisions: Int
    var low: List[Float64]
    var high: List[Float64]
    var estimates: List[Float64]
    var errors: List[Float64]

    def __init__(out self, m: Int):
        self.value = List[Float64](length=m, fill=0.0)
        self.error = List[Float64](length=m, fill=0.0)
        self.converged = True
        self.subdivisions = 0
        self.low = List[Float64]()
        self.high = List[Float64]()
        self.estimates = List[Float64]()
        self.errors = List[Float64]()


def _split_box(low: List[Float64], high: List[Float64], at: Int, cut: List[Float64], d: Int, along: Int,
               mut new_low: List[Float64], mut new_high: List[Float64]):
    """The parts of the box at[..] cut at `cut` along the dimensions of the bits `along`, the empty ones left out."""
    for part in range(1 << d):  # small-loop(the box's parts)
        if (part & ~along) != 0:
            continue
        var empty = False
        for i in range(d):  # small-loop(the dimensions)
            var upper = ((part >> (d - 1 - i)) & 1) != 0
            var cut_here = ((along >> (d - 1 - i)) & 1) != 0
            var lo = cut[i] if cut_here and upper else low[at + i]
            var hi = high[at + i] if upper or not cut_here else cut[i]
            empty = empty or lo == hi
        if empty:
            continue
        for i in range(d):  # small-loop(the dimensions)
            var upper = ((part >> (d - 1 - i)) & 1) != 0
            var cut_here = ((along >> (d - 1 - i)) & 1) != 0
            new_low.append(cut[i] if cut_here and upper else low[at + i])
            new_high.append(high[at + i] if upper or not cut_here else cut[i])


def cubature_run[C: QuadColumn](mut c: C, program: QuadProgram, args: List[UInt64], a: List[Float64], b: List[Float64],
                                which: Int, atol: Float64, rtol: Float64, most: Int,
                                points: List[Float64]) raises -> CubatureResult:
    """scipy's `cubature`: the box of the largest error is cut into its 2^d halves until every output's error is within
    atol + rtol |estimate|, or `most` cuts are made (negative: no limit). An integral of 0 with atol 0 asks for an error
    of 0: scipy cuts to its limit of 10000 and answers 'not_converged'; this answers so at once. An infinite range is
    changed as scipy documents it (the lower half line by b - (1 - t) / t), and a doubly infinite one is always cut at
    t = 0, where the change of variable is singular."""
    var d = len(a)
    var m = program.outputs
    var r = CubatureResult(m)
    var sign = Float64(1.0)
    var low = List[Float64](capacity=d)
    var high = List[Float64](capacity=d)
    var change = List[Int](capacity=d)
    var shift = List[Float64](capacity=d)
    var whole = 0  # the doubly infinite dimensions, a bit each
    for i in range(d):  # small-loop(the dimensions)
        if a[i] > b[i]:
            sign = -sign
        var lo = min(a[i], b[i])
        var hi = max(a[i], b[i])
        if _infinite(lo) and _infinite(hi) and lo != hi:
            low.append(-1.0)
            high.append(1.0)
            change.append(QT_BOTH)
            shift.append(0.0)
            whole |= 1 << (d - 1 - i)
        elif (_infinite(lo) or _infinite(hi)) and lo != hi:
            low.append(0.0)
            high.append(1.0)
            change.append(QT_UP if _infinite(hi) else QT_DOWN)
            shift.append(lo if _infinite(hi) else hi)
        else:
            low.append(lo)
            high.append(hi)
            change.append(QT_NONE)
            shift.append(0.0)
    if whole != 0:
        var next_low = List[Float64]()
        var next_high = List[Float64]()
        _split_box(low, high, 0, List[Float64](length=d, fill=0.0), d, whole, next_low, next_high)
        low = next_low^
        high = next_high^
    for p in range(len(points) // d):  # small-loop(the points)
        var cut = List[Float64](capacity=d)
        var finite = True
        for i in range(d):  # small-loop(the dimensions)
            var x = points[p * d + i]
            if change[i] == QT_BOTH:
                finite = finite and x != 0.0
                x = 0.0 if x == 0.0 else 1.0 / (x + (1.0 if x > 0.0 else -1.0))
            elif change[i] == QT_UP:
                x = 1.0 / (x - shift[i] + 1.0)
            elif change[i] == QT_DOWN:
                x = 1.0 / (shift[i] - x + 1.0)
            cut.append(x)
            finite = finite and not _infinite(x)
        if not finite:
            continue
        var next_low = List[Float64]()
        var next_high = List[Float64]()
        for k in range(len(low) // d):  # small-loop(the boxes so far)
            var inside = True
            var corner_low = True
            var corner_high = True
            for i in range(d):  # small-loop(the dimensions)
                inside = inside and low[k * d + i] <= cut[i] and cut[i] <= high[k * d + i]
                corner_low = corner_low and cut[i] == low[k * d + i]
                corner_high = corner_high and cut[i] == high[k * d + i]
            var along = (1 << d) - 1 if inside and not corner_low and not corner_high else 0
            _split_box(low, high, k * d, cut, d, along, next_low, next_high)
        low = next_low^
        high = next_high^
    var end = 0
    var rule = put_rule(c, end, genz_malik_rule(d) if which == RULE_GENZ_MALIK
                        else gk_rule(21 if which == RULE_GK21 else 15, d))
    var boxes_low = List[Float64]()
    var boxes_high = List[Float64]()
    var worst = List[Float64]()  # a box's largest error
    var sizes = List[Float64]()  # the integral of |f| over a box, one an output
    var size = List[Float64](length=m, fill=0.0)
    var heap = _Heap()
    if len(low) == 0:  # an empty range
        return r^
    while True:  # driver-loop: over the rounds
        var count = len(low) // d
        var cells = List[UInt64](capacity=count * (CELL_DIM * d + len(args)))
        var volume = List[Float64](capacity=count)
        for k in range(count):  # driver-loop: over a round's boxes
            var v = Float64(1.0)
            for i in range(d):  # small-loop(the dimensions)
                var half = qp_mul(0.5, high[k * d + i] - low[k * d + i])
                v = qp_mul(v, half)
                cell_words(cells, qp_mul(0.5, high[k * d + i] + low[k * d + i]), half, shift[i], change[i])
            cells.extend(Span(args))
            volume.append(v)
        var s = quad_cells_sums(c, end, rule, program, len(args), cells^, List[UInt64]())
        for k in range(count):  # driver-loop: over a round's boxes
            var top = Float64(0.0)
            for e in range(m):  # small-loop(the program's outputs)
                var at = SUM_WORDS * (k * m + e)
                var value = qp_mul(dv(s[at]), volume[k])
                var error = abs(qp_mul(dv(s[at]) - dv(s[at + 1]), volume[k]))
                var own = qp_mul(dv(s[at + 2]), volume[k])
                r.estimates.append(value)
                r.errors.append(error)
                sizes.append(own)
                r.value[e] += value
                r.error[e] += error
                size[e] += own
                if not (error <= top):
                    top = error
            worst.append(top)
            heap.push(worst, len(worst) - 1)
        boxes_low.extend(low^)
        boxes_high.extend(high^)
        low = List[Float64]()
        high = List[Float64]()
        var going = False
        var broken = False  # a value that is not finite: no cut mends it
        r.converged = True
        for e in range(m):  # small-loop(the program's outputs)
            var bound = atol + qp_mul(rtol, abs(r.value[e]))
            var met = r.error[e] <= bound
            r.converged = r.converged and met
            # (an error of the values' rounding that a tolerance under rounding asks to lower: no cut meets it, and the
            # box is not called met. Without a limit on the cuts the error alone decides: they would have no end)
            var least = most < 0 or bound < qp_mul(QP_EPS, size[e])
            going = going or not (met or (least and r.error[e] <= qp_mul(10.0 * QP_EPS, size[e])))
            broken = broken or not (abs(r.value[e]) <= QP_HUGE)
        if most >= 0 and r.subdivisions >= max(most, 1):  # scipy's last cut: 'not_converged' whatever it left
            r.converged = False
            break
        if broken or not going:
            break
        var id = heap.pop(worst)
        var cut = List[Float64](capacity=d)
        for i in range(d):  # small-loop(the dimensions)
            cut.append(qp_mul(0.5, boxes_low[id * d + i] + boxes_high[id * d + i]))
        _split_box(boxes_low, boxes_high, id * d, cut, d, (1 << d) - 1, low, high)
        for e in range(m):  # small-loop(the program's outputs)
            r.value[e] -= r.estimates[id * m + e]
            r.error[e] -= r.errors[id * m + e]
            size[e] -= sizes[id * m + e]
        r.subdivisions += 1
    for e in range(m):  # small-loop(the program's outputs)
        r.value[e] = r.value[e] * sign
    var estimates = List[Float64](capacity=len(heap.ids) * m)
    var errors = List[Float64](capacity=len(heap.ids) * m)
    for k in range(len(heap.ids)):  # driver-loop: over the boxes left (PACK)
        var id = heap.ids[k]
        for i in range(d):  # small-loop(the dimensions)
            r.low.append(boxes_low[id * d + i])
            r.high.append(boxes_high[id * d + i])
        for e in range(m):  # small-loop(the program's outputs)
            estimates.append(r.estimates[id * m + e])
            errors.append(r.errors[id * m + e])
    r.estimates = estimates^
    r.errors = errors^
    return r^


# ---------------------------------------------------------------- the rules applied once


def legendre_rule[C: QuadColumn](mut c: C, n: Int) raises:
    """The Gauss-Legendre rule of n nodes at the head of the column's words: n nodes ascending, then n weights."""
    c.room(0, 2 * n)
    c.run[QC_LEGENDRE](n, 0, 40 * n, QuadArgs(i0=n, i1=0, i2=n))


def _fixed_cell[C: QuadColumn](mut c: C, args: List[UInt64], a: Float64, b: Float64, n: Int) raises -> List[UInt64]:
    """The rule of n points in the column, and the one cell of fixed_quad: [a, b] and args' numbers."""
    legendre_rule(c, n)
    c.room(2 * n, 3 * n)
    c.put(2 * n, List[UInt64](length=n, fill=UInt64(0)))  # no lower rule
    var cells = List[UInt64](capacity=CELL_DIM + len(args))
    cell_words(cells, qp_mul(0.5, a + b), qp_mul(0.5, b - a), 0.0, QT_NONE)
    cells.extend(Span(args))
    return cells^


def fixed_quad_there[C: QuadColumn](mut c: C, program: QuadProgram, args: List[UInt64], lent: List[DeviceBuffer[DType.uint64]],
                                    a: Float64, b: Float64, n: Int) raises -> Int:
    """`fixed_quad_run` for a call whose answer stays on the device (lane w1318): the same launches, then each output's sum times
    half the range by one more; where the answers stand in the column's words. `lent`: args' numbers where they lie (one
    buffer; `args` then holds as many zeros), else none."""
    var cells = _fixed_cell(c, args, a, b, n)
    var end = 3 * n
    var q = _part_put(c, end, RulePlace(QR_TABLE, n, n, 1, 0), program, len(args), 1, cells^, List[UInt64]())
    for k in range(len(lent)):  # small-loop(none or one array)
        c.put_device(end + CELL_DIM, lent[k], len(args))
    c.run[QC_POINTS](n, program.slots, 8 * program.slots, q)
    _sums_made(c, q, 1)
    var at = q.i12 + program.outputs * SUM_WORDS
    c.room(at, at + program.outputs)
    c.run[QC_ANSWER_SCALED](program.outputs, 0, 4, QuadArgs(q.i12, end + 1, at))  # (word 1 of the cell: half its width)
    return at


def fixed_quad_run[C: QuadColumn](mut c: C, program: QuadProgram, args: List[UInt64], a: Float64, b: Float64,
                                  n: Int) raises -> List[Float64]:
    var cells = _fixed_cell(c, args, a, b, n)
    var half = qp_mul(0.5, b - a)
    var s = quad_cells_sums(c, 3 * n, RulePlace(QR_TABLE, n, n, 1, 0), program, len(args), cells^, List[UInt64]())
    var values = List[Float64](capacity=program.outputs)
    for e in range(program.outputs):  # small-loop(the program's outputs)
        values.append(dv(dcanon(dw(qp_mul(dv(s[SUM_WORDS * e]), half)))))
    return values^


def _over_peaks[C: QuadColumn](mut c: C, values_at: Int, tops_at: Int, n: Int, runs: Int,
                               mut peaks: List[Float64]) raises:
    """Every value v of len(peaks) estimates (n values each) made exp(v - the estimate's largest); the largest ones into
    `peaks` (0 for one that is not finite: the exponential then says 0, infinity or NaN by itself)."""
    var count = len(peaks)
    var q = QuadArgs(values_at, tops_at, tops_at + count * runs, 0, n)
    c.run[QC_LOG_PEAK](count * runs, 0, n // runs + 1, q)
    var tops = c.take(tops_at, count * runs)
    var words = List[UInt64](capacity=count)
    for k in range(count):  # driver-loop: over the estimates
        var most = dv(tops[k * runs])
        for r in range(1, runs):  # driver-loop: over an estimate's runs (one a thousand values)
            var v = dv(tops[k * runs + r])
            if v > most or v != v:
                most = v
        peaks[k] = most if abs(most) <= QP_HUGE else 0.0
        words.append(dw(peaks[k]))
    c.put(tops_at + count * runs, words^)
    c.run[QC_LOG_LIFT](count * n, 0, 40, q)


def _qmc_box(a: List[Float64], b: List[Float64]) -> List[UInt64]:
    """The box as a sample reads it: the lower ends, then the widths."""
    var box = List[UInt64](capacity=2 * len(a))
    for i in range(len(a)):  # small-loop(the variables)
        box.append(dw(a[i]))
    for i in range(len(a)):  # small-loop(the variables)
        box.append(dw(b[i] - a[i]))
    return box^


def _qmc_part[C: QuadColumn](mut c: C, program: QuadProgram, box: List[UInt64], tables: List[QmcTable], at: Int, count: Int,
                             first: Int, n: Int, log: Bool, behind: Int, mut peaks: List[Float64]) raises -> QuadArgs:
    """Estimates at .. at + count - 1: their points and the program's values there, of logarithms over each estimate's largest
    (`peaks`); the integers of the sums' launches. `behind`: words the caller adds after all of them (`qmc_there`)."""
    var d = len(box) // 2
    for k in range(count):  # driver-loop: over the estimates' sequences
        c.sample(tables[at + k], first if at + k == 0 else 0, n, k * n, count * n)
    var values_at = 2 * d
    var runs = quad_runs(n)
    var runs_at = values_at + count * n
    var sums_at = runs_at + (count * runs * RUN_WORDS if runs > 1 else 0)
    var tops_at = sums_at + count * SUM_WORDS  # `log`: the runs' largest values, then the estimates'
    c.room(0, tops_at + (count * (runs + 1) if log else 0) + behind)
    c.put(0, box.copy())
    var q = QuadArgs(0, values_at, d, 0, n, 1, QR_ONES, 0, 0, program.at, runs_at, 0, sums_at)
    c.run[QC_SAMPLE](count * n, program.slots, 8 * program.slots, q)
    if log:
        _over_peaks(c, values_at, tops_at, n, runs, peaks)
    q.i2 = 1
    return q


def qmc_there_fits(estimates: Int, n: Int, d: Int) -> Bool:
    """Whether `qmc_there` serves a call: its estimates are one run of a sum and are held at once."""
    return estimates <= QUAD_RUN and estimates <= max(QUAD_MOST_VALUES // (n * d), 1)


def qmc_there[C: QuadColumn](mut c: C, program: QuadProgram, a: List[Float64], b: List[Float64], tables: List[QmcTable],
                             first: Int, n: Int, log: Bool, volume: Float64, negative: Bool) raises -> Int:
    """qmc_quad for a call whose answers stay on the device (lane w1318): `qmc_estimates`' launches over every estimate, then their
    mean and its standard error by one more (optimize/quad_answer_cells.mojo `answer_qmc_unit`); where the three words stand:
    the integral, its imaginary part, the error. With `log` the host still reads a word a run of the values, their largest."""
    var estimates = len(tables)
    var peaks = List[Float64](length=estimates if log else 0, fill=0.0)
    var q = _qmc_part(c, program, _qmc_box(a, b), tables, 0, estimates, first, n, log, 4, peaks)
    var tops_at = q.i12 + estimates * SUM_WORDS
    var runs = quad_runs(n)
    var volume_at = tops_at + (estimates * (runs + 1) if log else 0)
    c.put(volume_at, List[UInt64](length=1, fill=dw(volume)))
    _sums_made(c, q, estimates)
    c.run[QC_ANSWER_QMC](1, 0, 60 * estimates, QuadArgs(q.i12, estimates, volume_at + 1, n, 1 if log else 0,
                                                        tops_at + estimates * runs, volume_at, 1 if negative else 0))
    return volume_at + 1


def qmc_estimates[C: QuadColumn](mut c: C, program: QuadProgram, a: List[Float64], b: List[Float64],
                                 tables: List[QmcTable], first: Int, n: Int, log: Bool) raises -> List[Float64]:
    """The mean value of the program over [a, b] by each sequence: its points first .. first + n - 1 for the first one,
    0 .. n - 1 for the others. `log`: the program answers the integrand's logarithm, and so does this its mean's (lane
    w787: scipy's logsumexp, each estimate's values taken over their largest)."""
    var d = len(a)
    var estimates = len(tables)
    var box = _qmc_box(a, b)
    var values = List[Float64](capacity=estimates)
    var together = max(min(QUAD_MOST_VALUES // (n * d), estimates), 1)
    var at = 0
    while at < estimates:  # driver-loop: over the parts of the estimates (one unless the samples are huge)
        var count = min(together, estimates - at)
        var peaks = List[Float64](length=count if log else 0, fill=0.0)
        var q = _qmc_part(c, program, box, tables, at, count, first, n, log, 0, peaks)
        var s = _sums(c, q, count)
        for k in range(count):  # driver-loop: over the estimates
            values.append(dv(s[SUM_WORDS * k]) / Float64(n))
        for k in range(len(peaks)):  # driver-loop: over the estimates, with `log` alone
            values[at + k] = dv(dlog(dw(values[at + k]))) + peaks[k]
        at += count
    return values^
