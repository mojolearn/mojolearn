# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE THREE-TERM RECURRENCE OF A LAW'S ORTHOGONAL POLYNOMIALS, p_(k+1) = (x - a_k) p_k - b_k p_(k-1) of the monic ones, once a
call and on the host: a few dozen numbers of a model's structure, by binary64 words, the same on every column.

IN CLOSED FORM (`_closed`), of a law with a shift and a scale and nothing else: the normal law's (Hermite), the uniform's (Legendre)
and the beta's (Jacobi), the exponential's, the gamma's, erlang's and chi2's (Laguerre), Poisson's (Charlier), the binomial's and
Bernoulli's (Krawtchouk), the negative binomial's and the geometric's (Meixner). The first three families' entries are
core/special_orth_d64.mojo's, those of the Gauss rules. Of loc + scale x: loc + scale a_k and scale^2 b_k.

OF ANY OTHER LAW (`_stieltjes`), Stieltjes' procedure over a discrete law that stands for it: a_k and b_k are quotients of the sums
of w x p_k^2 and w p_k^2. The points and weights are the nodes of the law's own integral over its probabilities
(core/dist_law_run.mojo LawMeans, what its mean and moments are made of), the rows of a table of points, or the whole numbers of a
discrete law, to where a tail is below 1e-18. A law whose tail leaves a moment that the polynomials need without a value is
refused.

A law of S points has S polynomials: b_S and all after it are 0. No state."""
from core.contin_d64 import CONT_EXPON, CONT_UNIFORM
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dgt, dle, dlt, dmul, dsub, dv, dw,
)
from core.dist_law_cell_words import DLC_EXP
from core.dist_law_run import GIVEN_LOWER, GIVEN_UPPER, LawMeans, LawRun, Spread, law_density, law_quantile
from core.dist_law_words import CW_S1, CW_WEIGHT, DL_POINTS, Law
from core.law_codes import (
    LAW_ERLANG, ST_BERNOULLI, ST_BETA, ST_BINOM, ST_CHI2, ST_GAMMA, ST_GEOM, ST_MORE, ST_NBINOM, ST_NORM, ST_POISSON,
)
from core.law_kinds import law_code
from core.native_descriptor_abi import NativeDescriptorCall
from core.special_orth_d64 import NODES_HERMITE, NODES_JACOBI, NODES_LAGUERRE, _diagonal, _square
from pce.words import Joint, pce_refused

#: a tail that no polynomial sees, and the most whole numbers of a discrete law
comptime _TAIL = Float64(1e-18)
comptime _MOST_POINTS = 1 << 20
#: the part of a sum its outermost nodes may be: above it the moment has no value
comptime _OUTER = Float64(1e-9)


struct Recurrence(Movable):
    """a_0 .. a_(count-1) and b_0 .. b_(count-1), b_0 the law's mass 1."""
    var one: List[UInt64]
    var two: List[UInt64]

    def __init__(out self, count: Int):
        self.one = List[UInt64](length=count, fill=D64_ZERO)
        self.two = List[UInt64](length=count, fill=D64_ZERO)
        self.two[0] = D64_ONE

    def end(mut self, points: Int):
        """The law has `points` points: nothing from there on."""
        for k in range(points, len(self.one)):  # small-loop(the degrees)
            self.one[k] = D64_ZERO
            self.two[k] = D64_ZERO


struct _Points(Movable):
    """A discrete law that stands for another; `whole`: its points are all of the law's; `of`: the component that each node of a law's
    integral is of (empty of a law of points)."""
    var x: List[UInt64]
    var w: List[UInt64]
    var whole: Bool
    var of: List[Int]

    def __init__(out self):
        self.x = List[UInt64]()
        self.w = List[UInt64]()
        self.whole = False
        self.of = List[Int]()


def _shape(words: List[UInt64], law: Law, k: Int) -> D64:
    """Shape parameter k of a law's first component."""
    return words[law.parts[0].at + CW_S1 + k]


def _closed(words: List[UInt64], law: Law, mut made: Recurrence) raises -> Bool:
    """The closed forms (module note), before the shift and the scale; False where there is none."""
    if len(law.parts) != 1 or not law.parts[0].plain() or law.parts[0].is_table():
        return False
    var base = law.parts[0].base
    var count = len(made.one)
    var s1 = _shape(words, law, 0)
    var s2 = _shape(words, law, 1)
    var gamma = base == ST_GAMMA or base == ST_CHI2 or base == law_code(LAW_ERLANG) or base == ST_MORE + CONT_EXPON
    var jacobi = base == ST_BETA or base == ST_MORE + CONT_UNIFORM
    if base == ST_NORM:
        for k in range(count):  # small-loop(the degrees)
            made.one[k] = _diagonal[NODES_HERMITE](k, D64_ONE, D64_ZERO)
            if k > 0:
                made.two[k] = _square[NODES_HERMITE](k, D64_ONE, D64_ZERO)
        return True
    if jacobi:  # on [0, 1]: x = (1 + t) / 2 of Jacobi's t, whose weight is (1 - t)^(b - 1) (1 + t)^(a - 1)
        var alpha = dsub(s2, D64_ONE) if base == ST_BETA else D64_ZERO
        var beta = dsub(s1, D64_ONE) if base == ST_BETA else D64_ZERO
        if not (dgt(alpha, dw(-1.0)) and dgt(beta, dw(-1.0))):
            raise pce_refused("the beta law's parameters must be positive")
        for k in range(count):  # small-loop(the degrees)
            made.one[k] = dmul(D64_HALF, dadd(D64_ONE, _diagonal[NODES_JACOBI](k, alpha, beta)))
            if k > 0:
                made.two[k] = dmul(dmul(D64_HALF, D64_HALF), _square[NODES_JACOBI](k, alpha, beta))
        return True
    if gamma:
        var shape = D64_ONE if base == ST_MORE + CONT_EXPON else (dmul(D64_HALF, s1) if base == ST_CHI2 else s1)
        var scale = D64_TWO if base == ST_CHI2 else D64_ONE
        if not dgt(shape, D64_ZERO):
            raise pce_refused("the gamma law's shape must be positive")
        var order = dsub(shape, D64_ONE)
        for k in range(count):  # small-loop(the degrees)
            made.one[k] = dmul(scale, _diagonal[NODES_LAGUERRE](k, order, D64_ZERO))
            if k > 0:
                made.two[k] = dmul(dmul(scale, scale), _square[NODES_LAGUERRE](k, order, D64_ZERO))
        return True
    if base == ST_POISSON:
        for k in range(count):  # small-loop(the degrees)
            made.one[k] = dadd(dfrom_int(k), s1)
            if k > 0:
                made.two[k] = dmul(dfrom_int(k), s1)
        return True
    if base == ST_BINOM or base == ST_BERNOULLI:
        var trials = s1 if base == ST_BINOM else D64_ONE
        var p = s2 if base == ST_BINOM else s1
        var other = dsub(D64_ONE, p)
        for k in range(count):  # small-loop(the degrees)
            var at = dfrom_int(k)
            made.one[k] = dadd(dmul(p, dsub(trials, at)), dmul(at, other))
            if k > 0:
                made.two[k] = dmul(dmul(dmul(at, p), other), dadd(dsub(trials, at), D64_ONE))
        if dlt(trials, dfrom_int(count)):
            made.end(Int(dv(trials)) + 1)
        return True
    if base == ST_NBINOM or base == ST_GEOM:
        var size = s1 if base == ST_NBINOM else D64_ONE
        var p = s2 if base == ST_NBINOM else s1
        var other = dsub(D64_ONE, p)
        var first = D64_ZERO if base == ST_NBINOM else D64_ONE  # (the geometric law counts from 1)
        for k in range(count):  # small-loop(the degrees)
            var at = dfrom_int(k)
            made.one[k] = dadd(first, ddiv(dadd(dmul(at, dadd(D64_ONE, other)), dmul(size, other)), p))
            if k > 0:
                made.two[k] = ddiv(dmul(dmul(at, dsub(dadd(at, size), D64_ONE)), other), dmul(p, p))
        return True
    return False


def _table_points(words: List[UInt64], law: Law) -> _Points:
    """The points of a table (its rows: the points, their masses, ..), through its one shift and scale."""
    var made = _Points()
    var load = law.parts[0].load_word()
    var rows = law.parts[0].load // 4
    var loc = D64_ZERO
    var scale = D64_ONE
    if len(law.parts[0].ops) > 0:
        loc = words[law.parts[0].op_word(0) + 1]
        scale = words[law.parts[0].op_word(0) + 2]
    for k in range(rows):  # small-loop(the points of a table)
        var weight = words[load + rows + k]
        if dgt(weight, D64_ZERO):
            made.x.append(dadd(loc, dmul(scale, words[load + k])))
            made.w.append(weight)
    made.whole = True
    return made^


def _whole_points(joint: Joint, d: Int, compute: NativeDescriptorCall) raises -> _Points:
    """The whole numbers of a discrete law between its two far tails, and their masses."""
    var tail: List[UInt64] = [dw(_TAIL)]
    var ends = List[UInt64](length=2, fill=D64_ZERO)
    var none = List[Int]()
    var run = LawRun()
    var law = joint.law(d)
    law.place = run.array_of(joint.laws[d])
    var at = run.array_of(tail)
    var low = law_quantile(run, law, Spread(1, none.copy()), at, GIVEN_LOWER)
    var high = law_quantile(run, law, Spread(1, none.copy()), at, GIVEN_UPPER)
    run.answer(low, Int(ends.unsafe_ptr()), 1)
    run.answer(high, Int(ends.unsafe_ptr()) + 8, 1)
    run.run(compute)
    _ = len(tail)  # read, and `ends` written, through their addresses by the run above
    var first = dv(ends[0])
    var last = dv(ends[1])
    if not (last >= first and last - first < Float64(_MOST_POINTS)):
        raise pce_refused("a discrete law of more than " + String(_MOST_POINTS) + " numbers, or without a quantile, has no expansion here")
    var count = Int(last - first) + 1
    var x = List[UInt64](capacity=count)
    for k in range(count):  # small-loop(the numbers of a discrete law)
        x.append(dw(first + Float64(k)))
    var w = List[UInt64](length=count, fill=D64_ZERO)
    var mass = LawRun()
    var again = joint.law(d)
    again.place = mass.array_of(joint.laws[d])
    var numbers = mass.array_of(x)
    var log = law_density(mass, again, Spread(count, none.copy()), numbers)
    var answer = mass.hold(count)
    mass.cell(DLC_EXP, count, log, answer)
    mass.answer_into(answer, w)
    mass.run(compute)
    # a number between two that the law has is none of its points; and the masses found are all there are
    var made = _Points()
    var total = D64_ZERO
    for k in range(count):  # small-loop(the numbers of a discrete law)
        if dgt(w[k], D64_ZERO):
            made.x.append(x[k])
            made.w.append(w[k])
            total = dadd(total, w[k])
    if not dle(dabs(dsub(total, D64_ONE)), dw(1e-9)):
        raise pce_refused("a discrete distribution whose values are not one apart has no expansion here as it is: give its values and "
                          + "their masses as one (mojolearn.stats.rv_discrete)")
    made.whole = True
    return made^


def _law_points(joint: Joint, d: Int, compute: NativeDescriptorCall) raises -> _Points:
    """The nodes of the law's integral over its probabilities, a component of a mixture after another, each with its weight."""
    var made = _Points()
    var run = LawRun()
    var law = joint.law(d)
    var shares = List[D64]()
    for k in range(len(law.parts)):  # small-loop(a mixture's components)
        shares.append(joint.laws[d][law.parts[k].at + CW_WEIGHT])
    law.place = run.array_of(joint.laws[d])
    var means = LawMeans(run, law^, True)
    var ends: List[Int] = [0]  # the components' nodes one behind another, in one run and two answers (a run has few)
    var numbers = List[Int]()
    var masses = List[Int]()
    for k in range(len(shares)):  # small-loop(a mixture's components)
        var nodes = means.component_nodes(run, k)
        numbers.append(nodes.numbers)
        masses.append(nodes.weights)
        ends.append(ends[k] + nodes.count)
    var all = ends[len(shares)]
    var to_x = run.hold(all)
    var to_w = run.hold(all)
    for k in range(len(shares)):  # small-loop(as above)
        run.copy_to(numbers[k], to_x + ends[k], ends[k + 1] - ends[k])
        run.copy_to(masses[k], to_w + ends[k], ends[k + 1] - ends[k])
    var x = List[UInt64](length=all, fill=D64_ZERO)
    var w = List[UInt64](length=all, fill=D64_ZERO)
    run.answer_into(to_x, x)
    run.answer_into(to_w, w)
    run.run(compute)
    for k in range(len(shares)):  # small-loop(a mixture's components)
        var total = D64_ZERO
        for q in range(ends[k], ends[k + 1]):  # small-loop(the nodes of one law)
            total = dadd(total, w[q])
        for q in range(ends[k], ends[k + 1]):  # small-loop(as above)
            var size = dabs(x[q])
            if dgt(w[q], D64_ZERO) and dlt(size, dw(1e150)):
                made.x.append(x[q])
                made.w.append(dmul(shares[k], ddiv(w[q], total)))
                made.of.append(k)
    return made^


def _stieltjes[KEPT: Bool = False](points: _Points, mut made: Recurrence, mut rows: List[List[UInt64]]) raises:
    """Stieltjes' procedure over the points. KEPT: `rows` gets the monic polynomials there, a row a degree (their gradient reads
    them)."""
    var n = len(points.x)
    var count = len(made.one)
    var below = List[UInt64](length=n, fill=D64_ZERO)
    var here = List[UInt64](length=n, fill=D64_ONE)
    var before = D64_ONE
    var least = 0
    var most = 0
    for q in range(n):  # small-loop(the points that stand for a law)
        least = q if dlt(points.x[q], points.x[least]) else least
        most = q if dgt(points.x[q], points.x[most]) else most
    for k in range(count):  # small-loop(the degrees: a chain)
        if points.whole and k >= n:
            made.end(n)
            return
        var norm = D64_ZERO
        var first = D64_ZERO
        for q in range(n):  # small-loop(the points that stand for a law)
            var each = dmul(points.w[q], dmul(here[q], here[q]))
            norm = dadd(norm, each)
            first = dadd(first, dmul(points.x[q], each))
        if not dgt(norm, D64_ZERO):
            made.end(k)
            return
        if not points.whole:
            var low = dmul(points.w[least], dmul(here[least], here[least]))
            var high = dmul(points.w[most], dmul(here[most], here[most]))
            if not dle(dadd(low, high), dmul(dw(_OUTER), norm)):
                raise pce_refused("a distribution has no moment of the order " + String(2 * k) + " that its polynomials need: truncate it "
                                  + "(mojolearn.stats.truncate) or lower the order")
        made.one[k] = ddiv(first, norm)
        if k > 0:
            made.two[k] = ddiv(norm, before)
        before = norm
        comptime if KEPT:
            rows.append(here.copy())
        for q in range(n):  # small-loop(the points that stand for a law)
            var fresh = dmul(dsub(points.x[q], made.one[k]), here[q])
            if k > 0:
                fresh = dsub(fresh, dmul(made.two[k], below[q]))
            below[q] = here[q]
            here[q] = fresh


def law_recurrence(joint: Joint, d: Int, count: Int, compute: NativeDescriptorCall) raises -> Recurrence:
    """The recurrence of variable d's law, `count` numbers of each kind."""
    var made = Recurrence(count)
    var law = joint.law(d)
    var none = List[List[UInt64]]()
    if _closed(joint.laws[d], law, made):
        if len(law.parts[0].ops) > 0:
            var loc = joint.laws[d][law.parts[0].op_word(0) + 1]
            var scale = joint.laws[d][law.parts[0].op_word(0) + 2]
            if deq(scale, D64_ZERO) or not dlt(dabs(scale), dw(1e150)) or not dlt(dabs(loc), dw(1e150)):
                raise pce_refused("a distribution's scale must be a number other than 0, and its shift finite")
            var square = dmul(scale, scale)
            for k in range(count):  # small-loop(the degrees)
                made.one[k] = dadd(loc, dmul(scale, made.one[k]))
                if k > 0:
                    made.two[k] = dmul(square, made.two[k])
    elif len(law.parts) == 1 and law.parts[0].base == DL_POINTS and law.parts[0].plain():
        _stieltjes(_table_points(joint.laws[d], law), made, none)
    elif law.discrete():
        _stieltjes(_whole_points(joint, d, compute), made, none)
    else:
        _stieltjes(_law_points(joint, d, compute), made, none)
    for k in range(count):  # small-loop(the degrees)
        if not dlt(dabs(made.one[k]), dw(1e300)) or not dlt(made.two[k], dw(1e300)) or dlt(made.two[k], D64_ZERO):
            raise pce_refused("a distribution's parameters are outside its domain: its polynomials are not finite")
    return made^
