# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""optimize.minimize_robust OVER MORE SCENARIOS THAN A QUADRATIC PROGRAM TAKES (lane w1432): which of them its rows are written for.

A scenario is a row of the problem (optimize/robust_program.mojo) where f_s - t <= 0, f_s - t <= e_s or c + g_s + w_s >= 0 has to hold. A problem with some
of the rows left out, and with them their own e_s or w_s, which are then 0, allows every point the whole one does and has no larger value there: where its
solution breaks no row that was left out it is the whole problem's. So the rows are written for a SET of at most ROBUST_MOST scenarios of f and as many of g;
after each solve every scenario is evaluated at the solution, the ones it breaks the most join, and the problem is solved again, from there, until
none is broken by more than a share tol of the value (`grow`). Where a set is full, the scenarios that are clear of their rows leave it.

THE EVALUATIONS are launches over all scenarios of ROBUST_UNITS units (optimize/robust_body.mojo), each of which answers the one it found broken the most:
4 words a unit come home a round, and no scenario's value does.

A TAIL (the conditional value at risk) is bounded below only while its set holds the (1 - level) S scenarios it is the mean of, and no set can hold
more than ROBUST_MOST: refused in words before the first solve.

State: none. Unsafe memory operations: none but the run's own words."""
from std.math import ceil
from checks.numerics import _nd_inf
from optimize.robust_body import (
    RQ_COUNT, RQ_F, RQ_G, RQ_LEN, RQ_MEMBERS, RQ_MOST, RQ_N, RQ_P, RQ_POINT, RQ_SCENARIOS, RQ_UNITS, RS_WORDS,
)
from optimize.robust_program import ROBUST_MOST
from optimize.search_cells import SU_ROBUST_MEMBER, SU_ROBUST_SCAN
from optimize.search_request import plan_slots
from optimize.search_run import SearchRun

#: the most units of a launch over the scenarios
comptime ROBUST_UNITS = 1024
#: the scenarios that join a set in one round, and the ones a set begins with beside its tail
comptime ROBUST_JOIN = 64
#: the solves of one call
comptime ROBUST_ROUNDS = 64
comptime _EPS = Float32(4.7683716e-07)  # four units in the last place of 1


def robust_tail(mass: Float64, count: Int, name: String, where: String) raises -> Int:
    """The scenarios a tail of `mass` of them needs in its set; refused in words where none can hold them."""
    var need = Int(ceil(mass - 1e-9)) + 1
    if need > ROBUST_MOST:
        raise Error("ValueError: " + where + ": " + name + " asks for the mean of the worst " + String(need - 1) + " of " + String(count)
                    + " scenarios, and a solve holds " + String(ROBUST_MOST - 1) + " of a tail: give a larger level, a smaller chance or fewer scenarios")
    return need


struct RobustSets[DEVICE: Bool](Movable):
    """The two sets of a call and the run that evaluates the scenarios."""
    var f: List[Int]
    var g: List[Int]
    var run: SearchRun[Self.DEVICE]
    var n: Int
    var p: Int
    var units: Int
    var has_f: Bool
    var has_g: Bool
    var scenarios: List[Float32]

    def __init__(out self, n: Int, p: Int, f_plan: List[Float32], g_plan: List[Float32], scenarios: List[Float32]) raises:
        """The plans of f and g as programs of (x, u), args bound; an empty one: that function has no rows."""
        var count = len(scenarios) // p
        self.n = n
        self.p = p
        self.units = min(count, ROBUST_UNITS)
        self.has_f = len(f_plan) > 0
        self.has_g = len(g_plan) > 0
        self.f = List[Int]()
        self.g = List[Int]()
        self.scenarios = scenarios.copy()
        var q = List[Int32](length=RQ_LEN, fill=Int32(-1))
        q[RQ_N] = Int32(n)
        q[RQ_P] = Int32(p)
        q[RQ_COUNT] = Int32(count)
        q[RQ_UNITS] = Int32(self.units)
        q[RQ_POINT] = Int32(self.units * RS_WORDS)
        q[RQ_MEMBERS] = Int32(self.units * RS_WORDS + n + 2)
        q[RQ_MOST] = Int32(ROBUST_MOST)
        var a = List[Float32](capacity=len(f_plan) + len(g_plan) + len(scenarios))
        var slots = 1
        if self.has_f:
            q[RQ_F] = Int32(0)
            a.extend(f_plan.copy())
            slots = plan_slots(f_plan)
        if self.has_g:
            q[RQ_G] = Int32(len(a))
            a.extend(g_plan.copy())
            slots = max(slots, plan_slots(g_plan))
        q[RQ_SCENARIOS] = Int32(len(a))
        a.extend(scenarios.copy())
        var work = (len(f_plan) + len(g_plan)) * max(count // self.units, 1)
        self.run = SearchRun[Self.DEVICE](a^, q^, self.units * RS_WORDS + n + 2 + 4 * ROBUST_MOST, slots,
                                          max(self.units, 2 * ROBUST_MOST), work)

    def rows(self, of_g: Bool) -> List[Float32]:
        """The scenarios of a set, by rows."""
        var made = List[Float32]()
        for k in range(len(self.g) if of_g else len(self.f)):  # small-loop(a set: at most ROBUST_MOST)
            var i = self.g[k] if of_g else self.f[k]
            for j in range(self.p):  # small-loop(a scenario's numbers)
                made.append(self.scenarios[i * self.p + j])
        return made^

    def begin(mut self, x: List[Float32], tail_f: Int, tail_g: Int) raises:
        """The first sets: the scenarios found worst at x, as many as a tail needs and ROBUST_JOIN more, or ROBUST_JOIN."""
        var found = self._scan(x, Float32(0), Float32(0))
        if self.has_f:
            self.f = _worst(found, 0, self.units, self.f, -_nd_inf(), min(tail_f + ROBUST_JOIN, ROBUST_MOST))
        if self.has_g:
            self.g = _worst(found, 2, self.units, self.g, -_nd_inf(), min(tail_g + ROBUST_JOIN, ROBUST_MOST))

    def grow(mut self, x: List[Float32], t: Float32, c: Float32, tol: Float32, where: String) raises -> Bool:
        """Whether the solution x, with the values t and c, breaks no scenario beyond the sets; where it does, they have joined."""
        var found = self._scan(x, t, c)
        var near_f = (tol + _EPS) * (Float32(1) + abs(t))
        var near_g = (tol + _EPS) * (Float32(1) + abs(c))
        var more_f = List[Int]()
        var more_g = List[Int]()
        if self.has_f:
            more_f = _worst(found, 0, self.units, self.f, near_f, ROBUST_JOIN)
        if self.has_g:
            more_g = _worst(found, 2, self.units, self.g, near_g, ROBUST_JOIN)
        if len(more_f) == 0 and len(more_g) == 0:
            return True
        if len(self.f) + len(more_f) > ROBUST_MOST or len(self.g) + len(more_g) > ROBUST_MOST:
            # (the solve's words are still at its point: `_scan` wrote them)
            var words = List[Float32](length=2 * ROBUST_MOST, fill=Float32(-1))
            for k in range(len(self.f)):  # small-loop(a set)
                words[k] = Float32(self.f[k])
            for k in range(len(self.g)):  # small-loop(a set)
                words[ROBUST_MOST + k] = Float32(self.g[k])
            var at = self.units * RS_WORDS + self.n + 2
            self.run.write(at, words)
            self.run.run[SU_ROBUST_MEMBER](2 * ROBUST_MOST)
            var held = self.run.words(at + 2 * ROBUST_MOST, 2 * ROBUST_MOST)
            if len(self.f) + len(more_f) > ROBUST_MOST:
                self.f = _pressed(self.f, held, 0, near_f)
            if len(self.g) + len(more_g) > ROBUST_MOST:
                self.g = _pressed(self.g, held, ROBUST_MOST, near_g)
        if (len(more_f) > 0 and len(self.f) >= ROBUST_MOST) or (len(more_g) > 0 and len(self.g) >= ROBUST_MOST):
            raise Error("ValueError: " + where + ": more than " + String(ROBUST_MOST) + " scenarios bear on the solution at once, and a solve holds no "
                        + "more: give fewer scenarios, or a measure of a smaller tail")
        for k in range(min(len(more_f), ROBUST_MOST - len(self.f))):  # small-loop(the ones that join)
            self.f.append(more_f[k])
        for k in range(min(len(more_g), ROBUST_MOST - len(self.g))):  # small-loop(as above)
            self.g.append(more_g[k])
        return False

    def _scan(mut self, x: List[Float32], t: Float32, c: Float32) raises -> List[Float32]:
        var words = x.copy()
        words.append(t)
        words.append(c)
        self.run.write(self.units * RS_WORDS, words)
        self.run.run[SU_ROBUST_SCAN](self.units)
        return self.run.words(0, self.units * RS_WORDS)


def _pressed(members: List[Int], held: List[Float32], at: Int, near: Float32) -> List[Int]:
    """The members of a set that are not clear of their rows."""
    var kept = List[Int]()
    for k in range(len(members)):  # small-loop(a set)
        if held[at + k] >= -near:
            kept.append(members[k])
    return kept^


def _worst(found: List[Float32], word: Int, units: Int, members: List[Int], least: Float32, most: Int) -> List[Int]:
    """The scenarios the units found with more than `least`, the worst first, the lower number first among equals: at most `most` that are not
    members already."""
    var made = List[Int]()
    var taken = List[Bool](length=units, fill=False)
    for t in range(units):  # small-loop(the units: at most ROBUST_UNITS)
        var place = Int(found[t * RS_WORDS + word + 1])
        taken[t] = not (found[t * RS_WORDS + word] > least) or place in members
    while len(made) < most:  # small-loop(the scenarios that join: at most ROBUST_MOST)
        var best = -1
        for t in range(units):  # small-loop(as above)
            if not taken[t] and (best < 0 or found[t * RS_WORDS + word] > found[best * RS_WORDS + word]):
                best = t
        if best < 0:
            break
        taken[best] = True
        made.append(Int(found[best * RS_WORDS + word + 1]))
    return made^
