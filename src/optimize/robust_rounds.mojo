# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SOLVES OF optimize.minimize_robust OVER MORE SCENARIOS THAN A SOLVE HAS ROWS (lane w1432).

  robust_rounds   one solve of minimize's SLSQP whose objective, or whose equality -phi(x) - v = 0 (a chance constraint's tail phi, v >= 0), is a sum over every
                  scenario: the solve runs in rounds (optimize/asked_search.mojo), and each of its evaluations is one sum (optimize/robust_sets.mojo `answer`),
                  written where the solve reads it. Scenarios that are rows stand in its second program, which the solve evaluates itself
  RobustAsked     what the call minimizes, and which of its functions are sums
  RobustFound     a solve's solution

THE WHOLE CALL (optimize/robust_entry.mojo): sets that grow until no scenario is broken, and for a large tail first its mean as it is, then the tail in two
parts about the solution found, until no scenario is on the wrong side. Where that does not settle within ROBUST_PARTS solves, or so many losses equal the
value at risk that no set holds them, the first solution is the answer, with its own status.

CARE: once a call; a launch or a few an evaluation; the host reads a round's heads and the 256 counts of a byte. State: none. Unsafe memory operations: none here."""
from optimize.asked_run import AskedObjective
from optimize.lent_parts import LentParts
from optimize.robust_program import ROBUST_CVAR, ROBUST_EXPECTATION, ROBUST_MOST, ROBUST_ROWS, ROBUST_SUMMED, RobustLayout
from optimize.robust_sets import RobustSets, robust_place
from optimize.rules_body import rules_row
from optimize.rules_fn_run import RuledProblem, ruled_asked_begun
from optimize.search_cells import SU_ASKED_RULES
from optimize.value_objects import RulePrograms
from optimize.words import MI_FUN, MI_STATUS, MIN_MAXITER

#: the solves of a tail in two parts
comptime ROBUST_PARTS = 16


def robust_rounds[DEVICE: Bool](mut p: RuledProblem, starts: List[Float32], plan: List[Float32], rules: List[Float32], at: RobustLayout,
                                mut sets: RobustSets[DEVICE], where: String) raises -> List[Float32]:
    """One solve from `starts`; its words (optimize/rules_body.mojo `rules_row`)."""
    var asked = AskedObjective()
    if at.fold_f != ROBUST_ROWS:
        asked.on = True
        asked.own = True
        asked.outputs = 1
    var programs = RulePrograms()
    programs.iq = rules.copy()
    if at.fold_g != ROBUST_ROWS:
        programs.eq_asked.on = True
        programs.eq_asked.own = True
        programs.eq_asked.outputs = 1
        programs.eq = [1.0, 0.0, 1.0, 0.0]  # (one value; one row, which reads it as it is: optimize/asked_rules.mojo THE ROW TABLE)
    var solve = ruled_asked_begun[DEVICE](p, starts, 0, 1, plan, LentParts(), asked^, programs, where)
    try:
        solve.begin()
        while solve.round[SU_ASKED_RULES]():  # driver-loop: over the rounds of one solve (one an evaluation the method asks)
            for e in range(len(solve.waiting)):  # small-loop(the sums asked at once: one or two)
                var row = solve.row_at(solve.waiting[e], solve.waiting_row[e], solve.waiting_program[e])
                sets.answer(solve.waiting_program[e], solve.run, row, at.count)
    except problem:
        solve.close()
        raise problem^
    solve.close()
    return solve.run.words(0, rules_row(at.count))


struct RobustFound(Copyable, Movable):
    """A solution: x, the variables t and c that stand beside it, and minimize's words."""
    var x: List[Float32]
    var t: Float32
    var c: Float32
    var value: Float32
    var status: Int

    def __init__(out self, x: List[Float32]):
        self.x = x.copy()
        self.t = Float32(0)
        self.c = Float32(0)
        self.value = Float32(0)
        self.status = MIN_MAXITER

    def taken(mut self, words: List[Float32], at: RobustLayout):
        for j in range(at.n):  # small-loop(the variables)
            self.x[j] = words[j]
        self.t = words[at.t] if at.t >= 0 else Float32(0)
        self.c = words[at.centre] if at.centre >= 0 else Float32(0)
        self.value = words[2 * at.count + MI_FUN]
        self.status = Int(words[2 * at.count + MI_STATUS])


struct RobustAsked(Copyable, Movable):
    """What a call minimizes, as its entry read it."""
    var measure: Int
    var has_rule: Bool
    var chance: Float64
    var mass_f: Float64  # the scenarios f's tail holds, and the chance constraint's
    var mass_g: Float64
    var tol: Float32
    var fold_f: Int      # ROBUST_ROWS: a set of scenarios; ROBUST_SUMMED: a sum over all
    var fold_g: Int

    def __init__(out self, measure: Int, level: Float64, has_rule: Bool, chance: Float64, count: Int, tol: Float64):
        self.measure = measure
        self.has_rule = has_rule
        self.chance = chance
        self.mass_f = (1.0 - level) * Float64(count)
        self.mass_g = chance * Float64(count)
        self.tol = Float32(tol)
        self.fold_f = ROBUST_ROWS
        self.fold_g = ROBUST_ROWS
        if measure == ROBUST_EXPECTATION or (measure == ROBUST_CVAR and self.need_f() > ROBUST_MOST):
            self.fold_f = ROBUST_SUMMED
        if self.need_g() > ROBUST_MOST:
            self.fold_g = ROBUST_SUMMED

    def need_f(self) -> Int:
        """The scenarios the set of a tail of f must hold for its value to have a bound below; 0: no tail."""
        return robust_place(self.mass_f) + 1 if self.measure == ROBUST_CVAR else 0

    def need_g(self) -> Int:
        return robust_place(self.mass_g) + 1 if self.has_rule and self.chance > 0.0 else 0
