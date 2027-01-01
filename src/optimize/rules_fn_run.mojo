# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SLSQP with constraints that are programs, on the call's own column (lane w750, 2026-12-23): the request of
optimize/rules_body.mojo's unit built and run for minimize(method='SLSQP', eq_constraint=, ineq_constraint=)
(optimize/optimize_fn_entry.mojo), fmin_slsqp (optimize/legacy_fn_entry.mojo) and differential_evolution's polishing step
(optimize/global_fn_entry.mojo). Python-free, no state; once per call."""
from checks.numerics import _nd_inf
from core.host_parallel import host_parallelize
from optimize.asked_run import AskedObjective  # lane w1254: programs that call the library
from optimize.asked_search import AskedProgram, AskedSolve
from optimize.difference_body import DF_EQ_JAC, DF_IQ_JAC, DIFF_EXACT
from optimize.lent_parts import LentParts
from optimize.row_answers import RowAnswers  # lane w1318
from optimize.rules_body import (
    CQ_BLOCK, CQ_BOX, CQ_EQ, CQ_EQ_COUNT, CQ_EQ_JAC, CQ_IQ, CQ_IQ_COUNT, CQ_IQ_JAC, CQ_LEN, CQ_LIMITS, CQ_MAXITER, CQ_MAXLS,
    CQ_MEQ, CQ_MINEQ, CQ_N, CQ_PLAN, CQ_RULE_SLOTS, CQ_SLOTS, CQ_X0, rules_asked_scratch, rules_row, rules_scratch,
)
from optimize.linalg_body import PF
from optimize.search_cells import SU_ASKED_RULES, SU_ASKED_START, SU_DIFFERENCE_BASE, SU_RULES, SU_RULES_DIFF, SU_START_TEST
from optimize.search_request import block_put, plan_slots, plan_values
from optimize.search_run import SearchRun
from optimize.slsqp_body import opt_slsqp_rows, opt_slsqp_saved_words
from optimize.start_test_body import ST_BOUNDS_AT, ST_LEN, ST_N, ST_ROWS, ST_X0, start_broken  # lane w1332
from optimize.value_objects import RulePrograms, asked_again, rule_rows
from optimize.tools_body import EQ_COUNT, EQ_LEN, EQ_N, EQ_PLAN, EQ_SLOTS, difference_scratch
from optimize.words import MI_FUN, MI_ITER, MI_NFEV, MI_STATUS, MIN_SUCCESS


struct RuledProblem(Movable):
    """The settings of one call. `linear`: the linear rows, meq equalities then mineq inequalities [a | b], n + 1 words
    each; `bounds`: lb then ub, for every start, or, without linear rows, a start behind another; `limits`: the second program's lb then ub (empty: 0 and inf, a program that must be
    nonnegative)."""

    var n: Int
    var linear: List[Float32]
    var meq: Int
    var mineq: Int
    var bounds: List[Float32]
    var limits: List[Float32]
    var maxiter: Int
    var maxls: Int
    var acc: Float64
    var eq_count: Int
    var iq_count: Int
    var slots: Int
    var rule_slots: Int
    var eq_scheme: Int  # the scheme of each program's Jacobian (difference_body.mojo DIFF_*)
    var iq_scheme: Int

    def __init__(out self, n: Int):
        """No linear rows, no bounds, scipy's defaults."""
        self.n = n
        self.linear = List[Float32]()
        self.meq = 0
        self.mineq = 0
        self.bounds = List[Float32](length=2 * n, fill=-_nd_inf())
        for j in range(n):  # admission: the variables
            self.bounds[n + j] = _nd_inf()
        self.limits = List[Float32]()
        self.maxiter = 100
        self.maxls = 20
        self.acc = 1.0e-6
        self.eq_count = 0
        self.iq_count = 0
        self.slots = 0
        self.rule_slots = 0
        self.eq_scheme = DIFF_EXACT
        self.iq_scheme = DIFF_EXACT

    def slots_of(mut self, plan: List[Float32], eq: List[Float32], iq: List[Float32]):
        """The programs' sizes; an empty list is no program."""
        self.slots = plan_slots(plan)
        if len(eq) > 0:
            self.eq_count = plan_values(eq)
            self.rule_slots = plan_slots(eq)
        if len(iq) > 0:
            self.iq_count = plan_values(iq)
            self.rule_slots = max(self.rule_slots, plan_slots(iq))


struct RuledAnswer(Movable):
    """The starts' answers: x, the gradient and minimize's info words, a row a start."""

    var n: Int
    var words: List[Float32]

    def __init__(out self, n: Int, var words: List[Float32]):
        self.n = n
        self.words = words^

    def info(self, t: Int, word: Int) -> Float32:
        return self.words[t * rules_row(self.n) + 2 * self.n + word]

    def code(self, t: Int) -> Int:
        return Int(self.info(t, MI_STATUS))

    def ok(self, t: Int) -> Bool:
        return self.code(t) == MIN_SUCCESS

    def nit(self, t: Int) -> Int:
        return Int(self.info(t, MI_ITER))

    def nfev(self, t: Int) -> Int:
        return Int(self.info(t, MI_NFEV))

    def fun(self, t: Int) -> Float32:
        return self.info(t, MI_FUN)

    def x(self, t: Int) -> List[Float32]:
        return self._part(t, 0)

    def jac(self, t: Int) -> List[Float32]:
        return self._part(t, self.n)

    def _part(self, t: Int, at: Int) -> List[Float32]:
        var l = List[Float32](capacity=self.n)
        for j in range(self.n):  # PACK: one start's vector
            l.append(self.words[t * rules_row(self.n) + at + j])
        return l^


def _starts_at(start_at: Int, count: Int, place: Int = 0) -> LentParts:
    """The `count` words of the starts that lie at device `start_at` (0: none do) as an array of a block, from `place` on."""
    var parts = LentParts()
    if start_at != 0:
        parts.over(place, start_at, count)
    return parts^


def starts_broken[DEVICE: Bool](x0: Int, start_at: Int, count: Int, n: Int, rows: List[Float32], bounds: List[Float32]) raises -> Int:
    """The START_* bits (optimize/start_test_body.mojo) of the `count` starts together, against the linear rows [a | b] of
    `rows` (n + 1 words each; empty: none) and `bounds` (lower then upper; empty: not asked). The starts lie at device `start_at`
    (then a unit reads each there, and its one word comes back), or, where that is 0, at host address `x0`. Once per call, of a
    caller who gave a rule on the start."""
    if n < 1 or count < 1:
        return 0
    var a = rows.copy()
    var bounds_at = -1
    if len(bounds) > 0:
        bounds_at = len(a)
        for j in range(2 * n):  # admission: the bounds
            a.append(bounds[j])
    var m = len(rows) // (n + 1)
    var broken = 0
    if start_at == 0:
        # across the host's workers, a word a start (they were one thread's)
        var given = Int(a.unsafe_ptr())
        var own = List[Int32](length=count, fill=Int32(0))

        def test(t: Int) {imm given, mut own, imm x0, imm n, imm m, imm bounds_at}:
            own[t] = Int32(start_broken(PF(unsafe_from_address=x0).unsafe_offset(t * n), n, PF(unsafe_from_address=given), m, 0,
                                        bounds_at))

        host_parallelize(test, count, count * (m + 1) * n)
        for t in range(count):  # admission: the starts' words
            broken |= Int(own[t])
        _ = len(a)
        return broken
    var q = List[Int32](length=ST_LEN, fill=Int32(0))
    var parts = LentParts()
    q[ST_N] = Int32(n)
    q[ST_X0] = Int32(parts.behind(a, start_at, count * n))
    q[ST_ROWS] = Int32(m)
    q[ST_BOUNDS_AT] = Int32(bounds_at)
    var room = parts.room
    var r = SearchRun[DEVICE](a^, q^, count, 1, count, 2 * (m + 1) * n, room)
    r.lend(parts)
    r.run[SU_START_TEST](count)
    var told = r.words(0, count)
    for t in range(count):  # PACK: the starts' words
        broken |= Int(told[t])
    return broken


def starts_held[DEVICE: Bool](x0: List[Float32], start_at: Int, count: Int, n: Int, iq: List[Float32],
                              keep: List[Float32]) raises -> Bool:
    """Whether every value of the program `iq` that `keep` marks (not 0: keep_feasible) is at least 0 at each of the `count`
    starts, one unit each: what scipy asks of x0 before a method that does not hold it (_constraints.py PreparedConstraint).
    Once per call, of a caller who gave keep_feasible. `start_at` as `ruled_run`'s."""
    var values = plan_values(iq)
    var a = x0.copy()
    var q = List[Int32](length=EQ_LEN, fill=Int32(0))
    q[EQ_N] = Int32(n)
    q[EQ_PLAN] = Int32(block_put(a, iq))
    q[EQ_SLOTS] = Int32(plan_slots(iq))
    q[EQ_COUNT] = Int32(values)
    var r = SearchRun[DEVICE](a^, q^, count * values, difference_scratch(n, plan_slots(iq), values), count, len(iq))
    r.lend(_starts_at(start_at, count * n))
    r.run[SU_DIFFERENCE_BASE](count)
    var c = r.words(0, count * values)
    for t in range(count):  # driver-loop: over the starts (PACK of the one answer)
        for i in range(values):  # admission: the program's values
            if keep[i] != Float32(0) and not (c[t * values + i] >= Float32(0)):
                return False
    return True


def starts_asked_held[DEVICE: Bool](x0: List[Float32], start_at: Int, count: Int, n: Int, table: List[Float32],
                                    asked: AskedObjective, keep: List[Float32], where: String) raises -> Bool:
    """`starts_held` of a program that calls the library (lane w1254): its rows `table` (optimize/asked_rules.mojo) at each
    start, one evaluation each."""
    var values = rule_rows(table, True)
    var a = x0.copy()
    var q = List[Int32](length=CQ_LEN, fill=Int32(0))
    q[CQ_N] = Int32(n)
    q[CQ_IQ] = Int32(block_put(a, table))
    q[CQ_IQ_COUNT] = Int32(values)
    var solve = AskedSolve[DEVICE](a^, q, AskedProgram(), AskedProgram(), AskedProgram(asked_again(asked), n, False), n, count,
                                   count * values, 0, 1, values, _starts_at(start_at, count * n), where)
    solve.solve[SU_ASKED_START]()
    var c = solve.run.words(0, count * values)
    for t in range(count):  # driver-loop: over the starts (PACK of the one answer)
        for i in range(values):  # admission: the rows
            if keep[i] != Float32(0) and not (c[t * values + i] >= Float32(0)):
                return False
    return True


def ruled_solve[DEVICE: Bool](p: RuledProblem, x0: List[Float32], count: Int, plan: List[Float32], bound: LentParts,
                              eq: List[Float32], iq: List[Float32]) raises -> RuledAnswer:
    """`count` starts of p.n words at x0, one unit each. `bound` as `ruled_run`'s."""
    var r = ruled_run[DEVICE](p, x0, 0, count, plan, eq, iq, bound)
    return RuledAnswer(p.n, r.words(0, count * rules_row(p.n)))


def ruled_told[DEVICE: Bool](run: SearchRun[DEVICE], n: Int, count: Int, mut kept: RowAnswers) raises -> RuledAnswer:
    """The starts' rows as an entry reads them: whole; or of a kept call (lane w1318) their MI_* words alone, x and the gradient
    held in `kept` for the RESULT where they lie (optimize/row_answers.mojo)."""
    if kept.there:
        kept.hold(run)
        return RuledAnswer(n, kept.told(2 * n, rules_row(n), count))
    return RuledAnswer(n, run.words(0, count * rules_row(n)))


def ruled_run[DEVICE: Bool](p: RuledProblem, x0: List[Float32], start_at: Int, count: Int, plan: List[Float32],
                            eq: List[Float32], iq: List[Float32], bound: LentParts) raises -> SearchRun[DEVICE]:
    """`ruled_solve`'s run with its launch queued: the answers are the first rows (rules_body.mojo `rules_row`) of its words.
    `start_at` not 0: the starts lie at that device address (lane w922), and x0 is as many words the run writes over.
    `bound` (lane w1318): the objective's args that lie on the device, their places in `plan`, which holds zeros there."""
    var n = p.n
    var a = List[Float32](length=1, fill=Float32(p.acc))
    var q = List[Int32](length=CQ_LEN, fill=Int32(0))
    var parts = _starts_at(start_at, count * n, _ruled_blocks(p, x0, plan, eq, iq, a, q))
    bound.onto(Int(q[CQ_PLAN]), parts)
    var total = count * rules_row(n)
    var rules = p.eq_count + 2 * p.iq_count
    var r = SearchRun[DEVICE](a^, q^, total, rules_scratch(n, p.slots, p.meq, p.mineq, rules, p.rule_slots), count,
                              p.maxiter * (len(plan) + n * (len(eq) + len(iq)) + rules * rules * n))
    r.lend(parts)
    if p.eq_scheme != DIFF_EXACT or p.iq_scheme != DIFF_EXACT:
        r.run[SU_RULES_DIFF](count)
    else:
        r.run[SU_RULES](count)
    return r^


def ruled_asked[DEVICE: Bool](mut p: RuledProblem, x0: List[Float32], count: Int, plan: List[Float32], bound: LentParts,
                              var asked: AskedObjective, mut rules: RulePrograms, where: String) raises -> RuledAnswer:
    """`ruled_asked_run` of starts in host memory, its answers there."""
    var solve = ruled_asked_run[DEVICE](p, x0, 0, count, plan, bound, asked^, rules, where)
    return RuledAnswer(p.n, solve.run.words(0, count * rules_row(p.n)))


def ruled_asked_run[DEVICE: Bool](mut p: RuledProblem, x0: List[Float32], start_at: Int, count: Int, plan: List[Float32],
                                  bound: LentParts, var asked: AskedObjective, mut rules: RulePrograms,
                                  where: String) raises -> AskedSolve[DEVICE]:
    """`ruled_run` where a program calls the library (lane w1254): the objective (`asked.on`; `plan` is then not read, and its
    lent args are `asked`'s own) or a constraint (`rules`), solved in rounds (optimize/asked_search.mojo) to the last. Sizes
    the programs itself (`slots_of`'s part). The answers are the first rows of the solve's run."""
    var solve = ruled_asked_begun[DEVICE](p, x0, start_at, count, plan, bound, asked^, rules, where)
    solve.solve[SU_ASKED_RULES]()
    return solve^


def ruled_asked_begun[DEVICE: Bool](mut p: RuledProblem, x0: List[Float32], start_at: Int, count: Int, plan: List[Float32],
                                    bound: LentParts, var asked: AskedObjective, mut rules: RulePrograms,
                                    where: String) raises -> AskedSolve[DEVICE]:
    """`ruled_asked_run`'s solve before its first round, for a caller that answers evaluations between them (lane w1432:
    optimize/robust_rounds.mojo)."""
    var n = p.n
    if not asked.on:
        p.slots = plan_slots(plan)
    p.eq_count = rule_rows(rules.eq, rules.eq_asked.on)
    p.iq_count = rule_rows(rules.iq, rules.iq_asked.on)
    p.rule_slots = 0
    if p.eq_count > 0 and not rules.eq_asked.on:
        p.rule_slots = plan_slots(rules.eq)
    if p.iq_count > 0 and not rules.iq_asked.on:
        p.rule_slots = max(p.rule_slots, plan_slots(rules.iq))
    rules.differ()
    p.eq_scheme = Int(rules.schemes[DF_EQ_JAC])
    p.iq_scheme = Int(rules.schemes[DF_IQ_JAC])
    var a = List[Float32](length=1, fill=Float32(p.acc))
    var q = List[Int32](length=CQ_LEN, fill=Int32(0))
    var own_plan = List[Float32]()  # (an asked objective has none)
    if not asked.on:
        own_plan = plan.copy()
    var parts = _starts_at(start_at, count * n, _ruled_blocks(p, x0, own_plan, rules.eq, rules.iq, a, q))
    if not asked.on:
        bound.onto(Int(q[CQ_PLAN]), parts)
    var total = count * rules_row(n)
    var rows = p.eq_count + 2 * p.iq_count
    var eq = AskedObjective()
    var iq = AskedObjective()
    swap(eq, rules.eq_asked)
    swap(iq, rules.iq_asked)
    var eq_gradient = p.eq_scheme == DIFF_EXACT
    var iq_gradient = p.iq_scheme == DIFF_EXACT
    return AskedSolve[DEVICE](
        a^, q, AskedProgram(asked^, n, True), AskedProgram(eq^, n, eq_gradient), AskedProgram(iq^, n, iq_gradient), n, count, total,
        opt_slsqp_saved_words(n, opt_slsqp_rows(n, p.meq, p.mineq) + rows, rows),
        rules_asked_scratch(n, p.slots, p.meq, p.mineq, rows, p.rule_slots), (rows + n) * (rows + n) * n, parts, where)


def _ruled_blocks(p: RuledProblem, x0: List[Float32], plan: List[Float32], eq: List[Float32], iq: List[Float32],
                  mut a: List[Float32], mut q: List[Int32]) -> Int:
    """The blocks optimize/rules_body.mojo's units read, behind `a`'s first word, their places into `q`; where the starts
    stand."""
    var n = p.n
    q[CQ_N] = Int32(n)
    q[CQ_SLOTS] = Int32(p.slots)
    var starts = block_put(a, x0)
    q[CQ_X0] = Int32(starts)
    q[CQ_BLOCK] = Int32(block_put(a, p.linear))
    _ = block_put(a, p.bounds)
    q[CQ_BOX] = Int32(2 * p.n if len(p.bounds) > 2 * p.n else 0)
    q[CQ_MEQ] = Int32(p.meq)
    q[CQ_MINEQ] = Int32(p.mineq)
    var limits = p.limits.copy()
    if len(limits) == 0:
        limits = List[Float32](length=2 * p.iq_count, fill=Float32(0))
        for i in range(p.iq_count):  # admission: the program's values, at least 0
            limits[p.iq_count + i] = _nd_inf()
    q[CQ_LIMITS] = Int32(block_put(a, limits))
    q[CQ_PLAN] = Int32(block_put(a, plan))
    q[CQ_EQ] = Int32(block_put(a, eq))
    q[CQ_EQ_COUNT] = Int32(p.eq_count)
    q[CQ_IQ] = Int32(block_put(a, iq))
    q[CQ_IQ_COUNT] = Int32(p.iq_count)
    q[CQ_RULE_SLOTS] = Int32(p.rule_slots)
    q[CQ_MAXITER] = Int32(p.maxiter)
    q[CQ_MAXLS] = Int32(p.maxls)
    q[CQ_EQ_JAC] = Int32(p.eq_scheme)
    q[CQ_IQ_JAC] = Int32(p.iq_scheme)
    return starts
