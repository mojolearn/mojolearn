# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""minimize(method='trust-constr') with constraints that are programs, linear rows held inside (lane w838), or with
hess='BFGS' or 'SR1', on the call's own column (lane w813, 2026-12-24): the request of optimize/trust_rules_body.mojo's unit. The objective and its data are
minimize's own (optimize/optimize_fn_entry.mojo admits them), the options and the RESULT those of every trust-constr call
(optimize/minimize_methods_entry.mojo). Python-free, no state; once per call."""
from core.fn_f5_shared import f5_singles
from checks.numerics import _nd_inf
from optimize.asked_run import AskedObjective  # lane w1254: programs that call the library
from optimize.asked_search import AskedProgram, AskedSolve
from optimize.difference_body import DF_EQ_HESS, DF_EQ_JAC, DF_IQ_HESS, DF_IQ_JAC, DF_LEN, DIFF_EXACT, DIFF_KEPT
from optimize.lent_parts import LentParts
from optimize.search_cells import SU_ASKED_TRUST, SU_ASKED_TRUST_BOTH, SU_ASKED_TRUST_LEARN, SU_ASKED_TRUST_QUASI
from optimize.search_cells import (
    SU_TRUST_DIFF, SU_TRUST_LEARN, SU_TRUST_QUASI, SU_TRUST_QUASI_DIFF, SU_TRUST_QUASI_LEARN, SU_TRUST_RULES,
)
from optimize.search_request import block_put, plan_slots
from optimize.search_run import SearchRun
from optimize.trust_constr_body import TN_LEN
from optimize.trust_rules_body import TQ_WHOLE
from optimize.trust_rules_body import (
    TQ_A, TQ_B, TQ_BLOCK, TQ_COUNT, TQ_EQ, TQ_EQ_COUNT, TQ_IQ, TQ_IQ_COUNT, TQ_KIND, TQ_LEN, TQ_M, TQ_MAXITER, TQ_MEQ,
    TQ_KEEP, TQ_MINEQ, TQ_N, TQ_OWN, TQ_PLAN, TQ_QUASI, TQ_RULE_WORDS, TQ_SCHEMES, TQ_SA, TQ_SB, TQ_SX0, TQ_X0, trust_rules_scratch,
)
from optimize.usermodel_objective import OBJ_ASKED, OBJ_USER
from optimize.value_objects import asked_again, rule_rows
from optimize.words import HELD_OUTSIDE, KF_LEN, OBJ_QUADRATIC, OBJ_ROSENBROCK, TC_OUTSIDE, XI_LEN, XI_STATUS


struct TrustRules(Movable):
    """What makes a trust-constr call this file's: the programs' plans (empty: none), the settings of a kept Hessian
    (words.mojo KF_*, init_scale's matrix after them; empty: the objective's own)."""

    var eq: List[Float32]
    var iq: List[Float32]
    var keep: List[Float32]  # 1 for a value of iq that keep_feasible holds inside at every iterate (empty: none)
    var held: List[Float32]  # the same for the linear inequalities, LinearConstraint's keep_feasible (empty: none)
    var quasi: List[Float32]
    var schemes: List[Float32]  # the derivatives that are finite differences (difference_body.mojo DF_*; 0: exact)
    var steps: List[Float32]    # the constraint's finite_diff_rel_step, a word a variable (empty: the default steps)
    var learning: List[Float32]  # the settings of the constraint's kept Hessian (KF_*), where a scheme is DIFF_KEPT
    var strict: List[Float32]   # the bounds keep_feasible holds, lower then upper, an infinity for the others (empty: none)
    var plan_words: Int  # the objective's own plan, where it is a program
    var asked: AskedObjective     # lane w1254: the programs that call the library (`on`): the objective, which has no plan,
    var eq_asked: AskedObjective  # and the two constraints', whose `eq` and `iq` are then row tables (asked_rules.mojo)
    var iq_asked: AskedObjective

    def __init__(out self):
        self.asked = AskedObjective()
        self.eq_asked = AskedObjective()
        self.iq_asked = AskedObjective()
        self.plan_words = 0
        self.steps = List[Float32]()
        self.learning = List[Float32]()
        self.strict = List[Float32]()
        self.keep = List[Float32]()
        self.held = List[Float32]()
        self.eq = List[Float32]()
        self.iq = List[Float32]()
        self.quasi = List[Float32]()
        self.schemes = List[Float32](length=DF_LEN, fill=Float32(DIFF_EXACT))

    def asks(self) -> Bool:
        return self.asked.on or self.eq_asked.on or self.iq_asked.on

    def given(self) -> Bool:
        return len(self.eq) + len(self.iq) + len(self.quasi) + len(self.held) > 0 or self.differenced() or self.asked.on

    def differenced(self) -> Bool:
        """Whether the unit reads the schemes and their marks."""
        for k in range(DF_LEN):  # small-loop(the derivatives)
            if self.schemes[k] != Float32(DIFF_EXACT):
                return True
        return len(self.strict) > 0

    def learns(self) -> Bool:
        return (self.schemes[DF_EQ_HESS] == Float32(DIFF_KEPT) or self.schemes[DF_IQ_HESS] == Float32(DIFF_KEPT))

    def derivatives(self, n: Int) -> List[Float32]:
        """The schemes, the marks (difference_body.mojo DF_MARKS) and the kept matrix's settings, one behind another."""
        var words = self.schemes.copy()
        if len(self.steps) > 0:
            words.extend(self.steps.copy())
        else:
            words.extend(List[Float32](length=n, fill=Float32(0)))
        if len(self.strict) > 0:
            words.extend(self.strict.copy())
        else:
            words.extend(List[Float32](length=n, fill=-_nd_inf()))
            words.extend(List[Float32](length=n, fill=_nd_inf()))
        words.extend(self.learning.copy())
        return words^


struct TrustData(Copyable, Movable):
    """The admitted problems: `count` of n variables, the objective's kind and data (their address, one problem's words, the
    words from one problem to the next)."""

    var n: Int
    var m: Int
    var kind: Int
    var count: Int
    var x0: Int
    var x0_stride: Int
    var a: Int
    var a_stride: Int
    var b: Int
    var b_stride: Int
    var lent: Int         # lane w922: bits 0, 1, 2: x0, a, b lie on the device
    var bound: LentParts  # a program's args there, and their places in its plan

    def __init__(out self, n: Int, m: Int, kind: Int, count: Int):
        self.lent = 0
        self.bound = LentParts()
        self.n = n
        self.m = m
        self.kind = kind
        self.count = count
        self.x0 = 0
        self.x0_stride = 0
        self.a = 0
        self.a_stride = 0
        self.b = 0
        self.b_stride = 0


def _host_words(mut block: List[Float32], address: Int, words: Int) -> Int:
    """The caller's `words` words behind the block's; where they start."""
    var at = len(block)
    if words > 0:
        block.extend(Span(unsafe_ptr=f5_singles(address), length=words))
    return at


def trust_rules_solve[DEVICE: Bool](p: TrustData, maxiter: Int, settings: List[Float64], limits: List[Float32], meq: Int,
                                    mineq: Int, rules: TrustRules, room: Int, where: String) raises -> List[Float32]:
    """The answers' words (trust_rules_body.mojo). `limits`: minimize's block of linear rows and bounds, then the augmented
    system's plan, whose factor takes `room` words a problem (0: another factor)."""
    var n = p.n
    var a = List[Float32](capacity=len(settings))
    for k in range(len(settings)):  # small-loop(the method's floats)
        a.append(Float32(settings[k]))
    var a_words = rules.plan_words
    var b_words = 0
    if p.kind != OBJ_USER and p.kind != OBJ_ROSENBROCK:
        a_words = n * n if p.kind == OBJ_QUADRATIC else p.m * n
        b_words = n if p.kind == OBJ_QUADRATIC else p.m
    var q = List[Int32](length=TQ_LEN, fill=Int32(0))
    var asks = rules.asks()  # lane w1254: a program calls the library
    q[TQ_N] = Int32(n)
    q[TQ_KIND] = Int32(OBJ_ASKED if rules.asked.on else p.kind)
    q[TQ_M] = Int32(p.m)
    q[TQ_COUNT] = Int32(p.count)
    # what lies on the device stands behind every word of the host's, whose block ends before it (`parts.room`): no
    # word stands in for it here (audit w996a: each lent array was a stretch of zeros inside the block)
    var parts = LentParts()
    var x0_words = n if p.x0_stride == 0 else p.count * p.x0_stride
    var a_all = a_words if p.a_stride == 0 else p.count * p.a_stride
    var b_all = b_words if p.b_stride == 0 else p.count * p.b_stride
    var bound = p.bound.any()  # the plan holds args that lie on the device: it goes behind the others too
    if p.lent & 1 == 0:
        q[TQ_X0] = Int32(_host_words(a, p.x0, x0_words))
    if p.lent & 2 == 0 and not bound:
        q[TQ_A] = Int32(_host_words(a, p.a, a_all))
    if p.lent & 4 == 0:
        q[TQ_B] = Int32(_host_words(a, p.b, b_all))
    q[TQ_SX0] = Int32(p.x0_stride)
    q[TQ_SA] = Int32(p.a_stride)
    q[TQ_SB] = Int32(p.b_stride)
    q[TQ_BLOCK] = Int32(block_put(a, limits))
    q[TQ_PLAN] = q[TQ_BLOCK] + Int32((meq + mineq) * (n + 1) + 2 * n)
    q[TQ_MEQ] = Int32(meq)
    q[TQ_MINEQ] = Int32(mineq)
    q[TQ_MAXITER] = Int32(maxiter)
    var neq = rule_rows(rules.eq, rules.eq_asked.on)
    var niq = rule_rows(rules.iq, rules.iq_asked.on)
    var slots = 0
    if neq > 0 and not rules.eq_asked.on:
        slots = plan_slots(rules.eq)
    if niq > 0 and not rules.iq_asked.on:
        slots = max(slots, plan_slots(rules.iq))
    if asks:
        slots = max(slots, neq + niq)  # (an asked program's words are its rows' values, and a difference's)
    q[TQ_EQ] = Int32(block_put(a, rules.eq))
    q[TQ_EQ_COUNT] = Int32(neq)
    q[TQ_IQ] = Int32(block_put(a, rules.iq))
    q[TQ_IQ_COUNT] = Int32(niq)
    var keep = List[Float32](length=niq + mineq, fill=Float32(0))
    for i in range(min(niq, len(rules.keep))):  # admission: the constraint's values
        keep[i] = rules.keep[i]
    for i in range(len(rules.held)):  # admission: the linear inequalities (none, or `mineq` words)
        keep[niq + i] = rules.held[i]
    q[TQ_KEEP] = Int32(block_put(a, keep))
    q[TQ_RULE_WORDS] = Int32(2 * slots)
    q[TQ_QUASI] = Int32(block_put(a, rules.quasi))
    var learned = rules.learns()
    q[TQ_SCHEMES] = Int32(block_put(a, rules.derivatives(n)))
    var plan_at = 0
    if bound:
        # the plan's host words up to its first lent one, then the place of the rest (the plan whole, less those)
        plan_at = _host_words(a, p.a, p.bound.at[0])
        q[TQ_A] = Int32(plan_at)
        for k in range(len(p.bound.at)):  # small-loop(a program's args on the device: one or two)
            parts.over(plan_at + p.bound.at[k], p.bound.address[k], p.bound.count[k])
        parts.room = a_words + p.bound.room - p.bound.at[0]
    if p.lent & 1 != 0:
        q[TQ_X0] = Int32(parts.behind(a, p.x0, x0_words))
    if p.lent & 2 != 0:
        q[TQ_A] = Int32(parts.behind(a, p.a, a_all))
    if p.lent & 4 != 0:
        q[TQ_B] = Int32(parts.behind(a, p.b, b_all))
    var total = p.count * (2 * n + XI_LEN)
    var rows = meq + mineq + 2 * n + neq + niq
    var work = min(maxiter, 100) * (n * (a_words + len(rules.eq) + len(rules.iq) + n) + rows * rows * (rows + n))
    var own = trust_rules_scratch(n, p.m, meq, mineq, neq, niq, 2 * slots, learned)
    q[TQ_OWN] = Int32(own)
    if asks:
        # lane w1254: solved in rounds (optimize/asked_search.mojo) by the asking units, whose words the ones above are
        own += TN_LEN
        q[TQ_OWN] = Int32(own)
        q[TQ_WHOLE] = Int32(own + room)
        var solve = AskedSolve[DEVICE](
            a^, q, AskedProgram(asked_again(rules.asked), n, True),
            AskedProgram(asked_again(rules.eq_asked), n, rules.schemes[DF_EQ_JAC] == Float32(DIFF_EXACT)),
            AskedProgram(asked_again(rules.iq_asked), n, rules.schemes[DF_IQ_JAC] == Float32(DIFF_EXACT)), n, p.count, total,
            2 * n + own + room, own + room, work, parts, where)
        if bound:
            _plan_behind[DEVICE](solve.run, p, plan_at, a_words)
        if len(rules.quasi) >= KF_LEN:
            if learned:
                solve.solve[SU_ASKED_TRUST_BOTH]()
            else:
                solve.solve[SU_ASKED_TRUST_QUASI]()
        elif learned:
            solve.solve[SU_ASKED_TRUST_LEARN]()
        else:
            solve.solve[SU_ASKED_TRUST]()
        return _all_held(solve.run.words(0, total), p, rules)
    var r = SearchRun[DEVICE](a^, q^, total, own + room, p.count, work, parts.room)
    r.lend(parts)
    if bound:
        _plan_behind[DEVICE](r, p, plan_at, a_words)
    var quasi = len(rules.quasi) >= KF_LEN
    if learned:
        if quasi:
            r.run[SU_TRUST_QUASI_LEARN](p.count)
        else:
            r.run[SU_TRUST_LEARN](p.count)
    elif rules.differenced():
        if quasi:
            r.run[SU_TRUST_QUASI_DIFF](p.count)
        else:
            r.run[SU_TRUST_DIFF](p.count)
    elif quasi:
        r.run[SU_TRUST_QUASI](p.count)
    else:
        r.run[SU_TRUST_RULES](p.count)
    return _all_held(r.words(0, total), p, rules)


def _plan_behind[DEVICE: Bool](r: SearchRun[DEVICE], p: TrustData, plan_at: Int, a_words: Int) raises:
    """The host's words of a plan (from word `plan_at` of the run's block) that stand behind a lent array of its own."""
    var apart = 0
    for k in range(len(p.bound.at)):  # small-loop(a program's args on the device: one or two)
        var first = p.bound.at[k] + p.bound.count[k]
        apart += p.bound.count[k]
        var end = a_words + p.bound.room
        if k + 1 < len(p.bound.at):
            end = p.bound.at[k + 1]
        if end > first:
            var words = List[Float32]()
            _ = _host_words(words, p.a + 4 * (first - apart), end - first)
            r.a.put(plan_at + first, words)


def _all_held(var words: List[Float32], p: TrustData, rules: TrustRules) raises -> List[Float32]:
    """The answers' words; refused where a start stands outside what keep_feasible holds."""
    var n = p.n
    var asked = len(rules.keep) + len(rules.strict) + len(rules.held) > 0
    for t in range(p.count if asked else 0):  # driver-loop: over the problems' status words
        if Int(words[2 * p.count * n + t * XI_LEN + XI_STATUS]) == TC_OUTSIDE:
            raise Error(HELD_OUTSIDE)
    return words^
