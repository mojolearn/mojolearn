# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""minimize(method='COBYLA') and minimize(method='COBYQA') on the call's own column (lane w787): the two methods'
options (scipy's keys, defaults and refusals: scipy/optimize/_cobyla_py.py, _cobyqa_py.py), the request of
optimize/free_body.mojo and the RESULT, scipy's of each. optimize/optimize_fn_entry.mojo `_minimize` admits the
objective, the starts, args, bounds, linear constraints and the programs for every method and hands them here.

THE LAUNCHES: every first interpolation point of every start (a point a unit), then every start (a unit each). The host
reads nothing between them. Of a call that lent an array on the device (lane w1318): the starts are made there first, a
problem a unit, and one word is read (`_starts_there`); the data and a program's args are copied into their places device to
device; and x stays there. Python-free, no state; once per call."""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from core.fn_f5_shared import f5_text_field
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_OPTIMIZE
from core.result_store import ResultArray
from optimize.asked_run import AskedObjective  # lane w1254: programs that call the library
from optimize.asked_search import AskedProgram, AskedSolve
from optimize.cobyla_body import CB_SMALL_RADIUS, CB_TARGET, cobyla_constraints, cobyla_saved_words, cobyla_scratch
from optimize.cobyqa_body import (
    CQ_FIXED, CQ_LINALG, CQ_MAXFEV_, CQ_RADIUS, CQ_TARGET, cobyqa_points, cobyqa_saved_words, cobyqa_scratch,
)
from optimize.lent_parts import LentParts
from optimize.fn_shared import OptOptions, opt_int, opt_mint_noted, opt_put, opt_put_column, opt_unknown
from optimize.free_body import (
    FI_FUN, FI_MAXCV, FI_NFEV, FI_NIT, FI_STATUS, FQ_A, FQ_B, FQ_EQ, FQ_EQUAL, FQ_EQ_COUNT, FQ_FREE, FQ_HELD, FQ_HI,
    FQ_IQ, FQ_IQ_COUNT, FQ_KEEP, FQ_KIND, FQ_LEN, FQ_LO, FQ_M, FQ_MAXFEV, FQ_MAXITER, FQ_METHOD, FQ_N, FQ_POINTS,
    FQ_BAD, FQ_RAW, FQ_RAW_STRIDE, FQ_ROWS, FQ_RULE_SLOTS, FQ_SA, FQ_SB, FQ_SHIFT, FQ_UNDER, FQ_VALUES, FQ_X0, FREE_COBYLA, FREE_COBYQA, FS_ALPHA,
    FS_CTOL, FS_LEN, FS_RHOBEG, FS_RHOEND, FS_TARGET, free_eval_scratch, free_row,
)
from optimize.linalg_body import opt_abs, opt_max, opt_min
from optimize.opt_batch_run import opt_nonneg, opt_out_shape
from optimize.row_answers import RowAnswers  # lane w1318
from optimize.search_cells import SU_ASKED_COBYLA, SU_ASKED_COBYQA, SU_COBYLA, SU_COBYQA, SU_FREE_POINT
from optimize.search_cells import SU_ASKED_FREE_START, SU_FREE_START  # lane w1318
from optimize.search_request import block_put, plan_slots
from optimize.search_run import SearchRun
from optimize.usermodel_objective import OBJ_USER
from optimize.value_objects import asked_again, rule_rows
from optimize.words import MIN_COBYLA, MIN_COBYQA

comptime _MOST = 16777216
comptime _EPS = Float32(1.1920928955078125e-07)
#: the square root of float32's epsilon, where scipy takes the square root of its machine precision
comptime _ROOT_EPS = 3.4526698300124393e-04
comptime _KEPT = 200  # the points a constrained solve keeps to choose its answer from (PRIMA's least)
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def opt_free_method(method: Int) -> Bool:
    """Whether a method of minimize is one of the two without derivatives."""
    return method == MIN_COBYLA or method == MIN_COBYQA


struct FreeProblem(Movable):
    """What `_minimize` admitted: `count` problems of n variables, the objective's data (their words for one problem
    and from one problem to the next), the block of the linear rows (meq equalities a . x = b, then mineq
    inequalities a . x >= b, n + 1 words each) and the bounds (lb, ub, n words each; 1e30 or more: none), and the two
    programs' plans (empty: none)."""

    var kind: Int
    var n: Int
    var m: Int
    var count: Int
    var batched: Bool
    var x0: Int
    var x0_stride: Int
    var a: Int
    var a_words: Int
    var a_stride: Int
    var b: Int
    var b_words: Int
    var b_stride: Int
    var alpha: Float64
    var block: List[Float32]
    var meq: Int
    var mineq: Int
    var eq: List[Float32]
    var iq: List[Float32]
    var tol_given: Bool
    var tol: Float64
    var asked: AskedObjective  # lane w1254: the programs that call the library (`on`): the objective, which then has no plan,
    var eq_asked: AskedObjective  # and the two constraints', whose `eq` and `iq` are then row tables (asked_rules.mojo)
    var iq_asked: AskedObjective
    #: lane w1318, arrays on the device: bit 0 x0 at device x0, bits 1 and 2 the data a and b likewise; `bound` a program's
    #: args, their places in its plan (which holds zeros there: optimize/lent_parts.mojo `whole`); `there`: any of the
    #: call's arrays was lent, so x stays on the device
    var lent: Int
    var bound: LentParts
    var there: Bool

    def __init__(out self, kind: Int, n: Int, m: Int, count: Int, batched: Bool):
        self.lent = 0
        self.bound = LentParts()
        self.there = False
        self.asked = AskedObjective()
        self.eq_asked = AskedObjective()
        self.iq_asked = AskedObjective()
        self.kind = kind
        self.n = n
        self.m = m
        self.count = count
        self.batched = batched
        self.x0 = 0
        self.x0_stride = 0
        self.a = 0
        self.a_words = 0
        self.a_stride = 0
        self.b = 0
        self.b_words = 0
        self.b_stride = 0
        self.alpha = 0.0
        self.block = List[Float32]()
        self.meq = 0
        self.mineq = 0
        self.eq = List[Float32]()
        self.iq = List[Float32]()
        self.tol_given = False
        self.tol = 0.0


struct _Settings(Movable):
    var rhobeg: Float64
    var rhoend: Float64
    var ctol: Float64
    var target: Float64
    var maxfev: Int
    var maxiter: Int
    var scale: Bool

    def __init__(out self, method: Int, n: Int):
        """scipy's defaults; COBYQA's final_tr_radius (1e-6) and both constraint tolerances (1.5e-8 and 1e-8) are what
        float64 can show, and are the square root of float32's epsilon here."""
        self.rhobeg = 1.0
        self.rhoend = 1e-4 if method == MIN_COBYLA else _ROOT_EPS
        self.ctol = _ROOT_EPS
        self.target = -Float64(_nd_inf())
        self.maxfev = 1000 if method == MIN_COBYLA else max(500 * n, 2 * n + 2)
        self.maxiter = 1000 * n
        self.scale = False


def _settings(v: OptOptions, method: Int, p: FreeProblem, where: String,
              mut notices: List[String]) raises -> _Settings:
    """The method's options over its defaults: tol first (minimize's setdefault), then the dict; an unknown key is
    scipy's OptimizeWarning notice."""
    var cobyla = method == MIN_COBYLA
    var o = _Settings(method, p.n)
    var ended = p.tol_given
    if p.tol_given:
        opt_nonneg(p.tol, "tol", where)
        o.rhoend = p.tol
    if v.given:
        var seen = 0
        var known = List[String]()
        var k = v.find("disp", seen)
        if k >= 0 and v.values[k] != 0.0:
            raise Error("NotImplementedError: " + where + ": options['disp']=True is not available (nothing is "
                        + "printed: read the result's message, status and nfev)")
        known.append("disp")
        var first = String("rhobeg") if cobyla else String("initial_tr_radius")
        var last = String("tol") if cobyla else String("final_tr_radius")
        var within = String("catol") if cobyla else String("feasibility_tol")
        k = v.find(first, seen)
        if k >= 0:
            o.rhobeg = v.values[k]
        k = v.find(last, seen)
        if k >= 0:
            o.rhoend = v.values[k]
            ended = True
        k = v.find(within, seen)
        if k >= 0:
            o.ctol = v.values[k]
        k = v.find("f_target", seen)
        if k >= 0:
            o.target = v.values[k]
        k = v.find("maxiter", seen)
        if k >= 0:
            var most = opt_int(v.values[k], "options['maxiter']", where)
            if cobyla:  # COBYLA's maxiter counts evaluations
                o.maxfev = most
            else:
                o.maxiter = most
        known.append(first)
        known.append(last)
        known.append(within)
        known.append("f_target")
        known.append("maxiter")
        if not cobyla:
            k = v.find("maxfev", seen)
            if k >= 0:
                o.maxfev = opt_int(v.values[k], "options['maxfev']", where)
            k = v.find("scale", seen)
            if k >= 0:
                o.scale = v.values[k] != 0.0
            known.append("maxfev")
            known.append("scale")
        if seen != len(v.keys):
            notices.append(opt_unknown(v, known))
    if not (o.rhobeg > 0.0) or not (o.rhobeg < 1e30):
        raise Error("ValueError: The initial trust-region radius must be positive.")
    if not (o.rhoend >= 0.0):
        raise Error("ValueError: The final trust-region radius must be nonnegative.")
    if not ended:
        o.rhoend = min(o.rhoend, o.rhobeg)
    elif o.rhobeg < o.rhoend or (cobyla and o.rhoend == 0.0):
        if not cobyla:
            raise Error("ValueError: The initial trust-region radius must be greater than or equal to the final "
                        + "trust-region radius.")
        o.rhoend = min(0.1 * o.rhobeg, 1e-4)  # PRIMA goes on with one of its own, and says so
        notices.append("COBYLA: Invalid RHOEND; it should be a positive number and RHOEND <= RHOBEG; it is set to "
                       + String(o.rhoend))
    if o.rhoend == 0.0:
        o.rhoend = Float64(_EPS)  # the resolution ends where a float32 does
    opt_nonneg(o.ctol, "options['catol']" if cobyla else "options['feasibility_tol']", where)
    if o.maxfev <= 0 and not cobyla:
        raise Error("ValueError: The maximum number of function evaluations must be positive.")
    if o.maxiter <= 0:
        raise Error("ValueError: The maximum number of iterations must be positive.")
    if o.maxfev > _MOST or o.maxiter > _MOST:
        raise Error("ValueError: " + where + ": maxfev and maxiter must be at most 16777216")
    return o^


@fieldwise_init
struct _Row(Copyable, Movable):
    """One linear row of the caller's: where its words stand in the block, and how its sides are read (sign g . x <=
    sign h)."""

    var at: Int
    var sign: Float32


def _append_row(mut rows: List[Float32], p: FreeProblem, r: _Row, free: List[Int], x: List[Float32],
                shift: List[Float32]):
    """The row over the free variables' z: x = shift + scale z, the held ones at their values."""
    var n = p.n
    var held = List[Bool](length=n, fill=True)
    for k in range(len(free)):  # admission: the free variables
        held[free[k]] = False
    var h = p.block[r.at + n]
    for j in range(n):  # admission: the held variables' part
        if held[j]:
            h = _nd_sub(h, _nd_mul(p.block[r.at + j], x[j]))
    for k in range(len(free)):  # admission: one row's words
        var g = p.block[r.at + free[k]]
        h = _nd_sub(h, _nd_mul(g, shift[k]))
        rows.append(_nd_mul(r.sign, _nd_mul(g, shift[len(free) + k])))
    rows.append(_nd_mul(r.sign, h))


def _message(cobyla: Bool, status: Int, missed: Bool) -> String:
    if status == CQ_FIXED:
        return "All variables are fixed by the bound constraints"
    if cobyla:
        if missed:
            return ("Did not converge to a solution satisfying the constraints. See `maxcv` for the magnitude of the "
                    + "violation.")
        var why = String("rounding errors are becoming damaging.")
        if status == CB_SMALL_RADIUS:
            why = String("the trust region radius reaches its lower bound.")
        elif status == CB_TARGET:
            why = String("the target function value is achieved.")
        elif status == 3:
            why = String("the objective function has been evaluated MAXFUN times.")
        elif status == 20:
            why = String("the maximal number of trust region iterations has been reached.")
        return "Return from COBYLA because " + why
    if status == CQ_RADIUS:
        return "The lower bound for the trust-region radius has been reached"
    if status == CQ_TARGET:
        return "The target objective function value has been reached"
    if status == CQ_MAXFEV_:
        return "The maximum number of function evaluations has been exceeded"
    if status == CQ_LINALG:
        return "A linear algebra error occurred"
    return "The maximum number of iterations has been exceeded"


struct FreeAnswer(Movable):
    """The starts' answers: x, then the FI_* words, a row a start; the tolerance their violations are judged by."""

    var n: Int
    var words: List[Float32]
    var ctol: Float32
    var cobyla: Bool

    def __init__(out self, n: Int, var words: List[Float32], ctol: Float32, cobyla: Bool):
        self.n = n
        self.words = words^
        self.ctol = ctol
        self.cobyla = cobyla

    def info(self, t: Int, word: Int) -> Float32:
        return self.words[t * free_row(self.n) + self.n + word]

    def status(self, t: Int) -> Int:
        return Int(self.info(t, FI_STATUS))

    def missed(self, t: Int) -> Bool:
        return not (self.info(t, FI_MAXCV) <= self.ctol)

    def ok(self, t: Int) -> Bool:
        """scipy's success of each method: it ended by itself, or on its target, at a point the constraints allow."""
        var s = self.status(t)
        return (s == CB_SMALL_RADIUS or s == CB_TARGET or s == CQ_FIXED) and not self.missed(t)

    def message(self, t: Int) -> String:
        return _message(self.cobyla, self.status(t), self.missed(t))


def _held_answer(p: FreeProblem, x: List[Float32], values: List[Float32], iq: Int, eq: Int,
                 mut words: List[Float32]):
    """Every variable held by its bounds: the one point there is, its value and its violation."""
    var n = p.n
    var row = 1 + iq + eq
    for t in range(p.count):  # driver-loop: over the problems
        var most = Float32(0)
        for i in range(p.meq + p.mineq):  # small-loop(over the linear rows)
            var c = -p.block[i * (n + 1) + n]
            for j in range(n):  # small-loop(over the variables)
                c = _nd_add(c, _nd_mul(p.block[i * (n + 1) + j], x[j]))
            most = opt_max(most, opt_abs(c) if i < p.meq else -c)
        for i in range(iq + eq):  # small-loop(over the programs' values)
            var c = values[t * row + 1 + i]
            most = opt_max(most, c if i < iq else opt_abs(c))
        words.extend(Span(x))
        words.append(Float32(CQ_FIXED))
        words.append(values[t * row])
        words.append(most)
        words.append(Float32(1))
        words.append(Float32(0))


struct FreeRequest(Movable):
    """What the two launches read (optimize/free_body.mojo FS_* and FQ_*) and how much they hold."""

    var a: List[Float32]
    var q: List[Int32]
    var x: List[Float32]  # the held variables' values
    var nf: Int
    var points: Int       # the first points of a start
    var row: Int          # their words each: 1 + iq + eq
    var iq: Int
    var per: Int          # a unit's scratch
    var value_work: Int
    var solve_work: Int
    var parts: LentParts  # what of `a` lies on the device
    var bad: Int          # the word of `s` that says a start lent there is not finite (0: no start was): the last of the run's own

    def __init__(out self, var a: List[Float32], var q: List[Int32], var x: List[Float32], nf: Int, points: Int,
                 row: Int, iq: Int, per: Int, value_work: Int, solve_work: Int, var parts: LentParts, bad: Int):
        self.parts = parts^
        self.bad = bad
        self.a = a^
        self.q = q^
        self.x = x^
        self.nf = nf
        self.points = points
        self.row = row
        self.iq = iq
        self.per = per
        self.value_work = value_work
        self.solve_work = solve_work


def _starts_there[OP: Int, DEVICE: Bool](run: SearchRun[DEVICE], count: Int, bad: Int, where: String) raises:
    """Lane w1318: the starts of a call that lent x0 on the device, made there (optimize/free_body.mojo `free_start_unit`), and
    scipy's refusal of one that is not finite, by one word read back: before the solve, so none runs from such a start. Before,
    x0 came home and each start was made and tested on the host. Once per such call."""
    run.run[OP](count)
    if run.words(bad, 1)[0] != Float32(0):
        raise Error("ValueError: " + where + ": x0 must hold finite numbers")


def _told[DEVICE: Bool](run: SearchRun[DEVICE], p: FreeProblem, mut kept: RowAnswers) raises -> List[Float32]:
    """The rows as `free_minimize` reads them: whole; or of a kept call (lane w1318) their FI_* words alone, the points held for
    the RESULT where they lie (optimize/row_answers.mojo)."""
    if kept.there:
        kept.hold(run)
        return kept.told(p.n, free_row(p.n), p.count)
    return run.words(0, p.count * free_row(p.n))


def free_solve[DEVICE: Bool](method: Int, p: FreeProblem, options: OptOptions, where: String,
                             mut notices: List[String], mut kept: RowAnswers) raises -> FreeAnswer:
    """The problems by COBYLA or COBYQA. `kept.there`: x stays on the device, held in `kept`; it is made False where every
    variable is held by its bounds, whose numbers are then the answer."""
    var o = _settings(options, method, p, where, notices)
    var cobyla = method == MIN_COBYLA
    var w = free_request(method, p, o, List[Float32](), where)
    var a = List[Float32]()
    swap(a, w.a)
    var q = List[Int32]()
    swap(q, w.q)
    var answers = p.count * free_row(p.n)
    var values = p.count * w.points * w.row
    var state = answers + values + (1 if w.bad > 0 else 0)
    if w.nf == 0:
        kept.there = False
    if p.asked.on or p.eq_asked.on or p.iq_asked.on:
        # lane w1254: solved in rounds (optimize/asked_search.mojo), a start a unit, its first points among its evaluations
        var saved = 0
        if w.nf > 0:
            var under = Int(q[FQ_UNDER])
            var keep = Int(q[FQ_KEEP])
            var eq = w.row - 1 - w.iq
            saved = cobyla_saved_words(w.nf, cobyla_constraints(under, w.iq, eq), keep) if cobyla else cobyqa_saved_words(
                w.nf, under, p.meq, w.iq, eq, keep)
        var solve = AskedSolve[DEVICE](a^, q, AskedProgram(asked_again(p.asked), p.n, False),
                                       AskedProgram(asked_again(p.eq_asked), p.n, False),
                                       AskedProgram(asked_again(p.iq_asked), p.n, False), p.n, p.count, state, saved,
                                       w.per, w.nf * w.nf * w.nf + 1, w.parts, where)
        if w.bad > 0:
            _starts_there[SU_ASKED_FREE_START](solve.run, p.count, w.bad, where)
        if cobyla:
            solve.solve[SU_ASKED_COBYLA]()
        else:
            solve.solve[SU_ASKED_COBYQA]()
        if w.nf == 0:
            var one = List[Float32](capacity=answers)
            _held_answer(p, w.x, solve.run.words(answers, values), w.iq, w.row - 1 - w.iq, one)
            return FreeAnswer(p.n, one^, Float32(o.ctol), cobyla)
        return FreeAnswer(p.n, _told(solve.run, p, kept), Float32(o.ctol), cobyla)
    var r = SearchRun[DEVICE](a^, q^, state, w.per, p.count * w.points, w.solve_work, w.parts.room)
    r.lend(w.parts)
    if w.bad > 0:
        _starts_there[SU_FREE_START](r, p.count, w.bad, where)
    r.run[SU_FREE_POINT](p.count * w.points, w.value_work)
    if w.nf == 0:
        var words = List[Float32](capacity=answers)
        _held_answer(p, w.x, r.words(answers, values), w.iq, w.row - 1 - w.iq, words)
        return FreeAnswer(p.n, words^, Float32(o.ctol), cobyla)
    if cobyla:
        r.run[SU_COBYLA](p.count)
    else:
        r.run[SU_COBYQA](p.count)
    return FreeAnswer(p.n, _told(r, p, kept), Float32(o.ctol), cobyla)


def free_request(method: Int, p: FreeProblem, o: _Settings, program: List[Float32], where: String) raises -> FreeRequest:
    """The request block of the problems: the free variables and their scale, the rows, the starts (p.x0 0: zeros), the
    settings. `program`: the objective's words where the caller holds them as a list, else empty and at p.a."""
    var cobyla = method == MIN_COBYLA
    var n = p.n
    var rows_at = (p.meq + p.mineq) * (n + 1)
    # the variables a solve moves; the others stand at their bounds' value
    var free = List[Int]()
    var x = List[Float32](length=n, fill=Float32(0))
    var lo = List[Float32]()
    var hi = List[Float32]()
    var closed = True
    for j in range(n):  # admission: the variables' bounds
        var l = p.block[rows_at + j]
        var h = p.block[rows_at + n + j]
        if not (l > Float32(-1.0e30)):  # (a NaN too)
            l = -_nd_inf()
        if not (h < Float32(1.0e30)):
            h = _nd_inf()
        # (no lower bound: free. The width and the tolerance would both be infinite, and equal)
        if l > -_nd_inf() and _nd_sub(h, l) <= _nd_mul(Float32(10) * _EPS, opt_max(Float32(1), opt_abs(l))):
            x[j] = _nd_add(l, _nd_mul(Float32(0.5), _nd_sub(h, l)))
            continue
        free.append(j)
        lo.append(l)
        hi.append(h)
        closed = closed and l > -_nd_inf() and h < _nd_inf()
    var nf = len(free)
    var shift = List[Float32](length=2 * max(nf, 1), fill=Float32(0))
    for k in range(nf):  # admission: the free variables
        shift[nf + k] = Float32(1)
        if o.scale and closed and not cobyla:
            var half = _nd_mul(Float32(0.5), _nd_sub(hi[k], lo[k]))
            shift[k] = _nd_add(lo[k], half)
            shift[nf + k] = half
            lo[k] = Float32(-1)
            hi[k] = Float32(1)
    var rhobeg = Float32(o.rhobeg)
    var rhoend = opt_max(Float32(o.rhoend), _EPS)
    if not cobyla:
        for k in range(nf):  # admission: the first radius reaches over no box
            var half = _nd_mul(Float32(0.5), _nd_sub(hi[k], lo[k]))
            rhobeg = opt_min(rhobeg, half)
            rhoend = opt_min(rhoend, half)
    # the linear rows, all as g . z <= h; COBYLA's bounds are rows too, and its equalities two
    var rows = List[Float32]()
    var under = 0
    if cobyla:
        for k in range(2 * nf):  # admission: the bounds
            var up = k >= nf
            var b = hi[k - nf] if up else lo[k]
            if not (opt_abs(b) < _nd_inf()):
                continue
            for i in range(nf):  # admission: one row's words
                rows.append(Float32(0) if i != k % nf else (Float32(1) if up else Float32(-1)))
            rows.append(b if up else -b)
            under += 1
        for i in range(2 * p.meq):  # admission: the equalities, from both sides
            _append_row(rows, p, _Row((i // 2) * (n + 1), Float32(-1.0) if i % 2 == 0 else Float32(1.0)), free, x, shift)
        under += 2 * p.meq
    for i in range(p.mineq):  # admission: the inequalities
        _append_row(rows, p, _Row((p.meq + i) * (n + 1), Float32(-1)), free, x, shift)
    under += p.mineq
    if not cobyla:
        for i in range(p.meq):  # admission: the equalities
            _append_row(rows, p, _Row(i * (n + 1), Float32(1)), free, x, shift)
    var iq = rule_rows(p.iq, p.iq_asked.on)
    var eq = rule_rows(p.eq, p.eq_asked.on)
    var rule_slots = 0
    if iq > 0 and not p.iq_asked.on:
        rule_slots = plan_slots(p.iq)
    if eq > 0 and not p.eq_asked.on:
        rule_slots = max(rule_slots, plan_slots(p.eq))
    var constrained = under + p.meq + iq + eq > 0
    # the starts, inside the bounds
    var starts = List[Float32](capacity=p.count * nf)
    if p.x0 == 0 or p.lent & 1 != 0:  # (a start on the device is made there: `_starts_there`)
        starts.resize(p.count * nf, Float32(0))
    else:
        var src = _F32P(unsafe_from_address=p.x0)
        for t in range(p.count):  # admission: the problems' starts
            for k in range(nf):  # admission: one start
                var v = _nd_div(_nd_sub(src[unsafe_offset=t * p.x0_stride + free[k]], shift[k]), shift[nf + k])
                if not (opt_abs(v) < _nd_inf()):
                    raise Error("ValueError: " + where + ": x0 must hold finite numbers")
                starts.append(opt_max(opt_min(v, hi[k]), lo[k]))
    var points = 1 if nf == 0 else (nf + 1 if cobyla else cobyqa_points(nf))
    var a = List[Float32](length=FS_LEN, fill=Float32(0))
    a[FS_RHOBEG] = rhobeg
    a[FS_RHOEND] = rhoend
    a[FS_CTOL] = Float32(o.ctol)
    a[FS_TARGET] = Float32(o.target)
    a[FS_ALPHA] = Float32(p.alpha)
    var q = List[Int32](length=FQ_LEN, fill=Int32(0))
    q[FQ_METHOD] = Int32(FREE_COBYLA if cobyla else FREE_COBYQA)
    q[FQ_N] = Int32(n)
    q[FQ_FREE] = Int32(nf)
    q[FQ_KIND] = Int32(p.kind)
    q[FQ_M] = Int32(p.m)
    q[FQ_A] = Int32(len(a))
    var a_count = p.a_words if p.a_stride == 0 else p.count * p.a_stride
    var parts = LentParts()  # lane w1318: the data and the args on the device keep their places; the run copies them there
    if len(program) > 0:
        a.extend(Span(program))
    elif a_count > 0 and p.lent & 2 != 0:
        _ = parts.hold(a, p.a, a_count)
    elif a_count > 0:
        a.extend(Span(unsafe_ptr=_F32P(unsafe_from_address=p.a), length=a_count))
    p.bound.onto(Int(q[FQ_A]), parts)
    q[FQ_B] = Int32(len(a))
    var b_count = p.b_words if p.b_stride == 0 else p.count * p.b_stride
    if b_count > 0 and p.lent & 4 != 0:
        _ = parts.hold(a, p.b, b_count)
    elif b_count > 0:
        a.extend(Span(unsafe_ptr=_F32P(unsafe_from_address=p.b), length=b_count))
    q[FQ_SA] = Int32(p.a_stride)
    q[FQ_SB] = Int32(p.b_stride)
    q[FQ_HELD] = Int32(block_put(a, x))
    q[FQ_SHIFT] = Int32(block_put(a, shift))
    q[FQ_X0] = Int32(block_put(a, starts))
    q[FQ_LO] = Int32(block_put(a, lo))
    q[FQ_HI] = Int32(block_put(a, hi))
    q[FQ_ROWS] = Int32(block_put(a, rows))
    q[FQ_UNDER] = Int32(under)
    q[FQ_EQUAL] = Int32(0 if cobyla else p.meq)
    q[FQ_IQ] = Int32(block_put(a, p.iq))
    q[FQ_IQ_COUNT] = Int32(iq)
    q[FQ_EQ] = Int32(block_put(a, p.eq))
    q[FQ_EQ_COUNT] = Int32(eq)
    q[FQ_RULE_SLOTS] = Int32(rule_slots)
    var maxfev = max(o.maxfev, nf + 2) if cobyla else o.maxfev  # PRIMA's least
    q[FQ_MAXFEV] = Int32(maxfev)
    q[FQ_MAXITER] = Int32(o.maxiter)
    q[FQ_POINTS] = Int32(points)
    var keep = min(_KEPT, maxfev) if constrained else 1
    q[FQ_KEEP] = Int32(keep)
    var answers = p.count * free_row(n)
    q[FQ_VALUES] = Int32(answers)
    for k in range(nf):  # admission: the free variables' places
        q.append(Int32(free[k]))
    var one = iq + eq + free_eval_scratch(n, p.m, rule_slots)
    var per = nf + one
    if nf > 0:
        var m = cobyla_constraints(under, iq, eq)
        per = max(per, cobyla_scratch(nf, m, keep, one) if cobyla else cobyqa_scratch(
            nf, under, p.meq, iq, eq, keep, one))
    var value_work = max(p.a_words, n * n) + len(p.iq) + len(p.eq)
    var solve_work = maxfev * (value_work + nf * nf * (nf if cobyla else 27 * nf * nf))
    var bad = 0
    if p.lent & 1 != 0 and nf > 0:  # the caller's starts, the last words of the block: the host makes none of them
        q[FQ_RAW_STRIDE] = Int32(p.x0_stride)
        q[FQ_RAW] = Int32(parts.hold(a, p.x0, p.count * n if p.x0_stride > 0 else n, True))
        bad = answers + p.count * points * (1 + iq + eq)
        q[FQ_BAD] = Int32(bad)
    return FreeRequest(a^, q^, x^, nf, points, 1 + iq + eq, iq, per, value_work, solve_work, parts^, bad)


def free_hop_request(method: Int, n: Int, m: Int, plan: List[Float32], bound: LentParts, limits: List[Float32], tol_given: Bool,
                     tol: Float64, limit: Int, where: String) raises -> FreeRequest:
    """basinhopping's local searches by COBYLA or COBYQA (optimize/hop_free_body.mojo): one problem of the program
    `plan` (m scratch words; `bound`: its args that lie on the device) inside `limits` (lb, ub), whose start the walk gives. `limit`:
    the search's most evaluations (COBYLA) or iterations (COBYQA), 0 for the method's own."""
    var p = FreeProblem(OBJ_USER, n, m, 1, False)
    p.bound = bound.copy()
    p.a_words = len(plan)  # (x0 stays 0: the request holds a start's words, which the walk writes over)
    p.block = limits.copy()
    p.tol_given = tol_given
    p.tol = tol
    var unsaid = List[String]()
    var o = _settings(OptOptions(), method, p, where, unsaid)
    if limit > 0:
        if method == MIN_COBYLA:
            o.maxfev = limit
        else:
            o.maxiter = limit
    return free_request(method, p, o, plan, where)


def free_minimize[DEVICE: Bool](method: Int, p: FreeProblem, options: OptOptions, var notices: List[String],
                                where: String, result: Int) raises:
    """The RESULT of one call: scipy's x, fun, status, success, message, nfev and maxcv, and nit (which scipy's COBYLA
    leaves out)."""
    var kept = RowAnswers(p.there)
    var s = free_solve[DEVICE](method, p, options, where, notices, kept)
    var one = List[Int]()
    if p.batched:
        one.append(p.count)
    var row = free_row(p.n)
    var x = List[Float32](capacity=p.count * p.n)
    var funs = List[Float32](capacity=p.count)
    var over = List[Float32](capacity=p.count)
    var codes = List[Float32](capacity=2 * p.count)
    var texts = List[String]()
    for t in range(p.count):  # driver-loop: over the problems (PACK of their answers)
        if not kept.there:
            for j in range(p.n):  # PACK: one problem's x
                x.append(s.words[t * row + j])
        funs.append(s.info(t, FI_FUN))
        over.append(s.info(t, FI_MAXCV))
        codes.append(Float32(s.status(t)))
        codes.append(Float32(1 if s.ok(t) else 0))
        texts.append(s.message(t))
    var fields = List[ResultArray]()
    if kept.there:  # lane w1318: gathered where the solve left it, into the RESULT's own device words
        kept.row(fields, "x", 0, p.n, row, p.count, opt_out_shape(p.batched, p.count, p.n))
    else:
        fields.append(opt_put("x", x, 0, opt_out_shape(p.batched, p.count, p.n)))
    fields.append(opt_put("fun", funs, 0, one))
    fields.append(opt_put_column("status", codes, 0, 2, one, False))
    fields.append(opt_put_column("success", codes, 1, 2, one, True))
    fields.append(f5_text_field("message", texts, 1 if p.batched else 0))
    fields.append(opt_put_column("nfev", s.words, p.n + FI_NFEV, row, one, False))
    fields.append(opt_put("maxcv", over, 0, one))
    fields.append(opt_put_column("nit", s.words, p.n + FI_NIT, row, one, False))
    kept.give(fields)
    opt_mint_noted(fields^, notices, MEMBER_NOTICE_CATEGORY_OPTIMIZE, result)
