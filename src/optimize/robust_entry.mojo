# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""optimize.minimize_robust BEHIND THE C INTERFACE (operation 33 of the optimize family's function entry): a program's worst case, its mean or the mean of its
worst part over scenarios, minimized, with a constraint that holds in every scenario or in most. optimize/robust_program.mojo writes the problem as
two programs; minimize's own SLSQP over programs solves it on this library's column (optimize/rules_fn_run.mojo `ruled_run`).

THE REQUEST (optimize/optimize_fn_entry.mojo's layout; this function's own words): arrays 0 x0, 1 scenarios (S, p), 2 args, 3 and 4 the bounds of x (one
number or n); ints 56 the dtype word of x0, which a session may lend on the device, 71 the measure (ROBUST_*), 72 fun's handle, 73 the constraint's (0: none),
74 maxiter; floats 0 level, 1 chance, 2 tol.
THE ANSWER: x, where x0 lies, and minimize's fun (the measure's value), status, success, message, nit and nfev.
OF MORE THAN ROBUST_MOST SCENARIOS (lane w1432) the rows are written for a set of them that grows until the solution breaks none of the others
(optimize/robust_sets.mojo): several solves, each from the last one's solution, whose iterations are counted together. A mean, and a tail of more scenarios
than a set holds, are sums that the solve asks of every scenario side by side (optimize/robust_rounds.mojo THE WHOLE CALL). An x0 on the device comes home.

CARE: once a call; the scenarios and args are constants of the programs and are read on the host. State: none. Unsafe memory operations: none but the
family's typed views of lent addresses."""
from autograd.program_literals import ProgramLiterals
from core.device_lent import LentAnswers, device_view, lent_home
from core.device_write import on_device
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_count, f5_lent, f5_shape_text, f5_text_field,
)
from core.member_dtypes import MEMBER_F32
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_OPTIMIZE
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import ResultArray
from optimize.device import _opt_ctx, _up, opt_place
from optimize.fn_shared import opt_mint_noted, opt_objective_record, opt_put, opt_put_column, opt_shape, opt_with_args
from optimize.lent_parts import I_DTYPE, LentParts
from optimize.opt_run import opt_min_message, opt_min_status
from optimize.robust_program import (
    ROBUST_ALL_MOST, ROBUST_CVAR, ROBUST_EXPECTATION, ROBUST_MOST, ROBUST_PARTED, ROBUST_ROWS, ROBUST_SUMMED, RobustLayout, robust_checked,
    robust_objective, robust_rules,
)
from optimize.robust_rounds import ROBUST_PARTS, RobustAsked, RobustFound, robust_rounds
from optimize.robust_sets import ROBUST_ROUNDS, RobustSets, robust_near
from optimize.row_answers import RowAnswers
from optimize.rules_body import rules_row
from optimize.rules_fn_run import RuledProblem, ruled_run, ruled_told
from optimize.words import MI_ITER, MI_NFEV, MIN_MAXITER, MIN_SUCCESS
from usermodel.lower import UmRecord

comptime OPTIMIZE_FN_ROBUST = 33

comptime _WHERE = "mojolearn.optimize.minimize_robust"
comptime _I_MEASURE = 71
comptime _I_FUN = 72
comptime _I_RULE = 73
comptime _I_MAXITER = 74


def _finite(values: List[Float32], name: String) raises:
    for k in range(len(values)):  # admission: a small array of the call, once
        if not (abs(values[k]) <= Float32.MAX):
            raise Error("ValueError: " + String(_WHERE) + ": " + name + " must not contain infs or NaNs")


def _side(a: F5IntPtr, q: F5IntPtr, which: Int, name: String, n: Int, at: Int, mut bounds: List[Float32]) raises:
    """One side of x's bounds, a number a variable or one for all, behind word `at` of `bounds`."""
    if a[unsafe_offset=which] == 0:
        return
    var count = f5_count(opt_shape(q, which))
    if count != 1 and count != n:
        raise Error("ValueError: " + String(_WHERE) + ": " + name + " holds one number or one for each of the " + String(n) + " variables")
    var given = f5_lent[DType.float32](a[unsafe_offset=which], count)
    for j in range(n):  # admission: the variables
        var v = given[j if count == n else 0]
        if v != v:
            raise Error("ValueError: " + String(_WHERE) + ": " + name + " must not contain NaNs")
        bounds[at + j] = v


def robust_run(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """`optimize.minimize_robust` (module note)."""
    var where = String(_WHERE)
    if a[unsafe_offset=0] == 0 or a[unsafe_offset=1] == 0:
        raise Error("TypeError: " + where + ": x0 and scenarios are required")
    var x_shape = opt_shape(q, 0)
    var s_shape = opt_shape(q, 1)
    if len(x_shape) != 1 or x_shape[0] < 1:
        raise Error("ValueError: " + where + ": x0 is one start, (n,); got shape " + f5_shape_text(x_shape))
    if len(s_shape) != 2 or s_shape[0] < 1 or s_shape[1] < 1 or s_shape[0] > ROBUST_ALL_MOST:
        raise Error("ValueError: " + where + ": scenarios has a row a scenario, (S, p), S from 1 to " + String(ROBUST_ALL_MOST) + "; got shape "
                    + f5_shape_text(s_shape))
    if q[unsafe_offset=_I_FUN] == 0:
        raise Error("TypeError: " + where + ": no function: give fun, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of x "
                    + "and one scenario")
    var measure = q[unsafe_offset=_I_MEASURE]
    var level = f[unsafe_offset=0]
    var chance = f[unsafe_offset=1]
    if measure == ROBUST_CVAR and not (level >= 0.0 and level < 1.0):
        raise Error("ValueError: " + where + ": level must be in [0, 1)")
    if not (chance >= 0.0 and chance < 1.0):
        raise Error("ValueError: " + where + ": chance must be in [0, 1)")
    if q[unsafe_offset=_I_MAXITER] < 1 or not (f[unsafe_offset=2] > 0.0):
        raise Error("ValueError: " + where + ": maxiter must be at least 1 and tol positive")
    var n = x_shape[0]
    var count = s_shape[0]
    var numbers = f5_count(opt_shape(q, 2)) if a[unsafe_offset=2] != 0 else 0
    var scenarios = f5_lent[DType.float32](a[unsafe_offset=1], count * s_shape[1])
    var args = f5_lent[DType.float32](a[unsafe_offset=2], numbers)
    _finite(scenarios, String("scenarios"))
    _finite(args, String("args"))
    var wrong = String(" must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program")
    var has_rule = q[unsafe_offset=_I_RULE] != 0
    var objective = opt_objective_record(q[unsafe_offset=_I_FUN], where, "fun" + wrong)
    robust_checked(objective, String("fun"), n, s_shape[1], numbers, where)
    var rule_handle = q[unsafe_offset=_I_RULE] if has_rule else q[unsafe_offset=_I_FUN]  # (read only with has_rule)
    var rule = opt_objective_record(rule_handle, where, "constraint" + wrong)
    if has_rule:
        robust_checked(rule, String("constraint"), n, s_shape[1], numbers, where)
    var there = on_device(q[unsafe_offset=I_DTYPE])
    if count <= ROBUST_MOST:
        var at = RobustLayout(n, count, count, count, measure, has_rule, chance, ROBUST_ROWS, ROBUST_ROWS)
        var plan = List[Float32]()
        var rules = List[Float32]()
        var p = _problem(a, q, f, at, objective, rule, has_rule, scenarios, scenarios, args, plan, rules)
        var starts = List[Float32](length=at.count, fill=Float32(0))
        _solved(a, p, at, starts^, there, plan, rules, x_shape, result)
        return
    # MORE SCENARIOS THAN A SOLVE HAS ROWS (optimize/robust_rounds.mojo THE WHOLE CALL)
    var x = lent_home(a[unsafe_offset=0], n) if there else f5_lent[DType.float32](a[unsafe_offset=0], n)
    _finite(x, String("x0"))
    var asks = RobustAsked(measure, level, has_rule, chance, count, f[unsafe_offset=2])
    var rounded = ProgramLiterals()
    var f_plan = opt_with_args(objective.lowered(List[Int](), rounded), args, where)
    var g_plan = List[Float32]()
    if has_rule:
        g_plan = opt_with_args(rule.lowered(List[Int](), rounded), args, where)
    var sets = RobustSets[not MEMBER_ROUTE_COLUMN_HOST](n, s_shape[1], f_plan, g_plan, scenarios, asks.fold_f == ROBUST_ROWS,
                                                        has_rule and asks.fold_g == ROBUST_ROWS)
    if measure == ROBUST_EXPECTATION:
        sets.meant()
    elif asks.fold_f == ROBUST_SUMMED:
        sets.mass[0] = asks.mass_f
    if asks.fold_g == ROBUST_SUMMED:
        sets.mass[1] = asks.mass_g
    sets.begin(x, asks.need_f(), asks.need_g())
    var nit = 0
    var nfev = 0
    var found = RobustFound(x)
    _settled(a, q, f, objective, rule, args, asks, asks.fold_f, asks.fold_g, 0, 0, sets, found, nit, nfev, where)
    var tail_f = measure == ROBUST_CVAR and asks.fold_f == ROBUST_SUMMED
    var tail_g = asks.fold_g == ROBUST_SUMMED
    if tail_f or tail_g:
        var near = found.copy()
        for _ in range(ROBUST_PARTS):  # driver-loop: over the solves of a tail in two parts
            var apart_f = 0
            var apart_g = 0
            var level_f = Float32(0)
            var level_g = Float32(0)
            if tail_f and not sets.parted(0, near.x, asks.mass_f, level_f, apart_f):
                break
            if tail_g and not sets.parted(1, near.x, asks.mass_g, level_g, apart_g):
                break
            if tail_f:
                near.t = level_f
            if tail_g:
                near.c = level_g
            _settled(a, q, f, objective, rule, args, asks, ROBUST_PARTED if tail_f else asks.fold_f, ROBUST_PARTED if tail_g else asks.fold_g, apart_f,
                     apart_g, sets, near, nit, nfev, where)
            if near.status != MIN_SUCCESS:
                break
            if ((not tail_f or sets.crossed(0, near.x, near.t) <= robust_near(asks.tol, near.t))
                    and (not tail_g or sets.crossed(1, near.x, near.c) <= robust_near(asks.tol, near.c))):
                found = near.copy()
                break
    _told(found.x, found.value, found.status, nit, nfev, there, x_shape, result)


def _settled[DEVICE: Bool](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, objective: UmRecord, rule: UmRecord, args: List[Float32], asks: RobustAsked,
                           fold_f: Int, fold_g: Int, apart_f: Int, apart_g: Int, mut sets: RobustSets[DEVICE], mut found: RobustFound, mut nit: Int,
                           mut nfev: Int, where: String) raises:
    """The problem solved from `found` until no scenario of a set that grows is broken, the solution into `found`. `apart_f`, `apart_g`: of a tail in two
    parts, the scenarios of its sum."""
    for _ in range(ROBUST_ROUNDS):  # driver-loop: over the solves of a growing set
        var of_f = sets.rows(False) if fold_f != ROBUST_SUMMED else List[Float32]()
        var of_g = sets.rows(True) if fold_g != ROBUST_SUMMED else List[Float32]()
        var at = RobustLayout(sets.n, sets.count, len(of_f) // sets.p, len(of_g) // sets.p, asks.measure, asks.has_rule, asks.chance, fold_f, fold_g)
        var plan = List[Float32]()
        var rules = List[Float32]()
        var p = _problem(a, q, f, at, objective, rule, asks.has_rule, of_f, of_g, args, plan, rules)
        var starts = List[Float32](length=at.count, fill=Float32(0))
        for j in range(at.n):  # admission: the start
            starts[j] = found.x[j]
        if at.t >= 0:
            starts[at.t] = found.t
        if at.centre >= 0:
            starts[at.centre] = found.c
        var words: List[Float32]
        if fold_f == ROBUST_ROWS and fold_g == ROBUST_ROWS:
            var some = ruled_run[DEVICE](p, starts, 0, 1, plan, List[Float32](), rules, LentParts())
            words = some.words(0, rules_row(at.count))
        else:
            sets.lined(at.line_f(apart_f, asks.mass_f), at.line_g(apart_g, asks.mass_g))
            words = robust_rounds[DEVICE](p, starts, plan, rules, at, sets, where)
        found.taken(words, at)
        nit += Int(words[2 * at.count + MI_ITER])
        nfev += Int(words[2 * at.count + MI_NFEV])
        if found.status != MIN_SUCCESS or sets.grow(found.x, found.t, found.c, asks.tol, where):
            return
    found.status = MIN_MAXITER


def _told(x: List[Float32], value: Float32, status: Int, nit: Int, nfev: Int, there: Bool, x_shape: List[Int], result: Int) raises:
    """The RESULT of a call of several solves; x where x0 lies."""
    var fields = List[ResultArray]()
    var room = LentAnswers(there)
    if there:
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            opt_place(room.make("x", MEMBER_F32, x_shape, 4 * len(x), 0), Int(x.unsafe_ptr()), len(x))
            _opt_ctx().synchronize()  # (the copy reads x until here)
    else:
        fields.append(opt_put("x", x, 0, x_shape))
    _numbers_told(fields, value, status, nit, nfev)
    room.give_into(fields)
    _ = len(x)  # read through its address above
    opt_mint_noted(fields^, List[String](), MEMBER_NOTICE_CATEGORY_OPTIMIZE, result)


def _numbers_told(mut fields: List[ResultArray], value: Float32, status: Int, nit: Int, nfev: Int) raises:
    """The fields after x."""
    var one = List[Int]()
    var words: List[Float32] = [value, Float32(opt_min_status(status, False, True)), Float32(1 if status == MIN_SUCCESS else 0), Float32(nit), Float32(nfev)]
    fields.append(opt_put("fun", words, 0, one))
    fields.append(opt_put_column("status", words, 1, 5, one, False))
    fields.append(opt_put_column("success", words, 2, 5, one, True))
    fields.append(f5_text_field("message", [opt_min_message(status, False, True)], 0))
    fields.append(opt_put_column("nit", words, 3, 5, one, False))
    fields.append(opt_put_column("nfev", words, 4, 5, one, False))


def _problem(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, at: RobustLayout, objective: UmRecord, rule: UmRecord, has_rule: Bool, of_f: List[Float32],
             of_g: List[Float32], args: List[Float32], mut plan: List[Float32], mut rules: List[Float32]) raises -> RuledProblem:
    """One problem over f's scenarios `of_f` and g's `of_g`: its two programs into `plan` and `rules`, and its settings."""
    var rounded = ProgramLiterals()
    if at.fold_f == ROBUST_ROWS:
        plan = robust_objective(objective, at, of_f, args, f[unsafe_offset=0]).lowered(List[Int](), rounded)
    if at.rows(has_rule) > 0:
        rules = robust_rules(objective, rule, has_rule, at, of_f, of_g, args, f[unsafe_offset=1]).lowered(List[Int](), rounded)
    var p = RuledProblem(at.count)
    p.maxiter = q[unsafe_offset=_I_MAXITER]
    p.acc = f[unsafe_offset=2]
    _side(a, q, 3, String("bounds_lower"), at.n, 0, p.bounds)
    _side(a, q, 4, String("bounds_upper"), at.n, at.count, p.bounds)
    for s in range(at.of_f if at.excess >= 0 else 0):  # admission: what is no shortfall is 0
        p.bounds[at.excess + s] = Float32(0)
    for s in range(at.of_g if at.over >= 0 else 0):  # admission: as above
        p.bounds[at.over + s] = Float32(0)
    if at.slack >= 0:
        p.bounds[at.slack] = Float32(0)
    if at.fold_f == ROBUST_ROWS:  # (else the rounds size what there is: optimize/rules_fn_run.mojo `ruled_asked_begun`)
        p.slots_of(plan, List[Float32](), rules)
    return p^


def _solved(a: F5IntPtr, p: RuledProblem, at: RobustLayout, var starts: List[Float32], there: Bool, plan: List[Float32], rules: List[Float32],
            x_shape: List[Int], result: Int) raises:
    """The whole call in one solve, from x0 where it lies, and its RESULT."""
    var n = at.n
    # the start: x0, and 0 for the problem's own variables
    var start_at = 0
    var room = LentAnswers(there)
    if not there:
        var given = f5_lent[DType.float32](a[unsafe_offset=0], n)
        _finite(given, String("x0"))
        for j in range(n):  # admission: the start
            starts[j] = given[j]
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if there:
            var ctx = _opt_ctx()
            start_at = room.room(at.count, True)
            var head = device_view[DType.float32](ctx, start_at, n)
            var given = _up(ctx, a[unsafe_offset=0], n, True)
            ctx.enqueue_copy(dst_buf=head, src_buf=given)
            _ = head^  # views: the lender and `room` hold the words to the run's wait
            _ = given^
    var stays = RowAnswers(there)
    var run = ruled_run[not MEMBER_ROUTE_COLUMN_HOST](p, starts, start_at, 1, plan, List[Float32](), rules, LentParts())
    var s = ruled_told(run, at.count, 1, stays)
    var row = rules_row(at.count)
    var fields = List[ResultArray]()
    if there:
        stays.row(fields, "x", 0, n, row, 1, x_shape)
    else:
        fields.append(opt_put("x", s.words, 0, x_shape))
    _numbers_told(fields, s.fun(0), s.code(0), s.nit(0), s.nfev(0))
    stays.give(fields)
    _ = room^  # the start's words, read by the run above
    opt_mint_noted(fields^, List[String](), MEMBER_NOTICE_CATEGORY_OPTIMIZE, result)
