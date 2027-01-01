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
(optimize/robust_sets.mojo): several solves, each from the last one's solution, whose iterations are counted together. An x0 on the device comes home for it.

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
    ROBUST_ALL_MOST, ROBUST_CVAR, ROBUST_EXPECTATION, ROBUST_MEAN_MOST, ROBUST_MOST, RobustLayout, robust_checked, robust_objective, robust_rules,
)
from optimize.robust_sets import ROBUST_ROUNDS, RobustSets, robust_tail
from optimize.row_answers import RowAnswers
from optimize.rules_body import rules_row
from optimize.rules_fn_run import RuledProblem, ruled_run, ruled_told
from optimize.words import MI_FUN, MI_ITER, MI_NFEV, MI_STATUS, MIN_MAXITER, MIN_SUCCESS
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
    if measure == ROBUST_EXPECTATION and s_shape[0] > ROBUST_MEAN_MOST:
        raise Error("ValueError: " + where + ": measure 'expectation' writes the function once for every scenario, and takes at most "
                    + String(ROBUST_MEAN_MOST) + "; got " + String(s_shape[0]) + ": give a sample of them")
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
    if count <= ROBUST_MOST or (measure == ROBUST_EXPECTATION and not has_rule):
        var at = RobustLayout(n, count, count, count, measure, has_rule, chance)
        var plan = List[Float32]()
        var rules = List[Float32]()
        var p = _problem(a, q, f, at, objective, rule, has_rule, scenarios, scenarios, args, plan, rules)
        var starts = List[Float32](length=at.count, fill=Float32(0))
        _ = _solved(a, p, at, starts^, True, there, plan, rules, x_shape, result)
        return
    # MORE SCENARIOS THAN A SOLVE HAS ROWS (optimize/robust_sets.mojo): a set of them, and as many solves as it takes
    var tail_f = robust_tail((1.0 - level) * Float64(count), count, String("measure 'cvar'"), where) if measure == ROBUST_CVAR else 0
    var tail_g = robust_tail(chance * Float64(count), count, String("chance"), where) if has_rule and chance > 0.0 else 0
    var x = lent_home(a[unsafe_offset=0], n) if there else f5_lent[DType.float32](a[unsafe_offset=0], n)
    _finite(x, String("x0"))
    var f_plan = List[Float32]()
    var g_plan = List[Float32]()
    var rounded = ProgramLiterals()
    if measure != ROBUST_EXPECTATION:
        f_plan = opt_with_args(objective.lowered(List[Int](), rounded), args, where)
    if has_rule:
        g_plan = opt_with_args(rule.lowered(List[Int](), rounded), args, where)
    var sets = RobustSets[not MEMBER_ROUTE_COLUMN_HOST](n, s_shape[1], f_plan, g_plan, scenarios)
    sets.begin(x, tail_f, tail_g)
    var t = Float32(0)
    var c = Float32(0)
    var nit = 0
    var nfev = 0
    for turn in range(ROBUST_ROUNDS):  # driver-loop: over the solves of a growing set
        var of_f = scenarios.copy() if measure == ROBUST_EXPECTATION else sets.rows(False)
        var of_g = sets.rows(True)
        var at = RobustLayout(n, count, len(of_f) // s_shape[1], len(of_g) // s_shape[1], measure, has_rule, chance)
        var plan = List[Float32]()
        var rules = List[Float32]()
        var p = _problem(a, q, f, at, objective, rule, has_rule, of_f, of_g, args, plan, rules)
        var starts = List[Float32](length=at.count, fill=Float32(0))
        for j in range(n):  # admission: the start
            starts[j] = x[j]
        if at.t >= 0:
            starts[at.t] = t
        if at.centre >= 0:
            starts[at.centre] = c
        var words = _solved(a, p, at, starts^, False, False, plan, rules, x_shape, 0)
        for j in range(n):  # admission: the solution
            x[j] = words[j]
        t = words[at.t] if at.t >= 0 else Float32(0)
        c = words[at.centre] if at.centre >= 0 else Float32(0)
        var status = Int(words[2 * at.count + MI_STATUS])
        nit += Int(words[2 * at.count + MI_ITER])
        nfev += Int(words[2 * at.count + MI_NFEV])
        var whole = status != MIN_SUCCESS or sets.grow(x, t, c, Float32(f[unsafe_offset=2]), where)
        if whole or turn == ROBUST_ROUNDS - 1:
            if not whole:
                status = MIN_MAXITER
            _told(x, words[2 * at.count + MI_FUN], status, nit, nfev, there, x_shape, result)
            return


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
    p.slots_of(plan, List[Float32](), rules)
    return p^


def _solved(a: F5IntPtr, p: RuledProblem, at: RobustLayout, var starts: List[Float32], first: Bool, there: Bool, plan: List[Float32],
            rules: List[Float32], x_shape: List[Int], result: Int) raises -> List[Float32]:
    """One solve. `first`: the whole call, from x0 where it lies, its RESULT minted here; else from `starts`, and its words are answered."""
    if not first:
        var some = ruled_run[not MEMBER_ROUTE_COLUMN_HOST](p, starts, 0, 1, plan, List[Float32](), rules, LentParts())
        return some.words(0, rules_row(at.count))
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
    return List[Float32]()
