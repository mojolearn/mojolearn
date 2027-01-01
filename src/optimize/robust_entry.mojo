# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""optimize.minimize_robust BEHIND THE C INTERFACE (operation 33 of the optimize family's function entry): a program's worst case, its mean or the mean of its
worst part over scenarios, minimized, with a constraint that holds in every scenario or in most. optimize/robust_program.mojo writes the problem as
two programs; minimize's own SLSQP over programs solves it on this library's column (optimize/rules_fn_run.mojo `ruled_run`).

THE REQUEST (optimize/optimize_fn_entry.mojo's layout; this function's own words): arrays 0 x0, 1 scenarios (S, p), 2 args, 3 and 4 the bounds of x (one
number or n); ints 56 the dtype word of x0, which a session may lend on the device, 71 the measure (ROBUST_*), 72 fun's handle, 73 the constraint's (0: none),
74 maxiter; floats 0 level, 1 chance, 2 tol.
THE ANSWER: x, where x0 lies, and minimize's fun (the measure's value), status, success, message, nit and nfev.

CARE: once a call; the scenarios and args are constants of the programs and are read on the host. State: none. Unsafe memory operations: none but the
family's typed views of lent addresses."""
from autograd.program_literals import ProgramLiterals
from core.device_lent import LentAnswers, device_view
from core.device_write import on_device
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_count, f5_lent, f5_shape_text, f5_text_field,
)
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_OPTIMIZE
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import ResultArray
from optimize.device import _opt_ctx, _up
from optimize.fn_shared import opt_mint_noted, opt_objective_record, opt_put, opt_put_column, opt_shape
from optimize.lent_parts import I_DTYPE, LentParts
from optimize.opt_run import opt_min_message, opt_min_status
from optimize.robust_program import (
    ROBUST_CVAR, ROBUST_MOST, RobustLayout, robust_checked, robust_objective, robust_rules,
)
from optimize.row_answers import RowAnswers
from optimize.rules_body import rules_row
from optimize.rules_fn_run import RuledProblem, ruled_run, ruled_told
from optimize.words import MI_ITER, MI_NFEV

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
    if len(s_shape) != 2 or s_shape[0] < 1 or s_shape[1] < 1 or s_shape[0] > ROBUST_MOST:
        raise Error("ValueError: " + where + ": scenarios has a row a scenario, (S, p), S from 1 to " + String(ROBUST_MOST) + "; got shape "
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
    var at = RobustLayout(n, count, measure, has_rule, chance)
    var rounded = ProgramLiterals()
    var plan = robust_objective(objective, at, scenarios, args, level).lowered(List[Int](), rounded)
    var rules = List[Float32]()
    if at.rows(has_rule) > 0:
        rules = robust_rules(objective, rule, has_rule, at, scenarios, args, chance).lowered(List[Int](), rounded)
    var p = RuledProblem(at.count)
    p.maxiter = q[unsafe_offset=_I_MAXITER]
    p.acc = f[unsafe_offset=2]
    _side(a, q, 3, String("bounds_lower"), n, 0, p.bounds)
    _side(a, q, 4, String("bounds_upper"), n, at.count, p.bounds)
    for s in range(count):  # admission: what is no shortfall is 0
        if at.excess >= 0:
            p.bounds[at.excess + s] = Float32(0)
        if at.over >= 0:
            p.bounds[at.over + s] = Float32(0)
    p.slots_of(plan, List[Float32](), rules)
    # the start: x0, and 0 for the problem's own variables
    var there = on_device(q[unsafe_offset=I_DTYPE])
    var starts = List[Float32](length=at.count, fill=Float32(0))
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
    var one = List[Int]()
    var value: List[Float32] = [s.fun(0)]
    var codes: List[Float32] = [Float32(opt_min_status(s.code(0), False, True)), Float32(1 if s.ok(0) else 0)]
    fields.append(opt_put("fun", value, 0, one))
    fields.append(opt_put_column("status", codes, 0, 2, one, False))
    fields.append(opt_put_column("success", codes, 1, 2, one, True))
    fields.append(f5_text_field("message", [opt_min_message(s.code(0), False, True)], 0))
    fields.append(opt_put_column("nit", s.words, 2 * at.count + MI_ITER, row, one, False))
    fields.append(opt_put_column("nfev", s.words, 2 * at.count + MI_NFEV, row, one, False))
    stays.give(fields)
    _ = room^  # the start's words, read by the run above
    opt_mint_noted(fields^, List[String](), MEMBER_NOTICE_CATEGORY_OPTIMIZE, result)
