# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF integrate.forward_sensitivity (22872), in y0 and args: of `y` and of `dy`, so a loss may hold second derivatives of a solution, and of the
events' times and states and their derivatives. The function solves ONE equation, that of z = [y | S] (optimize/sensitivity_program.mojo), whose program is at
hand; its gradient is the continuous adjoint of that equation, by the sweep integrate.solve_ivp's own rule makes (optimize/rules_adjoint_ivp.mojo
`_back_over`): one backward integration between two answered times, with the forward's method and tolerances. z at a time is y's column and dy's, both answers
of the call. S(t0) is constant, so the part of the adjoint that reaches it is dropped; but with wrt='t0' it is -f(t0, y0, args), and that part goes on
through f's own Jacobian there (`_start_moved`). Of a batch of states each has a sweep of its own, and args the sum.

THE EVENTS. Hit j happens at t where g(t, y(t), q) = 0, and the call answers t, y(t) and E(t, z(t), q) = [dt/dp | dy(t)/dp], E the program of
optimize/sensitivity_program.mojo `event_slopes_record`. A gradient w in E is w' dE in (t, z, q), by E's own Jacobian; what it gives t and z then goes the way
of solve_ivp's events (`_hit_seed`: the time of a hit moves as g says, and z with it by its own slope), over the joined equation, and what it gives q is added.
z itself is not answered: S at the hit's time held fixed is dy(t)/dp - f dt/dp.

THE TIMES of t_eval move y and dy by the joined equation's own right-hand side (`_times_moved`), so observation times can be optimized; with resets too, and there they
move no event.

RESETS (lane S5a; `_across_resets`). With reset or event_times the joined equation is a hybrid system of its own: its right side, its events (of y alone) and its
reset, S's part of which holds the saltation matrix (optimize/hybrid_program.mojo), are three programs, and optimize/rules_hybrid_ivp.mojo sweeps them as it
sweeps a caller's: the second derivative across a reset is the first one of that reset. The states after the events have their gradients too: y_resets is
read off the kept rows, and dy_resets = S+ + f(t, y+, q) dt/dp, S+ off them and dt/dp from E. event_times have one. With reset_steps (lane S14a) the last row of the joined reset takes the sweep's end through the projection at t0,
read at z(t0) = [y0 | S(t0)] (rules_hybrid_ivp.mojo AT EVERY STEP); not with wrt='t0', whose S(t0) is an answer of f itself.

IN FLOAT64 (lane w1478, 2027-01-02; lane w1467's hookup, its for_the_fable_lane.txt B). A call with dtype='float64' given float64 tensors answers float64 tensors
(`RuleCall.wide`), and its rule is THIS TEXT in float64, ONE BODY OVER THE WORD at the level of the rule (optimize/rules_adjoint_ivp.mojo IN FLOAT64): the kit writes
the programs in float64; the joined programs carry the numbers of fun, events and reset as they were written (optimize/sensitivity_program.mojo `_Joined`); the
backward integration is integrate.solve_ivp with dtype='float64' over the joined equation's adjoint form; a program's Jacobian is asked in float64
(optimize/rules_solvers.mojo `_jacobian_at`, its values by `_value_at`; the float32 statements stand in the other branch); the right-hand side at the answered
times is sensitivity.evaluate's, which runs in the width of its rows; across resets the sweep is optimize/rules_hybrid_ivp.mojo's in float64, over the rows the
call kept in its own word. Float32 tensors given to a float64 call, and float64 ones to a float32 call, are refused in words (optimize/rule_rows_ivp.mojo). The
form for large states (`stiff_slopes_rule`) is float32's: a float64 call of it is refused in words that name what is missing.

NOT SERVED: y and dy of a call without t_eval; t_span, which is read as it stands; without resets the events in t_eval. CARE: once per node, output and set of shapes.
State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_EQ, RuleBuild, RuleCall, RuleProgram, rule_mark
from autograd.program_literals import ProgramLiterals
from core.native_json_value import JsonDoc
from core.verify_c import verify_c_function_describe, verify_c_function_find
from optimize.hybrid_program import reset_record, reset_rows_of
from optimize.hybrid_words import RESET_LOG_HEAD
from optimize.program_slopes import program_loaded, program_words
from optimize.rule_arguments import rule_absent, rule_numbers, rule_opened, rule_program_of, rule_truth
from optimize.rules_adjoint_ivp import (
    _STOPPED_WORDS, _TOUCH_WORDS, _augmented_form, _back_over, _backward_members, _carried, _event_sizes, _hit_seed, _hits_touch, _plain_options, _point,
)
from optimize.rules_hybrid_ivp import (
    HybridLog, HybridMaps, HybridPoints, HybridPrograms, hybrid_event_moved, hybrid_guarded, hybrid_maps, hybrid_mine, hybrid_more, hybrid_shares,
    hybrid_started, hybrid_sweep,
)
from optimize.rules_adjoint_ivp import _TOUCH_WORDS_WIDE, _value_at  # lane w1478: the float64 forms
from optimize.rules_solvers import FN_RULE_SENSITIVITY, _Asks, _answers, _ask_jacobian, _asks, _made, _output_named
from optimize.rules_solvers import _asks_float64, _jacobian_at, _refuse_always  # lane w1478
from optimize.rules_stiff_ivp import stiff_slopes_rule
from optimize.sensitivity_program import event_record, event_slopes_record, event_values, sensitivity_record
from usermodel.lower import UmRecord

comptime SENSITIVITY_RULE = FN_RULE_SENSITIVITY
#: lane w1478: a float64 call of the form for large states (module note IN FLOAT64)
comptime _FLOAT64_LARGE_WORDS = "this solution and its derivatives were integrated in float64, and the gradient of the form for one large state (linear, jac_sparsity, linear_solver, preconditioner) is computed by integrate.solve_ivp_vjp, whose backward integration is float32: leave dtype to its default to differentiate this form, or leave those arguments out for a float64 gradient"


def sensitivity_rule(call: RuleCall, mut r: RuleBuild, extent: Int) raises -> Bool:
    """The backward's program (module note). `extent`: of a call with resets, the rows of its kept output a state. False: none for these arguments."""
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    if root < 0:
        return False
    if not (rule_absent(doc, root, "linear") and rule_absent(doc, root, "jac_sparsity") and rule_absent(doc, root, "linear_solver")
            and rule_absent(doc, root, "preconditioner")):
        if call.wide:  # lane w1478 (module note IN FLOAT64): never float32 digits for a float64 call
            _refuse_always(r, String(_FLOAT64_LARGE_WORDS))
            return True
        return stiff_slopes_rule(call, r, doc, root)  # lanes S11, S11a: large states have no joined program, whose adjoint this is
    var program = rule_program_of(doc, root, String("fun"))
    var start_at = call.array("y0")
    var args_at = call.array("args")
    var span_at = call.array("t_span")
    var times_at = call.array("t_eval")
    var method = String("")
    var options = String("")
    if program.byte_length() == 0 or start_at < 0 or span_at < 0 or not _plain_options(doc, root, method, options):
        return False
    if call.wide:
        # lane w1478: A FLOAT64 CALL (module note IN FLOAT64): every backward integration below (this function's, `_events`' and the
        # sweep's across resets) is the forward's own method in float64
        options += ", \"dtype\": \"float64\""
    var of_times = r.wants(times_at)
    if r.wants(span_at):
        return False
    var is_batch = call.in_shapes[start_at].ndim == 2
    var count = call.in_shapes[start_at].d[0] if is_batch else 1
    var n = call.in_shapes[start_at].count() // max(count, 1)
    var k = call.in_shapes[args_at].count() if args_at >= 0 else 0
    var wrt = call.text("wrt", "")
    var of_t0 = wrt == "t0"
    var of_y0 = wrt != "args" and not of_t0
    var of_numbers = wrt != "y0" and not of_t0 and k > 0
    if not (rule_absent(doc, root, String("reset")) and rule_absent(doc, root, String("event_times"))):  # lane S5a
        return _across_resets(call, r, doc, root, program, method, options, extent, n, k, count, is_batch, of_y0, of_numbers, of_t0)
    var devices = 0
    if call.output >= verify_c_function_describe(verify_c_function_find(call.name), devices):
        if is_batch or of_times:
            return False  # (how many of a state's places hold an event is a number of the run; t_eval's times are not the events')
        return _events(call, r, program, rule_program_of(doc, root, String("events")), method, options, n, k, of_y0, of_numbers, of_t0)
    if call.output < 1 or call.output > 2 or times_at < 0:
        return False
    var of_args = r.wants(args_at)
    var swept = r.wants(start_at) or of_args
    if not (swept or of_times):
        return True
    var points = call.out_shape.d[call.out_shape.ndim - 1]
    if call.in_shapes[times_at].count() != points or points < 1:
        return False
    var columns = (n if of_y0 else 0) + (k if of_numbers else 0) + (1 if of_t0 else 0)
    var wide = n * (1 + columns)
    var joined = program_words(sensitivity_record(program_loaded(program), n, k, of_y0, of_numbers, String("mojolearn.") + call.name, of_t0))
    # FORWARD: the two answers, the times and args
    var own = r.keep_answer()
    var other = List[Int]()
    if is_batch:
        other.append(count)
    other.append(n)
    if call.output == 1:
        other.append(columns)
    other.append(points)
    var beside = r.keep_output(3 - call.output, other)
    var times_kept = r.keep_input(times_at)
    var span_kept = r.keep_input(span_at)
    var args_kept = r.keep_input(args_at) if args_at >= 0 else -1
    var start_kept = r.keep_input(start_at) if of_t0 else -1
    var g = r.gradient()
    r.failed = String(_STOPPED_WORDS)
    var carried = _carried(k, of_args)
    var members = _backward_members(_made(_augmented_form(k, carried, True), joined), method, options, k)
    ref p = r.backward
    var rest = wide - n
    # (lane w1478: `widened` is the value itself in a float32 program; in a float64 one a time or an argument given as a float32 tensor
    # goes to the backward integration as the float64 of each number, exact: as optimize/rules_adjoint_ivp.mojo `ivp_adjoint_rule`)
    var times = p.widened(p.line(times_kept))
    var t_first = p.widened(p.narrow(p.line(span_kept), 0, 0, 1))
    var theta = p.widened(p.line(args_kept)) if k > 0 else -1
    var y_at = _output_named(verify_c_function_find(String("integrate.solve_ivp")), String("y"))
    # every state's numbers in a row of their own: the answers and the gradient lie state by state
    var each_y = p.reshape(own if call.output == 1 else beside, [count, n, points])
    var each_dy = p.reshape(beside if call.output == 1 else own, [count, rest, points])
    var each_g = p.reshape(g, [count, n if call.output == 1 else rest, points])
    var starts = List[Int]()
    var to_args = -1
    var to_times = -1
    if of_times:
        var whole = p.reshape(p.transpose(p.join([each_y, each_dy], 1)), [count * points, wide])
        var given = p.reshape(p.transpose(each_g), [count * points, n if call.output == 1 else rest])
        to_times = p.reshape(_times_moved(p, joined, whole, given, 0 if call.output == 1 else n, times, theta, k, count, points),
                             call.in_shapes[times_at].dims())
    for b in range(count if swept else 0):  # driver-loop: over the initial states (program building, once per binding)
        var y = p.reshape(p.narrow(each_y, 0, b, 1), [n, points])
        var dy = p.reshape(p.narrow(each_dy, 0, b, 1), [rest, points])
        var states = p.transpose(p.join([y, dy], 0))  # (points, N)
        var seed = p.reshape(p.narrow(each_g, 0, b, 1), [n if call.output == 1 else rest, points])
        var none = p.full([rest if call.output == 1 else n, points], Float32(0))
        var parts: List[Int] = [seed, none]
        if call.output == 2:
            parts = [none, seed]
        var seeds = p.transpose(p.join(parts, 0))
        var q = -1
        var slopes = List[Int]()
        var a = _back_over(p, members, String(""), _Asks(), states, seeds, times, t_first, theta, wide, carried, points, True, y_at, q, slopes)
        var to_start = p.narrow(a, 0, 0, n)
        if of_t0:
            var y0 = p.narrow(p.line(start_kept), 0, b * n, n)
            var less = _start_moved(p, program, t_first, y0, theta, a, n, k)
            to_start = p.sub(to_start, p.narrow(less, 0, 1, n))
            if of_args and k > 0:
                q = p.sub(q, p.narrow(less, 0, 1 + n, k))
        starts.append(to_start)
        if of_args and k > 0:
            to_args = q if to_args < 0 else p.add(to_args, q)  # (args are every state's: the sum, in the states' order)
    var all_starts = p.reshape(p.join(starts, 0), call.in_shapes[start_at].dims()) if swept else -1
    if to_args >= 0:
        to_args = p.reshape(to_args, call.in_shapes[args_at].dims())
    if swept:
        r.give(start_at, all_starts)
    if of_times:
        r.give(times_at, to_times)
    if to_args >= 0:
        r.give(args_at, to_args)
    r.refuse_answer(False, String("the integration did not reach every time of t_eval, or a value is not finite"))
    return True


def _times_moved(mut p: RuleProgram, joined: String, states: Int, seeds: Int, first: Int, times: Int, theta: Int, k: Int, count: Int,
                 points: Int) raises -> Int:
    """The gradient of the answered times, (1, points): z at a time of its own moves with it by the joined equation's right-hand side there,
    dy/dt = f and dS/dt = (df/dy) S + df/dargs, and with no other's. `states`, (count points, N), holds z at every time of every initial
    state, and `seeds` the gradient in its columns from `first` on. No integration: the right-hand side at all of the rows is one call
    (sensitivity.evaluate), whatever their number. The times are every state's, so its rows are added up."""
    var rows = count * points
    var every = p.full([count, points], Float32(1))
    var at = p.reshape(p.mul(p.reshape(times, [1, points]), every), [rows, 1])
    var parts: List[Int] = [at, states]
    if theta >= 0:
        parts.append(p.mul(p.reshape(theta, [1, k]), p.full([rows, k], Float32(1))))
    var members = String("\"func\": ") + _made(String(""), joined) + ", " + rule_mark(String("X"), 0)
    var rates = p.call(String("sensitivity.evaluate"), [p.join(parts, 1)], members, [rows, p.dim(states, 1)])
    var own = p.narrow(rates, 1, first, p.dim(seeds, 1))
    return p.sum(p.reshape(p.sum(p.mul(seeds, own), [1]), [count, points]), [0])


def _start_moved(mut p: RuleProgram, program: String, t_first: Int, y0: Int, theta: Int, a: Int, n: Int, k: Int) raises -> Int:
    """With wrt='t0' S starts at -f(t0, y0, args), which moves with y0 and args: of the adjoint `a` at t0 of z = [y | S], (1 + n + k,) numbers,
    a_S' df / d(t, y, args) there, what the gradients in y0 and args lose."""
    var asks = _asks()
    var jac = -1
    if p.wide:  # lane w1478: f's Jacobian in float64 (audit w1467a: the float32 branch stays these two statements, which read no values)
        _asks_float64(asks)
        _ = _jacobian_at(p, _made(String(""), program), _point(p, t_first, y0, theta), asks, n, jac)
    else:
        var asked = _ask_jacobian(p, _made(String(""), program), _point(p, t_first, y0, theta), -1)
        jac = p.output(asked, asks.jac, [n, 1 + n + k])
    var of_slopes = p.reshape(p.narrow(a, 0, n, n), [1, n])
    return p.line(p.matmul(of_slopes, jac))


def _events(call: RuleCall, mut r: RuleBuild, program: String, events_program: String, method: String, options: String, n: Int, k: Int,
            of_y0: Bool, of_numbers: Bool, of_t0: Bool) raises -> Bool:
    """Event e's times (m,), states (m, n), or the derivatives of either, (m, K) and (m, n, K) (module note THE EVENTS)."""
    var own = verify_c_function_find(call.name)
    var devices = 0
    var n_out = verify_c_function_describe(own, devices)
    var times_of = _output_named(own, String("t_events"))
    var states_of = _output_named(own, String("y_events"))
    var times_moved = _output_named(own, String("dt_events"))
    var states_moved = _output_named(own, String("dy_events"))
    if events_program.byte_length() == 0 or times_of < 0 or states_of < 0 or times_moved < 0 or states_moved < 0:
        return False
    # (autograd/function_node.mojo `fn_outputs` THE NUMBERS: part e of output o is o + n_out (e + 1))
    var which = call.output % n_out
    var e = call.output // n_out - 1
    var ne = _answers(events_program)
    var hits = call.out_shape.d[0]
    var columns = (n if of_y0 else 0) + (k if of_numbers else 0) + (1 if of_t0 else 0)
    var wide = n * (1 + columns)
    var each = columns * (1 + n)
    if e < 0 or e >= ne or hits < 1 or columns < 1:
        return False
    if which != times_of and which != states_of and which != times_moved and which != states_moved:
        return False
    var start_at = call.array("y0")
    var args_at = call.array("args")
    var of_args = r.wants(args_at)
    if not (r.wants(start_at) or of_args):
        return True
    # FORWARD: the event's four answers, t_span and args
    var part = n_out * (e + 1)
    var mine = r.keep_answer()
    var times_kept = mine if which == times_of else r.keep_output(times_of + part, [hits])
    var states_kept = mine if which == states_of else r.keep_output(states_of + part, [hits, n])
    var dt_kept = mine if which == times_moved else r.keep_output(times_moved + part, [hits, columns])
    var dy_kept = mine if which == states_moved else r.keep_output(states_moved + part, [hits, n, columns])
    var span_kept = r.keep_input(call.array("t_span"))
    var args_kept = r.keep_input(args_at) if args_at >= 0 else -1
    var start_kept = r.keep_input(start_at) if of_t0 else -1
    var g = r.gradient()
    r.failed = String(_STOPPED_WORDS)
    var where = String("mojolearn.") + call.name
    var asks = _asks()
    if call.wide:
        _asks_float64(asks)  # (lane w1478: one lookup, once per binding of a float64 call's rule)
    var plain = _made(String(""), program)
    var asking = _made(String(""), events_program)
    var joined = program_words(sensitivity_record(program_loaded(program), n, k, of_y0, of_numbers, where, of_t0))
    var rate_of = _made(String(""), joined)
    var moved_of = _made(String(""), program_words(event_slopes_record(program_loaded(program), program_loaded(events_program), n, k, of_y0, of_numbers,
                                                                       where, of_t0)))
    var carried = _carried(k, of_args)
    var members = _backward_members(_made(_augmented_form(k, carried, True), joined), method, options, k)
    var y_at = _output_named(verify_c_function_find(String("integrate.solve_ivp")), String("y"))
    ref p = r.backward
    var t_first = p.widened(p.narrow(p.line(span_kept), 0, 0, 1))  # (lane w1478: itself in a float32 program)
    var theta = p.widened(p.line(args_kept)) if k > 0 else -1
    var grad = p.reshape(g, [hits, call.out_shape.count() // hits])
    var dt_rows = p.reshape(dt_kept, [hits, columns])
    var dy_rows = p.reshape(dy_kept, [hits, n, columns])
    var lines = List[Int]()  # z at each hit
    var rows = List[Int]()   # and what it is given
    var direct = -1          # what theta is given beside the sweep
    for j in range(hits):  # driver-loop: over the event's hits (program building, once per binding)
        var t_here = p.narrow(times_kept, 0, j, 1)
        var y_here = p.reshape(p.narrow(states_kept, 0, j, 1), [n])
        var row = -1
        var slope = -1
        var size = -1
        var speed = _event_sizes(p, asking, plain, asks, t_here, y_here, theta, n, k, ne, e, row, slope, size)
        var moved = p.reshape(p.narrow(dy_rows, 0, j, 1), [n, columns])
        var still = p.sub(moved, p.matmul(slope, p.narrow(dt_rows, 0, j, 1)))  # S, the hit's time held fixed
        var z = p.join([y_here, p.reshape(still, [n * columns])], 0)
        var given = p.narrow(grad, 0, j, 1)
        var by_time = -1
        var by_state = -1
        var by_theta = -1
        if which == times_of:
            by_time = given
        elif which == states_of:
            by_state = p.fit(given, 1, wide)
        else:
            var first = e * each + (0 if which == times_moved else columns)
            var weights = p.pad(given, 1, first, ne * each - first - p.dim(given, 1))
            var moved_jac = -1
            if p.wide:  # lane w1478: E's Jacobian in float64
                _ = _jacobian_at(p, moved_of, _point(p, t_here, z, theta), asks, ne * each, moved_jac)
            else:
                var asked = _ask_jacobian(p, moved_of, _point(p, t_here, z, theta), -1)
                moved_jac = p.output(asked, asks.jac, [ne * each, 1 + wide + k])
            var pulled = p.matmul(weights, moved_jac)
            by_time = p.narrow(pulled, 1, 0, 1)
            by_state = p.narrow(pulled, 1, 1, wide)
            if k > 0:
                by_theta = p.narrow(pulled, 1, 1 + wide, k)
        var rate = -1
        if by_state >= 0:
            # (lane w1478: `_value_at`, whose float32 branch is the two statements that stood here)
            rate = p.reshape(_value_at(p, rate_of, asks, _point(p, t_here, z, theta), wide), [wide, 1])
        var share = -1
        # (the event reads y alone of z)
        var of_z = p.fit(p.narrow(row, 1, 0, 1 + n), 1, 1 + wide)
        rows.append(_hit_seed(p, of_z, rate, speed, wide, by_time, by_state, share))
        lines.append(p.reshape(z, [1, wide]))
        if of_args and k > 0:
            var term = p.scale(p.mul(p.narrow(row, 1, 1 + n, k), share), Float32(-1))
            if by_theta >= 0:
                term = p.add(term, by_theta)
            direct = term if direct < 0 else p.add(direct, term)
    var q = -1
    var slopes = List[Int]()
    var a = _back_over(p, members, String(""), asks, p.join(lines, 0), p.join(rows, 0), times_kept, t_first, theta, wide, carried, hits, True, y_at, q,
                       slopes)
    var to_start = p.narrow(a, 0, 0, n)
    var to_args = p.add(q, p.reshape(direct, [k])) if of_args and k > 0 else -1
    if of_t0:
        var less = _start_moved(p, program, t_first, p.line(start_kept), theta, a, n, k)
        to_start = p.sub(to_start, p.narrow(less, 0, 1, n))
        if to_args >= 0:
            to_args = p.sub(to_args, p.narrow(less, 0, 1 + n, k))
    to_start = p.reshape(to_start, call.in_shapes[start_at].dims())
    if to_args >= 0:
        to_args = p.reshape(to_args, call.in_shapes[args_at].dims())
    r.give(start_at, to_start)
    if to_args >= 0:
        r.give(args_at, to_args)
    # the guard: an event without a slope along the solution
    var node = r.n
    ref c = r.guard
    var guard_times = node if which == times_of else c.output(node, times_of + part, [hits])
    var guard_states = node if which == states_of else c.output(node, states_of + part, [hits, n])
    var guard_theta = c.line(args_at) if k > 0 else -1
    var flag = _hits_touch(c, asking, plain, asks, guard_times, guard_states, guard_theta, n, k, ne, e, hits)
    r.refuse_if(flag, String(_TOUCH_WORDS_WIDE) if call.wide else String(_TOUCH_WORDS))
    return True


struct _Given(Movable):
    """What a loss in an event's answers gives each row of a state's log: its time (hits, 1), z before it and after it (hits, N), and theta (hits, k); -1 for
    none of one."""
    var time: Int
    var before: Int
    var after: Int
    var theta: Int

    def __init__(out self):
        self.time = -1
        self.before = -1
        self.after = -1
        self.theta = -1


def _scattered(mut p: RuleProgram, mine: Int, parts: List[Int]) raises -> Int:
    """A row a place of the event, as a row a hit; -1 where the event's places have none."""
    return p.matmul(mine, p.join(parts, 0)) if len(parts) > 0 else -1


def _moved_given(mut p: RuleProgram, programs: HybridPrograms, asks: _Asks, log: HybridLog, plain: String, moved_of: String, theta: Int, mine: Int, g: Int,
                 stand_in: Int, e: Int, n: Int, columns: Int, of_time: Bool, after: Bool) raises -> _Given:
    """The gradient `g` (many, K) in dt_events[e], or (many, n K) in dy_events[e] or (`after`) dy_resets[e], through E (module note) and, behind the reset, f.
    `moved_of`: E's UserObjective; `plain`: f's; `mine`: (hits, many); `stand_in`: (1, 1 + N), a time and a state at which event e happened, asked in the
    place of one a state of a batch does not have."""
    var wide = programs.n
    var k = programs.k
    var each = columns * (1 + n)
    var total = programs.gates * each
    var found = e < programs.gates  # (a scheduled time moves with no number: dt is 0 and S the derivative)
    var points = p.join([p.narrow(log.rows, 1, 3, 1), p.narrow(log.rows, 1, RESET_LOG_HEAD, wide)], 1)
    var times = List[Int]()
    var befores = List[Int]()
    var afters = List[Int]()
    var thetas = List[Int]()
    for m in range(p.dim(g, 0)):  # driver-loop: over the event's places (program building, once per binding)
        var row = p.transpose(p.narrow(mine, 1, m, 1))  # (1, hits)
        var has = p.sum(row, [1])
        var at = p.matmul(row, points)
        if log.pads:
            at = p.pick(has, at, stand_in)
        var t_here = p.reshape(p.narrow(at, 1, 0, 1), [1])
        var z = p.reshape(p.narrow(at, 1, 1, wide), [wide])
        var given = p.narrow(g, 0, m, 1)
        if log.pads:
            given = p.pick(has, given, p.number(given, Float32(0)))
        # lane w1478: in a float64 program ONE question answers E's values and its Jacobian in float64 (`_jacobian_at`); a float32
        # program asks as it did and reads each of the two where it read it (below)
        var asked = -1
        var moved_values = -1  # E's values, (total,)
        var moved_jac = -1     # E's Jacobian, (total, 1 + wide + k)
        if found and p.wide:
            moved_values = _jacobian_at(p, moved_of, _point(p, t_here, z, theta), asks, total, moved_jac)
        elif found:
            asked = _ask_jacobian(p, moved_of, _point(p, t_here, z, theta), -1)
        var weights = -1  # on E's answers, (1, total)
        var to_time = -1
        var to_theta = -1
        if after:
            var behind = p.pad(given, 1, n, 0)  # S+
            if found:
                var z_after = p.matmul(row, p.narrow(log.rows, 1, RESET_LOG_HEAD + wide, wide))
                if log.pads:
                    z_after = p.pick(has, z_after, p.narrow(stand_in, 1, 1, wide))
                # (lane w1478: f behind the reset, its values and its Jacobian: one float64 question, or the float32 one and its two
                # outputs, each read where it was read)
                var behind_point = _point(p, t_here, p.reshape(p.narrow(z_after, 1, 0, n), [n]), theta)
                var slope = -1
                var rate_values = -1
                var slope_jac = -1
                if p.wide:
                    rate_values = _jacobian_at(p, plain, behind_point, asks, n, slope_jac)
                else:
                    slope = _ask_jacobian(p, plain, behind_point, -1)
                    rate_values = p.output(slope, asks.fun, [n])
                var rate = p.reshape(rate_values, [n, 1])
                if not p.wide:
                    moved_values = p.output(asked, asks.fun, [total])
                var moves = p.reshape(p.narrow(moved_values, 0, e * each, columns), [columns, 1])  # dt/dp
                var w = p.reshape(given, [n, columns])
                var turned = p.transpose(p.matmul(w, moves))
                if not p.wide:
                    slope_jac = p.output(slope, asks.jac, [n, 1 + n + k])
                var pulled = p.matmul(turned, slope_jac)
                to_time = p.narrow(pulled, 1, 0, 1)
                behind = p.add(behind, p.fit(p.narrow(pulled, 1, 1, n), 1, wide))
                if k > 0:
                    to_theta = p.narrow(pulled, 1, 1 + n, k)
                weights = p.pad(p.transpose(p.matmul(p.transpose(w), rate)), 1, e * each, total - e * each - columns)
            afters.append(behind)
        elif found:
            var first = e * each + (0 if of_time else columns)
            weights = p.pad(given, 1, first, total - first - p.dim(given, 1))
        elif not of_time:
            befores.append(p.pad(given, 1, n, 0))  # S-
        if weights >= 0:
            if not p.wide:
                moved_jac = p.output(asked, asks.jac, [total, 1 + wide + k])
            var pulled = p.matmul(weights, moved_jac)
            to_time = hybrid_more(p, to_time, p.narrow(pulled, 1, 0, 1))
            befores.append(p.narrow(pulled, 1, 1, wide))
            if k > 0:
                to_theta = hybrid_more(p, to_theta, p.narrow(pulled, 1, 1 + wide, k))
        if to_time >= 0:
            times.append(to_time)
        if to_theta >= 0:
            thetas.append(to_theta)
    var gives = _Given()
    gives.time = _scattered(p, mine, times)
    gives.before = _scattered(p, mine, befores)
    gives.after = _scattered(p, mine, afters)
    gives.theta = _scattered(p, mine, thetas)
    return gives^


def _across_resets(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, program: String, method: String, options: String, extent: Int, n: Int, k: Int,
                   count: Int, is_batch: Bool, of_y0: Bool, of_numbers: Bool, of_t0: Bool) raises -> Bool:
    """Every answer of a call with resets (module note RESETS): the gradients of y0, args and event_times. False: none for these arguments."""
    var own = verify_c_function_find(call.name)
    var devices = 0
    var n_out = verify_c_function_describe(own, devices)
    var times_of = _output_named(own, String("t_events"))
    var states_of = _output_named(own, String("y_events"))
    var times_moved = _output_named(own, String("dt_events"))
    var states_moved = _output_named(own, String("dy_events"))
    var resets_of = _output_named(own, String("y_resets"))
    var resets_moved = _output_named(own, String("dy_resets"))
    var which = call.output % n_out
    var e = call.output // n_out - 1
    var of_y = call.output == 1
    var of_points = of_y or call.output == 2
    if not of_points and (e < 0 or (which != times_of and which != states_of and which != times_moved and which != states_moved and which != resets_of
                                    and which != resets_moved)):
        return False
    var events = rule_program_of(doc, root, String("events"))
    var reset = rule_program_of(doc, root, String("reset"))
    if (events.byte_length() == 0 and not rule_absent(doc, root, String("events"))) or (
            reset.byte_length() == 0 and not rule_absent(doc, root, String("reset"))):
        return False
    var start_at = call.array("y0")
    var args_at = call.array("args")
    var span_at = call.array("t_span")
    var times_at = call.array("t_eval")
    var timed_at = call.array("event_times")
    var scheduled = 0
    if timed_at >= 0:
        scheduled = call.in_shapes[timed_at].count()
    elif not rule_absent(doc, root, String("event_times")):
        var numbers = List[Float64]()
        if not rule_numbers(doc, root, String("event_times"), numbers):
            return False
        scheduled = len(numbers)
    var steps = rule_truth(doc, root, String("reset_steps"))
    if steps and of_t0:
        return False
    var columns = (n if of_y0 else 0) + (k if of_numbers else 0) + (1 if of_t0 else 0)
    var wide = n * (1 + columns)
    var hits = extent - 1
    var lead = 1 if is_batch else 0  # (the states' axis)
    var points = call.out_shape.d[call.out_shape.ndim - 1] if of_points else 0
    var many = 0 if of_points else call.out_shape.d[lead]
    if extent < 1 or columns < 1 or hits + points < 1 or (of_points and times_at < 0) or (not of_points and (hits < 1 or many < 1)):
        return False
    var of_args = r.wants(args_at)
    var of_times = r.wants(times_at)
    if not (r.wants(start_at) or of_args or r.wants(timed_at) or of_times):
        return True
    # the joined equation, its events and its reset
    var where = String("mojolearn.") + call.name
    var asks = _asks()
    if call.wide:
        _asks_float64(asks)  # (lane w1478: one lookup, once per binding of a float64 call's rule; `options` holds the dtype already)
    var f = program_loaded(program)
    var g_of = UmRecord(List[Int64](), List[Float32](), List[Float32](), ProgramLiterals(), String(""))
    var gates = 0
    var joined_events = String("")
    if events.byte_length() > 0:
        g_of = program_loaded(events)
        gates = event_values(g_of, n, k, where)
        joined_events = program_words(event_record(g_of, n, columns))
    var joined_reset = String("")
    if reset.byte_length() > 0:
        var base = program_loaded(reset)
        var lines = reset_rows_of(base, n, k, gates, scheduled, where, steps)
        joined_reset = program_words(reset_record(f, g_of, base, n, k, of_y0, of_numbers, gates, lines, where, of_t0))
    var joined = program_words(sensitivity_record(f, n, k, of_y0, of_numbers, where, of_t0))
    var programs = HybridPrograms(joined, joined_events, joined_reset, wide, k, of_args, method, options, steps)
    var plain = _made(String(""), program)
    var moving = which == times_moved or which == states_moved or which == resets_moved
    var moved_of = String("")
    if not of_points and moving and e < gates:
        moved_of = _made(String(""), program_words(event_slopes_record(f, g_of, n, k, of_y0, of_numbers, where, of_t0)))
    # FORWARD: the events, and with y or dy both and their times; t_span, args, y0
    var log_wide = RESET_LOG_HEAD + 2 * wide
    var log_shape = List[Int]()
    if is_batch:
        log_shape.append(count)
    log_shape.append(extent)
    log_shape.append(log_wide)
    var log_kept = r.keep_kept(log_shape)
    var answer_kept = -1
    var beside_kept = -1
    var times_kept = -1
    if of_points:
        var other = List[Int]()
        if is_batch:
            other.append(count)
        other.append(n)
        if of_y:
            other.append(columns)
        other.append(points)
        answer_kept = r.keep_answer()
        beside_kept = r.keep_output(3 - call.output, other)
        times_kept = r.keep_input(times_at)
    var span_kept = r.keep_input(span_at)
    var args_kept = r.keep_input(args_at) if args_at >= 0 else -1
    var start_kept = r.keep_input(start_at) if of_t0 or is_batch or steps else -1
    var g = r.gradient()
    r.failed = String(_STOPPED_WORDS)
    ref p = r.backward
    var rates_start = -1  # (with `steps`) S(t0) by rows, [I | 0]
    if steps:
        var parts = List[Int]()
        if of_y0:
            parts.append(p.pattern(n, RULE_EQ))
        if of_numbers:
            parts.append(p.full([n, k], Float32(0)))
        rates_start = p.reshape(p.join(parts, 1) if len(parts) > 1 else parts[0], [n * columns])
    var t_first = p.widened(p.narrow(p.line(span_kept), 0, 0, 1))  # (lane w1478: itself in a float32 program)
    var theta = p.widened(p.line(args_kept)) if k > 0 else -1
    var logs = p.reshape(log_kept, [count, extent, log_wide])
    var rest = wide - n
    var mine_size = n if of_y else rest
    var timed = call.in_shapes[timed_at].count() if r.wants(timed_at) else 0
    var each_g = p.reshape(g, [count, call.out_shape.count() // count])
    var states = List[HybridLog]()
    for b in range(count):  # driver-loop: over the initial states (program building, once per binding)
        var start = p.fit(p.narrow(p.line(start_kept), 0, b * n, n), 0, wide) if start_kept >= 0 else -1
        states.append(HybridLog(p, p.reshape(p.narrow(logs, 0, b, 1), [extent, log_wide]), hits, is_batch, start, t_first))
    # (of a batch: a time and a state at which event e happened, for the places a state does not have: some state has the first)
    var stand_in = -1
    if is_batch and not of_points and moving:
        stand_in = p.full([1, 1 + wide], Float32(0))
        for b in range(count):  # driver-loop: as above
            var first = p.transpose(hybrid_mine(p, states[b], e, 1))
            var line = p.join([p.narrow(states[b].rows, 1, 3, 1), p.narrow(states[b].rows, 1, RESET_LOG_HEAD, wide)], 1)
            stand_in = p.pick(p.sum(first, [1]), p.matmul(first, line), stand_in)
    var starts = List[Int]()
    var args_bar = -1
    var timed_bar = -1
    var all_states = List[Int]()  # what the answered times' own gradient reads: z there and the gradient in it, every state's rows
    var all_seeds = List[Int]()
    for b in range(count):  # driver-loop: as above
        ref log = states[b]
        var maps = hybrid_maps(p, programs, asks, log, theta) if hits > 0 else HybridMaps()
        var mine = p.narrow(each_g, 0, b, 1)
        var answered = HybridPoints()
        var shares = -1
        var by_moment = -1
        if of_points:
            var one = p.reshape(p.narrow(p.reshape(answer_kept, [count, mine_size * points]), 0, b, 1), [mine_size, points])
            var two = p.reshape(p.narrow(p.reshape(beside_kept, [count, (wide - mine_size) * points]), 0, b, 1), [wide - mine_size, points])
            var seed = p.reshape(mine, [mine_size, points])
            var none = p.full([wide - mine_size, points], Float32(0))
            answered.count = points
            answered.times = p.widened(p.reshape(p.narrow(p.line(times_kept), 0, 0, points), [points, 1]))
            # (typed lists: a list literal inside a conditional expression is an Array, which `join` does not take)
            var state_parts: List[Int] = [one, two]
            var seed_parts: List[Int] = [seed, none]
            if not of_y:
                state_parts[0] = two
                state_parts[1] = one
                seed_parts[0] = none
                seed_parts[1] = seed
            answered.states = p.transpose(p.join(state_parts, 0))
            answered.seeds = p.transpose(p.join(seed_parts, 0))
            if is_batch:
                answered.settle(p, log)
            if of_times:
                all_states.append(answered.states)
                all_seeds.append(answered.seeds)
        else:
            var of_event = hybrid_mine(p, log, e, many)
            var rows = p.reshape(mine, [many, call.out_shape.count() // (count * many)])
            var gives = _Given()
            if moving:
                gives = _moved_given(p, programs, asks, log, plain, moved_of, theta, of_event, rows, stand_in, e, n, columns, which == times_moved,
                                     which == resets_moved)
            elif which == times_of:
                gives.time = p.matmul(of_event, rows)
            elif which == states_of:
                gives.before = p.fit(p.matmul(of_event, rows), 1, wide)
            else:
                gives.after = p.fit(p.matmul(of_event, rows), 1, wide)
            if gives.time < 0 and gives.before < 0 and gives.after < 0:  # (dt of a scheduled time is 0 whatever the numbers)
                gives.time = p.full([hits, 1], Float32(0))
            shares = hybrid_shares(p, programs, hits, maps, gives.time, gives.before, gives.after, gives.theta)
            if timed > 0:
                by_moment = gives.time
                if gives.before >= 0:
                    by_moment = hybrid_more(p, by_moment, hybrid_event_moved(p, programs, asks, log, maps, theta, gives.before, False))
                if gives.after >= 0:
                    by_moment = hybrid_more(p, by_moment, hybrid_event_moved(p, programs, asks, log, maps, theta, gives.after, True))
        var swept = hybrid_sweep(p, programs, log, maps, answered, shares, by_moment, theta, of_args, timed)
        if steps:
            var z = p.join([p.narrow(p.line(start_kept), 0, b * n, n), rates_start], 0)
            hybrid_started(p, programs, asks, swept, t_first, z, theta)
        var a = p.reshape(swept.start, [wide])
        var to_start = p.narrow(a, 0, 0, n)
        var to_args = swept.theta
        if of_t0:
            var less = _start_moved(p, program, t_first, p.narrow(p.line(start_kept), 0, b * n, n), theta, a, n, k)
            to_start = p.sub(to_start, p.narrow(less, 0, 1, n))
            if to_args >= 0:
                to_args = p.sub(to_args, p.narrow(less, 0, 1 + n, k))
        starts.append(to_start)
        args_bar = hybrid_more(p, args_bar, to_args)
        timed_bar = hybrid_more(p, timed_bar, swept.timed)
    var start_bar = p.reshape(p.join(starts, 0), call.in_shapes[start_at].dims())
    if args_bar >= 0:
        args_bar = p.reshape(args_bar, call.in_shapes[args_at].dims())
    if timed_bar >= 0:
        timed_bar = p.reshape(timed_bar, call.in_shapes[timed_at].dims())
    var times_bar = -1
    if of_times and of_points:  # (0 for a time a terminal event left unanswered)
        var moved = _times_moved(p, joined, p.join(all_states, 0), p.join(all_seeds, 0), 0, p.narrow(p.line(times_kept), 0, 0, points), theta, k, count, points)
        times_bar = p.reshape(p.fit(moved, 1, call.in_shapes[times_at].count()), call.in_shapes[times_at].dims())
    r.give(start_at, start_bar)
    if args_bar >= 0:
        r.give(args_at, args_bar)
    if times_bar >= 0:
        r.give(times_at, times_bar)
    elif of_times:
        r.give_zero(times_at)  # (where the states are asked moves no event)
    if timed_bar >= 0:
        r.give(timed_at, timed_bar)
    else:
        r.give_zero(timed_at)  # (none was reached)
    hybrid_guarded(r, programs, asks, extent, count, is_batch, start_at, n, span_at, args_at)
    return True


def sensitivity_words() -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    return String(". Its rule serves y0 and args, of y and of dy at the times of t_eval and of the events' fields, and t_eval itself, of y and of dy, with "
                  + "rtol, atol and max_step given as numbers, and with reset or event_times those times too; the events of a batch of states that no event "
                  + "resets have none, nor has reset_steps beside wrt='t0'. With linear, jac_sparsity, linear_solver or preconditioner it is integrate.solve_ivp_vjp's: y0, args and the numbers "
                  + "that linear stores")
