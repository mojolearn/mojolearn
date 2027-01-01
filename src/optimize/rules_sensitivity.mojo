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

THE TIMES of t_eval move y and dy by the joined equation's own right-hand side (`_times_moved`), so observation times can be optimized.

NOT SERVED: y and dy of a call without t_eval; t_span, which is read as it stands; the events in t_eval. CARE: once per node, output and set of shapes. State: none.
Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, rule_mark
from core.native_json_value import JsonDoc
from core.verify_c import verify_c_function_describe, verify_c_function_find
from optimize.program_slopes import program_loaded, program_words
from optimize.rule_arguments import rule_absent, rule_opened, rule_program_of
from optimize.rules_adjoint_ivp import (
    _STOPPED_WORDS, _TOUCH_WORDS, _augmented_form, _back_over, _backward_members, _carried, _event_sizes, _hit_seed, _hits_touch, _plain_options, _point,
)
from optimize.rules_solvers import _Asks, _answers, _ask_jacobian, _asks, _made, _output_named
from optimize.rules_stiff_ivp import stiff_slopes_rule
from optimize.sensitivity_program import event_slopes_record, sensitivity_record

comptime SENSITIVITY_RULE = 22872


def sensitivity_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The backward's program (module note). False: none for these arguments."""
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    if root < 0:
        return False
    if not (rule_absent(doc, root, "linear") and rule_absent(doc, root, "jac_sparsity") and rule_absent(doc, root, "linear_solver")
            and rule_absent(doc, root, "preconditioner")):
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
    var times = p.line(times_kept)
    var t_first = p.narrow(p.line(span_kept), 0, 0, 1)
    var theta = p.line(args_kept) if k > 0 else -1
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
    var asked = _ask_jacobian(p, _made(String(""), program), _point(p, t_first, y0, theta), -1)
    var jac = p.output(asked, asks.jac, [n, 1 + n + k])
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
    var t_first = p.narrow(p.line(span_kept), 0, 0, 1)
    var theta = p.line(args_kept) if k > 0 else -1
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
            var asked = _ask_jacobian(p, moved_of, _point(p, t_here, z, theta), -1)
            var pulled = p.matmul(weights, p.output(asked, asks.jac, [ne * each, 1 + wide + k]))
            by_time = p.narrow(pulled, 1, 0, 1)
            by_state = p.narrow(pulled, 1, 1, wide)
            if k > 0:
                by_theta = p.narrow(pulled, 1, 1 + wide, k)
        var rate = -1
        if by_state >= 0:
            var asked = _ask_jacobian(p, rate_of, _point(p, t_here, z, theta), -1)
            rate = p.reshape(p.output(asked, asks.fun, [wide]), [wide, 1])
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
    r.refuse_if(flag, String(_TOUCH_WORDS))
    return True


def sensitivity_words() -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    return String(". Its rule serves y0 and args, of y and of dy at the times of t_eval and of the events' four fields, and t_eval itself, of y and of dy, with "
                  + "rtol, atol and max_step given as numbers; the events of a batch of states have none. With linear, jac_sparsity, linear_solver or "
                  + "preconditioner it is integrate.solve_ivp_vjp's: y0, args and the numbers that linear stores")
