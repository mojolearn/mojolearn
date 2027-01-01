# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ADJOINT OF AN INTEGRATION WHOSE STATE IS RESET AT EVENTS (lane S5: integrate.solve_ivp with `reset` or `event_times`): the continuous adjoint of
optimize/rules_adjoint_ivp.mojo, whose interval between two times it calls, and at each event the transpose of the derivative across it. With
a+ the gradient in the state after the event, f- and f+ the slopes before and after it, g' = g_t + g_y f- (that file's module note EVENTS):

    a- = R_y' a+ - g_y' s,      q gets R_q' a+ - g_q' s,      s = a+ . (R_y f- + R_t - f+) / g',

which is a- = Sigma' a+, Sigma = R_y + (f+ - R_y f- - R_t) g_y / g' the saltation matrix (optimize/hybrid_program.mojo; M. di Bernardo and others,
Piecewise-smooth Dynamical Systems, 2008, section 2.5). At a scheduled time s_k, which moves with no number, a- = R_y' a+ and q gets R_q' a+; the time itself gets
a+ . (R_y f- + R_t - f+). Written here from the implicit function theorem; no code of an implementation was read.

WHAT HAPPENED IS DATA, THE PROGRAM IS BOUND TO COUNTS. The call keeps its events for this node (optimize/stepper_answer.mojo `reset_rows`: which event, which
of its own, how many times of t_eval before it, its time, the state before and after). How many there are is part of the binding (the extent); in which order
they fall among each other and among t_eval's times is read from the rows: each takes its place on the one line of times by a matrix of 0 and 1.
Each event's derivative across it is formed once, whichever event it is, as the row that its number picks.

WHAT IS SERVED: of one state y0, y at t_eval, t_events, y_events and y_resets, by every method; the gradients of y0, args, t_span, t_eval and
event_times. Events at one time are in the order they were applied: the derivative is the product in that order.
NOT SERVED (False): y at the solver's own steps, a batch of states, tolerances given as arrays, a band, as the events' rule without resets.
THE GUARD refuses an event that only touches 0, as there.

CARE: bound once per node, output and set of shapes; the questions of the programs are four an event. State: none. UNSAFE MEMORY OPERATIONS: none."""
from autograd.function_node_words import FN_KEPT_NUMBER
from autograd.function_rule_kit import RULE_EQ, RULE_LE, RULE_LT, RuleBuild, RuleCall, RuleProgram
from autograd.rankn import ShapeN
from core.native_json_value import JsonDoc
from core.verify_c import verify_c_function_describe, verify_c_function_find
from optimize.hybrid_words import RESET_LOG_HEAD
from optimize.rules_adjoint_ivp import (
    _STOPPED_WORDS, _TOUCH_WORDS, _augmented_form, _backward_members, _carried, _one_interval, _plain_options, _point, _start_pull,
)
from optimize.rules_solvers import (
    DEGENERATE, _Asks, _absent, _answers, _ask_jacobian, _made, _named_only, _output_named, _program_of,
)

comptime _CUMSUM = 75


struct HybridPrograms(Movable):
    """The programs of a call with resets, as its node names them, and what their answers hold. `plain`, `asking`, `resetting`: the UserObjectives of fun, of
    events and of reset ("": not given)."""
    var plain: String
    var asking: String
    var resetting: String
    var gates: Int  # the events of the events' program; the scheduled times' is the one behind them
    var lines: Int  # the rows of n values that the reset program answers

    def __init__(out self, program: String, events: String, reset: String, n: Int) raises:
        self.plain = _made(String(""), program)
        self.asking = String("")
        self.resetting = String("")
        self.gates = 0
        self.lines = 0
        if events.byte_length() > 0:
            self.asking = _made(String(""), events)
            self.gates = _answers(events)
        if reset.byte_length() > 0:
            self.resetting = _made(String(""), reset)
            self.lines = _answers(reset) // n


struct HybridMaps(Movable):
    """What each of the `hits` events gives, a row an event, as values of a program: its derivatives in the state at its own time held fixed and in theta,
    n + k numbers a value of the answer."""
    var across: Int  # (hits, n (n + k)): the state after the event, at a fixed time: [Sigma | its part of theta]
    var moment: Int  # (hits, n + k): the event's time
    var before: Int  # (hits, n (n + k)): the state before the event, at the event's moving time
    var after: Int   # (hits, n (n + k)): the state after it, at that time
    var jump: Int    # (hits, n): R_y f- + R_t - f+, what a scheduled time's motion gives the state after it at a fixed time
    var rate: Int    # (hits, n): f-

    def __init__(out self):
        self.across = -1
        self.moment = -1
        self.before = -1
        self.after = -1
        self.jump = -1
        self.rate = -1


def _counted(mut p: RuleProgram, count: Int) raises -> Int:
    """1, 2, .., count as a column."""
    var ones = p.full([count, 1], Float32(1))
    var ints: List[Int] = [0, 0, 0]
    return p.node(_CUMSUM, [ones], ints, List[Float32](), ShapeN.of([count, 1]))


def _numbered(mut p: RuleProgram, count: Int) raises -> Int:
    """0, 1, .., count - 1 as a row."""
    var from_one = _counted(p, count)
    var one = p.number(from_one, Float32(1))
    return p.transpose(p.sub(from_one, one))


def _cell(mut p: RuleProgram, rows: Int, j: Int, column: Int) raises -> Int:
    """One number of the log, (1, 1)."""
    return p.narrow(p.narrow(rows, 0, j, 1), 1, column, 1)


def _event_slope(mut p: RuleProgram, programs: HybridPrograms, asks: _Asks, kind: Int, point: Int, n: Int, k: Int) raises -> Int:
    """(g_t | g_y | g_q) of the event whose number is `kind`, (1, 1 + n + k): the row its number picks, zeros for a scheduled time."""
    if programs.gates == 0:
        return p.full([1, 1 + n + k], Float32(0))
    var asked = _ask_jacobian(p, programs.asking, point, -1)
    var jac = p.output(asked, asks.jac, [programs.gates, 1 + n + k])
    return p.matmul(p.compare(RULE_EQ, kind, _numbered(p, programs.gates)), jac)


def _moving(mut p: RuleProgram, rate: Int, k: Int) raises -> Int:
    """(1 | f- | 0), (1 + n + k, 1): how the numbers a program takes move along the solution."""
    var parts: List[Int] = [p.full([1, 1], Float32(1)), rate]
    if k > 0:
        parts.append(p.full([k, 1], Float32(0)))
    return p.join(parts, 0)


def hybrid_maps(mut p: RuleProgram, programs: HybridPrograms, asks: _Asks, rows: Int, hits: Int, theta: Int, n: Int, k: Int) raises -> HybridMaps:
    """The derivatives across each event of the log's `rows`, (hits, RESET_LOG_HEAD + 2 n) (module note; proved from g = 0 and y+ = R)."""
    var across = List[Int]()
    var moment = List[Int]()
    var before = List[Int]()
    var after = List[Int]()
    var jumps = List[Int]()
    var rates = List[Int]()
    var own = n + k
    var unit = p.pattern(n, RULE_EQ)
    var still = unit  # (I | 0), (n, n + k)
    if k > 0:
        still = p.join([unit, p.full([n, k], Float32(0))], 1)
    for j in range(hits):  # driver-loop: over the events that happened (program building, once per binding)
        var kind = _cell(p, rows, j, 0)
        var t_here = p.reshape(_cell(p, rows, j, 3), [1])
        var states = p.narrow(rows, 0, j, 1)
        var y_before = p.reshape(p.narrow(states, 1, RESET_LOG_HEAD, n), [n])
        var y_after = p.reshape(p.narrow(states, 1, RESET_LOG_HEAD + n, n), [n])
        var point = _point(p, t_here, y_before, theta)
        var asked = _ask_jacobian(p, programs.plain, point, -1)
        var rate = p.reshape(p.output(asked, asks.fun, [n]), [n, 1])
        var moving = _moving(p, rate, k)
        # (R_t | R_y | R_q) of the row that answered, and the jump of the slope
        var of_state = still
        var drift = rate
        var jump = p.full([n, 1], Float32(0))
        if programs.lines > 0:
            var line = kind
            if programs.lines > programs.gates + 1:  # (a row a scheduled time: the row of its own number)
                var timed = p.compare(RULE_EQ, kind, p.number(kind, Float32(programs.gates)))
                line = p.add(kind, p.mul(timed, _cell(p, rows, j, 1)))
            var question = _ask_jacobian(p, programs.resetting, point, -1)
            var jac = p.output(question, asks.jac, [programs.lines * n, 1 + n + k])
            var picked = p.matmul(p.compare(RULE_EQ, line, _numbered(p, programs.lines)), p.reshape(jac, [programs.lines, n * (1 + n + k)]))
            var whole = p.reshape(picked, [n, 1 + n + k])
            of_state = p.narrow(whole, 1, 1, own)
            drift = p.matmul(whole, moving)
            var behind = _ask_jacobian(p, programs.plain, _point(p, t_here, y_after, theta), -1)
            jump = p.sub(drift, p.reshape(p.output(behind, asks.fun, [n]), [n, 1]))
        # the event's time: -(g_y | g_q) / g', 0 for a scheduled one
        var row = _event_slope(p, programs, asks, kind, point, n, k)
        var found = p.compare(RULE_LT, kind, p.number(kind, Float32(programs.gates)))
        var speed = p.matmul(row, moving)
        var divisor = p.pick(found, speed, p.number(speed, Float32(1)))
        var time = p.scale(p.div(p.narrow(row, 1, 1, own), divisor), Float32(-1))
        moment.append(time)
        across.append(p.reshape(p.add(of_state, p.matmul(jump, time)), [1, n * own]))
        before.append(p.reshape(p.add(still, p.matmul(rate, time)), [1, n * own]))
        after.append(p.reshape(p.add(of_state, p.matmul(drift, time)), [1, n * own]))
        jumps.append(p.reshape(jump, [1, n]))
        rates.append(p.reshape(rate, [1, n]))
    var maps = HybridMaps()
    maps.across = p.join(across, 0)
    maps.moment = p.join(moment, 0)
    maps.before = p.join(before, 0)
    maps.after = p.join(after, 0)
    maps.jump = p.join(jumps, 0)
    maps.rate = p.join(rates, 0)
    return maps^


def _touches(mut c: RuleProgram, programs: HybridPrograms, asks: _Asks, rows: Int, hits: Int, theta: Int, n: Int, k: Int) raises -> Int:
    """The guard's value, (hits,): 1.0 at an event without a slope along the solution (optimize/rules_adjoint_ivp.mojo `_hits_touch`'s test)."""
    var flags = List[Int]()
    for j in range(hits):  # driver-loop: over the events that happened (program building, once per binding)
        var kind = _cell(c, rows, j, 0)
        var t_here = c.reshape(_cell(c, rows, j, 3), [1])
        var y_before = c.reshape(c.narrow(c.narrow(rows, 0, j, 1), 1, RESET_LOG_HEAD, n), [n])
        var point = _point(c, t_here, y_before, theta)
        var asked = _ask_jacobian(c, programs.plain, point, -1)
        var moving = _moving(c, c.reshape(c.output(asked, asks.fun, [n]), [n, 1]), k)
        var row = _event_slope(c, programs, asks, kind, point, n, k)
        var size = c.matmul(c.abs(row), c.abs(moving))
        var length = c.abs(c.matmul(row, moving))
        var touch = c.compare(RULE_LE, length, c.scale(size, DEGENERATE))
        var found = c.compare(RULE_LT, kind, c.number(kind, Float32(programs.gates)))
        flags.append(c.reshape(c.mul(touch, found), [1]))
    return c.join(flags, 0)


def hybrid_adjoint_rule(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, asks: _Asks, extent: Int) raises -> Bool:
    """integrate.solve_ivp's y, t_events[e], y_events[e] or y_resets[e] of a call with resets (module note). `extent`: the rows of the kept output,
    one more than the events that happened. False: no rule for these arguments."""
    var solver = verify_c_function_find(call.name)
    var devices = 0
    var n_out = verify_c_function_describe(solver, devices)
    var y_of = _output_named(solver, String("y"))
    var times_of = _output_named(solver, String("t_events"))
    var states_of = _output_named(solver, String("y_events"))
    var resets_of = _output_named(solver, String("y_resets"))
    if extent < 1 or n_out < 1 or y_of < 0 or times_of < 0 or states_of < 0 or resets_of < 0:
        return False
    # (autograd/function_node.mojo `fn_outputs` THE NUMBERS: part e of output o is o + n_out (e + 1))
    var which = call.output % n_out
    var e = call.output // n_out - 1
    var of_y = call.output == y_of
    if not of_y and (e < 0 or (which != times_of and which != states_of and which != resets_of)):
        return False
    var program = _program_of(doc, root, "fun")
    var events = _program_of(doc, root, "events")
    var reset = _program_of(doc, root, "reset")
    if (program.byte_length() == 0 or (events.byte_length() == 0 and not _absent(doc, root, "events"))
            or (reset.byte_length() == 0 and not _absent(doc, root, "reset"))):
        return False
    var allowed: List[String] = [String("t_span"), String("y0"), String("args"), String("t_eval"), String("terminal"), String("direction"),
                                 String("jac_sparsity"), String("event_times")]
    var method = String("")
    var options = String("")
    if not _named_only(call, allowed) or not _plain_options(doc, root, method, options):
        return False
    var y0_at = call.array("y0")
    var args_at = call.array("args")
    var span_at = call.array("t_span")
    var eval_at = call.array("t_eval")
    var timed_at = call.array("event_times")
    if y0_at < 0 or span_at < 0 or call.in_shapes[y0_at].ndim != 1 or call.in_shapes[span_at].count() != 2:
        return False
    var n = call.in_shapes[y0_at].d[0]
    var k = call.in_shapes[args_at].count() if args_at >= 0 else 0
    var hits = extent - 1
    var points = 0
    if of_y:
        if eval_at < 0 or call.out_shape.ndim != 2 or call.out_shape.d[0] != n:
            return False
        points = call.out_shape.d[1]
    var places = hits + points  # the times at which the sweep stops
    if places < 1 or (not of_y and (hits < 1 or call.out_shape.d[0] < 1)):
        return False
    var of_args = r.wants(args_at)
    var of_span = r.wants(span_at)
    var of_eval = r.wants(eval_at)
    var of_timed = r.wants(timed_at)
    if not (r.wants(y0_at) or of_args or of_span or of_eval or of_timed):
        return True
    var programs = HybridPrograms(program, events, reset, n)
    # FORWARD: the events, and with y the answer and its times; t_span, args, y0
    var log_shape: List[Int] = [extent, RESET_LOG_HEAD + 2 * n]
    var log_kept = r.keep_kept(log_shape)
    var answer_kept = r.keep_answer() if of_y else -1
    var times_kept = r.keep_input(eval_at) if of_y else -1
    var span_kept = r.keep_input(span_at)
    var args_kept = r.keep_input(args_at) if args_at >= 0 else -1
    var start_kept = r.keep_input(y0_at) if of_span else -1
    var g = r.gradient()
    var carried = _carried(k, of_args)
    var members = _backward_members(_made(_augmented_form(k, carried, True), program), method, options, k)
    r.failed = String(_STOPPED_WORDS)
    var own = n + k
    var y0_bar = -1
    var args_bar = -1
    var span_bar = -1
    var eval_bar = -1
    var timed_bar = -1
    ref p = r.backward
    var t_first = p.narrow(p.line(span_kept), 0, 0, 1)
    var theta = p.line(args_kept) if k > 0 else -1
    # ---- the one line of times: each event's place on it and each answered time's, counted from 1
    var line = _counted(p, places)
    var hit_at = -1    # (places, hits): 1 where the event stands at the place
    var point_at = -1  # (places, points)
    var times = -1     # (places, 1)
    var states = -1    # (places, n): the state at the place, before its reset
    var rows = -1
    var kinds = -1
    var maps = HybridMaps()
    if hits > 0:
        rows = p.narrow(log_kept, 0, 1, hits)
        kinds = p.narrow(rows, 1, 0, 1)
        var earlier = p.narrow(rows, 1, 2, 1)
        hit_at = p.compare(RULE_EQ, line, p.transpose(p.add(_counted(p, hits), earlier)))
        times = p.matmul(hit_at, p.narrow(rows, 1, 3, 1))
        states = p.matmul(hit_at, p.narrow(rows, 1, RESET_LOG_HEAD, n))
        maps = hybrid_maps(p, programs, asks, rows, hits, theta, n, k)
    var gradient_rows = -1
    var asked_times = -1
    var asked_states = -1
    if points > 0:
        var place = _counted(p, points)
        if hits > 0:  # (an event stands before answered time i where fewer than i of them stand before it)
            var ahead = p.compare(RULE_LT, p.transpose(p.narrow(rows, 1, 2, 1)), place)
            place = p.add(place, p.sum(ahead, [1]))
        point_at = p.compare(RULE_EQ, line, p.transpose(place))
        gradient_rows = p.transpose(g)
        asked_times = p.reshape(p.narrow(p.line(times_kept), 0, 0, points), [points, 1])
        asked_states = p.transpose(answer_kept)
        var those = p.matmul(point_at, asked_times)
        var them = p.matmul(point_at, asked_states)
        times = those if times < 0 else p.add(times, those)
        states = them if states < 0 else p.add(states, them)
    # ---- what the loss gives each place, in the state and in theta
    var seeds = -1
    var by_moment = -1  # (hits, 1): what it gives the time of a scheduled one beside the sweep
    if of_y:
        seeds = p.matmul(point_at, gradient_rows)
        if k > 0:
            seeds = p.join([seeds, p.full([places, k], Float32(0))], 1)
    else:
        var many = call.out_shape.d[0]
        var mine = p.compare(RULE_EQ, kinds, p.number(kinds, Float32(e)))
        var member = p.mul(mine, p.compare(RULE_EQ, p.narrow(rows, 1, 1, 1), _numbered(p, many)))  # (hits, many)
        var given = p.matmul(member, p.reshape(g, [many, 1 if which == times_of else n]))
        var map = maps.moment
        if which != times_of:
            map = maps.before if which == states_of else maps.after
        var weighed = List[Int]()
        for j in range(hits):  # driver-loop: over the events that happened (program building, once per binding)
            var one = p.narrow(given, 0, j, 1)
            var row = p.narrow(map, 0, j, 1)
            weighed.append(p.mul(one, row) if which == times_of else p.matmul(one, p.reshape(row, [n, own])))
        seeds = p.matmul(hit_at, p.join(weighed, 0))
        if of_timed:
            if which == times_of:
                by_moment = given
            else:
                var along = maps.rate  # the state before moves with the time by f-, the one after by R_y f- + R_t
                if which == resets_of:
                    var behind = List[Int]()
                    for j in range(hits):  # driver-loop: as above
                        var t_here = p.reshape(_cell(p, rows, j, 3), [1])
                        var y_after = p.reshape(p.narrow(p.narrow(rows, 0, j, 1), 1, RESET_LOG_HEAD + n, n), [n])
                        var asked = _ask_jacobian(p, programs.plain, _point(p, t_here, y_after, theta), -1)
                        behind.append(p.reshape(p.output(asked, asks.fun, [n]), [1, n]))
                    along = p.add(maps.jump, p.join(behind, 0))
                by_moment = p.sum(p.mul(given, along), [1])
    # ---- the sweep, the last place first
    var a = p.full([1, n], Float32(0))
    var q = p.full([carried], Float32(0)) if carried > 0 else -1
    var direct = -1
    var pressed = List[Int]()  # a+ . jump at each place, the last first
    var across = p.matmul(hit_at, maps.across) if hits > 0 else -1
    var jumps = p.matmul(hit_at, maps.jump) if hits > 0 and of_timed else -1
    var resting = -1
    if hits > 0:
        var held = p.sum(hit_at, [1])
        resting = p.sub(p.number(held, Float32(1)), held)  # (places, 1): 1 at an answered time, which changes no state
    var big = 2 * n + carried
    var i = places - 1
    while i >= 0:  # driver-loop: over the places of the one line of times, the last first (program building, once per binding)
        var given = p.narrow(seeds, 0, i, 1)
        var back = p.narrow(given, 1, 0, n)
        var to_theta = p.narrow(given, 1, n, k) if k > 0 and of_args else -1
        if hits > 0:
            if of_timed:
                pressed.append(p.reshape(p.matmul(a, p.transpose(p.narrow(jumps, 0, i, 1))), [1]))
            var pulled = p.matmul(a, p.reshape(p.narrow(across, 0, i, 1), [n, own]))
            back = p.add(back, p.add(p.narrow(pulled, 1, 0, n), p.mul(p.narrow(resting, 0, i, 1), a)))
            if to_theta >= 0:
                to_theta = p.add(to_theta, p.narrow(pulled, 1, n, k))
        else:
            back = p.add(back, a)
        if to_theta >= 0:
            direct = to_theta if direct < 0 else p.add(direct, to_theta)
        var t_here = p.reshape(p.narrow(times, 0, i, 1), [1])
        var t_before = p.reshape(p.narrow(times, 0, i - 1, 1), [1]) if i > 0 else t_first
        var y_here = p.reshape(p.narrow(states, 0, i, 1), [n])
        var flat = _one_interval(p, members, t_here, t_before, y_here, p.reshape(back, [n]), q, theta, _output_named(solver, String("y")), big)
        a = p.reshape(p.narrow(flat, 0, n, n), [1, n])
        if carried > 0:
            q = p.narrow(flat, 0, 2 * n, carried)
        i -= 1
    y0_bar = p.reshape(a, call.in_shapes[y0_at].dims())
    if of_args and k > 0:
        args_bar = p.reshape(p.add(q, p.reshape(direct, [k])), call.in_shapes[args_at].dims())
    if of_span:
        var first_bar = _start_pull(p, programs.plain, asks, p.reshape(a, [n]), t_first, p.line(start_kept), theta, n)
        var both = p.join([first_bar, p.full([1], Float32(0))], 0)  # (no event and no answered state moves with tf)
        span_bar = p.reshape(both, call.in_shapes[span_at].dims())
    if of_eval and of_y:
        # an answered state moves with its own time by f there
        var moved = List[Int]()
        for j in range(points):  # driver-loop: over the answered times (program building, once per binding)
            var t_here = p.reshape(p.narrow(asked_times, 0, j, 1), [1])
            var y_here = p.reshape(p.narrow(asked_states, 0, j, 1), [n])
            var asked = _ask_jacobian(p, programs.plain, _point(p, t_here, y_here, theta), -1)
            var rate = p.reshape(p.output(asked, asks.fun, [n]), [n, 1])
            moved.append(p.reshape(p.matmul(p.narrow(gradient_rows, 0, j, 1), rate), [1]))
        var reached = p.fit(p.join(moved, 0), 0, call.in_shapes[eval_at].count())
        eval_bar = p.reshape(reached, call.in_shapes[eval_at].dims())
    if of_timed:
        var many = call.in_shapes[timed_at].count()
        if hits > 0:
            var by_place = p.flip(p.join(pressed, 0), [0])  # (the places in their order)
            var by_hit = p.matmul(p.transpose(hit_at), p.reshape(by_place, [places, 1]))
            if by_moment >= 0:
                by_hit = p.add(by_hit, by_moment)
            var timed = p.compare(RULE_EQ, kinds, p.number(kinds, Float32(programs.gates)))
            var member = p.mul(timed, p.compare(RULE_EQ, p.narrow(rows, 1, 1, 1), _numbered(p, many)))  # (hits, many)
            timed_bar = p.reshape(p.matmul(p.transpose(member), by_hit), call.in_shapes[timed_at].dims())
    r.give(y0_at, y0_bar)
    if args_bar >= 0:
        r.give(args_at, args_bar)
    if span_bar >= 0:
        r.give(span_at, span_bar)
    if eval_bar >= 0:
        r.give(eval_at, eval_bar)
    elif not of_y:
        r.give_zero(eval_at)  # (where the states are asked moves no event)
    if timed_bar >= 0:
        r.give(timed_at, timed_bar)
    else:
        r.give_zero(timed_at)  # (none was reached)
    if hits > 0 and programs.gates > 0:
        ref c = r.guard
        var kept = c.output(r.n, FN_KEPT_NUMBER, log_shape)
        var guard_theta = c.line(args_at) if k > 0 else -1
        var flag = _touches(c, programs, asks, c.narrow(kept, 0, 1, hits), hits, guard_theta, n, k)
        r.refuse_if(flag, String(_TOUCH_WORDS))
    return True
