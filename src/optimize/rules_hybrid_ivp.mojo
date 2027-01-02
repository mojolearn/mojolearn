# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ADJOINT OF AN INTEGRATION WHOSE STATE IS RESET AT EVENTS (lanes S5 and S5a: integrate.solve_ivp and integrate.forward_sensitivity with `reset` or
`event_times`): the continuous adjoint of optimize/rules_adjoint_ivp.mojo, whose interval between two times it calls, and at each event the transpose of
the derivative across it. With a+ the gradient in the state after the event, f- and f+ the slopes before and after it, g' = g_t + g_y f- (that file's
module note EVENTS):

    a- = R_y' a+ - g_y' s,      q gets R_q' a+ - g_q' s,      s = a+ . (R_y f- + R_t - f+) / g',

which is a- = Sigma' a+, Sigma = R_y + (f+ - R_y f- - R_t) g_y / g' the saltation matrix (optimize/hybrid_program.mojo; M. di Bernardo and others,
Piecewise-smooth Dynamical Systems, 2008, section 2.5). At a scheduled time s_k, which moves with no number, a- = R_y' a+ and q gets R_q' a+; the time itself gets
a+ . (R_y f- + R_t - f+). Written here from the implicit function theorem; no code of an implementation was read.

WHAT HAPPENED IS DATA, THE PROGRAM IS BOUND TO COUNTS. The call keeps its events for this node (optimize/stepper_answer.mojo `reset_rows`: which event, which
of its own, how many times of t_eval before it, its time, the state before and after). How many there are is part of the binding (the extent); in which order
they fall among each other and among t_eval's times is read from the rows: each takes its place on the one line of times by a matrix of 0 and 1.
Each event's derivative across it is formed once, whichever event it is, as the row that its number picks.

A BATCH OF STATES: each has the sweep of one state over its own events, as the batches of optimize/rules_solvers.mojo have; args, t_span, t_eval and event_times get
the sum. The binding holds the most events a state has. A state with fewer, or one that a terminal event ended before the last times of t_eval, has PLACES
WITHOUT A MEANING: they stand behind all others, at the state's last time, so that the intervals between them have no length, they change nothing of the
adjoint (the derivative across one is the identity) and are given nothing. The programs are asked at (t0, y0) there, a point where the forward asked them.

WHAT IS SERVED: y at t_eval, t_events, y_events and y_resets, by every method; the gradients of y0, args, t_span, t_eval and event_times. Events at one time are
in the order they were applied: the derivative is the product in that order.
AT EVERY STEP (lane S14a: `reset_steps`, optimize/hybrid_body.mojo) the last row P of the reset takes the state back to a set that the equations keep: P(t, y, q) = y
on it, and a solution that is on it stays. So a motion of (y, q) along the set goes through each later P as it is, and what is off the set is taken out by the first
one, which the steps bring to t0 as they shorten: the derivative of the solution is that of the flow behind P at t0, a0- = P_y' a0+ and q gets P_q' a0+
(`hybrid_started`), and behind an event P follows the reset, so its derivatives are P's after R's. No step is a place of the sweep.
NOT SERVED (False): y at the solver's own steps. Where a step ends is the step control's choice and moves with the event before it, so the derivative of the
state there would be one of the control's choices. THE GUARD refuses an event that only touches 0, as there.

THE SWEEP IS ANY STATE'S: `HybridPrograms` and `HybridSweep` know programs of (t, state, theta) alone, so optimize/rules_sensitivity.mojo sweeps the joined
equation of a solution and its derivatives by the same body, over the joined events and the joined reset.

IN FLOAT64 (lane w1478, 2027-01-02; optimize/rules_adjoint_ivp.mojo IN FLOAT64). A float64 solve with resets or scheduled times (dtype='float64', float64
tensors: optimize/rules_implicit_ivp.mojo `_float64_rule`) has this rule by THE SAME TEXT, ONE BODY OVER THE WORD at the level of the rule: the kit writes the
backward and the guard in float64, and
  the kept rows            are the solve's own word (optimize/stepper_answer.mojo `reset_rows[W]`): the events' times and states are the float64 numbers the
                           integration had, and a row's whole numbers (which event, a count) are exact float64 numbers;
  a program's question     is asked in float64: the values by `_value_at`, values and Jacobian by `_jacobian_at` (sensitivity.evaluate at the point; the
                           float32 statements stand where they stood, in the other branch);
  the backward integration is the solve's own method with dtype='float64' (`options`);
  the counts 1, 2, ..      are float32 numbers in both widths (`_counted`: the session's cumulative sum, of small whole numbers), widened where a float64
                           operation meets them, exact;
  the guard's threshold    is the square root of float64's spacing (DEGENERATE_WIDE), and its words say float64.
The derivative then holds the digits the tolerances ask for, as the continuous adjoint of a float64 solve without resets does.

CARE: bound once per node, output and set of shapes; the questions of the programs are four an event, and a place is one backward integration. State: none.
UNSAFE MEMORY OPERATIONS: none."""
from autograd.function_node_words import FN_KEPT_NUMBER
from autograd.function_rule_kit import RULE_EQ, RULE_LE, RULE_LT, RuleBuild, RuleCall, RuleProgram
from autograd.rankn import ShapeN
from core.native_json_value import JsonDoc
from core.verify_c import verify_c_function_describe, verify_c_function_find
from optimize.hybrid_words import RESET_LOG_HEAD
from optimize.rule_arguments import rule_truth
from optimize.rules_adjoint_ivp import (
    _STOPPED_WORDS, _TOUCH_WORDS, _augmented_form, _backward_members, _carried, _one_interval, _plain_options, _point, _start_pull,
)
from optimize.rules_adjoint_ivp import DEGENERATE_WIDE, _TOUCH_WORDS_WIDE, _value_at  # lane w1478: the float64 forms
from optimize.rules_solvers import (
    DEGENERATE, _Asks, _absent, _answers, _ask_jacobian, _jacobian_at, _made, _named_only, _output_named, _program_of,
)

comptime _CUMSUM = 75


struct HybridPrograms(Movable):
    """The programs of a call with resets, as its node names them, what their answers hold, and the integration between two times. `plain`, `asking`,
    `resetting`: the UserObjectives of the slope, of the events and of the reset ("": not given), each of (t, the n numbers of the state, theta's k)."""
    var plain: String
    var asking: String
    var resetting: String
    var gates: Int    # the events of the events' program; the scheduled times' is the one behind them
    var lines: Int    # the rows of n values that the reset program answers
    var steps: Bool   # the last of them is the end of every step's (module note AT EVERY STEP)
    var n: Int
    var k: Int
    var carried: Int  # how many of theta's gradient the backward integration carries (optimize/rules_adjoint_ivp.mojo `_carried`)
    var members: String  # the backward integration's arguments
    var y_at: Int        # which output of it is y

    def __init__(out self, program: String, events: String, reset: String, n: Int, k: Int, of_args: Bool, method: String, options: String,
                 steps: Bool) raises:
        self.steps = steps
        self.plain = _made(String(""), program)
        self.asking = String("")
        self.resetting = String("")
        self.gates = 0
        self.lines = 0
        self.n = n
        self.k = k
        self.carried = _carried(k, of_args)
        self.members = _backward_members(_made(_augmented_form(k, self.carried, True), program), method, options, k)
        self.y_at = _output_named(verify_c_function_find(String("integrate.solve_ivp")), String("y"))
        if events.byte_length() > 0:
            self.asking = _made(String(""), events)
            self.gates = _answers(events)
        if reset.byte_length() > 0:
            self.resetting = _made(String(""), reset)
            self.lines = _answers(reset) // n


struct HybridLog(Copyable, Movable):
    """One state's rows of the kept output, as values of a program."""
    var rows: Int   # (hits, RESET_LOG_HEAD + 2 n); -1 without one
    var hits: Int
    var ahead: Int  # (1, RESET_LOG_HEAD + 2 n): how many events happened, how many times were reached, the last time
    var pads: Bool  # the rows may have places without a meaning (a batch's)
    var start: Int  # (n,), the state at t0: read where `pads`
    var t_first: Int  # (1,)

    def __init__(out self, mut p: RuleProgram, log: Int, hits: Int, pads: Bool, start: Int, t_first: Int) raises:
        """`log`: (1 + hits, RESET_LOG_HEAD + 2 n)."""
        self.hits = hits
        self.rows = p.narrow(log, 0, 1, hits) if hits > 0 else -1
        self.ahead = p.narrow(log, 0, 0, 1)
        self.pads = pads
        self.start = start
        self.t_first = t_first

    def cell(self, mut p: RuleProgram, j: Int, column: Int) raises -> Int:
        """One number of row j, (1, 1)."""
        return p.narrow(p.narrow(self.rows, 0, j, 1), 1, column, 1)

    def held(self, mut p: RuleProgram, j: Int) raises -> Int:
        """(1, 1): 1 where row j is an event's, 0 where it has no meaning."""
        var kind = self.cell(p, j, 0)
        return p.compare(RULE_LE, p.number(kind, Float32(0)), kind)

    def time(self, mut p: RuleProgram, j: Int) raises -> Int:
        """(1,): where the programs are asked for row j."""
        var t = p.reshape(self.cell(p, j, 3), [1])
        return p.pick(p.reshape(self.held(p, j), [1]), t, self.t_first) if self.pads else t

    def state(self, mut p: RuleProgram, j: Int, n: Int, after: Bool) raises -> Int:
        """(n,): the state before the event, or after it."""
        var y = p.reshape(p.narrow(p.narrow(self.rows, 0, j, 1), 1, RESET_LOG_HEAD + (n if after else 0), n), [n])
        return p.pick(p.reshape(self.held(p, j), [1]), y, self.start) if self.pads else y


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
    """1, 2, .., count as a column: float32 numbers in both widths (lane w1478: the session's cumulative sum adds float32 words, so its ones are
    written as float32 numbers in a float64 program too, as the kit's own `_places` writes them; a float64 operation that meets the counts widens them,
    exact). In a float32 program: the statements that stood here."""
    var was = p.float32_on()
    var ones = p.full([count, 1], Float32(1))
    p.float32_off(was)
    var ints: List[Int] = [0, 0, 0]
    return p.node(_CUMSUM, [ones], ints, List[Float32](), ShapeN.of([count, 1]))


def _numbered(mut p: RuleProgram, count: Int) raises -> Int:
    """0, 1, .., count - 1 as a row."""
    var from_one = _counted(p, count)
    var one = p.number(from_one, Float32(1))
    return p.transpose(p.sub(from_one, one))


def _event_slope(mut p: RuleProgram, programs: HybridPrograms, asks: _Asks, kind: Int, point: Int) raises -> Int:
    """(g_t | g_y | g_q) of the event whose number is `kind`, (1, 1 + n + k): the row its number picks, zeros for a scheduled time and for no event."""
    var all = 1 + programs.n + programs.k
    if programs.gates == 0:
        return p.full([1, all], Float32(0))
    var jac = -1
    if p.wide:  # lane w1478: the events' Jacobian in float64 (module note IN FLOAT64)
        _ = _jacobian_at(p, programs.asking, point, asks, programs.gates, jac)
    else:
        var asked = _ask_jacobian(p, programs.asking, point, -1)
        jac = p.output(asked, asks.jac, [programs.gates, all])
    return p.matmul(p.compare(RULE_EQ, kind, _numbered(p, programs.gates)), jac)


def _found(mut p: RuleProgram, programs: HybridPrograms, log: HybridLog, j: Int) raises -> Int:
    """(1, 1): 1 where row j is an event of the events' program."""
    var kind = log.cell(p, j, 0)
    var found = p.compare(RULE_LT, kind, p.number(kind, Float32(programs.gates)))
    return p.mul(found, log.held(p, j)) if log.pads else found


def _moving(mut p: RuleProgram, rate: Int, k: Int) raises -> Int:
    """(1 | f- | 0), (1 + n + k, 1): how the numbers a program takes move along the solution."""
    var parts: List[Int] = [p.full([1, 1], Float32(1)), rate]
    if k > 0:
        parts.append(p.full([k, 1], Float32(0)))
    return p.join(parts, 0)


def _step_slopes(mut p: RuleProgram, programs: HybridPrograms, asks: _Asks, t: Int, y: Int, theta: Int) raises -> Int:
    """(P_t | P_y | P_q), (n, 1 + n + k), of the row that the end of every step is taken to, at the time `t` (1,) and the state `y` (n,)."""
    var n = programs.n
    var jac = -1
    if p.wide:  # lane w1478: the reset's Jacobian in float64
        _ = _jacobian_at(p, programs.resetting, _point(p, t, y, theta), asks, programs.lines * n, jac)
    else:
        var question = _ask_jacobian(p, programs.resetting, _point(p, t, y, theta), -1)
        jac = p.output(question, asks.jac, [programs.lines * n, 1 + n + programs.k])
    return p.narrow(jac, 0, (programs.lines - 1) * n, n)


def hybrid_maps(mut p: RuleProgram, programs: HybridPrograms, asks: _Asks, log: HybridLog, theta: Int) raises -> HybridMaps:
    """The derivatives across each event of the log (module note; proved from g = 0 and y+ = R)."""
    var across = List[Int]()
    var moment = List[Int]()
    var before = List[Int]()
    var after = List[Int]()
    var jumps = List[Int]()
    var rates = List[Int]()
    var n = programs.n
    var k = programs.k
    var own = n + k
    var unit = p.pattern(n, RULE_EQ)
    var still = unit  # (I | 0), (n, n + k)
    if k > 0:
        still = p.join([unit, p.full([n, k], Float32(0))], 1)
    for j in range(log.hits):  # driver-loop: over the events that happened (program building, once per binding)
        var kind = log.cell(p, j, 0)
        var t_here = log.time(p, j)
        var point = _point(p, t_here, log.state(p, j, n, False), theta)
        # (lane w1478: `_value_at`, whose float32 branch is the two statements that stood here: the first question and its values)
        var rate = p.reshape(_value_at(p, programs.plain, asks, point, n), [n, 1])
        var moving = _moving(p, rate, k)
        # (R_t | R_y | R_q) of the row that answered, and the jump of the slope
        var of_state = still
        var drift = rate
        var jump = p.full([n, 1], Float32(0))
        if programs.lines > 0:
            var line = kind
            if programs.lines - (1 if programs.steps else 0) > programs.gates + 1:  # (a row a scheduled time: the row of its own number)
                var timed = p.compare(RULE_EQ, kind, p.number(kind, Float32(programs.gates)))
                line = p.add(kind, p.mul(timed, log.cell(p, j, 1)))
            # lane w1478: in a float64 program one question answers the reset's values and its Jacobian in float64 (`_jacobian_at`); a float32
            # program asks as it did, and reads the values where it read them (below)
            var question = -1
            var jac = -1
            var landed = -1  # the reset's values, (lines n,): a float64 program's
            if p.wide:
                landed = _jacobian_at(p, programs.resetting, point, asks, programs.lines * n, jac)
            else:
                question = _ask_jacobian(p, programs.resetting, point, -1)
                jac = p.output(question, asks.jac, [programs.lines * n, 1 + n + k])
            var choice = p.compare(RULE_EQ, line, _numbered(p, programs.lines))
            var picked = p.matmul(choice, p.reshape(jac, [programs.lines, n * (1 + n + k)]))
            var whole = p.reshape(picked, [n, 1 + n + k])
            if programs.steps:  # (P behind R: P_y R' + (P_t | 0 | P_q), read where R left the state)
                if not p.wide:
                    landed = p.output(question, asks.fun, [programs.lines * n])
                var left = p.reshape(p.matmul(choice, p.reshape(landed, [programs.lines, n])), [n])
                if log.pads:
                    left = p.pick(p.reshape(log.held(p, j), [1]), left, log.start)
                var last = _step_slopes(p, programs, asks, t_here, left, theta)
                var direct: List[Int] = [p.narrow(last, 1, 0, 1), p.full([n, n], Float32(0))]
                if k > 0:
                    direct.append(p.narrow(last, 1, 1 + n, k))
                whole = p.add(p.matmul(p.narrow(last, 1, 1, n), whole), p.join(direct, 1))
            of_state = p.narrow(whole, 1, 1, own)
            drift = p.matmul(whole, moving)
            var behind = _value_at(p, programs.plain, asks, _point(p, t_here, log.state(p, j, n, True), theta), n)  # (lane w1478: f+, in the program's width)
            jump = p.sub(drift, p.reshape(behind, [n, 1]))
            if log.pads:  # (no event: nothing is changed)
                var held = log.held(p, j)
                of_state = p.pick(held, of_state, still)
                jump = p.mul(held, jump)
        # the event's time: -(g_y | g_q) / g', 0 for a scheduled one
        var row = _event_slope(p, programs, asks, kind, point)
        var speed = p.matmul(row, moving)
        var divisor = p.pick(_found(p, programs, log, j), speed, p.number(speed, Float32(1)))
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


def hybrid_touches(mut c: RuleProgram, programs: HybridPrograms, asks: _Asks, log: HybridLog, theta: Int) raises -> Int:
    """The guard's value, (hits,): 1.0 at an event without a slope along the solution (optimize/rules_adjoint_ivp.mojo `_hits_touch`'s test)."""
    var flags = List[Int]()
    for j in range(log.hits):  # driver-loop: over the events that happened (program building, once per binding)
        var point = _point(c, log.time(c, j), log.state(c, j, programs.n, False), theta)
        var moving = _moving(c, c.reshape(_value_at(c, programs.plain, asks, point, programs.n), [programs.n, 1]), programs.k)
        var row = _event_slope(c, programs, asks, log.cell(c, j, 0), point)
        var size = c.matmul(c.abs(row), c.abs(moving))
        var length = c.abs(c.matmul(row, moving))
        # (lane w1478: in a float64 program the square root of float64's spacing, as `_hits_touch` has it)
        var touch = c.compare(RULE_LE, length, c.scale_exact(size, DEGENERATE, DEGENERATE_WIDE))
        flags.append(c.reshape(c.mul(touch, _found(c, programs, log, j)), [1]))
    return c.join(flags, 0)


def hybrid_mine(mut p: RuleProgram, log: HybridLog, e: Int, many: Int) raises -> Int:
    """(hits, many): 1 where the row is event e's own number 0, 1, .."""
    var kinds = p.narrow(log.rows, 1, 0, 1)
    var mine = p.compare(RULE_EQ, kinds, p.number(kinds, Float32(e)))
    return p.mul(mine, p.compare(RULE_EQ, p.narrow(log.rows, 1, 1, 1), _numbered(p, many)))


def hybrid_shares(mut p: RuleProgram, programs: HybridPrograms, hits: Int, maps: HybridMaps, by_time: Int, by_before: Int, by_after: Int,
                  by_theta: Int) raises -> Int:
    """(hits, n + k): what a loss gives the state at each event's own time held fixed, and theta, from its gradients in the event's time (hits, 1), in the
    state before it and after it (hits, n), and in theta (hits, k); -1 for none of one."""
    var own = programs.n + programs.k
    var every = List[Int]()
    for j in range(hits):  # driver-loop: over the events that happened (program building, once per binding)
        var total = -1
        if by_time >= 0:
            total = p.mul(p.narrow(by_time, 0, j, 1), p.narrow(maps.moment, 0, j, 1))
        for side in range(2):  # small-loop(the states before and after)
            var given = by_before if side == 0 else by_after
            if given >= 0:
                var map = p.reshape(p.narrow(maps.before if side == 0 else maps.after, 0, j, 1), [programs.n, own])
                var term = p.matmul(p.narrow(given, 0, j, 1), map)
                total = term if total < 0 else p.add(total, term)
        if by_theta >= 0:
            var term = p.pad(p.narrow(by_theta, 0, j, 1), 1, programs.n, 0)
            total = term if total < 0 else p.add(total, term)
        every.append(total)
    return p.join(every, 0)


struct HybridSweep(Movable):
    """The gradients a sweep answers: the state's at t0 (1, n), theta's (k,) and the scheduled times' (many,), -1 where none was asked."""
    var start: Int
    var theta: Int
    var timed: Int

    def __init__(out self):
        self.start = -1
        self.theta = -1
        self.timed = -1


struct HybridPoints(Copyable, Movable):
    """The answered times of a sweep: their count, and (count, 1) times, (count, n) states and (count, n) gradients."""
    var count: Int
    var times: Int
    var states: Int
    var seeds: Int

    def __init__(out self):
        self.count = 0
        self.times = -1
        self.states = -1
        self.seeds = -1

    def settle(mut self, mut p: RuleProgram, log: HybridLog) raises:
        """Of a batch: a time the state did not reach stands at its last one, holds the start's state and is given nothing."""
        var at = _counted(p, self.count)
        var reached = p.compare(RULE_LE, at, p.narrow(log.ahead, 1, 1, 1))
        self.times = p.pick(reached, self.times, p.narrow(log.ahead, 1, 2, 1))
        self.states = p.pick(reached, self.states, p.reshape(log.start, [1, p.dim(log.start, 0)]))
        self.seeds = p.pick(reached, self.seeds, p.number(self.seeds, Float32(0)))


def hybrid_sweep(mut p: RuleProgram, programs: HybridPrograms, log: HybridLog, maps: HybridMaps, points: HybridPoints, shares: Int, by_moment: Int,
                 theta: Int, of_args: Bool, timed: Int) raises -> HybridSweep:
    """THE SWEEP of one state (module note), the last place first. `shares`: `hybrid_shares`, -1 for none; `by_moment`: (hits, 1), what the loss gives a
    scheduled time beside the sweep, -1 for none; `timed`: how many scheduled times ask a gradient (0: none does)."""
    var n = programs.n
    var k = programs.k
    var own = n + k
    var hits = log.hits
    var places = hits + points.count
    # ---- the one line of times: each event's place on it and each answered time's, counted from 1
    var line = _counted(p, places)
    var hit_at = -1  # (places, hits): 1 where the event stands at the place
    var times = -1   # (places, 1)
    var states = -1  # (places, n): the state at the place, before its reset
    var seeds = -1   # (places, n + k)
    if hits > 0:
        var place = _counted(p, hits)
        if points.count > 0:  # (the answered times stand on the line too; a call's t_eval does not where the loss reads no state there)
            place = p.add(place, p.narrow(log.rows, 1, 2, 1))
        hit_at = p.compare(RULE_EQ, line, p.transpose(place))
        times = p.matmul(hit_at, p.narrow(log.rows, 1, 3, 1))
        var before = p.narrow(log.rows, 1, RESET_LOG_HEAD, n)
        if log.pads:
            var kinds = p.narrow(log.rows, 1, 0, 1)
            before = p.pick(p.compare(RULE_LE, p.number(kinds, Float32(0)), kinds), before, p.reshape(log.start, [1, n]))
        states = p.matmul(hit_at, before)
        if shares >= 0:
            seeds = p.matmul(hit_at, shares)
    if points.count > 0:
        var place = _counted(p, points.count)
        if hits > 0:  # (an event stands before answered time i where fewer than i of them stand before it)
            var ahead = p.compare(RULE_LT, p.transpose(p.narrow(log.rows, 1, 2, 1)), place)
            place = p.add(place, p.sum(ahead, [1]))
        var point_at = p.compare(RULE_EQ, line, p.transpose(place))
        var those = p.matmul(point_at, points.times)
        var them = p.matmul(point_at, points.states)
        times = those if times < 0 else p.add(times, those)
        states = them if states < 0 else p.add(states, them)
        var given = p.fit(p.matmul(point_at, points.seeds), 1, own)
        seeds = given if seeds < 0 else p.add(seeds, given)
    # ---- the sweep
    var swept = HybridSweep()
    var a = p.full([1, n], Float32(0))
    var q = p.full([programs.carried], Float32(0)) if programs.carried > 0 else -1
    var direct = -1
    var pressed = List[Int]()  # a+ . jump at each place, the last first
    var across = p.matmul(hit_at, maps.across) if hits > 0 else -1
    var jumps = p.matmul(hit_at, maps.jump) if hits > 0 and timed > 0 else -1
    var resting = -1
    if hits > 0:
        var held = p.sum(hit_at, [1])
        resting = p.sub(p.number(held, Float32(1)), held)  # (places, 1): 1 at an answered time, which changes no state
    var i = places - 1
    while i >= 0:  # driver-loop: over the places of the one line of times, the last first (program building, once per binding)
        var given = p.narrow(seeds, 0, i, 1)
        var back = p.narrow(given, 1, 0, n)
        var to_theta = p.narrow(given, 1, n, k) if k > 0 and of_args else -1
        if hits > 0:
            if timed > 0:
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
        var t_before = p.reshape(p.narrow(times, 0, i - 1, 1), [1]) if i > 0 else log.t_first
        var y_here = p.reshape(p.narrow(states, 0, i, 1), [n])
        var flat = _one_interval(p, programs.members, t_here, t_before, y_here, p.reshape(back, [n]), q, theta, programs.y_at,
                                 2 * n + programs.carried)
        a = p.reshape(p.narrow(flat, 0, n, n), [1, n])
        if programs.carried > 0:
            q = p.narrow(flat, 0, 2 * n, programs.carried)
        i -= 1
    swept.start = a
    if of_args and k > 0:
        swept.theta = p.add(q, p.reshape(direct, [k]))
    if timed > 0 and hits > 0:
        var by_place = p.flip(p.join(pressed, 0), [0])  # (the places in their order)
        var by_hit = p.matmul(p.transpose(hit_at), p.reshape(by_place, [places, 1]))
        if by_moment >= 0:
            by_hit = p.add(by_hit, by_moment)
        swept.timed = p.reshape(p.matmul(p.transpose(hybrid_mine(p, log, programs.gates, timed)), by_hit), [timed])
    return swept^


def hybrid_started(mut p: RuleProgram, programs: HybridPrograms, asks: _Asks, mut swept: HybridSweep, t_first: Int, start: Int, theta: Int) raises:
    """The sweep's gradients taken through P at t0 (module note AT EVERY STEP), where the call has one. `start`: the state at t0, (n,)."""
    if not programs.steps:
        return
    var last = _step_slopes(p, programs, asks, t_first, start, theta)
    var pulled = p.matmul(swept.start, p.narrow(last, 1, 1, programs.n + programs.k))
    swept.start = p.narrow(pulled, 1, 0, programs.n)
    if swept.theta >= 0:
        swept.theta = p.add(swept.theta, p.reshape(p.narrow(pulled, 1, programs.n, programs.k), [programs.k]))


def hybrid_more(mut p: RuleProgram, total: Int, one: Int) raises -> Int:
    """A sum over the states, in their order; -1: nothing yet."""
    if one < 0:
        return total
    return one if total < 0 else p.add(total, one)


def hybrid_event_moved(mut p: RuleProgram, programs: HybridPrograms, asks: _Asks, log: HybridLog, maps: HybridMaps, theta: Int, given: Int, after: Bool) raises -> Int:
    """(hits, 1): what a gradient `given` (hits, n) in the states before the events, or after them, gives each one's own time: the state before moves with it
    by f-, the one after by R_y f- + R_t, which is the jump and f+."""
    var along = maps.rate
    if after:
        var behind = List[Int]()
        for j in range(log.hits):  # driver-loop: over the events that happened (program building, once per binding)
            var value = _value_at(p, programs.plain, asks, _point(p, log.time(p, j), log.state(p, j, programs.n, True), theta), programs.n)
            behind.append(p.reshape(value, [1, programs.n]))
        along = p.add(maps.jump, p.join(behind, 0))
    return p.sum(p.mul(given, along), [1])


def hybrid_guarded(mut r: RuleBuild, programs: HybridPrograms, asks: _Asks, extent: Int, count: Int, is_batch: Bool, y0_at: Int, each: Int,
                   span_at: Int, args_at: Int) raises:
    """THE GUARD over the kept rows of every state, where the call has events of a program. `each`: the numbers of y0 a state, the first of the
    state's."""
    if extent < 2 or programs.gates == 0:
        return
    var wide = RESET_LOG_HEAD + 2 * programs.n
    var shape = List[Int]()
    if is_batch:
        shape.append(count)
    shape.append(extent)
    shape.append(wide)
    var words = String(_TOUCH_WORDS_WIDE) if r.wide else String(_TOUCH_WORDS)  # (lane w1478: which precision the guard judged to)
    ref c = r.guard
    var kept = c.reshape(c.output(r.n, FN_KEPT_NUMBER, shape), [count, extent, wide])
    var theta = c.line(args_at) if programs.k > 0 else -1
    var t_first = c.narrow(c.line(span_at), 0, 0, 1)
    var flags = List[Int]()
    for b in range(count):  # driver-loop: over the initial states (program building, once per binding)
        var start = c.fit(c.narrow(c.line(y0_at), 0, b * each, each), 0, programs.n) if is_batch else -1
        var log = HybridLog(c, c.reshape(c.narrow(kept, 0, b, 1), [extent, wide]), extent - 1, is_batch, start, t_first)
        flags.append(hybrid_touches(c, programs, asks, log, theta))
    r.refuse_if(c.join(flags, 0), words)


def hybrid_adjoint_rule(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, asks: _Asks, extent: Int) raises -> Bool:
    """integrate.solve_ivp's y, t_events[e], y_events[e] or y_resets[e] of a call with resets (module note). `extent`: the rows of the kept output a state,
    one more than the most events that happened. False: no rule for these arguments."""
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
    if not _named_only(call, allowed):
        return False
    var y0_at = call.array("y0")
    var args_at = call.array("args")
    var span_at = call.array("t_span")
    var eval_at = call.array("t_eval")
    var timed_at = call.array("event_times")
    if y0_at < 0 or span_at < 0 or call.in_shapes[span_at].count() != 2 or call.in_shapes[y0_at].ndim < 1 or call.in_shapes[y0_at].ndim > 2:
        return False
    var is_batch = call.in_shapes[y0_at].ndim == 2
    var count = call.in_shapes[y0_at].d[0] if is_batch else 1
    var n = call.in_shapes[y0_at].count() // max(count, 1)
    var k = call.in_shapes[args_at].count() if args_at >= 0 else 0
    var of_args = r.wants(args_at)
    var method = String("")
    var options = String("")
    if not _plain_options(doc, root, method, options, n, _carried(k, of_args)):
        return False
    var hits = extent - 1
    var lead = 1 if is_batch else 0  # (the states' axis)
    var points = 0
    if of_y:
        if eval_at < 0 or call.out_shape.ndim != 2 + lead or call.out_shape.d[lead] != n:
            return False
        points = call.out_shape.d[lead + 1]
    var many = 0 if of_y else call.out_shape.d[lead]  # the places of the event's own answers
    if hits + points < 1 or (not of_y and (hits < 1 or many < 1)):
        return False
    var of_span = r.wants(span_at)
    var of_eval = r.wants(eval_at)
    var of_timed = r.wants(timed_at)
    if not (r.wants(y0_at) or of_args or of_span or of_eval or of_timed):
        return True
    var steps = rule_truth(doc, root, String("reset_steps"))
    if call.wide:
        # lane w1478: A FLOAT64 SOLVE (module note IN FLOAT64): the backward integration between two places is the solve's own method in float64,
        # as `ivp_adjoint_rule` asks it
        options += ", \"dtype\": \"float64\""
    var programs = HybridPrograms(program, events, reset, n, k, of_args, method, options, steps)
    # FORWARD: the events, and with y the answer and its times; t_span, args, y0
    var wide = RESET_LOG_HEAD + 2 * n
    var log_shape = List[Int]()
    if is_batch:
        log_shape.append(count)
    log_shape.append(extent)
    log_shape.append(wide)
    var log_kept = r.keep_kept(log_shape)
    var answer_kept = r.keep_answer() if of_y else -1
    var times_kept = r.keep_input(eval_at) if of_y else -1
    var span_kept = r.keep_input(span_at)
    var args_kept = r.keep_input(args_at) if args_at >= 0 else -1
    var start_kept = r.keep_input(y0_at) if of_span or is_batch or steps else -1
    var g = r.gradient()
    r.failed = String(_STOPPED_WORDS)
    ref p = r.backward
    # (lane w1478: `widened` is the value itself in a float32 program; in a float64 one a time or an argument the caller gave as a float32 tensor is
    # given to the backward integration as the float64 of each number, exact: as `ivp_adjoint_rule`)
    var t_first = p.widened(p.narrow(p.line(span_kept), 0, 0, 1))
    var theta = p.widened(p.line(args_kept)) if k > 0 else -1
    var logs = p.reshape(log_kept, [count, extent, wide])
    var timed = call.in_shapes[timed_at].count() if of_timed else 0
    var each_g = p.reshape(g, [count, call.out_shape.count() // count])
    var each_y = p.reshape(answer_kept, [count, n * points]) if of_y else -1
    var starts = List[Int]()
    var args_bar = -1
    var span_bar = -1
    var eval_bar = -1
    var timed_bar = -1
    for b in range(count):  # driver-loop: over the initial states (program building, once per binding)
        var start = p.narrow(p.line(start_kept), 0, b * n, n) if start_kept >= 0 else -1
        var log = HybridLog(p, p.reshape(p.narrow(logs, 0, b, 1), [extent, wide]), hits, is_batch, start, t_first)
        var maps = hybrid_maps(p, programs, asks, log, theta) if hits > 0 else HybridMaps()
        var mine = p.narrow(each_g, 0, b, 1)
        var answered = HybridPoints()
        var shares = -1
        var by_moment = -1
        if of_y:
            answered.count = points
            answered.times = p.widened(p.reshape(p.narrow(p.line(times_kept), 0, 0, points), [points, 1]))
            answered.states = p.transpose(p.reshape(p.narrow(each_y, 0, b, 1), [n, points]))
            answered.seeds = p.transpose(p.reshape(mine, [n, points]))
            if is_batch:
                answered.settle(p, log)
        else:
            var given = p.matmul(hybrid_mine(p, log, e, many), p.reshape(mine, [many, 1 if which == times_of else n]))
            shares = hybrid_shares(p, programs, hits, maps, given if which == times_of else -1, given if which == states_of else -1,
                                   given if which == resets_of else -1, -1)
            if of_timed:
                by_moment = given if which == times_of else hybrid_event_moved(p, programs, asks, log, maps, theta, given, which == resets_of)
        var swept = hybrid_sweep(p, programs, log, maps, answered, shares, by_moment, theta, of_args, timed)
        hybrid_started(p, programs, asks, swept, t_first, start, theta)
        starts.append(swept.start)
        args_bar = hybrid_more(p, args_bar, swept.theta)
        timed_bar = hybrid_more(p, timed_bar, swept.timed)
        if of_span:
            span_bar = hybrid_more(p, span_bar, _start_pull(p, programs.plain, asks, p.reshape(swept.start, [n]), t_first, start, theta, n))
        if of_eval and of_y:
            # an answered state moves with its own time by f there
            var moved = List[Int]()
            for j in range(points):  # driver-loop: over the answered times (program building, once per binding)
                var t_here = p.reshape(p.narrow(answered.times, 0, j, 1), [1])
                var y_here = p.reshape(p.narrow(answered.states, 0, j, 1), [n])
                var rate = p.reshape(_value_at(p, programs.plain, asks, _point(p, t_here, y_here, theta), n), [n, 1])
                moved.append(p.reshape(p.matmul(p.narrow(answered.seeds, 0, j, 1), rate), [1]))
            eval_bar = hybrid_more(p, eval_bar, p.join(moved, 0))
    var y0_bar = p.reshape(p.join(starts, 0), call.in_shapes[y0_at].dims())
    if args_bar >= 0:
        args_bar = p.reshape(args_bar, call.in_shapes[args_at].dims())
    if span_bar >= 0:  # (no event and no answered state moves with tf)
        span_bar = p.reshape(p.join([span_bar, p.full([1], Float32(0))], 0), call.in_shapes[span_at].dims())
    if eval_bar >= 0:  # (0 for a time a terminal event left unanswered)
        eval_bar = p.reshape(p.fit(eval_bar, 0, call.in_shapes[eval_at].count()), call.in_shapes[eval_at].dims())
    if timed_bar >= 0:
        timed_bar = p.reshape(timed_bar, call.in_shapes[timed_at].dims())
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
    hybrid_guarded(r, programs, asks, extent, count, is_batch, y0_at, n, span_at, args_at)
    return True
