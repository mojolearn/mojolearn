# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONTINUOUS ADJOINT OF AN INITIAL-VALUE PROBLEM (lane w1100, audit w1100a, 2026-12-29;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d), task T5): the gradient of integrate.solve_ivp's `y` and of
integrate.odeint's `y` by ONE MECHANISM, whatever the method: a second integration, backward in time, of the augmented
system

    y' = f(t, y, theta)        a' = -(df/dy)^T a        q' = -(df/dtheta)^T a

with the SAME solver and tolerances the forward used. At an answered time t_i the gradient g_i of the loss in y(t_i)
is added to a (the jump of the adjoint); between two answered times the three are integrated together from the later
to the earlier; at t0, a is the gradient of y0 and q that of theta (args). Pontryagin's adjoint equations in the form of
Chen, Rubanova, Bettencourt and Duvenaud, "Neural ordinary differential equations" (NeurIPS 2018, section 2 and appendix
B), and Hairer, Norsett and Wanner, Solving Ordinary Differential Equations I, section I.14 (the derivative of a
solution in its initial values and parameters): the public mathematics, written here from the equations; no code of any
implementation was read.

THE AUGMENTED RIGHT-HAND SIDE IS A PROGRAM: the node's own saved program in its ADJOINT FORM (usermodel/lower.mojo
`_adjoint_record`: the list ["adjoint", path], or ["adjoint:y", path] for a program in odeint's order of inputs, whose
adjoint form takes the time first as the other does), the products with
the transposed Jacobians written by reverse-mode differentiation of the record. So the backward integration is a
function node like any other, on the node's own device, and an implicit method differentiates the augmented program
exactly for its own Newton iteration (lane w1265: of a program that calls functions of the library, whose augmented form has
no such derivative, by the pulls of f alone, which that iteration does with: optimize/asked_stepper.mojo).

WHICH METHODS, AND WHEN (optimize/rules_implicit_ivp.mojo `fn_implicit_solver_rule` decides):
  adjoint=None (the default)   'RK45', 'RK23', 'DOP853' and 'Radau': their DISCRETE adjoint, the exact derivative of the
                               steps the solve took (optimize/rules_solvers.mojo, rules_implicit_ivp.mojo).
                               'BDF' and 'LSODA': this continuous adjoint, the one they have.
  adjoint='continuous'         every method: this rule.
  adjoint='discrete'           the four methods that have one; 'BDF' and 'LSODA' are refused in words.
  integrate.odeint             this rule (its integrator is LSODA).
WHY BDF AND LSODA HAVE NO DISCRETE ADJOINT HERE. Their step reads a history (backward differences, or a Nordsieck
array) whose order changes from step to step by the solver's own choice. The adjoint of such a step is linear maps whose
SIZE AND FORM depend on that order, and a rule's program is bound once for a step count with every operation fixed: an
order that is data cannot choose among operations. The continuous adjoint reads no history.

WHAT THIS DERIVATIVE IS, AND ITS ACCURACY (stated in the functions' own documentation too). It is the derivative of the
EXACT solution of the differential equation, computed to the solver's tolerances: it agrees with the derivative of the
numbers the forward answered to the size of the error those tolerances allow (rtol, atol), not to rounding. The
discrete adjoint agrees to rounding (explicit methods) or to the Newton tolerance of the stages ('Radau'); that is why
it is the default where it exists. The backward integration re-reads the answered state at every answered time (it
restarts y there), so the error of integrating y backward does not build up over more than one interval.

THE MEMORY, in words: nothing of the forward's steps is kept. The rule keeps the answer itself (n values an answered
time) and its program holds ONE integration an answered time. A long integration asked at its end alone (t_eval=[tf])
is differentiated with 2 n + K float32 words of state, whatever the number of steps: the bounded form for a long
integration, where the discrete adjoints keep a row a step (optimize/rules_implicit_ivp.mojo THE MEMORY). There is no
checkpoint count: an interval between two answered times IS the unit that is recomputed, and the caller chooses it by
t_eval. (Lane w1224: that is this rule's row among the solvers' nodes, autograd/solver_node.mojo SOLVER_HOLDS_INTERVALS;
and where args' gradient is not asked q is not carried: the state is 2 n words, `_carried`.)

THE TIMES. t_eval given: the gradient of an answered time is g_i . f(t_i, y_i), the solution's own slope there; that
of t0 is -a(t0) . f(t0, y0) and that of tf is 0 (no answered state moves with it). t_eval None: the answered times are
the solver's own steps, held as the discrete rules hold them (every interior time moves with t0, the last one is tf):
tf gets g_last . f_last and t0 gets sum_{i < last} g_i . f_i - a(t0) . f(t0, y0). One question of the program a time,
asked only where t_span or t_eval requires a gradient. integrate.odeint: y0 and args; its times take no gradient here
(a backward that needs one is refused by name).

EVENTS (audit w1100b; `ivp_event_rule`), of every method, terminal or not. The time t of a hit solves g(t, y(t), theta) = 0, so by
the implicit function theorem, with g' = g_t + g_y . f the event's slope along the solution,
    dt = -(g_y . dy + g_theta . dtheta) / g',        d(y at t) = dy + f dt,
dy the change of the state at the hit's own time held fixed: a linear map of dy and dtheta, so each hit is an answered time
of the sweep above, seeded with what it gives the state, and theta gets the rest directly. No Newton step of the root
finder is differentiated: it ends on a root of the step's interpolant, exact to the integration's own tolerance. THE GUARD
refuses a hit where the event has no slope (g' is 0 to float32: the value touches 0). With events the states y at t_eval
have the rule above: no event moves them, and a terminal one only ends their list. The states at the solver's OWN steps
have none beside events (False), the last being the terminal event's: ask t_events, y_events or t_eval. Of events that
RESET THE STATE the adjoint crosses each of them: optimize/rules_hybrid_ivp.mojo (lane S5).

THE FORWARD'S SETTINGS (lane S5a). Tolerances given one a component hold for y's part of the augmented state, and their least for the rest (`_tolerance`).
lband, uband and min_step shape the forward's own Jacobian and steps and change nothing of the solution this is the derivative of: the backward integration
has neither, its own Jacobian being dense.

NOT SERVED (False: the function's standard refusal): odeint's tolerances given as arrays, its band, tcrit and order limits; odeint's batch of states. (States as the rows of
solve_ivp's y0, with t_eval: this rule once a state, optimize/rules_solvers.mojo A BATCH OF PROBLEMS, lane w1301c.)
A BACKWARD INTEGRATION THAT FAILS (an equation that is unstable backward in time: the adjoint of a strongly damped
system grows) ends before its interval's end and answers no state there. The backward then stops: the error names the
function and says that it was the adjoint's backward integration (`_STOPPED_WORDS`, by `RuleBuild.failed`), no gradient
of this node is written, and the gradients of the graph's leaves, which other branches may have reached before it, are
forgotten and never left half summed (autograd/ops_api.mojo `_cbw_apply`). The forward's own failure is refused before
(`fn_solver_unmet`: success is False, and for odeint its own notice that it stopped).

WHO INTEGRATES ODEINT'S ADJOINT (audit w1100b). integrate.solve_ivp with method 'LSODA', the integrator odeint is, with
odeint's tolerances. Not odeint itself: where its integration stops short of a time, odeint answers in that time's row
the state where it stopped, as SciPy's does, and an adjoint read there would be a wrong gradient that nothing marks;
solve_ivp answers no state for a time it did not reach.

IN FLOAT64 (lane w1456, 2027-01-03; ~/mojolearn-evidence/w1456/design.md). A solve with dtype='float64' whose arrays are
float64 tensors of the session answers a float64 tensor, and `ivp_adjoint_rule` serves it with THE SAME TEXT: the rule's
program is written in float64 by the kit (autograd/function_rule_kit.mojo `RuleProgram.wide`: each `p.narrow`, `p.join`,
`p.add` is the wide operation's), the backward integration is integrate.solve_ivp with dtype='float64' over the program's
adjoint form (whose numbers are the program's own float64 ones: usermodel/lower.mojo `_adjoint_record`), its arrays lent
as the float64 arrays they are, and the gradients of y0, args, t_span and t_eval are float64 numbers (rounded once where
the caller gave a float32 tensor; lane w1457: the times' gradients read the program's value at a time from
sensitivity.evaluate, which runs a saved program in float64: `_value_at`). So the derivative holds the digits the tolerances ask for: with rtol = 1e-13 it agrees with the exact
one to about 1e-12, where the float32 rule stops at 1e-6. The linear solves of an implicit method's backward integration
are that integration's own, over the float64 word (optimize/ivp_body.mojo, pkpd/ode_bodies.mojo `OdeState[W]`): the rule
writes none. Resets and scheduled times of a float64 solve: optimize/rules_hybrid_ivp.mojo IN FLOAT64 (lane w1478); the discrete adjoints: optimize/rules_solvers.mojo
`_solve_ivp` (lane w1457) and optimize/rules_implicit_ivp.mojo IN FLOAT64 (lane w1463). NOT SERVED IN FLOAT64 YET, each refused in words
(optimize/rules_implicit_ivp.mojo `_float64_rule`): the form of one large state, whose backward function (integrate.solve_ivp_vjp) is
float32's. States as the rows of y0 are served by this adjoint once a state, as in float32 (lane w1478).

CARE: bound once per node, output and set of shapes; nothing here runs per call or per element. A call that asks no
gradient never enters this module and keeps nothing. State: none. UNSAFE MEMORY OPERATIONS: none."""
from core.native_json_value import JsonDoc, JSON_NULL, JSON_NUMBER, JSON_STRING, json_kind, json_member, json_string
from core.verify_c import verify_c_function_describe, verify_c_function_find
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_LE
from autograd.solver_node import SOLVER_ASKED_ONLY
from optimize.rule_arguments import rule_numbers, rule_option as _option
from optimize.rules_solvers import (
    _Asks, _answers, _ask_jacobian, _jacobian_at, _made, _program_of, _absent, _truth, _named_only, _output_named, DEGENERATE,
)

#: what a backward that fails says (`RuleBuild.failed`), before the function's own error
comptime _STOPPED_WORDS = "its derivative is the continuous adjoint, the adjoint equations integrated backward in time between the answered times, and that backward integration did not reach the start of an interval (the adjoint of a strongly damped system grows backward, and the state is unstable there): use a method with a discrete adjoint ('RK45', 'RK23', 'DOP853' or 'Radau' with adjoint=None), or answer more times (t_eval), so that the state is taken up again more often"
comptime _TOUCH_WORDS = "the event's value has no slope along the solution at one of its times (it touches 0 and does not cross it, to float32's precision), and the time of such an event has no derivative"
comptime _TOUCH_WORDS_WIDE = "the event's value has no slope along the solution at one of its times (it touches 0 and does not cross it, to float64's precision), and the time of such an event has no derivative"
#: lane w1457: DEGENERATE (optimize/rules_solvers.mojo: the square root of float32's spacing) for a float64 program: 2^-26
comptime DEGENERATE_WIDE = 1.4901161193847656e-08
#: odeint's own defaults (optimize/ivp_fn_entry.mojo `odeint_run`), which are not solve_ivp's
comptime _ODEINT_RTOL = ", \"rtol\": 1.1920928955078125e-05"
comptime _ODEINT_ATOL = ", \"atol\": 1.49012e-08"


def _carried(k: Int, of_args: Bool) -> Int:
    """How many words of args' part q the backward integration carries (lane w1224; autograd/solver_node.mojo THE GRADIENT
    ASKED): args' `k` where their gradient is asked, else none: the augmented state is then [y | a], 2 n words, and its
    right-hand side the program's 'costate' form (usermodel/lower.mojo). BITS CHANGE for the gradient in y0 of such a
    call: the backward integration's error norm no longer sees q, so its steps are others (both are the derivative to the
    solver's tolerances). -D MOJOLEARN_GRAPH_SOLVER_ASKED_OFF=1 carries q whenever the call has args, as before."""
    if SOLVER_ASKED_ONLY and not of_args:
        return 0
    return k


def _augmented_form(k: Int, carried: Int, time_first: Bool) -> String:
    """The derived form of the program the backward integration runs: with args' part ('adjoint'), or without it where
    the call has args and their gradient is not carried ('costate'); ':y' for a program in odeint's order of inputs."""
    if k > 0 and carried == 0:
        return String("costate") if time_first else String("costate:y")
    return String("adjoint") if time_first else String("adjoint:y")


def _one_interval(mut p: RuleProgram, members: String, t_here: Int, t_before: Int, y_here: Int, a: Int, q: Int,
                  theta: Int, y_at: Int, big: Int) raises -> Int:
    """The augmented state [y | a | q] at `t_before`, (big,), integrated from (y_here, a, q) at `t_here` by
    integrate.solve_ivp with the arguments `members`; `q` and `theta` -1: the program has no args. `y_at`: which output
    of solve_ivp is y. An integration that stops short answers y without a column, whose reshape raises."""
    var pieces: List[Int] = [y_here, a]
    if q >= 0:
        pieces.append(q)
    var z = p.join(pieces, 0)
    var span = p.join([t_here, t_before], 0)
    var given: List[Int] = [span, z, t_before]
    if theta >= 0:
        given.append(theta)
    var called = p.call(String("integrate.solve_ivp"), given, members, [1])
    var solved = p.output(called, y_at, [big, 1])
    return p.reshape(solved, [big])


def _back_over(mut p: RuleProgram, members: String, plain: String, asks: _Asks, states: Int, seeds: Int, times: Int,
               t_first: Int, theta: Int, n: Int, k: Int, points: Int, dense: Bool, y_at: Int, mut q: Int,
               mut slopes: List[Int]) raises -> Int:
    """THE BACKWARD SWEEP over `points` answered times, ascending along the integration: `states` and `seeds` (points, n),
    a row a time, `times` (points,). Answers a at t0, (n,), and `q` its part for theta, (k,) (-1 without args). `dense`:
    the first time is not t0 itself, which is then one interval more. `plain` not empty: the program, asked its value at
    each time, and `slopes` gets seed . f there, the last time first."""
    var big = 2 * n + k
    var sloped = plain.byte_length() > 0
    var a = p.full([n], Float32(0))
    if k > 0:
        q = p.full([k], Float32(0))
    var i = points - 1
    while i >= 0:  # driver-loop: over the answered times, the last first (program building, once per binding)
        var seed_row = p.narrow(seeds, 0, i, 1)
        var seed = p.reshape(seed_row, [n])
        a = p.add(a, seed)
        var state_row = p.narrow(states, 0, i, 1)
        var y_here = p.reshape(state_row, [n])
        var t_here = p.narrow(times, 0, i, 1)
        if sloped:
            var joined = _point(p, t_here, y_here, theta)
            var value = _value_at(p, plain, asks, joined, n)
            var weighed = p.mul(seed, value)
            var slope = p.sum(weighed, [0])
            slopes.append(slope)
        if i == 0 and not dense:
            break  # (t_eval None: the first answered time is t0 itself)
        var t_before = t_first
        if i > 0:
            t_before = p.narrow(times, 0, i - 1, 1)
        var flat = _one_interval(p, members, t_here, t_before, y_here, a, q, theta, y_at, big)
        a = p.narrow(flat, 0, n, n)
        if k > 0:
            q = p.narrow(flat, 0, 2 * n, k)
        i -= 1
    return a


def _point(mut p: RuleProgram, t: Int, y: Int, theta: Int) raises -> Int:
    """The variables of the right-hand side, or of the events, as one vector: the time, the state and theta (-1: none)."""
    var parts: List[Int] = [t, y]
    if theta >= 0:
        parts.append(theta)
    return p.join(parts, 0)


def _value_at(mut p: RuleProgram, plain: String, asks: _Asks, joined: Int, n: Int) raises -> Int:
    """f at the point `joined` (`_point`'s vector), (n,): the value of the right-hand side's program there. A float32
    program asks it by the first question (optimize.least_squares, `_ask_jacobian`), as it did. A FLOAT64 program (lane
    w1457, lane w1456's task F1: the gradients of t_span and t_eval of a float64 solve) asks sensitivity.evaluate, which
    runs a saved program in float64 at the rows it is given and answers float64 numbers: the point as its one row. (A
    right-hand side that calls functions of the library never reaches here in float64: the solve itself refuses it in
    words, optimize/ivp_fn_entry.mojo "a program of this call calls functions of the library, which is run in float32".) One node a
    time, program building, once per binding: as the question was."""
    if p.wide:
        var count = p.dim(joined, 0)
        var numbers = p.widened(joined)
        var row = p.reshape(numbers, [1, count])
        var members = String("\"func\": ") + plain + ", " + rule_mark(String("X"), 0)
        var given: List[Int] = [row]
        var answered: List[Int] = [1]  # (evaluate answers (N,) for a program of one value, (N, M) for one of M)
        if n > 1:
            answered.append(n)
        var rates = p.call(String("sensitivity.evaluate"), given, members, answered)
        return p.reshape(rates, [n])
    var asked = _ask_jacobian(p, plain, joined, -1)
    return p.output(asked, asks.fun, [n])


def _start_pull(mut p: RuleProgram, plain: String, asks: _Asks, a: Int, t_first: Int, start: Int, theta: Int,
                n: Int) raises -> Int:
    """-a(t0) . f(t0, y0), (1,): the gradient of t0 where every answered time stays where it is."""
    var joined = _point(p, t_first, start, theta)
    var value = _value_at(p, plain, asks, joined, n)
    var weighed = p.mul(a, value)
    var pressed = p.sum(weighed, [0])
    return p.scale(pressed, Float32(-1))


def _backward_members(augmented: String, method: String, options: String, k: Int) raises -> String:
    """The arguments of the backward integration but its tensors' values: the UserObjective over the program's adjoint
    form (`augmented`), solve_ivp's `method` and the forward's `options`."""
    var members = String("\"fun\": ") + augmented + ", " + rule_mark(String("t_span"), 0) + ", "
    members += rule_mark(String("y0"), 1) + ", " + rule_mark(String("t_eval"), 2)
    if k > 0:
        members += ", " + rule_mark(String("args"), 3)
    return members + ", \"method\": \"" + method + "\"" + options


def _event_sizes(mut p: RuleProgram, events: String, plain: String, asks: _Asks, t_here: Int, y_here: Int, theta: Int,
                 n: Int, k: Int, ne: Int, e: Int, mut row: Int, mut slope: Int, mut size: Int) raises -> Int:
    """One hit of event `e` at (t, y): into `row` the event's derivatives (1, 1 + n + k) in the time, the state and
    theta, into `slope` f there, (n, 1); answers g' = g_t + g_y . f, (1, 1), and `size` the sum of its terms' absolute
    values. One body for the backward and for the guard."""
    var joined = _point(p, t_here, y_here, theta)
    var jac = -1
    if p.wide:
        # lane w1457 (lane w1456's task F2): the events' Jacobian in float64 (`_jacobian_at`: sensitivity.evaluate)
        _ = _jacobian_at(p, events, joined, asks, ne, jac)
    else:
        var asked = _ask_jacobian(p, events, joined, -1)
        jac = p.output(asked, asks.jac, [ne, 1 + n + k])
    row = p.narrow(jac, 0, e, 1)
    var value = _value_at(p, plain, asks, joined, n)
    slope = p.reshape(value, [n, 1])
    var by_t = p.narrow(row, 1, 0, 1)
    var by_y = p.narrow(row, 1, 1, n)
    var along = p.matmul(by_y, slope)
    var by_t_size = p.abs(by_t)
    var by_y_size = p.abs(by_y)
    var slope_size = p.abs(slope)
    var along_size = p.matmul(by_y_size, slope_size)
    size = p.add(by_t_size, along_size)
    return p.add(by_t, along)


def _hit_seed(mut p: RuleProgram, row: Int, slope: Int, speed: Int, n: Int, by_time: Int, by_state: Int, mut share: Int) raises -> Int:
    """What one hit gives the state at its own time held fixed, (1, n), from the gradients of its time `by_time` (1, 1) and of its state `by_state` (1, n),
    -1 for none of one of them (module note EVENTS). The event's time moves by -(g_y dy + g_theta dtheta) / g' and its state by dy + f dt, so with
    `share` = (T + Y . f) / g', (1, 1), the state gets Y - share g_y; theta gets -share g_theta, which the caller takes. `row`, `slope` and `speed` are
    `_event_sizes`' (one body: this family's event rule and integrate.forward_sensitivity's, lane w1396)."""
    var pressed = by_time
    if by_state >= 0:
        var along = p.matmul(by_state, slope)
        pressed = along if by_time < 0 else p.add(by_time, along)
    share = p.div(pressed, speed)
    var by_y = p.narrow(row, 1, 1, n)
    var through = p.mul(by_y, share)
    return p.scale(through, Float32(-1)) if by_state < 0 else p.sub(by_state, through)


def _hits_touch(mut c: RuleProgram, events: String, plain: String, asks: _Asks, times: Int, states: Int, theta: Int, n: Int, k: Int, ne: Int, e: Int,
                hits: Int) raises -> Int:
    """The guard's value, (hits,): 1.0 at a hit where the event has no slope along the solution (it touches 0 and turns back). `times` (hits,), `states`
    (hits, n)."""
    var flags = List[Int]()
    for j in range(hits):  # driver-loop: over the event's hits (program building, once per binding)
        var t_here = c.narrow(times, 0, j, 1)
        var state_row = c.narrow(states, 0, j, 1)
        var y_here = c.reshape(state_row, [n])
        var row = -1
        var slope = -1
        var size = -1
        var speed = _event_sizes(c, events, plain, asks, t_here, y_here, theta, n, k, ne, e, row, slope, size)
        # (lane w1457: in a float64 program the square root of float64's spacing, 2^-26, where float32's stands)
        var least = c.scale_exact(size, DEGENERATE, DEGENERATE_WIDE)
        var length = c.abs(speed)
        flags.append(c.reshape(c.compare(RULE_LE, length, least), [1]))
    return c.join(flags, 0)


def ivp_event_rule(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, asks: _Asks) raises -> Bool:
    """The times of an event, t_events[e] (m,), or the states there, y_events[e] (m, n) (module note EVENTS): the
    gradients of y0, args and t_span. False: no rule for these arguments."""
    var solver = verify_c_function_find(call.name)
    var devices = 0
    var n_out = verify_c_function_describe(solver, devices)
    var y_at = _output_named(solver, String("y"))
    var times_of = _output_named(solver, String("t_events"))
    var states_of = _output_named(solver, String("y_events"))
    if n_out < 1 or y_at < 0 or times_of < 0 or states_of < 0 or call.output < n_out:
        return False
    # (autograd/function_node.mojo `fn_outputs` THE NUMBERS: part e of output o is o + n_out (e + 1))
    var which = call.output % n_out
    var e = call.output // n_out - 1
    var of_times = which == times_of
    if not of_times and which != states_of:
        return False
    var program = _program_of(doc, root, "fun")
    var events_program = _program_of(doc, root, "events")
    var allowed: List[String] = [String("t_span"), String("y0"), String("args"), String("t_eval"), String("terminal"),
                                 String("direction"), String("jac_sparsity")]
    if program.byte_length() == 0 or events_program.byte_length() == 0 or not _named_only(call, allowed):
        return False
    var y0_at = call.array("y0")
    var args_at = call.array("args")
    var span_at = call.array("t_span")
    var eval_at = call.array("t_eval")
    if y0_at < 0 or span_at < 0 or call.in_shapes[y0_at].ndim != 1 or call.in_shapes[span_at].count() != 2:
        return False
    var n = call.in_shapes[y0_at].d[0]
    var k = call.in_shapes[args_at].count() if args_at >= 0 else 0
    var method = String("")
    var options = String("")
    if not _plain_options(doc, root, method, options, n, _carried(k, r.wants(args_at))):
        return False
    if call.wide:
        # lane w1457: A FLOAT64 SOLVE's event (module note IN FLOAT64): the backward integration in float64, as
        # `ivp_adjoint_rule`; the rule's text below is the kit's in float64
        options += ", \"dtype\": \"float64\""
    var ne = _answers(events_program)
    var hits = call.out_shape.d[0]
    if e < 0 or e >= ne or hits < 1 or call.out_shape.count() != (hits if of_times else hits * n):
        return False
    var of_args = r.wants(args_at)
    var of_span = r.wants(span_at)
    if not (r.wants(y0_at) or of_args or of_span or r.wants(eval_at)):
        return True
    # FORWARD: the event's times and its states (one of them is the answer), t_span, args and y0; nothing else
    var part = n_out * (e + 1)
    var times_kept = r.keep_answer() if of_times else r.keep_output(times_of + part, [hits])
    var states_kept = r.keep_output(states_of + part, [hits, n]) if of_times else r.keep_answer()
    var span_kept = r.keep_input(span_at)
    var args_kept = -1
    if args_at >= 0:
        args_kept = r.keep_input(args_at)
    var start_kept = -1
    if of_span:
        start_kept = r.keep_input(y0_at)
    var g = r.gradient()
    var plain = _made(String(""), program)
    var asking = _made(String(""), events_program)
    var carried = _carried(k, of_args)
    var members = _backward_members(_made(_augmented_form(k, carried, True), program), method, options, k)
    r.failed = String(_STOPPED_WORDS)
    var y0_bar = -1
    var args_bar = -1
    var span_bar = -1
    ref p = r.backward
    var ends = p.line(span_kept)
    var t_first = p.narrow(ends, 0, 0, 1)
    t_first = p.widened(t_first)  # (itself in a float32 program; lane w1457: as `ivp_adjoint_rule`)
    var theta = -1
    if k > 0:
        theta = p.line(args_kept)
        theta = p.widened(theta)
    # each hit's seed (`_hit_seed`), and what theta gets beside the sweep: -s g_theta
    var rows = List[Int]()
    var direct = -1
    for j in range(hits):  # driver-loop: over the event's hits (program building, once per binding)
        var t_here = p.narrow(times_kept, 0, j, 1)
        var state_row = p.narrow(states_kept, 0, j, 1)
        var y_here = p.reshape(state_row, [n])
        var row = -1
        var slope = -1
        var size = -1
        var speed = _event_sizes(p, asking, plain, asks, t_here, y_here, theta, n, k, ne, e, row, slope, size)
        var given = p.narrow(g, 0, j, 1)
        var share = -1
        var by_time = p.reshape(given, [1, 1]) if of_times else -1
        rows.append(_hit_seed(p, row, slope, speed, n, by_time, -1 if of_times else given, share))
        if of_args and k > 0:
            var by_theta = p.narrow(row, 1, 1 + n, k)
            var term = p.mul(by_theta, share)
            direct = term if direct < 0 else p.add(direct, term)
    var seeds = p.join(rows, 0)
    var q = -1
    var slopes = List[Int]()
    var a = _back_over(p, members, String(""), asks, states_kept, seeds, times_kept, t_first, theta, n, carried, hits, True,
                       y_at, q, slopes)
    y0_bar = p.reshape(a, call.in_shapes[y0_at].dims())
    if of_args and k > 0:
        var direct_line = p.reshape(direct, [k])
        var total = p.sub(q, direct_line)
        args_bar = p.reshape(total, call.in_shapes[args_at].dims())
    if of_span:
        var start = p.line(start_kept)
        var first_bar = _start_pull(p, plain, asks, a, t_first, start, theta, n)
        var last_bar = p.full([1], Float32(0))  # (a hit inside the integration does not move with its end)
        var both = p.join([first_bar, last_bar], 0)
        span_bar = p.reshape(both, call.in_shapes[span_at].dims())
    r.give(y0_at, y0_bar)
    if args_bar >= 0:
        r.give(args_at, args_bar)
    if span_bar >= 0:
        r.give(span_at, span_bar)
    r.give_zero(eval_at)  # (where the states are asked moves no event)
    # the guard: an event whose value has no slope along the solution where it is 0 (it touches 0 and turns back)
    var guard_times = r.n if of_times else r.guard.output(r.n, times_of + part, [hits])
    var guard_states = r.guard.output(r.n, states_of + part, [hits, n]) if of_times else r.n
    ref c = r.guard
    var guard_theta = -1
    if k > 0:
        guard_theta = c.line(args_at)
    var flag = _hits_touch(c, asking, plain, asks, guard_times, guard_states, guard_theta, n, k, ne, e, hits)
    r.refuse_if(flag, String(_TOUCH_WORDS_WIDE) if call.wide else String(_TOUCH_WORDS))
    return True


def _tolerance(doc: JsonDoc, root: Int, name: String, n: Int, carried: Int, single: Bool, mut options: String) raises -> Bool:
    """rtol or atol for the augmented state [y | a | q], n, n and `carried` numbers: a number as it was given; of one a component of y, y's own, and for
    a and q, whose components have other units, the least of them, so the gradient is held no looser than any component asked (`single`: the method
    takes one rtol alone). False: another form, or (n -1) numbers a component where the caller's state is not y."""
    if _option(doc, root, name, options):
        return True
    var numbers = List[Float64]()
    if n < 1 or not rule_numbers(doc, root, name, numbers) or len(numbers) != n:
        return False
    var least = numbers[0]
    for i in range(1, n):  # small-loop(the components, once per binding)
        least = min(least, numbers[i])
    if single:
        options += ", \"" + name + "\": " + String(least)
        return True
    options += ", \"" + name + "\": {\"@array\": ["
    for i in range(n + n + carried):  # small-loop(the augmented state's numbers, once per binding)
        options += (", " if i > 0 else "") + String(numbers[i] if i < n else least)
    options += "]}"
    return True


def _plain_options(doc: JsonDoc, root: Int, mut method: String, mut options: String, n: Int = -1, carried: Int = 0) raises -> Bool:
    """The forward's method and what of its options the backward integration takes on; False where it was given one that
    the augmented system cannot have (module note NOT SERVED). `n`, `carried`: `_tolerance`'s."""
    method = String("RK45")
    var named = json_member(doc, root, "method")
    if named >= 0:
        if json_kind(doc, named) != JSON_STRING:
            return False
        method = json_string(doc, named)
    return (_tolerance(doc, root, "rtol", n, carried, method == "Radau" or method == "BDF", options)
            and _tolerance(doc, root, "atol", n, carried, False, options) and _option(doc, root, "max_step", options))


def ivp_adjoint_rule(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, asks: _Asks) raises -> Bool:
    """integrate.solve_ivp's `y` by the continuous adjoint (module note): the gradients of y0, args, t_span and t_eval.
    False: no rule for these arguments."""
    var solver = verify_c_function_find(call.name)
    var times_at = _output_named(solver, String("t"))
    var y_at = _output_named(solver, String("y"))
    if call.out_shape.ndim != 2 or times_at < 0 or y_at < 0 or y_at != call.output:
        return False
    var program = _program_of(doc, root, "fun")
    var allowed: List[String] = [String("t_span"), String("y0"), String("args"), String("t_eval"), String("terminal"),
                                 String("direction"), String("jac_sparsity")]
    if program.byte_length() == 0 or not _named_only(call, allowed):
        return False
    if not _absent(doc, root, "events") and call.array("t_eval") < 0:
        return False  # (the solver's own steps with events: the last may end at one, whose time moves; module note EVENTS)
    var n = call.out_shape.d[0]
    var points = call.out_shape.d[1]
    var y0_at = call.array("y0")
    var args_at = call.array("args")
    var method = String("")
    var options = String("")
    if not _plain_options(doc, root, method, options, n, _carried(call.in_shapes[args_at].count() if args_at >= 0 else 0, r.wants(args_at))):
        return False
    var span_at = call.array("t_span")
    var eval_at = call.array("t_eval")
    if y0_at < 0 or span_at < 0 or call.in_shapes[y0_at].ndim != 1 or call.in_shapes[y0_at].d[0] != n:
        return False
    if call.in_shapes[span_at].count() != 2 or points < 1:
        return False
    var asked_times = call.in_shapes[eval_at].count() if eval_at >= 0 else points
    if asked_times != points and (asked_times < points or _absent(doc, root, "events")):
        return False  # (fewer states than times: a terminal event ended the integration before the others)
    var of_args = r.wants(args_at)
    var of_span = r.wants(span_at)
    var of_eval = r.wants(eval_at)
    if not (r.wants(y0_at) or of_args or of_span or of_eval):
        return True
    var dense = eval_at >= 0
    var k = call.in_shapes[args_at].count() if args_at >= 0 else 0
    # FORWARD: the answer, the answered times, t_span, args and (for the slope at t0 under t_eval) y0; nothing else
    var states_kept = r.keep_answer()
    var times_kept = -1
    if dense:
        times_kept = r.keep_input(eval_at)
    else:
        times_kept = r.keep_output(times_at, [points])
    var span_kept = r.keep_input(span_at)
    var args_kept = -1
    if args_at >= 0:
        args_kept = r.keep_input(args_at)
    var start_kept = -1
    if dense and of_span:
        start_kept = r.keep_input(y0_at)
    var g = r.gradient()
    var sloped = of_eval or of_span
    if call.wide:
        # lane w1456: A FLOAT64 SOLVE (module note IN FLOAT64): the backward integration is the forward's own function in
        # float64. (lane w1457: its times' gradients are served too: the program's value is asked in float64, `_value_at`)
        options += ", \"dtype\": \"float64\""
    var plain = _made(String(""), program)
    var carried = _carried(k, of_args)
    var members = _backward_members(_made(_augmented_form(k, carried, True), program), method, options, k)
    r.failed = String(_STOPPED_WORDS)
    # (every value below is made through `p`; the gradients are handed to `r` after its last use)
    var y0_bar = -1
    var args_bar = -1
    var span_bar = -1
    var eval_bar = -1
    ref p = r.backward
    var states = p.transpose(states_kept)   # a row an answered time, (points, n)
    var seeds = p.transpose(g)
    var asked_line = p.line(times_kept)
    # (lane w1456: `widened` is the value itself in a float32 program; in a float64 one a time or an argument the caller
    # gave as a float32 tensor is given to the backward integration as the float64 of each number, exact)
    var times = p.narrow(asked_line, 0, 0, points)
    times = p.widened(times)
    var ends = p.line(span_kept)
    var t_first = p.narrow(ends, 0, 0, 1)
    t_first = p.widened(t_first)
    var theta = -1
    if k > 0:
        theta = p.line(args_kept)
        theta = p.widened(theta)
    var q = -1
    var slopes = List[Int]()   # g_i . f(t_i, y_i), (1,), the last answered time first
    var a = _back_over(p, members, plain if sloped else String(""), asks, states, seeds, times, t_first, theta, n, carried,
                       points, dense, y_at, q, slopes)
    y0_bar = p.reshape(a, call.in_shapes[y0_at].dims())
    if of_args and k > 0:
        args_bar = p.reshape(q, call.in_shapes[args_at].dims())
    if of_eval:
        # `slopes` holds the last time first
        var ordered = List[Int]()
        var e = points - 1
        while e >= 0:  # small-loop(the answered times, once per binding)
            ordered.append(slopes[e])
            e -= 1
        var reached = p.join(ordered, 0)
        var line = p.fit(reached, 0, asked_times)  # (0 for a time a terminal event left unanswered)
        eval_bar = p.reshape(line, call.in_shapes[eval_at].dims())
    if of_span:
        var first_bar = -1
        var last_bar = -1
        if dense:
            # -a(t0) . f(t0, y0); no answered state moves with tf
            var start = p.line(start_kept)
            first_bar = _start_pull(p, plain, asks, a, t_first, start, theta, n)
            last_bar = p.full([1], Float32(0))
        else:
            # the interior times move with t0 and the last one is tf (module note THE TIMES). slopes[0] is the last
            # time's; the first time's state is y0, so its value of the program is f(t0, y0): a . f there is the sum of
            # a's words times that value, which the question at the first time already answered
            last_bar = slopes[0]
            var moved = -1
            for e in range(1, points):  # small-loop(the answered times before the last, once per binding)
                moved = slopes[e] if moved < 0 else p.add(moved, slopes[e])
            var state_row = p.narrow(states, 0, 0, 1)
            var y_first = p.reshape(state_row, [n])
            first_bar = _start_pull(p, plain, asks, a, t_first, y_first, theta, n)
            if moved >= 0:
                first_bar = p.add(first_bar, moved)
        var both = p.join([first_bar, last_bar], 0)
        span_bar = p.reshape(both, call.in_shapes[span_at].dims())
    r.give(y0_at, y0_bar)
    if args_bar >= 0:
        r.give(args_at, args_bar)
    if eval_bar >= 0:
        r.give(eval_at, eval_bar)
    if span_bar >= 0:
        r.give(span_at, span_bar)
    return True


def odeint_adjoint_rule(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    """integrate.odeint's `y`, (len(t), n), by the continuous adjoint (module note): the gradients of y0 and args, each
    interval between two of the times integrated backward by LSODA, odeint's own integrator, under odeint's tolerances
    (module note WHO INTEGRATES ODEINT'S ADJOINT). False: no rule for these arguments."""
    var solver = verify_c_function_find(String("integrate.solve_ivp"))
    var y_at = _output_named(solver, String("y"))
    if call.output != 0 or call.out_shape.ndim != 2 or y_at < 0:
        return False
    var program = _program_of(doc, root, "func")
    var allowed: List[String] = [String("y0"), String("t"), String("args")]
    if program.byte_length() == 0 or not _named_only(call, allowed):
        return False
    if not (_absent(doc, root, "ml") and _absent(doc, root, "mu") and _absent(doc, root, "tcrit")
            and _absent(doc, root, "hmin") and _absent(doc, root, "mxordn") and _absent(doc, root, "mxords")
            and _absent(doc, root, "full_output")):
        return False
    var options = String("")
    if not (_option(doc, root, "rtol", options) and _option(doc, root, "atol", options)):
        return False
    if _absent(doc, root, "rtol"):
        options += _ODEINT_RTOL
    if _absent(doc, root, "atol"):
        options += _ODEINT_ATOL
    if _truth(doc, root, "hmax"):  # (0 is odeint's "no limit", which solve_ivp's max_step says by its absence)
        var longest = json_member(doc, root, "hmax")
        if json_kind(doc, longest) != JSON_NUMBER:
            return False
        options += ", \"max_step\": " + doc.text[longest]
    var time_first = _truth(doc, root, "tfirst")
    var points = call.out_shape.d[0]
    var n = call.out_shape.d[1]
    var y0_at = call.array("y0")
    var args_at = call.array("args")
    var t_at = call.array("t")
    if y0_at < 0 or t_at < 0 or call.in_shapes[y0_at].ndim != 1 or call.in_shapes[y0_at].d[0] != n:
        return False
    if call.in_shapes[t_at].count() != points or points < 1:
        return False
    var of_args = r.wants(args_at)
    if not (r.wants(y0_at) or of_args):
        return True
    var k = call.in_shapes[args_at].count() if args_at >= 0 else 0
    var states_kept = r.keep_answer()
    var times_kept = r.keep_input(t_at)
    var args_kept = -1
    if args_at >= 0:
        args_kept = r.keep_input(args_at)
    var g = r.gradient()
    var carried = _carried(k, of_args)
    var augmented = _made(_augmented_form(k, carried, time_first), program)
    var members = _backward_members(augmented, String("LSODA"), options, k)
    r.failed = String(_STOPPED_WORDS)
    var y0_bar = -1
    var args_bar = -1
    ref p = r.backward
    var times = p.line(times_kept)
    var theta = -1
    if k > 0:
        theta = p.line(args_kept)
    var t_first = p.narrow(times, 0, 0, 1)  # (the first time is that of y0)
    var q = -1
    var slopes = List[Int]()
    var a = _back_over(p, members, String(""), _Asks(), states_kept, g, times, t_first, theta, n, carried, points, False,
                       y_at, q, slopes)
    y0_bar = p.reshape(a, call.in_shapes[y0_at].dims())
    if of_args and k > 0:
        args_bar = p.reshape(q, call.in_shapes[args_at].dims())
    r.give(y0_at, y0_bar)
    if args_bar >= 0:
        r.give(args_at, args_bar)
    return True
