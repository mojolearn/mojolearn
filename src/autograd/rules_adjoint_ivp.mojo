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
exactly for its own Newton iteration.

WHICH METHODS, AND WHEN (autograd/rules_implicit_ivp.mojo `fn_implicit_solver_rule` decides):
  adjoint=None (the default)   'RK45', 'RK23', 'DOP853' and 'Radau': their DISCRETE adjoint, the exact derivative of the
                               steps the solve took (autograd/function_rules_solvers.mojo, rules_implicit_ivp.mojo).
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
integration, where the discrete adjoints keep a row a step (autograd/rules_implicit_ivp.mojo THE MEMORY). There is no
checkpoint count: an interval between two answered times IS the unit that is recomputed, and the caller chooses it by
t_eval.

THE TIMES. t_eval given: the gradient of an answered time is g_i . f(t_i, y_i), the solution's own slope there; that
of t0 is -a(t0) . f(t0, y0) and that of tf is 0 (no answered state moves with it). t_eval None: the answered times are
the solver's own steps, held as the discrete rules hold them (every interior time moves with t0, the last one is tf):
tf gets g_last . f_last and t0 gets sum_{i < last} g_i . f_i - a(t0) . f(t0, y0). One question of the program a time,
asked only where t_span or t_eval requires a gradient. integrate.odeint: y0 and args; its times take no gradient here
(a backward that needs one is refused by name).

NOT SERVED (False: the function's standard refusal): events (the jump of the adjoint at an event's time,
a+ = a- + (f- - f+)(dg/dy)^T a+ / (dg/dt + dg/dy f-) for a state reset, is not written: the event's time is found by a
root finder on the interpolant and its outputs are lists an event); tolerances given as arrays (the augmented state has
other components); lband, uband, min_step and odeint's band, tcrit and order limits (they shape the forward's own
Jacobian and steps, which the augmented system does not share); a batch of states.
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

CARE: bound once per node, output and set of shapes; nothing here runs per call or per element. A call that asks no
gradient never enters this module and keeps nothing. State: none. UNSAFE MEMORY OPERATIONS: none."""
from core.native_json_value import JsonDoc, JSON_NULL, JSON_NUMBER, JSON_STRING, json_kind, json_member, json_string
from core.verify_c import verify_c_function_find
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, rule_mark
from autograd.function_rules_solvers import (
    _Asks, _ask_jacobian, _made, _program_of, _absent, _truth, _named_only, _output_named,
)

#: what a backward that fails says (`RuleBuild.failed`), before the function's own error
comptime _STOPPED_WORDS = "its derivative is the continuous adjoint, the adjoint equations integrated backward in time between the answered times, and that backward integration did not reach the start of an interval (the adjoint of a strongly damped system grows backward, and the state is unstable there): use a method with a discrete adjoint ('RK45', 'RK23', 'DOP853' or 'Radau' with adjoint=None), or answer more times (t_eval), so that the state is taken up again more often"
#: odeint's own defaults (optimize/ivp_fn_entry.mojo `odeint_run`), which are not solve_ivp's
comptime _ODEINT_RTOL = ", \"rtol\": 1.1920928955078125e-05"
comptime _ODEINT_ATOL = ", \"atol\": 1.49012e-08"


def _option(doc: JsonDoc, root: Int, name: String, mut members: String) -> Bool:
    """Argument `name` of the forward call, a number, handed to the backward integration as it was written (its own
    token); nothing when it was not given. False: it is given as something else (an array of tolerances)."""
    var at = json_member(doc, root, name)
    if at < 0 or json_kind(doc, at) == JSON_NULL:
        return True
    if json_kind(doc, at) != JSON_NUMBER:
        return False
    members += ", \"" + name + "\": " + doc.text[at]
    return True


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


def ivp_adjoint_rule(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, asks: _Asks) raises -> Bool:
    """integrate.solve_ivp's `y` by the continuous adjoint (module note): the gradients of y0, args, t_span and t_eval.
    False: no rule for these arguments."""
    var solver = verify_c_function_find(call.name)
    var times_at = _output_named(solver, String("t"))
    var y_at = _output_named(solver, String("y"))
    if call.out_shape.ndim != 2 or times_at < 0 or y_at < 0 or y_at != call.output:
        return False
    var program = _program_of(doc, root, "fun")
    var allowed: List[String] = [String("t_span"), String("y0"), String("args"), String("t_eval")]
    if program.byte_length() == 0 or not _named_only(call, allowed) or not _absent(doc, root, "events"):
        return False
    if not (_absent(doc, root, "lband") and _absent(doc, root, "uband") and _absent(doc, root, "min_step")):
        return False
    var method = String("RK45")
    var named = json_member(doc, root, "method")
    if named >= 0:
        if json_kind(doc, named) != JSON_STRING:
            return False
        method = json_string(doc, named)
    var options = String("")
    if not (_option(doc, root, "rtol", options) and _option(doc, root, "atol", options)
            and _option(doc, root, "max_step", options)):
        return False
    var n = call.out_shape.d[0]
    var points = call.out_shape.d[1]
    var y0_at = call.array("y0")
    var args_at = call.array("args")
    var span_at = call.array("t_span")
    var eval_at = call.array("t_eval")
    if y0_at < 0 or span_at < 0 or call.in_shapes[y0_at].ndim != 1 or call.in_shapes[y0_at].d[0] != n:
        return False
    if call.in_shapes[span_at].count() != 2 or points < 1:
        return False
    if eval_at >= 0 and call.in_shapes[eval_at].count() != points:
        return False
    var of_args = r.wants(args_at)
    var of_span = r.wants(span_at)
    var of_eval = r.wants(eval_at)
    if not (r.wants(y0_at) or of_args or of_span or of_eval):
        return True
    var dense = eval_at >= 0
    var k = call.in_shapes[args_at].count() if args_at >= 0 else 0
    var big = 2 * n + k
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
    var augmented = _made(String("adjoint"), program)
    var plain = _made(String(""), program)
    var members = String("\"fun\": ") + augmented + ", " + rule_mark(String("t_span"), 0) + ", "
    members += rule_mark(String("y0"), 1) + ", " + rule_mark(String("t_eval"), 2)
    if k > 0:
        members += ", " + rule_mark(String("args"), 3)
    members += ", \"method\": \"" + method + "\"" + options
    r.failed = String(_STOPPED_WORDS)
    # (every value below is made through `p`; the gradients are handed to `r` after its last use)
    var y0_bar = -1
    var args_bar = -1
    var span_bar = -1
    var eval_bar = -1
    ref p = r.backward
    var states = p.transpose(states_kept)   # a row an answered time, (points, n)
    var seeds = p.transpose(g)
    var times = p.line(times_kept)
    var ends = p.line(span_kept)
    var t_first = p.narrow(ends, 0, 0, 1)
    var theta = -1
    if k > 0:
        theta = p.line(args_kept)
    var a = p.full([n], Float32(0))
    var q = -1
    if k > 0:
        q = p.full([k], Float32(0))
    var slopes = List[Int]()   # g_i . f(t_i, y_i), (1,), the last answered time first
    var i = points - 1
    while i >= 0:  # driver-loop: over the answered times, the last first (program building, once per binding)
        var seed_row = p.narrow(seeds, 0, i, 1)
        var seed = p.reshape(seed_row, [n])
        a = p.add(a, seed)
        var state_row = p.narrow(states, 0, i, 1)
        var y_here = p.reshape(state_row, [n])
        var t_here = p.narrow(times, 0, i, 1)
        if sloped:
            var parts: List[Int] = [t_here, y_here]
            if k > 0:
                parts.append(theta)
            var joined = p.join(parts, 0)
            var asked = _ask_jacobian(p, plain, joined, -1)
            var value = p.output(asked, asks.fun, [n])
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
        var line = p.join(ordered, 0)
        eval_bar = p.reshape(line, call.in_shapes[eval_at].dims())
    if of_span:
        var first_bar = -1
        var last_bar = -1
        if dense:
            # -a(t0) . f(t0, y0); no answered state moves with tf
            var start = p.line(start_kept)
            var parts: List[Int] = [t_first, start]
            if k > 0:
                parts.append(theta)
            var joined = p.join(parts, 0)
            var asked = _ask_jacobian(p, plain, joined, -1)
            var value = p.output(asked, asks.fun, [n])
            var weighed = p.mul(a, value)
            var pressed = p.sum(weighed, [0])
            first_bar = p.scale(pressed, Float32(-1))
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
            var parts: List[Int] = [t_first, y_first]
            if k > 0:
                parts.append(theta)
            var joined = p.join(parts, 0)
            var asked = _ask_jacobian(p, plain, joined, -1)
            var value = p.output(asked, asks.fun, [n])
            var weighed = p.mul(a, value)
            var pressed = p.sum(weighed, [0])
            first_bar = p.scale(pressed, Float32(-1))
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
    var big = 2 * n + k
    var states_kept = r.keep_answer()
    var times_kept = r.keep_input(t_at)
    var args_kept = -1
    if args_at >= 0:
        args_kept = r.keep_input(args_at)
    var g = r.gradient()
    var augmented = _made(String("adjoint") if time_first else String("adjoint:y"), program)
    var members = String("\"fun\": ") + augmented + ", " + rule_mark(String("t_span"), 0) + ", "
    members += rule_mark(String("y0"), 1) + ", " + rule_mark(String("t_eval"), 2)
    if k > 0:
        members += ", " + rule_mark(String("args"), 3)
    members += ", \"method\": \"LSODA\"" + options
    r.failed = String(_STOPPED_WORDS)
    var y0_bar = -1
    var args_bar = -1
    ref p = r.backward
    var times = p.line(times_kept)
    var theta = -1
    if k > 0:
        theta = p.line(args_kept)
    var a = p.full([n], Float32(0))
    var q = -1
    if k > 0:
        q = p.full([k], Float32(0))
    var i = points - 1
    while i >= 0:  # driver-loop: over the times, the last first (program building, once per binding)
        var seed_row = p.narrow(g, 0, i, 1)
        var seed = p.reshape(seed_row, [n])
        a = p.add(a, seed)
        if i == 0:
            break  # (the first time is that of y0)
        var state_row = p.narrow(states_kept, 0, i, 1)
        var y_here = p.reshape(state_row, [n])
        var t_here = p.narrow(times, 0, i, 1)
        var t_before = p.narrow(times, 0, i - 1, 1)
        var flat = _one_interval(p, members, t_here, t_before, y_here, a, q, theta, y_at, big)
        a = p.narrow(flat, 0, n, n)
        if k > 0:
            q = p.narrow(flat, 0, 2 * n, k)
        i -= 1
    y0_bar = p.reshape(a, call.in_shapes[y0_at].dims())
    if of_args and k > 0:
        args_bar = p.reshape(q, call.in_shapes[args_at].dims())
    r.give(y0_at, y0_bar)
    if args_bar >= 0:
        r.give(args_at, args_bar)
    return True
