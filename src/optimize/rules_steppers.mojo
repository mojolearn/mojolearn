# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF integrate's SOLVER OBJECTS (lane w1248, 2026-12-31): RK45, RK23, DOP853, Radau, BDF, LSODA and their step(), ode and
complex_ode and their integrate(), the dense outputs and OdeSolution; answered by optimize/rule_rows_ivp.mojo. An object's method is
a function of what the object holds, so the rules are these functions':

  rk45_start .. lsoda_start, ode_initial_value, ode_f_params   the state, the time and the numbers they are given, unchanged
  ode_step                y_new = the solution at the step's end of the problem that is y at its start: the flow of the equation over
                          the step taken. dy and dargs by the continuous adjoint over that interval (optimize/rules_adjoint_ivp.mojo)
  ode_integrate           the same from t to the time reached; in t1 the slope f there (0 where the integrator chose the end: step and
                          relax), in t minus the pull of the slope at the start
  ode_dense_evaluate      in the times asked for: f(at, y(at)), the solution's own slope
  ode_solution_evaluate   the polynomial of the step a time lies in, as optimize/dense_steps.mojo evaluates it: in the times, in the first
                          of ts, from which they are counted, and in the interpolants
  ode_solution_ends       the least and the greatest of ts, which rise or fall

A CHAIN OF STEPS IS THE CHAIN OF THEIR FLOWS. A multistep method's step reads a history (words, counts) that earlier steps left; that
history approximates the same solution, so what it adds to a step's derivative is of the size of the error the tolerances allow, as the
continuous adjoint's own error is. The steps' lengths are held as the solver chose them.

A STEP THAT FAILED, or that took no time, has no derivative: refused in words. NOT SERVED: tolerances given as arrays, the bands and
min_step of LSODA (rules_adjoint_ivp.mojo NOT SERVED), ode_dense_evaluate in the state and args (integrate.solve_ivp with t_eval has
them), the workspaces themselves.

CARE: once per node, output and set of shapes; nothing here runs per step of a solver. State: none. Unsafe memory operations: none."""
from core.native_json_value import JsonDoc
from core.verify_c import verify_c_function_find
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, RULE_EQ, RULE_LT, RULE_NE
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _index
from optimize.program_slopes import program_at_rows
from optimize.rule_arguments import rule_absent, rule_line, rule_numbers, rule_opened, rule_option, rule_program_of
from optimize.rules_adjoint_ivp import (
    _ODEINT_ATOL, _ODEINT_RTOL, _STOPPED_WORDS, _augmented_form, _backward_members, _carried, _one_interval,
)
from optimize.rules_solvers import _keep, _made, _output_named

#: the functions that hand on what they are given and the solution's polynomial, formulas; the flows, whose backward is written here
comptime STEPPERS_FORMULA = 23210
comptime STEPPERS_FLOW = 23211


def steppers_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if name == "integrate.ode_step" or name == "integrate.ode_integrate" or name == "integrate.ode_dense_evaluate":
        return STEPPERS_FLOW
    if (_starts(name) or name == "integrate.ode_initial_value" or name == "integrate.ode_f_params"
            or name == "integrate.ode_solution_evaluate" or name == "integrate.ode_solution_ends"):
        return STEPPERS_FORMULA
    return -1


def _starts(name: String) -> Bool:
    return (name == "integrate.rk45_start" or name == "integrate.rk23_start" or name == "integrate.dop853_start"
            or name == "integrate.radau_start" or name == "integrate.bdf_start" or name == "integrate.lsoda_start")


def steppers_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if _starts(name):
        return String(". Its rule serves y0 and t0, which the solver begins with; its steps carry the gradients of args")
    if name == "integrate.ode_step":
        return String(". Its rule serves y and args: the state y after the step, by the continuous adjoint over it, with rtol and atol "
                      + "given as numbers and without a band or min_step")
    if name == "integrate.ode_integrate":
        return String(". Its rule serves t1, y, t and f_params: the state y at the time reached, by the continuous adjoint")
    if name == "integrate.ode_dense_evaluate":
        return String(". Its rule serves at, the times; for the derivative in the start and in args, integrate.solve_ivp with t_eval "
                      + "answers the states at the same times")
    if name == "integrate.ode_solution_evaluate":
        return String(". Its rule serves at, ts and interpolants")
    if name == "integrate.ode_solution_ends":
        return String(". Its rule serves ts")
    if name == "integrate.ode_initial_value":
        return String(". Its rule serves y and t0")
    if name == "integrate.ode_f_params":
        return String(". Its rule serves args")
    return String("")


# ================================================================================================ what is handed on, and a polynomial
def steppers_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    ref name = call.name
    if name == "integrate.ode_solution_evaluate":
        return -1 if call.complex or call.output != 0 else _polynomial(call, s)
    if name == "integrate.ode_solution_ends":
        var ts = s.arg(String("ts"))
        if ts < 0 or s.p.rank(ts) != 1 or call.output > 1:
            return -1
        var first = s.p.narrow(ts, 0, 0, 1)
        var last = s.p.narrow(ts, 0, s.p.dim(ts, 0) - 1, 1)
        return s.shaped(s.least_of(first, last) if call.output == 0 else s.most_of(first, last), call.out_shape)
    var given = -1
    if _starts(name):
        given = s.arg(String("t0")) if call.output == 0 else (s.arg(String("y0")) if call.output == 1 else -1)
    elif name == "integrate.ode_initial_value":
        given = s.arg(String("y")) if call.output == 0 else (s.arg(String("t0")) if call.output == 1 else -1)
    elif call.output == 0:
        given = s.arg(String("args"))
    if given < 0 or s.p.shapes[given].count() != call.out_shape.count():
        return -1
    return s.shaped(s.p.add(given, s.p.number(given, Float32(0))), call.out_shape)


def _polynomial(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The states at the times `at`: a row of `interpolants` is DS_HEAD words, then 1 + J rows of n words (optimize/dense_steps.mojo).
    J says which polynomial: 7 DOP853's in x and 1 - x by turns, 5 BDF's Newton form, else powers of x."""
    var at = s.arg(String("at"))
    var ts = s.arg(String("ts"))
    var rows = s.arg(String("interpolants"))
    if at < 0 or ts < 0 or rows < 0 or s.p.rank(rows) != 2 or s.p.rank(ts) != 1 or call.out_shape.ndim < 1:
        return -1
    var n = call.out_shape.d[0]
    var m = s.p.shapes[at].count()
    var steps = s.p.dim(rows, 0)
    if n < 1 or m < 1 or steps < 1 or (s.p.dim(rows, 1) - _HEAD) % n != 0 or call.out_shape.count() != n * m:
        return -1
    var terms = (s.p.dim(rows, 1) - _HEAD) // n - 1  # J
    # the times since the first of ts, along the integration
    var first = s.p.narrow(ts, 0, 0, 1)
    var side = s.hold(s.formula(String("where(lt(b,a),-1,1)"), [String("a"), String("b")],
                                [first, s.p.narrow(ts, 0, s.p.dim(ts, 0) - 1, 1)]))
    var tl = s.p.reshape(s.p.mul(s.p.sub(s.p.line(at), first), side), [m, 1])
    # the first step that ends at the time or later (with DS_NEXT: later), at most the last one
    var ends = s.p.transpose(s.p.narrow(rows, 1, _END, 1))  # (1, steps)
    var after = s.p.narrow(s.p.narrow(rows, 1, _NEXT, 1), 0, 0, 1)
    var past = s.formula(String("where(gt(n,0),le(e,t),lt(e,t))"), [String("n"), String("e"), String("t")], [after, ends, tl])
    var place = s.p.reshape(s.p.sum(past, [1]), [m])
    place = s.p._binary(_MINIMUM, place, s.p.full([1], Float32(steps - 1)))
    var row = _index(s.p, rows, [place], [m])
    var start = s.p.narrow(row, 1, _FROM, 1)
    var h = s.p.narrow(row, 1, _LENGTH, 1)
    var c = List[Int]()
    for j in range(terms + 1):  # small-loop(the polynomial's coefficients)
        c.append(s.p.narrow(row, 1, _HEAD + j * n, n))
    var made: Int
    if terms == 5:
        made = c[0]
        var product = s.p.full([1, 1], Float32(1))
        for j in range(terms):  # small-loop(the backward differences)
            var back = s.p.sub(start, s.p.scale(h, Float32(j)))
            product = s.p.mul(product, s.p.div(s.p.sub(tl, back), s.p.scale(h, Float32(1 + j))))
            made = s.p.add(made, s.p.mul(c[j + 1], product))
    else:
        var x = s.p.div(s.p.sub(tl, start), h)
        made = c[terms]
        if terms == 7:
            var rest = s.p.sub(s.p.full([1, 1], Float32(1)), x)
            for k in range(terms):  # small-loop(the terms, last to first)
                made = s.p.add(s.p.mul(made, x if k % 2 == 0 else rest), c[terms - 1 - k])
        else:
            for k in range(terms):  # small-loop(as above)
                made = s.p.add(s.p.mul(made, x), c[terms - 1 - k])
    return s.shaped(s.p.transpose(made), call.out_shape)


# a row's words (optimize/dense_steps.mojo DS_*)
comptime _HEAD = 8
comptime _END = 2
comptime _FROM = 3
comptime _LENGTH = 4
comptime _NEXT = 6
comptime _MINIMUM = 66  # (the session's operation: autograd/ops_api.mojo OPS_MINIMUM)


# ================================================================================================ the flows
def _method_of(call: RuleCall) -> String:
    """The solver's own method for the backward integration (pkpd/codes.mojo, optimize/words.mojo); LSODA, which takes a stiff problem and
    another, where the code is a tensor or another integrator's."""
    if call.array("method") >= 0:
        return String("LSODA")
    var code = call.whole("method", 0)
    if code == 2:
        return String("RK45")
    if code == 5:
        return String("RK23")
    if code == 6:
        return String("DOP853")
    if code == 7:
        return String("Radau")
    return String("BDF") if code == 3 else String("LSODA")


def _slope_at(mut p: RuleProgram, program: String, t: Int, y: Int, theta: Int, n: Int) raises -> Int:
    """f(t, y, theta) at times t (m,) and states y (m, n), (m, n)."""
    var m = p.dim(y, 0)
    var parts: List[Int] = [p.reshape(t, [m, 1]), y]
    if theta >= 0:
        parts.append(p.add(p.reshape(theta, [1, p.dim(theta, 0)]), p.full([m, 1], Float32(0))))
    return program_at_rows(p, program, p.join(parts, 1), n)


def steppers_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of a flow's rule for this node into `r`; False: no rule for these arguments."""
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    if root < 0:
        return False
    var ode = call.name == "integrate.ode_integrate"
    var program = rule_program_of(doc, root, String("f") if ode else String("fun"))
    if program.byte_length() == 0:
        return False
    var numbers = String("f_params") if ode else String("args")
    var q_at = call.array(numbers)
    var fixed = List[Float64]()  # args as numbers of the call, which nothing moves
    if q_at < 0 and not rule_absent(doc, root, numbers) and not rule_numbers(doc, root, numbers, fixed):
        return False
    if call.name == "integrate.ode_dense_evaluate":
        return _dense(call, r, program, fixed)
    var y_out = 0 if ode else 1
    var y_at = call.array(String("y"))
    if call.output != y_out or y_at < 0 or call.in_ids[y_at]:
        return False
    var options = String("")
    var method = _method_of(call)
    if ode:
        options = String(_ODEINT_RTOL) + _ODEINT_ATOL
    else:
        if not (rule_absent(doc, root, String("lband")) and rule_absent(doc, root, String("uband"))):
            return False
        if not (rule_option(doc, root, String("rtol"), options) and rule_option(doc, root, String("atol"), options)):
            return False
        if call.real("min_step", 0.0) != 0.0:
            return False
    var n = call.out_shape.count()  # (a complex state: its real and imaginary parts, as the program takes them)
    if n < 1 or call.in_shapes[y_at].count() != n:
        return False
    var k = call.in_shapes[q_at].count() if q_at >= 0 else len(fixed)
    var t_at = call.array(String("t")) if ode else -1
    var end_at = call.array(String("t1")) if ode else -1
    var clock = List[Float64]()  # ode_integrate's start, where the call wrote it as a number
    if ode and t_at < 0 and (not rule_numbers(doc, root, String("t"), clock) or len(clock) != 1):
        return False
    var ask_end = r.wants(end_at)
    var ask_start = r.wants(t_at)
    var state = verify_c_function_find(String("integrate.solve_ivp"))
    var out_at = _output_named(state, String("y"))
    # the times the step went between: outputs of the call, but ode_integrate's start, which it was given
    var end_number = 1 if ode else 0
    var none = List[Int]()
    var end_word = r.forward.output(r.n, end_number, none)
    end_word = r.forward.reshape(end_word, [1])
    var reached = _keep(r, end_word)
    var began = -1
    if ode and t_at >= 0:
        began = r.keep_input(t_at)
    elif not ode:
        var start_word = r.forward.output(r.n, 2, none)
        start_word = r.forward.reshape(start_word, [1])
        began = _keep(r, start_word)
    var answer = r.keep_answer()
    var start = r.keep_input(y_at)
    var q_kept = r.keep_input(q_at) if q_at >= 0 else -1
    var g = r.gradient()
    r.failed = String(_STOPPED_WORDS)
    var of_args = r.wants(q_at) and k > 0
    var carried = _carried(k, of_args)
    ref p = r.backward
    var t_end = p.reshape(reached, [1])
    var t_start: Int
    if began < 0:
        t_start = rule_line(p, clock)
    else:
        t_start = p.reshape(p.values(began, ode and call.in_ids[t_at]), [1])
    var theta = -1
    if q_kept >= 0:
        theta = p.line(q_kept)
    elif k > 0:
        theta = rule_line(p, fixed)
    var seed = p.line(g)
    var y_end = p.line(answer)
    var q0 = p.full([carried], Float32(0)) if carried > 0 else -1
    var members = _backward_members(_made(_augmented_form(k, carried, True), program), method, options, k)
    var big = 2 * n + carried
    var flat = _one_interval(p, members, t_end, t_start, y_end, seed, q0, theta, out_at, big)
    var a = p.narrow(flat, 0, n, n)
    var to_y = p.reshape(a, call.in_shapes[y_at].dims())
    var to_q = p.reshape(p.narrow(flat, 0, 2 * n, carried), call.in_shapes[q_at].dims()) if of_args else -1
    var to_end = -1
    var to_start = -1
    if ode and ask_end:
        if call.truth("step", False) or call.truth("relax", False):
            to_end = p.full(call.in_shapes[end_at].dims(), Float32(0))  # (the integrator chose where to end)
        else:
            var slope = _slope_at(p, program, t_end, p.reshape(y_end, [1, n]), theta, n)
            to_end = p.reshape(p.sum(p.mul(p.line(slope), seed), [0]), call.in_shapes[end_at].dims())
    if ode and ask_start:
        var slope = _slope_at(p, program, t_start, p.reshape(start, [1, n]), theta, n)
        to_start = p.reshape(p.scale(p.sum(p.mul(p.line(slope), a), [0]), Float32(-1)), call.in_shapes[t_at].dims())
    r.give(y_at, to_y)
    if to_q >= 0:
        r.give(q_at, to_q)
    if to_end >= 0:
        r.give(end_at, to_end)
    if to_start >= 0:
        r.give(t_at, to_start)
    # the guard: the call's own word that it came to its end, and a step that took some time
    var word = r.guard.reshape(r.guard.values(r.guard.output(r.n, 2 if ode else 3, none), True), [1])
    var failed = r.guard.compare(RULE_LT, word, r.guard.full([1], Float32(0)))
    var here = r.guard.reshape(r.guard.output(r.n, end_number, none), [1])
    var there: Int
    if ode and t_at < 0:
        there = rule_line(r.guard, clock)
    elif ode:
        there = r.guard.reshape(r.guard.values(t_at, call.in_ids[t_at]), [1])
    else:
        there = r.guard.reshape(r.guard.output(r.n, 2, none), [1])
    # (a NaN, the t_old of a solver that has taken no step, differs from every number: it is not unequal to itself alone)
    var moved = r.guard.compare(RULE_NE, r.guard.sub(here, there), r.guard.full([1], Float32(0)))
    var number = r.guard.compare(RULE_EQ, there, there)
    var stood = r.guard.compare(RULE_EQ, r.guard.mul(moved, number), r.guard.full([1], Float32(0)))
    var bad = r.bad_answer(False)
    var all = r.guard.join([failed, stood, r.guard.worst(bad)], 0)
    r.refuse_if(all, String("the integration did not come to its end, or the step took no time, and its state has no derivative there"))
    return True


def _dense(call: RuleCall, mut r: RuleBuild, program: String, fixed: List[Float64]) raises -> Bool:
    """ode_dense_evaluate in its times."""
    var at = call.array(String("at"))
    var q_at = call.array(String("args"))
    if at < 0 or call.output != 0 or call.complex or call.out_shape.ndim < 1:
        return False
    var n = call.out_shape.d[0]
    var m = call.in_shapes[at].count()
    if n < 1 or m < 1 or call.out_shape.count() != n * m:
        return False
    for i in range(len(call.in_shapes)):  # small-loop(the node's inputs)
        if i != at and r.wants(i):
            return False  # (refused in words: `steppers_words`)
    var times = r.keep_input(at)
    var answer = r.keep_answer()
    var q = r.keep_input(q_at) if q_at >= 0 else -1
    var g = r.gradient()
    ref p = r.backward
    var y = p.transpose(p.reshape(answer, [n, m]))
    var theta = -1
    if q >= 0:
        theta = p.line(q)
    elif len(fixed) > 0:
        theta = rule_line(p, fixed)
    var slope = _slope_at(p, program, p.line(times), y, theta, n)
    var each = p.sum(p.mul(slope, p.transpose(p.reshape(g, [n, m]))), [1])
    var made = p.reshape(each, call.in_shapes[at].dims())
    r.give(at, made)
    r.refuse_answer(False, String("a state is not a finite number"))
    return True
