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
  ode_dense_evaluate      in the times asked for: f(at, y(at)), the solution's own slope. In y, the state at the step's end, and args: the flow
                          from that end back to each time
  ode_dense_output        the step's two times, unchanged
  ode_solution_evaluate   the polynomial of the step a time lies in, as optimize/dense_steps.mojo evaluates it: in the times, in the first
                          of ts, from which they are counted, and in the interpolants
  ode_solution_ends       the least and the greatest of ts, which rise or fall

A CHAIN OF STEPS IS THE CHAIN OF THEIR FLOWS. A multistep method's step reads a history (words, counts) that earlier steps left; that
history approximates the same solution, so what it adds to a step's derivative is of the size of the error the tolerances allow, as the
continuous adjoint's own error is. The steps' lengths are held as the solver chose them.
THE WORKSPACE (`words`) AND THE TIMES a step chose are therefore held: their gradient is 0 by this convention, so that a step reads the
workspace of the one before it and the state alone carries the derivative.
WHICH CONVENTION. The one every library that differentiates an adaptive integration uses (torchdiffeq's odeint_adjoint, Diffrax's step
size controllers): the lengths are the controller's decisions, not a part of the solution. They do move with the state, in jumps where a
step is rejected; the solution at a fixed time does not depend on them beyond the tolerance, and that is what makes 0 right for them
here. It is NOT the derivative of the time a step reached, t or t_old: a loss of that number itself is given 0, and the words of
ode_step say so.

A STEP THAT FAILED, or that took no time, has no derivative: refused in words. NOT SERVED: tolerances given as arrays, the bands and
min_step of LSODA (rules_adjoint_ivp.mojo NOT SERVED), t0 and t_bound of a step.

IN FLOAT64 (lane w1478, 2027-01-02; optimize/rules_adjoint_ivp.mojo IN FLOAT64, autograd/function_rule_state.mojo THE FLOAT64 WIDTH). A solver
object made with dtype='float64' answers float64 tensors, and its functions' rules are THIS TEXT in float64, ONE BODY OVER THE WORD at the level of
the rule: what is handed on is handed on as the float64 numbers it is; the stored polynomial is evaluated in float64, its step's row read by a
product with the row of 0 and 1 that picks it (a read at places is a float32 step: the product is exact, one term of each sum being the number and
the others 0); a flow's backward integration is integrate.solve_ivp with dtype='float64'; args written as numbers are the numbers themselves
(optimize/rule_arguments.mojo `rule_line`); the slope at a time is asked in float64 (sensitivity.evaluate at the rows); and a time of
ode_dense_evaluate that is the step's end has the flow of no length exactly, the gradient itself (a float32 call integrates over 1e-5 of the
time's size, the identity to float32's precision: its statements are what they were). A call's word and its tensors' must be one: float32 tensors
given to a float64 solver, and float64 ones to a float32 solver, have no rule. Not served in float64, refused in the standard words: a complex
state; integrate.ode_integrate, which has no dtype.

CARE: once per node, output and set of shapes; nothing here runs per step of a solver. State: none. Unsafe memory operations: none."""
from core.native_json_value import JsonDoc
from core.verify_c import verify_c_function_find
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, RULE_EQ, RULE_GE, RULE_LT, RULE_NE
from autograd.function_rule_state import RuleStatement, stated_beside
from autograd.function_rule_steps import _counting, _formula, _index
from autograd.function_rule_kit import rule_mark  # lane w1478 (`_slope_at` in float64)
from optimize.ivp_body import _FS_T
from optimize.program_slopes import ProgramQuestion, program_at_rows, program_calls
from optimize.rule_arguments import rule_absent, rule_line, rule_numbers, rule_opened, rule_option, rule_program_of
from optimize.rules_adjoint_ivp import (
    _ODEINT_ATOL, _ODEINT_RTOL, _STOPPED_WORDS, _augmented_form, _backward_members, _carried, _one_interval,
)
from optimize.rules_solvers import _keep, _made, _output_named

#: the functions that hand on what they are given and the solution's polynomial, formulas; the flows, whose backward is written here
comptime STEPPERS_FORMULA = 23210
comptime STEPPERS_FLOW = 23211

#: what a refusal adds of a call in float64 (lane S10b; lane w1478: its rule is served for float64 tensors, module note IN FLOAT64)
comptime _FLOAT64_WORDS = ". The gradient of a call with dtype='float64' is float64, and is served where the arrays that ask for it are float64 tensors of the session: cast them (Session.to(x, 'float64')), or leave dtype to its default to differentiate it"

#: the times of one dense output whose flows a rule writes, a backward integration each
comptime _MOST_TIMES = 64


def steppers_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if name == "integrate.ode_step" or name == "integrate.ode_integrate" or name == "integrate.ode_dense_evaluate":
        return STEPPERS_FLOW
    if (_starts(name) or name == "integrate.ode_initial_value" or name == "integrate.ode_f_params" or name == "integrate.ode_dense_output"
            or name == "integrate.ode_solution_evaluate" or name == "integrate.ode_solution_ends"):
        return STEPPERS_FORMULA
    return -1


def _starts(name: String) -> Bool:
    return (name == "integrate.rk45_start" or name == "integrate.rk23_start" or name == "integrate.dop853_start"
            or name == "integrate.radau_start" or name == "integrate.bdf_start" or name == "integrate.lsoda_start")


def steppers_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if _starts(name):
        return String(". Its rule serves y0 and t0, which the solver begins with; its steps carry the gradients of args") + _FLOAT64_WORDS
    if name == "integrate.ode_step":
        return String(". Its rule serves y and args: the state y after the step, by the continuous adjoint over it, with rtol and atol "
                      + "given as numbers and without a band or min_step; the times t and t_old and the workspace words are the solver's "
                      + "choices, held (gradient 0) as every adaptive solver's step lengths are") + _FLOAT64_WORDS
    if name == "integrate.ode_integrate":
        return String(". Its rule serves t1, y, t and f_params: the state y at the time reached, by the continuous adjoint")
    if name == "integrate.ode_dense_evaluate":
        return String(". Its rule serves at, y and args: y and args at up to 64 times, with rtol and atol given as numbers and without a "
                      + "band or min_step; for more, integrate.solve_ivp with t_eval answers the states at the same times") + _FLOAT64_WORDS
    if name == "integrate.ode_dense_output":
        return String(". Its rule serves t_old and t")
    if name == "integrate.ode_solution_evaluate":
        return String(". Its rule serves at, ts and interpolants") + _FLOAT64_WORDS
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
    # lane w1478 (module note IN FLOAT64): of a function that takes dtype, the call's word and its tensors' must be one (a float64 call's answer is
    # a float64 tensor, `RuleCall.wide`); the others hand on, or compare, the numbers they are given, whatever their width. A complex state in
    # float64 has no rule here
    var typed = _starts(name) or name == "integrate.ode_solution_evaluate"
    if (typed and (call.text("dtype", "") == "float64") != call.wide) or (call.wide and call.complex):
        return -1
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
    if (_starts(name) and (call.output == 2 or call.output == 7)) or (name == "integrate.ode_initial_value" and call.output == 3):
        s.loose = True  # (t_old is not a number before the first step)
        return stated_beside(s, s.hold(s.answer))  # (held: the module note, THE WORKSPACE)
    if name == "integrate.ode_dense_output":
        given = s.arg(String("t_old")) if call.output == 0 else (s.arg(String("t")) if call.output == 1 else -1)
    elif _starts(name):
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
    var row = -1
    if s.p.wide:
        # lane w1478 (module note IN FLOAT64): the step's row of float64 numbers, by the product with the row of 0 and 1 that picks it (a read
        # at places reads float32 words); its adjoint, the product's, adds each gradient at its row, as the read's does
        var numbered = s.p.reshape(_counting(s.p, steps), [1, steps])
        var choice = s.p.compare(RULE_EQ, s.p.reshape(place, [m, 1]), numbered)
        row = s.p.matmul(choice, rows)
    else:
        row = _index(s.p, rows, [place], [m])
    var start = s.p.narrow(row, 1, _FROM, 1)
    var h = s.p.narrow(row, 1, _LENGTH, 1)
    var c = List[Int]()
    # (audit w1248a: the rows behind a step's own order are not read, whatever they hold, and take no gradient)
    var in_use = s.hold(s.p.narrow(row, 1, _ROWS, 1))
    for j in range(terms + 1):  # small-loop(the polynomial's coefficients)
        var read_ones = s.p.compare(RULE_GE, in_use, s.p.full([1, 1], Float32(j)))
        c.append(s.p.mul(s.p.narrow(row, 1, _HEAD + j * n, n), read_ones))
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
comptime _ROWS = 5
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
    var rows = p.join(parts, 1)
    if p.wide:
        # lane w1478 (module note IN FLOAT64): the program's values at the rows in float64, by sensitivity.evaluate, which runs a saved program in
        # the width of its rows (optimize/rules_adjoint_ivp.mojo `_value_at`'s question, at m rows). A program that calls functions of the
        # library never reaches here in float64: the solver itself refuses it
        var members = String("\"func\": ") + _made(String(""), program) + ", " + rule_mark(String("X"), 0)
        var given: List[Int] = [p.widened(rows)]
        var answered: List[Int] = [m]  # (evaluate answers (m,) for a program of one value, (m, n) for one of n)
        if n > 1:
            answered.append(n)
        var rates = p.call(String("sensitivity.evaluate"), given, members, answered)
        return p.reshape(rates, [m, n])
    if program_calls(program):  # (lane w1265: once per binding)
        return ProgramQuestion(p, program, rows, n).values
    return program_at_rows(p, program, rows, n)


def _held_output(call: RuleCall, mut r: RuleBuild, ode: Bool) raises -> Bool:
    """What a step answers beside the state: the times it went between and its workspace, held as the solver chose them (the module note),
    and of ode_integrate the time reached, which is t1 where the integrator did not choose it."""
    if call.complex:
        return False
    if ode:
        if call.output == 1 and not (call.truth("step", False) or call.truth("relax", False)):
            var end_at = call.array(String("t1"))
            if r.wants(end_at):
                var g = r.gradient()
                r.give(end_at, r.backward.reshape(g, call.in_shapes[end_at].dims()))
        elif call.output != 1 and call.output != 3 and call.output != 5:
            return False
        r.give_zero(call.array(String("t")))
        r.give_zero(call.array(String("t1")))
        r.give_zero(call.array(String("f_params")))
        r.give_zero(call.array(String("origin")))
    elif call.output != 0 and call.output != 2 and call.output != 7:
        return False
    r.give_zero(call.array(String("y")))
    r.give_zero(call.array(String("args")))
    r.give_zero(call.array(String("words")))
    return True


def steppers_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of a flow's rule for this node into `r`; False: no rule for these arguments."""
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    # lane w1478 (module note IN FLOAT64): the call's word and its tensors' must be one; a complex state in float64 has no rule here
    if root < 0 or (call.text("dtype", "") == "float64") != call.wide or (call.wide and call.complex):
        return False
    var ode = call.name == "integrate.ode_integrate"
    if ode and call.wide:
        return False  # (ode has no dtype: a float64 answer is none of its own)
    var program = rule_program_of(doc, root, String("f") if ode else String("fun"))
    if program.byte_length() == 0:
        return False
    var numbers = String("f_params") if ode else String("args")
    var q_at = call.array(numbers)
    var fixed = List[Float64]()  # args as numbers of the call, which nothing moves
    if q_at < 0 and not rule_absent(doc, root, numbers) and not rule_numbers(doc, root, numbers, fixed):
        return False
    var y_out = 0 if ode else 1
    var y_at = call.array(String("y"))
    var words_at = call.array(String("words"))
    if call.name != "integrate.ode_dense_evaluate" and call.output != y_out:
        return _held_output(call, r, ode)
    if y_at < 0 or call.in_ids[y_at]:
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
    if call.wide:
        options += ", \"dtype\": \"float64\""  # lane w1478: the backward integration is the solver's own method in float64
    if call.name == "integrate.ode_dense_evaluate":
        return _dense(call, r, program, fixed, options)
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
        theta = p.widened(p.line(q_kept))  # (lane w1478: itself in a float32 program; args given as a float32 tensor go as their float64)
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
    r.give_zero(words_at)  # (the module note: the history reads the same solution)
    if ode:
        r.give_zero(call.array(String("origin")))
    # the guard: the call's own word that it came to its end, and a step that took some time
    # (lane w1478: `whole_output`, the node `output` wrote here: the word is whole numbers, which a float64 call's program must not mark float64)
    var word = r.guard.reshape(r.guard.values(r.guard.whole_output(r.n, 2 if ode else 3, none), True), [1])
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


def _dense(call: RuleCall, mut r: RuleBuild, program: String, fixed: List[Float64], options: String) raises -> Bool:
    """ode_dense_evaluate: in its times the slope there; in the state y at the step's end, and in args, the flow from that end back to
    each time. The end's time is the workspace's own (its row now, or the bound where the solver has finished and gave none back)."""
    var at = call.array(String("at"))
    var y_at = call.array(String("y"))
    var q_at = call.array(String("args"))
    var words_at = call.array(String("words"))
    if at < 0 or call.output != 0 or call.complex or call.out_shape.ndim < 1:
        return False
    var n = call.out_shape.d[0]
    var m = call.in_shapes[at].count()
    if n < 1 or m < 1 or call.out_shape.count() != n * m:
        return False
    var k = call.in_shapes[q_at].count() if q_at >= 0 else len(fixed)
    var of_args = r.wants(q_at) and k > 0
    var flows = r.wants(y_at) or of_args
    var starts = call.array(String("t0"))
    var bounds = call.array(String("t_bound"))
    if flows and (m > _MOST_TIMES or words_at < 0 or call.in_shapes[words_at].ndim != 2 or call.in_shapes[words_at].d[0] != 2
                  or starts < 0 or bounds < 0 or call.in_shapes[starts].count() != 1 or call.in_shapes[bounds].count() != 1
                  or call.in_shapes[y_at].count() != n):
        return False
    var times = r.keep_input(at)
    var answer = r.keep_answer()
    var q = r.keep_input(q_at) if q_at >= 0 else -1
    var words = r.keep_input(words_at) if flows else -1
    var first = r.keep_input(starts) if flows else -1
    var bound = r.keep_input(bounds) if flows else -1
    var g = r.gradient()
    ref p = r.backward
    var y = p.transpose(p.reshape(answer, [n, m]))
    var seeds = p.transpose(p.reshape(g, [n, m]))
    var theta = -1
    if q >= 0:
        theta = p.widened(p.line(q))  # (lane w1478: itself in a float32 program)
    elif len(fixed) > 0:
        theta = rule_line(p, fixed)
    var line = p.line(p.values(times, call.in_ids[at]))
    var to_times = -1
    if r.needs[at]:
        var slope = _slope_at(p, program, line, y, theta, n)
        to_times = p.reshape(p.sum(p.mul(slope, seeds), [1]), call.in_shapes[at].dims())
    var to_y = -1
    var to_q = -1
    if flows:
        r.failed = String(_STOPPED_WORDS)
        var t0 = p.reshape(p.values(first, call.in_ids[starts]), [1])
        var tb = p.reshape(p.values(bound, call.in_ids[bounds]), [1])
        var before = p.reshape(p.narrow(p.narrow(words, 0, 0, 1), 1, _FS_T, 1), [1])
        var now = p.reshape(p.narrow(p.narrow(words, 0, 1, 1), 1, _FS_T, 1), [1])
        var end = _formula(p, String("where(eq(n,o),b,a+n*where(lt(b,a),-1,1))"), [String("n"), String("o"), String("a"), String("b")],
                           [now, before, t0, tb], List[String]())[0]
        var carried = _carried(k, of_args)
        var out_at = _output_named(verify_c_function_find(String("integrate.solve_ivp")), String("y"))
        var members = _backward_members(_made(_augmented_form(k, carried, True), program), _method_of(call), options, k)
        var q0 = p.full([carried], Float32(0)) if carried > 0 else -1
        for j in range(m):  # driver-loop: over the times asked for (program building, once per binding)
            var here = p.narrow(line, 0, j, 1)
            # (a time that is the step's end: the flow over 1e-5 of the time's size, the identity to float32's precision there)
            var there = _formula(p, String("where(eq(h,e),e+0.00001*where(gt(abs(e),1),abs(e),1),e)"), [String("h"), String("e")],
                                 [here, end], List[String]())[0]
            var state = p.reshape(p.narrow(y, 0, j, 1), [n])
            var seed = p.reshape(p.narrow(seeds, 0, j, 1), [n])
            var flat = _one_interval(p, members, here, there, state, seed, q0, theta, out_at, 2 * n + carried)
            var a = p.narrow(flat, 0, n, n)
            if p.wide:
                # lane w1478 (module note IN FLOAT64): at the step's end the flow has no length: the gradient itself, exactly (the
                # integration over 1e-5 of the time's size above is the identity to float32's precision, not to float64's)
                a = p.pick(p.compare(RULE_EQ, here, end), seed, a)
            to_y = a if to_y < 0 else p.add(to_y, a)
            if of_args:
                var part = p.narrow(flat, 0, 2 * n, carried)
                if p.wide:
                    part = p.pick(p.compare(RULE_EQ, here, end), p.full([carried], Float32(0)), part)
                to_q = part if to_q < 0 else p.add(to_q, part)
        to_y = p.reshape(to_y, call.in_shapes[y_at].dims())
        if of_args:
            to_q = p.reshape(to_q, call.in_shapes[q_at].dims())
    if to_times >= 0:
        r.give(at, to_times)
    if to_y >= 0:
        r.give(y_at, to_y)
    if to_q >= 0:
        r.give(q_at, to_q)
    r.give_zero(words_at)  # (as ode_step's: the module note)
    r.give_zero(call.array(String("t_old")))
    r.refuse_answer(False, String("a state is not a finite number"))
    return True
