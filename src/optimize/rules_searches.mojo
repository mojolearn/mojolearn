# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE A SEARCH STOPPED, AND A MATCHING'S VALUE, AS THEIR OWN FORMULAS, over autograd/function_rule_state.mojo; answered by
optimize/rule_rows_optimize.mojo:

  optimize.bracket               the three points and their values in xa, xb and the numbers of args (optimize/scalar_body.mojo
                                 `opt_bracket`)
  optimize.line_search           the step, the values and the gradient there in xk, pk, gfk, the two values it is given and args
                                 (optimize/min_methods_body.mojo `opt_wolfe`)
  optimize.quadratic_assignment  fun = sum over i, j of A[i, j] B[p_i, p_j] in A and B, the pairs p standing

A SEARCH IS A CHAIN OF TRIALS: each trial's place is a formula of the places and values before it (a golden step, the vertex of a
parabola, the minimum of a cubic), and which formula is a decision. The call's record says how many evaluations it made
(`RuleCall.extent`), and the chain is written again for that many, every decision taken on numbers no gradient passes: the derivative
is the one of the formulas that were used, between two counts of steps. A trial's value moves with its place by the program's slope and
with args by the program's own gradient there; a trial's slope along pk by the program's second derivatives.

THE CHECK: where the chain written again does not end where the search did, to 0.002 of each value, the backward is refused in words.

CARE: once per node, output and set of shapes and count of evaluations. The backward evaluates the program's derivatives at each trial
again (a bracket: two trials a step). State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_rows import wants_only
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_beside, stated_checked
from autograd.function_rule_steps import _index
from core.native_json_value import JsonDoc, json_parse
from core.verify_c import verify_c_function_find
from optimize.rules_solvers import (
    _answers, _Asks, _ask_hessian, _ask_jacobian, _asks, _made, _output_named, _program_of,
)

comptime SEARCHES_RULE = 22314
comptime MATCHING_RULE = 22315

#: the most evaluations of a search whose chain is written again
comptime _MOST_TRIALS = 64
comptime _GOLD = 1.618034
comptime _FAR = 1e30


def searches_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if name == "optimize.quadratic_assignment":
        return MATCHING_RULE
    return SEARCHES_RULE if name == "optimize.bracket" or name == "optimize.line_search" else -1


def searches_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "optimize.bracket":
        return String(". Its rule serves xa, xb, grow_limit and args, each given as a tensor, for a search of at most 64 evaluations: the "
                      + "derivative of the steps it took")
    if name == "optimize.line_search":
        return String(". Its rule serves xk, pk, gfk, old_fval, old_old_fval, amax and args, the numbers given as tensors, for a search of "
                      + "at most 64 evaluations that found a step: the derivative of the steps it took; c1 and c2 decide which step is taken")
    if name == "optimize.quadratic_assignment":
        return String(". Its rule serves A and B, for the value fun; which nodes are matched is a decision, and a start or a match given "
                      + "beforehand only leads to it")
    return String("")


def searches_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The pairs beside the value of a matching."""
    if call.name == "optimize.quadratic_assignment" and call.output == 1 and call.array("A") >= 0:
        var table = call.in_shapes[call.array("A")]
        if table.ndim == 2:
            outputs = [STATED_WHOLE]
            dims = [[table.d[0]]]


def searches_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The formula of the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if call.name == "optimize.quadratic_assignment":
        return _matched(call, s)
    if call.extent < 1 or call.extent > _MOST_TRIALS or call.arguments.byte_length() == 0:
        return -1
    var doc = JsonDoc()
    var root = json_parse(doc, List[UInt8](call.arguments.as_bytes()))
    var program = _program_of(doc, root, String("func") if call.name == "optimize.bracket" else String("f"))
    if program.byte_length() == 0 or _answers(program) != 1:
        return -1
    if call.at("args") >= 0 and s.arg(String("args")) < 0:
        return -1  # (numbers of the call: the program is asked with a tensor's)
    return _bracket(call, s, program) if call.name == "optimize.bracket" else _line(call, s, program)


def _matched(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("A"))
    var b = s.arg(String("B"))
    if a < 0 or b < 0 or call.output != 1 or len(s.others) != 1 or s.p.rank(a) != 2 or s.p.rank(b) != 2:
        return -1
    if not wants_only(s, [String("A"), String("B")]):
        return -1
    var n = s.p.dim(a, 0)
    if s.p.dim(a, 1) != n or s.p.dim(b, 0) != n or s.p.dim(b, 1) != n:
        return -1
    var pairs = s.p.line(s.others[0])
    var turned = _index(s.p, b, [s.p.reshape(pairs, [n, 1]), s.p.reshape(pairs, [1, n])], [n, n])
    var made = s.total(s.p.mul(a, turned))
    stated_checked(s, made, s.answer)
    return stated_beside(s, made)


# ================================================================================================ steps
def _one(mut s: RuleStatement, v: Int) raises -> Int:
    return s.p.reshape(v, [1])


def _scalar(call: RuleCall, mut s: RuleStatement, name: String, default: Float64) raises -> Int:
    """Setting `name`, a tensor's or the call's, as an array of one."""
    return _one(s, s.number_or(call, name, default))


def _trial(call: RuleCall, mut s: RuleStatement, program: String, asks: _Asks, x: Int, theta: Int) raises -> Int:
    """The program's one value at the point x [1], moving with x and with theta."""
    var held = s.hold(x)
    var count = 1
    if theta >= 0:
        count += s.p.dim(theta, 0)
        held = s.p.join([held, s.hold(theta)], 0)
    var asked = _ask_jacobian(s.p, _made(String(""), program), held, -1)
    var value = s.p.output(asked, asks.fun, [1])
    var slopes = s.p.output(asked, asks.jac, [1, count])
    var made = s.along(value, x, s.p.reshape(s.p.narrow(slopes, 1, 0, 1), [1]))
    if theta >= 0:
        var step = s.p.reshape(s.p.sub(theta, s.hold(theta)), [count - 1, 1])
        made = s.p.add(made, _one(s, s.p.matmul(s.p.narrow(slopes, 1, 1, count - 1), step)))
    return made


def _test(mut s: RuleStatement, text: String, names: List[String], values: List[Int]) raises -> Int:
    """A decision: 1 or 0, on numbers no gradient passes."""
    return s.hold(s.formula(text, names, values))


# ================================================================================================ the bracket
def _bracket(call: RuleCall, mut s: RuleStatement, program: String) raises -> Int:
    # (one of these that an end does not move with is a true 0 of the steps taken; every other argument is refused)
    if call.output > 5 or not wants_only(s, [String("xa"), String("xb"), String("grow_limit"), String("args")]):
        return -1
    var asks = _asks()
    var theta = s.arg(String("args"))
    if theta >= 0:
        theta = s.p.line(theta)
    var grow = _scalar(call, s, String("grow_limit"), 110.0)
    var first = _scalar(call, s, String("xa"), 0.0)
    var second = _scalar(call, s, String("xb"), 1.0)
    var f_first = _trial(call, s, program, asks, first, theta)
    var f_second = _trial(call, s, program, asks, second, theta)
    # downhill from a to b
    var turned = _test(s, String("lt(a,b)"), [String("a"), String("b")], [f_first, f_second])
    var xa = s.p.pick(turned, second, first)
    var xb = s.p.pick(turned, first, second)
    var fa = s.p.pick(turned, f_second, f_first)
    var fb = s.p.pick(turned, f_first, f_second)
    var gold = String("b+") + String(_GOLD) + "*(b-a)"
    var xc = s.formula(gold, [String("a"), String("b")], [xa, xb])
    var fc = _trial(call, s, program, asks, xc, theta)
    var alive = s.p.full([1], Float32(1))
    var points: List[String] = [String("a"), String("b"), String("c"), String("p"), String("q"), String("r"), String("l")]
    for _ in range(call.extent - 3):  # small-loop(the search's steps: at most as many as its evaluations)
        var live = _test(s, String("l*lt(r,q)"), points, [xa, xb, xc, fa, fb, fc, alive])
        # the vertex of the parabola through the three points; the farthest a step may go
        var vertex = s.formula(String("P=(b-a)*(q-r); Q=(b-c)*(q-p); V=Q-P; D=2*where(lt(abs(V),1e-21),1e-21,V); ")
                               + "where(l,b-((b-c)*Q-(b-a)*P)/D,b)", points, [xa, xb, xc, fa, fb, fc, live])
        var limit = s.formula(String("b+g*(c-b)"), [String("b"), String("c"), String("g")], [xb, xc, grow])
        var onward = s.formula(gold, [String("a"), String("b")], [xb, xc])
        var order: List[String] = [String("w"), String("b"), String("c"), String("m")]
        var places: List[Int] = [vertex, xb, xc, limit]
        var inside = _test(s, String("gt(gt(w,c)*lt(w,b)+gt(w,b)*lt(w,c),0)"), order, places)
        var beyond = _test(s, String("gt(ge(w,m)*ge(m,c)+le(w,m)*le(m,c),0)"), order, places)
        var between = _test(s, String("gt(gt(w,m)*lt(w,c)+gt(w,c)*lt(w,m),0)"), order, places)
        var none = s.p.full([1], Float32(0))
        beyond = s.hold(s.p.pick(inside, none, beyond))
        between = s.hold(s.p.pick(s.p.add(inside, beyond), none, between))
        var w = s.p.pick(s.p.add(inside, between), vertex, s.p.pick(beyond, limit, onward))
        w = s.p.pick(live, w, xb)
        var fw = _trial(call, s, program, asks, w, theta)
        var seen: List[String] = [String("i"), String("w"), String("q"), String("r"), String("l")]
        var values: List[Int] = [inside, fw, fb, fc, live]
        var ends_low = _test(s, String("l*i*lt(w,r)"), seen, values)            # (w is the lowest: a = b, b = w)
        var ends_high = _test(s, String("l*i*ge(w,r)*gt(w,q)"), seen, values)   # (w is above b: c = w)
        var again = _test(s, String("l*i*ge(w,r)*le(w,q)"), seen, values)       # (the parabola was no use: a golden step)
        values[0] = between
        var past = _test(s, String("l*i*lt(w,r)"), seen, values)                # (still falling: shift, then a golden step)
        # the second evaluation of a step that has one
        var farther = s.formula(gold, [String("a"), String("b")], [xc, w])
        var v = s.p.pick(again, onward, s.p.pick(past, farther, w))
        var fv = _trial(call, s, program, asks, v, theta)
        # (each new point from the old ones, the five ways in turn: a step that is not live moves nothing)
        var next_a = s.p.pick(past, xc, xb)
        var next_b = s.p.pick(past, w, xc)
        var next_c = v
        var value_a = s.p.pick(past, fc, fb)
        var value_b = s.p.pick(past, fw, fc)
        var value_c = s.p.pick(s.p.add(again, past), fv, fw)
        next_a = s.p.pick(ends_high, xa, next_a)
        next_b = s.p.pick(ends_low, w, s.p.pick(ends_high, xb, next_b))
        next_c = s.p.pick(ends_low, xc, s.p.pick(ends_high, w, next_c))
        value_a = s.p.pick(ends_high, fa, value_a)
        value_b = s.p.pick(ends_low, fw, s.p.pick(ends_high, fb, value_b))
        value_c = s.p.pick(ends_low, fc, s.p.pick(ends_high, fw, value_c))
        xa = s.p.pick(live, next_a, xa)
        fa = s.p.pick(live, value_a, fa)
        xb = s.p.pick(live, next_b, xb)
        fb = s.p.pick(live, value_b, fb)
        xc = s.p.pick(live, next_c, xc)
        fc = s.p.pick(live, value_c, fc)
        alive = s.hold(s.formula(String("l*(1-e)*(1-h)"), [String("l"), String("e"), String("h")], [live, ends_low, ends_high]))
    var ends: List[Int] = [xa, xb, xc, fa, fb, fc]
    var made = ends[call.output]
    stated_checked(s, made, s.answer)
    return stated_beside(s, made)


# ================================================================================================ the line search
def _line(call: RuleCall, mut s: RuleStatement, program: String) raises -> Int:
    var x = s.arg(String("xk"))
    var p = s.arg(String("pk"))
    if x < 0 or p < 0 or call.output == 1 or call.output == 2 or call.output > 5:
        return -1
    var served: List[String] = [String("xk"), String("pk"), String("gfk"), String("old_fval"), String("old_old_fval"), String("amax"),
                                String("args")]
    if not wants_only(s, served):
        return -1  # (c1 and c2 decide; one of those served that an answer does not move with is a true 0 of the steps taken)
    x = s.p.line(x)
    p = s.p.line(p)
    var n = s.p.dim(x, 0)
    if s.p.dim(p, 0) != n:
        return -1
    var theta = s.arg(String("args"))
    if theta >= 0:
        theta = s.p.line(theta)
    var asks = _asks()
    var fun_at = _output_named(verify_c_function_find(String("optimize.minimize")), String("fun"))
    if fun_at < 0:
        return -1
    var gives_value = s.arg(String("old_fval")) >= 0 or call.at("old_fval") >= 0
    var gives_older = s.arg(String("old_old_fval")) >= 0 or call.at("old_old_fval") >= 0
    var trials = call.extent - (0 if gives_value else 1)
    if trials < 1:
        return -1
    var f0 = -1
    var g0 = _slope_at(call, s, program, asks, fun_at, x, theta, f0)
    if gives_value:
        f0 = _scalar(call, s, String("old_fval"), 0.0)
    if s.arg(String("gfk")) >= 0:
        g0 = s.p.line(s.arg(String("gfk")))
    if call.output == 4:
        stated_checked(s, f0, s.answer)
        return stated_beside(s, f0)
    var d0 = _dot(s, g0, p)
    # the first trial: 1, or the step an earlier value foretells
    var a = s.p.full([1], Float32(1))
    if gives_older:
        a = s.formula(String("A=2.02*(f-o)/d; N=abs(f-o); where(le(N,2.384185791015625e-07*abs(f)),1,where(gt(A,0),where(lt(A,1),A,1),1))"),
                      [String("f"), String("o"), String("d")], [f0, _scalar(call, s, String("old_old_fval"), 0.0), d0])
    var most = _scalar(call, s, String("amax"), _FAR)
    a = s.formula(String("where(lt(m,a),m,a)"), [String("a"), String("m")], [a, most])
    var c1 = _scalar(call, s, String("c1"), 0.0001)
    # the interval: its low end (place, value, slope), its high end, and the point left behind
    var none = s.p.full([1], Float32(0))
    var low = none
    var f_low = f0
    var d_low = d0
    var high = none
    var f_high = f0
    var left = none
    var f_left = f0
    var zooming = none
    var stepped = none
    var f_here = f0
    var g_here = g0
    for k in range(trials):  # small-loop(the search's trials: the count the call answered)
        var at = s.p.add(x, s.p.mul(a, p))
        g_here = _slope_at(call, s, program, asks, fun_at, at, theta, f_here)
        if k == trials - 1:
            break  # (this trial was taken)
        var d_here = _dot(s, g_here, p)
        var names: List[String] = [String("f"), String("z"), String("a"), String("d"), String("c")]
        var falls = _test(s, String("le(f,z+c*a*d+2.384185791015625e-07*abs(z))"), names, [f_here, f0, a, d0, c1])
        var seen: List[String] = [String("f"), String("l"), String("o"), String("z"), String("n"), String("d"), String("h"), String("b")]
        var values: List[Int] = [f_here, f_low, falls, zooming, stepped, d_here, high, low]
        # zooming: the trial is the new high end, or the new low end with the high end kept or turned
        var up = _test(s, String("z*where(o,ge(f,l),1)"), seen, values)
        var turns = _test(s, String("z*where(o,lt(f,l),0)*ge(d*(h-b),0)"), seen, values)
        var keeps = _test(s, String("z*where(o,lt(f,l),0)*lt(d*(h-b),0)"), seen, values)
        # stepping out: the trial closes the interval, turns it, or doubles the step
        var closes = _test(s, String("(1-z)*where(o,n*ge(f,l),1)"), seen, values)
        var passes = _test(s, String("(1-z)*where(o,1-n*ge(f,l),0)*ge(d,0)"), seen, values)
        var goes = _test(s, String("(1-z)*where(o,1-n*ge(f,l),0)*lt(d,0)"), seen, values)
        var cubic = zooming
        var next_left = s.p.pick(s.p.add(up, turns), high, s.p.pick(keeps, low, left))
        var next_f_left = s.p.pick(s.p.add(up, turns), f_high, s.p.pick(keeps, f_low, f_left))
        var next_high = s.p.pick(s.p.add(up, closes), a, s.p.pick(s.p.add(turns, passes), low, high))
        var next_f_high = s.p.pick(s.p.add(up, closes), f_here, s.p.pick(s.p.add(turns, passes), f_low, f_high))
        var moves = s.hold(s.p.add(s.p.add(turns, keeps), s.p.add(passes, goes)))
        left = next_left
        f_left = next_f_left
        high = next_high
        f_high = next_f_high
        low = s.p.pick(moves, a, low)
        f_low = s.p.pick(moves, f_here, f_low)
        d_low = s.p.pick(moves, d_here, d_low)
        stepped = s.hold(s.p.pick(goes, s.p.full([1], Float32(1)), stepped))
        zooming = s.hold(s.p.pick(goes, none, s.p.full([1], Float32(1))))
        var inner = _interpolated(s, low, f_low, d_low, high, f_high, left, f_left, cubic, goes)
        var doubled = s.formula(String("where(lt(m,2*a),m,2*a)"), [String("a"), String("m")], [a, most])
        a = s.p.pick(goes, doubled, inner)
    if call.output == 5:
        stated_checked(s, g_here, s.answer)
        return stated_beside(s, g_here)
    var made = a if call.output == 0 else f_here
    stated_checked(s, made, s.answer)
    return stated_beside(s, made)


def _dot(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    return s.total(s.p.mul(a, b))


def _slope_at(call: RuleCall, mut s: RuleStatement, program: String, asks: _Asks, fun_at: Int, x: Int, theta: Int,
              mut value: Int) raises -> Int:
    """The program's gradient in the variables at the point x (n), moving with x and theta by its second derivatives; `value`: the
    program's value there, moving by its first."""
    var n = s.p.dim(x, 0)
    var count = n
    var line = x
    if theta >= 0:
        count += s.p.dim(theta, 0)
        line = s.p.join([x, theta], 0)
    var held = s.hold(line)
    var step = s.p.reshape(s.p.sub(line, held), [count, 1])
    var asked = _ask_hessian(s.p, _made(String(""), program), held, -1)
    var slope = s.p.output(asked, asks.gradient, [count])
    var bend = s.p.output(asked, asks.hess, [count, count])
    var level = _one(s, s.p.output(asked, fun_at, List[Int]()))
    value = s.p.add(level, _one(s, s.p.matmul(s.p.reshape(slope, [1, count]), step)))
    return s.p.add(s.p.narrow(slope, 0, 0, n), s.p.reshape(s.p.matmul(s.p.narrow(bend, 0, 0, n), step), [n]))


def _interpolated(mut s: RuleStatement, a: Int, fa: Int, da: Int, b: Int, fb: Int, c: Int, fc: Int, cubic: Int, idle: Int) raises -> Int:
    """optimize/min_methods_body.mojo `_interpolate`: the minimum of the cubic through a with its slope, b and c where it lies well
    inside, else of the parabola, else the middle. `idle`: a step that does not read it, whose numbers are put aside."""
    var one = s.p.full([1], Float32(1))
    var h = s.p.pick(idle, one, s.p.sub(b, a))
    var names: List[String] = [String("h"), String("s"), String("p"), String("q"), String("r"), String("u")]
    var given: List[Int] = [h, s.p.mul(da, h), fa, fb, fc, s.p.div(s.p.sub(c, a), h)]
    var head = String("F=q-p-s; G=r-p-s*u; D=u*u*(1-u); O=eq(D,0); E=where(O,1,D); A=(u*u*F-G)/E; B=(G-u*u*u*F)/E; R=B*B-3*A*s; "
                      + "K=ge(R,0)*(1-O)*(1-eq(A,0)); ")
    var good = s.p.mul(cubic, s.p.sub(one, idle))
    var inside = s.hold(s.formula(head + "T=(sqrt(where(K,R,1))-B)/(3*where(K,A,1)); K*ge(T,0.2)*le(T,0.8)", names, given))
    var third = s.hold(s.p.mul(good, inside))
    var t = s.formula(head + "(sqrt(where(gt(K,0),where(gt(R,0),R,1),1))-B)/(3*where(K,A,1))", names, given)
    var vertex = s.formula(String("F=q-p-s; where(eq(F,0),-1,0-s/(2*where(eq(F,0),1,F)))"),
                           [String("s"), String("p"), String("q")], [given[1], fa, fb])
    var second = _test(s, String("ge(v,0.1)*le(v,0.9)"), [String("v")], [vertex])
    var part = s.p.pick(third, t, s.p.pick(second, vertex, s.p.full([1], Float32(0.5))))
    return s.p.add(a, s.p.mul(part, h))
