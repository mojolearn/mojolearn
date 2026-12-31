# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FINDERS OF optimize THAT TAKE A PROGRAM (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T5), by the
implicit rule of optimize.root, minimize and least_squares (optimize/rules_solvers.mojo), whose questions they ask: the
answer is the same point by another road, and a point does not depend on the road.

  fsolve, root_scalar, brentq, brenth, bisect, ridder, toms748, newton   F(x, t) = 0:  dx = -A^-1 B dt, [A, B] the Jacobian of the program
                                                                         in x and in the numbers t of args
  fixed_point                                                            F(x, t) = x:  the same with A - I
  fmin, fmin_powell, fmin_bfgs, fmin_cg, fmin_ncg, fmin_l_bfgs_b,        the gradient in x is 0: [A, B] the rows of x of the Hessian in
  fmin_tnc, fmin_slsqp, fmin_cobyla, fminbound, brent, golden,           (x, t); the least value moves by the gradient in t alone
  minimize_scalar, differential_evolution, dual_annealing,
  shgo, direct, brute
  leastsq                                                                J' r = 0: J_x' J and the residuals' own curvature
  approx_fprime                                                          the gradient's derivative is the Hessian (a program of one value)
  milp                                                                   its value c'x in c; the point is constant in c between two corners
  rosen_hess                                                             its formula

THE GUARD: a Newton step from the answer longer than 0.01 (1 + |x|) says that the point is no solution of its equations (it stands on a
bound, or the search stopped early), and the backward is refused in words. minimize has the rule under bounds and constraints.
REFUSED in words: constraints, a search's own path (line_search, bracket), the starts, the finders that take no args (broyden1 and its
kin: root with the method's name has args).

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_parts import FINDERS_FIRST
from autograd.function_rule_state import RuleStatement
from autograd.rule_text import rule_row
from core.native_json_value import JsonDoc, json_parse
from core.verify_c import verify_c_function_find
from optimize.rules_solvers import (
    _answers, _ask_hessian, _ask_jacobian, _asks, _made, _output_named, _program_of,
)

comptime FINDER_NAMES: StaticString = """
optimize.fsolve,optimize.root_scalar,optimize.brentq,optimize.brenth,optimize.bisect,optimize.ridder,optimize.toms748,optimize.newton,optimize.fixed_point
optimize.fmin,optimize.fmin_powell,optimize.fmin_bfgs,optimize.fmin_cg,optimize.fmin_ncg,optimize.fmin_l_bfgs_b,optimize.fmin_tnc,optimize.fmin_slsqp,optimize.fmin_cobyla
optimize.fminbound,optimize.brent,optimize.golden,optimize.minimize_scalar
optimize.differential_evolution,optimize.dual_annealing,optimize.shgo,optimize.direct,optimize.brute
optimize.leastsq,optimize.approx_fprime,optimize.milp,optimize.rosen_hess
"""

comptime _ROOTS: StaticString = """
optimize.fsolve,optimize.root_scalar,optimize.brentq,optimize.brenth,optimize.bisect,optimize.ridder,optimize.toms748,optimize.newton,optimize.fixed_point
"""

#: what the functions call the point they find and the value there
comptime _POINTS: StaticString = "x,xopt,out,xmin,xf,root,x0"
comptime _VALUES: StaticString = "fun,fopt,f,fx,fval"


def finders_find(name: String) raises -> Int:
    var row = String("")
    return FINDERS_FIRST if rule_row(FINDER_NAMES, name, row) >= 0 else -1


def finders_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "optimize.line_search" or name == "optimize.bracket":
        return String(". It answers where a search stopped, which jumps with the steps it tried: the point a minimizer ends at has a rule")
    if name == "optimize.basinhopping":
        return String(". Its program's args stand inside minimizer_kwargs, which holds no tensor: optimize.minimize from the point it found, "
                      + "with args_0, has the rule")
    if name == "optimize.check_grad":
        return String(". It answers how far a rounded difference is from a gradient: rounding has no derivative")
    if (name == "optimize.broyden1" or name == "optimize.broyden2" or name == "optimize.anderson" or name == "optimize.newton_krylov"
            or name == "optimize.linearmixing" or name == "optimize.diagbroyden" or name == "optimize.excitingmixing"):
        return String(". It takes no args, and a root does not depend on where the search began: optimize.root with method='"
                      + String(name[byte=9:]) + "' takes args and has the rule")
    if finders_find(name) < 0:
        return String("")
    if name == "optimize.milp":
        return String(". Its rule serves the value in c; the point of a program over whole numbers jumps")
    return String(". Its rule serves the point found and the value there in the numbers of args, given as a tensor (the value of args), "
                  + "for a program without constraints, at a point no bound holds: gradients with respect to whichever of args, xk and x "
                  + "it takes")


def _one_of(function: Int, names: String) raises -> Int:
    """The visible output of `function` that has one of the names listed, -1 none."""
    var start = 0
    var view = names.as_bytes()
    for i in range(len(view) + 1):  # small-loop(a handful of names)
        if i == len(view) or Int(view[i]) == ord(","):
            var at = _output_named(function, String(names[byte=start:i]))
            if at >= 0:
                return at
            start = i + 1
    return -1


def finders_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The point found, beside the value there."""
    if call.name == "optimize.approx_fprime" or call.name == "optimize.rosen_hess":
        return
    var function = verify_c_function_find(call.name)
    var point = _one_of(function, String(_POINTS))
    if point < 0 or call.output == point:
        return
    var extents = List[Int]()
    if call.name == "optimize.milp":
        var c = call.array("c")
        if c < 0:
            return
        extents.append(call.in_shapes[c].count())
    else:
        var start = call.array("x0") if call.name.startswith("optimize.fmin") else -1
        if start >= 0:
            extents.append(call.in_shapes[start].count())
        elif not (call.name == "optimize.fminbound" or call.name == "optimize.brent" or call.name == "optimize.golden"
                  or call.name == "optimize.minimize_scalar"):
            return  # (how many variables a box has is no shape here: the point itself has the rule)
    outputs.append(point)
    dims.append(extents^)


def finders_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if call.name == "optimize.rosen_hess":
        return _rosen(call, s)
    var function = verify_c_function_find(call.name)
    if call.name == "optimize.milp":
        var c = s.arg(String("c"))
        if c < 0 or len(s.others) != 1 or call.output != _one_of(function, String(_VALUES)):
            return -1
        var point = s.p.line(s.others[0])
        return s.total(s.p.mul(s.p.line(c), point))
    if call.arguments.byte_length() == 0:
        return -1
    var doc = JsonDoc()
    var root = json_parse(doc, List[UInt8](call.arguments.as_bytes()))
    var program = String("")
    for k in range(3):  # small-loop(what the functions call their program)
        var key = String("func") if k == 0 else (String("fun") if k == 1 else String("f"))
        if program.byte_length() == 0:
            program = _program_of(doc, root, key)
    if program.byte_length() == 0:
        return -1
    var theta = s.arg(String("args"))
    if call.name == "optimize.approx_fprime":
        return _slopes(call, s, program, theta)
    if theta < 0 or _constrained(call, s):
        return -1  # (nothing else moves the answer)
    var where_ = _one_of(function, String(_POINTS))
    var asked_value = call.output != where_
    var known = s.answer
    if asked_value:
        if len(s.others) != 1 or call.output != _one_of(function, String(_VALUES)):
            return -1
        known = s.others[0]
    var x = s.p.line(known)
    var line = s.p.line(theta)
    var n = s.p.dim(x, 0)
    var k = s.p.dim(line, 0)
    var held = s.hold(line)
    var both = s.p.join([x, held], 0)
    var step = s.p.reshape(s.p.sub(line, held), [k, 1])
    var asks = _asks()
    var row = String("")
    if rule_row(_ROOTS, call.name, row) >= 0:
        if asked_value or (call.name == "optimize.newton" and n > 1):
            return -1
        var asked = _ask_jacobian(s.p, _made(String(""), program), both, -1)
        var table = s.p.output(asked, asks.jac, [n, n + k])
        var value = s.p.reshape(s.p.output(asked, asks.fun, [n]), [n, 1])
        var a = s.p.narrow(table, 1, 0, n)
        if call.name == "optimize.fixed_point":
            a = s.p.sub(a, s.p.pattern(n, RULE_EQ))
            value = s.p.sub(value, s.p.reshape(x, [n, 1]))
        return _moved(call, s, x, a, value, s.p.matmul(s.p.narrow(table, 1, n, k), step))
    if call.name == "optimize.leastsq":
        var m = _answers(program)
        if m < 1 or asked_value:
            return -1
        var asked = _ask_jacobian(s.p, _made(String(""), program), both, -1)
        var table = s.p.output(asked, asks.jac, [m, n + k])
        var rest = s.p.output(asked, asks.fun, [m])
        var curved = _ask_hessian(s.p, _made(String("dot"), program), both, rest)
        var bend = s.p.narrow(s.p.output(curved, asks.hess, [n + k, n + k]), 0, 0, n)
        var turned = s.p.transpose(s.p.narrow(table, 1, 0, n))
        var whole = s.p.add(s.p.matmul(turned, table), bend)
        var pull = s.p.matmul(turned, s.p.reshape(rest, [m, 1]))
        return _moved(call, s, x, s.p.narrow(whole, 1, 0, n), pull, s.p.matmul(s.p.narrow(whole, 1, n, k), step))
    var asked = _ask_hessian(s.p, _made(String(""), program), both, -1)
    var slope = s.p.reshape(s.p.output(asked, asks.gradient, [n + k]), [n + k, 1])
    var table = s.p.narrow(s.p.output(asked, asks.hess, [n + k, n + k]), 0, 0, n)
    var a = s.p.narrow(table, 1, 0, n)
    var pull = s.p.narrow(slope, 0, 0, n)
    if asked_value:
        _settled(s, x, a, pull)
        var rise = s.p.matmul(s.p.transpose(s.p.narrow(slope, 0, n, k)), step)
        return s.p.add(s.p.reshape(s.answer, [1, 1]), rise)
    return _moved(call, s, x, a, pull, s.p.matmul(s.p.narrow(table, 1, n, k), step))


def _constrained(call: RuleCall, s: RuleStatement) -> Bool:
    """Whether the call names a constraint (a program or rows of its own)."""
    var names: List[String] = [String("eqcons"), String("f_eqcons"), String("ieqcons"), String("f_ieqcons"), String("cons"),
                               String("constraints_fun")]
    for k in range(len(names)):  # small-loop(six names)
        if call.at(names[k]) >= 0 or s.arg(names[k]) >= 0:
            return True
    return False


def _settled(mut s: RuleStatement, x: Int, a: Int, value: Int) raises:
    """Refuses where a Newton step from x is long: x is no solution of its equations."""
    if s.side == 0:
        return
    var n = s.p.dim(a, 0)
    var move = s.p.line(s.call(String("linalg.solve"), [String("a"), String("b")], [a, value], [n, 1]))
    var far = s.formula(String("gt(abs(m),0.01*(1+abs(x)))"), [String("m"), String("x")], [move, x])
    s.refuse(far, String("the point found does not solve its equations: a bound holds it, or the search stopped before it"))


def _moved(call: RuleCall, mut s: RuleStatement, x: Int, a: Int, value: Int, push: Int) raises -> Int:
    """x - A^-1 push, A and `value` (what is 0 at a solution) held."""
    var n = s.p.dim(a, 0)
    _settled(s, x, a, value)
    var move = s.call(String("linalg.solve"), [String("a"), String("b")], [a, push], [n, 1])
    return s.p.reshape(s.p.sub(x, s.p.line(move)), call.out_shape.dims())


def _slopes(call: RuleCall, mut s: RuleStatement, program: String, theta: Int) raises -> Int:
    """The gradient of a program of one value at xk: it moves by the Hessian's rows of xk."""
    var at = s.arg(String("xk"))
    if at < 0 or call.output != 0 or _answers(program) != 1 or (theta < 0 and call.at("args") >= 0):
        return -1
    var line = s.p.line(at)
    var n = s.p.dim(line, 0)
    if theta >= 0:
        line = s.p.join([line, s.p.line(theta)], 0)
    var held = s.hold(line)
    var count = s.p.dim(line, 0)
    var asks = _asks()
    var asked = _ask_hessian(s.p, _made(String(""), program), held, -1)
    var table = s.p.narrow(s.p.output(asked, asks.hess, [count, count]), 0, 0, n)
    var step = s.p.reshape(s.p.sub(line, held), [count, 1])
    return s.p.add(s.p.reshape(s.answer, [n, 1]), s.p.matmul(table, step))


def _rosen(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """On the diagonal 1200 x_i^2 - 400 x_(i+1) + 2 (i below the last) and 200 (i above the first); beside it -400 x_i."""
    var x = s.arg(String("x"))
    if x < 0 or call.output != 0 or s.p.rank(x) != 1 or s.p.dim(x, 0) < 2:
        return -1
    var n = s.p.dim(x, 0)
    var early = s.p.narrow(x, 0, 0, n - 1)
    var late = s.p.narrow(x, 0, 1, n - 1)
    var first = s.formula(String("1200*x*x-400*y+2"), [String("x"), String("y")], [early, late])
    var ends = s.p.add(s.p.pad(first, 0, 0, 1), s.p.pad(s.p.full([n - 1], Float32(200)), 0, 1, 0))
    var diagonal = s.p.mul(s.p.pattern(n, RULE_EQ), s.p.reshape(ends, [n, 1]))
    var beside = s.p.scale(s.p.reshape(s.p.pad(early, 0, 0, 1), [n, 1]), Float32(-400))
    var above = s.p.pad(s.p.mul(s.p.pattern(n - 1, RULE_EQ), s.p.narrow(beside, 0, 0, n - 1)), 1, 1, 0)
    var upper = s.p.pad(above, 0, 0, 1)
    return s.p.add(diagonal, s.p.add(upper, s.p.transpose(upper)))
