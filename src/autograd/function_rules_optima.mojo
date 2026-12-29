# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SOLUTIONS OF CONSTRAINED PROBLEMS AT THEIR ACTIVE SET, AND QUASI-NEWTON FORMULAS (lane w1106, 2026-12-29;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4): one statement each (autograd/function_rule_state.mojo) over linalg.solve. Where a
problem has one solution and no constraint stands between active and not, a small change of the data keeps the active set, and the
solution is that of the equations the set names:

  nnls              F the places where x > 0:  (F A'A F + I - F) x = F A' b;            rnorm = |A x - b|
  lsq_linear        F the places at no bound:  the same of b - A x_bound, x_bound at the others;   fun, cost of it
  solve_qp          D the rows whose multiplier is not 0, and the equations (l = u), b their side:
                    [[P, A' D], [D A, I - D]] (x, y) = (-q, D b)
  linprog           the n rows and bounds x meets as equations, by their normal equations;  fun = c' x
  isotonic_regression   each value is the weighted mean of the targets of its pool
  bfgs_update, sr1_update, quasi_newton_dot, quasi_newton_matrix, lbfgs_inverse_product, lbfgs_inverse_dense   their formulas

REFUSED in words: a vertex that more or fewer than n rows meet, an unknown at 0 whose multiplier is 0 too, a system that is
singular (the solution is not unique), a batch of problems, linprog's own bounds, the first update of an approximation (it is
scaled by the step) and an update that was left out.

THE COST. A backward solves one system of the problem's own size; a solver's iterations are not read. isotonic_regression holds an
(n, n) matrix of pools, for at most 4096 values.
CARE: once per node, output and set of shapes; the loop is over L-BFGS's kept pairs. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_LE, RULE_NE
from autograd.function_rule_state import RuleStatement
from autograd.function_rules_expr import rule_row

comptime OPTIMA_FIRST = 20900

comptime OPTIMUM_NAMES: StaticString = """
optimize.nnls,optimize.lsq_linear,optimize.solve_qp,optimize.linprog,optimize.isotonic_regression,isotonic.isotonic_regression
optimize.bfgs_update,optimize.sr1_update,optimize.quasi_newton_dot,optimize.quasi_newton_matrix
optimize.lbfgs_inverse_product,optimize.lbfgs_inverse_dense
"""

comptime _MOST_POOLED = 4096


def fn_optima_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return OPTIMA_FIRST if rule_row(OPTIMUM_NAMES, name, row) >= 0 else -1


def fn_optima_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if fn_optima_find(name) < 0:
        return String("")
    if name == "optimize.linprog":
        return String(". Its rule serves x and fun of one problem whose variables are at least 0, without bounds of its own")
    if name == "optimize.solve_qp":
        return String(". Its rule serves x and y of one problem")
    if name.endswith("_update"):
        return String(". Its rule serves an approximation that has been updated before (first=0), by its plain formula")
    if name.endswith("isotonic_regression"):
        return String(". Its rule serves the fit of at most 4096 targets, without y_min or y_max")
    return String(". Its rule serves the solution and the residual of one problem")


def fn_optima_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]):
    """The other outputs a statement reads: a problem's solution for its value, its multipliers or its bounds' marks for it."""
    var a = call.array("A")
    var c = call.array("c")
    if call.name == "optimize.nnls" and call.output == 1 and a >= 0 and call.in_shapes[a].ndim == 2:
        outputs.append(0)
        dims.append([call.in_shapes[a].d[1]])
    elif call.name == "optimize.lsq_linear" and (call.output == 1 or call.output == 2) and a >= 0 and call.in_shapes[a].ndim == 2:
        outputs.append(0)
        dims.append([call.in_shapes[a].d[1]])
    elif call.name == "optimize.solve_qp" and call.output == 0 and a >= 0 and call.in_shapes[a].ndim == 2:
        outputs.append(1)
        dims.append([call.in_shapes[a].d[0]])
    elif call.name == "optimize.linprog" and call.output == 1 and c >= 0 and call.in_shapes[c].ndim == 1:
        outputs.append(0)
        dims.append([call.in_shapes[c].d[0]])


def fn_optima_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if call.name == "optimize.nnls":
        return _nonnegative(call, s)
    if call.name == "optimize.lsq_linear":
        return _bounded(call, s)
    if call.name == "optimize.solve_qp":
        return _quadratic(call, s)
    if call.name == "optimize.linprog":
        return _linear(call, s)
    if call.name.endswith("isotonic_regression"):
        return _pooled(call, s)
    if call.name.startswith("optimize.lbfgs_"):
        return _kept_pairs(call, s)
    return _approximation(call, s)


# ================================================================================================ steps
def _column(mut s: RuleStatement, v: Int) raises -> Int:
    return s.p.reshape(v, [s.p.shapes[v].count(), 1])


def _across(mut s: RuleStatement, v: Int) raises -> Int:
    return s.p.reshape(v, [1, s.p.shapes[v].count()])


def _solve(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    return s.call(String("linalg.solve"), [String("a"), String("b")], [a, b], s.p.dims(b))


def _free_solution(mut s: RuleStatement, a: Int, b: Int, free: Int) raises -> Int:
    """x (n, 1) of the least squares of a x = b (m, 1) in the places where `free` (n,) is 1, 0 elsewhere."""
    var n = s.p.dim(a, 1)
    var kept = s.p.mul(a, _across(s, free))
    var turned = s.p.transpose(kept)
    var rest = s.p.sub(s.p.full([n], Float32(1)), free)
    var unit = s.p.mul(s.p.pattern(n, RULE_EQ), _across(s, rest))
    var system = s.p.add(s.p.matmul(turned, kept), unit)
    return _solve(s, system, s.p.matmul(turned, b))


# ================================================================================================ least squares under bounds
def _nonnegative(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("A"))
    var b = s.arg(String("b"))
    if a < 0 or b < 0 or s.p.rank(a) != 2 or s.p.rank(b) != 1 or call.output > 1:
        return -1
    if call.output == 1 and len(s.others) == 0:
        return -1
    var x = s.hold(s.answer if call.output == 0 else s.others[0])
    var none = s.p.number(x, Float32(0))
    var free = s.p.compare(RULE_GT, x, none)
    var right = _column(s, b)
    var made = _free_solution(s, a, right, free)
    var lost = s.p.sub(s.p.matmul(a, made), right)
    var force = s.p.line(s.p.matmul(s.p.transpose(s.hold(a)), s.hold(lost)))
    var idle = s.formula(String("eq(x,0)*eq(w,0)"), [String("x"), String("w")], [x, force])
    s.refuse(idle, String("an unknown is 0 and its multiplier is too"))
    if call.output == 0:
        return s.p.line(made)
    return s.p.sqrt(s.total(s.p.mul(lost, lost)))


def _bounded(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("A"))
    var b = s.arg(String("b"))
    if a < 0 or b < 0 or s.p.rank(a) != 2 or s.p.rank(b) != 1 or call.output > 2 or (call.output > 0 and len(s.others) == 0):
        return -1
    var n = s.p.dim(a, 1)
    var answer = s.hold(s.answer if call.output == 0 else s.others[0])
    var held = s.p.full([n], Float32(0))
    var free = s.p.full([n], Float32(1))
    for side in range(2):  # small-loop(the lower bounds, then the upper ones)
        var limit = s.arg(String("bounds_lower") if side == 0 else String("bounds_upper"))
        if limit < 0:
            continue
        if s.p.shapes[limit].count() != n and s.p.shapes[limit].count() != 1:
            return -1
        limit = s.p.line(limit)
        # (an interior method stops beside a bound, not on it; an infinite bound is met by none)
        var at = s.hold(s.formula(String("lt(abs(x-b),0.00001*(1+abs(x)))"), [String("x"), String("b")], [answer, limit]))
        held = s.p.pick(at, limit, held)
        free = s.p.pick(at, s.p.full([n], Float32(0)), free)
    var fixed = _column(s, held)
    var right = s.p.sub(_column(s, b), s.p.matmul(a, fixed))
    var x = s.p.add(_free_solution(s, a, right, free), fixed)
    if call.output == 0:
        return s.p.line(x)
    var lost = s.p.sub(s.p.matmul(a, x), _column(s, b))
    if call.output == 1:
        return s.p.line(lost)
    return s.p.scale(s.total(s.p.mul(lost, lost)), Float32(0.5))


# ================================================================================================ programs
def _quadratic(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var square = s.arg(String("P"))
    var q = s.arg(String("q"))
    var a = s.arg(String("A"))
    if square < 0 or q < 0 or s.p.rank(q) != 1 or s.p.rank(square) != 2 or call.output > 1:
        return -1
    var less = s.p.scale(_column(s, q), Float32(-1))
    if a < 0:
        return s.p.line(_solve(s, square, less)) if call.output == 0 else -1
    var lower = s.arg(String("l"))
    var upper = s.arg(String("u"))
    if s.p.rank(a) != 2 or (call.output == 0 and len(s.others) == 0):
        return -1
    var n = s.p.dim(q, 0)
    var m = s.p.dim(a, 0)
    var y = s.hold(s.answer if call.output == 1 else s.others[0])
    if lower < 0:
        lower = s.p.full([m], Float32(-1e30))
    if upper < 0:
        upper = s.p.full([m], Float32(1e30))
    if s.p.shapes[lower].count() != m or s.p.shapes[upper].count() != m:
        return -1
    var names: List[String] = [String("y"), String("l"), String("u")]
    var active = s.hold(s.formula(String("where(eq(l,u),1,where(eq(y,0),0,1))"), names, [y, lower, upper]))
    var side = s.formula(String("where(gt(y,0),u,where(lt(y,0),l,where(eq(l,u),u,0)))"), names, [y, lower, upper])
    var kept = s.p.mul(a, _column(s, active))
    var rest = s.p.sub(s.p.full([m], Float32(1)), active)
    var unit = s.p.mul(s.p.pattern(m, RULE_EQ), _across(s, rest))
    var above = s.p.join([square, s.p.transpose(kept)], 1)
    var below = s.p.join([kept, unit], 1)
    var system = s.p.join([above, below], 0)
    var right = s.p.join([less, _column(s, side)], 0)
    var both = _solve(s, system, right)
    var part = s.p.narrow(both, 0, 0, n) if call.output == 0 else s.p.narrow(both, 0, n, m)
    return s.p.line(part)


def _linear(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var c = s.arg(String("c"))
    if c < 0 or s.p.rank(c) != 1 or call.output > 1 or call.at("bounds") >= 0 or call.at("integrality") >= 0:
        return -1
    if s.arg(String("bounds")) >= 0 or s.arg(String("integrality")) >= 0 or (call.output == 1 and len(s.others) == 0):
        return -1
    var n = s.p.dim(c, 0)
    var x = s.hold(s.answer if call.output == 0 else s.others[0])
    var point = _column(s, x)
    # the variables at 0, then each row of the constraints that x meets, as equations
    var zeros = s.formula(String("lt(abs(x),0.000001)"), [String("x")], [x])
    var system = s.p.mul(s.p.pattern(n, RULE_EQ), _across(s, zeros))
    var right = s.p.full([n, 1], Float32(0))
    var met = s.total(zeros)
    for kind in range(2):  # small-loop(the inequalities, then the equations)
        var a = s.arg(String("A_ub") if kind == 0 else String("A_eq"))
        var b = s.arg(String("b_ub") if kind == 0 else String("b_eq"))
        if a < 0 and b < 0:
            continue
        if a < 0 or b < 0 or s.p.rank(a) != 2 or s.p.rank(b) != 1:
            return -1
        var limit = _column(s, b)
        var reached = s.p.matmul(a, point)
        var on = s.formula(String("lt(abs(r-b),0.000001*(1+abs(b)))"), [String("r"), String("b")], [reached, limit])
        if kind == 1:
            on = s.p.full(s.p.dims(limit), Float32(1))
        on = s.hold(on)
        met = s.p.add(met, s.total(on))
        var turned = s.p.transpose(s.p.mul(a, on))
        system = s.p.add(system, s.p.matmul(turned, a))
        right = s.p.add(right, s.p.matmul(turned, limit))
    var wanted = s.p.number(met, Float32(n))
    s.refuse(s.p.compare(RULE_NE, met, wanted), String("the solution is no corner that as many constraints as unknowns meet"))
    var made = _solve(s, system, right)
    if call.output == 0:
        return s.p.line(made)
    return s.total(s.p.mul(made, _column(s, c)))


def _pooled(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var y = s.arg(String("y"))
    var w = s.arg(String("weights"))
    if w < 0:
        w = s.arg(String("sample_weight"))
    if y < 0 or s.p.rank(y) != 1 or call.output != 0 or call.at("y_min") >= 0 or call.at("y_max") >= 0:
        return -1
    var n = s.p.dim(y, 0)
    if n > _MOST_POOLED:
        return -1
    var fit = s.hold(s.p.line(s.answer))
    var same = s.p.compare(RULE_EQ, _column(s, fit), _across(s, fit))
    var targets = _column(s, y)
    if w < 0:
        var each = s.p.sum(same, [1])
        return s.p.line(s.p.div(s.p.matmul(same, targets), each))
    var weights = _column(s, w)
    var above = s.p.matmul(same, s.p.mul(weights, targets))
    return s.p.line(s.p.div(above, s.p.matmul(same, weights)))


# ================================================================================================ quasi-Newton formulas
def _dot(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    """a' b of two columns, (1, 1)."""
    return s.p.matmul(s.p.transpose(a), b)


def _approximation(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var b = s.arg(String("matrix"))
    if b < 0 or s.p.rank(b) != 2 or call.output != 0:
        return -1
    if call.name == "optimize.quasi_newton_matrix":
        return b
    if call.name == "optimize.quasi_newton_dot":
        var p = s.arg(String("p"))
        return s.p.line(s.p.matmul(b, _column(s, p))) if p >= 0 and s.p.rank(p) == 1 else -1
    var step = s.arg(String("delta_x"))
    var change = s.arg(String("delta_grad"))
    if step < 0 or change < 0 or call.at("first") < 0 or call.whole("first", 1) != 0:
        return -1
    var inverse = call.whole("approx", 0) == 1
    var w = _column(s, step)
    var z = _column(s, change)
    if call.name == "optimize.sr1_update":
        if inverse:
            var other = w
            w = z
            z = other
        var least = call.real("min_denominator", 1e-8)
        var d = s.p.sub(z, s.p.matmul(b, w))
        var under = _dot(s, d, w)
        var sizes = s.p.mul(_dot(s, d, d), _dot(s, w, w))
        var left_out = s.formula(String("le(abs(u),e*sqrt(q))"), [String("u"), String("q"), String("e")],
                                 [under, sizes, s.constant(least)])
        s.refuse(left_out, String("the update was left out, its denominator being too small"))
        return s.p.add(b, s.p.div(s.p.matmul(d, s.p.transpose(d)), under))
    if call.text("exception_strategy", String("skip_update")) != "skip_update":
        return -1
    var curvature = _dot(s, w, z)
    var pull = s.p.matmul(b, z if inverse else w)
    var size = _dot(s, z if inverse else w, pull)
    var bound = s.p.scale(size, Float32(call.real("min_curvature", 1e-8)))
    s.refuse(s.p.compare(RULE_LE, curvature, bound), String("the step has no curvature and the update was left out"))
    if not inverse:
        var lost = s.p.div(s.p.matmul(pull, s.p.transpose(pull)), size)
        var gained = s.p.div(s.p.matmul(z, s.p.transpose(z)), curvature)
        return s.p.add(s.p.sub(b, lost), gained)
    # H + (1 + z' H z / w' z) w w' / w' z - (H z w' + w z' H) / w' z
    var row = s.p.transpose(w)
    var cross = s.p.matmul(pull, row)
    var both = s.p.div(s.p.add(cross, s.p.transpose(cross)), curvature)
    var one = s.p.number(size, Float32(1))
    var grown = s.p.div(s.p.add(one, s.p.div(size, curvature)), curvature)
    var gained = s.p.mul(s.p.matmul(w, row), grown)
    return s.p.sub(s.p.add(b, gained), both)


def _kept_pairs(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """L-BFGS's two loops over the kept pairs, from the newest to the oldest and back."""
    var steps = s.arg(String("sk"))
    var changes = s.arg(String("yk"))
    if steps < 0 or changes < 0 or s.p.rank(steps) != 2 or s.p.rank(changes) != 2 or call.output != 0:
        return -1
    var count = s.p.dim(steps, 0)
    var n = s.p.dim(steps, 1)
    var q: Int
    if call.name == "optimize.lbfgs_inverse_dense":
        q = s.p.pattern(n, RULE_EQ)
    else:
        var x = s.arg(String("x"))
        if x < 0 or s.p.rank(x) > 2 or s.p.rank(x) < 1:
            return -1
        q = x if s.p.rank(x) == 2 else _column(s, x)
    var shares = List[Int]()
    for back in range(count):  # small-loop(the kept pairs, each of which reads the one after it)
        var k = count - 1 - back
        var step = s.p.narrow(steps, 0, k, 1)
        var change = s.p.narrow(changes, 0, k, 1)
        var together = s.p.matmul(step, s.p.transpose(change))
        var share = s.p.div(s.p.matmul(step, q), together)
        shares.append(share)
        q = s.p.sub(q, s.p.matmul(s.p.transpose(change), share))
    for k in range(count):  # small-loop(as above, forward)
        var step = s.p.narrow(steps, 0, k, 1)
        var change = s.p.narrow(changes, 0, k, 1)
        var together = s.p.matmul(step, s.p.transpose(change))
        var again = s.p.div(s.p.matmul(change, q), together)
        var move = s.p.sub(shares[count - 1 - k], again)
        q = s.p.add(q, s.p.matmul(s.p.transpose(step), move))
    return q
