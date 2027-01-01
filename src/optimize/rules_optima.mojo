# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SOLUTIONS OF CONSTRAINED PROBLEMS AT THEIR ACTIVE SET, AND QUASI-NEWTON FORMULAS (lane w1106, 2026-12-29;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4): one statement each (autograd/function_rule_state.mojo) over linalg.solve. Where a
problem has one solution and no constraint stands between active and not, a small change of the data keeps the active set, and the
solution is that of the equations the set names:

  nnls              F the places where x > 0:  (F A'A F + I - F) x = F A' b;            rnorm = |A x - b|
  lsq_linear        F the places at no bound:  the same of b - A x_bound, x_bound at the others;   fun, cost of it
  solve_qp          D the rows its polish took as equations, and the equations (l = u), b their side:
                    [[P, A' D], [D A, I - D]] (x, y) = (-q, D b)
  linprog           the n rows and bounds x meets as equations, by their normal equations;  fun = c' x;  a batch: each problem's
  quadratic_assignment   fun alone, the sum of A[i, j] B[p(i), p(j)] at the pairs p it took (its output col_ind)
(isotonic_regression, whose table is the linear models': x_linear/rules_isotonic.mojo, lane w1110b)

THE ACTIVE SET IS THE SOLVER'S OWN RECORD, NEVER A TOLERANCE ON THE ANSWER (audit w1106a): a gradient's branch is decided by
exact words the solver wrote, so in `identical` it is the same decision on every column and on the host.
  nnls         x > 0: Lawson and Hanson's method writes an exact 0 at every place of its zero set
  lsq_linear   its output active_mask (whole numbers -1, 0, 1)
  solve_qp     its output status_polish (a whole number) and the exact zeros its polish writes in y; without polish=True the
               backward is refused in words (ADMM's multipliers of rows that are not active are small, not 0)
  linprog      lower_residual or upper_residual exactly 0 (a variable outside the basis is written as its bound), an inequality's marginal not 0
               (a price of the optimal basis); a set that is not n constraints, or does not give the answer, is refused
Read as other outputs of the same call (`fn_optima_outputs`): nothing is computed for a call that asks no gradient.
  bfgs_update, sr1_update, quasi_newton_dot, quasi_newton_matrix, lbfgs_inverse_product, lbfgs_inverse_dense   their formulas

REFUSED in words: a vertex that more or fewer than n rows meet, an unknown at 0 whose multiplier is 0 too, a system that is
singular (the solution is not unique), a batch of problems of any function but linprog, the first update of an approximation
(it is scaled by the step) and an update that was left out.

THE COST. A backward solves one system of the problem's own size; a solver's iterations are not read.
CARE: once per node, output and set of shapes; the loop is over L-BFGS's kept pairs. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_LE, RULE_LT, RULE_NE
from autograd.function_rule_state import RuleStatement, STATED_WHOLE
from autograd.function_rule_steps import _index, _spread
from autograd.rule_text import rule_row

comptime OPTIMA_FIRST = 20900

comptime OPTIMUM_NAMES: StaticString = """
optimize.nnls,optimize.lsq_linear,optimize.solve_qp,optimize.linprog
optimize.bfgs_update,optimize.sr1_update,optimize.quasi_newton_dot,optimize.quasi_newton_matrix
optimize.lbfgs_inverse_product,optimize.lbfgs_inverse_dense,optimize.quadratic_assignment
"""

# the places of the solvers' records among their functions' outputs (core/schema/functions/optimize_tools.json lsq_linear;
# optimize.json solve_qp and linprog), and solve_qp's status_polish words (optimize/words.mojo QP_POLISH_*)
comptime _LSQ_ACTIVE_MASK = 4
comptime _QP_STATUS_POLISH = 9
comptime _LP_INEQLIN_MARGINALS = 8
comptime _LP_LOWER_RESIDUAL = 10
comptime _LP_UPPER_RESIDUAL = 12


def fn_optima_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return OPTIMA_FIRST if rule_row(OPTIMUM_NAMES, name, row) >= 0 else -1


def fn_optima_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if fn_optima_find(name) < 0:
        return String("")
    if name == "optimize.linprog":
        return String(". Its rule serves x and fun of one problem or of a batch, by every method but 'pdlp' and without integrality, "
                      + "with respect to whichever of c, A_ub, b_ub, A_eq, b_eq and bounds it takes")
    if name == "optimize.quadratic_assignment":
        return String(". Its rule serves fun, the pairs taken standing, with respect to A and B")
    if name == "optimize.solve_qp":
        return String(". Its rule serves x and y of one problem solved with polish=True, whose polish records the active rows, with "
                      + "respect to whichever of P, q, A, l and u it takes")
    if name.endswith("_update"):
        return String(". Its rule serves an approximation that has been updated before (first=0), by its plain formula: gradients with "
                      + "respect to whichever of matrix, delta_x and delta_grad it takes")
    if name.startswith("optimize.quasi_newton_") or name.startswith("optimize.lbfgs_"):
        return String(". Its rule is its formula, with respect to whichever of matrix, p, sk, yk and x it takes")
    return String(". Its rule serves the solution and the residual of one problem, with respect to whichever of A, b, bounds_lower and "
                  + "bounds_upper it takes")


def _records_vertex(call: RuleCall) -> Bool:
    """linprog ran a method that answers a vertex and its bounds' residuals: every one but 'pdlp' (which answers neither)."""
    return call.text("method", String("highs")) != "pdlp"


def fn_optima_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]):
    """The other outputs a statement reads: a problem's solution for its value, and THE SOLVER'S OWN RECORD OF ITS ACTIVE SET
    (module note): lsq_linear's active_mask, solve_qp's multipliers and status_polish, linprog's lower_residual and
    ineqlin_marginals. The numbers are the outputs' places in the functions' schemas."""
    var a = call.array("A")
    var c = call.array("c")
    if call.name == "optimize.nnls" and call.output == 1 and a >= 0 and call.in_shapes[a].ndim == 2:
        outputs.append(0)
        dims.append([call.in_shapes[a].d[1]])
    elif call.name == "optimize.quadratic_assignment" and call.output == 1 and a >= 0 and call.in_shapes[a].ndim == 2:
        outputs.append(STATED_WHOLE)  # (col_ind)
        dims.append([call.in_shapes[a].d[0]])
    elif call.name == "optimize.lsq_linear" and call.output <= 2 and a >= 0 and call.in_shapes[a].ndim == 2:
        outputs.append(STATED_WHOLE + _LSQ_ACTIVE_MASK)
        dims.append([call.in_shapes[a].d[1]])
    elif call.name == "optimize.solve_qp" and call.output <= 1 and a >= 0 and call.in_shapes[a].ndim == 2:
        if call.output == 0:
            outputs.append(1)
            dims.append([call.in_shapes[a].d[0]])
        outputs.append(STATED_WHOLE + _QP_STATUS_POLISH)
        dims.append(List[Int]())
    elif (call.name == "optimize.linprog" and call.output <= 1 and c >= 0 and call.in_shapes[c].ndim >= 1
          and _records_vertex(call)):
        var each = _program_lead(call)
        each.append(call.in_shapes[c].d[call.in_shapes[c].ndim - 1])
        if call.output == 1:
            outputs.append(0)
            dims.append(each.copy())
        outputs.append(_LP_LOWER_RESIDUAL)
        dims.append(each.copy())
        var rows = call.array("A_ub")
        if rows >= 0 and call.in_shapes[rows].ndim >= 2:
            var prices = _program_lead(call)
            prices.append(call.in_shapes[rows].d[call.in_shapes[rows].ndim - 2])
            outputs.append(_LP_INEQLIN_MARGINALS)
            dims.append(prices^)
        if call.array("bounds") >= 0:
            outputs.append(_LP_UPPER_RESIDUAL)
            dims.append(each^)


def fn_optima_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if call.name == "optimize.nnls":
        return _nonnegative(call, s)
    if call.name == "optimize.quadratic_assignment":
        return _matched(call, s)
    if call.name == "optimize.lsq_linear":
        return _bounded(call, s)
    if call.name == "optimize.solve_qp":
        return _quadratic(call, s)
    if call.name == "optimize.linprog":
        return _linear(call, s)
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
def _matched(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The sum over i, j of A[i, j] B[p(i), p(j)] at the pairs the search took."""
    var a = s.arg(String("A"))
    var b = s.arg(String("B"))
    if a < 0 or b < 0 or s.p.rank(a) != 2 or s.p.rank(b) != 2 or call.output != 1 or len(s.others) != 1:
        return -1
    var n = s.p.dim(a, 0)
    var pairs = s.hold(s.others[0])
    var down = s.p.reshape(pairs, [n, 1])
    var along = s.p.reshape(pairs, [1, n])
    var row = _spread(s.p, down, [n, n])
    var column = _spread(s.p, along, [n, n])
    var turned = _index(s.p, b, [row, column], [n, n])
    return s.shaped(s.total(s.p.mul(a, turned)), call.out_shape)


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
    if a < 0 or b < 0 or s.p.rank(a) != 2 or s.p.rank(b) != 1 or call.output > 2 or len(s.others) != 1:
        return -1
    var n = s.p.dim(a, 1)
    # THE ACTIVE SET IS THE SOLVER'S OWN RECORD (audit w1106a): its active_mask, whole numbers (-1 on a lower bound, 1 on an
    # upper one, 0 free), the same on every column. Before it the set was read from the answer within 1e-5, a tolerance on a
    # float32 answer deciding a gradient's branch. An interior method stops beside a bound, not on it: the place the mask
    # names is held at the bound itself
    var mask = s.hold(s.others[0])
    var none = s.p.number(mask, Float32(0))
    var free = s.p.compare(RULE_EQ, mask, none)
    var held = s.p.full([n], Float32(0))
    for side in range(2):  # small-loop(the lower bounds, then the upper ones)
        var limit = s.arg(String("bounds_lower") if side == 0 else String("bounds_upper"))
        if limit < 0:
            continue
        if s.p.shapes[limit].count() != n and s.p.shapes[limit].count() != 1:
            return -1
        limit = s.p.line(limit)
        var at = s.p.compare(RULE_LT, mask, none) if side == 0 else s.p.compare(RULE_GT, mask, none)
        held = s.p.pick(at, limit, held)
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
    if s.p.rank(a) != 2 or len(s.others) != (2 if call.output == 0 else 1):
        return -1
    var n = s.p.dim(q, 0)
    var m = s.p.dim(a, 0)
    var y = s.hold(s.answer if call.output == 1 else s.others[0])
    # THE ACTIVE ROWS ARE THE ONES THE SOLVER'S POLISH RECORDS (audit w1106a). ADMM's multiplier of a row that is not active
    # is small, not 0 (optimize/qp_body.mojo: y + rho (zr - (zr + y / rho)) in float32), so "y is not 0" named nearly every
    # row and the gradient was that of another problem. The polish (Q7 there; osqp's rule, z - l < -y or u - z < y) decides
    # the set once, solves the equations it names, and writes y as exactly 0 on every other row; status_polish, a whole
    # number, says whether it did: 1 refined (the zeros of y are its record), 2 no row is active. 0 (polish=False, or not
    # solved) and -1 (the refined point was not taken) are refused in words. A row with l = u is an equation whatever y is
    var polish = s.p.reshape(s.hold(s.others[len(s.others) - 1]), [1])
    if lower < 0:
        lower = s.p.full([m], Float32(-1e30))
    if upper < 0:
        upper = s.p.full([m], Float32(1e30))
    if s.p.shapes[lower].count() != m or s.p.shapes[upper].count() != m:
        return -1
    lower = s.p.line(lower)
    upper = s.p.line(upper)
    var names: List[String] = [String("y"), String("l"), String("u"), String("p")]
    var given: List[Int] = [y, lower, upper, polish]
    var unrecorded = s.formula(String("lt(p,1)"), [String("p")], [polish])
    var unrecorded_words = String("solve_qp did not record its active rows: call it with polish=True (the rule reads the rows ")
    unrecorded_words += "its polish took as equations; info.status_polish is 1 or 2 then)"
    s.refuse(unrecorded, unrecorded_words)
    var active = s.hold(s.formula(String("where(eq(l,u),1,where(eq(p,1),where(eq(y,0),0,1),0))"), names, given))
    names.append(String("d"))
    given.append(active)
    var side = s.formula(String("where(gt(d,0),where(lt(y,0),l,u),0)"), names, given)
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


def _program_lead(call: RuleCall) -> List[Int]:
    """linprog's batch, [B], where one of its arrays has one; else nothing."""
    var names: List[String] = [String("c"), String("A_ub"), String("b_ub"), String("A_eq"), String("b_eq")]
    var lead = List[Int]()
    for k in range(len(names)):  # small-loop(the program's five arrays)
        var at = call.array(names[k])
        var axes = 2 if k == 1 or k == 3 else 1
        if at >= 0 and call.in_shapes[at].ndim > axes and len(lead) == 0:
            lead.append(call.in_shapes[at].d[0])
    return lead^


def _standing(mut s: RuleStatement, v: Int) raises -> Int:
    """The vectors of v (..., k) as columns (..., k, 1)."""
    var dims = s.p.dims(v)
    dims.append(1)
    return s.p.reshape(v, dims)


def _down(mut s: RuleStatement, v: Int) raises -> Int:
    """The sum of each column of v (..., k, 1): (..., 1, 1), a problem's own."""
    return s.p.sum(v, [s.p.rank(v) - 2])


def _linear(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """One problem's vertex, or each problem's of a batch, whose arrays with no batch's axis are every problem's. (Lane w1332:
    batches and bounds, which cvxlayers.cone_program_vjp served and this did not. That rule is not called: it factors a
    system of the variables AND every row, and finds the active rows again from the multipliers and slacks, where the solver's
    record names them and the n of them that are met give x.)"""
    var c = s.arg(String("c"))
    if c < 0 or s.p.rank(c) > 2 or call.output > 1 or call.at("bounds") >= 0 or call.at("integrality") >= 0:
        return -1
    var bounds = s.arg(String("bounds"))
    if s.arg(String("integrality")) >= 0 or not _records_vertex(call) or (bounds >= 0 and s.p.rank(bounds) > 2):
        return -1
    # THE CONSTRAINTS THE VERTEX MEETS ARE THE SOLVER'S OWN RECORD (audit w1106a), exact, the same on every column:
    #   a variable at a bound          lower_residual (or upper_residual) is exactly 0: a variable outside the basis is WRITTEN
    #                                  as its bound (optimize/simplex_body.mojo `lp64_var_cell`: x - lb, ub - x). One whose two
    #                                  bounds are equal is held by the lower one, once. (method='simplex' reaches the upper bound
    #                                  of a variable with two by a row of its own: where rounding leaves it beside the bound,
    #                                  the count below is short and the call is refused, never answered wrong)
    #   an inequality met as equation  its marginal is not 0: a price of the optimal basis (complementary slackness)
    #   an equation                    always
    # Before it the set was read from the float32 answer within 1e-6, a tolerance deciding a gradient's branch. A row that
    # is met with a price of 0 (a degenerate vertex), an interior answer (run_crossover False) and an integer program
    # (marginals NaN) give other than n constraints, or a system whose solution is not the answer: refused in words
    var others = len(s.others)
    var first = 1 if call.output == 1 else 0
    var rows = s.arg(String("A_ub"))
    var above = first + 1 + (1 if rows >= 0 else 0)  # (the place of upper_residual, read where bounds are given)
    if others != above + (1 if bounds >= 0 else 0):
        return -1
    var n = s.p.dim(c, -1)
    var x = s.hold(s.answer if call.output == 0 else s.others[0])
    var residual = s.hold(_standing(s, s.others[first]))
    var nothing = s.p.number(residual, Float32(0))
    var zeros = s.p.compare(RULE_EQ, residual, nothing)
    var right = s.p.full(s.p.dims(zeros), Float32(0))
    if bounds >= 0:
        # (one pair for every variable, or a pair for each: a column of one number or of n. An infinite side is met by none, and
        # `pick` reads no product of it)
        var axis = s.p.rank(bounds) - 1
        var low = s.p.narrow(bounds, axis, 0, 1)
        var high = s.p.narrow(bounds, axis, 1, 1)
        var room = s.hold(_standing(s, s.others[above]))
        var ends = s.p.mul(s.p.compare(RULE_EQ, room, nothing), s.p.sub(s.p.number(zeros, Float32(1)), zeros))
        var held = s.p.pick(zeros, low, right)
        right = s.p.pick(ends, high, held)
        zeros = s.p.add(zeros, ends)
    var system = s.p.mul(s.p.pattern(n, RULE_EQ), s.p.transpose(zeros))
    var met = _down(s, zeros)
    for kind in range(2):  # small-loop(the inequalities, then the equations)
        var a = s.arg(String("A_ub") if kind == 0 else String("A_eq"))
        var b = s.arg(String("b_ub") if kind == 0 else String("b_eq"))
        if a < 0 and b < 0:
            continue
        if a < 0 or b < 0 or s.p.rank(a) < 2 or s.p.rank(b) < 1:
            return -1
        var limit = _standing(s, b)
        var on = s.p.full(s.p.dims(limit), Float32(1))
        if kind == 0:
            var price = s.hold(_standing(s, s.others[first + 1]))
            var free = s.p.number(price, Float32(0))
            on = s.p.compare(RULE_NE, price, free)
        met = s.p.add(met, _down(s, on))
        var turned = s.p.transpose(s.p.mul(a, on))
        system = s.p.add(system, s.p.matmul(turned, a))
        right = s.p.add(right, s.p.matmul(turned, limit))
    var wanted = s.p.number(met, Float32(n))
    s.refuse(s.p.compare(RULE_NE, met, wanted), String("the solution is no corner that as many constraints as unknowns meet"))
    var made = _solve(s, system, right)
    # (a guard, not a branch: the equations the record names must give the answer the solver gave)
    var flat = s.p.line(made)
    var solved = s.hold(flat)
    var apart = s.formula(String("gt(abs(a-x),0.001*(1+abs(x)))"), [String("a"), String("x")], [solved, s.p.line(x)])
    s.refuse(apart, String("the constraints linprog records as met do not give its solution"))
    if call.output == 0:
        return s.shaped(made, call.out_shape)
    return s.shaped(_down(s, s.p.mul(made, _standing(s, c))), call.out_shape)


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
