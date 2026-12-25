# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE SOLVERS AS FUNCTION NODES (lane w883, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d), task T5): optimize.root, optimize.minimize, optimize.least_squares, optimize.curve_fit and
integrate.solve_ivp. Written with autograd/function_rule_kit.mojo, as the rules of linear algebra are, and called from
the tables of autograd/function_rules.mojo. A rule's programs hold FUNCTION NODES: the library's own least_squares,
minimize, linalg.inv and linalg.solve, called at the solution. Nothing is differentiated a second time: every Jacobian
and Hessian below is the one the solvers themselves use (the saved program differentiated exactly by
usermodel/eval.mojo), asked for through the public function that answers it. So the bits are those of single calls of
those functions on every vendor and the host column.

THE QUESTIONS A RULE ASKS OF THE LIBRARY (each a function node; the model is the node's own saved program, made a
UserObjective once per session by {"@make": ...}):
  the values and the Jacobian of a program at a point   optimize.least_squares(fun, x0=point, max_nfev=1): scipy's
        least_squares evaluates fun and its Jacobian at x0 before its first step and stops there when max_nfev is 1
        (optimize/lsq_body.mojo: the loop breaks on `nfev >= max_nfev` before a step is tried): `fun` is the program's
        value at the point and `jac` its exact Jacobian there, in every input x0 holds
  the gradient and the Hessian of a one-valued program  optimize.minimize(fun, x0=point, method='trust-exact',
        tol=1e30): the gradient's norm is below the tolerance at once, no step is tried, `jac` is the gradient and
        `hess` the exact Hessian at x0 (optimize/trust_body.mojo `opt_trust_region`)
  the inverse of a small matrix, a linear solve          linalg.inv, linalg.solve
A program's inputs are the variables x0 holds, in order; the numbers of args fill its LAST inputs. Two derived forms of
a saved program serve where its inputs are in another order or its output is a vector. They are a typed value of the
UserObjective's `program`, the list [form, path], never a path (usermodel/lower.mojo `um_record_value`):
  "rot"   the FIRST input moved behind the others (curve_fit's model f(xdata, *params): the parameters are then the
          variables and xdata the args)
  "dot"   one more input u of the output's shape, and the output sum(u * output): one value, whose Hessian is
          sum_i u_i Hessian(output_i)

THE IMPLICIT FUNCTION THEOREM. Where F(x, theta) = 0 holds at the solution x and A = dF/dx is not singular,
dx = -A^-1 (dF/dtheta) dtheta: the gradient of theta is -(A^-1 B)^T g, B = dF/dtheta, g the incoming gradient of x. The
forward program forms M = A^-1 B once; the backward program is two products. A gradient is formed only for an input
that requires one (the kit's `wants`), and a rule with nothing to give asks the library nothing.
  optimize.root(fun, x0, args={"@value": i})          F = fun(x, theta). One Jacobian of fun at (x, theta): its first
        n columns are A, the rest B.
  optimize.minimize(fun, x0, args_0={"@input": i})    F = the gradient of fun in x. One Hessian of fun at (x, theta):
        its block (x, x) is A, its block (x, theta) is B.
  optimize.least_squares(fun, x0, args={"@value": i}) F = J_x^T r. d(J_x^T r) = J_x^T J dz + sum_i r_i d(grad_x r_i),
        so the matrix is J^T J + K, K = sum_i r_i Hessian(r_i), the Hessian of the "dot" form with u = r. The
        Gauss-Newton matrix J^T J alone is NOT the derivative of a fit with residuals left: K is never dropped.
  optimize.curve_fit(f, xdata, ydata, p0, sigma)      the parameters minimize sum_i ((f_i(xdata, p) - y_i) / s_i)^2:
        F = J^T W r, r = f - y, W = diag(1 / s^2), J = df/dp. A = H = J^T W J + sum_i (W r)_i Hessian_p(f_i).
        dF/dy = -J^T W: the gradient of ydata is (H^-1 J^T W)^T g. dF/ds_i = -2 J_i^T r_i / s_i^3: the gradient of
        sigma is 2 (r / s) times the same vector, summed when sigma is one number.
        dF/dx = J^T W (df/dx) + sum_i (W r)_i d2f_i/dp dx: the gradient of xdata is -(H^-1 dF/dx)^T g. It needs the
        model's derivatives in xdata, so when (and only when) xdata requires a gradient the two questions are asked
        with xdata among the variables: a Jacobian of m x (mx + n) and a Hessian of (mx + n)^2 words.
  x0, p0 (and root's diag, minimize's starting matrices): a converged solution does not depend on where the solve
        began; no gradient is given, which the kit answers as zeros.

BOUNDS (the active-set form). A variable that sits ON a bound at the solution (within ACTIVE (1 + |x|) of it: the
reflective trust-region method of least_squares ends strictly inside its bounds, the projected methods on them) stays
there under a small change of theta when its multiplier, the cost's gradient in it, is not 0; the theorem then holds
on the FREE variables: A and B with the active rows and columns taken out, which the programs write as A masked to the
free block with a 1 on each active diagonal place, and B with the active rows 0. Where an active variable's multiplier
is 0 to DEGENERATE of the largest (the bound holds it without pressing, or it is a free variable that merely ends near
the bound: the active set is degenerate or not known) the rule's GUARD refuses, in words, before a backward writes a
gradient: so a variable taken as active is always one the cost presses. Served for least_squares and curve_fit
(bounds_lower, bounds_upper) and minimize (bounds).

CONSTRAINTS of minimize that are programs (eq_constraint: every value 0; ineq_constraint: every value at least 0, of
which those within HELD of 0 are active). With J the active constraints' Jacobian on the free variables, the
multipliers are those of the solution's own stationarity, lam = -(J J^T)^-1 J grad f, the Hessian is the Lagrangian's,
H = Hessian(f) + sum_i lam_i Hessian(c_i) (the "dot" form of the constraints' program with u = lam), and
dx = -(H^-1 - H^-1 J^T (J H^-1 J^T)^-1 J H^-1) B dtheta. The constraints' count p is in no shape the rule is given, so
the bordered system of n + p rows cannot be written (cutting a block out of it writes p into the program); this form
needs only products and inverses, and it asks more than the theorem does: the Lagrangian's Hessian must itself be
nonsingular on the free variables (a linear objective under a curved constraint has no rule here: linalg.inv's
error is listed and the backward refused in words). An active inequality whose multiplier is 0 to DEGENERATE is
refused by the guard, as a bound is. One kind of constraint a call; scipy's NonlinearConstraint(fun, lb, ub) and the
linear `constraints` array have no rule (the node's standard refusal).

integrate.solve_ivp(fun, t_span, y0, args): THE SENSITIVITY OF THE SOLVER'S OWN STEPS. The node answered the times
t_0 .. t_{m-1} it stepped to and the states y_j there (t_eval None). The answered step sequence is REPLAYED, never
chosen again: a fixed list of session operations, so the same words on every device.
  THE EXPLICIT PAIRS (RK45, RK23, DOP853; one tableau, core/rk_tableau.mojo, the solver's own). One step is
    y_{j+1} = y_j + h sum_i b_i K_i, K_i = fun(t_j + c_i h, Y_i, theta), Y_i = y_j + h sum_{l<i} a_il K_l. With h held:
        dK_i/dy_j = Jy_i (I + h sum_{l<i} a_il dK_l/dy_j),  dK_i/dtheta = Jy_i h sum_{l<i} a_il dK_l/dtheta + Jt_i
    with Jy_i, Jt_i the Jacobian of fun at stage i (one question a stage). dy_{j+1}/dy_j = I + D_j,
    D_j = h sum_i b_i dK_i/dy_j, and dy_{j+1}/dtheta = E_j = h sum_i b_i dK_i/dtheta: the exact derivative of the numbers
    the node answered, up to rounding.
  THE IMPLICIT METHODS (Radau, BDF, LSODA). Their steps hold an iteration to convergence and a state (order, earlier
    differences) the node does not answer, so the derivative of their own formulas cannot be replayed. The rule takes
    the equation the sensitivity obeys, S' = Jy(t, y) S + Jt(t, y), on the answered times and states, by the
    trapezoidal rule, which is stable for a stiff problem: (I - h/2 Jy_{j+1}) S_{j+1} = (I + h/2 Jy_j) S_j
    + h/2 (Jt_j + Jt_{j+1}). It is the derivative of the SOLUTION to second order in the solver's own steps, not of the
    method's rounding: stated here and in the function's doc.
  BACKWARD, for both: lam_{m-1} = g_{m-1}; for j = m-2 .. 0 the step's transposed maps give the gradient of theta its
    share and lam_j = g_j + (dy_{j+1}/dy_j)^T lam_{j+1}; the gradient of y0 is lam_0.
  t_span = (t0, tf): the solution's own equation gives its derivative in its end times, dy(tf)/dtf = fun(tf, y(tf))
    and dy(t)/dt0 = -(dy(t)/dy0) fun(t0, y0): the gradient of tf is fun(tf, y_{m-1})^T g_{m-1} and that of t0 is
    -fun(t0, y0)^T (lam_0 - g_0).
  WHY THIS FORM (cost, and the same bits on every vendor). The continuous adjoint needs the state between the steps and
    a second integration whose steps a tolerance would choose again, and the library answers whole Jacobians, not
    vector products, so an adjoint saves no Jacobian. All of the work is in the BACKWARD program: a forward that is
    never differentiated pays two copies.
  THE STEP COUNT. A rule's program is bound once per node, output and shapes, as every rule's, and the step count IS
    the shape of the output (n, m): the program holds the m - 1 steps one after another. A custom operation's program
    may hold no loop (autograd/nn_cbw.mojo `_check_program`: no scan, so that no function reaches itself), so a count
    that the shapes do not say cannot be replayed: with t_eval the states are read off interpolants of steps whose
    number is not in any shape, and the rule answers False (the node's standard refusal).

THE CONDITIONS, AND WHERE THEY ARE REFUSED. The theorem holds at a CONVERGED solution with a NONSINGULAR A:
  - `fn_solver_unmet` reads the call's own `success` when the node runs in a recording session;
  - the forward program inverts A, so a singular A (linalg.inv's LinAlgError) is met there, before any backward;
  - the guard, for a degenerate active set.
In each case the output is listed with the reason and a backward whose loss depends on it is refused in those words
BEFORE it writes a gradient (autograd/ops_api.mojo `_function_graph`, `_function_refuse`); a result used as a constant
refuses nothing. Arguments with no rule (minimize's linear `constraints` array, a NonlinearConstraint, or both
kinds of constraint at once; a loss that is not 'linear'; a batch of starts; a covariance matrix as sigma;
nan_policy='omit'; t_eval or events of solve_ivp) answer False: the function node's
standard refusal names the function.

CARE. `fn_solver_rule_find`: a few string compares once per function node per session. `fn_solver_rule`: once per node,
output and set of shapes. `fn_solver_unmet`: once per solver node that carries a gradient, a few name compares and one
byte read. Nothing here runs per element, and a session without a solver node never enters this module. State: none.
UNSAFE MEMORY OPERATIONS: none."""
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_NUMBER, JSON_STRING, JSON_OBJECT, json_parse, json_kind, json_count, json_member,
    json_number_int, json_string, json_escape_into,
)
from core.result_store import result_at
from core.verify_c import verify_c_function_find, verify_c_function_describe, verify_c_function_output
from core.rk_tableau import rk45_a, rk45_b, rk45_c, rk23_words, dop853_words, rk_tab_c
from autograd.function_node import FnRecord
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_EQ, RULE_LE, RULE_EPS

#: the rules of this module (autograd/function_rules.mojo's numbers continue: the statistics' end at 8879)
comptime FN_RULE_SOLVERS = 8880
comptime FN_RULE_ROOT = 8880
comptime FN_RULE_MINIMIZE = 8881
comptime FN_RULE_LEAST_SQUARES = 8882
comptime FN_RULE_CURVE_FIT = 8883
comptime FN_RULE_SOLVE_IVP = 8884
comptime FN_RULE_SOLVERS_LAST = 8884
comptime _NO_RULE = -1

#: ON a bound: within the square root of float32's spacing, of 1 + |x| (module note BOUNDS: a variable this near that
#: the cost does not press is refused by the guard, never differentiated as active)
comptime ACTIVE = Float32(3.4526698e-4)
#: a multiplier that is 0: below the square root of float32's spacing, of 1 + the largest gradient entry
comptime DEGENERATE = Float32(3.4526698e-4)
#: an inequality constraint is active: its value is at most this (the solvers end a constrained solve with a
#: violation of about 1e-6 of the constraints' size; a constraint this near 0 that does not press is refused as
#: degenerate, never differentiated as free)
comptime HELD = Float32(3.4526698e-4)

comptime _DEGENERATE_WORDS = "a variable is on its bound, or a constraint at its limit, and the cost does not press it there (its multiplier is 0 to float32's precision): the active set is degenerate, and the solution has no two-sided derivative"


def fn_solver_rule_find(name: String) -> Int:
    """The rule of solver `name`, -1 (autograd/function_rules.mojo FN_RULE_NONE) when it is none of them. Once per
    function node per session."""
    if name == "optimize.root":
        return FN_RULE_ROOT
    if name == "optimize.minimize":
        return FN_RULE_MINIMIZE
    if name == "optimize.least_squares":
        return FN_RULE_LEAST_SQUARES
    if name == "optimize.curve_fit":
        return FN_RULE_CURVE_FIT
    if name == "integrate.solve_ivp":
        return FN_RULE_SOLVE_IVP
    return _NO_RULE


# ---------------------------------------------------------------- the node's arguments


def _quoted(text: String) raises -> String:
    """`text` as one JSON string literal."""
    var bytes = List[UInt8]()
    json_escape_into(bytes, text)
    return String(from_utf8=Span(bytes))


def _made(form: String, path: String) raises -> String:
    """The JSON of a UserObjective over the program saved at `path`, or (`form` "rot", "dot", "rot+dot") over that
    derived form of it: the list [form, path], a value of another type than a path."""
    if form.byte_length() == 0:
        return String("{\"@make\": \"UserObjective\", \"program\": ") + _quoted(path) + "}"
    return String("{\"@make\": \"UserObjective\", \"program\": [\"") + form + "\", " + _quoted(path) + "]}"


def _absent(doc: JsonDoc, root: Int, name: String) -> Bool:
    """Whether argument `name` is not given, or given as None."""
    var at = json_member(doc, root, name)
    return at < 0 or json_kind(doc, at) == JSON_NULL


def _text_is(doc: JsonDoc, root: Int, name: String, wanted: String) -> Bool:
    """Whether argument `name` is the string `wanted`."""
    var at = json_member(doc, root, name)
    if at < 0 or json_kind(doc, at) != JSON_STRING:
        return False
    return json_string(doc, at) == wanted


def _program_of(doc: JsonDoc, root: Int, name: String) -> String:
    """The path of the saved program argument `name` makes its UserObjective from ({"@make": "UserObjective",
    "program": "<path>"}), "" when the argument is anything else."""
    var at = json_member(doc, root, name)
    if at < 0 or json_kind(doc, at) != JSON_OBJECT or json_count(doc, at) != 2:
        return String("")
    var made = json_member(doc, at, "@make")
    var program = json_member(doc, at, "program")
    if made < 0 or program < 0:
        return String("")
    if json_kind(doc, made) != JSON_STRING or json_kind(doc, program) != JSON_STRING:
        return String("")
    if json_string(doc, made) != "UserObjective":
        return String("")
    return json_string(doc, program)


def _lent_input(doc: JsonDoc, root: Int, name: String) raises -> Int:
    """The input argument `name` lends as numbers ({"@value": i}), -1 when it is anything else."""
    var at = json_member(doc, root, name)
    if at < 0 or json_kind(doc, at) != JSON_OBJECT or json_count(doc, at) != 1:
        return -1
    var mark = json_member(doc, at, "@value")
    if mark < 0 or json_kind(doc, mark) != JSON_NUMBER:
        return -1
    return json_number_int(doc, mark)


def _output_named(function: Int, name: String) raises -> Int:
    """Which visible output of `function` is called `name` (-1 none)."""
    var devices = 0
    var count = verify_c_function_describe(function, devices)
    for k in range(count):  # small-loop(the function's visible outputs)
        var kind = 0
        if verify_c_function_output(function, k, kind) == name:
            return k
    return -1


struct _Asks(Copyable, Movable):
    """Which outputs of the questions hold the answers, found once per binding."""
    var fun: Int       # least_squares: the program's values
    var jac: Int       # least_squares: its Jacobian
    var gradient: Int  # minimize: the gradient
    var hess: Int      # minimize: the Hessian

    def __init__(out self):
        self.fun = -1
        self.jac = -1
        self.gradient = -1
        self.hess = -1


def _asks() raises -> _Asks:
    var a = _Asks()
    var jacobian = verify_c_function_find(String("optimize.least_squares"))
    a.fun = _output_named(jacobian, String("fun"))
    a.jac = _output_named(jacobian, String("jac"))
    var hessian = verify_c_function_find(String("optimize.minimize"))
    a.gradient = _output_named(hessian, String("jac"))
    a.hess = _output_named(hessian, String("hess"))
    return a^


def _ask_jacobian(mut p: RuleProgram, made: String, point: Int, lent: Int) raises -> Int:
    """The first question at value `point` (a vector); `lent` >= 0: that value's numbers are the program's args. The
    node (its outputs `fun` and `jac` are read with `RuleProgram.output`)."""
    var args: List[Int] = [point]
    var members = String("\"fun\": ") + made + ", " + rule_mark(String("x0"), 0)
    if lent >= 0:
        args.append(lent)
        members += ", \"args\": {\"@value\": 1}"
    members += ", \"max_nfev\": 1"
    return p.call(String("optimize.least_squares"), args, members, p.dims(point))


def _ask_hessian(mut p: RuleProgram, made: String, point: Int, given: Int) raises -> Int:
    """The second question at value `point`; `given` >= 0: that value is the program's args (an array). The node (its
    outputs `jac`, the gradient, and `hess` are read with `RuleProgram.output`)."""
    var args: List[Int] = [point]
    var members = String("\"fun\": ") + made + ", " + rule_mark(String("x0"), 0)
    if given >= 0:
        args.append(given)
        members += ", " + rule_mark(String("args_0"), 1)
    members += ", \"method\": \"trust-exact\", \"tol\": 1e30"
    return p.call(String("optimize.minimize"), args, members, p.dims(point))


def _keep(mut r: RuleBuild, v: Int) -> Int:
    """Value `v` of the forward program, for the backward (before `RuleBuild.gradient`)."""
    r.forward.answer(v)
    r.saved.append(len(r.forward.p.outs) - 1)
    return r.backward.input(r.forward.shapes[v], False)


# ---------------------------------------------------------------- bounds: the active set


def _on_bound(mut p: RuleProgram, x: Int, lo: Int, hi: Int) raises -> Int:
    """For the vector `x` (n,): 1.0 where it is ON its lower bound `lo` or its upper bound `hi` (each a vector of n or
    of 1, -1: not given), within ACTIVE (1 + |x|), else 0.0 (an infinite bound is never met)."""
    var size = p.abs(x)
    var one = p.number(x, Float32(1))
    var scale = p.add(size, one)
    var near = p.scale(scale, ACTIVE)
    var on = p.number(x, Float32(0))
    if lo >= 0:
        var above = p.sub(x, lo)
        var at_low = p.compare(RULE_LE, above, near)
        on = p.add(on, at_low)
    if hi >= 0:
        var below = p.sub(hi, x)
        var at_high = p.compare(RULE_LE, below, near)
        on = p.add(on, at_high)
    var none = p.number(x, Float32(0))
    var free = p.compare(RULE_EQ, on, none)
    var ones = p.number(x, Float32(1))
    return p.sub(ones, free)


def _free_system(mut p: RuleProgram, a: Int, n: Int, on: Int) raises -> Int:
    """The (n, n) matrix `a` of the theorem on the free variables: the active rows and columns 0, a 1 on each active
    diagonal place (`on`: 1.0 where a variable is on a bound)."""
    var one = p.number(on, Float32(1))
    var free = p.sub(one, on)
    var free_column = p.reshape(free, [n, 1])
    var free_row = p.reshape(free, [1, n])
    var rows = p.mul(a, free_column)
    var block = p.mul(rows, free_row)
    var identity = p.pattern(n, RULE_EQ)
    var on_row = p.reshape(on, [1, n])
    var held = p.mul(identity, on_row)
    return p.add(block, held)


def _free_rows(mut p: RuleProgram, b: Int, n: Int, on: Int) raises -> Int:
    """The matrix `b` (n, .) with its active rows 0."""
    var one = p.number(on, Float32(1))
    var free = p.sub(one, on)
    var free_column = p.reshape(free, [n, 1])
    return p.mul(b, free_column)


def _unpressed(mut p: RuleProgram, on: Int, multiplier: Int, axis: Int) raises -> Int:
    """Along `axis`, kept with length 1: 1.0 when a place marked in `on` has a `multiplier` that is 0 to DEGENERATE of
    1 + the largest one (module note BOUNDS), else 0.0. `on` and `multiplier` are of one shape."""
    var size = p.abs(multiplier)
    var largest = p.largest(size, [axis])
    var one = p.number(largest, Float32(1))
    var scale = p.add(largest, one)
    var least = p.scale(scale, DEGENERATE)
    var slack = p.compare(RULE_LE, size, least)
    var flag = p.mul(slack, on)
    return p.largest(flag, [axis])


def _refuse_degenerate(mut r: RuleBuild, on: Int, gradient: Int) raises:
    """The guard of a bounded solve (module note BOUNDS): `on` and `gradient` are vectors of the guard program, the
    active marks and the cost's gradient in the variables."""
    var flag = _unpressed(r.guard, on, gradient, 0)
    r.refuse_if(flag, String(_DEGENERATE_WORDS))


struct _Held(Copyable, Movable):
    """The constraints of a minimizer at its solution, as values of one program (module note CONSTRAINTS); p their
    count, which is in no shape: no value here is reshaped, narrowed or filled along an axis of p."""
    var jt: Int        # the active constraints' Jacobian transposed, on the free variables, (n, p)
    var jt_all: Int    # the same on every variable, (n, p)
    var off: Int       # 1 on the diagonal place of each constraint that is not active, (p, p)
    var active: Int    # 1.0 for an active constraint, (p,) or (1,)
    var lam: Int       # the multipliers, a column (p, 1); 0 for a constraint that is not active

    def __init__(out self):
        self.jt = -1
        self.jt_all = -1
        self.off = -1
        self.active = -1
        self.lam = -1


def _held(mut p: RuleProgram, made: String, x: Int, n: Int, inequality: Bool, on: Int, gradient: Int,
          asks: _Asks) raises -> _Held:
    """The constraints of the program `made` (a UserObjective's JSON) at the solution `x` (n,): every value 0, or
    (`inequality`) at least 0, of which those at 0 (within HELD of it) are active. `on`: 1.0 for a variable on a bound
    (-1: no bounds); `gradient`: the objective's gradient in x, (n,). The multipliers are those of the stationarity
    gradient + J^T lam = 0 on the free variables: lam = -(J J^T)^-1 J gradient."""
    var held = _Held()
    var asked = _ask_jacobian(p, made, x, -1)
    var values = p.output(asked, asks.fun, [1])       # (p,)
    var jac = p.output(asked, asks.jac, [1, n])       # (p, n)
    held.active = p.number(values, Float32(1))
    if inequality:
        var most = p.number(values, HELD)
        held.active = p.compare(RULE_LE, values, most)
    var jac_t = p.transpose(jac)
    held.jt_all = p.mul(jac_t, held.active)
    held.jt = held.jt_all
    if on >= 0:
        var one = p.number(on, Float32(1))
        var free = p.sub(one, on)
        var free_column = p.reshape(free, [n, 1])
        held.jt = p.mul(held.jt_all, free_column)
    var rows = p.transpose(held.jt)
    var gram = p.matmul(rows, held.jt)
    var identity = p.pattern_of(gram, RULE_EQ)
    var ones = p.number(held.active, Float32(1))
    var idle = p.sub(ones, held.active)
    held.off = p.mul(identity, idle)
    var system = p.add(gram, held.off)
    var inverse = p.call(String("linalg.inv"), [system], rule_mark(String("a"), 0), [1, 1])
    var column = p.reshape(gradient, [n, 1])
    var pressed = p.matmul(rows, column)
    var solved = p.matmul(inverse, pressed)
    held.lam = p.scale(solved, Float32(-1.0))
    return held^


def _bound_fits(call: RuleCall, at: Int, n: Int) -> Bool:
    """Whether the bound argument at input `at` (-1: not given) is a vector of n values or of 1."""
    if at < 0:
        return True
    var count = call.in_shapes[at].count()
    return count == n or count == 1


def _bound(mut p: RuleProgram, at: Int) raises -> Int:
    """The bound argument at input `at` as a vector (-1: not given)."""
    if at < 0:
        return -1
    return p.line(at)


def _box_side(mut p: RuleProgram, both: Int, side: Int) raises -> Int:
    """Column `side` (0 the lower bounds, 1 the upper) of minimize's bounds (n, 2), as a vector; -1 when `both` is."""
    if both < 0:
        return -1
    var column = p.narrow(both, 1, side, 1)
    return p.line(column)


# ---------------------------------------------------------------- the table


def fn_solver_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """Solver rule `rule` written into `r` (autograd/function_rules.mojo `_built`, which finishes it). False: no rule
    for these arguments. Once per node, output and set of shapes."""
    for i in range(len(call.in_shapes)):  # small-loop(the node's inputs)
        if call.in_ids[i] or call.in_shapes[i].ndim < 1:
            return False
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=max(arguments.byte_length(), 1))
    var view = arguments.as_bytes()
    for i in range(len(view)):  # small-loop(the arguments' JSON bytes, once per binding)
        raw.append(view[i])
    var root = json_parse(doc, raw)
    if json_kind(doc, root) != JSON_OBJECT:
        return False
    var asks = _asks()
    if asks.fun < 0 or asks.jac < 0 or asks.gradient < 0 or asks.hess < 0:
        return False
    r.forward.tail = r.backward.tail.copy()
    if rule == FN_RULE_CURVE_FIT:
        return _curve_fit(call, r, doc, root, asks)
    if rule == FN_RULE_SOLVE_IVP:
        return _solve_ivp(call, r, doc, root, asks)
    return _implicit(rule, call, r, doc, root, asks)


def _named_only(call: RuleCall, allowed: List[String]) -> Bool:
    """Whether every array argument of the node is one of `allowed`, each given once."""
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        var found = False
        for j in range(len(allowed)):  # small-loop(a rule's arguments: a handful)
            if call.array_keys[k] == allowed[j]:
                found = True
        if not found:
            return False
        for j in range(k):  # small-loop(as above)
            if call.array_keys[j] == call.array_keys[k]:
                return False
    return True


def _implicit(rule: Int, call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, asks: _Asks) raises -> Bool:
    """optimize.root, minimize and least_squares (module note): the gradient of theta is -(A^-1 B)^T g on the free
    variables."""
    if call.output != 0 or call.out_shape.ndim != 1:
        return False
    var n = call.out_shape.d[0]
    var program = _program_of(doc, root, "fun")
    var start = call.array("x0")
    if program.byte_length() == 0 or start < 0 or call.in_shapes[start].ndim != 1 or call.in_shapes[start].d[0] != n:
        return False
    var theta = -1
    var limits = String("")   # minimize: the program of its constraints, "" none
    var inequality = False
    var box = -1         # minimize's bounds, (n, 2)
    var lower_at = -1    # least_squares' bounds_lower, bounds_upper
    var upper_at = -1
    if rule == FN_RULE_MINIMIZE:
        var allowed: List[String] = [String("x0"), String("args_0"), String("bounds"), String("hess_inv0"),
                                     String("hess_init_matrix"), String("direc"), String("initial_simplex"),
                                     String("scale"), String("offset")]
        if not _named_only(call, allowed):
            return False
        if not _absent(doc, root, "args_2"):
            return False
        # constraints that are programs: one kind a call (their counts are in no shape, so two blocks of
        # multipliers could not be told apart); a NonlinearConstraint or a linear `constraints` array has no rule
        var equal = _absent(doc, root, "eq_constraint")
        var least = _absent(doc, root, "ineq_constraint")
        if not equal and not least:
            return False
        if not equal:
            limits = _program_of(doc, root, "eq_constraint")
        elif not least:
            limits = _program_of(doc, root, "ineq_constraint")
            inequality = True
        if not (equal and least) and limits.byte_length() == 0:
            return False
        theta = call.array("args_0")
        box = call.array("bounds")
        if box >= 0:
            if call.in_shapes[box].ndim != 2 or call.in_shapes[box].d[0] != n or call.in_shapes[box].d[1] != 2:
                return False
    else:
        var allowed: List[String] = [String("x0")]
        if rule == FN_RULE_ROOT:
            allowed.append(String("diag"))
        else:
            allowed.append(String("bounds_lower"))
            allowed.append(String("bounds_upper"))
            if not (_absent(doc, root, "loss") or _text_is(doc, root, "loss", "linear")):
                return False
        if not _named_only(call, allowed):
            return False
        theta = _lent_input(doc, root, "args")
        if theta >= len(call.in_shapes):
            return False
        if rule == FN_RULE_LEAST_SQUARES:
            lower_at = call.array("bounds_lower")
            upper_at = call.array("bounds_upper")
            if not (_bound_fits(call, lower_at, n) and _bound_fits(call, upper_at, n)):
                return False
    if not r.wants(theta):
        return True
    var k = call.in_shapes[theta].count()
    var made = _made(String(""), program)
    var flat = r.forward.line(theta)
    var point = r.forward.join([r.n, flat], 0)
    var rows = 0  # (n, n + k): the rows of the system that belong to x
    var slope = -1   # minimize with constraints: the objective's gradient in (x, theta), (n + k,)
    if rule == FN_RULE_ROOT:
        var asked = _ask_jacobian(r.forward, made, point, -1)
        rows = r.forward.output(asked, asks.jac, [n, n + k])
    elif rule == FN_RULE_MINIMIZE:
        var asked = _ask_hessian(r.forward, made, point, -1)
        var hess = r.forward.output(asked, asks.hess, [n + k, n + k])
        if limits.byte_length() > 0:
            slope = r.forward.output(asked, asks.gradient, [n + k])
        rows = r.forward.narrow(hess, 0, 0, n)
    else:
        # (the residuals' count m is in no shape of the node: the values that hold it are written with 1 in its place,
        # and no operation below writes that extent into the program: a product, a transpose, a sum)
        var asked = _ask_jacobian(r.forward, made, point, -1)
        var jac = r.forward.output(asked, asks.jac, [1, n + k])
        var residuals = r.forward.output(asked, asks.fun, [1])
        var curved = _ask_hessian(r.forward, _made(String("dot"), program), point, residuals)
        var second = r.forward.output(curved, asks.hess, [n + k, n + k])
        var jac_t = r.forward.transpose(jac)
        var normal = r.forward.matmul(jac_t, jac)
        var whole = r.forward.add(normal, second)
        rows = r.forward.narrow(whole, 0, 0, n)
    var a = r.forward.narrow(rows, 1, 0, n)
    var b = r.forward.narrow(rows, 1, n, k)
    var bounded = box >= 0 or lower_at >= 0 or upper_at >= 0
    var constrained = limits.byte_length() > 0
    var on = -1
    if bounded:
        var low = _box_side(r.forward, box, 0) if box >= 0 else _bound(r.forward, lower_at)
        var high = _box_side(r.forward, box, 1) if box >= 0 else _bound(r.forward, upper_at)
        on = _on_bound(r.forward, r.n, low, high)
    var held = _Held()
    if constrained:
        # the Lagrangian's Hessian in x: the objective's and sum_i lam_i Hessian(c_i), the "dot" form with u = lam
        var gradient = r.forward.narrow(slope, 0, 0, n)
        held = _held(r.forward, _made(String(""), limits), r.n, n, inequality, on, gradient, asks)
        var curved = _ask_hessian(r.forward, _made(String("dot"), limits), r.n, held.lam)
        var second = r.forward.output(curved, asks.hess, [n, n])
        a = r.forward.add(a, second)
    if bounded:
        a = _free_system(r.forward, a, n, on)
        b = _free_rows(r.forward, b, n, on)
    if bounded or constrained:
        # the guard: the multipliers at the solution, of the variables on a bound and of the active constraints
        var guard_flat = r.guard.line(theta)
        var guard_on = -1
        var cost_gradient = 0
        if rule == FN_RULE_MINIMIZE:
            var again = _ask_hessian(r.guard, made, r.n, guard_flat)
            cost_gradient = r.guard.output(again, asks.gradient, [n])
        else:
            # J_x^T r, as a sum over the residuals of J_x^T's columns times r (no extent of m is written)
            var guard_point = r.guard.join([r.n, guard_flat], 0)
            var again = _ask_jacobian(r.guard, made, guard_point, -1)
            var guard_jac = r.guard.output(again, asks.jac, [1, n + k])
            var guard_r = r.guard.output(again, asks.fun, [1])
            var guard_x = r.guard.narrow(guard_jac, 1, 0, n)
            var guard_t = r.guard.transpose(guard_x)
            var weighed = r.guard.mul(guard_t, guard_r)
            var pressed = r.guard.sum(weighed, [1])
            cost_gradient = r.guard.reshape(pressed, [n])
        if bounded:
            var guard_low = _box_side(r.guard, box, 0) if box >= 0 else _bound(r.guard, lower_at)
            var guard_high = _box_side(r.guard, box, 1) if box >= 0 else _bound(r.guard, upper_at)
            guard_on = _on_bound(r.guard, r.n, guard_low, guard_high)
        var flag = -1
        if constrained:
            var guard_held = _held(r.guard, _made(String(""), limits), r.n, n, inequality, guard_on, cost_gradient, asks)
            # a bound's multiplier is the Lagrangian's gradient there: the objective's and J^T lam
            var through = r.guard.matmul(guard_held.jt_all, guard_held.lam)
            var through_flat = r.guard.reshape(through, [n])
            cost_gradient = r.guard.add(cost_gradient, through_flat)
            if inequality:
                var lam_row = r.guard.transpose(guard_held.lam)
                var slack = _unpressed(r.guard, guard_held.active, lam_row, 1)
                flag = r.guard.reshape(slack, [1])
        if bounded:
            var loose = _unpressed(r.guard, guard_on, cost_gradient, 0)
            flag = loose if flag < 0 else r.guard.add(flag, loose)
        if flag >= 0:
            r.refuse_if(flag, String(_DEGENERATE_WORDS))
    var inverse = r.forward.call(String("linalg.inv"), [a], rule_mark(String("a"), 0), [n, n])
    if constrained:
        # dx = -(Hi - Hi J^T (J Hi J^T)^-1 J Hi) B on the active constraints (module note CONSTRAINTS)
        var rows_j = r.forward.transpose(held.jt)
        var across = r.forward.matmul(inverse, held.jt)
        var schur_open = r.forward.matmul(rows_j, across)
        var schur = r.forward.add(schur_open, held.off)
        var schur_inverse = r.forward.call(String("linalg.inv"), [schur], rule_mark(String("a"), 0), [1, 1])
        var back = r.forward.matmul(rows_j, inverse)
        var middle = r.forward.matmul(schur_inverse, back)
        var correction = r.forward.matmul(across, middle)
        inverse = r.forward.sub(inverse, correction)
    var moved = r.forward.matmul(inverse, b)
    var kept = _keep(r, moved)
    var g = r.gradient()
    var g_column = r.backward.reshape(g, [n, 1])
    var kept_t = r.backward.transpose(kept)
    var product = r.backward.matmul(kept_t, g_column)
    var negative = r.backward.scale(product, Float32(-1.0))
    var theta_bar = r.backward.reshape(negative, call.in_shapes[theta].dims())
    r.give(theta, theta_bar)
    return True


def _curve_fit(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, asks: _Asks) raises -> Bool:
    """optimize.curve_fit (module note): the gradients of ydata and sigma through S = H^-1 J^T W, of xdata through
    H^-1 dF/dx; on the free parameters when bounds are given."""
    if call.output != 0 or call.out_shape.ndim != 1:
        return False
    var n = call.out_shape.d[0]
    var program = _program_of(doc, root, "f")
    var allowed: List[String] = [String("xdata"), String("ydata"), String("p0"), String("sigma"),
                                 String("bounds_lower"), String("bounds_upper")]
    var x_at = call.array("xdata")
    var y_at = call.array("ydata")
    var s_at = call.array("sigma")
    if program.byte_length() == 0 or not _named_only(call, allowed) or x_at < 0 or y_at < 0:
        return False
    if not (_absent(doc, root, "loss") or _text_is(doc, root, "loss", "linear")):
        return False
    if _text_is(doc, root, "nan_policy", "omit"):
        return False
    var m = call.in_shapes[y_at].count()
    var mx = call.in_shapes[x_at].count()
    if s_at >= 0:
        var weights = call.in_shapes[s_at].count()
        if call.in_shapes[s_at].ndim != 1 or (weights != 1 and weights != m):
            return False
    var lower_at = call.array("bounds_lower")
    var upper_at = call.array("bounds_upper")
    if not (_bound_fits(call, lower_at, n) and _bound_fits(call, upper_at, n)):
        return False
    var of_x = r.wants(x_at)
    var of_y = r.wants(y_at)
    var of_s = r.wants(s_at)
    if not (of_x or of_y or of_s):
        return True
    # FORWARD: the model's values and Jacobian at the fit, with xdata among the variables only when its gradient is asked
    var x_flat = r.forward.line(x_at)
    var y_flat = r.forward.line(y_at)
    var model = 0
    var jac = 0
    var by_x = -1
    var point = -1
    if of_x:
        point = r.forward.join([x_flat, r.n], 0)
        var asked = _ask_jacobian(r.forward, _made(String(""), program), point, -1)
        model = r.forward.output(asked, asks.fun, [m])
        var whole = r.forward.output(asked, asks.jac, [m, mx + n])
        by_x = r.forward.narrow(whole, 1, 0, mx)
        jac = r.forward.narrow(whole, 1, mx, n)
    else:
        var asked = _ask_jacobian(r.forward, _made(String("rot"), program), r.n, x_flat)
        model = r.forward.output(asked, asks.fun, [m])
        jac = r.forward.output(asked, asks.jac, [m, n])
    var residuals = r.forward.sub(model, y_flat)
    var jac_t = r.forward.transpose(jac)
    var weighted_r = residuals   # W r, (m,)
    var weighted_jt = jac_t      # J^T W, (n, m)
    var s_flat = -1
    if s_at >= 0:
        s_flat = r.forward.line(s_at)
        var r_once = r.forward.div(residuals, s_flat)
        weighted_r = r.forward.div(r_once, s_flat)
        var jt_once = r.forward.div(jac_t, s_flat)
        weighted_jt = r.forward.div(jt_once, s_flat)
    var second = 0   # sum_i (W r)_i Hessian_p(f_i), (n, n)
    var mixed = -1   # sum_i (W r)_i d2f_i / dp dx, (n, mx)
    if of_x:
        var curved = _ask_hessian(r.forward, _made(String("dot"), program), point, weighted_r)
        var joint = r.forward.output(curved, asks.hess, [mx + n, mx + n])
        var of_p = r.forward.narrow(joint, 0, mx, n)
        second = r.forward.narrow(of_p, 1, mx, n)
        mixed = r.forward.narrow(of_p, 1, 0, mx)
    else:
        var data = r.forward.join([x_flat, weighted_r], 0)
        var curved = _ask_hessian(r.forward, _made(String("rot+dot"), program), r.n, data)
        second = r.forward.output(curved, asks.hess, [n, n])
    var normal = r.forward.matmul(weighted_jt, jac)
    var h = r.forward.add(normal, second)
    var right = weighted_jt
    var right_x = -1
    if of_x:
        var first = r.forward.matmul(weighted_jt, by_x)
        right_x = r.forward.add(first, mixed)
    if lower_at >= 0 or upper_at >= 0:
        var low = _bound(r.forward, lower_at)
        var high = _bound(r.forward, upper_at)
        var on = _on_bound(r.forward, r.n, low, high)
        h = _free_system(r.forward, h, n, on)
        right = _free_rows(r.forward, right, n, on)
        if of_x:
            right_x = _free_rows(r.forward, right_x, n, on)
        # the guard: the cost's gradient J^T W r in the parameters, where one is on a bound
        var guard_low = _bound(r.guard, lower_at)
        var guard_high = _bound(r.guard, upper_at)
        var guard_x = r.guard.line(x_at)
        var again = _ask_jacobian(r.guard, _made(String("rot"), program), r.n, guard_x)
        var guard_model = r.guard.output(again, asks.fun, [m])
        var guard_jac = r.guard.output(again, asks.jac, [m, n])
        var guard_y = r.guard.line(y_at)
        var guard_r = r.guard.sub(guard_model, guard_y)
        if s_at >= 0:
            var guard_s = r.guard.line(s_at)
            var once = r.guard.div(guard_r, guard_s)
            guard_r = r.guard.div(once, guard_s)
        var guard_jt = r.guard.transpose(guard_jac)
        var guard_column = r.guard.reshape(guard_r, [m, 1])
        var pressed = r.guard.matmul(guard_jt, guard_column)
        var cost_gradient = r.guard.reshape(pressed, [n])
        var guard_on = _on_bound(r.guard, r.n, guard_low, guard_high)
        _refuse_degenerate(r, guard_on, cost_gradient)
    var inverse = r.forward.call(String("linalg.inv"), [h], rule_mark(String("a"), 0), [n, n])
    var kept = -1     # S = H^-1 J^T W, (n, m)
    var kept_s = -1   # 2 r / sigma, (m,)
    var kept_x = -1   # H^-1 dF/dx, (n, mx)
    if of_y or of_s:
        var s_matrix = r.forward.matmul(inverse, right)
        kept = _keep(r, s_matrix)
    if of_s:
        var ratio = r.forward.div(residuals, s_flat)
        var twice = r.forward.scale(ratio, Float32(2.0))
        kept_s = _keep(r, twice)
    if of_x:
        var x_matrix = r.forward.matmul(inverse, right_x)
        kept_x = _keep(r, x_matrix)
    # BACKWARD
    var g = r.gradient()
    var g_column = r.backward.reshape(g, [n, 1])
    if of_y or of_s:
        var kept_t = r.backward.transpose(kept)
        var product = r.backward.matmul(kept_t, g_column)
        var along = r.backward.reshape(product, [m])
        if of_y:
            var y_bar = r.backward.reshape(along, call.in_shapes[y_at].dims())
            r.give(y_at, y_bar)
        if of_s:
            var each = r.backward.mul(kept_s, along)
            r.give(s_at, each)
    if of_x:
        var kept_xt = r.backward.transpose(kept_x)
        var product = r.backward.matmul(kept_xt, g_column)
        var negative = r.backward.scale(product, Float32(-1.0))
        var x_bar = r.backward.reshape(negative, call.in_shapes[x_at].dims())
        r.give(x_at, x_bar)
    return True


# ---------------------------------------------------------------- integrate.solve_ivp


struct _Tableau(Movable):
    """One explicit pair's coefficients (core/rk_tableau.mojo, the solver's own): `stages` stages, a (stage i from
    stage l < i, row-major), b and c."""
    var stages: Int
    var a: List[Float32]
    var b: List[Float32]
    var c: List[Float32]

    def __init__(out self):
        self.stages = 0
        self.a = List[Float32]()
        self.b = List[Float32]()
        self.c = List[Float32]()


def _tableau(method: String) -> _Tableau:
    """The tableau of 'RK45', 'RK23' or 'DOP853' (no stage for any other method)."""
    var t = _Tableau()
    var words = List[Float32]()
    var width = 0
    if method == "RK45":
        t.stages = 6
    elif method == "RK23":
        t.stages = 3
        width = 4
        words = rk23_words()
    elif method == "DOP853":
        t.stages = 12
        width = 16
        words = dop853_words()
    for i in range(t.stages):  # small-loop(the stages of one step: at most 12)
        for l in range(t.stages):  # small-loop(as above)
            if l >= i:
                t.a.append(Float32(0))
            elif width == 0:
                t.a.append(rk45_a(i, l))
            else:
                t.a.append(words[i * width + l])
        if width == 0:
            t.b.append(rk45_b(i))
            t.c.append(rk45_c(i) if i > 0 else Float32(0))
        else:
            t.b.append(words[t.stages * width + i])
            t.c.append(words[rk_tab_c(width) + i])
    return t^


def _weighted(mut p: RuleProgram, terms: List[Int], weights: List[Float32], first: Int, count: Int) raises -> Int:
    """sum over l < count of weights[first + l] * terms[l], added in ascending l; a zero weight's term is left out.
    -1: no term."""
    var total = -1
    for l in range(count):  # small-loop(the stages of one step: at most 12)
        var factor = weights[first + l]
        if factor == Float32(0):
            continue
        var part = p.scale(terms[l], factor)
        total = part if total < 0 else p.add(total, part)
    return total


def _solve_ivp(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, asks: _Asks) raises -> Bool:
    """integrate.solve_ivp's `y` (module note): the gradients of y0, args and t_span by the sensitivity of the answered
    steps, accumulated backward over them."""
    var solver = verify_c_function_find(call.name)
    var times_at = _output_named(solver, String("t"))
    if call.out_shape.ndim != 2 or times_at < 0 or _output_named(solver, String("y")) != call.output:
        return False
    var program = _program_of(doc, root, "fun")
    var allowed: List[String] = [String("t_span"), String("y0"), String("args")]
    if program.byte_length() == 0 or not _named_only(call, allowed) or not _absent(doc, root, "events"):
        return False
    var method = String("RK45")
    var named = json_member(doc, root, "method")
    if named >= 0:
        if json_kind(doc, named) != JSON_STRING:
            return False
        method = json_string(doc, named)
    var table = _tableau(method)
    var implicit = method == "Radau" or method == "BDF" or method == "LSODA"
    if table.stages == 0 and not implicit:
        return False
    var n = call.out_shape.d[0]
    var m = call.out_shape.d[1]
    var y0_at = call.array("y0")
    var args_at = call.array("args")
    var span_at = call.array("t_span")
    if y0_at < 0 or span_at < 0 or call.in_shapes[y0_at].ndim != 1 or call.in_shapes[y0_at].d[0] != n:
        return False
    if call.in_shapes[span_at].count() != 2:
        return False
    var of_args = r.wants(args_at)
    var of_span = r.wants(span_at)
    if not (r.wants(y0_at) or of_args or of_span):
        return True
    var k = call.in_shapes[args_at].count() if args_at >= 0 else 0
    # FORWARD: the states, the times and args are kept; nothing else
    var states_kept = r.keep_answer()
    var times_kept = r.keep_output(times_at, [m])
    var args_kept = -1
    if args_at >= 0:
        args_kept = r.keep_input(args_at)
    var g = r.gradient()
    # BACKWARD: the steps from the last to the first (module note)
    var made = _made(String(""), program)
    var states = r.backward.transpose(states_kept)   # a state a row, (m, n)
    var seeds = r.backward.transpose(g)
    var theta = -1
    if k > 0:
        theta = r.backward.line(args_kept)
    var last_row = r.backward.narrow(seeds, 0, m - 1, 1)
    var lam = r.backward.reshape(last_row, [n])
    var theta_bar = -1
    var identity = -1
    var slope_start = -1   # fun(t0, y0): the first stage of the first step, or the first point's value
    var point_jac = List[Int]()   # the implicit methods: the Jacobian of fun at each answered point
    if implicit:
        identity = r.backward.pattern(n, RULE_EQ)
        for q in range(m):  # driver-loop: over the answered points (program building, once per binding)
            var row = r.backward.narrow(states, 0, q, 1)
            var state = r.backward.reshape(row, [n])
            var t_here = r.backward.narrow(times_kept, 0, q, 1)
            var parts: List[Int] = [t_here, state]
            if k > 0:
                parts.append(theta)
            var joined = r.backward.join(parts, 0)
            var asked = _ask_jacobian(r.backward, made, joined, -1)
            point_jac.append(r.backward.output(asked, asks.jac, [n, 1 + n + k]))
            if q == 0:
                slope_start = r.backward.output(asked, asks.fun, [n])
    var j = m - 2
    while j >= 0:  # driver-loop: over the solver's steps, the last first (program building, once per binding)
        var t_here = r.backward.narrow(times_kept, 0, j, 1)
        var t_next = r.backward.narrow(times_kept, 0, j + 1, 1)
        var h = r.backward.sub(t_next, t_here)
        var lam_column = r.backward.reshape(lam, [n, 1])
        var carried = 0   # (dy_{j+1}/dy_j - I)^T lam_{j+1}, or its implicit counterpart, (n, 1)
        var passed = lam  # what multiplies the identity part
        if implicit:
            # (I - h/2 Jy_{j+1})^T mu = lam_{j+1}; lam_j = g_j + mu + h/2 Jy_j^T mu; theta: h/2 (Jt_j + Jt_{j+1})^T mu
            var half = r.backward.scale(h, Float32(0.5))
            var jy_next = r.backward.narrow(point_jac[j + 1], 1, 1, n)
            var jy_here = r.backward.narrow(point_jac[j], 1, 1, n)
            var scaled_next = r.backward.mul(jy_next, half)
            var system = r.backward.sub(identity, scaled_next)
            var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1) + ", \"transposed\": true"
            var mu = r.backward.call(String("linalg.solve"), [system, lam_column], members, [n, 1])
            var here_t = r.backward.transpose(jy_here)
            var through = r.backward.matmul(here_t, mu)
            carried = r.backward.mul(through, half)
            passed = r.backward.reshape(mu, [n])
            if of_args:
                var jt_next = r.backward.narrow(point_jac[j + 1], 1, 1 + n, k)
                var jt_here = r.backward.narrow(point_jac[j], 1, 1 + n, k)
                var both = r.backward.add(jt_here, jt_next)
                var both_t = r.backward.transpose(both)
                var through_t = r.backward.matmul(both_t, mu)
                var share = r.backward.mul(through_t, half)
                theta_bar = share if theta_bar < 0 else r.backward.add(theta_bar, share)
        else:
            var row = r.backward.narrow(states, 0, j, 1)
            var state = r.backward.reshape(row, [n])
            var h_k = List[Int]()    # h K_i
            var h_ky = List[Int]()   # h dK_i/dy_j
            var h_kt = List[Int]()   # h dK_i/dtheta
            for i in range(table.stages):  # small-loop(the stages of one step)
                var point = state
                var tau = t_here
                if i > 0:
                    var ahead = _weighted(r.backward, h_k, table.a, i * table.stages, i)
                    point = r.backward.add(state, ahead)
                    var part = r.backward.scale(h, table.c[i])
                    tau = r.backward.add(t_here, part)
                var parts: List[Int] = [tau, point]
                if k > 0:
                    parts.append(theta)
                var joined = r.backward.join(parts, 0)
                var asked = _ask_jacobian(r.backward, made, joined, -1)
                var slope = r.backward.output(asked, asks.fun, [n])          # K_i
                var jac = r.backward.output(asked, asks.jac, [n, 1 + n + k])  # by t, by y, by theta
                if i == 0 and j == 0:
                    slope_start = slope
                var jac_y = r.backward.narrow(jac, 1, 1, n)
                var by_y = jac_y
                var by_theta = -1
                if of_args:
                    by_theta = r.backward.narrow(jac, 1, 1 + n, k)
                if i > 0:
                    var before_y = _weighted(r.backward, h_ky, table.a, i * table.stages, i)
                    var through_y = r.backward.matmul(jac_y, before_y)
                    by_y = r.backward.add(jac_y, through_y)
                    if of_args:
                        var before_t = _weighted(r.backward, h_kt, table.a, i * table.stages, i)
                        var through_t = r.backward.matmul(jac_y, before_t)
                        by_theta = r.backward.add(by_theta, through_t)
                h_k.append(r.backward.mul(slope, h))
                h_ky.append(r.backward.mul(by_y, h))
                if of_args:
                    h_kt.append(r.backward.mul(by_theta, h))
            var step_y = _weighted(r.backward, h_ky, table.b, 0, table.stages)       # D_j, (n, n)
            var step_yt = r.backward.transpose(step_y)
            carried = r.backward.matmul(step_yt, lam_column)
            if of_args:
                var step_t = _weighted(r.backward, h_kt, table.b, 0, table.stages)   # E_j, (n, k)
                var step_tt = r.backward.transpose(step_t)
                var share = r.backward.matmul(step_tt, lam_column)
                theta_bar = share if theta_bar < 0 else r.backward.add(theta_bar, share)
        var carried_flat = r.backward.reshape(carried, [n])
        var seed_row = r.backward.narrow(seeds, 0, j, 1)
        var seed = r.backward.reshape(seed_row, [n])
        var summed = r.backward.add(seed, passed)
        lam = r.backward.add(summed, carried_flat)
        j -= 1
    var y0_bar = r.backward.reshape(lam, call.in_shapes[y0_at].dims())
    r.give(y0_at, y0_bar)
    if of_args and theta_bar >= 0:
        var args_bar = r.backward.reshape(theta_bar, call.in_shapes[args_at].dims())
        r.give(args_at, args_bar)
    if of_span and m >= 2:
        # the end times, by the solution's own equation (module note): tf by fun(tf, y_{m-1})^T g_{m-1}, t0 by
        # -fun(t0, y0)^T (lam_0 - g_0)
        var end_row = r.backward.narrow(states, 0, m - 1, 1)
        var end_state = r.backward.reshape(end_row, [n])
        var t_end = r.backward.narrow(times_kept, 0, m - 1, 1)
        var parts: List[Int] = [t_end, end_state]
        if k > 0:
            parts.append(theta)
        var joined = r.backward.join(parts, 0)
        var asked = _ask_jacobian(r.backward, made, joined, -1)
        var slope_end = r.backward.output(asked, asks.fun, [n])
        var end_seed_row = r.backward.narrow(seeds, 0, m - 1, 1)
        var end_seed = r.backward.reshape(end_seed_row, [n])
        var end_terms = r.backward.mul(slope_end, end_seed)
        var by_end = r.backward.sum(end_terms, [0])
        var first_seed_row = r.backward.narrow(seeds, 0, 0, 1)
        var first_seed = r.backward.reshape(first_seed_row, [n])
        var moved = r.backward.sub(lam, first_seed)
        var start_terms = r.backward.mul(slope_start, moved)
        var start_sum = r.backward.sum(start_terms, [0])
        var by_start = r.backward.scale(start_sum, Float32(-1.0))
        var ends = r.backward.join([by_start, by_end], 0)
        var span_bar = r.backward.reshape(ends, call.in_shapes[span_at].dims())
        r.give(span_at, span_bar)
    return True


# ---------------------------------------------------------------- the conditions of one call


def fn_solver_unmet(rule: Int, rec: FnRecord) raises -> String:
    """The condition of solver rule `rule` that the call `rec` describes does not meet, in words, "" when it meets it
    (module note THE CONDITIONS): a solve that did not converge (the call's own `success`). Once per solver node that
    carries a gradient."""
    for k in range(len(rec.out_names)):  # small-loop(the call's outputs: name compares only)
        if rec.out_names[k] != "success" or k >= len(rec.outs) or rec.outs[k].result == 0:
            continue
        var kept = result_at(rec.outs[k].result)
        if len(kept[].arrays[rec.outs[k].field].data) > 0 and kept[].arrays[rec.outs[k].field].data[0] == UInt8(0):
            if rule == FN_RULE_SOLVE_IVP:
                return String("the integration did not reach the end of t_span (success is False), and the "
                              + "sensitivity is that of a completed integration")
            return String("the solve did not converge (success is False), and the implicit function theorem gives "
                          + "the derivative of a converged solution only")
    return String("")


def fn_solver_failed(error: String) -> String:
    """The reason listed when the forward program of a solver rule raised `error` at this call: the matrix of the
    implicit function theorem is singular at the solution (linalg.inv's LinAlgError), or the library could not answer
    the Jacobian or the Hessian there."""
    return String("the linear system of the implicit function theorem could not be formed and solved at the solution "
                  + "(a nonsingular Jacobian or Hessian is its condition): ") + error
