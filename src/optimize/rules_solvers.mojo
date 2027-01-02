# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE SOLVERS AS FUNCTION NODES (lane w883, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d), task T5): optimize.root, optimize.minimize, optimize.least_squares, optimize.curve_fit and
integrate.solve_ivp. Written with autograd/function_rule_kit.mojo, as the rules of linear algebra are, and answered by
optimize/rule_rows_optimize.mojo and rule_rows_ivp.mojo (lane w1110b). A rule's programs hold FUNCTION NODES: the library's own least_squares,
minimize and linalg.inv, called at the solution. Nothing is differentiated a second time: every Jacobian and Hessian
below is the one the solvers themselves use (the saved program differentiated exactly by usermodel/eval.mojo), asked
for through the public function that answers it. So the bits are those of single calls of those functions on every
vendor and the host column.

THE QUESTIONS A RULE ASKS OF THE LIBRARY (each a function node; the model is the node's own saved program, made a
UserObjective once per session by {"@make": ...}):
  the values and the Jacobian of a program at a point   optimize.least_squares(fun, x0=point, max_nfev=1): scipy's
        least_squares evaluates fun and its Jacobian at x0 before its first step and stops there when max_nfev is 1
        (optimize/lsq_body.mojo: the loop breaks on `nfev >= max_nfev` before a step is tried): `fun` is the program's
        value at the point and `jac` its exact Jacobian there, in every input x0 holds
  the gradient and the Hessian of a one-valued program  optimize.minimize(fun, x0=point, method='trust-exact',
        tol=1e30): the gradient's norm is below the tolerance at once, no step is tried, `jac` is the gradient and
        `hess` the exact Hessian at x0 (optimize/trust_body.mojo `opt_trust_region`)
  the inverse of a small matrix                          linalg.inv, and linalg.cholesky of the one number that says
        whether a digit of it is left (`_inverse_of`)
Neither question moves the point: no step is tried before the answer is formed, and no bound is given that would push it
inside. A constraint's own `jac` ('2-point', NonlinearConstraint's default) is never read: its Jacobian is asked too.
THE WIDTH: the solvers and the questions are float32 on every column, so a rule's gradient has their digits, about seven
less those the system loses. t_eval and t_span given as float64 numbers are read as float32 (a session's tensors are).
(Lane w1457: but integrate.solve_ivp's discrete adjoint of a FLOAT64 solve given float64 tensors, `_solve_ivp` with
`call.wide`: its backward is written in float64, its tableau holds its float64 numbers (`_Tableau.a64` ..) and its program
is asked in float64, `_jacobian_at`.)
A step of solve_ivp has the length the solver took, in its own time since t0, when the call answers its steps
(t_eval, or dense_output=True); without them it is a difference of the answered float64 times less the first one
(`_since_start`: integrate.cumulative_trapezoid, one call when a node that carries a gradient runs), so a start far from
0 costs a step no digit either way.
A program's inputs are the variables x0 holds, in order; the numbers of args fill its LAST inputs. Two derived forms of
a saved program serve where its inputs are in another order or its output is a vector. They are a typed value of the
UserObjective's `program`, the list [form, path], never a path (usermodel/lower.mojo `um_record_value`):
  "rot"   the FIRST input moved behind the others (curve_fit's model f(xdata, *params): the parameters are then the
          variables and xdata the args)
  "dot"   one more input u of the output's shape, and the output sum(u * output): one value, whose Hessian is
          sum_i u_i Hessian(output_i)

EVERY EXTENT IS THE REAL ONE. The count of values a saved program answers (the residuals of least_squares, the values
of a constraint) is in no shape of the node, so the rule reads it from the saved program itself (`_answers`: the
program's record, once per binding); the count of a solver's own steps with t_eval is the extent of the call's `ts`
output, which the session hands the rule (`fn_solver_extent`, part of the binding's signature). No value below is
written with a placeholder extent.

THE IMPLICIT FUNCTION THEOREM. Where F(x, theta) = 0 holds at the solution x and A = dF/dx is not singular,
dx = -A^-1 (dF/dtheta) dtheta: the gradient of theta is -(A^-1 B)^T g, B = dF/dtheta, g the incoming gradient of x. The
forward program forms M = A^-1 B once; the backward program is two products. A gradient is formed only for an input
that requires one (the kit's `wants`), and a rule with nothing to give asks the library nothing.
  optimize.root(fun, x0, args={"@value": i})          F = fun(x, theta). One Jacobian of fun at (x, theta): its first
        n columns are A, the rest B.
  optimize.minimize(fun, x0, args_0={"@input": i})    F = the gradient of fun in x. One Hessian of fun at (x, theta):
        its block (x, x) is A, its block (x, theta) is B. Theta is args_0, args_1 and args_2 one behind another; numbers
        of the call stand in it as constants, here and in root's and least_squares' args.
  optimize.least_squares(fun, x0, args={"@value": i}) F = J_x^T r. d(J_x^T r) = J_x^T J dz + sum_i r_i d(grad_x r_i),
        so the matrix is J^T J + K, K = sum_i r_i Hessian(r_i), the Hessian of the "dot" form with u = r. The
        Gauss-Newton matrix J^T J alone is NOT the derivative of a fit with residuals left: K is never dropped.
  optimize.curve_fit(f, xdata, ydata, p0, sigma)      the parameters minimize sum_i ((f_i(xdata, p) - y_i) / s_i)^2:
        F = J^T W r, r = f - y, W = diag(1 / s^2), J = df/dp. A = H = J^T W J + sum_i (W r)_i Hessian_p(f_i).
        dF/dy = -J^T W: the gradient of ydata is (H^-1 J^T W)^T g. dF/ds_i = -2 J_i^T r_i / s_i^3: the gradient of
        sigma is 2 (r / s) times the same vector, summed when sigma is one number. With sigma the points' covariance
        matrix C, W = C^-1 and dF = -J^T W dC W r: the gradient of C is ((H^-1 J^T W)^T g)(W r)^T, gathered onto the
        lower triangle, the one the fit reads.
        dF/dx = J^T W (df/dx) + sum_i (W r)_i d2f_i/dp dx: the gradient of xdata is -(H^-1 dF/dx)^T g. It needs the
        model's derivatives in xdata, so when (and only when) xdata requires a gradient the two questions are asked
        with xdata among the variables: a Jacobian of m x (mx + n) and a Hessian of (mx + n)^2 words.
  x0, p0 (and root's diag, minimize's starting matrices): a converged solution does not depend on where the solve
        began; no gradient is given, which the kit answers as zeros.

BOUNDS (the active-set form). A variable a bound HOLDS at the solution stays there under a small change of theta when
its multiplier, the cost's gradient in it, is not 0; the theorem then holds on the FREE variables: A and B with the
active rows and columns taken out, which the programs write as A masked to the free block with a 1 on each active
diagonal place, and B with the active rows 0. Served for least_squares and curve_fit (bounds_lower, bounds_upper) and
minimize (bounds).
  WHICH VARIABLES (`_on_bound`). The reflective trust-region method of least_squares ends strictly inside its bounds,
  the projected methods on them, and a free variable may lie near one (a rate of 1e-5 whose lower bound is 0). So a
  bound holds a variable when the variable is near it, within ACTIVE (1 + |x|), AND the cost pushes it there: a Newton
  step of the variable alone, -g_i / H_ii, would use half its distance to the bound or more. A variable whose step stays
  inside that is free, however near the bound; that test has no unit. A bound the cost pushes AWAY from is never crossed,
  whatever the sign of H_ii (a cost may be concave where a bound holds it). A variable exactly on a bound has no distance:
  it is held unless the cost pulls it off by more than a multiplier's 0. Where constraints stand beside the bounds g is
  the Lagrangian's gradient: the constraints' multipliers are formed with every near variable held, and the test is then
  made with them (`_rejudged`).
  THE GUARD refuses, in words, before a backward writes a gradient: a held variable whose multiplier is 0 (up to
  DEGENERATE |J_i| |r| for a fit, a cosine; up to DEGENERATE (1 + the largest gradient) for minimize): the active set is
  degenerate; a step that crosses a bound the variable is not near; under constraints, a Lagrangian's gradient that is
  not 0 on the free variables (`_unsettled`): some active row or bound was not found. A variable whose two bounds are one
  number is held whatever its multiplier is.

WHAT AN ACTIVE LIMIT GIVES. The solution moves with the limits that hold it, so a bound, or a row of the linear
constraints, that requires a gradient gets one (0 where it holds nothing). With P the free variables and dx_A = d(bound):
dx_P = -(H_PP)^-1 H_PA d(bound), and under constraints the border's block times -J_A d(bound) beside it. For a row
[type | a | b] with the multiplier l: the bordered system below has da l in the rows of x and da x - db in its own, so
with p and q the two blocks of its inverse's answer to g the gradient of a is -(l p + q x) and that of b is q. The type
is a word, and a variable whose two bounds are one number refuses the gradient of the bounds (they move together only).

CONSTRAINTS of minimize: ONE rule for every form, the Karush-Kuhn-Tucker system on the active set. The forms, each a
block of rows c(x) with its Jacobian J:
  constraints (the array (k, n + 2) of rows [type | A's row | b])   c = A x - b; type 0 and -1: c = 0, 1 and 2: c >= 0
  eq_constraint (a UserObjective)                                    every value 0
  ineq_constraint (a UserObjective)                                  every value at least 0
  ineq_constraint (a NonlinearConstraint(fun, lb, ub))               lb <= c <= ub; a row with lb = ub is an equality
and any of them together. A row is ACTIVE when it is an equality or its value is within HELD of its limit. With J the
active rows on the free variables, the multipliers are those of the solution's own stationarity,
lam = -(J J^T)^-1 J grad f; the Hessian is the Lagrangian's, H = Hessian(f) + sum_i lam_i Hessian(c_i) (the "dot" form
of each constraint program with u = its block of lam; a linear row has no curvature); and the solution moves by the
bordered system
        [ H   J^T ] [ dx   ]     [ B dtheta ]
        [ J   0   ] [ dlam ] = - [ 0        ]
whose inverse's block (x, x) times B is M. A row that is not active has its row and column of the border replaced by a
-1 on its diagonal (it moves nothing). The system is singular exactly where the theorem does not hold (the Hessian
singular on the constraints' tangent space, or active rows that are not independent): `_inverse_of`'s error is listed
and the backward refused in words. An active inequality whose multiplier is 0 to DEGENERATE is refused by the guard, as a
bound is; with bounds, a bound's multiplier is the Lagrangian's gradient there.

integrate.solve_ivp(fun, t_span, y0, args): THE DERIVATIVE OF THE SOLVER'S OWN STEPS. The answered step sequence is
REPLAYED, never chosen again: a fixed list of session operations, so the same words on every device. The step count
and every step's length are held as the solve chose them: the controller's lengths do depend on the inputs, through its
error estimates, and what that adds is the derivative of the state at a time in where the steps are cut, which is of the
size of the error the tolerance allows (0 for steps that first_step and max_step fix). The last step ends at tf, so its
length is tf - t_{m-2}: a step the controller cut to end there, or one that lands there, whose derivative in tf is then
the one from below (from above, one more step of no length would follow).
  THE METHODS: RK45, RK23, DOP853 (one tableau, core/rk_tableau.mojo, the solver's own). One step is
    y_{j+1} = y_j + h sum_i b_i K_i, K_i = fun(t_j + c_i h, Y_i, theta), Y_i = y_j + h sum_{l<i} a_il K_l. With Jt_i,
    Jy_i, Jth_i the Jacobian of fun at stage i in t, y and theta (one question a stage):
        d(h K_i)/dy_j    = h Jy_i (I + sum_l a_il d(h K_l)/dy_j)
        d(h K_i)/dtheta  = h (Jth_i + Jy_i sum_l a_il d(h K_l)/dtheta)
        d(h K_i)/dt_j    = h (Jt_i + Jy_i sum_l a_il d(h K_l)/dt_j)
        d(h K_i)/dh      = K_i + h (c_i Jt_i + Jy_i sum_l a_il d(h K_l)/dh)
    the exact derivative of the numbers those steps answer, up to rounding.
  THE IMPLICIT METHODS. 'Radau' has its rule in optimize/rules_implicit_ivp.mojo (lane w1100): each step by the implicit
    function theorem on its own stage equations, one linear solve with the transpose of the step's matrix, the stages
    read off the step's interpolant, which the solve keeps for a recording node; its note says what that derivative is
    and is not. 'BDF' AND 'LSODA' (and integrate.odeint, and any method under adjoint='continuous') have the CONTINUOUS
    ADJOINT, optimize/rules_adjoint_ivp.mojo: the adjoint equations integrated backward by the same method; its note
    says why their steps have no discrete rule and what accuracy the continuous one has. None of the three comes to
    `_solve_ivp` below.
  BACKWARD: every stage i of a step has a seed u_i, the gradient of the loss in h K_i: b_i lam_{j+1}, plus (t_eval)
    what the requested times inside the step give it. Then the gradient of theta gains sum_i (d(h K_i)/dtheta)^T u_i,
    lam_j = g_j + lam_{j+1} + sum_i (d(h K_i)/dy_j)^T u_i, and the gradient of y0 is lam_0.
  t_span = (t0, tf), t_eval None: a step's start moves with t0 (every t_j = t0 + the held lengths) and the last step's
    length is tf - t_{m-2}: the gradient of tf is the last step's sum_i (d(h K_i)/dh)^T u_i, and that of t0 is
    sum_j sum_i (d(h K_i)/dt_j)^T u_i less the gradient of tf.
  t_eval (the call made with dense_output=True, so that it answers `interpolants`, whose rows hold each step's start,
    end and length in the solver's own time and its start state): a requested time t_e in step j has
    y(t_e) = y_j + sum_i W_i(x) h K_i, x = (t_e - t_j) / h, the step's own interpolant (optimize/dense_steps.mojo:
    RK45's and RK23's powers of x with the tableau's P; DOP853's seven terms in x and 1 - x by turns over its sixteen
    stages), linear in the h K_i. Its seed g_e reaches lam_j directly and stage i by W_i(x) g_e. The step of a time is
    chosen by comparisons of the times, as the solver's own search does; at a step's end both neighbors' interpolants
    give the same state and the same derivative. No second integration: the stages are the ones a step-end rule asks.
    Without dense_output the solve keeps no steps, and the backward is refused in words that say to ask for them.
    The gradient of t_e is g_e^T sum_i W_i'(x) K_i, the interpolant's own slope. That of t_span has the terms above and
    what moves x: a step's start by -1 / h each time of the step, the last step's length by -x / h. Where t0 = tf there
    is no step and no slope: refused by the guard.
  WHY THIS FORM (cost, and the same bits on every vendor). The continuous adjoint needs the state between the steps and
    a second integration whose steps a tolerance would choose again, and the library answers whole Jacobians, not
    vector products, so an adjoint saves no Jacobian. All of the work is in the BACKWARD program: a forward that is
    never differentiated pays the copies of what it keeps and, where the call did not answer its steps, one small call
    (`_since_start`). In the backward, what is the same for every step
    (the steps' times, each requested time's own step and place in it, the interpolant's terms there) is formed once,
    before the steps.
  THE STEP COUNT. A rule's program is bound once per node, output, shapes and (here) step count, as every rule's, and
    holds the steps one after another. A custom operation's program may hold no loop (autograd/nn_cbw.mojo
    `_check_program`: no scan, so that no function reaches itself). So the memory grows with the steps, and past
    DISCRETE_STEPS a backward is refused in words that name the bounded form, adjoint='continuous'.

THE CONDITIONS, AND WHERE THEY ARE REFUSED. The theorem holds at a CONVERGED solution with a NONSINGULAR system:
  - `fn_solver_unmet` reads the call's own `success` when the node runs in a recording session;
  - the forward program inverts the system, so a singular one, exactly or to float32's precision (`_inverse_of`), is met
    there, before any backward;
  - the guard, for a degenerate or unknown active set, an implicit method, t_eval without the solver's steps, and an
    integration of no length.
In each case the output is listed with the reason and a backward whose loss depends on it is refused in those words
BEFORE it writes a gradient (autograd/ops_api.mojo `_function_graph`, `_function_refuse`); a result used as a constant
refuses nothing. Arguments with no rule (a loss that is not 'linear'; nan_policy='omit'; events of
solve_ivp; minimize's built-in objectives) answer False: the function node's standard refusal names the function. A BATCH
OF STARTS (x0 of shape (starts, n)) of root and minimize, and states as the rows of y0 for solve_ivp's continuous
adjoint, have the rule of one problem once a problem (lane w1301c: A BATCH OF PROBLEMS, above `fn_solver_rule`).
What this costs a call: nothing outside a recording session, and nothing where no input requires a gradient (the session
never asks for the rule). A recorded node whose input requires one pays the questions and the inverse when it runs, since
the conditions above are read there; solve_ivp's replay is in the backward alone.

CARE. `fn_solver_rule_find`: a few string compares once per function node per session. `fn_solver_rule`: once per node,
output and set of shapes (it reads a constraint's or residual program's record once there). `fn_solver_unmet` and
`fn_solver_extent`: once per solver node that carries a gradient, a few name compares and one read. Nothing here runs
per element, and a session without a solver node never enters this module. State: none.
UNSAFE MEMORY OPERATIONS: none."""
from std.memory import bitcast  # (audit w1457a: a tableau's 64 bits as the float64 they are, `_tableau_number`)
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_NUMBER, JSON_STRING, JSON_OBJECT, json_parse, json_kind, json_count, json_member,
    json_number_int, json_string,
)
from core.json_schema_value import json_schema_value
from core.member_schema_types import (
    SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_NONE,
)
from core.result_store import result_at
from core.verify_c import verify_c_function_find, verify_c_function_describe, verify_c_function_output
from core.rk_tableau import rk45_a, rk45_b, rk45_c, rk45_p, rk23_words, dop853_words, rk_tab_c, rk_tab_dense
from autograd.function_node_words import FnOut, FN_KEPT_NUMBER  # lane w1110 (was function_node's, with its FnRecord)
from autograd.function_rule_kit import (
    RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_EQ, RULE_GE, RULE_LE, RULE_GT, RULE_EPS,
)
from autograd.rankn import ShapeN  # lane w1301c: a problem's shapes (`solver_problem_call`)
from autograd.function_node_words import OPS_FUNCTION_OUTPUT  # audit w1333: `_asks_the_call`
# the node's arguments, read by the rule of every function that takes a program (the names this family's rules call are kept), and how many
# values a program answers (module note EVERY EXTENT IS THE REAL ONE)
from optimize.program_answers import program_answers as _answers
from optimize.rule_arguments import (
    rule_absent as _absent, rule_named_only as _named_only, rule_objective as _made, rule_program_of as _program_of,
    rule_text_is as _text_is, rule_truth as _truth,
)

#: the rules of this module (autograd/function_rules.mojo's numbers continue: the statistics' end at 8879)
comptime FN_RULE_SOLVERS = 8880
comptime FN_RULE_ROOT = 8880
comptime FN_RULE_MINIMIZE = 8881
comptime FN_RULE_LEAST_SQUARES = 8882
comptime FN_RULE_CURVE_FIT = 8883
comptime FN_RULE_SOLVE_IVP = 8884
#: lane w1100 (audit w1100a): integrate.odeint, by the continuous adjoint (optimize/rules_adjoint_ivp.mojo); 8885 was no
#: rule's (the metrics begin at 8886)
comptime FN_RULE_ODEINT = 8885
comptime FN_RULE_SOLVERS_LAST = 8885
#: integrate.forward_sensitivity's (optimize/rules_sensitivity.mojo), whose extent and condition are solve_ivp's
comptime FN_RULE_SENSITIVITY = 22872
comptime _NO_RULE = -1

#: near a bound: within the square root of float32's spacing, 2^-23, of 1 + |x| (module note BOUNDS). A cost is flat to
#: second order at its minimum, so values that agree to one spacing place x no closer than the spacing's square root
comptime ACTIVE = Float32(3.4526698e-4)
#: a multiplier that is 0: up to the same square root, of 1 + the largest gradient, or for a fit of |J_i| |r| (the cosine
#: between the residuals and the variable's column). The 1 is minimize's own: its gradient tests are absolute (gtol 1e-5
#: by default, thirty times below), so a gradient of a cost of that size says nothing about a multiplier
comptime DEGENERATE = Float32(3.4526698e-4)
#: the Lagrangian's gradient is 0 on the free variables to this part of the terms `_unsettled` names. A solver that stops
#: where the value falls by less than f ends within sqrt(2 f / H) of the solution, with a gradient up to
#: sqrt(2 f H) <= sqrt(2 f) (1 + H) / 2: for SLSQP's default ftol, 1e-6, 7.1e-4 (1 + H), and for a value good to float32's
#: spacing 2.4e-4 (1 + H). LOOSE is the fourth root of the spacing (the square root of ACTIVE), rounded down to one digit:
#: fourteen times the first, which leaves room for the variables H's diagonal does not show
comptime LOOSE = Float32(0.01)
#: an inequality is active: its value is within this of its limit, the square root of float32's spacing as ACTIVE is (the
#: solvers end a constrained solve with a violation of about 1e-6; a row this near that does not press is refused as
#: degenerate, never differentiated as free, and one further off that does press is found by `_unsettled`)
comptime HELD = Float32(3.4526698e-4)
#: a limit given as an infinity, as float32 holds it
comptime _FAR = Float32(3.0e38)

comptime _DEGENERATE_WORDS = "a variable is on its bound, or a constraint at its limit, and the cost does not press it there (its multiplier is 0 to float32's precision), or the cost still falls where neither holds the solution, or two bounds that require a gradient are one number: the active set is degenerate or not known, and the solution has no two-sided derivative"
comptime _DENSE_WORDS = "with t_eval the states are read off the interpolants of the solver's own steps, which the backward replays: call integrate.solve_ivp with dense_output=True, so that it answers its steps (ts, interpolants)"
comptime _POINT_WORDS = "the two times of t_span are one float32 number, so the integration has no length, and a state read off it has no derivative in t_span or t_eval"

#: the forms of a constraint of minimize (module note CONSTRAINTS)
comptime _LINEAR = 0
comptime _EQUAL = 1
comptime _LEAST = 2
comptime _BETWEEN = 3

#: where a step's start state begins in a row of solve_ivp's `interpolants` (optimize/dense_steps.mojo DS_HEAD: the
#: row's head of eight words, then c_0, the state the step starts from), and the head's words that are read here: the
#: step's end, its start and its length, in the solver's own time (since t0, along the integration)
comptime _ROW_HEAD = 8
comptime _ROW_END = 2     # DS_T
comptime _ROW_START = 3   # DS_FROM
comptime _ROW_LENGTH = 4  # DS_H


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
    if name == "integrate.odeint":
        return FN_RULE_ODEINT
    return _NO_RULE


# ---------------------------------------------------------------- the node's arguments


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
    var slopes: Int    # sensitivity.evaluate: the slopes (lane w1457: the first question of a float64 program; `_asks_float64`)

    def __init__(out self):
        self.fun = -1
        self.jac = -1
        self.gradient = -1
        self.hess = -1
        self.slopes = -1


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


def _asks_float64(mut a: _Asks) raises:
    """Lane w1457 (lane w1456's task F1): where the FLOAT64 form of the first question answers its slopes. A float64
    program asks sensitivity.evaluate, which runs a saved program in float64 at the rows it is given (optimize.least_squares
    reads its point as float32). One lookup, once per binding of a rule of a float64 call; no other binding asks it."""
    var evaluate = verify_c_function_find(String("sensitivity.evaluate"))
    a.slopes = _output_named(evaluate, String("dYdX"))


def _jacobian_at(mut p: RuleProgram, made: String, point: Int, asks: _Asks, m: Int, mut jac: Int) raises -> Int:
    """THE FIRST QUESTION IN THE PROGRAM'S WIDTH, at the vector `point` (no args lent): answers the program's values, (m,),
    and into `jac` its Jacobian, (m, the point's count). A float32 program: `_ask_jacobian` and its two outputs, word for
    word what every caller wrote. A FLOAT64 program (lane w1457): sensitivity.evaluate at the point as its one row with
    gradient=True: Y is (1,) for a program of one value and (1, m) otherwise, dYdX (1, d) or (1, m, d); float64 numbers,
    reshaped. (A program that calls functions of the library never reaches here in float64: the solve itself refuses it,
    optimize/ivp_fn_entry.mojo.) One node a question, program building, once per binding: as the question was."""
    var d = p.dim(point, 0)
    if not p.wide:
        var asked = _ask_jacobian(p, made, point, -1)
        var values = p.output(asked, asks.fun, [m])
        jac = p.output(asked, asks.jac, [m, d])
        return values
    if asks.slopes < 0:
        raise Error("RuntimeError: a derivative rule's float64 question found no sensitivity.evaluate (a defect of the "
                    + "rule, not of the call)")
    var numbers = p.widened(point)
    var row = p.reshape(numbers, [1, d])
    var members = String("\"func\": ") + made + ", " + rule_mark(String("X"), 0) + ", \"gradient\": true"
    var given: List[Int] = [row]
    var answered: List[Int] = [1]
    var sloped: List[Int] = [1]
    if m > 1:
        answered.append(m)
        sloped.append(m)
    sloped.append(d)
    var called = p.call(String("sensitivity.evaluate"), given, members, answered)
    var slopes = p.output(called, asks.slopes, sloped)
    jac = p.reshape(slopes, [m, d])
    return p.reshape(called, [m])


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
    """Value `v` of the forward program, for the backward (before `RuleBuild.gradient`). (Lane w1463: the kit's
    `keep_value`, which holds the three statements that stood here and, in a float64 call, the value's width.)"""
    return r.keep_value(v)


def _refuse_always(mut r: RuleBuild, words: String) raises:
    """The rule has no derivative for these arguments, whatever the numbers: the guard refuses every backward through
    the node, in `words` (an implicit method of solve_ivp; t_eval without the solver's steps)."""
    var always = r.guard.full([1], Float32(1))
    r.refuse_if(always, words)


# ---------------------------------------------------------------- bounds: the active set


struct _Cost(Copyable, Movable):
    """What a bounded solution's active set is judged by, a value a variable, (n,) (module note BOUNDS)."""
    var gradient: Int   # the cost's gradient
    var curve: Int      # the diagonal of its Hessian (of J^T W J for a fit)
    var floor: Int      # the size up to which a gradient is 0: for a fit DEGENERATE |J_i| |r|, (n,); for minimize
                        # DEGENERATE `steepest`, (1,)
    var steepest: Int   # minimize: 1 + the largest gradient, (1,)

    def __init__(out self):
        self.gradient = -1
        self.curve = -1
        self.floor = -1
        self.steepest = -1


def _fit_cost(mut p: RuleProgram, weighted_jt: Int, jac_t: Int, residuals: Int, weighted_r: Int, n: Int,
              m: Int) raises -> _Cost:
    """The cost |r|^2 / 2 of a fit, from J^T W and J^T (n, m), r and W r (m,). The floor is a cosine's: it does not
    change with the units of the data or of a parameter."""
    var c = _Cost()
    var column = p.reshape(residuals, [m, 1])
    var along = p.matmul(weighted_jt, column)
    c.gradient = p.reshape(along, [n])
    var squares = p.mul(weighted_jt, jac_t)
    var each = p.sum(squares, [1])
    c.curve = p.reshape(each, [n])
    var parts = p.mul(weighted_r, residuals)
    var total = p.sum(parts, [0])
    var lengths = p.sqrt(c.curve)
    var size = p.sqrt(total)
    var most = p.mul(lengths, size)
    c.floor = p.scale(most, DEGENERATE)
    return c^


def _minimum_cost(mut p: RuleProgram, asked: Int, hess: Int, n: Int, k: Int, asks: _Asks, judged: Bool) raises -> _Cost:
    """The cost of minimize, from its second question `asked` at (x, theta) and that question's Hessian. `judged`: with
    the sizes a bound or a whole active set is judged by (constraints alone ask the forward program for none)."""
    var c = _Cost()
    var slope = p.output(asked, asks.gradient, [n + k])
    c.gradient = p.narrow(slope, 0, 0, n)
    var identity = p.pattern(n + k, RULE_EQ)
    var only = p.mul(hess, identity)
    var each = p.sum(only, [1])
    var line = p.reshape(each, [n + k])
    c.curve = p.narrow(line, 0, 0, n)
    if judged:
        var steep = p.abs(c.gradient)
        var largest = p.largest(steep, [0])
        var one = p.number(largest, Float32(1))
        c.steepest = p.add(largest, one)
        c.floor = p.scale(c.steepest, DEGENERATE)
    return c^


struct _Box(Copyable, Movable):
    """The bounds of n variables at the solution, each a vector (n,) of 1.0 and 0.0 (module note BOUNDS)."""
    var on: Int       # the variable is held by a bound
    var low: Int      # by the lower one (-1: no lower bounds)
    var high: Int     # by the upper one (-1: no upper bounds)
    var fixed: Int    # its two bounds are one number (-1: not both given)
    var missed: Int   # the cost carries it past a bound it is not near (-1: not judged, under constraints)

    def __init__(out self):
        self.on = -1
        self.low = -1
        self.high = -1
        self.fixed = -1
        self.missed = -1


def _one_side(mut p: RuleProgram, room: Int, push: Int, twice_curve: Int, slack: Int, near: Int,
              mut missed: Int) raises -> Int:
    """1.0 where one bound holds a variable: it is within `near` of it (`room`: the distance) and, where `push` >= 0 (the
    cost's push toward the bound: its gradient for a lower bound, minus it for an upper), a Newton step of the variable
    alone would use half the room or more (`twice_curve`: twice the cost's second derivative, 0 for a negative one, so
    that a cost that pushes away crosses no bound, however it is curved). A variable ON the bound has no room: it is held
    unless the cost pulls it off by more than a multiplier's 0 (`slack`: minus that size), and the guard judges the
    multiplier. An infinite room is never crossed (0 times it is not a number, and no comparison holds). The step past a
    bound that is not near is added to `missed`."""
    var at = p.compare(RULE_LE, room, near)
    if push < 0:
        return at
    var reach = p.mul(twice_curve, room)
    var half = p.scale(reach, Float32(0.25))
    var none = p.number(at, Float32(0))
    var touching = p.compare(RULE_LE, room, none)
    var least = p.pick(touching, slack, half)
    var crosses = p.compare(RULE_GE, push, least)
    var held = p.mul(at, crosses)
    var past = p.sub(crosses, held)
    missed = past if missed < 0 else p.add(missed, past)
    return held


def _on_bound(mut p: RuleProgram, x: Int, lo: Int, hi: Int, cost: _Cost, alone: Bool) raises -> _Box:
    """The bounds `lo` and `hi` (each a vector of n or of 1, -1: not given) of the solution `x` (n,). `alone`: no
    constraint stands beside them, so the cost's own gradient says which bound holds a variable; else a variable near a
    bound is taken as held, which is what the constraints' multipliers are first formed with (`_rejudged` then asks again
    with the Lagrangian's gradient). An infinite bound is never met."""
    var box = _Box()
    var n = p.dim(x, 0)
    var size = p.abs(x)
    var ones = p.full([n], Float32(1))
    var scale = p.add(size, ones)
    var near = p.scale(scale, ACTIVE)
    var twice_curve = -1
    var slack = -1
    if alone:
        var bend = p.abs(cost.curve)
        twice_curve = p.add(cost.curve, bend)
        slack = p.scale(cost.floor, Float32(-1.0))
    if lo >= 0:
        var above = p.sub(x, lo)
        box.low = _one_side(p, above, cost.gradient if alone else -1, twice_curve, slack, near, box.missed)
    if hi >= 0:
        var below = p.sub(hi, x)
        var push = -1
        if alone:
            push = p.scale(cost.gradient, Float32(-1.0))
        box.high = _one_side(p, below, push, twice_curve, slack, near, box.missed)
    if lo >= 0 and hi >= 0:
        var same = p.compare(RULE_EQ, lo, hi)
        box.fixed = p.mul(same, ones)
        box.low = p.pick(box.fixed, ones, box.low)
        box.high = p.pick(box.fixed, ones, box.high)
        if box.missed >= 0:
            var loose = p.sub(ones, box.fixed)
            box.missed = p.mul(box.missed, loose)
    var on = box.low
    if on < 0:
        on = box.high
    elif box.high >= 0:
        on = p.add(on, box.high)
    var none = p.number(x, Float32(0))
    var free = p.compare(RULE_EQ, on, none)
    box.on = p.sub(ones, free)
    return box^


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


def _any(mut p: RuleProgram, flag: Int) raises -> Int:
    """One value, (1,): the largest of `flag`, a vector or a column."""
    var worst = p.largest(flag, [0])
    return p.reshape(worst, [1])


def _unpressed(mut p: RuleProgram, on: Int, multiplier: Int, floor: Int) raises -> Int:
    """One value, (1,): 1.0 when a place marked in `on` has a `multiplier` that is 0, else 0.0 (module note BOUNDS): its
    size is at most `floor`, or (`floor` -1) DEGENERATE of 1 + the largest one. `on` and `multiplier` are of one shape,
    a vector or a column."""
    var size = p.abs(multiplier)
    var least = floor
    if floor < 0:
        var largest = p.largest(size, [0])
        var one = p.number(largest, Float32(1))
        var scale = p.add(largest, one)
        least = p.scale(scale, DEGENERATE)
    var slack = p.compare(RULE_LE, size, least)
    var flag = p.mul(slack, on)
    return _any(p, flag)


def _box_flag(mut p: RuleProgram, box: _Box, multiplier: Int, floor: Int, of_bounds: Bool) raises -> Int:
    """The guard's value for the bounds, (1,), not 0: a bound that holds a variable without pressing it (`multiplier`,
    (n,)), a bound the cost crosses though the variable is not near it, or (`of_bounds`: the bounds require a gradient)
    two bounds that are one number, which can only move together."""
    var on = box.on
    if box.fixed >= 0:
        var one = p.number(box.fixed, Float32(1))
        var apart = p.sub(one, box.fixed)
        on = p.mul(on, apart)
    var flag = _unpressed(p, on, multiplier, floor)
    if box.missed >= 0:
        var past = _any(p, box.missed)
        flag = p.add(flag, past)
    if of_bounds and box.fixed >= 0:
        var joined = _any(p, box.fixed)
        flag = p.add(flag, joined)
    return flag


def _unsettled(mut p: RuleProgram, balance: Int, on: Int, cost: _Cost, x: Int) raises -> Int:
    """The guard's value for the active set under constraints, (1,): 1.0 when the Lagrangian's gradient `balance` (n,) is
    not 0 on a variable no bound holds (`on` -1: every one), so that some active row or bound was not found (its value
    lies further than HELD from its limit): beyond LOOSE of 1 + the largest gradient of the cost, and of what LOOSE
    (1 + |x|) of the variable changes in it."""
    var size = p.abs(balance)
    var one = p.number(balance, Float32(1))
    var length = p.abs(x)
    var reach = p.add(length, one)
    var bend = p.abs(cost.curve)
    var change = p.mul(bend, reach)
    var scale = p.add(cost.steepest, change)
    var most = p.scale(scale, LOOSE)
    var flag = p.compare(RULE_GT, size, most)
    if on >= 0:
        var free = p.sub(one, on)
        flag = p.mul(flag, free)
    return _any(p, flag)


def _inverse_of(mut p: RuleProgram, system: Int, size: Int) raises -> Int:
    """The inverse of the (size, size) matrix `system` of the theorem, by linalg.inv, met where the forward program runs:
    an exactly singular one raises there, and so does one that is singular to float32's precision. The measure is the
    largest diagonal value of |system^-1| |system|, how many times a relative error of the matrix grows in the answer; it
    does not change when a variable or an equation is given in other units (the diagonal of D^-1 |A^-1| |A| D is that of
    |A^-1| |A|), so a parameter of 1e6 beside one of 1e-6 refuses nothing. The one value 1 - 8 size eps times it is
    factored by linalg.cholesky, which raises where it is not positive: less than one digit is left (`fn_solver_failed`
    gives the words)."""
    var inverse = p.call(String("linalg.inv"), [system], rule_mark(String("a"), 0), [size, size])
    var inverse_size = p.abs(inverse)
    var system_size = p.abs(system)
    var grown = p.matmul(inverse_size, system_size)
    var identity = p.pattern(size, RULE_EQ)
    var only = p.mul(grown, identity)
    var each = p.sum(only, [1])
    var worst = p.largest(each, [0])
    var lost = p.scale(worst, Float32(-8.0) * Float32(size) * RULE_EPS)
    var one = p.number(lost, Float32(1))
    var left = p.add(one, lost)
    _ = p.call(String("linalg.cholesky"), [left], rule_mark(String("a"), 0), [1, 1])
    return inverse


# ---------------------------------------------------------------- a linear solve in float64 (lane w1463)
# THE LINEAR SYSTEM OF A FLOAT64 RULE. The library's dense solves (linalg.solve, linalg.inv) compute in float32, and a
# rule's program holds no loop and no kernel of its own. A float64 program therefore solves M x = b by ITERATIVE
# REFINEMENT FROM THE FLOAT32 INVERSE (Wilkinson's scheme; Moler, "Iterative refinement in floating point", J. ACM 14,
# 1967; Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., chapter 12), written with the float64
# operations a rule's program has:
#     X   = linalg.inv of M rounded to float32 (one call, float32)
#     x_0 = X b,        x_{i+1} = x_i + X (b - M x_i)        every product, difference and sum in float64
# The error obeys e_{i+1} = (I - X M) e_i and e_0 = (I - X M) x exactly, so after REFINE_SWEEPS sweeps
#     ||x_K - x|| <= rho^(K + 1) ||x||,        rho = ||I - X M||  (the infinity norm)
# up to the rounding of the float64 operations themselves, which is what any float64 solve of the system has (Higham,
# theorem 12.1: the refined solution's error is of the order of the system's condition times float64's unit).
# With K = 7 sweeps and rho <= REFINE_CONTRACTION = 0.01: rho^8 <= 1e-16 < 2^-53, float64's unit.
# THE CONDITION rho <= 0.01 IS MET WHERE THE NODE RUNS (`_refinable`, in the rule's FORWARD program, beside the
# theorem's own condition `_inverse_of`), by a bound computed in float32 from what that program already holds. With
# u = 2^-24 (float32's unit), Mt = M rounded to float32, N the system's order, and the float32 results
# Ph = fl(X Mt), Rh = fl(I - Ph):
#     |M - Mt|      <= u / (1 - u) |Mt|                 (rounding to nearest)
#     |Ph - X Mt|   <= gamma_N |X| |Mt|,  gamma_N = N u / (1 - N u)      (Higham, (3.13): any order of the sums)
#     |I - Ph|      <= |Rh| / (1 - u)
#  => |I - X M|     <= |Rh| / (1 - u) + (gamma_N + u / (1 - u)) |X| |Mt|
#  => rho           <= (1 + 2^-7) (r + (N + 1) u G),   r = ||Rh||, G = || |X| |Mt| ||, for N <= REFINE_ORDER = 2^14
# (N u <= 2^-10 there; the float32 row sums that give r and G are themselves low by at most gamma_N each, inside the
# same factor). The program tests 1.0625 (r + (N + 1) u G) <= 0.01 (1.0625 = 1 + 2^-4 covers 1 + 2^-7 and the test's own
# three float32 operations) and raises where it does not hold: the matrix is then too ill-conditioned for a float64
# solve started from its float32 inverse (its condition is above some 1e4 / N), the session lists that as the reason
# and refuses the backward in words (`fn_solver_failed`). An entry of M below float32's least normal number is rounded
# with an absolute error below 1.5e-45, which the relative bound does not count; it moves rho by less than that times
# ||X||.
# COST, of a float64 rule alone: one float32 inverse and one float32 product more in the forward; in the backward one
# float32 inverse and fifteen float64 products of a matrix with a column (each N^2 numbers) a solve.
comptime REFINE_SWEEPS = 7
comptime REFINE_CONTRACTION = 0.01
comptime REFINE_ORDER = 16384


def _refinable(mut p: RuleProgram, system: Int, size: Int) raises:
    """The conditions of a float64 rule's linear solve with the (size, size) float64 matrix `system`, met where the
    forward program runs: the theorem's own (`_inverse_of`, of the matrix rounded to float32) and the refinement's
    (the note above): each raises where it fails. Nothing is kept. Program building, once per binding of a float64
    rule; float32 operations."""
    if size > REFINE_ORDER:
        raise Error("ValueError: a linear system of " + String(size) + " unknowns is past what a float64 derivative "
                    + "rule solves by refinement (" + String(REFINE_ORDER) + "): the gradient of this float64 call "
                    + "is not served in this form")
    var rounded = p.narrowed(system)
    var was = p.float32_on()
    var inverse = _inverse_of(p, rounded, size)
    var product = p.matmul(inverse, rounded)
    var identity = p.pattern(size, RULE_EQ)
    var left_over = p.sub(identity, product)
    var left_size = p.abs(left_over)
    var left_rows = p.sum(left_size, [1])
    var left_worst = p.largest(left_rows, [0])          # r
    var inverse_size = p.abs(inverse)
    var rounded_size = p.abs(rounded)
    var grown = p.matmul(inverse_size, rounded_size)
    var grown_rows = p.sum(grown, [1])
    var grown_worst = p.largest(grown_rows, [0])        # G
    var rounding = p.scale(grown_worst, Float32(size + 1) * Float32(0.5) * RULE_EPS)
    var bound = p.add(left_worst, rounding)
    var spent = p.scale(bound, Float32(-1.0625 / REFINE_CONTRACTION))
    var one = p.number(spent, Float32(1))
    var room = p.add(one, spent)
    _ = p.call(String("linalg.cholesky"), [room], rule_mark(String("a"), 0), [1, 1])
    p.float32_off(was)


def _solved(mut p: RuleProgram, system: Int, right: Int, size: Int) raises -> Int:
    """The solution of system x = right, (size, size) and (size, 1). A float32 program: the one call of linalg.solve
    that stood at the caller. A FLOAT64 program (lane w1463): the refinement of the note above, whose condition the
    forward program has met (`_refinable`). Program building, once per solve per binding."""
    if not p.wide:
        var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
        return p.call(String("linalg.solve"), [system, right], members, [size, 1])
    var held = p.widened(system)
    var rounded = p.narrowed(held)
    # (a call none of whose operands holds float64 numbers answers float32 ones: `RuleProgram.call`)
    var start = p.call(String("linalg.inv"), [rounded], rule_mark(String("a"), 0), [size, size])
    var inverse = p.widened(start)   # the float32 inverse's numbers as float64 ones (exact), once
    var goal = p.widened(right)
    var x = p.matmul(inverse, goal)
    for _ in range(REFINE_SWEEPS):  # small-loop(the refinement's seven sweeps, program building)
        var reached = p.matmul(held, x)
        var missing = p.sub(goal, reached)
        var more = p.matmul(inverse, missing)
        x = p.add(x, more)
    return x


def _bound_shift(mut p: RuleProgram, block: Int, h: Int, n: Int, on: Int) raises -> Int:
    """dx / d(bounds) (n, n): how the solution moves when the bound that holds variable j does. x_j moves with it, and the
    free variables by -(H_FF)^-1 H_Fj: `block` is the (x, x) block of the system's inverse, `h` the Hessian before its
    active rows and columns were taken out."""
    var identity = p.pattern(n, RULE_EQ)
    var on_row = p.reshape(on, [1, n])
    var moves = p.mul(identity, on_row)
    var columns = p.mul(h, on_row)
    var given = _free_rows(p, columns, n, on)
    var answered = p.matmul(block, given)
    return p.sub(moves, answered)


def _give_bounds(mut r: RuleBuild, g_column: Int, n: Int, shift: Int, low: Int, high: Int, lower_at: Int, upper_at: Int,
                 both_at: Int) raises:
    """The gradients of the bounds, from the kept dx / d(bounds) and which side holds each variable (`low`, `high`; -1:
    no such bounds): bounds_lower and bounds_upper, or minimize's one matrix `both_at` (n, 2 or 3)."""
    var shift_t = r.backward.transpose(shift)
    var product = r.backward.matmul(shift_t, g_column)
    var along = r.backward.reshape(product, [n])
    if low >= 0 and lower_at >= 0:
        var low_bar = r.backward.mul(along, low)
        r.give(lower_at, low_bar)
    if high >= 0 and upper_at >= 0:
        var high_bar = r.backward.mul(along, high)
        r.give(upper_at, high_bar)
    if both_at < 0:
        return
    var low_side = r.backward.mul(along, low)
    var high_side = r.backward.mul(along, high)
    var low_column = r.backward.reshape(low_side, [n, 1])
    var high_column = r.backward.reshape(high_side, [n, 1])
    var parts: List[Int] = [low_column, high_column]
    if r.forward.dim(both_at, 1) == 3:
        var none = r.backward.full([n, 1], Float32(0))   # keep_feasible, a word
        parts.append(none)
    var both_bar = r.backward.join(parts, 1)
    r.give(both_at, both_bar)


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


# ---------------------------------------------------------------- constraints: the Karush-Kuhn-Tucker system


struct _Limit(Copyable, Movable):
    """One block of minimize's constraints (module note CONSTRAINTS)."""
    var kind: Int             # _LINEAR, _EQUAL, _LEAST, _BETWEEN
    var count: Int            # its rows
    var at: Int               # _LINEAR: the input that holds the rows
    var path: String          # a program's saved file
    var low: List[Float32]    # _BETWEEN: lb, one value or `count` (empty: none)
    var high: List[Float32]   # _BETWEEN: ub

    def __init__(out self, kind: Int, count: Int):
        self.kind = kind
        self.count = count
        self.at = -1
        self.path = String("")
        self.low = List[Float32]()
        self.high = List[Float32]()


def _numbers_of(doc: JsonDoc, node: Int, name: String, count: Int, mut values: List[Float32]) raises -> Bool:
    """Member `name` of the object at `node` as one number or `count` numbers into `values` (left empty when the member
    is absent or None; an infinity as float32's largest). False: another form."""
    var at = json_member(doc, node, name)
    if at < 0 or json_kind(doc, at) == JSON_NULL:
        return True
    var value = json_schema_value(doc, at, String("Session.function"), name)
    if value.kind == SCHEMA_VALUE_INT or value.kind == SCHEMA_VALUE_FLOAT:
        values.append(Float32(min(max(value.number, Float64(-_FAR)), Float64(_FAR))))
        return True
    if value.kind != SCHEMA_VALUE_NUMBERS and value.kind != SCHEMA_VALUE_ARRAY:
        return False
    if len(value.numbers) != 1 and len(value.numbers) != count:
        return False
    for i in range(len(value.numbers)):  # small-loop(a constraint's limits)
        values.append(Float32(min(max(value.numbers[i], Float64(-_FAR)), Float64(_FAR))))
    return True


def _limits_of(call: RuleCall, doc: JsonDoc, root: Int, n: Int, mut limits: List[_Limit]) raises -> Bool:
    """The constraints of a minimize node into `limits`, in the order the rows are stacked. False: a form no rule
    reads."""
    var rows = call.array("constraints")
    if rows >= 0:
        var count = 0
        if call.in_shapes[rows].ndim == 2 and call.in_shapes[rows].d[1] == n + 2:
            count = call.in_shapes[rows].d[0]
        elif call.in_shapes[rows].ndim == 1 and call.in_shapes[rows].d[0] == n + 2:
            count = 1
        else:
            return False
        var limit = _Limit(_LINEAR, count)
        limit.at = rows
        limits.append(limit^)
    if not _absent(doc, root, "eq_constraint"):
        var path = _program_of(doc, root, "eq_constraint")
        if path.byte_length() == 0:
            return False
        var count = _answers(path)
        if count <= 0:
            return False
        var limit = _Limit(_EQUAL, count)
        limit.path = path^
        limits.append(limit^)
    if not _absent(doc, root, "ineq_constraint"):
        var path = _program_of(doc, root, "ineq_constraint")
        if path.byte_length() > 0:
            var count = _answers(path)
            if count <= 0:
                return False
            var limit = _Limit(_LEAST, count)
            limit.path = path^
            limits.append(limit^)
        else:
            var at = json_member(doc, root, "ineq_constraint")
            var made = json_member(doc, at, "@make")
            if made < 0 or json_kind(doc, made) != JSON_STRING or json_string(doc, made) != "NonlinearConstraint":
                return False
            var inner = _program_of(doc, at, "fun")
            if inner.byte_length() == 0:
                return False
            var count = _answers(inner)
            if count <= 0:
                return False
            var limit = _Limit(_BETWEEN, count)
            limit.path = inner^
            if not _numbers_of(doc, at, "lb", count, limit.low):
                return False
            if not _numbers_of(doc, at, "ub", count, limit.high):
                return False
            if len(limit.low) == 0 and len(limit.high) == 0:
                return False
            limits.append(limit^)
    return True


def _column_of(mut p: RuleProgram, values: List[Float32], count: Int) raises -> Int:
    """The numbers `values` (one, or `count`) as a column (count, 1) of the program."""
    if len(values) == 1:
        return p.full([count, 1], values[0])
    var parts = List[Int]()
    for i in range(count):  # small-loop(a constraint's limits)
        var one = p.full([1, 1], values[i])
        parts.append(one)
    return p.join(parts, 0)


struct _Held(Copyable, Movable):
    """The constraints of a minimizer at its solution, as values of one program; P their rows in all."""
    var rows: Int      # the active rows' Jacobian on every variable, (P, n); a row that is not active is 0
    var free: Int      # the same on the free variables (a variable on a bound has its column 0)
    var active: Int    # 1.0 for an active row, (P, 1)
    var pressed: Int   # 1.0 for an active row that is an inequality (its multiplier must not be 0), (P, 1)
    var off: Int       # 1 on the diagonal place of each row that is not active, (P, P)
    var lam: Int       # the multipliers, (P, 1); 0 for a row that is not active

    def __init__(out self):
        self.rows = -1
        self.free = -1
        self.active = -1
        self.pressed = -1
        self.off = -1
        self.lam = -1


def _held(mut p: RuleProgram, limits: List[_Limit], total: Int, x: Int, n: Int, on: Int, gradient: Int, asks: _Asks,
          checked: Bool) raises -> _Held:
    """The constraints `limits` (`total` rows) at the solution `x` (n,) (module note CONSTRAINTS). `on`: 1.0 for a
    variable on a bound (-1: no bounds); `gradient`: the objective's gradient in x, (n,). `checked`: the forward program,
    where rows that are not independent are met (`_inverse_of`); the guard runs only after it, on the same rows."""
    var held = _Held()
    var x_column = p.reshape(x, [n, 1])
    var jacobians = List[Int]()
    var actives = List[Int]()
    var pressing = List[Int]()
    for q in range(len(limits)):  # small-loop(the blocks of constraints: at most three)
        var count = limits[q].count
        var ones = p.full([count, 1], Float32(1))
        var zeros = p.full([count, 1], Float32(0))
        var near = p.full([count, 1], HELD)
        if limits[q].kind == _LINEAR:
            var table = p.reshape(limits[q].at, [count, n + 2])
            var kinds = p.narrow(table, 1, 0, 1)
            var a = p.narrow(table, 1, 1, n)
            var b = p.narrow(table, 1, n + 1, 1)
            var ax = p.matmul(a, x_column)
            var values = p.sub(ax, b)
            var half = p.full([count, 1], Float32(0.5))
            var equal = p.compare(RULE_LE, kinds, half)   # types 0 and -1
            var at_limit = p.compare(RULE_LE, values, near)
            var active = p.pick(equal, ones, at_limit)
            jacobians.append(a)
            actives.append(active)
            var unequal = p.sub(ones, equal)
            var presses = p.mul(active, unequal)
            pressing.append(presses)
            continue
        var asked = _ask_jacobian(p, _made(String(""), limits[q].path), x, -1)
        var flat = p.output(asked, asks.fun, [count])
        var values = p.reshape(flat, [count, 1])
        var jac = p.output(asked, asks.jac, [count, n])
        jacobians.append(jac)
        if limits[q].kind == _EQUAL:
            actives.append(ones)
            pressing.append(zeros)
        elif limits[q].kind == _LEAST:
            var at_limit = p.compare(RULE_LE, values, near)
            actives.append(at_limit)
            pressing.append(at_limit)
        else:
            var at_low = zeros
            var at_high = zeros
            if len(limits[q].low) > 0:
                var low = _column_of(p, limits[q].low, count)
                var above = p.sub(values, low)
                at_low = p.compare(RULE_LE, above, near)
            if len(limits[q].high) > 0:
                var high = _column_of(p, limits[q].high, count)
                var below = p.sub(high, values)
                at_high = p.compare(RULE_LE, below, near)
            var sides = p.add(at_low, at_high)
            var active = p.compare(RULE_GT, sides, zeros)
            var both = p.mul(at_low, at_high)   # lb = ub: an equality
            var one_side = p.sub(active, both)
            actives.append(active)
            pressing.append(one_side)
    var all_rows = p.join(jacobians, 0)
    held.active = p.join(actives, 0)
    held.pressed = p.join(pressing, 0)
    held.rows = p.mul(all_rows, held.active)
    held.free = held.rows
    if on >= 0:
        var one = p.number(on, Float32(1))
        var free = p.sub(one, on)
        var free_row = p.reshape(free, [1, n])
        held.free = p.mul(held.rows, free_row)
    var transposed = p.transpose(held.free)
    var gram = p.matmul(held.free, transposed)
    var identity = p.pattern(total, RULE_EQ)
    var every = p.full([total, 1], Float32(1))
    var idle = p.sub(every, held.active)
    held.off = p.mul(identity, idle)
    var system = p.add(gram, held.off)
    var inverse = -1
    if checked:
        inverse = _inverse_of(p, system, total)
    else:
        inverse = p.call(String("linalg.inv"), [system], rule_mark(String("a"), 0), [total, total])
    var column = p.reshape(gradient, [n, 1])
    var along = p.matmul(held.free, column)
    var solved = p.matmul(inverse, along)
    held.lam = p.scale(solved, Float32(-1.0))
    return held^


def _balance(mut p: RuleProgram, held: _Held, gradient: Int, n: Int) raises -> Int:
    """The Lagrangian's gradient (n,): the objective's and J^T lam. 0 on a free variable, a bound's multiplier on one it
    holds."""
    var rows_t = p.transpose(held.rows)
    var through = p.matmul(rows_t, held.lam)
    var flat = p.reshape(through, [n])
    return p.add(gradient, flat)


def _rejudged(mut p: RuleProgram, mut held: _Held, x: Int, n: Int, lo: Int, hi: Int, cost: _Cost,
              balance: Int) raises -> _Box:
    """The bounds under constraints, asked again with the multipliers known: `held` was formed with every variable near a
    bound taken as held, and a free one among them has the Lagrangian's gradient 0 (`balance`), so the test of a bound
    alone (`_one_side`) now tells the two apart. The multipliers stay: they solve the stationarity of the variables that
    are free either way. `held.free` is written again on the free variables found."""
    var judged = cost.copy()
    judged.gradient = balance
    var box = _on_bound(p, x, lo, hi, judged, True)
    box.missed = -1   # (a variable no bound is near and that is not settled is `_unsettled`'s to find)
    var one = p.number(box.on, Float32(1))
    var free = p.sub(one, box.on)
    var free_row = p.reshape(free, [1, n])
    held.free = p.mul(held.rows, free_row)
    return box^


def _curved(mut p: RuleProgram, limits: List[_Limit], lam: Int, x: Int, n: Int, a: Int, asks: _Asks) raises -> Int:
    """The Lagrangian's Hessian in x: `a`, the objective's (n, n), and sum_i lam_i Hessian(c_i) over the constraints
    that are programs (the "dot" form of each with u = its block of `lam`)."""
    var total = a
    var first = 0
    for q in range(len(limits)):  # small-loop(the blocks of constraints: at most three)
        var count = limits[q].count
        if limits[q].kind != _LINEAR:
            var block = p.narrow(lam, 0, first, count)
            var weights = p.reshape(block, [count])
            var asked = _ask_hessian(p, _made(String("dot"), limits[q].path), x, weights)
            var second = p.output(asked, asks.hess, [n, n])
            total = p.add(total, second)
        first += count
    return total


# ---------------------------------------------------------------- the table


# ---------------------------------------------------------------- a batch of problems (lane w1301c, 2027-01-01)
# A SOLVER CALLED ON MANY PROBLEMS AT ONCE (x0 of shape (starts, n) for optimize.root and optimize.minimize; y0 of shape
# (states, n) with t_eval for integrate.solve_ivp: the forms their schema rows declare "batched", and the ONE call a
# program mapped by Program.vmap holds, autograd/program_vmap.mojo RULE_D) answers, a problem, what the call on that
# problem alone answers: the problems share nothing but the arguments that carry no problems' axis (theta, the times, the
# bounds). So its derivative is THE RULE OF ONE PROBLEM, ONCE A PROBLEM: problem b's gradient row is pulled through
# problem b's own system (its own Jacobian or Hessian at its own solution, its own adjoint integration), an argument the
# problems share gets the SUM of the problems' gradients of it, and one that carries the problems' axis gets a row a
# problem. No rule is written a second time: the one problem's rule is built once, on the call as one problem makes it
# (`solver_problem_call`), and its three programs are written into the batch's once a problem on that problem's rows
# (`solver_problems`). A guard that fails for any problem refuses the backward, in the one problem's words.
# WHAT IT COSTS: the rule's programs hold the one problem's nodes once a problem (the library's questions too: a
# Jacobian or a Hessian a problem; a backward integration a problem and answered time), bound once per node, output and
# set of shapes as every rule is; nothing per call or per element is added, and a call of one problem builds what it
# built before (the one compare of the answer's rank in `fn_solver_rule`).


def solver_problem_call(call: RuleCall, carried: List[Bool]) raises -> RuleCall:
    """The call ONE problem of the batch `call` makes: the same function, arguments and inputs, with the problems' axis
    (the first) taken off the shape of every input `carried` marks and off the answer's."""
    var shapes = List[ShapeN]()
    for i in range(len(call.in_shapes)):  # small-loop(the node's inputs)
        if not carried[i]:
            shapes.append(call.in_shapes[i])
            continue
        var whole = call.in_shapes[i].dims()
        var own = List[Int]()
        for a in range(1, len(whole)):  # small-loop(a shape's axes)
            own.append(whole[a])
        shapes.append(ShapeN.of(own))
    var answer = call.out_shape.dims()
    var one_answer = List[Int]()
    for a in range(1, len(answer)):  # small-loop(a shape's axes)
        one_answer.append(answer[a])
    var made = RuleCall(call.name, call.keys, call.values, call.array_keys, call.array_inputs, shapes, call.in_ids,
                        ShapeN.of(one_answer), call.output, call.complex)
    made.arguments = call.arguments.copy()
    made.kept = call.kept
    made.extent = call.extent
    made.in_complex = call.in_complex.copy()
    made.door = call.door
    # lane w1478: one problem of a FLOAT64 call is a float64 call (its answer a row of the float64 answer, its inputs in the
    # widths the batch's are): the one problem's rule is then written in float64 as the batch's is (`RuleBuild`)
    made.wide = call.wide
    made.in_wide = call.in_wide.copy()
    return made^


def _row_of(mut p: RuleProgram, v: Int, b: Int) raises -> Int:
    """Row b of value `v` along its first axis, without that axis (a narrow and a reshape)."""
    var whole = p.dims(v)
    var own = List[Int]()
    for a in range(1, len(whole)):  # small-loop(a shape's axes)
        own.append(whole[a])
    var slab = p.narrow(v, 0, b, 1)
    return p.reshape(slab, own)


def _inlined(mut into: RuleProgram, source: RuleProgram, feeds: List[Int]) raises -> List[Int]:
    """The nodes of `source` written into `into`, its inputs read from the values `feeds` (one an input, in order): by
    value of `source`, its value in `into`. A node's words are copied as they are (a function node names its operands by
    their place in the node, so its arguments need no change)."""
    var first = source.p.n_in
    var count = source.p.n_nodes()
    if len(feeds) != first:
        raise Error("optimize: internal: a problem's rule takes " + String(first) + " values and was given "
                    + String(len(feeds)))
    var at = List[Int](length=first + count, fill=-1)
    for i in range(first):  # small-loop(a rule program's inputs)
        at[i] = feeds[i]
    for k in range(count):  # driver-loop: over the one problem's nodes (their words, once per binding)
        var args = List[Int]()
        for j in range(source.p.a_at[k], source.p.a_at[k + 1]):  # small-loop(a node's operands)
            args.append(at[source.p.args[j]])
        var ints = List[Int]()
        for j in range(source.p.i_at[k], source.p.i_at[k + 1]):  # small-loop(a node's integer words)
            ints.append(source.p.ints[j])
        var fs = List[Float32]()
        for j in range(source.p.f_at[k], source.p.f_at[k + 1]):  # small-loop(a node's float words)
            fs.append(source.p.fs[j])
        at[first + k] = into.node(source.p.code[k], args, ints, fs, source.shapes[first + k])
        # lane w1478: a value that holds float64 numbers in the one problem's program holds them here (the copied node is the
        # same operation on the same widths): without its mark the kit would write float32 steps on its halves. One Bool a
        # node, when a rule is bound; never set in a float32 rule (`is_wide` is False of every value there)
        if source.is_wide(first + k):
            into.set_wide(at[first + k])
    return at^


def _asks_the_call(source: RuleProgram, answer: Int) -> Bool:
    """Whether a node of `source` reads ANOTHER OUTPUT OF THE CALL ITSELF: `RuleProgram.output` of value `answer`, the
    function's own answer given as the program's input (`RuleBuild.keep_output`, `keep_kept`, `keep_whole_output`; a
    guard's `output(r.n, ..)`). Audit w1333: such a node names the call by the value it reads. Written a problem at a
    time it would read a problem's ROW of the answer, which no call made (a narrow and a reshape made it), and what
    it asks for is the whole batch's output, not that problem's: `solver_problems` answers False for such a rule.
    (A question the rule itself puts, `output` of a call node of its own, is copied with its call and is not this.)
    One walk of the one problem's nodes, once per binding."""
    for k in range(source.p.n_nodes()):  # driver-loop: over the one problem's nodes (their words, once per binding)
        if (source.p.code[k] == OPS_FUNCTION_OUTPUT and source.p.a_at[k + 1] > source.p.a_at[k]
                and source.p.args[source.p.a_at[k]] == answer):
            return True
    return False


def solver_problems(call: RuleCall, mut r: RuleBuild, carried: List[Bool], one: RuleBuild) raises -> Bool:
    """THE RULE OF A BATCH OF PROBLEMS written into `r` from the rule of one problem, `one` (built on
    `solver_problem_call(call, carried)` and not finished): the note above. `carried`: by input, whether it carries the
    problems' axis. The order of `r`'s programs is every rule's: what the backward reads of EVERY problem first, then
    the gradient, then the problems' backward nodes. False: the one problem's rule read its gradient in a way this
    cannot repeat (none does), or reads another output of the call from the answer (`_asks_the_call`: solve_ivp's
    continuous adjoint without t_eval given as a tensor reads the call's `t`): the function's standard refusal says
    what is served. Once per binding."""
    var problems = call.out_shape.d[0]
    var inputs = one.n
    var keeps = len(one.saved)
    var reads_gradient = one.backward.p.n_in == keeps + 1
    if not reads_gradient and not one.gives_nothing():
        return False
    if _asks_the_call(one.forward, inputs) or _asks_the_call(one.guard, inputs):
        return False
    # THE GUARD: the one problem's condition on every problem; any that fails refuses, in its words
    if one.guard_text.byte_length() > 0 and len(one.guard.p.outs) > 0:
        var flags = List[Int]()
        for b in range(problems):  # driver-loop: over the problems (a rule's words once each, once per binding)
            var feeds = List[Int]()
            for i in range(inputs):  # small-loop(the node's inputs)
                if carried[i]:
                    var row = _row_of(r.guard, i, b)
                    feeds.append(row)
                else:
                    feeds.append(i)
            var answer_row = _row_of(r.guard, r.n, b)
            feeds.append(answer_row)
            var at = _inlined(r.guard, one.guard, feeds)
            for o in range(len(one.guard.p.outs)):  # small-loop(a guard's answers: one)
                var flag = r.guard.line(at[one.guard.p.outs[o]])
                flags.append(flag)
        var every = r.guard.join(flags, 0)
        r.refuse_if(every, one.guard_text)
    if not reads_gradient:
        return True
    # THE FORWARD: every problem's rows, the one problem's forward on them, what it keeps for its backward
    var kept = List[Int]()
    for b in range(problems):  # driver-loop: over the problems (a rule's words once each, once per binding)
        var feeds = List[Int]()
        for i in range(inputs):  # small-loop(the node's inputs)
            if carried[i]:
                var row = _row_of(r.forward, i, b)
                feeds.append(row)
            else:
                feeds.append(i)
        var answer_row = _row_of(r.forward, r.n, b)
        feeds.append(answer_row)
        var at = _inlined(r.forward, one.forward, feeds)
        for s in range(keeps):  # small-loop(what one problem's backward reads)
            var held = _keep(r, at[one.forward.p.outs[one.saved[s]]])
            kept.append(held)
    # THE BACKWARD: problem b's row of the gradient through problem b's backward
    var g = r.gradient()
    var pieces = List[List[Int]]()
    for i in range(inputs):  # small-loop(the node's inputs)
        pieces.append(List[Int]())
    for b in range(problems):  # driver-loop: over the problems (a rule's words once each, once per binding)
        var feeds = List[Int]()
        for s in range(keeps):  # small-loop(what one problem's backward reads)
            feeds.append(kept[b * keeps + s])
        var g_row = _row_of(r.backward, g, b)
        feeds.append(g_row)
        var at = _inlined(r.backward, one.backward, feeds)
        for i in range(inputs):  # small-loop(the node's inputs)
            if one.given[i] >= 0:
                pieces[i].append(at[one.given[i]])
    for i in range(inputs):  # small-loop(the node's inputs)
        if len(pieces[i]) == 0:
            continue
        if carried[i]:
            # a row a problem
            var rows = List[Int]()
            for b in range(problems):  # driver-loop: over the problems (one view node each)
                var dims: List[Int] = [1]
                var own = r.backward.dims(pieces[i][b])
                for a in range(len(own)):  # small-loop(a shape's axes)
                    dims.append(own[a])
                var as_row = r.backward.reshape(pieces[i][b], dims)
                rows.append(as_row)
            var joined = r.backward.join(rows, 0)
            r.give(i, joined)
        else:
            # shared by the problems: the sum of their gradients of it, in the problems' order
            var total = pieces[i][0]
            for b in range(1, problems):  # driver-loop: over the problems (one addition each)
                total = r.backward.add(total, pieces[i][b])
            r.give(i, total)
    r.failed = one.failed.copy()
    return True


def fn_solver_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
    """Solver rule `rule` written into `r` (autograd/function_rules.mojo `_built`, which finishes it). `extent`: what
    `fn_solver_extent` read of the call. False: no rule for these arguments. Once per node, output and set of
    shapes."""
    for i in range(len(call.in_shapes)):  # small-loop(the node's inputs)
        if call.in_ids[i]:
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
    if (rule == FN_RULE_ROOT or rule == FN_RULE_MINIMIZE) and call.output == 0 and call.out_shape.ndim == 2:
        # A BATCH OF STARTS (lane w1301c; `solver_problems`): x0 of shape (starts, n) and the answer x of the same
        # shape, the form the functions' own body of many problems takes (their schema rows' "batched": one start a
        # unit) and the one call a mapped program holds (autograd/program_vmap.mojo RULE_D). The rule of one start,
        # once a start, on that start's row; theta, the bounds and the rows are shared by the starts
        var start = call.array("x0")
        if (start < 0 or call.in_shapes[start].ndim != 2 or call.in_shapes[start].d[0] != call.out_shape.d[0]
                or call.in_shapes[start].d[1] != call.out_shape.d[1]):
            return False
        var carried = List[Bool](length=len(call.in_shapes), fill=False)
        carried[start] = True
        var own = solver_problem_call(call, carried)
        var one = RuleBuild(own, r.needs)
        one.forward.tail = one.backward.tail.copy()
        if not _implicit(rule, own, one, doc, root, asks):
            return False
        return solver_problems(call, r, carried, one)
    if rule == FN_RULE_CURVE_FIT:
        return _curve_fit(call, r, doc, root, asks)
    if rule == FN_RULE_SOLVE_IVP:
        return _solve_ivp(call, r, doc, root, asks, extent)
    return _implicit(rule, call, r, doc, root, asks)


struct _Part(Copyable, Movable):
    """One argument of theta: the numbers behind the variables in the program's inputs."""
    var at: Int                  # the input that holds it, -1: numbers of the call itself
    var count: Int
    var numbers: List[Float32]   # with `at` -1

    def __init__(out self, at: Int, count: Int):
        self.at = at
        self.count = count
        self.numbers = List[Float32]()


def _value_part(call: RuleCall, doc: JsonDoc, root: Int, name: String, mut parts: List[_Part]) raises -> Bool:
    """The argument `name` a function takes as a value (args of root and least_squares, args_2 of minimize) as one more
    part of theta: a lent tensor, or numbers of the call. Nothing for an argument not given. False: another form."""
    if _absent(doc, root, name):
        return True
    var lent = _lent_input(doc, root, name)
    if lent >= 0:
        if lent >= len(call.in_shapes):
            return False
        parts.append(_Part(lent, call.in_shapes[lent].count()))
        return True
    var at = json_member(doc, root, name)
    if json_kind(doc, at) == JSON_OBJECT:
        return False
    var value = json_schema_value(doc, at, String("Session.function"), name)
    var part = _Part(-1, 0)
    if value.kind == SCHEMA_VALUE_INT or value.kind == SCHEMA_VALUE_FLOAT:
        part.numbers.append(Float32(value.number))
    elif value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY:
        for i in range(len(value.numbers)):  # small-loop(the call's own args)
            part.numbers.append(Float32(value.numbers[i]))
    else:
        return False
    part.count = len(part.numbers)
    if part.count > 0:
        parts.append(part^)
    return True


def _theta_of(mut p: RuleProgram, parts: List[_Part]) raises -> Int:
    """Theta as one vector of the program, its parts one behind another as the program takes them (-1: none)."""
    var lines = List[Int]()
    for q in range(len(parts)):  # small-loop(theta's parts: at most three)
        if parts[q].at >= 0:
            var line = p.line(parts[q].at)
            lines.append(line)
            continue
        for i in range(parts[q].count):  # small-loop(the call's own args)
            var one = p.full([1], parts[q].numbers[i])
            lines.append(one)
    if len(lines) == 0:
        return -1
    return p.join(lines, 0)


def _implicit(rule: Int, call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, asks: _Asks) raises -> Bool:
    """optimize.root, minimize and least_squares (module note): the gradient of theta is -(M)^T g, M the theorem's
    A^-1 B on the free variables and the active constraints; those of the bounds and of the linear constraints' rows are
    what moves with them (module note WHAT AN ACTIVE LIMIT GIVES)."""
    if call.output != 0 or call.out_shape.ndim != 1:
        return False
    var n = call.out_shape.d[0]
    var program = _program_of(doc, root, "fun")
    if rule == FN_RULE_MINIMIZE and _absent(doc, root, "fun"):
        program = _program_of(doc, root, "user_objective")
    var start = call.array("x0")
    if program.byte_length() == 0 or start < 0 or call.in_shapes[start].count() != n:
        return False
    var parts = List[_Part]()     # theta
    var limits = List[_Limit]()   # minimize's constraints
    var box = -1         # minimize's bounds, (n, 2), or (n, 3) with keep_feasible
    var rows_at = -1     # minimize's linear constraints
    var lower_at = -1    # least_squares' bounds_lower, bounds_upper
    var upper_at = -1
    var residuals_count = 0
    if rule == FN_RULE_MINIMIZE:
        var allowed: List[String] = [String("x0"), String("args_0"), String("args_1"), String("bounds"),
                                     String("constraints"), String("hess_inv0"), String("hess_init_matrix"),
                                     String("direc"), String("initial_simplex"), String("scale"), String("offset")]
        if not _named_only(call, allowed):
            return False
        var arrays: List[Int] = [call.array("args_0"), call.array("args_1")]
        for q in range(len(arrays)):  # small-loop(the tuple's two arrays)
            var given = arrays[q]
            if given >= 0:
                parts.append(_Part(given, call.in_shapes[given].count()))
        if not _value_part(call, doc, root, "args_2", parts):
            return False
        if not _limits_of(call, doc, root, n, limits):
            return False
        rows_at = call.array("constraints")
        box = call.array("bounds")
        if box >= 0:
            var columns = call.in_shapes[box].d[1] if call.in_shapes[box].ndim == 2 else 0
            if call.in_shapes[box].d[0] != n or (columns != 2 and columns != 3):
                return False
    else:
        var allowed: List[String] = [String("x0")]
        if rule == FN_RULE_ROOT:
            allowed.append(String("diag"))
        else:
            allowed.append(String("bounds_lower"))
            allowed.append(String("bounds_upper"))
            allowed.append(String("jac_sparsity"))  # (a structure: no number of it is in the answer)
            if not (_absent(doc, root, "loss") or _text_is(doc, root, "loss", "linear")):
                return False
            if _text_is(doc, root, "dtype", "float64"):  # (lane S10e: a Session's gradients are float32)
                return False
        if not _named_only(call, allowed):
            return False
        if not _value_part(call, doc, root, "args", parts):
            return False
        if rule == FN_RULE_LEAST_SQUARES:
            lower_at = call.array("bounds_lower")
            upper_at = call.array("bounds_upper")
            if not (_bound_fits(call, lower_at, n) and _bound_fits(call, upper_at, n)):
                return False
    var k = 0                # the numbers of theta
    var of_theta = False
    for q in range(len(parts)):  # small-loop(theta's parts: at most three)
        k += parts[q].count
        if r.wants(parts[q].at):
            of_theta = True
    var of_bounds = r.wants(box) or r.wants(lower_at) or r.wants(upper_at)
    var of_rows = r.wants(rows_at)
    if not (of_theta or of_bounds or of_rows):
        return True
    if rule == FN_RULE_LEAST_SQUARES:
        residuals_count = _answers(program)
        if residuals_count <= 0:
            return False
    var m = residuals_count
    var bounded = box >= 0 or lower_at >= 0 or upper_at >= 0
    var constrained = len(limits) > 0
    var made = _made(String(""), program)
    var flat = _theta_of(r.forward, parts)
    var point = r.n
    if k > 0:
        point = r.forward.join([r.n, flat], 0)
    var rows = 0  # (n, n + k): the rows of the system that belong to x
    var cost = _Cost()   # with bounds or constraints: what the active set is judged by
    if rule == FN_RULE_ROOT:
        var asked = _ask_jacobian(r.forward, made, point, -1)
        rows = r.forward.output(asked, asks.jac, [n, n + k])
    elif rule == FN_RULE_MINIMIZE:
        var asked = _ask_hessian(r.forward, made, point, -1)
        var hess = r.forward.output(asked, asks.hess, [n + k, n + k])
        if bounded or constrained:
            cost = _minimum_cost(r.forward, asked, hess, n, k, asks, bounded)
        rows = r.forward.narrow(hess, 0, 0, n)
    else:
        var asked = _ask_jacobian(r.forward, made, point, -1)
        var jac = r.forward.output(asked, asks.jac, [m, n + k])
        var residuals = r.forward.output(asked, asks.fun, [m])
        var curved = _ask_hessian(r.forward, _made(String("dot"), program), point, residuals)
        var second = r.forward.output(curved, asks.hess, [n + k, n + k])
        var jac_t = r.forward.transpose(jac)
        var normal = r.forward.matmul(jac_t, jac)
        var whole = r.forward.add(normal, second)
        rows = r.forward.narrow(whole, 0, 0, n)
        if bounded:
            var by_x = r.forward.narrow(jac_t, 0, 0, n)
            cost = _fit_cost(r.forward, by_x, by_x, residuals, residuals, n, m)
    var a = r.forward.narrow(rows, 1, 0, n)
    var b = -1    # dF/dtheta
    if of_theta:
        b = r.forward.narrow(rows, 1, n, k)
    var total = 0
    var pressing = bounded   # whether an active place may fail to press: a bound, or a row that is an inequality
    for q in range(len(limits)):  # small-loop(the blocks of constraints: at most three)
        total += limits[q].count
        if limits[q].kind != _EQUAL:
            pressing = True
    var sides = _Box()
    var low = -1
    var high = -1
    if bounded:
        low = _box_side(r.forward, box, 0) if box >= 0 else _bound(r.forward, lower_at)
        high = _box_side(r.forward, box, 1) if box >= 0 else _bound(r.forward, upper_at)
        sides = _on_bound(r.forward, r.n, low, high, cost, not constrained)
    var held = _Held()
    if constrained:
        held = _held(r.forward, limits, total, r.n, n, sides.on, cost.gradient, asks, True)
        if bounded:
            var pull = _balance(r.forward, held, cost.gradient, n)
            sides = _rejudged(r.forward, held, r.n, n, low, high, cost, pull)
        a = _curved(r.forward, limits, held.lam, r.n, n, a, asks)
    var h = a     # the Hessian on every variable
    if bounded:
        a = _free_system(r.forward, a, n, sides.on)
        if of_theta:
            b = _free_rows(r.forward, b, n, sides.on)
    if pressing:
        # the guard: the multipliers at the solution, of the variables on a bound and of the active inequalities
        # (equalities alone are always active and need none: no guard is built, and a call pays nothing for it). It asks
        # the forward program's own question, so that both see the same active set
        var guard_flat = _theta_of(r.guard, parts)
        var guard_point = r.n
        if k > 0:
            guard_point = r.guard.join([r.n, guard_flat], 0)
        var guard_cost = _Cost()
        if rule == FN_RULE_MINIMIZE:
            var again = _ask_hessian(r.guard, made, guard_point, -1)
            var guard_hess = r.guard.output(again, asks.hess, [n + k, n + k])
            guard_cost = _minimum_cost(r.guard, again, guard_hess, n, k, asks, True)
        else:
            var again = _ask_jacobian(r.guard, made, guard_point, -1)
            var guard_jac = r.guard.output(again, asks.jac, [m, n + k])
            var guard_r = r.guard.output(again, asks.fun, [m])
            var guard_x = r.guard.narrow(guard_jac, 1, 0, n)
            var guard_t = r.guard.transpose(guard_x)
            guard_cost = _fit_cost(r.guard, guard_t, guard_t, guard_r, guard_r, n, m)
        var guard_sides = _Box()
        var guard_low = -1
        var guard_high = -1
        if bounded:
            guard_low = _box_side(r.guard, box, 0) if box >= 0 else _bound(r.guard, lower_at)
            guard_high = _box_side(r.guard, box, 1) if box >= 0 else _bound(r.guard, upper_at)
            guard_sides = _on_bound(r.guard, r.n, guard_low, guard_high, guard_cost, not constrained)
        var balance = guard_cost.gradient
        var flag = -1
        if constrained:
            var guard_held = _held(r.guard, limits, total, r.n, n, guard_sides.on, guard_cost.gradient, asks, False)
            balance = _balance(r.guard, guard_held, guard_cost.gradient, n)
            if bounded:
                guard_sides = _rejudged(r.guard, guard_held, r.n, n, guard_low, guard_high, guard_cost, balance)
            var slack = _unpressed(r.guard, guard_held.pressed, guard_held.lam, -1)
            var adrift = _unsettled(r.guard, balance, guard_sides.on, guard_cost, r.n)
            flag = r.guard.add(slack, adrift)
        if bounded:
            var loose = _box_flag(r.guard, guard_sides, balance, guard_cost.floor, of_bounds)
            flag = loose if flag < 0 else r.guard.add(flag, loose)
        r.refuse_if(flag, String(_DEGENERATE_WORDS))
    var block = -1     # the system's inverse, its block (x, x)
    var border = -1    # and its block (x, lam), under constraints
    if constrained:
        # the bordered system (module note CONSTRAINTS)
        var free_t = r.forward.transpose(held.free)
        var top = r.forward.join([a, free_t], 1)
        var corner = r.forward.scale(held.off, Float32(-1.0))
        var bottom = r.forward.join([held.free, corner], 1)
        var bordered = r.forward.join([top, bottom], 0)
        var whole_inverse = _inverse_of(r.forward, bordered, n + total)
        var upper = r.forward.narrow(whole_inverse, 0, 0, n)
        block = r.forward.narrow(upper, 1, 0, n)
        border = r.forward.narrow(upper, 1, n, total)
    else:
        block = _inverse_of(r.forward, a, n)
    # what the backward reads (a call whose bounds and rows require no gradient keeps M alone)
    var kept = -1
    if of_theta:
        var moved = r.forward.matmul(block, b)
        kept = _keep(r, moved)
    var kept_shift = -1
    var kept_low = -1
    var kept_high = -1
    if of_bounds:
        var shift = _bound_shift(r.forward, block, h, n, sides.on)
        if constrained:
            # the active rows stay at their limits: J_F dx_F = -J_A d(bounds)
            var on_row = r.forward.reshape(sides.on, [1, n])
            var by_bounds = r.forward.mul(held.rows, on_row)
            var answered = r.forward.matmul(border, by_bounds)
            shift = r.forward.sub(shift, answered)
        kept_shift = _keep(r, shift)
        if sides.low >= 0:
            kept_low = _keep(r, sides.low)
        if sides.high >= 0:
            kept_high = _keep(r, sides.high)
    var kept_block = -1
    var kept_border = -1
    var kept_lam = -1
    var kept_x = -1
    var count = 0        # the linear rows, the first block of the border
    if of_rows:
        count = limits[0].count
        var columns = block     # dx for a push on a free variable
        if bounded:
            var one = r.forward.number(sides.on, Float32(1))
            var free = r.forward.sub(one, sides.on)
            var free_row = r.forward.reshape(free, [1, n])
            columns = r.forward.mul(block, free_row)
        kept_block = _keep(r, columns)
        var first = r.forward.narrow(border, 1, 0, count)
        kept_border = _keep(r, first)
        var lam = r.forward.narrow(held.lam, 0, 0, count)
        kept_lam = _keep(r, lam)
        kept_x = r.keep_answer()
    var g = r.gradient()
    var g_column = r.backward.reshape(g, [n, 1])
    if of_theta:
        var kept_t = r.backward.transpose(kept)
        var product = r.backward.matmul(kept_t, g_column)
        var negative = r.backward.scale(product, Float32(-1.0))
        var first = 0
        for q in range(len(parts)):  # small-loop(theta's parts: at most three)
            if r.wants(parts[q].at):
                var piece = r.backward.narrow(negative, 0, first, parts[q].count)
                var theta_bar = r.backward.reshape(piece, call.in_shapes[parts[q].at].dims())
                r.give(parts[q].at, theta_bar)
            first += parts[q].count
    if of_bounds:
        _give_bounds(r, g_column, n, kept_shift, kept_low, kept_high, lower_at, upper_at, box)
    if of_rows:
        # a row's words are [type | a | b]: d(a x - b) = da x - db stands in the border's rows and da lam in x's, so the
        # gradient of a is -(lam p + q x) and that of b is q, p and q the two blocks' answers to g; the type is a word
        var block_t = r.backward.transpose(kept_block)
        var p_column = r.backward.matmul(block_t, g_column)
        var border_t = r.backward.transpose(kept_border)
        var q_column = r.backward.matmul(border_t, g_column)
        var p_row = r.backward.reshape(p_column, [1, n])
        var x_row = r.backward.reshape(kept_x, [1, n])
        var by_push = r.backward.matmul(kept_lam, p_row)
        var by_limit = r.backward.matmul(q_column, x_row)
        var both = r.backward.add(by_push, by_limit)
        var a_bar = r.backward.scale(both, Float32(-1.0))
        var kind_bar = r.backward.full([count, 1], Float32(0))
        var table_bar = r.backward.join([kind_bar, a_bar, q_column], 1)
        var rows_bar = r.backward.reshape(table_bar, call.in_shapes[rows_at].dims())
        r.give(rows_at, rows_bar)
    return True


struct _Fit(Copyable, Movable):
    """curve_fit's model at the fit, as values of one program."""
    var point: Int        # (xdata, p), when xdata is among the variables (-1: not)
    var by_x: Int         # the model's Jacobian in xdata, (m, mx) (-1: not asked)
    var jac: Int          # in the parameters, (m, n)
    var jac_t: Int
    var residuals: Int    # r = f - y, (m,)
    var weighted_r: Int   # W r, (m,)
    var weighted_jt: Int  # J^T W, (n, m)

    def __init__(out self):
        self.point = -1
        self.by_x = -1
        self.jac = -1
        self.jac_t = -1
        self.residuals = -1
        self.weighted_r = -1
        self.weighted_jt = -1


def _fit_at(mut p: RuleProgram, program: String, asks: _Asks, fitted: Int, x_at: Int, y_at: Int, s_at: Int,
            of_x: Bool, matrix: Bool, m: Int, mx: Int, n: Int) raises -> _Fit:
    """The first question of curve_fit's rule at the parameters `fitted`, and the weights: the forward program and the
    guard ask the same one. `of_x`: with xdata among the variables; `matrix`: sigma is the covariance matrix."""
    var fit = _Fit()
    var x_flat = p.line(x_at)
    var y_flat = p.line(y_at)
    var model = -1
    if of_x:
        fit.point = p.join([x_flat, fitted], 0)
        var asked = _ask_jacobian(p, _made(String(""), program), fit.point, -1)
        model = p.output(asked, asks.fun, [m])
        var whole = p.output(asked, asks.jac, [m, mx + n])
        fit.by_x = p.narrow(whole, 1, 0, mx)
        fit.jac = p.narrow(whole, 1, mx, n)
    else:
        var asked = _ask_jacobian(p, _made(String("rot"), program), fitted, x_flat)
        model = p.output(asked, asks.fun, [m])
        fit.jac = p.output(asked, asks.jac, [m, n])
    fit.residuals = p.sub(model, y_flat)
    fit.jac_t = p.transpose(fit.jac)
    fit.weighted_r = fit.residuals
    fit.weighted_jt = fit.jac_t
    if s_at >= 0 and matrix:
        # W, the inverse of the matrix its lower triangle gives, the one the fit reads (optimize/lsq_whole.mojo)
        var w = p.call(String("linalg.inv"), [s_at],
                       rule_mark(String("a"), 0) + ", \"assume_a\": \"pos\", \"lower\": true", [m, m])
        var column = p.reshape(fit.residuals, [m, 1])
        var answered = p.matmul(w, column)
        fit.weighted_r = p.reshape(answered, [m])
        fit.weighted_jt = p.matmul(fit.jac_t, w)
    elif s_at >= 0:
        var s_flat = p.line(s_at)
        var r_once = p.div(fit.residuals, s_flat)
        fit.weighted_r = p.div(r_once, s_flat)
        var jt_once = p.div(fit.jac_t, s_flat)
        fit.weighted_jt = p.div(jt_once, s_flat)
    return fit^


def _curve_fit(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, asks: _Asks) raises -> Bool:
    """optimize.curve_fit (module note): the gradients of ydata and sigma through S = H^-1 J^T W, of xdata through
    H^-1 dF/dx, of a bound through what moves with it; on the free parameters when bounds are given."""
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
    var matrix = False   # sigma: one error, one a point, or the points' covariance matrix
    if s_at >= 0:
        var weights = call.in_shapes[s_at].count()
        matrix = weights != 1 and call.in_shapes[s_at].ndim == 2 and call.in_shapes[s_at].d[0] == m and weights == m * m
        if weights != 1 and not matrix and (call.in_shapes[s_at].ndim != 1 or weights != m):
            return False
    var lower_at = call.array("bounds_lower")
    var upper_at = call.array("bounds_upper")
    if not (_bound_fits(call, lower_at, n) and _bound_fits(call, upper_at, n)):
        return False
    var of_x = r.wants(x_at)
    var of_y = r.wants(y_at)
    var of_s = r.wants(s_at)
    var of_bounds = r.wants(lower_at) or r.wants(upper_at)
    if not (of_x or of_y or of_s or of_bounds):
        return True
    # FORWARD: the model's values and Jacobian at the fit, with xdata among the variables only when its gradient is asked
    var fit = _fit_at(r.forward, program, asks, r.n, x_at, y_at, s_at, of_x, matrix, m, mx, n)
    var point = fit.point
    var weighted_r = fit.weighted_r
    var weighted_jt = fit.weighted_jt
    var second = 0   # sum_i (W r)_i Hessian_p(f_i), (n, n)
    var mixed = -1   # sum_i (W r)_i d2f_i / dp dx, (n, mx)
    if of_x:
        var curved = _ask_hessian(r.forward, _made(String("dot"), program), point, weighted_r)
        var joint = r.forward.output(curved, asks.hess, [mx + n, mx + n])
        var of_p = r.forward.narrow(joint, 0, mx, n)
        second = r.forward.narrow(of_p, 1, mx, n)
        mixed = r.forward.narrow(of_p, 1, 0, mx)
    else:
        var x_flat = r.forward.line(x_at)
        var data = r.forward.join([x_flat, weighted_r], 0)
        var curved = _ask_hessian(r.forward, _made(String("rot+dot"), program), r.n, data)
        second = r.forward.output(curved, asks.hess, [n, n])
    var normal = r.forward.matmul(weighted_jt, fit.jac)
    var h = r.forward.add(normal, second)
    var right = weighted_jt
    var right_x = -1
    if of_x:
        var first = r.forward.matmul(weighted_jt, fit.by_x)
        right_x = r.forward.add(first, mixed)
    var system = h       # H on the free parameters
    var sides = _Box()
    if lower_at >= 0 or upper_at >= 0:
        var low = _bound(r.forward, lower_at)
        var high = _bound(r.forward, upper_at)
        var cost = _fit_cost(r.forward, weighted_jt, fit.jac_t, fit.residuals, weighted_r, n, m)
        sides = _on_bound(r.forward, r.n, low, high, cost, True)
        system = _free_system(r.forward, h, n, sides.on)
        right = _free_rows(r.forward, right, n, sides.on)
        if of_x:
            right_x = _free_rows(r.forward, right_x, n, sides.on)
        # the guard: the cost's gradient J^T W r in the parameters, where one is on a bound
        var guard_low = _bound(r.guard, lower_at)
        var guard_high = _bound(r.guard, upper_at)
        var again = _fit_at(r.guard, program, asks, r.n, x_at, y_at, s_at, of_x, matrix, m, mx, n)
        var guard_cost = _fit_cost(r.guard, again.weighted_jt, again.jac_t, again.residuals, again.weighted_r, n, m)
        var guard_sides = _on_bound(r.guard, r.n, guard_low, guard_high, guard_cost, True)
        var flag = _box_flag(r.guard, guard_sides, guard_cost.gradient, guard_cost.floor, of_bounds)
        r.refuse_if(flag, String(_DEGENERATE_WORDS))
    var inverse = _inverse_of(r.forward, system, n)
    var kept = -1     # S = H^-1 J^T W, (n, m)
    var kept_s = -1   # 2 r / sigma, (m,); of a covariance matrix W r
    var kept_x = -1   # H^-1 dF/dx, (n, mx)
    if of_y or of_s:
        var s_matrix = r.forward.matmul(inverse, right)
        kept = _keep(r, s_matrix)
    if of_s and matrix:
        kept_s = _keep(r, weighted_r)
    elif of_s:
        var s_flat = r.forward.line(s_at)
        var ratio = r.forward.div(fit.residuals, s_flat)
        var twice = r.forward.scale(ratio, Float32(2.0))
        kept_s = _keep(r, twice)
    if of_x:
        var x_matrix = r.forward.matmul(inverse, right_x)
        kept_x = _keep(r, x_matrix)
    var kept_shift = -1   # dx / d(bounds)
    var kept_low = -1
    var kept_high = -1
    if of_bounds:
        var shift = _bound_shift(r.forward, inverse, h, n, sides.on)
        kept_shift = _keep(r, shift)
        if sides.low >= 0:
            kept_low = _keep(r, sides.low)
        if sides.high >= 0:
            kept_high = _keep(r, sides.high)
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
        if of_s and matrix:
            _give_covariance(r, s_at, along, kept_s, m)
        elif of_s:
            var each = r.backward.mul(kept_s, along)
            r.give(s_at, each)
    if of_x:
        var kept_xt = r.backward.transpose(kept_x)
        var product = r.backward.matmul(kept_xt, g_column)
        var negative = r.backward.scale(product, Float32(-1.0))
        var x_bar = r.backward.reshape(negative, call.in_shapes[x_at].dims())
        r.give(x_at, x_bar)
    if of_bounds:
        _give_bounds(r, g_column, n, kept_shift, kept_low, kept_high, lower_at, upper_at, -1)
    return True


def _give_covariance(mut r: RuleBuild, s_at: Int, along: Int, weighted_r: Int, m: Int) raises:
    """The gradient of sigma given as the points' covariance matrix C (module note): W = C^-1, so dF = -J^T W dC W r and
    the gradient is G = (S^T g)(W r)^T. The fit reads the lower triangle, whose value (i, j) stands at (j, i) too:
    G + G^T below the diagonal, G on it, 0 above it."""
    var along_column = r.backward.reshape(along, [m, 1])
    var r_row = r.backward.reshape(weighted_r, [1, m])
    var whole = r.backward.matmul(along_column, r_row)
    var turned = r.backward.transpose(whole)
    var both = r.backward.add(whole, turned)
    var lower = r.backward.pattern(m, RULE_GE)
    var below = r.backward.mul(both, lower)
    var identity = r.backward.pattern(m, RULE_EQ)
    var twice = r.backward.mul(whole, identity)
    var c_bar = r.backward.sub(below, twice)
    r.give(s_at, c_bar)


# ---------------------------------------------------------------- integrate.solve_ivp


struct _Tableau(Movable):
    """One explicit pair's coefficients (core/rk_tableau.mojo, the solver's own): `stages` stages of a step and, when
    the interpolant is read, `total` with those it adds (the step's end as a stage, and DOP853's three more); a (stage
    i from stage l < i, total x total row-major), b (0 past the step's stages) and c. The interpolant
    y(x) = y_j + sum_i W_i(x) h K_i has W_i(x) = sum_q weights[q, i] f_q(x) over `basis` terms: the powers
    x, x^2, .. or (`turns`, DOP853) x, x (1 - x), x^2 (1 - x), x^2 (1 - x)^2, .."""
    var stages: Int
    var total: Int
    var a: List[Float32]
    var b: List[Float32]
    var c: List[Float32]
    var basis: Int
    var weights: List[Float32]
    var turns: Bool
    var rows: Int   # the rows after c_0 in a row of `interpolants` (optimize/dense_steps.mojo `ds_rows`)
    #: lane w1457 (lane w1456's task F1 (b)): THE SAME NUMBERS IN FLOAT64, place for place, for the rule of a FLOAT64 solve,
    #: whose steps the solver took with these (core/rk_tableau.mojo over the float64 word); empty in every other rule,
    #: which reads the float32 lists alone (`_exact`)
    var a64: List[Float64]
    var b64: List[Float64]
    var c64: List[Float64]
    var weights64: List[Float64]

    def __init__(out self):
        self.stages = 0
        self.total = 0
        self.a = List[Float32]()
        self.b = List[Float32]()
        self.c = List[Float32]()
        self.basis = 0
        self.weights = List[Float32]()
        self.turns = False
        self.rows = 0
        self.a64 = List[Float64]()
        self.b64 = List[Float64]()
        self.c64 = List[Float64]()
        self.weights64 = List[Float64]()


def _exact(rounded: List[Float32], exact: List[Float64], at: Int) -> Float64:
    """Number `at` of a tableau's list in float64: the float64 list's where the tableau holds one (a float64 solve's),
    else the float32 number itself."""
    if at < len(exact):
        return exact[at]
    return Float64(rounded[at])


def _tableau_number[W: DType, V: DType](word: Scalar[V]) -> Scalar[W]:
    """A number of core/rk_tableau.mojo, held in its word V, as the number W (audit w1457a): a float32 is itself; a
    binary64's 64 bits (V uint64, the only float64 word that file has) are the float64 they are."""
    comptime if V == DType.uint64:
        return rebind[Scalar[W]](bitcast[DType.float64](rebind[UInt64](word)))
    else:
        return rebind[Scalar[W]](word)


def _tableau_numbers[W: DType](
    method: String, dense: Bool, mut a: List[Scalar[W]], mut b: List[Scalar[W]], mut c: List[Scalar[W]],
    mut weights: List[Scalar[W]],
):
    """The numbers of `_tableau` over W, float32 or float64, in `_tableau`'s own order and by its own statements (lane
    w1457). V: the word core/rk_tableau.mojo holds such a number in (`_word` there makes a float32 of every number whose
    word is not uint64, float64 among them, so float64 is never asked of it)."""
    comptime V = DType.uint64 if W == DType.float64 else DType.float32
    var words = List[Scalar[V]]()
    var width = 0
    var stages = 6
    var total = 7 if dense else 6
    var basis = 4
    var turns = False
    if method == "RK23":
        stages = 3
        width = 4
        basis = 3
        words = rk23_words[V]()
    elif method == "DOP853":
        stages = 12
        width = 16
        basis = 7
        turns = True
        words = dop853_words[V]()
    elif method != "RK45":
        return
    if width > 0:
        total = width if dense else stages
    for i in range(total):  # small-loop(the stages of one step: at most 16)
        for l in range(total):  # small-loop(as above)
            if l >= i:
                a.append(Scalar[W](0))
            elif width > 0:
                a.append(_tableau_number[W, V](words[i * width + l]))
            elif i < 6:
                a.append(_tableau_number[W, V](rk45_a[V](i, l)))
            else:
                a.append(_tableau_number[W, V](rk45_b[V](l)))  # (the step's end as a stage: its row is b)
        if i >= stages:
            b.append(Scalar[W](0))
        elif width > 0:
            b.append(_tableau_number[W, V](words[stages * width + i]))
        else:
            b.append(_tableau_number[W, V](rk45_b[V](i)))
        if i == 0:
            c.append(Scalar[W](0))
        elif i == stages:
            c.append(Scalar[W](1))  # (the step's end)
        elif width > 0:
            c.append(_tableau_number[W, V](words[rk_tab_c(width) + i]))
        else:
            c.append(_tableau_number[W, V](rk45_c[V](i)))
    if not dense:
        return
    for q in range(basis):  # small-loop(the interpolant's terms: at most 7)
        for i in range(total):  # small-loop(the stages: at most 16)
            if width == 0:
                weights.append(_tableau_number[W, V](rk45_p[V](i, q)))
            elif not turns:
                weights.append(_tableau_number[W, V](words[rk_tab_dense(False, width) + 3 * i + q]))
            elif q == 0:
                weights.append(b[i])  # F0 = the step, sum_i b_i h K_i
            elif q == 1:
                weights.append((Scalar[W](1) if i == 0 else Scalar[W](0)) - b[i])  # F1 = h K_0 - F0
            elif q == 2:
                # F2 = 2 F0 - h (K_12 + K_0), K_12 the slope at the step's end
                weights.append(Scalar[W](2) * b[i] - (Scalar[W](1) if i == 0 or i == stages else Scalar[W](0)))
            else:
                weights.append(_tableau_number[W, V](words[rk_tab_dense(True, width) + (q - 3) * width + i]))  # F3.. = h D K


def _tableau(method: String, dense: Bool, wide: Bool = False) -> _Tableau:
    """The tableau of 'RK45', 'RK23' or 'DOP853' (no stage for any other method); `dense`: with its interpolant. `wide`
    (lane w1457): with its numbers in float64 too, for the rule of a float64 solve."""
    var t = _Tableau()
    var width = 0
    if method == "RK45":
        t.stages = 6
        t.total = 7 if dense else 6
        t.basis = 4
        t.rows = 4
    elif method == "RK23":
        t.stages = 3
        width = 4
        t.basis = 3
        t.rows = 3
    elif method == "DOP853":
        t.stages = 12
        width = 16
        t.basis = 7
        t.rows = 7
        t.turns = True
    else:
        return t^
    if width > 0:
        t.total = width if dense else t.stages
    # the numbers: ONE BODY over the word (`_tableau_numbers`; lane w1457: the statements that stood here, word for word
    # for float32), into locals and then moved in (no two fields of `t` are lent at once)
    var a = List[Float32]()
    var b = List[Float32]()
    var c = List[Float32]()
    var weights = List[Float32]()
    _tableau_numbers[DType.float32](method, dense, a, b, c, weights)
    t.a = a^
    t.b = b^
    t.c = c^
    t.weights = weights^
    if wide:
        var a64 = List[Float64]()
        var b64 = List[Float64]()
        var c64 = List[Float64]()
        var weights64 = List[Float64]()
        _tableau_numbers[DType.float64](method, dense, a64, b64, c64, weights64)
        t.a64 = a64^
        t.b64 = b64^
        t.c64 = c64^
        t.weights64 = weights64^
    return t^


#: the most steps a DISCRETE adjoint replays (audit w1100b; module note THE STEP COUNT). A rule's program has no loop, so it
#: holds every step written out: about 60 (RK23) to 400 (DOP853) nodes a step, 'Radau' 150 in the backward and 80 in the
#: forward, at some 200 bytes of host words a node. At 2^13 steps that is between 100 and 650 MB of program for one
#: binding, beside the steps' rows; past it the backward is refused in words that name the bounded form
comptime DISCRETE_STEPS = 8192


def too_many_steps(mut r: RuleBuild, steps: Int) raises -> Bool:
    """Whether a solve of `steps` steps is past DISCRETE_STEPS; its backward is then refused, in words. Once per binding."""
    if steps <= DISCRETE_STEPS:
        return False
    _refuse_always(r, String("the solve took ") + String(steps) + " steps, and the discrete adjoint, which keeps every step "
                   + "and writes each out in its backward, replays at most " + String(DISCRETE_STEPS) + ": ask "
                   + "adjoint='continuous', the bounded-memory form, which integrates the adjoint equations backward and "
                   + "keeps no step (t_eval=[tf] when the end alone is needed)")
    return True


def _weighted(mut p: RuleProgram, terms: List[Int], weights: List[Float32], first: Int, count: Int,
              exact: List[Float64]) raises -> Int:
    """sum over l < count of weights[first + l] * terms[l], added in ascending l; a zero weight's term is left out.
    -1: no term. `exact` (lane w1457): the same weights in float64, which a float64 program multiplies by (`_exact`;
    empty: the float32 numbers themselves)."""
    var total = -1
    for l in range(count):  # small-loop(the stages of one step: at most 16)
        var factor = weights[first + l]
        if factor == Float32(0):
            continue
        var part = p.scale_exact(terms[l], factor, _exact(weights, exact, first + l))
        total = part if total < 0 else p.add(total, part)
    return total


def _weights_matrix(mut p: RuleProgram, table: _Tableau) raises -> Int:
    """The interpolant's weights as a matrix (basis, total) of the program, once per program."""
    var rows = List[Int]()
    for q in range(table.basis):  # small-loop(the interpolant's terms: at most 7)
        var cells = List[Int]()
        for i in range(table.total):  # small-loop(the stages: at most 16)
            var at = q * table.total + i
            var cell = p.full_exact([1, 1], table.weights[at], _exact(table.weights, table.weights64, at))
            cells.append(cell)
        var row = p.join(cells, 1)
        rows.append(row)
    return p.join(rows, 0)


def _terms(mut p: RuleProgram, table: _Tableau, x: Int, count: Int, sloped: Bool, mut slopes: Int) raises -> Int:
    """The interpolant's terms at the positions `x` (count,), a column a term: (count, basis). `sloped`: their
    derivatives in x too, into `slopes`, by the product rule along the same chain (a term is the one before it times x,
    or times 1 - x)."""
    var columns = List[Int]()
    var steep = List[Int]()
    var one = p.number(x, Float32(1))
    var rest = p.sub(one, x)
    var term = x
    var slope = -1
    if sloped:
        slope = p.full([count], Float32(1))
    for q in range(table.basis):  # small-loop(the interpolant's terms: at most 7)
        if q > 0:
            var turn = table.turns and q % 2 == 1
            var by = rest if turn else x
            if sloped:
                var carried = p.mul(slope, by)
                slope = p.sub(carried, term) if turn else p.add(carried, term)
            term = p.mul(term, by)
        var column = p.reshape(term, [count, 1])
        columns.append(column)
        if sloped:
            var slope_column = p.reshape(slope, [count, 1])
            steep.append(slope_column)
    if sloped:
        slopes = p.join(steep, 1)
    return p.join(columns, 1)


def _solve_ivp(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, asks: _Asks, extent: Int) raises -> Bool:
    """integrate.solve_ivp's `y` (module note): the gradients of y0, args and t_span by the derivative of the answered
    steps, accumulated backward over them; with t_eval, through each step's interpolant."""
    var solver = verify_c_function_find(call.name)
    var times_at = _output_named(solver, String("t"))
    if call.out_shape.ndim != 2 or times_at < 0 or _output_named(solver, String("y")) != call.output:
        return False
    var program = _program_of(doc, root, "fun")
    var allowed: List[String] = [String("t_span"), String("y0"), String("args"), String("t_eval"), String("jac_sparsity")]
    if program.byte_length() == 0 or not _named_only(call, allowed) or not _absent(doc, root, "events"):
        return False
    var method = String("RK45")
    var named = json_member(doc, root, "method")
    if named >= 0:
        if json_kind(doc, named) != JSON_STRING:
            return False
        method = json_string(doc, named)
    var n = call.out_shape.d[0]
    var points = call.out_shape.d[1]
    var y0_at = call.array("y0")
    var args_at = call.array("args")
    var span_at = call.array("t_span")
    var eval_at = call.array("t_eval")
    if y0_at < 0 or span_at < 0 or call.in_shapes[y0_at].ndim != 1 or call.in_shapes[y0_at].d[0] != n:
        return False
    if call.in_shapes[span_at].count() != 2:
        return False
    if eval_at >= 0 and call.in_shapes[eval_at].count() != points:
        return False
    var of_span = r.wants(span_at)
    var of_eval = r.wants(eval_at)
    if not (r.wants(y0_at) or r.wants(args_at) or of_span or of_eval):
        return True
    # (lane w1100, audit w1100a: 'Radau', 'BDF' and 'LSODA' never come here: optimize/rules_implicit_ivp.mojo
    # `fn_implicit_solver_rule` takes them, and the words that refused them here went with that. A method that is none of
    # the three explicit pairs has no tableau below and answers False)
    var dense = eval_at >= 0
    # lane w1457: a FLOAT64 solve (`call.wide`: optimize/rules_implicit_ivp.mojo `_float64_rule` hands it here) is replayed
    # with the float64 numbers of its tableau and asks its program in float64 (`_jacobian_at`)
    var table = _tableau(method, dense, call.wide)
    if table.stages == 0:
        return False
    var steps = points - 1
    var rows_at = _output_named(solver, String("interpolants"))
    # whether the call answered its steps in the solver's own time: it must with t_eval, and it does with
    # dense_output=True (no call is needed then); else the lengths come from the answered times (`_since_start`)
    var stepped = dense
    if dense:
        if extent <= 0 or rows_at < 0 or not _truth(doc, root, "dense_output"):
            _refuse_always(r, String(_DENSE_WORDS))
            return True
        steps = extent
        # the guard: an integration of no length (the interpolants' direction is that of tf - t0 as float32)
        var ends = r.guard.line(span_at)
        var first = r.guard.narrow(ends, 0, 0, 1)
        var last = r.guard.narrow(ends, 0, 1, 1)
        var same = r.guard.compare(RULE_EQ, first, last)
        r.refuse_if(same, String(_POINT_WORDS))
    elif extent == steps and rows_at >= 0:
        stepped = True
    if steps < 1:
        return False
    if too_many_steps(r, steps):
        return True
    var k = call.in_shapes[args_at].count() if args_at >= 0 else 0
    # FORWARD: what the backward replays is kept; nothing else
    var since_kept = -1   # the steps' times since t0, (steps + 1,), when the call did not answer its steps
    var heads_kept = -1   # the head of each step's row: its times in the solver's own time
    var body_kept = 0     # the answer (n, points), or with t_eval the steps' interpolants, a row a step
    var eval_kept = -1    # t_eval
    var times_wide = -1   # a float64 solve that did not answer its steps: the answered times, kept whole (lane w1457)
    if dense:
        body_kept = r.keep_output(rows_at, [steps, _ROW_HEAD + (1 + table.rows) * n])
        heads_kept = body_kept
        eval_kept = r.keep_input(eval_at)
    elif call.wide:
        # lane w1457: A FLOAT64 SOLVE. The forward program is float32's (autograd/function_rule_kit.mojo `RuleBuild`: the
        # backward and the guard alone are written in float64), so it cuts nothing out of a float64 output: the steps'
        # rows, or the answered times, are kept whole as the call answered them, and the backward reads the rows' heads
        # in place (`_replay` narrows the columns it reads) or subtracts the first time itself (`_since_start`, below)
        body_kept = r.keep_answer()
        if stepped:
            heads_kept = r.keep_output(rows_at, [steps, _ROW_HEAD + (1 + table.rows) * n])
        else:
            times_wide = r.keep_output(times_at, [points])
    else:
        body_kept = r.keep_answer()
        if stepped:
            var whole = r.forward.output(r.n, rows_at, [steps, _ROW_HEAD + (1 + table.rows) * n])
            var heads = r.forward.narrow(whole, 1, 0, _ROW_HEAD)
            heads_kept = _keep(r, heads)
        else:
            var times = r.forward.output(r.n, times_at, [points])
            var since = _since_start(r.forward, times, points)
            since_kept = _keep(r, since)
    var span_kept = r.keep_input(span_at)
    var args_kept = -1
    if args_at >= 0:
        args_kept = r.keep_input(args_at)
    var g = r.gradient()
    if times_wide >= 0:
        since_kept = _since_start(r.backward, times_wide, points)  # (the backward's first node; float64: one subtraction)
    var asking = asks.copy()
    if call.wide:
        _asks_float64(asking)  # (one lookup, once per binding of a float64 solve's rule)
    return _replay(call, r, asking, table, program, n, k, steps, points, since_kept, heads_kept, body_kept, eval_kept,
                   span_kept, args_kept, g, y0_at, args_at, span_at, eval_at)


def _since_start(mut p: RuleProgram, times: Int, count: Int) raises -> Int:
    """The answered `times` (count,) less the first one, subtracted in float64 as the solve answers them and then cast:
    the solver's own time words, whose differences are its own steps' lengths. (In float32 the subtraction of two times
    near 2000 would keep three digits of a step of 0.1.) By the library's own running integral of the constant 1,
    integrate.cumulative_trapezoid, which reads the float64 field beside the tensor. Once when a recorded node whose
    input requires a gradient runs, outside every loop over steps or stages. A FLOAT64 program (lane w1457) holds the
    times as the float64 numbers they are, and subtracts the first from each: the same differences, no call."""
    if p.wide:
        var held = p.widened(times)
        var first = p.narrow(held, 0, 0, 1)
        return p.sub(held, first)
    var ones = String("[1.0")
    for _ in range(1, count):  # small-loop(the solver's steps, once per binding)
        ones += ", 1.0"
    ones += "]"
    return p.call(String("integrate.cumulative_trapezoid"), [times],
                  String("\"y\": {\"@array\": ") + ones + "}, " + rule_mark(String("x"), 0) + ", \"initial\": 0", [count])


def _replay(call: RuleCall, mut r: RuleBuild, asks: _Asks, table: _Tableau, program: String, n: Int, k: Int,
            steps: Int, points: Int, since: Int, heads: Int, kept: Int, requested: Int, span_kept: Int, args_kept: Int,
            g: Int, y0_at: Int, args_at: Int, span_at: Int, eval_at: Int) raises -> Bool:
    """The backward program of solve_ivp's rule over its `steps` steps, the last first (module note). `requested` < 0:
    `kept` is the answer (n, points), a state a step's end, and `g` its gradient; else `requested` holds t_eval's
    `points` times, `kept` is the `interpolants` (a row a step) and `g` (n, points) the gradient of the states at those
    times. `heads` >= 0: the first words of the steps' rows, their times in the solver's own time; else `since` holds the
    steps' times since t0 (steps + 1,). `span_kept`: t_span, whose t0 the solver adds where it calls the function.
    What is the same for every step (their starts and lengths, the place of each requested time in its own step, the
    interpolant's terms there) is formed once, before the loop over the steps."""
    var dense = requested >= 0
    var of_args = r.wants(args_at)
    var of_span = r.wants(span_at)
    var of_eval = dense and r.wants(eval_at)
    var sloped = dense and (of_eval or of_span)   # the interpolants' derivatives in the time are read
    var made = _made(String(""), program)
    var theta = -1
    if k > 0:
        theta = r.backward.line(args_kept)
    var step_starts = -1    # the time each step starts at, (steps,)
    var step_lengths = -1   # and its length, with the direction's sign
    var ends = r.backward.line(span_kept)
    var t_first = r.backward.narrow(ends, 0, 0, 1)   # t0
    var toward = -1         # `heads`: the direction, +1 or -1, (1,)
    var row_starts = -1     # `heads`: the steps' starts and lengths in the solver's own time
    var row_lengths = -1
    if heads >= 0:
        var t_last = r.backward.narrow(ends, 0, 1, 1)
        var span = r.backward.sub(t_last, t_first)
        toward = r.backward.sign(span)
        var start_column = r.backward.narrow(heads, 1, _ROW_START, 1)
        row_starts = r.backward.reshape(start_column, [steps])
        var length_column = r.backward.narrow(heads, 1, _ROW_LENGTH, 1)
        row_lengths = r.backward.reshape(length_column, [steps])
        var elapsed = r.backward.mul(row_starts, toward)
        step_starts = r.backward.add(t_first, elapsed)
        step_lengths = r.backward.mul(row_lengths, toward)
    else:
        var from_first = r.backward.narrow(since, 0, 0, steps)
        var to_ends = r.backward.narrow(since, 0, 1, steps)
        step_lengths = r.backward.sub(to_ends, from_first)
        step_starts = r.backward.add(t_first, from_first)
    var starts = 0    # a step's start state a row
    var seeds = -1    # the gradient of a step's end state a row (t_eval None)
    var lam = 0
    var own = -1        # t_eval: 1.0 where a requested time (a row) lies in a step (a column); -1: there is one step
    var x = -1          # where each requested time lies in its own step, 0 .. 1, (points,)
    var weights = -1    # the interpolant's weight of each stage there, (points, total)
    var steep_t = -1    # and those weights' derivatives in x, (total, points)
    if dense:
        starts = r.backward.narrow(kept, 1, _ROW_HEAD, n)
        lam = r.backward.full([n], Float32(0))
        var eval_flat = r.backward.line(requested)
        var asked_after = r.backward.sub(eval_flat, t_first)
        var at_times = r.backward.mul(asked_after, toward)  # in the solver's own time
        var from_own = row_starts
        var length_own = row_lengths
        if steps > 1:
            # a time belongs to the one step with start < time <= end, the first step's start and the last one's end left
            # open; a row of `own` therefore holds one 1, and its product with the steps' words picks the step's word
            var end_column = r.backward.narrow(kept, 1, _ROW_END, 1)
            var at_column = r.backward.reshape(at_times, [points, 1])
            var every = r.backward.full([points, 1], Float32(1))
            var later_starts = r.backward.narrow(row_starts, 0, 1, steps - 1)
            var start_row = r.backward.reshape(later_starts, [1, steps - 1])
            var later = r.backward.compare(RULE_GT, at_column, start_row)
            var after = r.backward.join([every, later], 1)
            var inner_ends = r.backward.narrow(end_column, 0, 0, steps - 1)
            var end_row = r.backward.reshape(inner_ends, [1, steps - 1])
            var earlier = r.backward.compare(RULE_LE, at_column, end_row)
            var before = r.backward.join([earlier, every], 1)
            own = r.backward.mul(after, before)
            var start_words = r.backward.reshape(row_starts, [steps, 1])
            var picked_start = r.backward.matmul(own, start_words)
            from_own = r.backward.reshape(picked_start, [points])
            var length_words = r.backward.reshape(row_lengths, [steps, 1])
            var picked_length = r.backward.matmul(own, length_words)
            length_own = r.backward.reshape(picked_length, [points])
        var past = r.backward.sub(at_times, from_own)
        x = r.backward.div(past, length_own)
        var matrix = _weights_matrix(r.backward, table)
        var slopes = -1     # the terms' derivatives
        var terms = _terms(r.backward, table, x, points, sloped, slopes)
        weights = r.backward.matmul(terms, matrix)
        if sloped:
            var steep = r.backward.matmul(slopes, matrix)
            steep_t = r.backward.transpose(steep)
    else:
        starts = r.backward.transpose(kept)
        seeds = r.backward.transpose(g)
        var last_row = r.backward.narrow(seeds, 0, steps, 1)
        lam = r.backward.reshape(last_row, [n])
    var theta_bar = -1   # (k, 1)
    var start_bar = -1   # the gradient of the steps' start times, (1, 1)
    var length_bar = -1  # the gradient of the last step's length, (1, 1)
    var eval_bar = -1    # the gradient of t_eval, (points,)
    var j = steps - 1
    while j >= 0:  # driver-loop: over the solver's steps, the last first (program building, once per binding)
        var t_here = r.backward.narrow(step_starts, 0, j, 1)
        var h = r.backward.narrow(step_lengths, 0, j, 1)
        var row = r.backward.narrow(starts, 0, j, 1)
        var state = r.backward.reshape(row, [n])
        var lam_column = r.backward.reshape(lam, [n, 1])
        var by_stage = -1   # t_eval: the seeds of the stages, a column a stage, (n, total)
        var direct = -1     # t_eval: the seed of the step's start state, (n, 1)
        var inside = g      # t_eval: the gradient of the states at the times of this step, 0 at the others
        if dense:
            if own >= 0:
                var column = r.backward.narrow(own, 1, j, 1)
                var within = r.backward.reshape(column, [points])
                inside = r.backward.mul(g, within)
            by_stage = r.backward.matmul(inside, weights)
            direct = r.backward.sum(inside, [1])
        var need_length = of_span and j == steps - 1
        var h_k = List[Int]()        # h K_i, (n,)
        var by_y = List[Int]()       # d(h K_i)/dy_j, (n, n)
        var by_theta = List[Int]()   # d(h K_i)/dtheta, (n, k)
        var by_start = List[Int]()   # d(h K_i)/dt_j, (n, 1)
        var by_length = List[Int]()  # d(h K_i)/dh, (n, 1)
        var gathered = -1            # sum_i (d(h K_i)/dy_j)^T u_i, (n, 1)
        for i in range(table.total):  # small-loop(the stages of one step: at most 16)
            var point = state
            var tau = t_here
            if i > 0:
                var ahead = _weighted(r.backward, h_k, table.a, i * table.total, i, table.a64)
                point = r.backward.add(state, ahead)
                var part = r.backward.scale_exact(h, table.c[i], _exact(table.c, table.c64, i))
                tau = r.backward.add(t_here, part)
            var parts: List[Int] = [tau, point]
            if k > 0:
                parts.append(theta)
            var joined = r.backward.join(parts, 0)
            # K_i, and its Jacobian (n, 1 + n + k): by t, by y, by theta (`_jacobian_at`: the first question in the program's
            # width; a float32 program's two outputs as they were read here)
            var jac = -1
            var slope = _jacobian_at(r.backward, made, joined, asks, n, jac)
            var jac_t = r.backward.narrow(jac, 1, 0, 1)
            var jac_y = r.backward.narrow(jac, 1, 1, n)
            var in_y = jac_y
            var in_theta = -1
            var in_start = jac_t
            var in_length = -1
            if of_args:
                in_theta = r.backward.narrow(jac, 1, 1 + n, k)
            if need_length and table.c[i] != Float32(0):
                in_length = r.backward.scale_exact(jac_t, table.c[i], _exact(table.c, table.c64, i))
            if i > 0:
                var before_y = _weighted(r.backward, by_y, table.a, i * table.total, i, table.a64)
                var through_y = r.backward.matmul(jac_y, before_y)
                in_y = r.backward.add(jac_y, through_y)
                if of_args:
                    var before_theta = _weighted(r.backward, by_theta, table.a, i * table.total, i, table.a64)
                    var through_theta = r.backward.matmul(jac_y, before_theta)
                    in_theta = r.backward.add(in_theta, through_theta)
                if of_span:
                    var before_start = _weighted(r.backward, by_start, table.a, i * table.total, i, table.a64)
                    var through_start = r.backward.matmul(jac_y, before_start)
                    in_start = r.backward.add(jac_t, through_start)
                if need_length:
                    var before_length = _weighted(r.backward, by_length, table.a, i * table.total, i, table.a64)
                    var through_length = r.backward.matmul(jac_y, before_length)
                    in_length = through_length if in_length < 0 else r.backward.add(in_length, through_length)
            var scaled_k = r.backward.mul(slope, h)
            h_k.append(scaled_k)
            var scaled_y = r.backward.mul(in_y, h)
            by_y.append(scaled_y)
            if of_args:
                var scaled_theta = r.backward.mul(in_theta, h)
                by_theta.append(scaled_theta)
            if of_span:
                var scaled_start = r.backward.mul(in_start, h)
                by_start.append(scaled_start)
            if need_length:
                var whole = r.backward.reshape(slope, [n, 1])
                if in_length >= 0:
                    var grown = r.backward.mul(in_length, h)
                    whole = r.backward.add(whole, grown)
                by_length.append(whole)
            # the stage's seed u_i: b_i lam_{j+1}, and what the requested times inside the step give it
            var seed = -1
            if table.b[i] != Float32(0):
                seed = r.backward.scale_exact(lam_column, table.b[i], _exact(table.b, table.b64, i))
            if dense:
                var given = r.backward.narrow(by_stage, 1, i, 1)
                seed = given if seed < 0 else r.backward.add(seed, given)
            if seed < 0:
                continue
            var y_t = r.backward.transpose(scaled_y)
            var to_state = r.backward.matmul(y_t, seed)
            gathered = to_state if gathered < 0 else r.backward.add(gathered, to_state)
            if of_args:
                var theta_t = r.backward.transpose(by_theta[i])
                var to_theta = r.backward.matmul(theta_t, seed)
                theta_bar = to_theta if theta_bar < 0 else r.backward.add(theta_bar, to_theta)
            if of_span:
                var start_t = r.backward.transpose(by_start[i])
                var to_start = r.backward.matmul(start_t, seed)
                start_bar = to_start if start_bar < 0 else r.backward.add(start_bar, to_start)
            if need_length:
                var length_t = r.backward.transpose(by_length[i])
                var to_length = r.backward.matmul(length_t, seed)
                length_bar = to_length if length_bar < 0 else r.backward.add(length_bar, to_length)
        if sloped:
            # the state at a time t_e of this step moves by sum_i W_i'(x) (h K_i) dx, x = (t_e - t_j) / h: `per_time` is
            # the gradient of t_e; the step's start gives its opposite, and the last step's length -x of it
            var columns = List[Int]()
            for i in range(table.total):  # small-loop(the stages of one step: at most 16)
                var column = r.backward.reshape(h_k[i], [n, 1])
                columns.append(column)
            var stages = r.backward.join(columns, 1)
            var speeds = r.backward.matmul(stages, steep_t)
            var weighed = r.backward.mul(inside, speeds)
            var each = r.backward.sum(weighed, [0])
            var flat = r.backward.reshape(each, [points])
            var per_time = r.backward.div(flat, h)
            if of_eval:
                eval_bar = per_time if eval_bar < 0 else r.backward.add(eval_bar, per_time)
            if of_span:
                var moved = r.backward.sum(per_time, [0])
                var by_move = r.backward.reshape(moved, [1, 1])
                start_bar = r.backward.sub(start_bar, by_move)
            if need_length:
                var placed = r.backward.mul(per_time, x)
                var stretched = r.backward.sum(placed, [0])
                var by_stretch = r.backward.reshape(stretched, [1, 1])
                length_bar = r.backward.sub(length_bar, by_stretch)
        # lam_j
        var carried = lam
        if gathered >= 0:
            var gathered_flat = r.backward.reshape(gathered, [n])
            carried = r.backward.add(carried, gathered_flat)
        if dense:
            var direct_flat = r.backward.reshape(direct, [n])
            carried = r.backward.add(carried, direct_flat)
        else:
            var seed_row = r.backward.narrow(seeds, 0, j, 1)
            var seed_here = r.backward.reshape(seed_row, [n])
            carried = r.backward.add(carried, seed_here)
        lam = carried
        j -= 1
    var y0_bar = r.backward.reshape(lam, call.in_shapes[y0_at].dims())
    r.give(y0_at, y0_bar)
    if of_args and theta_bar >= 0:
        var args_bar = r.backward.reshape(theta_bar, call.in_shapes[args_at].dims())
        r.give(args_at, args_bar)
    if of_span and start_bar >= 0 and length_bar >= 0:
        # t0 moves every step's start and shortens the last step; tf lengthens the last step (module note)
        var by_first = r.backward.sub(start_bar, length_bar)
        var by_ends = r.backward.join([by_first, length_bar], 0)
        var span_bar = r.backward.reshape(by_ends, call.in_shapes[span_at].dims())
        r.give(span_at, span_bar)
    if of_eval and eval_bar >= 0:
        var times_bar = r.backward.reshape(eval_bar, call.in_shapes[eval_at].dims())
        r.give(eval_at, times_bar)
    return True


# ---------------------------------------------------------------- the conditions of one call


def fn_solver_extent(rule: Int, out_names: List[String], outs: List[FnOut], numbers: List[Int]) raises -> Int:
    """An extent of the call whose outputs are named `out_names`, lie where `outs` says and have the numbers `numbers`
    (the session's record of the call, read in place through the rule door: lane w1110; before, the record itself,
    autograd/function_node.mojo FnRecord) that no shape of the node's inputs or of the differentiated output holds,
    and that the rule's program is built from: solve_ivp's own step count, the extent of its `ts` less one (0 when
    the call did not answer its steps; 0 for every other rule). Part of the binding's signature
    (autograd/ops_api.mojo `_function_graph`). Once per solver node that carries a gradient: name compares only."""
    if rule != FN_RULE_SOLVE_IVP and rule != FN_RULE_SENSITIVITY:
        return 0
    # lane w1100 (audit w1100a): a call that answered no `ts` but kept its steps for this node (a 'Radau' solve without
    # dense_output: optimize/ivp_fn_entry.mojo THE KEPT OUTPUT): a row a step; or (lane S5) a call with resets, whose kept
    # rows are its resets', dense_output or not, so the kept output is asked first
    for k in range(len(numbers)):  # small-loop(the call's outputs: integer compares only)
        if numbers[k] != FN_KEPT_NUMBER or k >= len(outs) or outs[k].result == 0:
            continue
        var rows = result_at(outs[k].result)
        # (a batch's resets: (states, 1 + the most events of one, words))
        return max(rows[].arrays[outs[k].field].extent(1 if rows[].arrays[outs[k].field].rank == 3 else 0), 0)
    for k in range(len(out_names)):  # small-loop(the call's outputs: name compares only)
        if out_names[k] != "ts" or k >= len(outs) or outs[k].result == 0:
            continue
        var kept = result_at(outs[k].result)
        return max(kept[].arrays[outs[k].field].count() - 1, 0)
    return 0


def fn_solver_unmet(rule: Int, out_names: List[String], outs: List[FnOut], notices: List[String]) raises -> String:
    """The condition of solver rule `rule` that the call does not meet whose outputs are named `out_names`, lie where
    `outs` says, and which left the warnings `notices` (the session's record, read in place: lane w1110), in words, "" when it meets it
    (module note THE CONDITIONS): a solve that did not converge (the call's own `success`); odeint, which answers no such
    word, says it in its notice (audit w1100b: the row of the time it stopped before holds a finite state, so the answer
    itself does not show it). Once per solver node that carries a gradient."""
    if rule == FN_RULE_ODEINT:
        for k in range(len(notices)):  # small-loop(one call's warnings: none to three)
            if "The integration stopped before the last time" in notices[k]:
                return String("the integration did not reach every time it was asked at, and the derivative is that of a "
                              + "completed integration")
        return String("")
    for k in range(len(out_names)):  # small-loop(the call's outputs: name compares only)
        if out_names[k] != "success" or k >= len(outs) or outs[k].result == 0:
            continue
        var kept = result_at(outs[k].result)
        if len(kept[].arrays[outs[k].field].data) > 0 and kept[].arrays[outs[k].field].data[0] == UInt8(0):
            if rule == FN_RULE_SOLVE_IVP or rule == FN_RULE_SENSITIVITY:
                return String("the integration did not reach the end of t_span (success is False), and the "
                              + "derivative is that of a completed integration")
            return String("the solve did not converge (success is False), and the implicit function theorem gives "
                          + "the derivative of a converged solution only")
        # lane w1301c: A BATCH OF PROBLEMS answers one word a problem (the first byte of each element: a bool's one
        # byte, or the low byte of a wider word; the statement above read the first problem's): ANY problem that did
        # not converge is the condition unmet. A call of one problem has no other element and reads nothing here. Once
        # per solver node that carries a gradient: a byte a problem
        var problems = kept[].arrays[outs[k].field].count()
        var byte_count = len(kept[].arrays[outs[k].field].data)
        if problems > 1 and byte_count >= problems:
            var item = byte_count // problems
            for j in range(1, problems):  # small-loop(the other problems of one call)
                if kept[].arrays[outs[k].field].data[j * item] == UInt8(0):
                    return String("a problem of the batch did not finish (its success is False: a solve that did not "
                                  + "converge, or an integration that did not reach the end of t_span), and the "
                                  + "derivative is that of problems that did")
    return String("")


def fn_solver_words(name: String) -> String:
    """What the standard refusal adds for a solver whose call has arguments no rule reads: which are served, "" for every
    other function (error path only)."""
    if name == "optimize.root":
        return String(". Its rule serves one start x0, or starts as the rows of x0, and a function that is a saved "
                      + "program, and gradients with respect to args, given as one tensor; the answer x carries them")
    if name == "optimize.minimize":
        return String(". Its rule serves one start x0, or starts as the rows of x0, and an objective that is a saved "
                      + "program, and gradients with respect to args, bounds and the linear constraints' rows; the "
                      + "answer x carries them")
    if name == "optimize.least_squares":
        return String(". Its rule serves loss='linear', and gradients with respect to args, given as one tensor, "
                      + "bounds_lower and bounds_upper; the answer x carries them. With dtype='float64' it has no gradient: its "
                      + "rule is computed in float32, fewer digits than were asked for")
    if name == "optimize.curve_fit":
        return String(". Its rule serves loss='linear' without nan_policy='omit', and gradients with respect to xdata, "
                      + "ydata, sigma, bounds_lower and bounds_upper; the answer popt carries them")
    if name == "integrate.solve_ivp":
        return String(". Its rule serves one state y0, by every method (adjoint=None: the exact derivative "
                      + "of the steps of 'RK45', 'RK23', 'DOP853' and 'Radau', the continuous adjoint of 'BDF' and "
                      + "'LSODA'; adjoint='continuous': the continuous adjoint of any), and gradients with respect to y0, args, t_span and t_eval; the answer y carries them, "
                      + "and with events, by the continuous adjoint, y at t_eval, t_events and y_events; with reset or "
                      + "event_times y_resets too, and the gradient of event_times, of one state or of states as the rows of y0. Without them states as the "
                      + "rows of y0 are served by adjoint='continuous' with t_eval given as a tensor: the steps of each "
                      + "are not kept. One large state (linear, mass, linear_solver, a sparse jac_sparsity) is served by "
                      + "integrate.solve_ivp_vjp, in y0, args and the numbers that the matrices linear and mass store, and not "
                      + "by adjoint='discrete': none of its steps is kept")
    if name == "integrate.odeint":
        return String(". Its rule serves the continuous adjoint, with rtol and atol given as numbers or None and "
                      + "without a band, tcrit, hmin, order limits or full_output, and gradients with respect to y0 and "
                      + "args; the answer y carries them")
    # audit w1100b: the other solver families: what each rule serves, and why the others have none
    # (integrate.solve_bvp's: optimize/rule_rows_integrate.mojo, in its own unit)
    # (the solver objects' functions: optimize/rules_steppers.mojo `steppers_words`)
    return String("")


def fn_solver_failed(error: String) -> String:
    """The reason listed when the forward program of a solver rule raised `error` at this call: the system of the
    implicit function theorem is singular at the solution (linalg.inv's LinAlgError: the Jacobian or the Hessian, or
    under constraints the Hessian on their tangent space or the active rows themselves), or the library could not
    answer the Jacobian or the Hessian there."""
    var reason = error.copy()
    if "not positive definite" in error or "must not contain infs or NaNs" in error:  # `_inverse_of`'s one value
        # (lane w1463: `_refinable`'s one value too, of a float64 call: the words' second half)
        reason = String("the matrix is singular, or not finite, to float32's precision (of a float64 call: or too "
                        + "ill-conditioned for a float64 solve that starts from its float32 inverse; a solve_ivp by "
                        + "'Radau' has adjoint='continuous' for such a system)")
    return String("the linear system of the implicit function theorem could not be formed and solved at the solution "
                  + "(its condition is a nonsingular Jacobian or Hessian, and under constraints independent active "
                  + "constraints and a Hessian that is nonsingular along them): ") + reason
