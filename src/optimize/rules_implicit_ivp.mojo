# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE OF AN IMPLICIT STEP OF integrate.solve_ivp (lane w1100, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d), task T5): method 'Radau', the three-stage Radau IIA formula of order 5. Beside
optimize/rules_solvers.mojo, which replays the explicit methods' steps, and reached before it
(`fn_implicit_solver_rule`, the entry of optimize/rule_rows_ivp.mojo): the answered step sequence is replayed
backward here too, the step count and every step's length held as the solve chose them, but a step is differentiated by
the IMPLICIT FUNCTION THEOREM on its own stage equations, never by replaying the Newton iteration that solved them.

ONE STEP. With y_j the step's start, h its length, c and A the formula's nodes and matrix (Hairer and Wanner, Solving
Ordinary Differential Equations II, table IV.5.6; the solver's own c and interpolant P, pkpd/ode_bodies.mojo _RD_*), the
stage increments Z_1, Z_2, Z_3 are the solution of

    Z_i = h sum_l a_il f(t_j + c_l h, y_j + Z_l, theta),        y_{j+1} = y_j + Z_3.

With Jy_l, Jth_l, Jt_l the Jacobian of f at stage l in y, theta and t (one question a stage, the exact Jacobian of the
saved program), and K_l its value:

    (I - h (A x I) diag(Jy)) dZ = h (A x I) [ diag(Jy) (1 x dy_j) + Jth dtheta + Jt (dt_j + c dh) ] + (A x I) K dh

THE ADJOINT OF THE STEP IS ONE LINEAR SOLVE WITH THE TRANSPOSE OF THAT MATRIX, of 3n rows. With u the seeds of the
stage increments (lam_{j+1} on Z_3, and what the requested times inside the step give each stage), w the solution of
M^T w = u, M^T's block (i, l) = [i = l] I - h a_li Jy_i^T, and s_l = h sum_i a_il w_i:

    lam_j       = g_j + lam_{j+1} + sum_l Jy_l^T s_l
    to theta    sum_l Jth_l^T s_l            (the parameter quadrature of the discrete adjoint)
    to t_j      sum_l Jt_l^T s_l
    to h        sum_l [ K_l^T s_l / h + c_l Jt_l^T s_l ]         (the last step alone: it ends at tf)

WHICH FORM, AND WHY. This is the adjoint of the discretisation (the discrete adjoint), as for the explicit methods: it
is the derivative of the numbers the steps answer, with two things said plainly. (1) The stage equations are taken as
SOLVED: the solver's simplified Newton iteration stops at its tolerance (a fraction of the step's error tolerance), so
the gradient is that of the exact solution of the equations the solver solved approximately; it agrees with a difference
quotient of the solver's own output to that tolerance, and to rounding where the right-hand side is linear in y (one
Newton step is then exact). (2) The step lengths are held, as for the explicit methods. So the rule is the
implicit-function form at each step's CONVERGED stage equations, exact to the tolerance of the stages, and never the
derivative of the Newton iteration's path; the function's own documentation states that accuracy (the `adjoint`
parameter of core/schema/functions/integrate_ivp.json). The CONTINUOUS adjoint is the named option
adjoint='continuous' (optimize/rules_adjoint_ivp.mojo, which this module's entry hands every method to, and 'BDF' and
'LSODA' by default).

THE CONDITION (audit w1100a). The theorem holds where a step's matrix is not singular. Every step's matrix is formed and
inverted in the FORWARD program when the recorded node runs (`_check_steps`, by the solvers' own `_inverse_of`): a
matrix that is singular, exactly or to float32's precision, or not finite is listed with that reason and a backward is
refused in words before it writes a gradient, where before the backward's own solve raised. What this costs a recorded
call whose input requires a gradient: three questions of the program and one inverse of 3 n rows a step when it runs,
and the same questions and one solve a step in its backward. Nothing of the first is kept for the second: a step's
inverse is 9 n^2 words, the row it is formed from 8 + 4 n.

THE FORWARD'S FACTORISATION IS NOT REUSED. The solver factors mu I - h J with the Jacobian of an EARLIER step (it is
refreshed only when the iteration converges slowly) in the variables that split the system into a real and a complex
part; the step's own matrix above has the Jacobian at each stage. The node answers neither, and keeping them would cost
every ordinary call.

WHERE THE STAGES COME FROM. A step's interpolant (optimize/dense_steps.mojo: the step's start y_j and the three columns of
Q, y(x) = y_j + q1 x + q2 x^2 + q3 x^3) passes through the stages: Z_s = q1 c_s + q2 c_s^2 + q3 c_s^3. With
dense_output=True the call answers its steps' interpolants and the rule reads them there. WITHOUT IT (audit w1100a;
before, the backward was refused and the caller told to ask for dense output) the solve keeps the same rows FOR A
RECORDING NODE ALONE: the function's kept output (core/function_call.mojo FUNCTION_KEEPS_OUTPUT; the schema's
"kept_output"; optimize/ivp_fn_entry.mojo THE KEPT OUTPUT), asked by a recorded call whose input requires a gradient and
by no other caller, so an ordinary solve keeps and pays nothing. Nothing is integrated a second time and nothing is
brought home by the rule.

THE MEMORY, in words: a step keeps 8 + 4 n float32 words (its row), so an integration of S steps of n states keeps
S (8 + 4 n) words for its backward, and the backward's program holds three Jacobian questions and one solve of 3 n rows a
step. WHY THERE IS NO CHECKPOINT COUNT (audit w1100a). Checkpointing a discrete adjoint (Griewank and Walther,
"Algorithm 799: revolve", ACM TOMS 26, 2000, the public scheme) keeps the state every k steps and RECOMPUTES the steps
between. Here the recomputation would have to give the same steps again, and it cannot: the controller of this method
carries its last step's error norm and the age of its Jacobian from step to step, so a solve restarted at a kept state
chooses other lengths, and a rule's program, bound for one step count with no loop (autograd/nn_cbw.mojo
`_check_program`), cannot hold a run whose step count the numbers decide. A row is also already small: it is four states,
where a checkpoint is one. The bound on memory for a long integration is the continuous adjoint, whose unit of
recomputation is the interval between two answered times and which keeps no step at all
(optimize/rules_adjoint_ivp.mojo THE MEMORY: 2 n + K words of state for an integration asked at its end). A solve of more
than DISCRETE_STEPS steps (optimize/rules_solvers.mojo) is refused in words that name that form.

t_eval: a requested time t_e in step j has y(t_e) = y_j + sum_s W_s(x) Z_s, W_s(x) = sum_q P[s][q] x^(q+1), the
solver's own interpolant: linear in the stage increments, so its seed reaches lam_j directly and stage s by W_s(x). The
times' own gradients and those of t_span are the explicit rule's, with Z in the place of h K.

IN FLOAT64 (lane w1463, 2027-01-02). A float64 solve by 'Radau' (dtype='float64', float64 tensors: `_float64_rule`) has
the same rule by the same text, ONE BODY OVER THE WORD at the level of the rule: the kit writes `r`'s three programs in
float64 (autograd/function_rule_kit.mojo `RuleBuild`: the forward too, so the condition below is computed on the float64
rows as float64 numbers), and what is a number of the rule is held in both widths:
  the formula's c, A and P      `_radau_c`, `_radau_a`, `_radau_p` over the number's type: the float64 nearest the same
                                expressions (`RuleProgram.scale_exact`, `_Tableau.weights64`)
  a stage's question            the program's value and Jacobian asked in float64 (optimize/rules_solvers.mojo
                                `_jacobian_at`: sensitivity.evaluate at the point)
  the steps' rows               the float64 solve's own: `interpolants`, or the output it keeps for this node
                                (optimize/ivp_fn_entry.mojo THE KEPT OUTPUT, in the solve's word)
  each step's solve             float64 by refinement from the float32 inverse of the step's matrix
                                (optimize/rules_solvers.mojo A LINEAR SOLVE IN FLOAT64: seven sweeps, error below
                                float64's unit where ||I - X M|| <= 0.01)
THE CONDITION there is two: the theorem's (the step's matrix, rounded to float32, is not singular to float32's
precision) and the refinement's (a bound of ||I - X M||, derived in that note, is at most 0.01), both met where the node
runs (`_refinable`); a step whose matrix is too ill-conditioned for that start (its condition above some 1e4 over its
order) is listed with that reason and the backward refused in words that name adjoint='continuous', whose backward
integration factors in float64. The memory: a step's row is 8 + 4 n float64 numbers; the backward's program holds, a
step, three questions, one float32 inverse and fifteen float64 products of the matrix with a column.

NOT SERVED BY A DISCRETE RULE: 'BDF' and 'LSODA' (the continuous adjoint is theirs; optimize/rules_adjoint_ivp.mojo WHY
BDF AND LSODA HAVE NO DISCRETE ADJOINT HERE; adjoint='discrete' with either is refused in `_MULTISTEP_WORDS`). A solve
with events, of every method: the states at t_eval, the events' times and their states have the continuous adjoint
(optimize/rules_adjoint_ivp.mojo EVENTS), and adjoint='discrete' has none.

CARE: `fn_implicit_solver_rule` is two integer compares for every solver rule that is not solve_ivp's or odeint's, and
some fifteen substring tests of the arguments for an explicit solve_ivp, once per node, output and set of shapes; nothing here
runs per call or per element. A call that asks no gradient never enters this module, and
the solver's own statements and bits are untouched. State: none. UNSAFE MEMORY OPERATIONS: none."""
from core.native_json_value import JsonDoc, JSON_OBJECT, json_parse, json_kind
from core.verify_c import verify_c_function_find
from autograd.function_node_words import FN_KEPT_NUMBER
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_EQ, RULE_GT, RULE_LE
from optimize.rules_solvers import (
    FN_RULE_SOLVE_IVP, FN_RULE_ODEINT, fn_solver_rule, _Asks, _asks, _asks_float64, _Tableau, _weights_matrix, _terms, _ask_jacobian,
    _made, _refuse_always, _program_of, _absent, _truth, _text_is, _named_only, _output_named, _inverse_of, _ROW_HEAD,
    _ROW_END, _ROW_START, _ROW_LENGTH, _POINT_WORDS, too_many_steps,
)
from optimize.rules_solvers import _jacobian_at, _refinable, _solved  # lane w1463: the float64 forms
from optimize.rules_solvers import solver_problem_call, solver_problems  # lane w1301c: states as the rows of y0
from optimize.rules_adjoint_ivp import ivp_adjoint_rule, ivp_event_rule, odeint_adjoint_rule
from optimize.rules_hybrid_ivp import hybrid_adjoint_rule
from optimize.rules_stiff_ivp import stiff_ivp_rule, stiff_rule_asked, stiff_rule_words

comptime _FLOAT64_WORDS = "this solution was integrated in float64 and answered to float32 tensors, whose gradients are float32 and would hold fewer digits than were asked for: give y0 (and args) as float64 tensors (Session.tensor(x, dtype='float64'), Session.to(x, 'float64')) for a float64 gradient, or leave dtype to its default to differentiate the solve"
#: lane w1456: what the rule of a FLOAT64 call (`_float64_rule`) does not serve yet, each in its own words
comptime _FLOAT64_GIVEN_WORDS = "a tensor of float64 numbers was given to a solve in float32: say dtype='float64' for a float64 solve and its float64 gradient, or cast the tensor (Session.to(x, 'float32'))"
comptime _FLOAT64_FORM_WORDS = "this solution was integrated in float64, and the derivative of a solve of one large state (linear_solver, jac_sparsity) is computed by integrate.solve_ivp_vjp, whose backward integration is float32: leave dtype to its default to differentiate this form, or leave those arguments out for a float64 gradient"
comptime _STAGES_WORDS = "method 'Radau' is differentiated through each step's own stage equations, whose stages are read off the step's interpolant, and this call kept no step (an integration of no length, or a batch of states): there is no stage to read"
comptime _MULTISTEP_WORDS = "a method that steps by a formula of several steps ('BDF', 'LSODA') changes the formula's order as it goes, so the derivative of their steps has no fixed form to replay and adjoint='discrete' has none for them: leave adjoint at None or ask adjoint='continuous', the adjoint equations integrated backward by the same method; the discrete adjoint is that of 'RK45', 'RK23', 'DOP853' and 'Radau'"

# The formula's numbers, each a float32 word made at compile time from float64 (S = 6^(1/2)), as the solver makes its own
# c and P (pkpd/ode_bodies.mojo _RD_C0, _RD_C1, _RD_P*: the same expressions, the same words). A is not a number of the
# solver, which works in the variables that diagonalise it; identity.w1100.gradient-solve-ivp-radau decides that the two
# are one formula (a wrong word here moves its gradient).
comptime _S6 = 2.449489742783178
comptime _C0 = (4.0 - _S6) / 10.0
comptime _C1 = (4.0 + _S6) / 10.0


# Lane w1463: ONE TABLE OF THE FORMULA'S NUMBERS OVER THE NUMBER'S TYPE N: DType.float32, the statements that stood here
# (`Scalar[DType.float32]` is Float32: the same words), and DType.float64 for the rule of a FLOAT64 solve, each the float64
# nearest the same expression, as the float64 solver makes its own c and P. A float32 rule reads the float32 instance
# alone (`RuleProgram.scale_exact`, `full_exact` read the float64 number in a float64 program only).
def _radau_c[N: DType](s: Int, power: Int) -> Scalar[N]:
    """c_s ** power (power 1, 2 or 3), the node of stage s."""
    if s == 2:
        return Scalar[N](1.0)
    if s == 0:
        if power == 1:
            return Scalar[N](_C0)
        if power == 2:
            return Scalar[N](_C0 * _C0)
        return Scalar[N](_C0 * _C0 * _C0)
    if power == 1:
        return Scalar[N](_C1)
    if power == 2:
        return Scalar[N](_C1 * _C1)
    return Scalar[N](_C1 * _C1 * _C1)


def _radau_a[N: DType](i: Int, l: Int) -> Scalar[N]:
    """a_il of the three-stage Radau IIA formula."""
    if i == 0:
        if l == 0:
            return Scalar[N]((88.0 - 7.0 * _S6) / 360.0)
        if l == 1:
            return Scalar[N]((296.0 - 169.0 * _S6) / 1800.0)
        return Scalar[N]((-2.0 + 3.0 * _S6) / 225.0)
    if i == 1:
        if l == 0:
            return Scalar[N]((296.0 + 169.0 * _S6) / 1800.0)
        if l == 1:
            return Scalar[N]((88.0 + 7.0 * _S6) / 360.0)
        return Scalar[N]((-2.0 - 3.0 * _S6) / 225.0)
    if l == 0:
        return Scalar[N]((16.0 - _S6) / 36.0)
    if l == 1:
        return Scalar[N]((16.0 + _S6) / 36.0)
    return Scalar[N](1.0 / 9.0)


def _radau_p[N: DType](s: Int, q: Int) -> Scalar[N]:
    """P[s][q] of the interpolant: Q's column q is sum_s P[s][q] Z_s (SciPy's radau.py P)."""
    if s == 0:
        if q == 0:
            return Scalar[N]((13.0 + 7.0 * _S6) / 3.0)
        if q == 1:
            return Scalar[N]((-23.0 - 22.0 * _S6) / 3.0)
        return Scalar[N](10.0 / 3.0 + 5.0 * _S6)
    if s == 1:
        if q == 0:
            return Scalar[N]((13.0 - 7.0 * _S6) / 3.0)
        if q == 1:
            return Scalar[N]((-23.0 + 22.0 * _S6) / 3.0)
        return Scalar[N](10.0 / 3.0 - 5.0 * _S6)
    if q == 0:
        return Scalar[N](1.0 / 3.0)
    if q == 1:
        return Scalar[N](-8.0 / 3.0)
    return Scalar[N](10.0 / 3.0)


def _interpolant(wide: Bool) -> _Tableau:
    """The interpolant's weights in the explicit rule's form (optimize/rules_solvers.mojo `_Tableau`,
    `_weights_matrix`, `_terms`): three stages, the powers x, x^2, x^3, weights[q, s] = P[s][q]. `wide` (lane w1463):
    with the same numbers in float64, for the rule of a float64 solve (`_Tableau.weights64`)."""
    var t = _Tableau()
    t.stages = 3
    t.total = 3
    t.basis = 3
    t.rows = 3
    for q in range(3):  # small-loop(the interpolant's three powers)
        for s in range(3):  # small-loop(the three stages)
            t.weights.append(_radau_p[DType.float32](s, q))
            if wide:
                t.weights64.append(_radau_p[DType.float64](s, q))
    return t^


def _increments(mut p: RuleProgram, rows: Int, n: Int) raises -> List[Int]:
    """The stage increments of every step, a row a step, one value a stage: Z_s = q1 c_s + q2 c_s^2 + q3 c_s^3, off the
    steps' rows (module note WHERE THE STAGES COME FROM). One body for the backward and for the condition."""
    var q1 = p.narrow(rows, 1, _ROW_HEAD + n, n)
    var q2 = p.narrow(rows, 1, _ROW_HEAD + 2 * n, n)
    var q3 = p.narrow(rows, 1, _ROW_HEAD + 3 * n, n)
    var increments = List[Int]()
    for s in range(3):  # small-loop(the three stages)
        var linear = p.scale_exact(q1, _radau_c[DType.float32](s, 1), _radau_c[DType.float64](s, 1))
        var square = p.scale_exact(q2, _radau_c[DType.float32](s, 2), _radau_c[DType.float64](s, 2))
        var cubic = p.scale_exact(q3, _radau_c[DType.float32](s, 3), _radau_c[DType.float64](s, 3))
        var lower = p.add(linear, square)
        var whole = p.add(lower, cubic)
        increments.append(whole)
    return increments^


def _stage_question(mut p: RuleProgram, made: String, asks: _Asks, increment: Int, state: Int, t_here: Int, h: Int,
                    theta: Int, n: Int, k: Int, j: Int, s: Int, valued: Bool, mut z: Int, mut slope: Int) raises -> Int:
    """The question at stage s of step j: the program's exact Jacobian at (t_j + c_s h, y_j + Z_s, theta), (n, 1 + n + k)
    by t, by y, by theta; `valued`: its value K_s too, (n,), into `slope`; into `z` the stage's increment, (n,). `state`,
    `t_here`, `h`: the step's start, its time and its length, made once per step by the caller. A float32 program: the
    one question (`_ask_jacobian`) and the outputs that are read, `fun` before `jac`, as the two callers wrote them. A
    FLOAT64 program (lane w1463): the question in float64 (optimize/rules_solvers.mojo `_jacobian_at`:
    sensitivity.evaluate at the point as its one row)."""
    var z_row = p.narrow(increment, 0, j, 1)
    z = p.reshape(z_row, [n])
    var point = p.add(state, z)
    var part = p.scale_exact(h, _radau_c[DType.float32](s, 1), _radau_c[DType.float64](s, 1))
    var tau = p.add(t_here, part)
    var parts: List[Int] = [tau, point]
    if k > 0:
        parts.append(theta)
    var joined = p.join(parts, 0)
    if not p.wide:
        var asked = _ask_jacobian(p, made, joined, -1)
        if valued:
            slope = p.output(asked, asks.fun, [n])
        return p.output(asked, asks.jac, [n, 1 + n + k])
    var jac = -1
    var values = _jacobian_at(p, made, joined, asks, n, jac)
    if valued:
        slope = values
    return jac


def _step_matrix(mut p: RuleProgram, h: Int, turned_y: List[Int], unit: Int) raises -> Int:
    """M^T of one step, (3 n, 3 n): block (i, l) = [i = l] I - h a_li Jy_i^T (module note). One body for the backward's
    solve and for the condition."""
    var block_rows = List[Int]()
    for i in range(3):  # small-loop(the three stages)
        var cells = List[Int]()
        for l in range(3):  # small-loop(the three stages)
            var factor = p.scale_exact(h, _radau_a[DType.float32](l, i), _radau_a[DType.float64](l, i))
            var coupled = p.mul(turned_y[i], factor)
            var cell = -1
            if i == l:
                cell = p.sub(unit, coupled)
            else:
                cell = p.scale(coupled, Float32(-1))
            cells.append(cell)
        var block_row = p.join(cells, 1)
        block_rows.append(block_row)
    return p.join(block_rows, 0)


def _check_steps(mut r: RuleBuild, asks: _Asks, program: String, n: Int, k: Int, steps: Int, rows_at: Int,
                 span_at: Int, args_at: Int) raises:
    """THE CONDITION OF THE THEOREM, met where the node runs (module note): every step's own matrix is formed in the
    FORWARD program and inverted by optimize/rules_solvers.mojo `_inverse_of`, which raises where it is
    singular, exactly or to float32's precision, or not finite; the session lists that as the reason and refuses a
    backward in words before it writes a gradient (autograd/ops_api.mojo `_function_graph_bound`,
    `fn_solver_failed`). Nothing of it is kept: the backward forms each matrix again for its one solve."""
    var made = _made(String(""), program)
    var rows = r.forward.output(r.n, rows_at, [steps, _ROW_HEAD + 4 * n])
    var ends = r.forward.line(span_at)
    var t_first = r.forward.narrow(ends, 0, 0, 1)
    var t_last = r.forward.narrow(ends, 0, 1, 1)
    var span = r.forward.sub(t_last, t_first)
    var toward = r.forward.sign(span)
    var start_column = r.forward.narrow(rows, 1, _ROW_START, 1)
    var row_starts = r.forward.reshape(start_column, [steps])
    var length_column = r.forward.narrow(rows, 1, _ROW_LENGTH, 1)
    var row_lengths = r.forward.reshape(length_column, [steps])
    var elapsed = r.forward.mul(row_starts, toward)
    var step_starts = r.forward.add(t_first, elapsed)
    var step_lengths = r.forward.mul(row_lengths, toward)
    var starts = r.forward.narrow(rows, 1, _ROW_HEAD, n)
    var increments = _increments(r.forward, rows, n)
    var unit = r.forward.pattern(n, RULE_EQ)
    var theta = -1
    if k > 0:
        theta = r.forward.line(args_at)
    for j in range(steps):  # driver-loop: over the solver's steps (program building, once per binding)
        var t_here = r.forward.narrow(step_starts, 0, j, 1)
        var h = r.forward.narrow(step_lengths, 0, j, 1)
        var row = r.forward.narrow(starts, 0, j, 1)
        var state = r.forward.reshape(row, [n])
        var turned_y = List[Int]()
        for s in range(3):  # small-loop(the three stages)
            var z = -1
            var unread = -1
            var jac = _stage_question(r.forward, made, asks, increments[s], state, t_here, h, theta, n, k, j, s, False, z,
                                      unread)
            var jac_y = r.forward.narrow(jac, 1, 1, n)
            var jac_y_turned = r.forward.transpose(jac_y)
            turned_y.append(jac_y_turned)
        var system = _step_matrix(r.forward, h, turned_y, unit)
        if r.forward.wide:
            # lane w1463: a FLOAT64 solve's step: the theorem's condition on the matrix rounded to float32, and the
            # condition of the float64 solve the backward makes from its float32 inverse
            # (optimize/rules_solvers.mojo A LINEAR SOLVE IN FLOAT64)
            _refinable(r.forward, system, 3 * n)
        else:
            _ = _inverse_of(r.forward, system, 3 * n)


def fn_implicit_solver_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
    """A solver's rule written into `r`: integrate.solve_ivp with method 'Radau' here (module note), every other solver
    rule and method optimize/rules_solvers.mojo `fn_solver_rule`, with what it was given. Once per node, output
    and set of shapes."""
    if call.wide:
        # lane w1456: a FLOAT64 call (its answer is a float64 tensor of the session: autograd/rule_door.mojo RULE_T_WIDE, which
        # integrate.solve_ivp's rule alone says here). One Bool test a binding of every other call
        return _float64_rule(rule, call, r, arguments, extent)
    var odeint = rule == FN_RULE_ODEINT
    if not odeint and (rule != FN_RULE_SOLVE_IVP
                       or (arguments.find("\"Radau\"") < 0 and arguments.find("\"BDF\"") < 0
                           and arguments.find("\"LSODA\"") < 0 and arguments.find("\"adjoint\"") < 0
                           and arguments.find("\"events\"") < 0 and arguments.find("\"event_times\"") < 0
                           and arguments.find("\"float64\"") < 0 and not stiff_rule_words(arguments))):
        return fn_solver_rule(rule, call, r, arguments, extent)
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=max(arguments.byte_length(), 1))
    var view = arguments.as_bytes()
    for i in range(len(view)):  # small-loop(the arguments' JSON bytes, once per binding)
        raw.append(view[i])
    var root = json_parse(doc, raw)
    if json_kind(doc, root) != JSON_OBJECT:
        return False if odeint else fn_solver_rule(rule, call, r, arguments, extent)
    if _text_is(doc, root, "dtype", String("float64")):  # (audit S10b: a session's tensors are float32)
        _refuse_always(r, String(_FLOAT64_WORDS))
        return True
    if not odeint and stiff_rule_words(arguments) and stiff_rule_asked(doc, root):  # lane S11: one large state (optimize/rules_stiff_ivp.mojo)
        return stiff_ivp_rule(call, r, doc, root)
    # WHICH ADJOINT (optimize/rules_adjoint_ivp.mojo WHICH METHODS, AND WHEN)
    var radau = _text_is(doc, root, "method", String("Radau"))
    var multistep = _text_is(doc, root, "method", String("BDF")) or _text_is(doc, root, "method", String("LSODA"))
    var continuous = _text_is(doc, root, "adjoint", String("continuous"))
    var discrete = _text_is(doc, root, "adjoint", String("discrete"))
    # lane S5: a state that is reset at events or at given times (an event that resets nothing is the rule's below)
    var hybrid = not odeint and not (_absent(doc, root, "reset") and _absent(doc, root, "event_times"))
    var evented = hybrid or (not odeint and not _absent(doc, root, "events"))
    if not odeint and not continuous and not radau and not multistep and not evented:
        if not discrete and not _absent(doc, root, "adjoint"):
            return False  # (a word that names no adjoint; the function's own admission has refused it)
        return fn_solver_rule(rule, call, r, arguments, extent)  # (an explicit method's discrete adjoint)
    for i in range(len(call.in_shapes)):  # small-loop(the node's inputs)
        if call.in_ids[i]:
            return False
    var asks = _asks()
    if asks.fun < 0 or asks.jac < 0:
        return False
    r.forward.tail = r.backward.tail.copy()
    if odeint:
        return odeint_adjoint_rule(call, r, doc, root)
    if evented:  # audit w1100b: beside events every method has the continuous adjoint, and no other
        if discrete:
            return False
        if hybrid:
            return hybrid_adjoint_rule(call, r, doc, root, asks, extent)
        if call.output == _output_named(verify_c_function_find(call.name), String("y")):
            return ivp_adjoint_rule(call, r, doc, root, asks)
        return ivp_event_rule(call, r, doc, root, asks)
    if continuous or (multistep and not discrete):
        if call.out_shape.ndim == 3:
            # STATES AS THE ROWS OF y0 (lane w1301c; optimize/rules_solvers.mojo A BATCH OF PROBLEMS): y0 of shape
            # (states, n) with t_eval, the form the function's body of many problems takes and the one call a mapped
            # program holds; y is (states, n, times). The continuous adjoint of one state, once a state, on that
            # state's rows; args, t_span and t_eval are shared and get the sum of the states' gradients of them
            var y0_at = call.array("y0")
            if (y0_at < 0 or call.in_shapes[y0_at].ndim != 2
                    or call.in_shapes[y0_at].d[0] != call.out_shape.d[0]):
                return False
            var carried = List[Bool](length=len(call.in_shapes), fill=False)
            carried[y0_at] = True
            var own = solver_problem_call(call, carried)
            var one = RuleBuild(own, r.needs)
            one.forward.tail = one.backward.tail.copy()
            if not ivp_adjoint_rule(own, one, doc, root, asks):
                return False
            return solver_problems(call, r, carried, one)
        return ivp_adjoint_rule(call, r, doc, root, asks)
    if multistep:
        _refuse_always(r, String(_MULTISTEP_WORDS))
        return True
    return _radau(call, r, doc, root, asks, extent)


def _float64_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
    """Lane w1456 (2027-01-03; ~/mojolearn-evidence/w1456/design.md; optimize/rules_adjoint_ivp.mojo IN FLOAT64):
    integrate.solve_ivp's rule for a FLOAT64 call: one whose answer `y` is a float64 tensor of the session (the solve said
    dtype='float64' and was given float64 tensors). `r`'s backward and guard are then written in float64 by the kit:
      adjoint='continuous'            the CONTINUOUS ADJOINT (`ivp_adjoint_rule`, its own text), whose backward integration
                                      is the solve's own method in float64: every method S10c serves, explicit and implicit
      adjoint=None (the default)      'BDF' and 'LSODA': the continuous adjoint, whose adjoint it is; 'RK45', 'RK23' and
      or 'discrete'                   'DOP853' (lane w1457): THE DISCRETE ADJOINT, optimize/rules_solvers.mojo `_solve_ivp`
                                      by its own text, with the tableau's float64 numbers and the program asked in float64;
                                      'Radau' (lane w1463): ITS DISCRETE ADJOINT, `_radau` by its own text (module note
                                      IN FLOAT64)
      reset, event_times (lane w1478) THE ADJOINT ACROSS EACH EVENT, optimize/rules_hybrid_ivp.mojo by its own text (its module
                                      note IN FLOAT64), over the float64 rows the call kept; events alone: lane w1457
    REFUSED IN WORDS, each until its served form is whole (a refusal is the guard's, so a solve used as a constant refuses
    nothing): the form of one large state (its backward function is float32's);
    a float64 tensor given to a solve that did not say dtype='float64'. States as the rows of y0 (lane w1478): the
    continuous adjoint once a state, as in float32. False: no rule for these
    arguments (whole numbers among the tensors, an output that is not `y`). Once per node, output and set of shapes."""
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=max(arguments.byte_length(), 1))
    var view = arguments.as_bytes()
    for i in range(len(view)):  # small-loop(the arguments' JSON bytes, once per binding)
        raw.append(view[i])
    var root = json_parse(doc, raw)
    if json_kind(doc, root) != JSON_OBJECT:
        return False
    for i in range(len(call.in_shapes)):  # small-loop(the node's inputs)
        if call.in_ids[i]:
            return False
    if not _text_is(doc, root, "dtype", String("float64")):
        _refuse_always(r, String(_FLOAT64_GIVEN_WORDS))
        return True
    if stiff_rule_words(arguments) and stiff_rule_asked(doc, root):
        _refuse_always(r, String(_FLOAT64_FORM_WORDS))
        return True
    if not (_absent(doc, root, "reset") and _absent(doc, root, "event_times")):
        # lane w1478: RESETS AND SCHEDULED TIMES OF A FLOAT64 SOLVE (optimize/rules_hybrid_ivp.mojo IN FLOAT64), as in float32
        # (`fn_implicit_solver_rule`: the adjoint that crosses each event, of every method, and no discrete one; a batch of
        # states is that rule's own): by its own text in float64. The call kept its events' rows in float64
        # (optimize/ivp_fn_entry.mojo `own.resets.logged`), and the programs are asked in float64
        if _text_is(doc, root, "adjoint", String("discrete")):
            return False
        var hybrid_asks = _asks()
        if hybrid_asks.fun < 0 or hybrid_asks.jac < 0:
            return False
        _asks_float64(hybrid_asks)
        r.forward.tail = r.backward.tail.copy()
        return hybrid_adjoint_rule(call, r, doc, root, hybrid_asks, extent)
    if not _absent(doc, root, "events"):
        # lane w1457 (lane w1456's task F2): EVENTS OF A FLOAT64 SOLVE, as in float32 (`fn_implicit_solver_rule`: beside
        # events every method has the continuous adjoint, and no other): `y` by `ivp_adjoint_rule`, an event's times and
        # states by `ivp_event_rule`, each by its own text in float64; the events' program is asked in float64
        if _text_is(doc, root, "adjoint", String("discrete")):
            return False
        var event_asks = _asks()
        if event_asks.fun < 0 or event_asks.jac < 0:
            return False
        _asks_float64(event_asks)
        r.forward.tail = r.backward.tail.copy()
        if call.output == _output_named(verify_c_function_find(call.name), String("y")):
            return ivp_adjoint_rule(call, r, doc, root, event_asks)
        return ivp_event_rule(call, r, doc, root, event_asks)
    var multistep = _text_is(doc, root, "method", String("BDF")) or _text_is(doc, root, "method", String("LSODA"))
    var continuous = _text_is(doc, root, "adjoint", String("continuous"))
    if not continuous and not multistep:
        # adjoint=None or 'discrete' with a one-step method: its discrete adjoint (a name runs what it names)
        if not _text_is(doc, root, "adjoint", String("discrete")) and not _absent(doc, root, "adjoint"):
            return False  # (a word that names no adjoint; the function's own admission has refused it)
        if _text_is(doc, root, "method", String("Radau")):
            # lane w1463: RADAU'S DISCRETE ADJOINT IN FLOAT64 (module note IN FLOAT64), `_radau` by its own text: the
            # stages' questions asked in float64, the formula's float64 numbers, each step's solve refined in float64
            var stage_asks = _asks()
            if stage_asks.fun < 0 or stage_asks.jac < 0:
                return False
            _asks_float64(stage_asks)  # (one lookup, once per binding of a float64 solve's rule)
            r.forward.tail = r.backward.tail.copy()
            return _radau(call, r, doc, root, stage_asks, extent)
        # lane w1457: 'RK45', 'RK23', 'DOP853' (a method that is none of them has no tableau there and answers False)
        return fn_solver_rule(rule, call, r, arguments, extent)
    if not continuous and not _absent(doc, root, "adjoint"):
        # ('BDF' or 'LSODA' with adjoint='discrete': as in float32, a formula of several steps has none)
        _refuse_always(r, String(_MULTISTEP_WORDS))
        return True
    var asks = _asks()
    if asks.fun < 0 or asks.jac < 0:
        return False
    if call.output != _output_named(verify_c_function_find(call.name), String("y")):
        return False
    r.forward.tail = r.backward.tail.copy()
    if call.out_shape.ndim == 3:
        # lane w1478: STATES AS THE ROWS OF y0 OF A FLOAT64 SOLVE, as in float32 (`fn_implicit_solver_rule`, lane w1301c;
        # optimize/rules_solvers.mojo A BATCH OF PROBLEMS): the continuous adjoint of one state, written in float64, once a
        # state on that state's rows; `solver_problems` carries each copied value's width (`_inlined`)
        var y0_at = call.array("y0")
        if (y0_at < 0 or call.in_shapes[y0_at].ndim != 2
                or call.in_shapes[y0_at].d[0] != call.out_shape.d[0]):
            return False
        var carried = List[Bool](length=len(call.in_shapes), fill=False)
        carried[y0_at] = True
        var own = solver_problem_call(call, carried)
        var one = RuleBuild(own, r.needs)
        one.forward.tail = one.backward.tail.copy()
        if not ivp_adjoint_rule(own, one, doc, root, asks):
            return False
        return solver_problems(call, r, carried, one)
    return ivp_adjoint_rule(call, r, doc, root, asks)


def _radau(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, asks: _Asks, extent: Int) raises -> Bool:
    """integrate.solve_ivp's `y` by 'Radau': what the backward replays is kept (the steps' interpolants), then
    `_replay`."""
    var solver = verify_c_function_find(call.name)
    if call.out_shape.ndim != 2 or _output_named(solver, String("y")) != call.output:
        return False
    var program = _program_of(doc, root, "fun")
    var allowed: List[String] = [String("t_span"), String("y0"), String("args"), String("t_eval"), String("jac_sparsity")]
    if program.byte_length() == 0 or not _named_only(call, allowed) or not _absent(doc, root, "events"):
        return False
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
    if not (r.wants(y0_at) or r.wants(args_at) or r.wants(span_at) or r.wants(eval_at)):
        return True
    var dense = eval_at >= 0
    # the steps' rows: the call's own `interpolants` under dense_output=True, else the output it kept for this node
    # (module note WHERE THE STAGES COME FROM)
    var rows_at = FN_KEPT_NUMBER
    if _truth(doc, root, "dense_output"):
        rows_at = _output_named(solver, String("interpolants"))
    if extent <= 0 or rows_at < 0:
        _refuse_always(r, String(_STAGES_WORDS))
        return True
    var steps = extent
    if not dense and steps != points - 1:
        return False
    if too_many_steps(r, steps):
        return True
    if dense:
        # the guard: an integration of no length (the explicit rule's)
        var ends = r.guard.line(span_at)
        var first = r.guard.narrow(ends, 0, 0, 1)
        var last = r.guard.narrow(ends, 0, 1, 1)
        var same = r.guard.compare(RULE_EQ, first, last)
        r.refuse_if(same, String(_POINT_WORDS))
    var k = call.in_shapes[args_at].count() if args_at >= 0 else 0
    _check_steps(r, asks, program, n, k, steps, rows_at, span_at, args_at)
    var rows = r.keep_output(rows_at, [steps, _ROW_HEAD + 4 * n])
    var requested = -1
    if dense:
        requested = r.keep_input(eval_at)
    var span_kept = r.keep_input(span_at)
    var args_kept = -1
    if args_at >= 0:
        args_kept = r.keep_input(args_at)
    var g = r.gradient()
    return _replay(call, r, asks, program, n, k, steps, points, rows, requested, span_kept, args_kept, g, y0_at,
                   args_at, span_at, eval_at)


def _replay(call: RuleCall, mut r: RuleBuild, asks: _Asks, program: String, n: Int, k: Int, steps: Int, points: Int,
            rows: Int, requested: Int, span_kept: Int, args_kept: Int, g: Int, y0_at: Int, args_at: Int, span_at: Int,
            eval_at: Int) raises -> Bool:
    """The backward program over the `steps` steps, the last first (module note). `rows`: the `interpolants`, a row a
    step. `requested` < 0: `g` (n, steps + 1) is the gradient of the states at the steps' ends; else `requested` holds
    t_eval's `points` times and `g` (n, points) the gradient of the states there. What is the same for every step is
    formed once, before the loop over the steps."""
    var dense = requested >= 0
    var of_args = r.wants(args_at)
    var of_span = r.wants(span_at)
    var of_eval = dense and r.wants(eval_at)
    var sloped = dense and (of_eval or of_span)
    var made = _made(String(""), program)
    var theta = -1
    if k > 0:
        theta = r.backward.line(args_kept)
    var ends = r.backward.line(span_kept)
    var t_first = r.backward.narrow(ends, 0, 0, 1)
    var t_last = r.backward.narrow(ends, 0, 1, 1)
    var span = r.backward.sub(t_last, t_first)
    var toward = r.backward.sign(span)   # the direction, +1 or -1: the rows hold the solver's own time, since t0
    var start_column = r.backward.narrow(rows, 1, _ROW_START, 1)
    var row_starts = r.backward.reshape(start_column, [steps])
    var length_column = r.backward.narrow(rows, 1, _ROW_LENGTH, 1)
    var row_lengths = r.backward.reshape(length_column, [steps])
    var elapsed = r.backward.mul(row_starts, toward)
    var step_starts = r.backward.add(t_first, elapsed)
    var step_lengths = r.backward.mul(row_lengths, toward)
    var starts = r.backward.narrow(rows, 1, _ROW_HEAD, n)   # y_j, a row a step
    var increments = _increments(r.backward, rows, n)
    var unit = r.backward.pattern(n, RULE_EQ)
    var seeds = -1      # t_eval None: the gradient of a step's end state a row
    var lam = 0
    var own = -1        # t_eval: 1.0 where a requested time (a row) lies in a step (a column); -1: there is one step
    var x = -1          # where each requested time lies in its own step, 0 .. 1, (points,)
    var weights = -1    # the interpolant's weight of each stage there, (points, 3)
    var steep_t = -1    # and those weights' derivatives in x, (3, points)
    if dense:
        lam = r.backward.full([n], Float32(0))
        var eval_flat = r.backward.line(requested)
        var asked_after = r.backward.sub(eval_flat, t_first)
        var at_times = r.backward.mul(asked_after, toward)   # in the solver's own time
        var from_own = row_starts
        var length_own = row_lengths
        if steps > 1:
            # a time belongs to the one step with start < time <= end, the first step's start and the last one's end left
            # open (the explicit rule's choice, optimize/rules_solvers.mojo `_replay`)
            var end_column = r.backward.narrow(rows, 1, _ROW_END, 1)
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
        var table = _interpolant(r.backward.wide)
        var matrix = _weights_matrix(r.backward, table)
        var slopes = -1
        var terms = _terms(r.backward, table, x, points, sloped, slopes)
        weights = r.backward.matmul(terms, matrix)
        if sloped:
            var steep = r.backward.matmul(slopes, matrix)
            steep_t = r.backward.transpose(steep)
    else:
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
        var by_stage = -1   # t_eval: the seeds of the stage increments, a column a stage, (n, 3)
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
        var values = List[Int]()      # K_l, (n, 1)
        var turned_y = List[Int]()    # Jy_l^T, (n, n)
        var in_theta = List[Int]()    # Jth_l, (n, k)
        var in_time = List[Int]()     # Jt_l, (n, 1)
        var moved = List[Int]()       # Z_l, (n, 1)
        for s in range(3):  # small-loop(the three stages)
            var z = -1
            var slope = -1   # K_l
            var jac = _stage_question(r.backward, made, asks, increments[s], state, t_here, h, theta, n, k, j, s, True, z,
                                      slope)   # by t, by y, by theta
            var jac_y = r.backward.narrow(jac, 1, 1, n)
            var jac_y_turned = r.backward.transpose(jac_y)
            turned_y.append(jac_y_turned)
            if of_args:
                var jac_theta = r.backward.narrow(jac, 1, 1 + n, k)
                in_theta.append(jac_theta)
            if of_span:
                var jac_t = r.backward.narrow(jac, 1, 0, 1)
                in_time.append(jac_t)
            if need_length:
                var value = r.backward.reshape(slope, [n, 1])
                values.append(value)
            if sloped:
                var z_column = r.backward.reshape(z, [n, 1])
                moved.append(z_column)
        var system = _step_matrix(r.backward, h, turned_y, unit)
        # the seeds of the stage increments, (3 n, 1): lam_{j+1} on Z_3, and what the requested times give each stage
        var seed_parts = List[Int]()
        for s in range(3):  # small-loop(the three stages)
            var seed = -1
            if s == 2:
                seed = lam_column
            if dense:
                var given = r.backward.narrow(by_stage, 1, s, 1)
                seed = given if seed < 0 else r.backward.add(seed, given)
            if seed < 0:
                seed = r.backward.full([n, 1], Float32(0))
            seed_parts.append(seed)
        var seeds_column = r.backward.join(seed_parts, 0)
        # ONE linear solve with the transpose of the step's own matrix (a float32 program: linalg.solve, as it stood here;
        # a float64 one, lane w1463: optimize/rules_solvers.mojo `_solved`)
        var w = _solved(r.backward, system, seeds_column, 3 * n)
        var w_parts = List[Int]()
        for s in range(3):  # small-loop(the three stages)
            var w_part = r.backward.narrow(w, 0, s * n, n)
            w_parts.append(w_part)
        var gathered = -1   # sum_l Jy_l^T s_l, (n, 1)
        for l in range(3):  # small-loop(the three stages)
            var mixed = -1  # sum_i a_il w_i, (n, 1)
            for i in range(3):  # small-loop(the three stages)
                var share = r.backward.scale_exact(w_parts[i], _radau_a[DType.float32](i, l), _radau_a[DType.float64](i, l))
                mixed = share if mixed < 0 else r.backward.add(mixed, share)
            var pushed = r.backward.mul(mixed, h)   # s_l
            var to_state = r.backward.matmul(turned_y[l], pushed)
            gathered = to_state if gathered < 0 else r.backward.add(gathered, to_state)
            if of_args:
                var theta_t = r.backward.transpose(in_theta[l])
                var to_theta = r.backward.matmul(theta_t, pushed)
                theta_bar = to_theta if theta_bar < 0 else r.backward.add(theta_bar, to_theta)
            if of_span:
                var time_t = r.backward.transpose(in_time[l])
                var to_start = r.backward.matmul(time_t, pushed)
                start_bar = to_start if start_bar < 0 else r.backward.add(start_bar, to_start)
                if need_length:
                    # the last step's length: K_l^T (s_l / h) + c_l Jt_l^T s_l
                    var value_t = r.backward.transpose(values[l])
                    var by_value = r.backward.matmul(value_t, mixed)
                    var by_time = r.backward.scale_exact(to_start, _radau_c[DType.float32](l, 1), _radau_c[DType.float64](l, 1))
                    var to_length = r.backward.add(by_value, by_time)
                    length_bar = to_length if length_bar < 0 else r.backward.add(length_bar, to_length)
        if sloped:
            # the state at a time t_e of this step moves by sum_s W_s'(x) Z_s dx, x = (t_e - t_j) / h: `per_time` is the
            # gradient of t_e; the step's start gives its opposite, and the last step's length -x of it
            var stages = r.backward.join(moved, 1)
            var speeds = r.backward.matmul(stages, steep_t)
            var weighed = r.backward.mul(inside, speeds)
            var each = r.backward.sum(weighed, [0])
            var flat = r.backward.reshape(each, [points])
            var per_time = r.backward.div(flat, h)
            if of_eval:
                eval_bar = per_time if eval_bar < 0 else r.backward.add(eval_bar, per_time)
            if of_span:
                var shifted = r.backward.sum(per_time, [0])
                var by_move = r.backward.reshape(shifted, [1, 1])
                start_bar = r.backward.sub(start_bar, by_move)
            if need_length:
                var placed = r.backward.mul(per_time, x)
                var stretched = r.backward.sum(placed, [0])
                var by_stretch = r.backward.reshape(stretched, [1, 1])
                length_bar = r.backward.sub(length_bar, by_stretch)
        # lam_j
        var gathered_flat = r.backward.reshape(gathered, [n])
        var carried = r.backward.add(lam, gathered_flat)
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
        # t0 moves every step's start and shortens the last step; tf lengthens the last step
        var by_first = r.backward.sub(start_bar, length_bar)
        var by_ends = r.backward.join([by_first, length_bar], 0)
        var span_bar = r.backward.reshape(by_ends, call.in_shapes[span_at].dims())
        r.give(span_at, span_bar)
    if of_eval and eval_bar >= 0:
        var times_bar = r.backward.reshape(eval_bar, call.in_shapes[eval_at].dims())
        r.give(eval_at, times_bar)
    return True
