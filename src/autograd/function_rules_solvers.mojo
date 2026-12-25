# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE SOLVERS AS FUNCTION NODES (lane w883, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d), task T5): optimize.root, optimize.minimize, optimize.least_squares, optimize.curve_fit and
integrate.solve_ivp. Each is one line of the tables of autograd/function_rules.mojo (`fn_rule_find`,
`fn_rule_programs`) and is carried by the same mechanism as every rule there: a custom operation whose forward and
backward are PROGRAMS of session operations. What is new here is that a rule's program holds FUNCTION NODES itself: the
library's own least_squares, minimize and linalg.inv, called at the solution. Nothing is differentiated a second time:
every Jacobian and Hessian below is the one the solvers themselves use (the saved program differentiated exactly by
usermodel/eval.mojo), asked for through the public function that answers it, and every linear system is linalg.inv's
LU. So the bits are those of single calls of those functions on every vendor and the host column.

THE THREE QUESTIONS A RULE ASKS OF THE LIBRARY (each a function node; the model is the node's own saved program, named
by its path, made a UserObjective once per session by the node's {"@make": ...}):
  the values and the Jacobian of a program at a point   optimize.least_squares(fun, x0=point, max_nfev=1): scipy's
        least_squares evaluates fun and its Jacobian at x0 before its first step and stops there when max_nfev is 1
        (optimize/lsq_body.mojo: the loop breaks on `nfev >= max_nfev` before a step is tried), so `fun` is the
        program's value at the point and `jac` its exact Jacobian there, with respect to every input x0 holds
  the Hessian of a one-valued program at a point        optimize.minimize(fun, x0=point, method='trust-exact',
        tol=1e30): the gradient's norm is below the tolerance at once, no step is tried, and `hess` is the program's
        exact Hessian at x0 (optimize/trust_body.mojo `opt_trust_region`: the loop is not entered, the Hessian is formed
        after it)
  the inverse of a small matrix                         linalg.inv
A program's inputs are the variables x0 holds, in order; the numbers of args fill its LAST inputs. Two derived forms of
a saved program serve where its inputs are in another order or its output is a vector (usermodel/lower.mojo
`um_record_file`, a prefix of the path; made from the record's words, never a second file):
  "mojolearn+rot:<path>"   the FIRST input moved behind the others (curve_fit's model f(xdata, *params): its
                           parameters become the variables and xdata the args)
  "mojolearn+dot:<path>"   one more input u of the output's shape, and the output sum(u * output): one value, whose
                           Hessian is sum_i u_i Hessian(output_i)

THE RULES. x is the solution the node answered, theta the tensor an argument lends (below), g the incoming gradient
of x. Every rule is the implicit function theorem: where F(x, theta) = 0 holds at the solution and A = dF/dx is not
singular, dx = -A^-1 (dF/dtheta) dtheta, so the gradient of theta is -(A^-1 B)^T g with B = dF/dtheta. The forward
program forms M = A^-1 B once (the node's cost in a recording session: the questions above and one LU); the backward
program is two products.

  optimize.root(fun, x0, args={"@value": i})          F = fun(x, theta). One Jacobian of fun at (x, theta), with
        theta among the variables: its first n columns are A, the rest B.
  optimize.minimize(fun, x0, args_0={"@input": i})    F = the gradient of fun in x. One Hessian of fun at (x, theta)
        with theta among the variables: its block (x, x) is A, its block (x, theta) is B.
  optimize.least_squares(fun, x0, args={"@value": i}) F = J_x^T r, r = fun(x, theta) the residuals, J their Jacobian in
        (x, theta). d(J_x^T r) = J_x^T J dz + sum_i r_i d(grad_x r_i), so the matrix of the system is J^T J + K with
        K = sum_i r_i Hessian(r_i) = the Hessian of the "dot" form with u = r: block (x, x) is A, block (x, theta) B.
        The Gauss-Newton matrix J^T J alone is NOT the derivative of a fit with residuals left: K is never dropped.
  optimize.curve_fit(f, xdata, ydata, p0, sigma)      the parameters p minimize sum_i ((f_i(xdata, p) - y_i) / s_i)^2,
        so F = J^T W r with r = f - y, W = diag(1 / s^2), J = df/dp (the "rot" form's Jacobian, xdata its args).
        A = H = J^T W J + sum_i (W r)_i Hessian_p(f_i) (the "rot+dot" form's Hessian with u = W r). dF/dy = -J^T W, so
        the gradient of ydata is W J H^-1 g; dF/ds_i = -2 J_i^T r_i / s_i^3, so the gradient of sigma is
        2 (r / s) * (W J H^-1 g), summed when sigma is one number. S = H^-1 J^T W is kept; W J H^-1 g = S^T g (H is
        symmetric). p0 does not move a converged fit: its gradient is 0.
  x0 (and root's diag, minimize's starting matrices): a converged solution does not depend on where the solve began;
        their gradients are 0. Without a lent theta the rule is these zeros alone and asks the library nothing.

  integrate.solve_ivp(fun, t_span, y0, args)          THE SENSITIVITY OF THE SOLVER'S OWN STEPS. The node answered the
        times t_0 .. t_{m-1} it stepped to and the states y_j there (t_eval None). One step of RK45 (Dormand and
        Prince; scipy/integrate/_ivp/rk.py) is y_{j+1} = y_j + h sum_i b_i K_i with K_i = fun(t_j + c_i h, Y_i, theta),
        Y_i = y_j + h sum_{l<i} a_il K_l, h = t_{j+1} - t_j. Differentiating the step with h held (the step sequence
        is the solver's, replayed, never chosen again):
            dK_i/dy_j = Jy_i (I + h sum_{l<i} a_il dK_l/dy_j),  dK_i/dtheta = Jy_i h sum_{l<i} a_il dK_l/dtheta + Jt_i
        with Jy_i, Jt_i the Jacobian of fun at stage i (one question of the first kind a stage). The step's maps are
        dy_{j+1}/dy_j = I + D_j, D_j = h sum_i b_i dK_i/dy_j, and dy_{j+1}/dtheta = E_j = h sum_i b_i dK_i/dtheta.
        The gradients are accumulated backward over the steps: lam_{m-1} = g_{m-1}; for j = m-2 .. 0:
            gradient of theta += E_j^T lam_{j+1},  lam_j = g_j + lam_{j+1} + D_j^T lam_{j+1};  gradient of y0 = lam_0.
        WHY THIS FORM (cost, and the same bits on every vendor). The continuous adjoint needs the state between the
        steps (an interpolant, or a second integration backward in time whose steps a tolerance would choose again),
        and the library answers whole Jacobians, not vector products, so an adjoint saves no Jacobian. The sensitivity
        of the discrete step uses exactly the Jacobians of the stages the solver visited, on the fixed step sequence:
        a fixed list of session operations, no step control, so the same words on every device, and it is the exact
        derivative of the numbers the node answered up to rounding. Its work, 6 Jacobians a step, is done in the
        BACKWARD program: a forward that is never differentiated pays two copies.
        Served: method 'RK45', t_eval None, no events, one initial state. Every other method has no rule here (the
        implicit methods' steps hold an iteration to convergence).

THE CONDITIONS, AND WHERE THEY ARE REFUSED. The theorem holds at a CONVERGED solution with a NONSINGULAR A:
  - `fn_solver_unmet` reads the call's own `success` when the node runs in a recording session: a solve that did
    not converge has no rule for this call;
  - the forward program inverts A, so a singular A (linalg.inv's LinAlgError) is met there, before any backward;
  - a gradient asked through an argument the rule does not differentiate (curve_fit's xdata, solve_ivp's t_span).
In each case the output is listed with the reason (autograd/function_node.mojo `FnRefusal.why`) and a backward whose
loss depends on it is refused in those words BEFORE it writes a gradient (autograd/ops_api.mojo `_function_refuse`);
a result used as a constant refuses nothing. Arguments with no rule at all (bounds or constraints, a loss that is not
'linear', a batch of starts, a covariance matrix as sigma, nan_policy='omit', another solve_ivp method, t_eval or
events) answer False: the function node's standard refusal names the function.

CARE. `fn_solver_rule_find`: a few string compares once per function node per session. `fn_solver_rule_programs`: once
per node, output and set of shapes (the session keeps the bound operation); solve_ivp's backward program is unrolled
over the m - 1 steps of the output's shape, so a solve that takes another number of steps binds another program.
`fn_solver_unmet`: once per solver node that carries a gradient, a few name compares and one byte read. Nothing here
runs per element, and a session without a solver node never enters this module. State: none.

UNSAFE MEMORY OPERATIONS: none (programs are lists of words; the one byte read is through the RESULT store's own
accessor)."""
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_NUMBER, JSON_STRING, JSON_OBJECT, json_parse, json_kind, json_count, json_member,
    json_number_int, json_string, json_escape_into,
)
from core.result_store import result_at
from core.verify_c import verify_c_function_find, verify_c_function_describe, verify_c_function_output
from autograd.program import OpsProgram, PROGRAM_IN_FLOAT
from autograd.rankn import ShapeN, RN_MAX_RANK
from autograd.function_node import OPS_FUNCTION, OPS_FUNCTION_OUTPUT, FnRecord, fn_node_words

#: the rules of this module, every one at or above FN_RULE_SOLVERS (autograd/function_rules.mojo's are below it)
comptime FN_RULE_SOLVERS = 100
comptime FN_RULE_ROOT = 100
comptime FN_RULE_MINIMIZE = 101
comptime FN_RULE_LEAST_SQUARES = 102
comptime FN_RULE_CURVE_FIT = 103
comptime FN_RULE_SOLVE_IVP = 104
comptime _NO_RULE = -1

# the session operation codes the rules' programs hold (autograd/ops_api.mojo OPS_*; not imported: ops_api imports
# the rule tables)
comptime _OPS_MATMUL = 1
comptime _OPS_ADD = 2
comptime _OPS_SUB = 3
comptime _OPS_MUL = 4
comptime _OPS_DIV = 5
comptime _OPS_SCALE = 12
comptime _OPS_TRANSPOSE = 13
comptime _OPS_FULL = 30
comptime _OPS_COPY = 31
comptime _OPS_RESHAPE_N = 33
comptime _OPS_SUM_N = 35
comptime _OPS_CONCAT = 39
comptime _OPS_NARROW = 40

#: the stages of one RK45 step that its new state reads (the seventh, f at the new point, is the next step's first)
comptime _RK45_STAGES = 6

comptime _INVERSE_ARGUMENTS = "{\"a\": {\"@input\": 0}}"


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


# ---------------------------------------------------------------- the programs' words


def _emit(mut p: OpsProgram, code: Int, args: List[Int], ints: List[Int], fs: List[Float32]) -> Int:
    """One more node of `p` (every input of `p` is declared before its first node); its value ref."""
    p.code.append(code)
    for k in range(len(args)):  # small-loop(a node's input refs)
        p.args.append(args[k])
    for k in range(len(ints)):  # small-loop(a node's integer arguments: description words, no data)
        p.ints.append(ints[k])
    for k in range(len(fs)):  # small-loop(a node's float arguments)
        p.fs.append(fs[k])
    p.end_node()
    return p.n_in + p.n_nodes() - 1


def _e1(mut p: OpsProgram, code: Int, a: Int) -> Int:
    var args: List[Int] = [a]
    return _emit(p, code, args, List[Int](), List[Float32]())


def _e2(mut p: OpsProgram, code: Int, a: Int, b: Int) -> Int:
    var args: List[Int] = [a, b]
    return _emit(p, code, args, List[Int](), List[Float32]())


def _reshape(mut p: OpsProgram, a: Int, dims: List[Int]) -> Int:
    var ints: List[Int] = [0]
    for k in range(len(dims)):  # small-loop(a shape's axes: at most 8)
        ints.append(dims[k])
    var args: List[Int] = [a]
    return _emit(p, _OPS_RESHAPE_N, args, ints, List[Float32]())


def _vector(mut p: OpsProgram, a: Int, n: Int) -> Int:
    var dims: List[Int] = [n]
    return _reshape(p, a, dims)


def _column(mut p: OpsProgram, a: Int, n: Int) -> Int:
    var dims: List[Int] = [n, 1]
    return _reshape(p, a, dims)


def _times(mut p: OpsProgram, a: Int, factor: Float32) -> Int:
    var args: List[Int] = [a]
    var fs = List[Float32]()
    fs.append(factor)
    return _emit(p, _OPS_SCALE, args, List[Int](), fs)


def _narrow(mut p: OpsProgram, a: Int, axis: Int, piece: Int, sizes: List[Int]) -> Int:
    """Piece `piece` of `a` split along `axis` into pieces of `sizes`."""
    var ints: List[Int] = [axis, piece, 0]
    for k in range(len(sizes)):  # small-loop(the pieces: two or three)
        ints.append(sizes[k])
    var args: List[Int] = [a]
    return _emit(p, _OPS_NARROW, args, ints, List[Float32]())


def _section(mut p: OpsProgram, a: Int, axis: Int, piece: Int, sections: Int) -> Int:
    """Piece `piece` of `a` split along `axis` into `sections` equal pieces."""
    var ints: List[Int] = [axis, piece, 1, sections]
    var args: List[Int] = [a]
    return _emit(p, _OPS_NARROW, args, ints, List[Float32]())


def _join(mut p: OpsProgram, parts: List[Int]) -> Int:
    """The vectors `parts` one behind another."""
    var ints: List[Int] = [0]
    return _emit(p, _OPS_CONCAT, parts, ints, List[Float32]())


def _zeros(mut p: OpsProgram, shape: ShapeN) -> Int:
    """A tensor of zeros of `shape` (rank 1 or more): the gradient of an input a solution does not depend on."""
    var fs = List[Float32]()
    fs.append(Float32(0.0))
    return _emit(p, _OPS_FULL, List[Int](), shape.dims(), fs)


def _call(mut p: OpsProgram, name: String, arguments: String, args: List[Int]) -> Int:
    """A function node of `p`: the public function `name` with the JSON arguments `arguments` on the values `args`;
    the ref of the function's first array or number."""
    return _emit(p, OPS_FUNCTION, args, fn_node_words(name, arguments), List[Float32]())


def _answer(mut p: OpsProgram, node: Int, k: Int) -> Int:
    """Visible output `k` of the call that made `node` (no second run)."""
    var ints: List[Int] = [k]
    var args: List[Int] = [node]
    return _emit(p, OPS_FUNCTION_OUTPUT, args, ints, List[Float32]())


def _in(mut p: OpsProgram, shape: ShapeN):
    p.n_in += 1
    p.in_shapes.append(shape)
    p.in_kinds.append(PROGRAM_IN_FLOAT)


def _out(mut p: OpsProgram, at: Int, shape: ShapeN):
    p.outs.append(at)
    p.out_shapes.append(shape)


def _out_of_output(mut p: OpsProgram, g: Int, shape: ShapeN):
    """The last gradient a backward program answers: that of the function's own output, which is the forward
    program's last input (the custom operation passes it through) and takes none: the incoming gradient `g` times 0,
    as the rules of autograd/function_rules.mojo answer it."""
    var none = _times(p, g, Float32(0.0))
    _out(p, none, shape)


def _shape1(n: Int) -> ShapeN:
    var d = Array[Int, RN_MAX_RANK](fill=1)
    d[0] = n
    return ShapeN(1, d^)


# ---------------------------------------------------------------- the node's arguments


def _quoted(text: String) raises -> String:
    """`text` as one JSON string literal."""
    var bytes = List[UInt8]()
    json_escape_into(bytes, text)
    return String(from_utf8=Span(bytes))


def _made(program: String) raises -> String:
    """The JSON of a UserObjective over the saved program `program` (a path, or a derived form of one)."""
    return String("{\"@make\": \"UserObjective\", \"program\": ") + _quoted(program) + "}"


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


def _named(doc: JsonDoc, root: Int, count: Int, mut names: List[String], mut lent: List[Bool]) raises -> Bool:
    """For each of the node's `count` inputs, the argument that names it and whether it is lent as numbers
    ({"@value": i}) and not as an array ({"@input": i}). False: an input two arguments name, or none."""
    names.clear()
    lent.clear()
    for i in range(count):  # small-loop(the node's inputs)
        names.append(String(""))
        lent.append(False)
    for j in range(json_count(doc, root)):  # small-loop(the function's arguments)
        var node = doc.kids[root][j]
        if json_kind(doc, node) != JSON_OBJECT or json_count(doc, node) != 1:
            continue
        var as_array = json_member(doc, node, "@input")
        var as_value = json_member(doc, node, "@value")
        var mark = as_array if as_array >= 0 else as_value
        if mark < 0 or json_kind(doc, mark) != JSON_NUMBER:
            continue
        var which = json_number_int(doc, mark)
        if which < 0 or which >= count or names[which].byte_length() > 0:
            return False
        names[which] = doc.names[root][j].copy()
        lent[which] = as_array < 0
    for i in range(count):  # small-loop(the node's inputs)
        if names[i].byte_length() == 0:
            return False
    return True


def _output_named(function: Int, name: String) raises -> Int:
    """Which visible output of `function` is called `name` (-1 none). Once per binding."""
    var devices = 0
    var count = verify_c_function_describe(function, devices)
    for k in range(count):  # small-loop(the function's visible outputs)
        var kind = 0
        if verify_c_function_output(function, k, kind) == name:
            return k
    return -1


def _jacobian_arguments(program: String, lent_args: Bool) raises -> String:
    """optimize.least_squares at input 0 with max_nfev=1: the program's values (`fun`) and Jacobian (`jac`) there
    (module note). `lent_args`: input 1's numbers are its args."""
    var text = String("{\"fun\": ") + _made(program) + ", \"x0\": {\"@input\": 0}"
    if lent_args:
        text += ", \"args\": {\"@value\": 1}"
    return text + ", \"max_nfev\": 1}"


def _hessian_arguments(program: String, array_args: Bool) raises -> String:
    """optimize.minimize at input 0 by 'trust-exact' with a tolerance no gradient exceeds: the one-valued program's
    Hessian (`hess`) there (module note). `array_args`: input 1 is its args."""
    var text = String("{\"fun\": ") + _made(program) + ", \"x0\": {\"@input\": 0}"
    if array_args:
        text += ", \"args_0\": {\"@input\": 1}"
    return text + ", \"method\": \"trust-exact\", \"tol\": 1e30}"


# ---------------------------------------------------------------- the table


def fn_solver_rule_programs(rule: Int, name: String, arguments: String, output: Int, in_shapes: List[ShapeN],
                            in_ids: List[Bool], out_shape: ShapeN, mut forward: OpsProgram, mut backward: OpsProgram,
                            mut saved: List[Int]) raises -> Bool:
    """The forward's further nodes and outputs, the backward program and the saved outputs of solver rule `rule`
    (autograd/function_rules.mojo `fn_rule_programs`, which has declared the forward's inputs, the node's inputs in
    order then the output, and its first output). False, with `forward` as it was given: no rule for these arguments.
    Once per node, output and set of shapes."""
    var count = len(in_shapes)
    for i in range(count):  # small-loop(the node's inputs)
        if in_ids[i] or in_shapes[i].ndim < 1:
            return False
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=max(arguments.byte_length(), 1))
    var view = arguments.as_bytes()
    for i in range(len(view)):  # small-loop(the arguments' JSON bytes, once per binding)
        raw.append(view[i])
    var root = json_parse(doc, raw)
    if json_kind(doc, root) != JSON_OBJECT:
        return False
    var names = List[String]()
    var lent = List[Bool]()
    if not _named(doc, root, count, names, lent):
        return False
    if rule == FN_RULE_ROOT or rule == FN_RULE_MINIMIZE or rule == FN_RULE_LEAST_SQUARES:
        return _implicit(rule, doc, root, names, lent, output, in_shapes, out_shape, forward, backward, saved)
    if rule == FN_RULE_CURVE_FIT:
        return _curve_fit(doc, root, names, lent, output, in_shapes, out_shape, forward, backward, saved)
    if rule == FN_RULE_SOLVE_IVP:
        return _solve_ivp(name, doc, root, names, lent, output, in_shapes, out_shape, forward, backward, saved)
    return False


def _refused_input(rule: Int, name: String) -> Bool:
    """Whether a tensor given as array argument `name` leaves the solver without a rule: it constrains the solution
    (the theorem above is the unconstrained one) or is not a tensor of numbers."""
    if rule == FN_RULE_LEAST_SQUARES:
        return name == "bounds_lower" or name == "bounds_upper"
    if rule == FN_RULE_MINIMIZE:
        return (name == "bounds" or name == "constraints" or name == "args_1" or name == "hess_strategy"
                or name == "user_objective_int_words" or name == "user_objective_float_words"
                or name == "user_objective_parameters")
    return False


def _implicit(rule: Int, doc: JsonDoc, root: Int, names: List[String], lent: List[Bool], output: Int,
              in_shapes: List[ShapeN], out_shape: ShapeN, mut forward: OpsProgram, mut backward: OpsProgram,
              mut saved: List[Int]) raises -> Bool:
    """optimize.root, minimize and least_squares (module note): the gradient of the lent theta is -(A^-1 B)^T g, every
    other input's is 0."""
    var count = len(in_shapes)
    if output >= 0 or out_shape.ndim != 1:
        return False
    var n = out_shape.d[0]
    var program = _program_of(doc, root, "fun")
    if program.byte_length() == 0:
        return False
    var theta_name = String("args_0") if rule == FN_RULE_MINIMIZE else String("args")
    var start = -1
    var theta = -1
    for i in range(count):  # small-loop(the node's inputs)
        if names[i] == "x0" and not lent[i]:
            start = i
        elif names[i] == theta_name and lent[i] == (rule != FN_RULE_MINIMIZE):
            theta = i
        elif lent[i] or _refused_input(rule, names[i]):
            return False
    if start < 0 or in_shapes[start].ndim != 1 or in_shapes[start].d[0] != n:
        return False
    if rule == FN_RULE_LEAST_SQUARES:
        if not (_absent(doc, root, "loss") or _text_is(doc, root, "loss", "linear")):
            return False
    if rule == FN_RULE_MINIMIZE:
        if not (_absent(doc, root, "eq_constraint") and _absent(doc, root, "ineq_constraint")
                and _absent(doc, root, "args_2")):
            return False
    var g = 0
    if theta >= 0:
        # FORWARD: M = A^-1 B at the solution (module note). Refs: the node's inputs 0 .. count - 1, the solution count
        var k = in_shapes[theta].count()
        var jacobian = verify_c_function_find(String("optimize.least_squares"))
        var jac_at = _output_named(jacobian, String("jac"))
        var fun_at = _output_named(jacobian, String("fun"))
        var hessian = verify_c_function_find(String("optimize.minimize"))
        var hess_at = _output_named(hessian, String("hess"))
        if jac_at < 0 or fun_at < 0 or hess_at < 0:
            return False
        var sizes: List[Int] = [n, k]
        var flat = _vector(forward, theta, k)
        var both: List[Int] = [count, flat]
        var point = _join(forward, both)
        var at_point: List[Int] = [point]
        var rows = 0  # (n, n + k): the rows of the system that belong to x
        if rule == FN_RULE_ROOT:
            var asked = _call(forward, String("optimize.least_squares"), _jacobian_arguments(program, False), at_point)
            rows = _answer(forward, asked, jac_at)
        elif rule == FN_RULE_MINIMIZE:
            var asked = _call(forward, String("optimize.minimize"), _hessian_arguments(program, False), at_point)
            var hess = _answer(forward, asked, hess_at)
            rows = _narrow(forward, hess, 0, 0, sizes)
        else:
            var asked = _call(forward, String("optimize.least_squares"), _jacobian_arguments(program, False), at_point)
            var jac = _answer(forward, asked, jac_at)
            var residuals = _answer(forward, asked, fun_at)
            var with_r: List[Int] = [point, residuals]
            var curved = _call(forward, String("optimize.minimize"),
                               _hessian_arguments(String("mojolearn+dot:") + program, True), with_r)
            var second = _answer(forward, curved, hess_at)
            var jac_t = _e1(forward, _OPS_TRANSPOSE, jac)
            var normal = _e2(forward, _OPS_MATMUL, jac_t, jac)
            var whole = _e2(forward, _OPS_ADD, normal, second)
            rows = _narrow(forward, whole, 0, 0, sizes)
        var a_view = _narrow(forward, rows, 1, 0, sizes)
        var a_matrix = _e1(forward, _OPS_COPY, a_view)
        var b_matrix = _narrow(forward, rows, 1, 1, sizes)
        var to_invert: List[Int] = [a_matrix]
        var inverse = _call(forward, String("linalg.inv"), String(_INVERSE_ARGUMENTS), to_invert)
        var moved = _e2(forward, _OPS_MATMUL, inverse, b_matrix)
        _out(forward, moved, ShapeN.matrix(n, k))
        saved.append(1)
        _in(backward, ShapeN.matrix(n, k))  # ref 0: M
        g = 1
    _in(backward, out_shape)                # ref g: the incoming gradient of x
    var theta_bar = -1
    if theta >= 0:
        var g_column = _column(backward, g, n)
        var moved_t = _e1(backward, _OPS_TRANSPOSE, 0)
        var product = _e2(backward, _OPS_MATMUL, moved_t, g_column)
        var negative = _times(backward, product, Float32(-1.0))
        theta_bar = _reshape(backward, negative, in_shapes[theta].dims())
    for i in range(count):  # small-loop(the node's inputs, in the forward's order)
        if i == theta:
            _out(backward, theta_bar, in_shapes[i])
        else:
            var zero = _zeros(backward, in_shapes[i])
            _out(backward, zero, in_shapes[i])
    _out_of_output(backward, g, out_shape)
    return True


def _curve_fit(doc: JsonDoc, root: Int, names: List[String], lent: List[Bool], output: Int, in_shapes: List[ShapeN],
               out_shape: ShapeN, mut forward: OpsProgram, mut backward: OpsProgram,
               mut saved: List[Int]) raises -> Bool:
    """optimize.curve_fit (module note): the gradients of ydata and sigma through S = H^-1 J^T W; p0's and xdata's are
    0 (`fn_solver_unmet` refuses a gradient asked of xdata)."""
    var count = len(in_shapes)
    if output >= 0 or out_shape.ndim != 1:
        return False
    var n = out_shape.d[0]
    var program = _program_of(doc, root, "f")
    if program.byte_length() == 0:
        return False
    var x_at = -1
    var y_at = -1
    var s_at = -1
    for i in range(count):  # small-loop(the node's inputs)
        if lent[i]:
            return False
        if names[i] == "xdata":
            x_at = i
        elif names[i] == "ydata":
            y_at = i
        elif names[i] == "sigma":
            s_at = i
        elif names[i] != "p0":
            return False
    if x_at < 0 or y_at < 0:
        return False
    if not (_absent(doc, root, "loss") or _text_is(doc, root, "loss", "linear")):
        return False
    if _text_is(doc, root, "nan_policy", "omit"):
        return False
    var m = in_shapes[y_at].count()
    var mx = in_shapes[x_at].count()
    var weights = 0  # sigma's values: none, one, or one a point
    if s_at >= 0:
        weights = in_shapes[s_at].count()
        if in_shapes[s_at].ndim != 1 or (weights != 1 and weights != m):
            return False
    var jacobian = verify_c_function_find(String("optimize.least_squares"))
    var jac_at = _output_named(jacobian, String("jac"))
    var fun_at = _output_named(jacobian, String("fun"))
    var hessian = verify_c_function_find(String("optimize.minimize"))
    var hess_at = _output_named(hessian, String("hess"))
    if jac_at < 0 or fun_at < 0 or hess_at < 0:
        return False
    # FORWARD (refs: the node's inputs 0 .. count - 1, popt count): S = H^-1 J^T W, and 2 r / sigma with a sigma
    var x_flat = _vector(forward, x_at, mx)
    var model_at: List[Int] = [count, x_flat]
    var asked = _call(forward, String("optimize.least_squares"),
                      _jacobian_arguments(String("mojolearn+rot:") + program, True), model_at)
    var model = _answer(forward, asked, fun_at)   # f(xdata, popt), (m,)
    var jac = _answer(forward, asked, jac_at)     # df/dp, (m, n)
    var y_flat = _vector(forward, y_at, m)
    var r = _e2(forward, _OPS_SUB, model, y_flat)
    var jac_t = _e1(forward, _OPS_TRANSPOSE, jac)
    var weighted_r = r         # W r, (m,)
    var weighted_jt = jac_t    # J^T W, (n, m)
    var s_flat = -1
    if s_at >= 0:
        s_flat = _vector(forward, s_at, weights)
        var r_once = _e2(forward, _OPS_DIV, r, s_flat)
        weighted_r = _e2(forward, _OPS_DIV, r_once, s_flat)
        var jt_once = _e2(forward, _OPS_DIV, jac_t, s_flat)
        weighted_jt = _e2(forward, _OPS_DIV, jt_once, s_flat)
    var data: List[Int] = [x_flat, weighted_r]
    var bound = _join(forward, data)
    var curved_at: List[Int] = [count, bound]
    var curved = _call(forward, String("optimize.minimize"),
                       _hessian_arguments(String("mojolearn+rot+dot:") + program, True), curved_at)
    var second = _answer(forward, curved, hess_at)   # sum_i (W r)_i Hessian_p(f_i), (n, n)
    var normal = _e2(forward, _OPS_MATMUL, weighted_jt, jac)
    var h = _e2(forward, _OPS_ADD, normal, second)
    var to_invert: List[Int] = [h]
    var inverse = _call(forward, String("linalg.inv"), String(_INVERSE_ARGUMENTS), to_invert)
    var kept = _e2(forward, _OPS_MATMUL, inverse, weighted_jt)   # S, (n, m)
    _out(forward, kept, ShapeN.matrix(n, m))
    saved.append(1)
    _in(backward, ShapeN.matrix(n, m))   # ref 0: S
    var g = 1
    if s_at >= 0:
        var ratio = _e2(forward, _OPS_DIV, r, s_flat)
        var twice = _times(forward, ratio, Float32(2.0))
        _out(forward, twice, _shape1(m))
        saved.append(2)
        _in(backward, _shape1(m))        # ref 1: 2 r / sigma
        g = 2
    _in(backward, out_shape)             # ref g: the incoming gradient of popt
    # BACKWARD: W J H^-1 g = S^T g
    var g_column = _column(backward, g, n)
    var kept_t = _e1(backward, _OPS_TRANSPOSE, 0)
    var product = _e2(backward, _OPS_MATMUL, kept_t, g_column)
    var along = _vector(backward, product, m)
    var y_bar = _reshape(backward, along, in_shapes[y_at].dims())
    var s_bar = -1
    if s_at >= 0:
        var each = _e2(backward, _OPS_MUL, 1, along)
        if weights == m:
            s_bar = _reshape(backward, each, in_shapes[s_at].dims())
        else:
            var every: List[Int] = [0]
            var one: List[Int] = [each]
            var total = _emit(backward, _OPS_SUM_N, one, every, List[Float32]())
            s_bar = _reshape(backward, total, in_shapes[s_at].dims())
    for i in range(count):  # small-loop(the node's inputs, in the forward's order)
        if i == y_at:
            _out(backward, y_bar, in_shapes[i])
        elif i == s_at:
            _out(backward, s_bar, in_shapes[i])
        else:
            var zero = _zeros(backward, in_shapes[i])
            _out(backward, zero, in_shapes[i])
    _out_of_output(backward, g, out_shape)
    return True


def _rk45_a(i: Int, l: Int) -> Float32:
    """Dormand and Prince's a_il, stage i (0-based) from stage l < i (scipy/integrate/_ivp/rk.py RK45.A; the solver's
    own are constants of pkpd/ode_bodies.mojo, a kernel file of another unit, so the published numbers are stated
    here for the session's unit: the float32 nearest each)."""
    if i == 1:
        return Float32(1.0 / 5.0)
    if i == 2:
        return Float32(3.0 / 40.0) if l == 0 else Float32(9.0 / 40.0)
    if i == 3:
        if l == 0:
            return Float32(44.0 / 45.0)
        return Float32(-56.0 / 15.0) if l == 1 else Float32(32.0 / 9.0)
    if i == 4:
        if l == 0:
            return Float32(19372.0 / 6561.0)
        if l == 1:
            return Float32(-25360.0 / 2187.0)
        return Float32(64448.0 / 6561.0) if l == 2 else Float32(-212.0 / 729.0)
    if l == 0:
        return Float32(9017.0 / 3168.0)
    if l == 1:
        return Float32(-355.0 / 33.0)
    if l == 2:
        return Float32(46732.0 / 5247.0)
    return Float32(49.0 / 176.0) if l == 3 else Float32(-5103.0 / 18656.0)


def _rk45_c(i: Int) -> Float32:
    """Dormand and Prince's c_i: stage i is at t + c_i h."""
    if i == 1:
        return Float32(1.0 / 5.0)
    if i == 2:
        return Float32(3.0 / 10.0)
    if i == 3:
        return Float32(4.0 / 5.0)
    if i == 4:
        return Float32(8.0 / 9.0)
    return Float32(1.0) if i == 5 else Float32(0.0)


def _rk45_b(i: Int) -> Float32:
    """Dormand and Prince's b_i of the fifth-order state (b_1 is 0)."""
    if i == 0:
        return Float32(35.0 / 384.0)
    if i == 2:
        return Float32(500.0 / 1113.0)
    if i == 3:
        return Float32(125.0 / 192.0)
    if i == 4:
        return Float32(-2187.0 / 6784.0)
    return Float32(11.0 / 84.0) if i == 5 else Float32(0.0)


def _sum_scaled(mut p: OpsProgram, terms: List[Int], stage: Int, upto: Int) -> Int:
    """sum over l < upto of a(stage, l) * terms[l] (stage >= 0), or of b(l) * terms[l] (stage -1), the terms added in
    ascending l; a zero coefficient's term is left out. -1: no term."""
    var total = -1
    for l in range(upto):  # small-loop(the stages of one step: at most 6)
        var factor = _rk45_b(l) if stage < 0 else _rk45_a(stage, l)
        if factor == Float32(0.0):
            continue
        var part = _times(p, terms[l], factor)
        if total < 0:
            total = part
        else:
            total = _e2(p, _OPS_ADD, total, part)
    return total


def _solve_ivp(name: String, doc: JsonDoc, root: Int, names: List[String], lent: List[Bool], output: Int,
               in_shapes: List[ShapeN], out_shape: ShapeN, mut forward: OpsProgram, mut backward: OpsProgram,
               mut saved: List[Int]) raises -> Bool:
    """integrate.solve_ivp's `y` (module note): the gradients of y0 and args by the sensitivity of the solver's own
    RK45 steps, accumulated backward over them; t_span's is 0 (`fn_solver_unmet` refuses a gradient asked of it)."""
    var count = len(in_shapes)
    if output < 0 or out_shape.ndim != 2:
        return False
    var solver = verify_c_function_find(name)
    if _output_named(solver, String("y")) != output:
        return False
    var times_at = _output_named(solver, String("t"))
    var program = _program_of(doc, root, "fun")
    if program.byte_length() == 0 or times_at < 0:
        return False
    if not (json_member(doc, root, "method") < 0 or _text_is(doc, root, "method", "RK45")):
        return False
    if not _absent(doc, root, "events"):
        return False
    var n = out_shape.d[0]
    var m = out_shape.d[1]
    var y0_at = -1
    var args_at = -1
    var span_at = -1
    for i in range(count):  # small-loop(the node's inputs)
        if lent[i]:
            return False
        if names[i] == "y0":
            y0_at = i
        elif names[i] == "args":
            args_at = i
        elif names[i] == "t_span":
            span_at = i
        else:
            return False   # t_eval (the states are then read off an interpolant), terminal, direction
    if y0_at < 0 or span_at < 0 or in_shapes[y0_at].ndim != 1 or in_shapes[y0_at].d[0] != n:
        return False
    var k = in_shapes[args_at].count() if args_at >= 0 else 0
    var jacobian = verify_c_function_find(String("optimize.least_squares"))
    var jac_at = _output_named(jacobian, String("jac"))
    var fun_at = _output_named(jacobian, String("fun"))
    if jac_at < 0 or fun_at < 0:
        return False
    # FORWARD (refs: the node's inputs 0 .. count - 1, y count): the states, the times and args are kept; nothing else
    var times = _answer(forward, count, times_at)
    _out(forward, times, _shape1(m))
    saved.append(0)
    saved.append(1)
    _in(backward, out_shape)       # ref 0: y, (n, m)
    _in(backward, _shape1(m))      # ref 1: t
    var g = 2
    if args_at >= 0:
        _out(forward, args_at, in_shapes[args_at])
        saved.append(2)
        _in(backward, in_shapes[args_at])   # ref 2: args
        g = 3
    _in(backward, out_shape)       # ref g: the incoming gradient of y
    # BACKWARD: the steps from the last to the first (module note)
    var question = _jacobian_arguments(program, False)
    var sizes: List[Int] = [1, n]
    if k > 0:
        sizes.append(k)
    var states = _e1(backward, _OPS_TRANSPOSE, 0)   # a state a row, (m, n)
    var seeds = _e1(backward, _OPS_TRANSPOSE, g)
    var theta = -1
    if k > 0:
        theta = _vector(backward, 2, k)
    var last = _section(backward, seeds, 0, m - 1, m)
    var lam = _vector(backward, last, n)
    var theta_bar = -1
    var j = m - 2
    while j >= 0:  # driver-loop: over the solver's steps, the last first (program building, once per binding)
        var state_row = _section(backward, states, 0, j, m)
        var state = _vector(backward, state_row, n)
        var t_here = _section(backward, 1, 0, j, m)
        var t_next = _section(backward, 1, 0, j + 1, m)
        var h = _e2(backward, _OPS_SUB, t_next, t_here)
        var h_k = List[Int]()    # h K_i
        var h_ky = List[Int]()   # h dK_i/dy_j
        var h_kt = List[Int]()   # h dK_i/dtheta
        for i in range(_RK45_STAGES):  # small-loop(the stages of one step)
            var point = state
            var tau = t_here
            if i > 0:
                var ahead = _sum_scaled(backward, h_k, i, i)
                point = _e2(backward, _OPS_ADD, state, ahead)
                var part = _times(backward, h, _rk45_c(i))
                tau = _e2(backward, _OPS_ADD, t_here, part)
            var parts: List[Int] = [tau, point]
            if k > 0:
                parts.append(theta)
            var joined = _join(backward, parts)
            var at_stage: List[Int] = [joined]
            var asked = _call(backward, String("optimize.least_squares"), question, at_stage)
            var slope = _answer(backward, asked, fun_at)    # K_i, (n,)
            var jac = _answer(backward, asked, jac_at)      # (n, 1 + n + k): by t, by y, by theta
            var jac_y = _narrow(backward, jac, 1, 1, sizes)
            var by_y = jac_y
            var by_theta = -1
            if k > 0:
                by_theta = _narrow(backward, jac, 1, 2, sizes)
            if i > 0:
                var before_y = _sum_scaled(backward, h_ky, i, i)
                var through_y = _e2(backward, _OPS_MATMUL, jac_y, before_y)
                by_y = _e2(backward, _OPS_ADD, jac_y, through_y)
                if k > 0:
                    var before_t = _sum_scaled(backward, h_kt, i, i)
                    var through_t = _e2(backward, _OPS_MATMUL, jac_y, before_t)
                    by_theta = _e2(backward, _OPS_ADD, by_theta, through_t)
            var scaled = _e2(backward, _OPS_MUL, slope, h)
            h_k.append(scaled)
            var scaled_y = _e2(backward, _OPS_MUL, by_y, h)
            h_ky.append(scaled_y)
            if k > 0:
                var scaled_t = _e2(backward, _OPS_MUL, by_theta, h)
                h_kt.append(scaled_t)
        var step_y = _sum_scaled(backward, h_ky, -1, _RK45_STAGES)       # D_j, (n, n)
        var lam_column = _column(backward, lam, n)
        if k > 0:
            var step_t = _sum_scaled(backward, h_kt, -1, _RK45_STAGES)   # E_j, (n, k)
            var step_tt = _e1(backward, _OPS_TRANSPOSE, step_t)
            var share = _e2(backward, _OPS_MATMUL, step_tt, lam_column)
            if theta_bar < 0:
                theta_bar = share
            else:
                theta_bar = _e2(backward, _OPS_ADD, theta_bar, share)
        var step_yt = _e1(backward, _OPS_TRANSPOSE, step_y)
        var carried = _e2(backward, _OPS_MATMUL, step_yt, lam_column)
        var carried_flat = _vector(backward, carried, n)
        var seed_row = _section(backward, seeds, 0, j, m)
        var seed = _vector(backward, seed_row, n)
        var summed = _e2(backward, _OPS_ADD, seed, lam)
        lam = _e2(backward, _OPS_ADD, summed, carried_flat)
        j -= 1
    var y0_bar = _reshape(backward, lam, in_shapes[y0_at].dims())
    var args_bar = -1
    if args_at >= 0:
        if theta_bar >= 0:
            args_bar = _reshape(backward, theta_bar, in_shapes[args_at].dims())
        else:
            args_bar = _zeros(backward, in_shapes[args_at])
    for i in range(count):  # small-loop(the node's inputs, in the forward's order)
        if i == y0_at:
            _out(backward, y0_bar, in_shapes[i])
        elif i == args_at:
            _out(backward, args_bar, in_shapes[i])
        else:
            var zero = _zeros(backward, in_shapes[i])
            _out(backward, zero, in_shapes[i])
    _out_of_output(backward, g, out_shape)
    return True


# ---------------------------------------------------------------- the conditions of one call


def _asked_of(array_keys: List[String], array_inputs: List[Int], needs: List[Bool], name: String) -> Bool:
    """Whether the tensor given as array argument `name` requires a gradient."""
    for j in range(len(array_keys)):  # small-loop(the call's array arguments)
        if array_keys[j] == name and array_inputs[j] < len(needs) and needs[array_inputs[j]]:
            return True
    return False


def fn_solver_unmet(rule: Int, name: String, rec: FnRecord, array_keys: List[String], array_inputs: List[Int],
                    needs: List[Bool]) raises -> String:
    """The condition of solver rule `rule` that the call `rec` describes does not meet, in words, "" when it meets
    them all (module note THE CONDITIONS): a gradient asked through an argument the rule does not differentiate, or a
    solve that did not converge (the call's own `success`). `needs`: which inputs of the node require a gradient. Once
    per solver node that carries a gradient."""
    if rule == FN_RULE_CURVE_FIT and _asked_of(array_keys, array_inputs, needs, String("xdata")):
        return String("xdata requires a gradient, and the fitted parameters are differentiated with respect to ydata "
                      + "and sigma only (their derivative in xdata needs the model's second derivatives across every "
                      + "point); give xdata detached (Session.detach)")
    if rule == FN_RULE_SOLVE_IVP and _asked_of(array_keys, array_inputs, needs, String("t_span")):
        return String("t_span requires a gradient, and the states are differentiated with respect to y0 and args only "
                      + "(the times the solver steps to are its own); give t_span detached (Session.detach)")
    for k in range(len(rec.out_names)):  # small-loop(the function's visible outputs: name compares only)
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
