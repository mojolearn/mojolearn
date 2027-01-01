# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.control inside a recorded program (lane w1296; docs/families/control.md derives them).

  THE REGULATOR (lqr, dlqr; lqe, dlqe through the dual system). With X the solution of the Riccati equation held at the answer, R(X; A, B, Q,
  R, N) the equation's left side and M = A - B K the closed loop, dX solves the Lyapunov equation of M with what R moves by at that X, and
  K = (weight)^-1 (lines) follows from X + dX. The implicit rule: no step of the solver is differentiated.
  SYSTEMS (ctrb, obsv, gram, feedback) are their own formulas: products, one solve, a Lyapunov equation, a Cholesky factor, each with its own
  rule. c2d, series and parallel are the functions of signal they run, by signal's own rules.
  MARGINS (margin). At the crossing w the response H solves one linear system of twice the states; with F = Im H, or |H|^2, held at its number, w
  moves by -dF / (dF/dw), and the margin with H and w.
  A CONSTRAINED PLAN (linear_mpc) is the solution of the equations its active bounds make: the bounds the solver's polish recorded, held. Its
  derivative is that linear system's, in A, B, Q, R, P, x0, the bounds and the references; the multipliers are its other unknowns.
  linear_mpc_simulate is that, step after step, each from the state the one before reached.
  THE TRAJECTORY (ilqr, mpc_step, mpc_simulate): one call of ilqr_vjp or mpc_simulate_vjp, the implicit rule at the plan (control/traj_cells.mojo),
  in x0, args and the bounds; of the plan's cost too, whose rule is the envelope's. ilqr_vjp starts at the plan the node answered, so it makes no
  search again.

  EIGENVALUES (E of the regulator and the filter, poles, zeros). With (M - w J) x = 0 and p (M - w J) = 0, dw = p dM x / (p J x), J the identity,
  or of the zeros [[I, 0], [0, 0]]; x and p are the last column and row of the inverse of M - w J with a border. The formula is linalg.eigvals'
  own (decomposition/rules_forms.mojo), written here because a statement cannot call that rule and because the zeros are the pencil's finite
  eigenvalues alone. A repeated eigenvalue is refused.

REFUSED IN WORDS: the starting controls (u_init, last_plan), which shape the way to the plan and not the plan, and of several minima which one is
found; A, B and C of minreal where it took states out, whose coordinates are a choice and whose number is a rank: a function of the transfer
function has its gradient in the system given. Of a system that is minimal already minreal answers the matrices themselves, and of any its D: they
move as they are given.

CARE: once per node, output and set of shapes; the loops are over a call's arguments, a horizon's stages and a closed loop's steps, each a few
nodes of the backward's program. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_NONE, FN_EXTENT_PAIRS
from autograd.function_rule_kit import RuleBuild, RuleCall, RULE_EQ, rule_mark
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_beside, stated_checked, stated_number
from autograd.function_rule_steps import _counting
from autograd.rule_door import RULE_T_PAIRS, RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from control.sampling import sampled_step
from core.member_schema_types import SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT, SchemaValue
from core.native_json_value import JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_write
from optimize.rule_arguments import rule_named_only, rule_opened

comptime CONTROL_FIRST = 22660  # to 22679
comptime _LQR = CONTROL_FIRST
comptime _DLQR = CONTROL_FIRST + 1
comptime _LQE = CONTROL_FIRST + 2
comptime _DLQE = CONTROL_FIRST + 3
comptime _CTRB = CONTROL_FIRST + 4
comptime _OBSV = CONTROL_FIRST + 5
comptime _GRAM = CONTROL_FIRST + 6
comptime _C2D = CONTROL_FIRST + 7
comptime _SERIES = CONTROL_FIRST + 8
comptime _PARALLEL = CONTROL_FIRST + 9
comptime _FEEDBACK = CONTROL_FIRST + 10
comptime _LINEAR_MPC = CONTROL_FIRST + 11
comptime _LINEAR_LOOP = CONTROL_FIRST + 12
comptime _ILQR = CONTROL_FIRST + 13
comptime _MPC_STEP = CONTROL_FIRST + 14
comptime _MPC_SIMULATE = CONTROL_FIRST + 15
comptime _POLES = CONTROL_FIRST + 16
comptime _ZEROS = CONTROL_FIRST + 17
comptime _MARGIN = CONTROL_FIRST + 18
comptime _MINREAL = CONTROL_FIRST + 19

comptime _PATH: StaticString = "control."
#: a bound that was not given
comptime _FAR = Float32(1e30)


# ---------------------------------------------------------------- matrices


def _argument(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    """Argument `name`, an array of the node or a number it was given as; -1: not given."""
    var v = s.arg(name)
    if v >= 0:
        return v
    var one = 0.0
    if call.at(name) < 0 and call.arguments.byte_length() == 0:
        return -1
    if (call.at(name) >= 0 or not call.named(name)) and stated_number(call, name, one):
        return s.constant(one)
    return -1


def _matrix(call: RuleCall, mut s: RuleStatement, name: String, column: Bool = True) raises -> Int:
    """Matrix argument `name`: of a vector one column, or one row, of a number 1 x 1; -1: not given."""
    var v = _argument(call, s, name)
    if v < 0 or s.p.rank(v) > 2:
        return -1
    if s.p.rank(v) == 2:
        return v
    var n = s.p.shapes[v].count()
    if column:
        return s.p.reshape(v, [n, 1])
    return s.p.reshape(v, [1, n])


def _solve(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    return s.call(String("linalg.solve"), [String("a"), String("b")], [a, b], s.p.dims(b))


def _halved(mut s: RuleStatement, a: Int) raises -> Int:
    """(a + a') / 2."""
    var both = s.p.add(a, s.p.transpose(a))
    return s.p.scale(both, Float32(0.5))


def _order(call: RuleCall, name: String) -> Int:
    """The extent a square matrix argument has; 0: it is no array of the node with two axes."""
    var i = call.array(name)
    if i < 0:
        return 1  # (a number, or a refusal further on)
    var rank = call.in_shapes[i].ndim
    return call.in_shapes[i].d[0] if rank > 0 else 1


# ---------------------------------------------------------------- eigenvalues


def _between(mut s: RuleStatement, p_re: Int, p_im: Int, m: Int, x_re: Int, x_im: Int, mut re: Int, mut im: Int) raises:
    """p m x, not conjugated, for each line of p and x (k, side): two (k, 1)."""
    var turned = s.p.transpose(m)
    var y_re = s.p.matmul(x_re, turned)
    var y_im = s.p.matmul(x_im, turned)
    re = s.p.sum(s.p.sub(s.p.mul(p_re, y_re), s.p.mul(p_im, y_im)), [1])
    im = s.p.sum(s.p.add(s.p.mul(p_re, y_im), s.p.mul(p_im, y_re)), [1])


def _eigenvalues(call: RuleCall, mut s: RuleStatement, m: Int, mass: Int) raises -> Int:
    """The node's answer, eigenvalues of the pencil m - w mass as pairs (k, 2), with their derivative in m (module note)."""
    if not call.complex or call.out_shape.ndim != 2 or call.out_shape.d[0] < 1:
        return -1
    var k = call.out_shape.d[0]
    var side = s.p.dim(m, 0)
    var still = s.hold(m)
    var step = s.p.sub(m, still)
    var known = s.hold(s.answer)
    var w_re = s.p.reshape(s.p.pair_part(known, 0), [k, 1, 1])
    var w_im = s.p.reshape(s.p.pair_part(known, 1), [k, 1, 1])
    var mass_one = s.p.reshape(mass, [1, side, side])
    var re = s.p.sub(s.p.reshape(still, [1, side, side]), s.p.mul(w_re, mass_one))
    var im = s.p.scale(s.p.mul(w_im, mass_one), Float32(-1))
    # a border that no eigenvector is likely to be orthogonal to
    var line = _counting(s.p, side)
    var u = s.formula(String("1.5+sin(1+2*i+0.3*i*i)"), [String("i")], [line])
    var v = s.formula(String("1.5+cos(2+3*i+0.7*i*i)"), [String("i")], [line])
    var ones = s.p.full([k, 1, 1], Float32(1))
    var down = s.p.mul(ones, s.p.reshape(u, [1, side, 1]))
    var across = s.p.mul(ones, s.p.reshape(v, [1, 1, side]))
    var no_down = s.p.full([k, side, 1], Float32(0))
    var no_across = s.p.full([k, 1, side], Float32(0))
    var corner = s.p.full([k, 1, 1], Float32(0))
    # [[re, -im], [im, re]] of the matrix with its border
    var first = s.p.join([re, down, s.p.scale(im, Float32(-1)), no_down], 2)
    var second = s.p.join([across, corner, no_across, corner], 2)
    var third = s.p.join([im, no_down, re, down], 2)
    var fourth = s.p.join([no_across, corner, across, corner], 2)
    var whole = s.p.join([first, second, third, fourth], 1)
    var order = 2 * side + 2
    var made = s.p.call(String("linalg.inv"), [whole], rule_mark(String("a"), 0), [k, order, order])
    var near = s.p.sub(s.p.matmul(whole, made), s.p.pattern(order, RULE_EQ))
    s.refuse(s.formula(String("1-le(abs(d),0.01)"), [String("d")], [near]),
             String("an eigenvalue is repeated to float32's precision, and has no derivative there"))
    # the border's column holds x, its row p
    var column = s.p.reshape(s.p.narrow(made, 2, side, 1), [k, order])
    var x_re = s.p.narrow(column, 1, 0, side)
    var x_im = s.p.narrow(column, 1, side + 1, side)
    var row = s.p.reshape(s.p.narrow(made, 1, side, 1), [k, order])
    var p_re = s.p.narrow(row, 1, 0, side)
    var p_im = s.p.scale(s.p.narrow(row, 1, side + 1, side), Float32(-1))
    var c = -1
    var d = -1
    _between(s, p_re, p_im, mass, x_re, x_im, c, d)
    var move_re = -1
    var move_im = -1
    _between(s, p_re, p_im, step, x_re, x_im, move_re, move_im)
    var size = s.p.add(s.p.mul(c, c), s.p.mul(d, d))
    var to_re = s.p.div(s.p.add(s.p.mul(move_re, c), s.p.mul(move_im, d)), size)
    var to_im = s.p.div(s.p.sub(s.p.mul(move_im, c), s.p.mul(move_re, d)), size)
    return s.p.add(known, s.p.join([to_re, to_im], 1))


# ---------------------------------------------------------------- the regulator and the filter


def _regulator(mut s: RuleStatement, a: Int, b: Int, q: Int, r: Int, cross: Int, known: Int, discrete: Bool, gain_asked: Bool) raises -> Int:
    """X, or with `gain_asked` K, as a function of the system and the weights at X = `known` (module note)."""
    var n = s.p.dim(a, 0)
    var x = s.hold(known)
    var turned_b = s.p.transpose(b)
    var xa = s.p.matmul(x, a)
    var weight = r
    var lines = s.p.matmul(turned_b, x)
    var left: Int
    if discrete:
        weight = s.p.add(r, s.p.matmul(lines, b))
        lines = s.p.matmul(turned_b, xa)
        left = s.p.sub(s.p.matmul(s.p.transpose(a), xa), x)
    else:
        left = s.p.add(xa, s.p.transpose(xa))
    if cross >= 0:
        lines = s.p.add(lines, s.p.transpose(cross))
    var gain = _solve(s, weight, lines)
    left = s.p.add(s.p.sub(left, s.p.matmul(s.p.transpose(lines), gain)), q)
    var turned = s.p.transpose(s.hold(s.p.sub(a, s.p.matmul(b, gain))))
    var move: Int
    if discrete:
        move = s.call(String("linalg.solve_discrete_lyapunov"), [String("a"), String("q")], [turned, left], [n, n])
    else:
        var less = s.p.scale(left, Float32(-1))
        move = s.call(String("linalg.solve_continuous_lyapunov"), [String("a"), String("q")], [turned, less], [n, n])
    var solution = s.p.add(x, move)
    if not gain_asked:
        return solution
    var over = s.p.matmul(turned_b, solution)
    var by = r
    if discrete:
        by = s.p.add(r, s.p.matmul(over, b))
        over = s.p.matmul(over, a)
    if cross >= 0:
        over = s.p.add(over, s.p.transpose(cross))
    return _solve(s, by, over)


def _lqr(call: RuleCall, mut s: RuleStatement, discrete: Bool) raises -> Int:
    var a = _matrix(call, s, String("A"))
    var b = _matrix(call, s, String("B"))
    var q = _matrix(call, s, String("Q"))
    var r = _matrix(call, s, String("R"))
    if a < 0 or b < 0 or q < 0 or r < 0 or call.output > 2 or (call.output != 1 and len(s.others) != 1):
        return -1
    var known = s.answer if call.output == 1 else s.others[0]
    var made = _regulator(s, a, b, q, r, _matrix(call, s, String("N")), known, discrete, call.output != 1)
    if call.output == 2:
        return _closed(call, s, a, b, made)
    stated_checked(s, made, s.answer)
    return made


def _closed(call: RuleCall, mut s: RuleStatement, a: Int, b: Int, gain: Int) raises -> Int:
    """The eigenvalues of the closed loop a - b K."""
    var loop = s.p.sub(a, s.p.matmul(b, gain))
    return _eigenvalues(call, s, loop, s.p.pattern(s.p.dim(a, 0), RULE_EQ))


def _lqe(call: RuleCall, mut s: RuleStatement, discrete: Bool) raises -> Int:
    var a = _matrix(call, s, String("A"))
    var g = _matrix(call, s, String("G"))
    var c = _matrix(call, s, String("C"), False)
    var qn = _matrix(call, s, String("QN"))
    var rn = _matrix(call, s, String("RN"))
    var nn = _matrix(call, s, String("NN"))
    if a < 0 or g < 0 or c < 0 or qn < 0 or rn < 0 or call.output > 2 or (call.output != 1 and len(s.others) != 1):
        return -1
    var spread = s.p.matmul(s.p.matmul(g, qn), s.p.transpose(g))
    var q = _halved(s, spread)
    var cross = s.p.matmul(g, nn) if nn >= 0 else -1
    var known = s.answer if call.output == 1 else s.others[0]
    var dual_a = s.p.transpose(a)
    var dual_b = s.p.transpose(c)
    var made = _regulator(s, dual_a, dual_b, q, rn, cross, known, discrete, call.output != 1)
    if call.output == 2:
        return _closed(call, s, dual_a, dual_b, made)
    if call.output == 0:
        made = s.p.transpose(made)
    stated_checked(s, made, s.answer)
    return made


# ---------------------------------------------------------------- what a system's inputs reach


def _reached(mut s: RuleStatement, a: Int, b: Int, blocks: Int) raises -> Int:
    """[b, a b, .., a^(blocks - 1) b]."""
    var parts: List[Int] = [b]
    for k in range(1, blocks):  # small-loop(the powers of a)
        parts.append(s.p.matmul(a, parts[k - 1]))
    return s.p.join(parts, 1)


def _krylov(call: RuleCall, mut s: RuleStatement, observed: Bool) raises -> Int:
    var a = _matrix(call, s, String("A"))
    var b = _matrix(call, s, String("C") if observed else String("B"), not observed)
    if a < 0 or b < 0 or call.output != 0:
        return -1
    var blocks = call.whole("t", s.p.dim(a, 0))
    if observed:
        return s.p.transpose(_reached(s, s.p.transpose(a), s.p.transpose(b), blocks))
    return _reached(s, a, b, blocks)


def _gram(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var kind = call.text("type", "")
    var observed = kind.startswith("o")
    var a = _matrix(call, s, String("A"))
    var b = _matrix(call, s, String("C") if observed else String("B"), not observed)
    if a < 0 or b < 0 or call.output != 0 or kind.byte_length() == 0:
        return -1
    if observed:
        a = s.p.transpose(a)
        b = s.p.transpose(b)
    var n = s.p.dim(a, 0)
    var square = s.p.matmul(b, s.p.transpose(b))
    var w: Int
    if call.at("dt") >= 0:
        w = s.call(String("linalg.solve_discrete_lyapunov"), [String("a"), String("q")], [a, square], [n, n])
    else:
        w = s.call(String("linalg.solve_continuous_lyapunov"), [String("a"), String("q")], [a, s.p.scale(square, Float32(-1))], [n, n])
    w = _halved(s, w)
    if kind.endswith("f"):
        w = s.call(String("linalg.cholesky"), [String("a")], [w], [n, n])
    return w


# ---------------------------------------------------------------- systems


struct _System(Copyable, Movable):
    var a: Int
    var b: Int
    var c: Int
    var d: Int
    var n: Int
    var m: Int
    var p: Int

    def __init__(out self, call: RuleCall, mut s: RuleStatement, tail: String) raises:
        """The matrices named A, B, C, D and `tail`; a -1: they are not a system's."""
        self.a = _matrix(call, s, String("A") + tail)
        self.b = _matrix(call, s, String("B") + tail)
        self.c = _matrix(call, s, String("C") + tail, False)
        self.d = -1
        self.n = 0
        self.m = 0
        self.p = 0
        if self.a < 0 or self.b < 0 or self.c < 0:
            self.a = -1
            return
        self.n = s.p.dim(self.a, 0)
        self.m = s.p.dim(self.b, 1)
        self.p = s.p.dim(self.c, 0)
        self.d = _matrix(call, s, String("D") + tail, self.p != 1)
        if self.d < 0:
            self.d = s.p.full([self.p, self.m], Float32(0))


def _corners(mut s: RuleStatement, a: Int, b: Int, below: Int, d: Int) raises -> Int:
    var top = s.p.join([a, b], 1)
    var low = s.p.join([below, d], 1)
    return s.p.join([top, low], 0)


def _zeros(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var one = _System(call, s, String(""))
    if one.a < 0 or call.output != 0 or one.m != one.p:
        return -1
    var mass = s.p.pad(s.p.pad(s.p.pattern(one.n, RULE_EQ), 0, 0, one.m), 1, 0, one.m)
    return _eigenvalues(call, s, _corners(s, one.a, one.b, one.c, one.d), mass)


def _poles(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = _matrix(call, s, String("A"))
    if a < 0 or call.output != 0:
        return -1
    return _eigenvalues(call, s, a, s.p.pattern(s.p.dim(a, 0), RULE_EQ))


def _c2d(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """signal.cont2discrete's own output, of the call `_c2d` of control/linear_fn_entry.mojo makes."""
    var one = _System(call, s, String(""))
    var step = call.real("Ts", 0.0)
    if one.a < 0 or not (step > 0.0) or call.output > 3:
        return -1
    var names: List[String] = [String("dt"), String("method")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, sampled_step(step, call.real("prewarp_frequency", 0.0)), String("")))
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, call.text("method", "zoh")))
    if call.at("alpha") >= 0:
        names.append(String("alpha"))
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, call.real("alpha", 0.0), String("")))
    var made = s.call_with(String("signal.cont2discrete"), [String("s0"), String("s1"), String("s2"), String("s3")], [one.a, one.b, one.c, one.d],
                           names, values, [one.n, one.n])
    # (the four matrices are its outputs 5 to 8; the ones before are of a system given by its transfer function)
    return s.part(made, 5 + call.output, _extents(call.output, one.n, one.m, one.p))


def _extents(output: Int, n: Int, m: Int, p: Int) -> List[Int]:
    """Of A, B, C or D (`output` 0 to 3)."""
    var made: List[Int] = [n if output < 2 else p, n if output == 0 or output == 2 else m]
    return made^


def _reordered(mut s: RuleStatement, a: Int, axis: Int, first: Int) raises -> Int:
    """a with its places of `axis` from `first` on before the others."""
    var rest = s.p.narrow(a, axis, first, s.p.dim(a, axis) - first)
    return s.p.join([rest, s.p.narrow(a, axis, 0, first)], axis)


def _joined(call: RuleCall, mut s: RuleStatement, following: Bool) raises -> Int:
    """series (`following`) and parallel: the output of the function of signal that `_joined` of control/linear_fn_entry.mojo calls, the two blocks
    of its states exchanged as there."""
    var one = _System(call, s, String("1"))
    var two = _System(call, s, String("2"))
    if one.a < 0 or two.a < 0 or call.output > 3:
        return -1
    var ours: List[Int] = [two.a, two.b, two.c, two.d]
    var others: List[Int] = [one.a, one.b, one.c, one.d]
    if not following:
        swap(ours, others)
    var names: List[String] = ["A", "B", "C", "D"]
    var keys = List[String]()
    var args = List[Int]()
    for k in range(4):  # small-loop(a system's matrices)
        keys.append(String("other_") + names[k])
        args.append(others[k])
    for k in range(4):  # small-loop(as above)
        keys.append(names[k].copy())
        args.append(ours[k])
    var n = one.n + two.n
    var made = s.call(String("signal.system_series" if following else "signal.system_parallel"), keys, args, [n, n])
    if call.output > 0:
        made = s.part(made, call.output, _extents(call.output, n, one.m, two.p))
    if following and (call.output == 0 or call.output == 1):
        made = _reordered(s, made, 0, two.n)
    if following and (call.output == 0 or call.output == 2):
        made = _reordered(s, made, 1, two.n)
    return made


def _as_given(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """minreal's matrices where no state was taken out, and its D always: the system's own; -1 where the answer has fewer states."""
    var one = _System(call, s, String(""))
    if one.a < 0 or call.output > 3 or call.out_shape.ndim != 2:
        return -1
    var own: List[Int] = [one.a, one.b, one.c, one.d]
    var made = own[call.output]
    if s.p.dim(made, 0) != call.out_shape.d[0] or s.p.dim(made, 1) != call.out_shape.d[1]:
        return -1
    stated_checked(s, made, s.answer)
    return made


def _margin(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """gm, pm, wcg or wcp (module note MARGINS)."""
    var one = _System(call, s, String(""))
    if one.a < 0 or one.m != 1 or one.p != 1 or call.output > 3 or (call.output < 2 and len(s.others) != 1):
        return -1
    var n = one.n
    var of_gain = call.output == 1 or call.output == 3
    var w = s.hold(s.p.reshape(s.answer if call.output >= 2 else s.others[0], [1, 1]))
    var step = call.real("dt", 0.0)
    var discrete = step > 0.0
    # the point z = c + i d the response is at: i w, or e^(i w dt)
    var c = s.p.full([1, 1], Float32(0))
    var d = w
    if discrete:
        var turn = s.p.scale(w, Float32(step))
        c = s.cos(turn)
        d = s.sin(turn)
    var unit = s.p.pattern(n, RULE_EQ)
    var diagonal = s.p.sub(s.p.mul(unit, c), one.a)
    var across = s.p.mul(unit, d)
    var system = _corners(s, diagonal, s.p.scale(across, Float32(-1)), across, diagonal)
    var x = _solve(s, system, s.p.pad(one.b, 0, 0, n))
    var re = s.p.add(s.p.matmul(one.c, s.p.narrow(x, 0, 0, n)), one.d)
    var im = s.p.matmul(one.c, s.p.narrow(x, 0, n, n))
    # the slope in w: -C (z - A)^-1 (dz/dw) x, dz/dw = p + i q
    var y = _solve(s, s.hold(system), s.hold(x))
    var t_re = s.p.matmul(one.c, s.p.narrow(y, 0, 0, n))
    var t_im = s.p.matmul(one.c, s.p.narrow(y, 0, n, n))
    var p = s.p.full([1, 1], Float32(0))
    var q = s.p.full([1, 1], Float32(1))
    if discrete:
        p = s.p.scale(d, Float32(-step))
        q = s.p.scale(c, Float32(step))
    var re_w = s.hold(s.p.sub(s.p.mul(q, t_im), s.p.mul(p, t_re)))
    var im_w = s.hold(s.p.scale(s.p.add(s.p.mul(p, t_im), s.p.mul(q, t_re)), Float32(-1)))
    var names: List[String] = [String("a"), String("b"), String("p"), String("q")]
    var level = im
    var slope = im_w
    if of_gain:
        level = s.p.add(s.p.mul(re, re), s.p.mul(im, im))
        slope = s.hold(s.formula(String("2*(a*p+b*q)"), names, [re, im, re_w, im_w]))
    s.refuse(s.formula(String("eq(s,0)"), [String("s")], [slope]), String("the response only touches the crossing, and has no derivative there"))
    var moved = s.p.scale(s.p.div(s.p.sub(level, s.hold(level)), slope), Float32(-1))  # (0, and what the crossing moves by)
    if call.output >= 2:
        return s.p.add(w, moved)
    var now_re = s.p.add(re, s.p.mul(re_w, moved))
    if call.output == 0:
        return s.p.scale(s.p.reciprocal(now_re), Float32(-1))
    var now_im = s.p.add(im, s.p.mul(im_w, moved))
    var size = s.p.add(s.p.mul(s.hold(re), s.hold(re)), s.p.mul(s.hold(im), s.hold(im)))
    var known = s.hold(s.p.reshape(s.answer, [1, 1]))
    var by = s.p.div(s.p.full([1, 1], Float32(57.29577951308232)), size)
    var turned = s.along(known, now_im, s.p.mul(s.hold(re), by))
    return s.along(turned, now_re, s.p.scale(s.p.mul(s.hold(im), by), Float32(-1)))


def _feedback(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """control/linear_fn_entry.mojo `_feedback`, step for step."""
    var one = _System(call, s, String("1"))
    if one.a < 0 or call.output > 3:
        return -1
    var sign = Float32(call.real("sign", -1.0))
    var gain = _argument(call, s, String("A2")) < 0
    var d2: Int
    var a2 = -1
    var b2 = -1
    var c2 = -1
    var states = 0
    if gain:
        d2 = _matrix(call, s, String("D2"), one.m != 1)
        if d2 < 0:
            d2 = s.p.pattern(one.m, RULE_EQ)
    else:
        var two = _System(call, s, String("2"))
        if two.a < 0:
            return -1
        a2 = two.a
        b2 = two.b
        c2 = two.c
        d2 = two.d
        states = two.n
    var eye_in = s.p.pattern(one.m, RULE_EQ)
    var eye_out = s.p.pattern(one.p, RULE_EQ)
    var f = s.p.sub(eye_in, s.p.scale(s.p.matmul(d2, one.d), sign))
    var back = _solve(s, f, d2 if gain else s.p.join([d2, c2], 1))
    var ed = s.p.narrow(back, 1, 0, one.p)
    var t1 = s.p.add(eye_out, s.p.scale(s.p.matmul(one.d, ed), sign))
    var t2 = s.p.add(eye_in, s.p.scale(s.p.matmul(ed, one.d), sign))
    var a = s.p.add(one.a, s.p.scale(s.p.matmul(s.p.matmul(one.b, ed), one.c), sign))
    var b = s.p.matmul(one.b, t2)
    var seen = s.p.matmul(t1, one.c)
    var d = s.p.matmul(one.d, t2)
    if not gain:
        var ec = s.p.scale(s.p.narrow(back, 1, one.p, states), sign)
        var corner = s.p.add(a2, s.p.matmul(s.p.matmul(b2, one.d), ec))
        a = _corners(s, a, s.p.matmul(one.b, ec), s.p.matmul(b2, seen), corner)
        b = s.p.join([b, s.p.matmul(b2, d)], 0)
        seen = s.p.join([seen, s.p.matmul(one.d, ec)], 1)
    if call.output == 0:
        return a
    if call.output == 1:
        return b
    return seen if call.output == 2 else d


# ---------------------------------------------------------------- the constrained plan


def _bounded(call: RuleCall, low: String, high: String) raises -> Bool:
    var value = 0.0
    if call.array(low) >= 0 or call.array(high) >= 0 or call.at(low) >= 0 or call.at(high) >= 0:
        return True
    return (not call.named(low) and stated_number(call, low, value)) or (not call.named(high) and stated_number(call, high, value))


struct _Horizon(Movable):
    """What the programs of a closed loop share: the response, the Hessian and the rows of the constraints."""

    var problems: Int
    var T: Int
    var n: Int
    var m: Int
    var rows: Int
    var by_u: Bool
    var by_x: Bool
    var a: Int
    var b: Int
    var reach: Int    # Phi', (n, T n)
    var gamma: Int    # (T n, T m)
    var weighed: Int  # Q_ Gamma
    var h: Int
    var g: Int        # the constraints' rows, (rows, T m)
    var u_low: Int    # (1, T m)
    var u_high: Int
    var x_low: Int    # (1, T n)
    var x_high: Int
    var pull: Int     # the controls' weight, (m, m)

    def __init__(out self, call: RuleCall, mut s: RuleStatement) raises:
        """`problems` 0: no rule for these arguments."""
        self.problems = 0
        self.T = call.whole("horizon", 0)
        self.n = 0
        self.m = 0
        self.rows = 0
        self.by_u = _bounded(call, String("u_lower"), String("u_upper"))
        self.by_x = _bounded(call, String("x_lower"), String("x_upper"))
        self.a = _matrix(call, s, String("A"))
        self.b = _matrix(call, s, String("B"))
        self.reach = -1
        self.gamma = -1
        self.weighed = -1
        self.h = -1
        self.g = -1
        self.u_low = -1
        self.u_high = -1
        self.x_low = -1
        self.x_high = -1
        self.pull = -1
        var q = _matrix(call, s, String("Q"))
        var r = _matrix(call, s, String("R"))
        var x0 = s.arg(String("x0"))
        if self.a < 0 or self.b < 0 or q < 0 or r < 0 or x0 < 0 or self.T < 1:
            return
        self.n = s.p.dim(self.a, 0)
        self.m = s.p.dim(self.b, 1)
        var T = self.T
        var last = _matrix(call, s, String("P"))
        if last < 0:
            last = q
        q = _halved(s, q)
        last = _halved(s, last)
        self.pull = _halved(s, r)
        # the response, stage by stage: Phi_t = A Phi_(t-1), Gamma_t = [A Gamma_(t-1), B]
        var phis = List[Int]()
        var gammas = List[Int]()
        var weights = List[Int]()
        var phi = self.a
        var gamma = self.b
        for t in range(T):  # small-loop(the horizon's stages: a few nodes each)
            if t > 0:
                phi = s.p.matmul(self.a, phi)
                gamma = s.p.join([s.p.matmul(self.a, gamma), self.b], 1)
            phis.append(s.p.transpose(phi))
            var line = s.p.pad(gamma, 1, 0, (T - 1 - t) * self.m)
            gammas.append(line)
            weights.append(s.p.matmul(last if t == T - 1 else q, line))
        self.reach = s.p.join(phis, 1)
        self.gamma = s.p.join(gammas, 0)
        self.weighed = s.p.join(weights, 0)
        var stages = s.p.reshape(s.p.pattern(T, RULE_EQ), [T, 1, T, 1])
        var each = s.p.reshape(self.pull, [1, self.m, 1, self.m])
        var control = s.p.reshape(s.p.mul(stages, each), [T * self.m, T * self.m])
        self.h = s.p.add(s.p.matmul(s.p.transpose(self.gamma), self.weighed), control)
        var parts = List[Int]()
        if self.by_u:
            parts.append(s.p.pattern(T * self.m, RULE_EQ))
            self.u_low = _bound(call, s, String("u_lower"), T, self.m, -_FAR)
            self.u_high = _bound(call, s, String("u_upper"), T, self.m, _FAR)
        if self.by_x:
            parts.append(self.gamma)
            self.x_low = _bound(call, s, String("x_lower"), T, self.n, -_FAR)
            self.x_high = _bound(call, s, String("x_upper"), T, self.n, _FAR)
        if len(parts) > 0:
            self.g = s.p.join(parts, 0)
            self.rows = s.p.dim(self.g, 0)
        self.problems = s.p.dim(x0, 0) if s.p.rank(x0) == 2 else 1


def _bound(call: RuleCall, mut s: RuleStatement, name: String, T: Int, each: Int, none: Float32) raises -> Int:
    """A bound of every stage as one row, (1, T each)."""
    var v = _argument(call, s, name)
    if v < 0:
        return s.p.full([1, T * each], none)
    var laid = s.p.mul(s.p.full([T, each], Float32(1)), v)
    return s.p.reshape(laid, [1, T * each])


def _reference(call: RuleCall, mut s: RuleStatement, name: String, first: Int, T: Int, each: Int) raises -> Int:
    """The references of T times from `first` on as one row, (1, T each), the last one held; -1: none was given."""
    var v = _argument(call, s, name)
    if v < 0:
        return -1
    if s.p.rank(v) < 2:
        return s.p.reshape(s.p.mul(s.p.full([T, each], Float32(1)), v), [1, T * each])
    var rows = s.p.dim(v, 0)
    var start = min(first, rows - 1)
    var own = min(T, rows - start)
    var made = s.p.narrow(v, 0, start, own)
    if own < T:
        var held = s.p.mul(s.p.full([T - own, each], Float32(1)), s.p.narrow(v, 0, rows - 1, 1))
        made = s.p.join([made, held], 0)
    return s.p.reshape(made, [1, T * each])


def _planned(call: RuleCall, mut s: RuleStatement, z: _Horizon, x: Int, step: Int, y: Int, polish: Int, mut free: Int, mut pushes: Int) raises -> Int:
    """The controls (problems, T m) of the plans from the states x (problems, n): the equations the active bounds make, solved (module note).
    `y` and `polish` the solver's record; `free` the states the plans would reach without a control; `pushes` the multipliers (problems, rows),
    where there are bounds."""
    var B = z.problems
    var C = z.T * z.m
    free = s.p.matmul(x, z.reach)
    var off = free
    var wanted = _reference(call, s, String("x_ref"), step + 1, z.T, z.n)
    if wanted >= 0:
        off = s.p.sub(free, wanted)
    var q = s.p.matmul(off, z.weighed)
    var rest = _reference(call, s, String("u_ref"), step, z.T, z.m)
    if rest >= 0:
        var pulled = s.p.matmul(s.p.reshape(rest, [z.T, z.m]), z.pull)
        q = s.p.sub(q, s.p.reshape(pulled, [1, C]))
    var less = s.p.scale(q, Float32(-1))
    if z.rows == 0:
        return s.p.transpose(_solve(s, z.h, s.p.transpose(less)))
    var R = z.rows
    var ones = s.p.full([B, 1], Float32(1))
    var lows = List[Int]()
    var highs = List[Int]()
    if z.by_u:
        lows.append(s.p.mul(ones, z.u_low))
        highs.append(s.p.mul(ones, z.u_high))
    if z.by_x:
        lows.append(s.p.sub(z.x_low, free))
        highs.append(s.p.sub(z.x_high, free))
    var low = s.p.join(lows, 1)
    var high = s.p.join(highs, 1)
    var names: List[String] = [String("y"), String("l"), String("u"), String("p")]
    var given: List[Int] = [y, low, high, polish]
    s.refuse(s.formula(String("lt(p,1)"), [String("p")], [polish]),
             String("a plan was not solved, or its solver could not record which bounds are active (polish below 1)"))
    var active = s.hold(s.formula(String("where(eq(l,u),1,where(eq(p,1),where(eq(y,0),0,1),0))"), names, given))
    names.append(String("d"))
    given.append(active)
    var side = s.formula(String("where(gt(d,0),where(lt(y,0),l,u),0)"), names, given)
    # [[H, (d G)'], [d G, diag(1 - d)]] [u; the multipliers] = [-q; the active sides], a system a problem
    var kept = s.p.mul(s.p.reshape(z.g, [1, R, C]), s.p.reshape(active, [B, R, 1]))
    var idle = s.p.sub(s.p.full([B, R], Float32(1)), active)
    var unit = s.p.mul(s.p.reshape(s.p.pattern(R, RULE_EQ), [1, R, R]), s.p.reshape(idle, [B, 1, R]))
    var hessian = s.p.mul(s.p.full([B, 1, 1], Float32(1)), s.p.reshape(z.h, [1, C, C]))
    var above = s.p.join([hessian, s.p.transpose(kept)], 2)
    var below = s.p.join([kept, unit], 2)
    var system = s.p.join([above, below], 1)
    var right = s.p.reshape(s.p.join([less, side], 1), [B, C + R, 1])
    if B == 1:
        system = s.p.reshape(system, [C + R, C + R])
        right = s.p.reshape(right, [C + R, 1])
    var both = s.p.reshape(_solve(s, system, right), [B, C + R])
    pushes = s.p.mul(s.p.narrow(both, 1, C, R), active)  # (the row of a bound that is not active says 0 = 0)
    return s.p.narrow(both, 1, 0, C)


def _record(mut s: RuleStatement, z: _Horizon, step: Int, mut y: Int, mut polish: Int) raises:
    """The multipliers (problems, rows) and the solver's words (problems, 1) of a step of the loop."""
    if z.rows == 0:
        return
    var each = z.problems * z.rows
    var flat = s.p.line(s.others[0])
    y = s.p.reshape(s.p.narrow(flat, 0, step * each, each), [z.problems, z.rows])
    var words = s.p.line(s.others[1])
    polish = s.p.reshape(s.p.narrow(words, 0, step * z.problems, z.problems), [z.problems, 1])


def _linear_mpc(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.output > 3:
        return -1
    var z = _Horizon(call, s)
    if call.output == 3 and z.rows < 1:
        return -1
    if z.problems < 1 or (z.rows > 0 and len(s.others) != 2):
        return -1
    var x = s.p.reshape(s.arg(String("x0")), [z.problems, z.n])
    var y = -1
    var polish = -1
    _record(s, z, 0, y, polish)
    var free = -1
    var pushes = -1
    var u = _planned(call, s, z, x, 0, y, polish, free, pushes)
    var made = u
    if call.output == 3:
        made = pushes
    elif call.output == 0:
        made = s.p.narrow(u, 1, 0, z.m)
    elif call.output == 2:
        var states = s.p.add(free, s.p.matmul(u, s.p.transpose(z.gamma)))
        made = s.p.join([x, states], 1)
    stated_checked(s, made, s.answer, "0.001")
    return made


def _linear_loop(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.output > 2:
        return -1
    var z = _Horizon(call, s)
    var steps = call.whole("n_steps", 0)
    if call.output == 2 and z.rows < 1:
        return -1
    if z.problems < 1 or steps < 1 or (z.rows > 0 and len(s.others) != 2):
        return -1
    var x = s.p.reshape(s.arg(String("x0")), [z.problems, z.n])
    var turned_a = s.p.transpose(z.a)
    var turned_b = s.p.transpose(z.b)
    var states: List[Int] = [x]
    var controls = List[Int]()
    var multipliers = List[Int]()
    for step in range(steps):  # small-loop(the closed loop's steps: a system each)
        var y = -1
        var polish = -1
        _record(s, z, step, y, polish)
        var free = -1
        var pushes = -1
        var u = s.p.narrow(_planned(call, s, z, x, step, y, polish, free, pushes), 1, 0, z.m)
        x = s.p.add(s.p.matmul(x, turned_a), s.p.matmul(u, turned_b))
        states.append(x)
        controls.append(u)
        multipliers.append(pushes)
    var made: Int
    if call.output == 2:  # (a step behind another, before the problems)
        made = s.p.join(multipliers, 0)
    else:
        made = s.p.join(states, 1) if call.output == 0 else s.p.join(controls, 1)
    stated_checked(s, made, s.answer, "0.001")
    return made


# ---------------------------------------------------------------- the trajectory


def _passed_over(name: String) -> Bool:
    """What the gradient's function does not take, or is given by the rule."""
    return name == "full_output" or name == "last_plan" or name == "device" or name == "numeric_mode"


def _trajectory(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """One call of the gradient's function with the node's own arguments (module note). False: none for these arguments."""
    var loop = rule == _MPC_SIMULATE
    var of_x = call.output == (2 if rule == _MPC_STEP else 0)
    var of_u = call.output == (3 if rule == _MPC_STEP else 1)
    var of_first = rule == _MPC_STEP and call.output == 0
    var of_cost = not loop and call.output == (4 if rule == _MPC_STEP else 2)
    if not (of_x or of_u or of_first or of_cost):
        return False
    var allowed: List[String] = ["x0", "u_init", "args", "u_lower", "u_upper", "last_plan", "x_init"]
    var x_at = call.array("x0")
    var u_at = call.array("u_init")
    if x_at < 0 or u_at < 0 or not rule_named_only(call, allowed):
        return False
    var args_at = call.array("args")
    var low_at = call.array("u_lower")
    var high_at = call.array("u_upper")
    if not (r.wants(x_at) or r.wants(args_at) or r.wants(low_at) or r.wants(high_at)):
        return True  # (a start alone asks for a gradient: refused by its name)
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    # the extents of the two gradients: the answers' own
    var start = call.in_shapes[u_at].dims()
    var m = start[len(start) - 1]
    var state = call.in_shapes[x_at].dims()
    var stages = call.whole("n_steps", 0) if loop else start[len(start) - 2]
    if stages < 1:
        return False
    var x_dims = List[Int]()
    var u_dims = List[Int]()
    if len(state) == 2:
        x_dims.append(state[0])
        u_dims.append(state[0])
    x_dims.append(stages + 1)
    x_dims.append(state[len(state) - 1])
    u_dims.append(stages)
    u_dims.append(m)
    var members = String("")
    var kept = List[Int]()  # the tensors handed on, in the order of the call's inputs
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        if _passed_over(name) or ((name == "u_init" or name == "x_init") and not loop):
            continue
        var at = json_item(doc, root, k)
        if json_kind(doc, at) == JSON_OBJECT:
            if json_member(doc, at, "@value") >= 0:
                return False  # (a setting given as a tensor)
            if json_member(doc, at, "@input") >= 0:
                var which = call.array(name)
                if which < 0 or call.in_ids[which]:
                    return False
                members += rule_mark(name, len(kept)) + ", "
                kept.append(r.keep_input(which))
                continue
        var bytes = List[UInt8]()
        json_write(doc, at, bytes)
        members += String("\"") + name + "\": " + String(from_utf8=Span(bytes)) + ", "
    if not loop:  # (the plan itself is where its gradient starts)
        members += rule_mark(String("u_init"), len(kept)) + ", "
        kept.append(r.keep_answer() if of_u else r.keep_output(3 if rule == _MPC_STEP else 1, u_dims))
        if call.text("method", "ilqr") == "multiple_shooting":  # (lane S2: and its states, which that method starts from)
            members += rule_mark(String("x_init"), len(kept)) + ", "
            kept.append(r.keep_answer() if of_x else r.keep_output(2 if rule == _MPC_STEP else 0, x_dims))
    var given = r.gradient()
    ref p = r.backward
    var grad_x: Int
    var grad_u: Int
    if of_x or of_cost:
        grad_x = given if of_x else p.full(x_dims, Float32(0))
        grad_u = p.full(u_dims, Float32(0))
    else:
        grad_x = p.full(x_dims, Float32(0))
        grad_u = given
        if of_first:
            var first = u_dims.copy()
            first[len(first) - 2] = 1
            grad_u = p.pad(p.reshape(given, first), len(first) - 2, 0, stages - 1)
    members += rule_mark(String("grad_x"), len(kept)) + ", " + rule_mark(String("grad_u"), len(kept) + 1)
    kept.append(grad_x)
    kept.append(grad_u)
    if of_cost:
        members += ", " + rule_mark(String("grad_cost"), len(kept))
        kept.append(given)
    var bar = p.call(String("control.mpc_simulate_vjp") if loop else String("control.ilqr_vjp"), kept, members, state)
    var places: List[Int] = [args_at, low_at, high_at]  # the function's outputs 1, 2 and 3
    var bars = List[Int]()
    for k in range(3):  # small-loop(what may ask for a gradient beside x0)
        bars.append(r.backward.output(bar, 1 + k, call.in_shapes[places[k]].dims()) if r.wants(places[k]) else -1)
    r.give(x_at, bar)
    for k in range(3):  # small-loop(as above)
        if bars[k] >= 0:
            r.give(places[k], bars[k])
    r.refuse_answer(False, String("the plan is not finite, and has no derivative there"))
    return True


# ---------------------------------------------------------------- the family


def _known(name: String) -> Int:
    if not name.startswith(String(_PATH)):
        return -1
    var names: List[String] = [
        "lqr", "dlqr", "lqe", "dlqe", "ctrb", "obsv", "gram", "c2d", "series", "parallel", "feedback", "linear_mpc", "linear_mpc_simulate",
        "ilqr", "mpc_step", "mpc_simulate", "poles", "zeros", "margin", "minreal",
    ]
    for k in range(len(names)):  # small-loop(the family's functions)
        if name == String(_PATH) + names[k]:
            return CONTROL_FIRST + k
    return -1


struct ControlRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return _known(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= CONTROL_FIRST and rule <= _MINREAL

    @staticmethod
    def words(name: String) raises -> String:
        if not name.startswith(String(_PATH)):
            return String("")
        var rule = _known(name)
        if name.endswith("_vjp"):
            return String(". It is itself a gradient, and a second derivative of the plan is not offered")
        if rule == _ZEROS:
            return String(". Its rule serves the matrices of a system that has a finite zero, with respect to A, B, C and D")
        if rule == _LINEAR_MPC or rule == _LINEAR_LOOP:
            return String(". Its rule serves the controls, the states and the multipliers, in the matrices, x0, the bounds and the references; the "
                          + "solver's words have none")
        if rule >= _ILQR and rule <= _MPC_SIMULATE:
            return String(". Its rule serves the states, the controls and the plan's cost, in x0, args and the bounds; the controls a search starts "
                          + "from do not move its plan, and have none")
        if rule == _MINREAL:
            return String(". Its rule serves A, B, C and D of a system that is minimal already, and D of any; where states were taken out, those "
                          + "left are a choice of coordinates and how many there are is a rank: take the gradient of what the system does, in the "
                          + "system given")
        return String(". Its rule serves the matrices: gradients are with respect to whichever of A, B, C, D, Q, R, N, G, QN, RN, NN, A1, B1, C1, "
                      + "D1, A2, B2, C2 and D2 it takes")

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_PAIRS if rule <= _DLQE or rule == _POLES or rule == _ZEROS else 0

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        return FN_EXTENT_PAIRS if rule <= _DLQE or rule == _POLES or rule == _ZEROS else FN_EXTENT_NONE

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule < _ILQR or rule > _MPC_SIMULATE

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return _trajectory(rule, call, r, arguments)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == _MARGIN and call.output < 2:  # the frequency the margin stands at
            outputs.append(call.output + 2)
            dims.append(List[Int]())
        if rule <= _DLQE and (call.output == 0 or call.output == 2):
            var n = _order(call, String("A"))
            outputs.append(1)  # the equation's solution
            dims.append([n, n])
        if rule != _LINEAR_MPC and rule != _LINEAR_LOOP:
            return
        var state = call.array("x0")
        var by = call.array("B")
        if state < 0 or call.output > 3:
            return
        var T = call.whole("horizon", 0)
        var each = 0
        if _bounded(call, String("u_lower"), String("u_upper")):
            each += T * (call.in_shapes[by].d[1] if by >= 0 and call.in_shapes[by].ndim == 2 else 1)
        if _bounded(call, String("x_lower"), String("x_upper")):
            each += T * _order(call, String("A"))
        if each < 1:
            return
        var lead = List[Int]()
        if rule == _LINEAR_LOOP:
            lead.append(call.whole("n_steps", 0))
        if call.in_shapes[state].ndim == 2:
            lead.append(call.in_shapes[state].d[0])
        var first = 2 if rule == _LINEAR_LOOP else 3  # the multipliers, the status, the polish's words
        var wide = lead.copy()
        wide.append(each)
        outputs.append(first)
        dims.append(wide^)
        outputs.append(STATED_WHOLE + first + 2)
        dims.append(lead^)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == _LINEAR_MPC:
            return _linear_mpc(call, s)
        if rule == _LINEAR_LOOP:
            return _linear_loop(call, s)
        var made: Int
        if rule == _LQR or rule == _DLQR:
            made = _lqr(call, s, rule == _DLQR)
        elif rule == _LQE or rule == _DLQE:
            made = _lqe(call, s, rule == _DLQE)
        elif rule == _CTRB or rule == _OBSV:
            made = _krylov(call, s, rule == _OBSV)
        elif rule == _GRAM:
            made = _gram(call, s)
        elif rule == _C2D:
            made = _c2d(call, s)
        elif rule == _FEEDBACK:
            made = _feedback(call, s)
        elif rule == _POLES:
            made = _poles(call, s)
        elif rule == _ZEROS:
            made = _zeros(call, s)
        elif rule == _MARGIN:
            made = _margin(call, s)
            if made >= 0:
                stated_checked(s, made, s.answer)
        elif rule == _MINREAL:
            made = _as_given(call, s)
        else:
            made = _joined(call, s, rule == _SERIES)
        # (a matrix of the system that this answer does not move with has the gradient 0)
        return stated_beside(s, made) if made >= 0 else -1


def rule_rows_control(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of control's rules to one question of the rule door (module note)."""
    return rule_rows_of[ControlRules](operation, ask, made)
