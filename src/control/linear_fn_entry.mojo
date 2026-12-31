# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LINEAR CONTROL behind the C interface (lane w1296): the table "mojolearn.control.linear.v1" (core/schema/functions/control.json), with
python-control's names over the matrices of the systems.

  1 lqr, 2 dlqr       the regulator u = -K x of least quadratic cost, of dx/dt = A x + B u and of x' = A x + B u
  3 lqe, 4 dlqe       the steady Kalman filter's gain, by the dual regulator
  5 ctrb, 6 obsv      the controllability and observability matrices            7 gram    the gramians, or their factors
  8 c2d               a continuous system sampled
  9 series, 10 parallel, 11 feedback      two systems as one                    12 poles, 13 zeros
 14 linear_mpc        a constrained plan (control/horizon.mojo)                 15 linear_mpc_simulate   the closed loop of such plans

THE REQUEST (LIN_FN_ADDRESSES, _INTS, _FLOATS): address 1 the column's linear algebra table (the route row fills it); array k at address
2 + k, its rank int k, its extents from int 16 + 8 k, its dtype word int 112 + k. Ints 124 gram's type (0 'c', 1 'o', 2 'cf', 3 'of'), 125 c2d's
method, 126 whether t is given, 127 t, 128 whether dt is given, 129 the horizon, 130 n_steps, 131 max_iter. Floats 0 sign, 1 dt or Ts, 2
prewarp_frequency (0: none), 3 eps.
  arrays  1 to 4: A B Q R N; A G C QN RN NN    5 to 13: A B C D, and the second system's four from 4 on
          14, 15: A B Q R x0 P u_lower u_upper x_lower x_upper x_ref u_ref

A number stands for a 1 x 1 matrix, and a vector for B's one column or C's one row. An array lent on the device is read there and the answers of
such a call stay there. WHAT COMES HOME: the eigenvalues where a function decides by them (a gramian's system must be stable; which of a
pencil's are zeros of the system). Python-free; no state; each function of this file once per call."""
from checks.numerics import _nd_inf
from control.answers import ControlAnswers
from control.horizon import HW_A, HW_B, HW_CU, HW_CX, HW_P, HW_PLAN, HW_Q, HW_R, HW_UHI, HW_ULO, HW_UR, HW_X, HW_X0, HW_XHI, HW_XLO, HW_XR, HorizonAsk, HorizonRun
from control.linear_run import LinearRun
from core.d64_words import dv, dw
from core.device_write import on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_floats, f5_ints, f5_rank_shape, f5_shape_text, f5_singles
from core.member_dtypes import MEMBER_C64
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.special_elem_d64 import sx_sincos

comptime LIN_FN_ABI = "mojolearn.control.linear.v1"
comptime LIN_FN_LQR = 1
comptime LIN_FN_DLQR = 2
comptime LIN_FN_LQE = 3
comptime LIN_FN_DLQE = 4
comptime LIN_FN_CTRB = 5
comptime LIN_FN_OBSV = 6
comptime LIN_FN_GRAM = 7
comptime LIN_FN_C2D = 8
comptime LIN_FN_SERIES = 9
comptime LIN_FN_PARALLEL = 10
comptime LIN_FN_FEEDBACK = 11
comptime LIN_FN_POLES = 12
comptime LIN_FN_ZEROS = 13
comptime LIN_FN_MPC = 14
comptime LIN_FN_MPC_SIMULATE = 15
comptime LIN_FN_OPERATION_COUNT = 16  # one past the highest code
comptime LIN_FN_OPERATIONS = "1 lqr -;2 dlqr -;3 lqe -;4 dlqe -;5 ctrb -;6 obsv -;7 gram -;8 c2d -;9 series -;10 parallel -;11 feedback -;12 poles -;13 zeros -;14 linear_mpc -;15 linear_mpc_simulate -"
comptime LIN_FN_ADDRESSES = 14
comptime LIN_FN_INTS = 132
comptime LIN_FN_FLOATS = 4

comptime _ARRAYS = 12
comptime _I_EXTENTS = 16
comptime _I_DTYPE = 112
comptime _I_TYPE = 124
comptime _I_METHOD = 125
comptime _I_T_GIVEN = 126
comptime _I_T = 127
comptime _I_DT_GIVEN = 128
comptime _I_HORIZON = 129
comptime _I_STEPS = 130
comptime _I_TURNS = 131

comptime C2D_ZOH = 0
comptime C2D_BILINEAR = 1
comptime C2D_EULER = 2


struct _Call(Movable):
    """The request, and the call's matrices and answers."""

    var a: F5IntPtr
    var q: F5IntPtr
    var f: F5FloatPtr
    var run: LinearRun
    var made: ControlAnswers
    var where: String

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, var where: String) raises:
        self.a = a
        self.q = q
        self.f = f
        self.where = where^
        var lent = False
        for k in range(_ARRAYS):  # small-loop(the call's arrays)
            lent = lent or (a[unsafe_offset=2 + k] != 0 and on_device(q[unsafe_offset=_I_DTYPE + k]))
        self.made = ControlAnswers(lent)
        self.run = LinearRun(a)

    def given(self, k: Int) -> Bool:
        return self.a[unsafe_offset=2 + k] != 0

    def there(self, k: Int) -> Bool:
        return on_device(self.q[unsafe_offset=_I_DTYPE + k])

    def shape(self, k: Int) raises -> List[Int]:
        return f5_rank_shape(self.q, k, _I_EXTENTS + 8 * k)

    def wrong(self, name: String, wanted: String, k: Int) raises -> Error:
        return Error("ValueError: " + self.where + ": " + name + " must be " + wanted + ", got shape " + f5_shape_text(self.shape(k)))

    def extents(self, k: Int, name: String, column: Bool = True) raises -> List[Int]:
        """[rows, columns] of matrix argument k: of a vector one column (`column`) or one row, of a number 1 x 1."""
        if not self.given(k):
            raise Error("TypeError: " + self.where + ": " + name + " is required")
        var shape = self.shape(k)
        if len(shape) > 2:
            raise self.wrong(name, "a matrix", k)
        if len(shape) == 0:
            return [1, 1]
        if len(shape) == 1:
            var line: List[Int] = [shape[0], 1]
            if not column:
                line = [1, shape[0]]
            shape = line^
        if shape[0] < 1 or shape[1] < 1:
            raise self.wrong(name, "a matrix with a row and a column at least", k)
        return shape^

    def matrix(mut self, k: Int, name: String, rows: Int, cols: Int, column: Bool = True) raises -> Int:
        """Matrix argument k, which has these extents."""
        var own = self.extents(k, name, column)
        if own[0] != rows or own[1] != cols:
            raise self.wrong(name, "(" + String(rows) + ", " + String(cols) + ")", k)
        return self.run.matrix(self.a[unsafe_offset=2 + k], self.there(k), rows, cols)

    def square(self, k: Int, name: String) raises -> Int:
        """The order of a square matrix argument."""
        var own = self.extents(k, name)
        if own[0] != own[1]:
            raise self.wrong(name, "square", k)
        return own[0]

    def give(mut self, name: String, m: Int, shape: List[Int]) raises:
        """The matrix m as float32 answer `name`."""
        var at = self.made.add(name, shape)
        self.run.give(m, at, self.made.there)

    def give_matrix(mut self, name: String, m: Int) raises:
        self.give(name, m, [self.run.kit.r(m), self.run.kit.c(m)])

    def give_pairs(mut self, name: String, m: Int) raises:
        """The (n, 2) matrix m as n complex64 numbers."""
        var at = self.made.add(name, [self.run.kit.r(m)], MEMBER_C64, 8)
        self.run.give(m, at, self.made.there)

    def end(mut self, result: Int) raises:
        self.made.mint(List[String](), result)


# ---------------------------------------------------------------- the regulator and the filter


def _regulator(mut c: _Call, a: Int, b: Int, q: Int, r: Int, s: Int, discrete: Bool) raises -> Tuple[Int, Int, Int]:
    """(K, X, the closed loop A - B K): X the stabilizing solution of the Riccati equation, K = R^-1 (B' X + S'), or of a discrete system
    (R + B' X B)^-1 (B' X A + S'). `s` -1: no cross weight."""
    var keys: List[String] = ["a", "b", "q", "r"]
    var given: List[Int] = [a, b, q, r]
    if s >= 0:
        keys.append("s")
        given.append(s)
    var n = c.run.kit.r(a)
    var x = c.run.function(String("linalg.solve_discrete_are" if discrete else "linalg.solve_continuous_are"), keys, given, String("x"), n, n)
    var lines = c.run.times(b, x, ta=True)  # B' X
    var weight = r
    if discrete:
        weight = c.run.plus(r, c.run.times(lines, b))
        lines = c.run.times(lines, a)
    if s >= 0:
        lines = c.run.plus(lines, c.run.kit.transpose(s))
    var gain = c.run.solved(weight, lines, c.where + ": the weight of the control is singular")
    var loop = c.run.less(a, c.run.times(b, gain))
    return (gain, x, loop)


def _lqr(mut c: _Call, discrete: Bool, result: Int) raises:
    var n = c.square(0, "A")
    var by = c.extents(1, "B")
    var m = by[1]
    var a = c.matrix(0, "A", n, n)
    var b = c.matrix(1, "B", n, m)
    var q = c.matrix(2, "Q", n, n)
    var r = c.matrix(3, "R", m, m)
    var s = c.matrix(4, "N", n, m) if c.given(4) else -1
    var made = _regulator(c, a, b, q, r, s, discrete)
    c.give_matrix("K", made[0])
    c.give_matrix("S", made[1])
    c.give_pairs("E", c.run.eigenvalues(made[2]))
    c.end(result)


def _lqe(mut c: _Call, discrete: Bool, result: Int) raises:
    """L of dx/dt = A x + B u + G w, y = C x + v: the regulator of (A', C') with the weights G QN G', RN and G NN, transposed."""
    var n = c.square(0, "A")
    var noise = c.extents(1, "G")
    var seen = c.extents(2, "C", False)
    var w = noise[1]
    var p = seen[0]
    var a = c.run.kit.transpose(c.matrix(0, "A", n, n))
    var g = c.matrix(1, "G", n, w)
    var b = c.run.kit.transpose(c.matrix(2, "C", p, n, False))
    var spread = c.run.times(g, c.matrix(3, "QN", w, w))
    var q = c.run.times(spread, g, tb=True)
    # (both halves of G QN G' word for word: the equation takes a symmetric weight)
    q = c.run.scaled(c.run.plus(q, c.run.kit.transpose(q)), 0.5)
    var r = c.matrix(4, "RN", p, p)
    var s = c.run.times(g, c.matrix(5, "NN", w, p)) if c.given(5) else -1
    var made = _regulator(c, a, b, q, r, s, discrete)
    c.give_matrix("L", c.run.kit.transpose(made[0]))
    c.give_matrix("P", made[1])
    c.give_pairs("E", c.run.eigenvalues(made[2]))
    c.end(result)


# ---------------------------------------------------------------- what a system's inputs reach


def _reached(mut c: _Call, a: Int, b: Int, blocks: Int) raises -> Int:
    """[B, A B, .., A^(blocks - 1) B]."""
    var whole = b
    var last = b
    for _ in range(1, blocks):  # driver-loop: over the powers of A, each a product with the one before
        last = c.run.times(a, last)
        whole = c.run.beside(whole, last)
    return whole


def _krylov(mut c: _Call, observed: Bool, result: Int) raises:
    """ctrb, and obsv, which is the transpose of the dual system's."""
    var n = c.square(0, "A")
    var blocks = n
    if c.q[unsafe_offset=_I_T_GIVEN] != 0:
        blocks = c.q[unsafe_offset=_I_T]
        if blocks < 1:
            raise Error("ValueError: " + c.where + ": t must be at least 1, got " + String(blocks))
    var a = c.matrix(0, "A", n, n)
    if observed:
        var own = c.extents(1, "C", False)
        var turned = c.run.kit.transpose(c.matrix(1, "C", own[0], n, False))
        var made = _reached(c, c.run.kit.transpose(a), turned, blocks)
        c.give_matrix("observability", c.run.kit.transpose(made))
    else:
        var own = c.extents(1, "B")
        var made = _reached(c, a, c.matrix(1, "B", n, own[1]), blocks)
        c.give_matrix("controllability", made)
    c.end(result)


def _gram(mut c: _Call, result: Int) raises:
    var kind = c.q[unsafe_offset=_I_TYPE]
    var observed = kind & 1 != 0
    var discrete = c.q[unsafe_offset=_I_DT_GIVEN] != 0
    if discrete and not (c.f[unsafe_offset=1] > 0.0):
        raise Error("ValueError: " + c.where + ": dt must be a positive number, or None for a continuous system, got " + String(c.f[unsafe_offset=1]))
    var n = c.square(0, "A")
    var a = c.matrix(0, "A", n, n)
    var b: Int
    if observed:
        var own = c.extents(2, "C", False)
        b = c.run.kit.transpose(c.matrix(2, "C", own[0], n, False))
        a = c.run.kit.transpose(a)
    else:
        var own = c.extents(1, "B")
        b = c.matrix(1, "B", n, own[1])
    # the eigenvalues come home: an unstable system has no gramian
    var values = c.run.eigenvalues(a)
    var words = c.run.kit.ptr(values)
    for k in range(n):  # small-loop(the system's poles)
        var re = Float64(words[unsafe_offset=2 * k])
        var im = Float64(words[unsafe_offset=2 * k + 1])
        var inside = re * re + im * im < 1.0 if discrete else re < 0.0
        if not inside:
            raise Error("ValueError: " + c.where + ": the system is not stable, so its gramian does not exist: it has the pole " + String(re)
                        + (" + " if im >= 0.0 else " - ") + String(abs(im)) + "j")
    var square = c.run.times(b, b, tb=True)
    var w: Int
    if discrete:
        w = c.run.function(String("linalg.solve_discrete_lyapunov"), [String("a"), String("q")], [a, square], String("x"), n, n)
    else:
        w = c.run.function(String("linalg.solve_continuous_lyapunov"), [String("a"), String("q")], [a, c.run.scaled(square, -1.0)], String("x"), n, n)
    w = c.run.scaled(c.run.plus(w, c.run.kit.transpose(w)), 0.5)
    if kind >= 2:
        w = c.run.function(String("linalg.cholesky"), [String("a")], [w], String("c"), n, n)
    c.give_matrix("gramian", w)
    c.end(result)


# ---------------------------------------------------------------- systems


struct _System(Copyable, Movable):
    """A system's four matrices on the kit, of n states, m inputs and p outputs (n 0: a gain, D alone)."""

    var a: Int
    var b: Int
    var c: Int
    var d: Int
    var n: Int
    var m: Int
    var p: Int

    def __init__(out self, a: Int, b: Int, c: Int, d: Int, n: Int, m: Int, p: Int):
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.n = n
        self.m = m
        self.p = p


def _system(mut c: _Call, first: Int, tail: String) raises -> _System:
    """The four matrices from argument `first` on, `tail` behind their names; D not given: zeros."""
    var n = c.square(first, "A" + tail)
    var into = c.extents(first + 1, "B" + tail)
    var out_of = c.extents(first + 2, "C" + tail, False)
    var m = into[1]
    var p = out_of[0]
    var a = c.matrix(first, "A" + tail, n, n)
    var b = c.matrix(first + 1, "B" + tail, n, m)
    var seen = c.matrix(first + 2, "C" + tail, p, n, False)
    var d = c.matrix(first + 3, "D" + tail, p, m, p != 1) if c.given(first + 3) else c.run.kit.zeros(p, m)
    return _System(a, b, seen, d, n, m, p)


def _give_system(mut c: _Call, a: Int, b: Int, seen: Int, d: Int, result: Int) raises:
    c.give_matrix("A", a)
    c.give_matrix("B", b)
    c.give_matrix("C", seen)
    c.give_matrix("D", d)
    c.end(result)


def _c2d(mut c: _Call, result: Int) raises:
    """The system sampled every Ts: its input held ('zoh', exact), or a rational approximation (I - alpha h A)^-1 (I + (1 - alpha) h A)."""
    var step = c.f[unsafe_offset=1]
    if not (step > 0.0) or not (step < Float64(_nd_inf())):
        raise Error("ValueError: " + c.where + ": Ts must be a positive finite number, got " + String(step))
    var method = c.q[unsafe_offset=_I_METHOD]
    var s = _system(c, 0, "")
    var warp = c.f[unsafe_offset=2]
    if warp != 0.0:
        if method != C2D_BILINEAR or not (warp > 0.0):
            raise Error("ValueError: " + c.where + ": prewarp_frequency is a positive frequency of method='bilinear'")
        var turned = sx_sincos(dw(warp * step / 2.0))
        step = 2.0 * (dv(turned[0]) / dv(turned[1])) / warp
        if not (step > 0.0):
            raise Error("ValueError: " + c.where + ": prewarp_frequency must be below the Nyquist frequency, pi / Ts")
    if method == C2D_ZOH:
        var top = c.run.scaled(c.run.beside(s.a, s.b), step)
        var whole = c.run.over(top, c.run.kit.zeros(s.m, s.n + s.m))
        var power = c.run.function(String("linalg.expm"), [String("A")], [whole], String("expm"), s.n + s.m, s.n + s.m)
        var lines = c.run.rows(power, 0, s.n)
        var a = c.run.kit.take_cols(lines, 0, s.n)
        var b = c.run.kit.take_cols(lines, s.n, s.n + s.m)
        _give_system(c, a, b, s.c, s.d, result)
        return
    var alpha = 0.5 if method == C2D_BILINEAR else (0.0 if method == C2D_EULER else 1.0)
    var eye = c.run.kit.eye(s.n, s.n)
    var left = c.run.less(eye, c.run.scaled(s.a, alpha * step))
    var right = c.run.beside(c.run.plus(eye, c.run.scaled(s.a, (1.0 - alpha) * step)), c.run.scaled(s.b, step))
    var words = c.where + ": 1 / (alpha Ts) is a pole of the system, where this method has no answer; take another Ts"
    var both = c.run.solved(left, right, words)
    var a = c.run.kit.take_cols(both, 0, s.n)
    var b = c.run.kit.take_cols(both, s.n, s.n + s.m)
    var seen = c.run.kit.transpose(c.run.solved(c.run.kit.transpose(left), c.run.kit.transpose(s.c), words))
    var d = c.run.plus(s.d, c.run.scaled(c.run.times(s.c, b), alpha))
    _give_system(c, a, b, seen, d, result)


def _corners(mut c: _Call, a: Int, b: Int, below: Int, d: Int) raises -> Int:
    """[[a, b], [below, d]]."""
    return c.run.over(c.run.beside(a, b), c.run.beside(below, d))


def _joined(mut c: _Call, operation: Int, result: Int) raises:
    """series: the first system's output is the second's input. parallel: one input, the outputs added."""
    var one = _system(c, 0, "1")
    var two = _system(c, 4, "2")
    var empty = c.run.kit.zeros(one.n, two.n)
    if operation == LIN_FN_SERIES:
        if one.p != two.m:
            raise Error("ValueError: " + c.where + ": the first system has " + String(one.p) + " outputs and the second " + String(two.m) + " inputs")
        _give_system(c, _corners(c, one.a, empty, c.run.times(two.b, one.c), two.a), c.run.over(one.b, c.run.times(two.b, one.d)),
                     c.run.beside(c.run.times(two.d, one.c), two.c), c.run.times(two.d, one.d), result)
        return
    if one.m != two.m or one.p != two.p:
        raise Error("ValueError: " + c.where + ": systems side by side have as many inputs and outputs each as the other")
    _give_system(c, _corners(c, one.a, empty, c.run.kit.zeros(two.n, one.n), two.a), c.run.over(one.b, two.b), c.run.beside(one.c, two.c),
                 c.run.plus(one.d, two.d), result)


def _feedback(mut c: _Call, result: Int) raises:
    """The first system with the second one from its output back to its input: u = r + sign y2. With F = I - sign D2 D1 and what F^-1 makes of D2 and C2."""
    var sign = c.f[unsafe_offset=0]
    if not (abs(sign) < Float64(_nd_inf())):
        raise Error("ValueError: " + c.where + ": sign must be a finite number, got " + String(sign))
    var one = _system(c, 0, "1")
    var gain = not c.given(4)
    var two: _System
    if gain:  # (the second system is a gain: D2, or the identity)
        if c.given(5) or c.given(6):
            raise Error("ValueError: " + c.where + ": B2 and C2 belong to a second system with an A2")
        if not c.given(7) and one.m != one.p:
            raise Error("ValueError: " + c.where + ": the output of " + String(one.p) + " numbers cannot return to an input of " + String(one.m)
                        + ": give the second system")
        var d = c.matrix(7, "D2", one.m, one.p, one.m != 1) if c.given(7) else c.run.kit.eye(one.m, one.p)
        two = _System(-1, -1, -1, d, 0, one.p, one.m)
    else:
        two = _system(c, 4, "2")
    if two.m != one.p or two.p != one.m:
        raise Error("ValueError: " + c.where + ": the second system takes the first one's " + String(one.p) + " outputs and answers its " + String(one.m)
                    + " inputs, got one of " + String(two.m) + " inputs and " + String(two.p) + " outputs")
    var eye_in = c.run.kit.eye(one.m, one.m)
    var eye_out = c.run.kit.eye(one.p, one.p)
    var f = c.run.less(eye_in, c.run.scaled(c.run.times(two.d, one.d), sign))
    var words = c.where + ": I - sign D2 D1 is singular: the loop is not well-posed"
    var back = c.run.solved(f, two.d if gain else c.run.beside(two.d, two.c), words)
    var ed = back if gain else c.run.kit.take_cols(back, 0, two.m)
    var t1 = c.run.plus(eye_out, c.run.scaled(c.run.times(one.d, ed), sign))
    var t2 = c.run.plus(eye_in, c.run.scaled(c.run.times(ed, one.d), sign))
    var a = c.run.plus(one.a, c.run.scaled(c.run.times(c.run.times(one.b, ed), one.c), sign))
    var b = c.run.times(one.b, t2)
    var seen = c.run.times(t1, one.c)
    var d = c.run.times(one.d, t2)
    if not gain:
        var ec = c.run.scaled(c.run.kit.take_cols(back, two.m, two.m + two.n), sign)
        a = _corners(c, a, c.run.times(one.b, ec), c.run.times(two.b, seen), c.run.plus(two.a, c.run.times(c.run.times(two.b, one.d), ec)))
        b = c.run.over(b, c.run.times(two.b, d))
        seen = c.run.beside(seen, c.run.times(one.d, ec))
    _give_system(c, a, b, seen, d, result)


def _zeros(mut c: _Call, result: Int) raises:
    """The finite eigenvalues of the pencil [[A, B], [C, D]] - z [[I, 0], [0, 0]]. How many there are is the data's, so they come home."""
    var s = _system(c, 0, "")
    if s.m != s.p:
        raise Error("ValueError: " + c.where + ": the zeros are served of a system with as many inputs as outputs, got " + String(s.m) + " and "
                    + String(s.p))
    var side = s.n + s.m
    var system = _corners(c, s.a, s.b, s.c, s.d)
    var mass = _corners(c, c.run.kit.eye(s.n, s.n), c.run.kit.zeros(s.n, s.m), c.run.kit.zeros(s.m, s.n), c.run.kit.zeros(s.m, s.m))
    var most = 1048576.0 * max(Float64(c.run.kit.onenorm(system)), 1.0)
    var values = c.run.function(String("linalg.eigvals"), [String("a"), String("b")], [system, mass], String("w"), side, 2)
    var words = c.run.kit.ptr(values)
    var kept = List[Float32]()
    for k in range(side):  # small-loop(the pencil's eigenvalues)
        var re = words[unsafe_offset=2 * k]
        var im = words[unsafe_offset=2 * k + 1]
        if Float64(abs(re)) <= most and Float64(abs(im)) <= most:  # (an infinity, a NaN and one at infinity but for rounding are none)
            kept.append(re)
            kept.append(im)
    var there = c.made.there
    c.made.there = False  # (a host field: module note)
    var at = c.made.add("zeros", [len(kept) // 2], MEMBER_C64, 8)
    c.made.there = there
    if len(kept) > 0:
        var dst = f5_singles(at)
        for k in range(len(kept)):  # PACK: the zeros
            dst[unsafe_offset=k] = kept[k]
    c.end(result)


# ---------------------------------------------------------------- model predictive control


def _bound(mut run: HorizonRun, c: _Call, k: Int, name: String, each: Int, place: Int, none: Float32) raises:
    """A bound of every stage; one that was not given is infinite."""
    var T = run.ask.horizon
    if not c.given(k):
        run.load_number(none, place, T * each)
        return
    var shape = c.shape(k)
    var count = f5_count(shape)
    if not (len(shape) == 0 or (len(shape) == 1 and (count == each or count == 1)) or (len(shape) == 2 and shape[0] == T and shape[1] == each)):
        raise c.wrong(name, "one number, (" + String(each) + ",), or a row a stage, (" + String(T) + ", " + String(each) + ")", k)
    run.load(c.a[unsafe_offset=2 + k], count, c.there(k), place, T * each)


def _rows_of(c: _Call, k: Int, name: String, each: Int) raises -> Int:
    """The rows of a reference: 1, or one a time."""
    if not c.given(k):
        return 1
    var shape = c.shape(k)
    if len(shape) == 2 and shape[1] == each and shape[0] >= 1:
        return shape[0]
    if len(shape) > 1 or (len(shape) == 1 and shape[0] != each and shape[0] != 1):
        raise c.wrong(name, "one number, (" + String(each) + ",), or a row a time, (times, " + String(each) + ")", k)
    return 1


def _linear_mpc(mut c: _Call, loops: Bool, result: Int) raises:
    var ask = HorizonAsk()
    ask.n = c.square(0, "A")
    ask.m = c.extents(1, "B")[1]
    if not c.given(4):
        raise Error("TypeError: " + c.where + ": x0 is required")
    var state = c.shape(4)
    if len(state) != 1 and len(state) != 2:
        raise c.wrong("x0", "one state, (n,), or a batch of them, (batch, n)", 4)
    var batch = len(state) == 2
    ask.problems = state[0] if batch else 1
    if state[len(state) - 1] != ask.n or ask.problems < 1:
        raise c.wrong("x0", "states of " + String(ask.n) + " numbers", 4)
    ask.horizon = c.q[unsafe_offset=_I_HORIZON]
    ask.steps = c.q[unsafe_offset=_I_STEPS] if loops else 1
    if ask.horizon < 1 or ask.steps < 1:
        raise Error("ValueError: " + c.where + ": " + ("horizon and n_steps" if loops else "horizon") + " must be at least 1")
    var turns = c.q[unsafe_offset=_I_TURNS]
    var eps = c.f[unsafe_offset=3]
    if turns < 1 or not (eps > 0.0):
        raise Error("ValueError: " + c.where + ": max_iter must be at least 1 and eps above 0")
    ask.by_u = c.given(6) or c.given(7)
    ask.by_x = c.given(8) or c.given(9)
    ask.x_rows = _rows_of(c, 10, "x_ref", ask.n)
    ask.u_rows = _rows_of(c, 11, "u_ref", ask.m)
    var B = ask.problems
    var T = ask.horizon
    var n = ask.n
    var m = ask.m
    var names: List[String] = ["A", "B", "Q", "R", "P"]
    var arrays: List[Int] = [0, 1, 2, 3, 5]
    var places: List[Int] = [HW_A, HW_B, HW_Q, HW_R, HW_P]
    var rows: List[Int] = [n, n, n, m, n]
    var cols: List[Int] = [n, m, n, m, n]
    var run = HorizonRun(ask)
    for k in range(5):  # small-loop(the five matrices)
        var which = arrays[k]
        if k == 4 and not c.given(which):
            which = 2  # (the last state weighs as the others)
        var own = c.extents(which, names[k])
        if own[0] != rows[k] or own[1] != cols[k]:
            raise c.wrong(names[k], "(" + String(rows[k]) + ", " + String(cols[k]) + ")", which)
        run.load(c.a[unsafe_offset=2 + which], rows[k] * cols[k], c.there(which), places[k], rows[k] * cols[k])
    run.load(c.a[unsafe_offset=6], B * n, c.there(4), HW_X0, B * n)
    if ask.by_u:
        _bound(run, c, 6, "u_lower", m, HW_ULO, -_nd_inf())
        _bound(run, c, 7, "u_upper", m, HW_UHI, _nd_inf())
    if ask.by_x:
        _bound(run, c, 8, "x_lower", n, HW_XLO, -_nd_inf())
        _bound(run, c, 9, "x_upper", n, HW_XHI, _nd_inf())
    if c.given(10):
        run.load(c.a[unsafe_offset=12], f5_count(c.shape(10)), c.there(10), HW_XR, ask.x_rows * n)
    else:
        run.load_number(Float32(0), HW_XR, n)
    if c.given(11):
        run.load(c.a[unsafe_offset=13], f5_count(c.shape(11)), c.there(11), HW_UR, ask.u_rows * m)
    else:
        run.load_number(Float32(0), HW_UR, m)
    run.open()
    var each = ask.rows()
    var lead = List[Int]()
    if batch:
        lead.append(B)
    var states = List[Int32]()
    var polish = List[Int32]()
    var there = c.made.there
    var told = List[String]()
    if loops:
        # the multipliers of each step's program are answered a step behind another, (steps, .., constraints): the closed loop's gradient reads them
        var duals = c.made.add("multipliers", _dims([ask.steps], lead, [each]))
        for step in range(ask.steps):  # driver-loop: over the closed loop's steps, each from the one before
            run.plan(step, eps, turns, duals + 4 * step * B * each, there, states, polish)
            run.keep(step)
        run.give(HW_CX, B * (ask.steps + 1) * n, c.made.add("x", _dims(lead, [ask.steps + 1], [n])), there)
        run.give(HW_CU, B * ask.steps * m, c.made.add("u", _dims(lead, [ask.steps], [m])), there)
    else:
        var duals = c.made.add("multipliers", _dims(lead, List[Int](), [each]))
        run.plan(0, eps, turns, duals, there, states, polish)
        run.keep(0)
        run.give(HW_CU, B * m, c.made.add("u0", _dims(lead, List[Int](), [m])), there)
        run.give(HW_PLAN, B * T * m, c.made.add("u", _dims(lead, [T], [m])), there)
        run.give(HW_X, B * (T + 1) * n, c.made.add("x", _dims(lead, [T + 1], [n])), there)
    var unsolved = 0
    for k in range(len(states)):  # PACK: the solver's words
        unsolved += 1 if Int(states[k]) != 1 else 0
    if unsolved > 0:
        told.append(c.where + ": " + String(unsolved) + " of " + String(len(states)) + " programs were not solved (status, as "
                    + "optimize.solve_qp's status_val: -3 no control keeps the bounds, -2 max_iter was reached); their controls are NaN or inexact")
    var course = List[Int]()  # (steps, batch), each where there is one
    if loops:
        course.append(ask.steps)
    c.made.counts("status", states, _dims(course, lead, List[Int]()))
    c.made.counts("polish", polish, _dims(course, lead, List[Int]()))
    c.made.mint(told, result)


def _dims(first: List[Int], second: List[Int], third: List[Int]) -> List[Int]:
    var made = first.copy()
    made.extend(second.copy())
    made.extend(third.copy())
    return made^


# ---------------------------------------------------------------- the entry


def _name_of(operation: Int) -> String:
    var names: List[String] = [
        "", "lqr", "dlqr", "lqe", "dlqe", "ctrb", "obsv", "gram", "c2d", "series", "parallel", "feedback", "poles", "zeros", "linear_mpc",
        "linear_mpc_simulate",
    ]
    return "mojolearn.control." + names[operation]


def _serve(operation: Int, mut c: _Call, result: Int) raises:
    if operation == LIN_FN_LQR or operation == LIN_FN_DLQR:
        _lqr(c, operation == LIN_FN_DLQR, result)
    elif operation == LIN_FN_LQE or operation == LIN_FN_DLQE:
        _lqe(c, operation == LIN_FN_DLQE, result)
    elif operation == LIN_FN_CTRB or operation == LIN_FN_OBSV:
        _krylov(c, operation == LIN_FN_OBSV, result)
    elif operation == LIN_FN_GRAM:
        _gram(c, result)
    elif operation == LIN_FN_C2D:
        _c2d(c, result)
    elif operation == LIN_FN_SERIES or operation == LIN_FN_PARALLEL:
        _joined(c, operation, result)
    elif operation == LIN_FN_FEEDBACK:
        _feedback(c, result)
    elif operation == LIN_FN_POLES:
        var n = c.square(0, "A")
        c.give_pairs("poles", c.run.eigenvalues(c.matrix(0, "A", n, n)))
        c.end(result)
    elif operation == LIN_FN_ZEROS:
        _zeros(c, result)
    else:
        _linear_mpc(c, operation == LIN_FN_MPC_SIMULATE, result)


def lin_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                    sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.control.linear.v1" (module note)."""
    try:
        if na != LIN_FN_ADDRESSES or np != LIN_FN_INTS or nf != LIN_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn control entry: the request layout differs")
        if operation < 1 or operation >= LIN_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn control entry: unknown operation " + String(operation))
        var c = _Call(f5_ints(aa), f5_ints(pp), f5_floats(ff), _name_of(operation))
        try:
            _serve(operation, c, result)
        finally:
            c.run.close()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
