# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The quadratic program of a Sequential description: layer code 106 (OptNet, Amos and Kolter, 2017). Each line of the input's last axis is the
linear cost p of a program whose quadratic cost and rows are the layer's weights, and becomes its solution:

    minimize x'Q x / 2 + p'x   subject to   G x <= h,  A x = b

  code  layer              arguments                                   weights
  106   quadratic_program  a0 the rows of G, a1 the rows of A, f the   L (n, n), A (a1, n) where a1 > 0, G (a0, n), z0 (n), s0 (a0)
                           number Q's diagonal gains

  Q = M M' + f I, M the identity and L's lower triangle: positive definite whatever L is, so the solution is one point
  b = A z0,  h = G z0 + s0^2: z0 meets every row whatever the weights are, so no weight a step can reach leaves a program without a solution

THE COST. Forward: a launch of Q, one of the rows' right sides, one of the programs, a thread each. Backward: the programs' gradients in their
data, a thread each, their sums over the programs, and a launch a weight. The solve and its gradient are mojolearn.cvxlayers' bodies
(autograd/nn_quadratic_ops.mojo). The words both work in, and the programs' gradients, are tape storage, made once a batch and reused by the next.

THE START, as OptNet's: z0 is 0 and s0 is 1; L is 0, so the first cost is that of the point nearest to -p; G and A are uniform in +-1 / sqrt(n).

A program whose numbers are not finite, or on the edge between two sets of active rows to the last bit, has NaN for a gradient, never a wrong one.
Host work here is shape metadata, once a recorded layer."""
from autograd.rankn import ShapeN
from autograd.tape import BackwardRules, Tape, Tensor
from autograd.nn_quadratic_ops import (
    OP_QPL_BACK_L, OP_QPL_BACK_ROWS, OP_QPL_BACK_S, OP_QPL_BACK_Z, OP_QPL_COST, OP_QPL_FOLD, OP_QPL_PULL, OP_QPL_SIDE, OP_QPL_SOLVE,
)
from checks.numerics import ftz, identical_div, identical_sqrt
from cvxlayers.words import (
    CvLayout, CvShape, FORM_MATRIX, PW_CONES, PW_FORM, PW_GIVEN, PW_JOIN, PW_L, PW_M, PW_MAXIT, PW_N, PW_SC, PW_SGX, PW_SS, PW_SX, PW_SY, PW_Z,
)
from sequence.exec_trait import Exec
from sequence.ops import FP, Args

comptime LAYER_QUADRATIC_PROGRAM = 106
#: the custom node's tag (autograd/model_blocks.mojo ModelRules)
comptime NN_QUADRATIC_TAG = 3422
comptime _ARGS = 6
#: cvxlayers' own default of max_iter
comptime _MAX_ITER = 50


def is_nn_quadratic(code: Int) -> Bool:
    return code == LAYER_QUADRATIC_PROGRAM


def _x(xargs: List[Int], i: Int, k: Int) -> Int:
    return xargs[_ARGS * i + k]


# ---------------------------------------------------------------- description
def nn_quadratic_shape(code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN, name: String) raises -> ShapeN:
    """Validate layer i; the output has the input's shape."""
    var what = name + " (QuadraticProgram)"
    var rows = _x(xargs, i, 0)
    var equations = _x(xargs, i, 1)
    if cur.cols() < 1:
        raise Error(what + ": the input's last axis, the variables, is empty")
    if rows < 1:
        raise Error(what + ": n_ineq must be at least 1")
    if equations < 0 or equations >= cur.cols():
        raise Error(what + ": n_eq must be 0 or more and below the number of variables, " + String(cur.cols()))
    if not (f > Float32(0)):
        raise Error(what + ": regularization must be above 0")
    return cur


def nn_quadratic_sizes(code: Int, xargs: List[Int], i: Int, cur: ShapeN) -> List[Int]:
    """L, A (where the layer has equations), G, z0, s0. A stands right before G: the program's rows are one array."""
    var sizes = List[Int]()
    if code == LAYER_QUADRATIC_PROGRAM:
        var n = cur.cols()
        sizes.append(n * n)
        if _x(xargs, i, 1) > 0:
            sizes.append(_x(xargs, i, 1) * n)
        sizes.append(_x(xargs, i, 0) * n)
        sizes.append(n)
        sizes.append(_x(xargs, i, 0))
    return sizes^


def nn_quadratic_names(code: Int, xargs: List[Int], i: Int) -> List[String]:
    """The names of nn_quadratic_sizes' tensors."""
    var names = List[String]()
    if code == LAYER_QUADRATIC_PROGRAM:
        names.append(".L")
        if _x(xargs, i, 1) > 0:
            names.append(".A")
        names.append(".G")
        names.append(".z0")
        names.append(".s0")
    return names^


def nn_quadratic_bounds(code: Int, xargs: List[Int], i: Int, cur: ShapeN) -> List[Float32]:
    """THE START (module note): a number c below 0 stands for the constant -c - 1."""
    var bounds = List[Float32]()
    if code == LAYER_QUADRATIC_PROGRAM:
        var wide = ftz(identical_div(Float32(1), ftz(identical_sqrt(Float32(cur.cols())))))
        bounds.append(Float32(-1))
        if _x(xargs, i, 1) > 0:
            bounds.append(wide)
        bounds.append(wide)
        bounds.append(Float32(-1))
        bounds.append(Float32(-2))
    return bounds^


def nn_quadratic_dims(code: Int, xargs: List[Int], i: Int, cur: ShapeN, slot: Int) -> List[Int]:
    """The shape of tensor `slot`, the same in every layout."""
    var dims = List[Int]()
    if code == LAYER_QUADRATIC_PROGRAM:
        var equations = _x(xargs, i, 1)
        var which = slot if equations > 0 or slot == 0 else slot + 1
        if which == 0:
            dims.append(cur.cols())
        elif which == 1:
            dims.append(equations)
        elif which == 2 or which == 4:
            dims.append(_x(xargs, i, 0))
        if which < 4:
            dims.append(cur.cols())
    return dims^


# ---------------------------------------------------------------- forward
def _plan(n: Int, rows: Int, equations: Int) -> List[Int]:
    """The plan of the solve and of its gradient (cvxlayers/words.mojo): one set of weights for every program, a cost a program."""
    var m = rows + equations
    var words = List[Int](length=PW_CONES + 1 + m, fill=0)
    words[PW_N] = n
    words[PW_Z] = equations
    words[PW_L] = rows
    words[PW_M] = m
    words[PW_FORM] = FORM_MATRIX
    words[PW_MAXIT] = _MAX_ITER
    words[PW_JOIN] = 1
    words[PW_SC] = n
    words[PW_SX] = n
    words[PW_SY] = m
    words[PW_SS] = m
    words[PW_SGX] = n
    words[PW_GIVEN] = 1 | 8  # the gradient in x, and Q
    words[PW_CONES] = m
    for k in range(m):  # small-loop(the plan's words, once a batch)
        words[PW_CONES + 1 + k] = k - equations if k >= equations else -1
    return words^


def nn_quadratic_forward[E: Exec](
    mut tape: Tape, mut ex: E, code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN, P: FP, Gr: FP, off: Int, h: Tensor, train: Bool,
) raises -> Tensor:
    """Record layer i on h ((B,) + cur)."""
    if code != LAYER_QUADRATIC_PROGRAM:
        raise Error("model: unknown program layer code " + String(code))
    var n = cur.cols()
    var rows = _x(xargs, i, 0)
    var equations = _x(xargs, i, 1)
    var m = rows + equations
    var shape = tape.shape_of(h)
    var count = shape.count()
    var problems = count // n
    var L = P.unsafe_offset(off)
    var W = L.unsafe_offset(n * n)
    var z0 = W.unsafe_offset(m * n)
    var s0 = z0.unsafe_offset(n)
    var g = CvShape(n, equations, rows, 0, m)
    var per = CvLayout(g, False).total
    var words = per
    if train:
        words = max(per, CvLayout(g, True).total)
    var cost = Args()
    cost.p0 = L
    cost.p1 = tape.reserve(ex, n * n)
    cost.i0 = n
    cost.f0 = f
    ex.launch[OP_QPL_COST](cost, n * n)
    var side = Args()
    side.p0 = W
    side.p1 = z0
    side.p2 = s0
    side.p3 = tape.reserve(ex, m)
    side.i0 = n
    side.i1 = equations
    ex.launch[OP_QPL_SIDE](side, m)
    var a = Args()
    a.p0 = cost.p1
    a.p1 = tape.value_of(ex, h)
    a.p2 = W
    a.p3 = side.p3
    a.p4 = tape.descriptor(ex, _plan(n, rows, equations))
    a.p5 = tape.reserve(ex, 2 * words * problems)
    a.p6 = tape.reserve(ex, count)
    a.p7 = tape.reserve(ex, m * problems)
    a.p8 = tape.reserve(ex, m * problems)
    a.p9 = tape.reserve(ex, 4 * problems)
    a.i2 = problems
    a.i3 = per
    ex.launch[OP_QPL_SOLVE](a, problems)
    if not train:
        return tape.variable_nd(ex, a.p6, shape, False)
    # what the backward reads and where it works: one buffer of a program's gradients in the rows (m n), in Q (n n), and their sums behind them;
    # another of those in the sides, a status a program, and their sums
    var numbers = (m + n) * n
    var saved = Args()
    saved.p0 = a.p0
    saved.p1 = a.p2
    saved.p2 = a.p4
    saved.p3 = a.p5
    saved.p4 = a.p7
    saved.p5 = a.p8
    saved.p6 = tape.reserve(ex, numbers * (problems + 1))
    saved.p7 = tape.reserve(ex, (m + 1) * problems + m)
    saved.i0 = n
    saved.i1 = m
    saved.i2 = problems
    saved.i3 = CvLayout(g, True).total
    saved.i4 = equations
    var Gl = Gr.unsafe_offset(off)
    var Gw = Gl.unsafe_offset(n * n)
    var inputs: List[Tensor] = [h, tape.variable_into(ex, L, Gl, n, n)]
    if equations > 0:
        inputs.append(tape.variable_into(ex, W, Gw, equations, n))
    inputs.append(tape.variable_into(ex, W.unsafe_offset(equations * n), Gw.unsafe_offset(equations * n), rows, n))
    inputs.append(tape.variable_into(ex, z0, Gw.unsafe_offset(m * n), 1, n))
    inputs.append(tape.variable_into(ex, s0, Gw.unsafe_offset((m + 1) * n), 1, rows))
    return tape.custom_nd(ex, inputs, a.p6, shape, NN_QUADRATIC_TAG, saved)


# ---------------------------------------------------------------- backward
@fieldwise_init
struct NnQuadraticRules(BackwardRules, ImplicitlyCopyable, Movable):
    """The backward of the layer's node: every launch writes every word of its destination."""

    @staticmethod
    def owns(tag: Int) -> Bool:
        return tag == NN_QUADRATIC_TAG

    def supports(self, tag: Int) -> Bool:
        return tag == NN_QUADRATIC_TAG

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return False

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return False

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag != NN_QUADRATIC_TAG:
            raise Error("nn_quadratic rules: unknown tag")
        var n = saved.i0
        var m = saved.i1
        var problems = saved.i2
        var equations = saved.i4
        var last = len(inputs) - 1  # s0; z0 stands before it
        var numbers = m * n
        var by_q = saved.p6.unsafe_offset(numbers * problems)
        var sums = by_q.unsafe_offset(n * n * problems)  # the rows', then Q's
        var side_sums = saved.p7.unsafe_offset((m + 1) * problems)
        var a = Args()
        a.p0 = saved.p0
        a.p1 = saved.p1
        a.p2 = saved.p2
        a.p3 = output
        a.p4 = saved.p4
        a.p5 = saved.p5
        a.p6 = upstream
        a.p7 = saved.p3
        a.p8 = saved.p6
        a.p9 = saved.p7
        a.p10 = gradients[0]
        a.p11 = by_q
        a.i1 = m
        a.i2 = problems
        a.i3 = saved.i3
        ex.launch[OP_QPL_PULL](a, problems)
        self._fold(ex, saved.p6, sums, numbers, problems)
        self._fold(ex, by_q, sums.unsafe_offset(numbers), n * n, problems)
        self._fold(ex, saved.p7, side_sums, m, problems)
        var l = Args()
        l.p0 = sums.unsafe_offset(numbers)
        l.p1 = inputs[1]
        l.p2 = gradients[1]
        l.i0 = n
        ex.launch[OP_QPL_BACK_L](l, n * n)
        var w = Args()
        w.p0 = sums
        w.p1 = side_sums
        w.p2 = inputs[last - 1]
        w.i0 = n
        if equations > 0:
            w.p3 = gradients[2]
            ex.launch[OP_QPL_BACK_ROWS](w, equations * n)
        w.p3 = gradients[last - 2]
        w.i1 = equations
        ex.launch[OP_QPL_BACK_ROWS](w, (m - equations) * n)
        var z = Args()
        z.p0 = saved.p1
        z.p1 = side_sums
        z.p2 = gradients[last - 1]
        z.i0 = n
        z.i1 = m
        ex.launch[OP_QPL_BACK_Z](z, n)
        var s = Args()
        s.p0 = inputs[last]
        s.p1 = side_sums
        s.p2 = gradients[last]
        s.i1 = equations
        ex.launch[OP_QPL_BACK_S](s, m - equations)

    def _fold[E: Exec](self, mut ex: E, src: FP, dst: FP, numbers: Int, problems: Int) raises:
        """The sums over the programs of the `numbers` each has."""
        var a = Args()
        a.p0 = src
        a.p1 = dst
        a.i0 = numbers
        a.i1 = problems
        ex.launch[OP_QPL_FOLD](a, numbers)
