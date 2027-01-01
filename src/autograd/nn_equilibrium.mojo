# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The root of a learned system as a layer of a Sequential description: layer code 107 (the deep equilibrium model, Bai, Kolter and Koltun, 2019).
Each line x of the input's last axis becomes the z with

    z = tanh(W z + x + b)

  code  layer         arguments                                      weights
  107   equilibrium   a0 the most iterations, f the tolerance         weight (n, n), bias (n)

THE SOLVE: Newton's method from z = 0, the step halved until the largest residual falls, settled where that residual is at most the tolerance
(autograd/nn_equilibrium_ops.mojo, 64-bit inside). REFUSED IN WORDS where a line did not settle: the count of such lines is read home once a batch,
the layer's one wait, for the answer would not be a root and the gradient below would not hold.

THE BACKWARD, by the implicit function theorem at the root and not through the iterations: with D = 1 - z z and the gradient g in z,

    (I - D W)' v = g,   e = D v:   x gets e,   b the sum of the lines' e,   W the sum of e z'

These are the steps of autograd/function_rule_implicit.mojo (the one solve of the turned system, then the data's own slopes), and that module's solve cannot
serve them. The two signatures:

    implicit_solve(mut p: RuleProgram, system: Int, right: Int, size: Int, columns: Int) -> Int          appends one node, a call of linalg.solve, to a
                                                                                                        program a session runs later; its values are node numbers
    apply[E: Exec](self, mut ex: E, tag, saved, output: FP, upstream: FP, inputs: List[FP], gradients: List[FP], ...)   launches on the tape's buffers, now

A layer's backward has no program to append to and no session to run one, and the rules cannot take a kernel of this layer's: the deriver differentiates
linalg.solve a second time and no other form (autograd/function_rule_state.mojo `_plain_solve`). linalg.solve is float32 and one system a launch, where this
is a system a line of the batch, all in one launch. What one body does serve is here one body: the matrix I - D W (`_system_cell`) and its elimination
(`_eliminate`) are Newton's in the forward and, turned, the gradient's in the backward. THE GUARD of the shared module (a fit that did not settle is refused in
words) is the forward's own refusal above; its other half, that the system can be solved in the arithmetic it is solved in, holds by the width: the solve is
64-bit, which loses float32's digits only past a condition of about 2^29, and an exactly singular system gives infinities or NaN, never a finite wrong number.

THE COST. Forward: a launch a batch, a thread a line, n^3 / 3 an iteration. Backward: a launch of the lines and one a weight.
THE START: W uniform in +-1 / (2 sqrt(n)), whose map contracts, so the root is one; b = 0.
Host work here is shape metadata, once a recorded layer, and the one count."""
from autograd.nn_equilibrium_ops import (
    OP_EQL_BACK_B, OP_EQL_BACK_W, OP_EQL_COUNT, OP_EQL_PULL, OP_EQL_SOLVE, equilibrium_words,
)
from autograd.rankn import ShapeN
from autograd.tape import BackwardRules, Tape, Tensor
from checks.numerics import ftz, identical_div, identical_sqrt
from sequence.exec_trait import Exec
from sequence.ops import FP, Args

comptime LAYER_EQUILIBRIUM = 107
#: the custom node's tag (autograd/model_blocks.mojo ModelRules)
comptime NN_EQUILIBRIUM_TAG = 3423
comptime _ARGS = 6


def is_nn_equilibrium(code: Int) -> Bool:
    return code == LAYER_EQUILIBRIUM


# ---------------------------------------------------------------- description
def nn_equilibrium_shape(code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN, name: String) raises -> ShapeN:
    """Validate layer i; the output has the input's shape."""
    var what = name + " (Equilibrium)"
    if cur.cols() < 1:
        raise Error(what + ": the input's last axis is empty")
    if xargs[_ARGS * i] < 1:
        raise Error(what + ": max_iter must be at least 1")
    if not (f > Float32(0)):
        raise Error(what + ": tol must be above 0")
    return cur


def nn_equilibrium_sizes(code: Int, xargs: List[Int], i: Int, cur: ShapeN) -> List[Int]:
    """weight, bias."""
    var sizes = List[Int]()
    if code == LAYER_EQUILIBRIUM:
        sizes.append(cur.cols() * cur.cols())
        sizes.append(cur.cols())
    return sizes^


def nn_equilibrium_names(code: Int, xargs: List[Int], i: Int) -> List[String]:
    """The names of nn_equilibrium_sizes' tensors."""
    var names = List[String]()
    if code == LAYER_EQUILIBRIUM:
        names.append(".weight")
        names.append(".bias")
    return names^


def nn_equilibrium_bounds(code: Int, xargs: List[Int], i: Int, cur: ShapeN) -> List[Float32]:
    """THE START (module note): a number c below 0 stands for the constant -c - 1."""
    var bounds = List[Float32]()
    if code == LAYER_EQUILIBRIUM:
        bounds.append(ftz(identical_div(Float32(0.5), ftz(identical_sqrt(Float32(cur.cols()))))))
        bounds.append(Float32(-1))
    return bounds^


def nn_equilibrium_dims(code: Int, xargs: List[Int], i: Int, cur: ShapeN, slot: Int) -> List[Int]:
    """The shape of tensor `slot`, the same in every layout."""
    var dims = List[Int]()
    if code == LAYER_EQUILIBRIUM:
        dims.append(cur.cols())
        if slot == 0:
            dims.append(cur.cols())
    return dims^


# ---------------------------------------------------------------- forward
def nn_equilibrium_forward[E: Exec](
    mut tape: Tape, mut ex: E, code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN, P: FP, Gr: FP, off: Int, h: Tensor, train: Bool,
) raises -> Tensor:
    """Record layer i on h ((B,) + cur)."""
    if code != LAYER_EQUILIBRIUM:
        raise Error("model: unknown equilibrium layer code " + String(code))
    var n = cur.cols()
    var shape = tape.shape_of(h)
    var count = shape.count()
    var lines = count // n
    var W = P.unsafe_offset(off)
    var b = W.unsafe_offset(n * n)
    var a = Args()
    a.p0 = W
    a.p1 = tape.value_of(ex, h)
    a.p2 = b
    a.p3 = tape.reserve(ex, 2 * equilibrium_words(n) * lines)
    a.p4 = tape.reserve(ex, count)
    a.p5 = tape.reserve(ex, lines)
    a.i0 = n
    a.i1 = xargs[_ARGS * i]
    a.f0 = f
    ex.launch[OP_EQL_SOLVE](a, lines)
    var c = Args()
    c.p0 = a.p5
    c.p1 = tape.reserve(ex, 1)
    c.i1 = lines
    ex.launch[OP_EQL_COUNT](c, 1)
    var home = List[Float32](length=1, fill=Float32(0))
    ex.download(FP(unsafe_from_address=Int(home.unsafe_ptr())), c.p1, 1)  # (the layer's one wait: module note)
    var unsettled = Int(home[0])
    if unsettled > 0:
        raise Error("RuntimeError: equilibrium (layer " + String(i) + "): the solve of " + String(unsettled) + " of " + String(lines)
                    + " lines did not settle in " + String(a.i1) + " iterations, so its answer is no root and has no gradient: raise max_iter or tol, "
                    + "or train with a smaller step")
    if not train:
        return tape.variable_nd(ex, a.p4, shape, False)
    var saved = Args()
    saved.p0 = a.p3
    saved.p1 = tape.reserve(ex, count)
    saved.i0 = n
    saved.i1 = lines
    var Gw = Gr.unsafe_offset(off)
    var inputs: List[Tensor] = [h, tape.variable_into(ex, W, Gw, n, n), tape.variable_into(ex, b, Gw.unsafe_offset(n * n), 1, n)]
    return tape.custom_nd(ex, inputs, a.p4, shape, NN_EQUILIBRIUM_TAG, saved)


# ---------------------------------------------------------------- backward
@fieldwise_init
struct NnEquilibriumRules(BackwardRules, ImplicitlyCopyable, Movable):
    """The backward of the layer's node: every launch writes every word of its destination."""

    @staticmethod
    def owns(tag: Int) -> Bool:
        return tag == NN_EQUILIBRIUM_TAG

    def supports(self, tag: Int) -> Bool:
        return tag == NN_EQUILIBRIUM_TAG

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return False

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return False

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag != NN_EQUILIBRIUM_TAG:
            raise Error("nn_equilibrium rules: unknown tag")
        var n = saved.i0
        var a = Args()
        a.p0 = inputs[1]
        a.p1 = output
        a.p2 = upstream
        a.p3 = saved.p0
        a.p4 = saved.p1
        a.p5 = gradients[0]
        a.i0 = n
        ex.launch[OP_EQL_PULL](a, saved.i1)
        var w = Args()
        w.p0 = saved.p1
        w.p1 = output
        w.p2 = gradients[1]
        w.i0 = n
        w.i1 = saved.i1
        ex.launch[OP_EQL_BACK_W](w, n * n)
        w.p2 = gradients[2]
        ex.launch[OP_EQL_BACK_B](w, n)
