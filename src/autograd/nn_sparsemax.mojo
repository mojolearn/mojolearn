# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The sparsemax layer of a Sequential description: layer code 105. Each line along one axis becomes the nearest point of the probability simplex
(Martins and Astudillo, 2016): probabilities, as a softmax's, with exact zeros. autograd/model_blocks.mojo dispatches the code here after every
older one.

  code  layer                          tape op                                               launches forward / backward
  105   sparsemax (a0 dim, a1 1 =      one node of tag NN_SPARSEMAX_TAG over OP_SMX_FWD       1 / 1 (last axis); 2 / 2 otherwise
        given; -1 last)                and OP_SMX_VJP (autograd/nn_sparsemax_ops.mojo)

Along another axis than the last the axis is permuted last (a view), as autograd/rankn_api.mojo `rn_softmax_along` does. The backward reads the
layer's own answer: which places are above 0. No parameters; nothing is looked up or allocated per element."""
from sequence.exec_trait import Exec
from sequence.ops import FP, Args
from autograd.tape import Tape, Tensor, BackwardRules
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_inverse
from autograd.nn_extra import nn_extra_dim
from autograd.nn_log_softmax import log_softmax_axis
from autograd.nn_sparsemax_ops import OP_SMX_FWD, OP_SMX_VJP

comptime LAYER_SPARSEMAX = 105
#: the custom node's tag (autograd/model_blocks.mojo ModelRules)
comptime NN_SPARSEMAX_TAG = 3421


def is_nn_sparsemax(code: Int) -> Bool:
    return code == LAYER_SPARSEMAX


def nn_sparsemax_shape(code: Int, a0: Int, a1: Int, cur: ShapeN, name: String) raises -> ShapeN:
    """Validate the layer on its per-sample input shape; the output shape is the input's."""
    if code == LAYER_SPARSEMAX:
        var dim = nn_extra_dim(a0, a1)
        var axis = log_softmax_axis(dim, cur)
        if axis < 0 and dim == 0:
            raise Error(name + " (Sparsemax): dim 0 is the batch axis; give an axis of the sample (1 to " + String(cur.ndim) + ", or -1 for the last)")
        if axis < 0:
            raise Error(name + " (Sparsemax): dim " + String(dim) + " is not an axis of the (batch,) + " + String(cur.ndim) + "-axis input")
        if cur.d[axis] < 1:
            raise Error(name + " (Sparsemax): the axis is empty")
    return cur


def _rows_node[E: Exec](mut tape: Tape, mut ex: E, x: Tensor) raises -> Tensor:
    """The node over x's last axis: one launch, a thread a row."""
    var s = tape.shape_of(x)
    var cols = s.cols()
    var rows = s.count() // cols
    var a = Args()
    a.p0 = tape.value_of(ex, x)
    a.p1 = tape.reserve(ex, rows * cols)
    a.i0 = cols
    a.i1 = rows
    ex.launch[OP_SMX_FWD](a, rows)
    return tape.custom_nd(ex, [x], a.p1, s, NN_SPARSEMAX_TAG, a)


def nn_sparsemax_forward[E: Exec](
    mut tape: Tape, mut ex: E, code: Int, a0: Int, a1: Int, cur: ShapeN, h: Tensor,
) raises -> Tensor:
    """Record the layer on h ((B,) + cur)."""
    if code != LAYER_SPARSEMAX:
        raise Error("model: unknown activation code " + String(code))
    var axis = log_softmax_axis(nn_extra_dim(a0, a1), cur) + 1
    if axis == cur.ndim:
        return _rows_node(tape, ex, h)
    var last_first = List[Int](capacity=cur.ndim + 1)
    for k in range(cur.ndim + 1):  # small-loop(the tensor's axes): shape metadata, no data
        if k != axis:
            last_first.append(k)
    last_first.append(axis)
    var moved = tape.permute(ex, h, last_first)
    var made = _rows_node(tape, ex, moved)
    return tape.permute(ex, made, rn_inverse(last_first))


@fieldwise_init
struct NnSparsemaxRules(BackwardRules, ImplicitlyCopyable, Movable):
    """The backward of the layer's node: OP_SMX_VJP writes every word of the destination."""

    @staticmethod
    def owns(tag: Int) -> Bool:
        return tag == NN_SPARSEMAX_TAG

    def supports(self, tag: Int) -> Bool:
        return tag == NN_SPARSEMAX_TAG

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return False

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return False

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag != NN_SPARSEMAX_TAG:
            raise Error("nn_sparsemax rules: unknown tag")
        var a = Args()
        a.p0 = output
        a.p1 = upstream
        a.p2 = gradients[0]
        a.i0 = saved.i0
        ex.launch[OP_SMX_VJP](a, saved.i1)
