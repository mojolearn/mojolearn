# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVES OF SOFTMAX, LOG-SOFTMAX AND LOG-SUM-EXP AS ONE SESSION OPERATION (lane w886, 2026-12-25;
docs/plans/SCIENTIFIC_COMPOSITION.md part (e)). The functions `special.softmax`, `special.log_softmax` and
`special.logsumexp` compute the words of the session's operations of those names (core/lse_line.mojo). Their gradient
rules are ONE node of this operation, and it launches the kernels the tape's own rules launch: OP_AG_SOFTMAX_VJP
(autograd/row_ops.mojo) and OP_SOX_LSE_VJP (autograd/session_ops_extra_ops.mojo). So each has one derivative, the same
words by either way, and none is written a second time as a program of multiplications and sums.

  312 (x, g)   ints [kind, axes...]; no axes: every axis
    kind 1 softmax, 2 log_softmax   x is the ANSWER of the function, g the gradient of it (x's shape)
    kind 3 logsumexp                x is the function's array, g the gradient of the answer: one value a line, in the order
                                    of the axes kept (keepdims or not)
  the answer: the gradient of the function's array, in x's shape. It carries no gradient of its own.

No public method: the backward programs of autograd/function_rules.mojo hold it, and it runs unrecorded there.

CARE: per node, one launch (softmax, log_softmax) or two (logsumexp: the rows' maxima and shifted sums, which the function's
answer does not hold, then the derivative), and one copy where the axes are not the last ones, as the session's
operations make. The programs they replace held four launches and three. The loops are over a tensor's axes. No state."""
from sequence.exec_trait import Exec
from sequence.ops import Args
from autograd.ops import OP_AG_SOFTMAX_VJP
from autograd.rankn import ShapeN, rn_normalize_axis
from autograd.session_ops_extra_ops import OP_SOX_LSE, OP_SOX_LSE_VJP
from autograd.tape import Tape, Tensor

# (the operation's code and its three kinds: lane w1110 moved them, unchanged, to autograd/rule_op_words.mojo, so that a
# derivative rule that writes this node does not compile the tape; the same names from here)
from autograd.rule_op_words import OPS_ROW_ADJOINT, ROW_ADJOINT_SOFTMAX, ROW_ADJOINT_LOG_SOFTMAX, ROW_ADJOINT_LOGSUMEXP


def row_adjoint[E: Exec](mut tape: Tape, mut ex: E, x: List[Tensor], ints: List[Int]) raises -> Tensor:
    """The operation of the module note."""
    if len(x) != 2 or len(ints) < 1 or ints[0] < ROW_ADJOINT_SOFTMAX or ints[0] > ROW_ADJOINT_LOGSUMEXP:
        raise Error("ValueError: ops: the row adjoint takes two tensors, a kind and axes")
    if tape.is_recording() and (tape.requires_grad(x[0]) or tape.requires_grad(x[1])):
        raise Error("ValueError: ops: the row adjoint has no derivative")
    var kind = ints[0]
    var shape = tape.shape_of(x[0])
    var n = shape.ndim
    if n < 1:
        raise Error("ValueError: ops: the row adjoint needs at least one axis")
    var reduced = List[Bool](length=n, fill=len(ints) == 1)
    for k in range(1, len(ints)):  # small-loop(the reduced axes: at most 8)
        reduced[rn_normalize_axis(ints[k], n)] = True
    # the kept axes, then the reduced ones: each line contiguous
    var order = List[Int](capacity=n)
    var cols = 1
    for d in range(n):  # small-loop(the tensor's axes: at most 8)
        if not reduced[d]:
            order.append(d)
    for d in range(n):  # small-loop(as above)
        if reduced[d]:
            order.append(d)
            cols *= shape.d[d]
    var count = shape.count()
    var rows = count // cols
    var turned = False
    var dims = List[Int](capacity=n)
    var back = List[Int](length=n, fill=0)
    for k in range(n):  # small-loop(as above)
        if order[k] != k:
            turned = True
        dims.append(shape.d[order[k]])
        back[order[k]] = k
    var given = x[0]
    var upstream = x[1]
    var wanted = rows if kind == ROW_ADJOINT_LOGSUMEXP else count
    if tape.shape_of(upstream).count() != wanted:
        raise Error("ValueError: ops: the row adjoint's gradient has not the size of the answer")
    if turned:
        given = tape.permute(ex, given, order)
        if kind != ROW_ADJOINT_LOGSUMEXP:
            if tape.shape_of(upstream).ndim != n:
                raise Error("ValueError: ops: the row adjoint's gradient has not the shape of the answer")
            upstream = tape.permute(ex, upstream, order)
    var values = tape.value_of(ex, given)
    var incoming = tape.value_of(ex, upstream)
    var dst = tape.reserve(ex, count)
    var a = Args()
    if kind == ROW_ADJOINT_LOGSUMEXP:
        # the tape's forward launch, for the maximum and the shifted sum its rule reads
        var answers = tape.reserve(ex, rows)
        var most = tape.reserve(ex, rows)
        var total = tape.reserve(ex, rows)
        a.p0 = values
        a.p1 = answers
        a.p2 = most
        a.p3 = total
        a.i0 = cols
        a.i2 = 1
        a.i3 = 1  # (read by the arm MOJOLEARN_AG_FAST_LSE_ROW_CELL alone)
        ex.launch[OP_SOX_LSE](a, rows)
        var v = Args()
        v.p0 = values
        v.p1 = total
        v.p2 = incoming
        v.p3 = dst
        v.p4 = most
        v.i0 = cols
        ex.launch[OP_SOX_LSE_VJP](v, count)
    else:
        a.p0 = values
        a.p1 = incoming
        a.p2 = dst
        a.i0 = 1 if kind == ROW_ADJOINT_LOG_SOFTMAX else 0
        a.i1 = cols
        ex.launch[OP_AG_SOFTMAX_VJP](a, rows)
    var gradient = tape.variable_nd(ex, dst, ShapeN.of(dims), False)
    if not turned:
        return gradient
    return tape.permute(ex, gradient, back)
