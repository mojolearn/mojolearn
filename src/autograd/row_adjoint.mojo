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
  the answer: the gradient of the function's array, in x's shape. Where an operand requires a gradient in a recording
  session it is written as recorded operations (`_row_adjoint_recorded`, lane w1453) and carries its own.

No public method: the backward programs of autograd/function_rules.mojo hold it; a first-order backward runs it
unrecorded, a second derivative through one of the three functions runs it recorded.

CARE: per node, one launch (softmax, log_softmax) or two (logsumexp: the rows' maxima and shifted sums, which the function's
answer does not hold, then the derivative), and one copy where the axes are not the last ones, as the session's
operations make. The programs they replace held four launches and three. The loops are over a tensor's axes. No state."""
from sequence.exec_trait import Exec
from sequence.ops import Args
from autograd.ops import OP_AG_SOFTMAX_VJP, AXIS_COLS, MULTIPLY
from autograd.rankn import ShapeN, rn_normalize_axis
from autograd.rankn_fold import rankn_binary  # lane w1453: a product that broadcasts along a line (the recorded form)
from autograd.session_ops_extra_ops import OP_SOX_LSE, OP_SOX_LSE_VJP
from autograd.tape import Tape, Tensor

# (the operation's code and its three kinds: lane w1110 moved them, unchanged, to autograd/rule_op_words.mojo, so that a
# derivative rule that writes this node does not compile the tape; the same names from here)
from autograd.rule_op_words import OPS_ROW_ADJOINT, ROW_ADJOINT_SOFTMAX, ROW_ADJOINT_LOG_SOFTMAX, ROW_ADJOINT_LOGSUMEXP


def _row_adjoint_recorded[E: Exec](
    mut tape: Tape, mut ex: E, x: Tensor, g: Tensor, kind: Int, order: List[Int], back: List[Int], dims: List[Int],
    rows: Int, cols: Int, turned: Bool,
) raises -> Tensor:
    """THE NODE AS RECORDED OPERATIONS (lane w1453; audit w1430's T9), so that a second derivative passes through the
    rules of special.softmax, special.log_softmax and special.logsumexp (and utils.extmath.softmax): the same lines as
    `row_adjoint` lays them (the kept axes, then the reduced ones: a permutation where they are not the last, a view as
    rows x cols), and on them, by hand:
      softmax       y the answer: J^T g = y g - y sum(y g) along the line       (d y_i / d x_j = y_i (delta_ij - y_j))
      log_softmax   l the answer: J^T g = g - exp(l) sum(g) along the line      (d l_i / d x_j = delta_ij - exp(l_j))
      logsumexp     x the array, g one value a line: g times the line's softmax (d lse / d x_j = softmax_j)
    Every operation is the tape's own with a recorded rule (multiply, subtract, exp, the sum of a matrix along its
    columns, softmax of rows, a broadcast along the columns, view, permute), so the answer moves with both operands and
    is itself differentiated again. Its first-order words may differ from the fused kernels' in the last place (a sum
    and a product in another order), as autograd/higher.mojo says of every recorded form: one version, every column
    together. Reached by a rule run RECORDED alone."""
    var given = x
    var upstream = g
    var lines = ShapeN.matrix(rows, cols)
    if turned:
        given = tape.permute(ex, given, order)
        if kind != ROW_ADJOINT_LOGSUMEXP:
            if tape.shape_of(upstream).ndim != len(order):
                raise Error("ValueError: ops: the row adjoint's gradient has not the shape of the answer")
            upstream = tape.permute(ex, upstream, order)
    var values = tape.view_nd(ex, given, lines)
    var made = values
    if kind == ROW_ADJOINT_LOGSUMEXP:
        var per_line = tape.view_nd(ex, upstream, ShapeN.matrix(rows, 1))
        made = rankn_binary(tape, ex, per_line, tape.softmax(ex, values), MULTIPLY)
    elif kind == ROW_ADJOINT_SOFTMAX:
        var incoming = tape.view_nd(ex, upstream, lines)
        var weighed = tape.multiply(ex, incoming, values)
        var total = tape.sum(ex, weighed, AXIS_COLS)
        made = tape.subtract(ex, weighed, rankn_binary(tape, ex, values, total, MULTIPLY))
    else:
        var incoming = tape.view_nd(ex, upstream, lines)
        var total = tape.sum(ex, incoming, AXIS_COLS)
        made = tape.subtract(ex, incoming, rankn_binary(tape, ex, tape.exp(ex, values), total, MULTIPLY))
    var gradient = tape.view_nd(ex, made, ShapeN.of(dims))
    if not turned:
        return gradient
    return tape.permute(ex, gradient, back)


def row_adjoint[E: Exec](mut tape: Tape, mut ex: E, x: List[Tensor], ints: List[Int]) raises -> Tensor:
    """The operation of the module note."""
    if len(x) != 2 or len(ints) < 1 or ints[0] < ROW_ADJOINT_SOFTMAX or ints[0] > ROW_ADJOINT_LOGSUMEXP:
        raise Error("ValueError: ops: the row adjoint takes two tensors, a kind and axes")
    # lane w1453 (audit w1430's T9): where an operand moves in a recording session (a rule run for a second derivative,
    # or for a product J v: autograd/ops_api.mojo `_rule_recorded`) the node is WRITTEN AS RECORDED OPERATIONS
    # (`_row_adjoint_recorded`), where it was refused ("the row adjoint has no derivative"). One test a node; a
    # first-order backward, which runs its rules unrecorded, launches the kernels below as it did.
    var recorded = tape.is_recording() and (tape.requires_grad(x[0]) or tape.requires_grad(x[1]))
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
    if recorded:
        return _row_adjoint_recorded(tape, ex, given, upstream, kind, order, back, dims, rows, cols, turned)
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
