# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HIGHER-ORDER GRADIENTS, WIDER: THE RECORDED BACKWARD OF THE IMPORT FAMILY'S ELEMENTWISE NODES (lane w1301, 2026-12-31;
~/mojolearn-evidence/w1301/second_order.tsv has the whole list: what is served here, what is not and what each of those
needs).

The recorded backward (autograd/higher.mojo `lower_vjp`) wrote every VJP of a TAPE kind as recorded tape operations and
refused every custom node (autograd/higher_ops.mojo `higher_refusal`): "a fused kernel with a first-order rule only".
The import family's elementwise operations (autograd/import_api.mojo `imp_unary`, `imp_binary`, `imp_where`: abs, sin,
cos, erf, floor, sign, softplus, the comparisons, where, ...) are custom nodes, so a second derivative, a Jacobian's
product (the double pull: autograd/program_slots_push.mojo) or a Hessian's product through any of them was refused, and
with them through every derivative rule of a library function whose formula holds one (autograd/function_rules_special.mojo:
a `where` that guards an edge, an `abs`, a `sin`).

WHAT IS SERVED, each written from the first-order rule's own algebra (autograd/import_ops.mojo `imp_unary_vjp_value`,
`op_imp_bin_fwd`), as operations that are themselves differentiable to any order:
  erf          g * (2 / sqrt(pi)) exp(-x x)         softplus     g * sigmoid(x)
  sin          g * cos(x)                           cos          -(g * sin(x))
  abs          g * sign(x) (0 at 0)                 reciprocal   -(g * (y y)), y the node's value
  pow with a number p      g * (p * x^(p - 1)); 0 for p = 0
  floor, ceil, round, sign, logical_not, the test "is not zero"      0 (piecewise constant)
  the comparisons, logical and / or (two operands)                   0 into both operands
  where(c, a, b)           into a: where(c, g, 0); into b: where(c, 0, g); into c: 0. An operand that was broadcast is
                           given the sum over what it was repeated along, where the node has at most two dimensions
  gelu (erf form), silu, leaky_relu, elu, hard sigmoid, hard swish, clip (lane w1301b)      `_activation_slope`: each
                           slope restated with the fused rule's own convention at its kink
WHAT IS NOT, refused in words that name the kind (`import_refusal`): gelu's tanh form, mish and the activations of
kinds 23 to 31 (hardtanh, selu, celu, softsign, tanhshrink, logsigmoid, the shrinks, threshold: each is one more slope
to restate from its fused body of checks/numerics.mojo); pow of two tensors, minimum, maximum and prelu (a recorded
form needs the broadcast fold of two operands); a `where` whose operand was broadcast into a tensor of more than two
dimensions.

FIRST-ORDER VALUES UNDER create_graph may differ from the fused rule's in a few words, as autograd/higher.mojo says of
its own kinds: g * sign(x) and g * 0 give -0.0 or a NaN where the fused rule stores +0.0 for an infinite or a negative
upstream at a zero slope; intermediates stored here are flushed where the fused rule keeps them in a register. One
version, every vendor together: every operation here is a tape or import operation whose kernel is already the same on
every vendor.

CARE: reached by a recorded backward alone (create_graph, Session.hvp and jvp, the double pull), through the branch of
`lower_vjp` that custom nodes alone take: no tape kind pays a compare for it, and no first-order backward reaches it.
Once a node of such a backward. State: none. Unsafe memory operations: none."""
from sequence.exec_trait import Exec
from sequence.ops import Args
from autograd.higher import indicator, sign
from autograd.import_api import IMP_TAG_BINARY, IMP_TAG_UNARY, imp_unary, imp_where
from autograd.import_ops import (
    IMP_ABS, IMP_BOOL, IMP_CEIL, IMP_COS, IMP_EQ, IMP_ERF, IMP_FLOOR, IMP_NOT, IMP_OR, IMP_POW_SCALAR, IMP_RECIPROCAL,
    IMP_ROUND, IMP_SIGN, IMP_SIN, IMP_SOFTPLUS, IMP_TWO_OVER_SQRT_PI, IMP_WHERE,
    IMP_CLIP, IMP_ELU, IMP_GELU_ERF, IMP_HARD_SIGMOID, IMP_HARD_SWISH, IMP_LEAKY_RELU, IMP_SILU,
)
from autograd.ops import AXIS_ALL, AXIS_COLS, AXIS_ROWS, CUSTOM
from autograd.rankn import ShapeN
from autograd.tape import Tape, Tensor, _fill

#: the bits of a `where`'s condition that count when it holds int32 words (autograd/import_api.mojo `_imp_bin_nd`,
#: saved.i8: the same number)
comptime _CONDITION_IDS = 0xFFFFFFFF


def import_recorded(op: Int, saved: Args) -> Bool:
    """Whether the custom node of kind `op` with the saved words `saved` is an import-family elementwise node whose
    recorded backward is written here (the module note, WHAT IS SERVED). Asked once an active custom node of a recorded
    backward, before any launch."""
    if op == CUSTOM + IMP_TAG_UNARY:
        var kind = saved.i1
        return (kind == IMP_ERF or kind == IMP_SOFTPLUS or kind == IMP_ABS or kind == IMP_FLOOR or kind == IMP_CEIL
                or kind == IMP_ROUND or kind == IMP_SIN or kind == IMP_COS or kind == IMP_SIGN
                or kind == IMP_RECIPROCAL or kind == IMP_NOT or kind == IMP_POW_SCALAR or kind == IMP_BOOL
                # lane w1301b: the activations (`_activation_slope`)
                or kind == IMP_GELU_ERF or kind == IMP_SILU or kind == IMP_LEAKY_RELU or kind == IMP_ELU
                or kind == IMP_HARD_SIGMOID or kind == IMP_HARD_SWISH or kind == IMP_CLIP)
    if op == CUSTOM + IMP_TAG_BINARY:
        var pair = saved.i1
        return pair == IMP_WHERE or (pair >= IMP_EQ and pair <= IMP_OR)
    return False


def import_refusal(op: Int, saved: Args) -> String:
    """Why a recorded backward stops at the import-family node of kind `op`: the words name the family's kind."""
    var family = String("elementwise operation of one tensor") if op == CUSTOM + IMP_TAG_UNARY else String(
        "elementwise operation of two tensors")
    return ("autograd: create_graph cannot differentiate a second time through the " + family + " of kind "
            + String(saved.i1) + " of the import family (tag " + String(op - CUSTOM) + "): its second derivative is not "
            + "written. Served: erf, softplus, sin, cos, abs, reciprocal, pow with a number, floor, ceil, round, sign, "
            + "logical_not, gelu (its erf form), silu, leaky_relu, elu, the hard sigmoid and swish, clip, the "
            + "comparisons, logical_and, logical_or and where; write the function from those and the arithmetic, or "
            + "take the first-order gradient")


def _zeros[E: Exec](mut tape: Tape, mut ex: E, shape: ShapeN) raises -> Tensor:
    """A constant tensor of zeros of `shape` (a recorded zero, as the recorded backward makes one for an unreached
    leaf): the derivative of a piecewise constant operation."""
    var count = shape.count()
    var zero = tape._alloc(ex, count)
    _fill(ex, zero, count)
    return tape.variable_nd(ex, zero, shape, False)


def _activation_slope[E: Exec](
    mut tape: Tape, mut ex: E, x: Tensor, kind: Int, f0: Float32, f1: Float32,
) raises -> Tensor:
    """THE SLOPE OF A KINKED OR SMOOTH ACTIVATION AS RECORDED OPERATIONS (lane w1301b), each with the convention of its
    fused first-order rule at a kink (checks/numerics.mojo `identical_leaky_relu_vjp`, `identical_elu_vjp`,
    `identical_hardsigmoid_vjp`, `identical_hardswish_vjp`; autograd/import_ops.mojo `imp_unary_vjp_value` for clip).
    A side of a kink is a CONSTANT of the graph (`indicator`: no gradient flows through it), so the second derivative
    is that of the side the point is on, and 0 for a piecewise linear activation:
      gelu (erf form)   Phi(x) + x phi(x), Phi = (1 + erf(x / sqrt 2)) / 2, phi = exp(-x x / 2) / sqrt(2 pi)
      silu              s (1 + x (1 - s)), s = sigmoid(x)
      leaky_relu        1 for x > 0, else alpha (at 0: alpha)
      elu               1 for x > 0, else alpha exp(x) (exp of x on the lower side alone: x times the side's constant)
      hard sigmoid      a where 0 < a x + b < 1, else 0
      hard swish        h + a x inside that ramp, else h, h = clamp(a x + b, 0, 1)
      clip              1 where low <= x <= high (the bounds included), else 0"""
    var one = tape.scalar(ex, Float32(1))
    if kind == IMP_GELU_ERF:
        var erfed = imp_unary(tape, ex, tape.scale(ex, x, Float32(0.7071067811865476)), IMP_ERF)
        var cdf = tape.scale(ex, tape.add(ex, one, erfed), Float32(0.5))
        var bell = tape.exp(ex, tape.scale(ex, tape.multiply(ex, x, x), Float32(-0.5)))
        var pdf = tape.scale(ex, bell, Float32(0.3989422804014327))
        return tape.add(ex, cdf, tape.multiply(ex, x, pdf))
    if kind == IMP_SILU:
        var s = tape.sigmoid(ex, x)
        var inner = tape.add(ex, one, tape.multiply(ex, x, tape.subtract(ex, one, s)))
        return tape.multiply(ex, s, inner)
    if kind == IMP_LEAKY_RELU or kind == IMP_ELU:
        var above = indicator(tape, ex, x)
        var below = tape.subtract(ex, one, above)
        var low = tape.scale(ex, below, f0)
        if kind == IMP_ELU:
            # (exp(x * below): e^x on the lower side, 1 on the upper, so no infinity meets the upper side's 0)
            low = tape.multiply(ex, low, tape.exp(ex, tape.multiply(ex, x, below)))
        return tape.add(ex, above, low)
    if kind == IMP_CLIP:
        var under = indicator(tape, ex, tape.subtract(ex, tape.scalar(ex, f0), x))
        var over = indicator(tape, ex, tape.subtract(ex, x, tape.scalar(ex, f1)))
        return tape.multiply(ex, tape.subtract(ex, one, under), tape.subtract(ex, one, over))
    # the hard sigmoid and the hard swish: the ramp lin = a x + b, open at both ends
    var lin = tape.add(ex, tape.scale(ex, x, f0), tape.scalar(ex, f1))
    var up = indicator(tape, ex, lin)
    var down = indicator(tape, ex, tape.subtract(ex, one, lin))
    var inside = tape.multiply(ex, up, down)
    if kind == IMP_HARD_SIGMOID:
        return tape.scale(ex, inside, f0)
    # h = clamp(lin, 0, 1): lin inside the ramp, 1 from its upper end on (1 - down), 0 below
    var h = tape.add(ex, tape.multiply(ex, inside, lin), tape.subtract(ex, one, down))
    return tape.add(ex, h, tape.scale(ex, tape.multiply(ex, x, inside), f0))


def lower_import_vjp[E: Exec](mut tape: Tape, mut ex: E, i: Int, upstream: Tensor, edge: Int) raises -> Tensor:
    """The VJP of the import-family node i into its input `edge` for the upstream gradient `upstream`, as recorded
    operations (the module note): a tensor with the input's count of rows and columns. A kind that is not served is
    refused in words."""
    var n = tape._nodes[i]
    var parent = tape._parents[n.start + edge]
    var parent_shape = tape._shapes[parent]
    var kind = n.saved.i1
    if not import_recorded(n.op, n.saved):
        raise Error(import_refusal(n.op, n.saved))
    if n.op == CUSTOM + IMP_TAG_UNARY:
        var x = tape._handle(parent)
        if kind == IMP_ERF:
            var square = tape.multiply(ex, x, x)
            var bell = tape.exp(ex, tape.scale(ex, square, Float32(-1)))
            return tape.multiply(ex, upstream, tape.scale(ex, bell, IMP_TWO_OVER_SQRT_PI))
        if kind == IMP_SOFTPLUS:
            return tape.multiply(ex, upstream, tape.sigmoid(ex, x))
        if kind == IMP_SIN:
            return tape.multiply(ex, upstream, imp_unary(tape, ex, x, IMP_COS))
        if kind == IMP_COS:
            var along = tape.multiply(ex, upstream, imp_unary(tape, ex, x, IMP_SIN))
            return tape.scale(ex, along, Float32(-1))
        if kind == IMP_ABS:
            return tape.multiply(ex, upstream, sign(tape, ex, x))
        if kind == IMP_RECIPROCAL:
            var z = tape._handle(i)
            var through = tape.multiply(ex, upstream, tape.multiply(ex, z, z))
            return tape.scale(ex, through, Float32(-1))
        if kind == IMP_POW_SCALAR:
            var power = n.saved.f0
            if power == Float32(0):
                return _zeros(tape, ex, parent_shape)
            var lower = imp_unary(tape, ex, x, IMP_POW_SCALAR, power - Float32(1))
            return tape.multiply(ex, upstream, tape.scale(ex, lower, power))
        if (kind == IMP_GELU_ERF or kind == IMP_SILU or kind == IMP_LEAKY_RELU or kind == IMP_ELU
                or kind == IMP_HARD_SIGMOID or kind == IMP_HARD_SWISH or kind == IMP_CLIP):
            return tape.multiply(ex, upstream, _activation_slope(tape, ex, x, kind, n.saved.f0, n.saved.f1))
        # floor, ceil, round, sign, logical_not, "is not zero": piecewise constant
        return _zeros(tape, ex, parent_shape)
    if kind != IMP_WHERE or edge == 2:
        # a comparison, logical and / or; the condition of a where: nothing passes
        return _zeros(tape, ex, parent_shape)
    var node_shape = tape._shapes[i]
    var g = tape.view_nd(ex, upstream, node_shape)
    var condition = tape._handle(tape._parents[n.start + 2])
    var nothing = tape.scalar(ex, Float32(0))
    var ids = n.saved.i8 == _CONDITION_IDS
    var routed = g
    if edge == 0:
        routed = imp_where(tape, ex, condition, g, nothing, ids)
    else:
        routed = imp_where(tape, ex, condition, nothing, g, ids)
    if parent_shape.count() == node_shape.count():
        return routed  # (the operand was not repeated: the walk gives the answer the operand's own shape)
    if node_shape.ndim > 2:
        raise Error("autograd: create_graph cannot differentiate a second time through a where whose operand was "
                    + "broadcast into a tensor of more than two dimensions: give the operand the answer's shape "
                    + "(expand), or take the first-order gradient")
    var reduce_rows = parent_shape.rows() < node_shape.rows()
    var reduce_cols = parent_shape.cols() < node_shape.cols()
    var axis = AXIS_ALL if reduce_rows and reduce_cols else (AXIS_ROWS if reduce_rows else AXIS_COLS)
    return tape.sum(ex, routed, axis)
