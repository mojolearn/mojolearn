# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HIGHER-ORDER GRADIENTS, WIDER: THE RECORDED BACKWARD OF THE IMPORT FAMILY'S NODES (lane w1301, 2026-12-31; its third
pass, w1301c, 2027-01-01; ~/mojolearn-evidence/w1301/second_order.tsv has the whole list: what is served here, what is
not and what each of those needs).

The recorded backward (autograd/higher.mojo `lower_vjp`) wrote every VJP of a TAPE kind as recorded tape operations and
refused every custom node (autograd/higher_ops.mojo `higher_refusal`): "a fused kernel with a first-order rule only".
The import family's operations (autograd/import_api.mojo `imp_unary`, `imp_binary`, `imp_where`, `imp_expand`,
`imp_pad`, `imp_cumsum`: abs, sin, cos, erf, floor, sign, softplus, the activations, pow, minimum, maximum, the
comparisons, where, ...) and the special family's lgamma and digamma (autograd/special_api.mojo) are custom nodes, so a
second derivative, a Jacobian's product (the double pull: autograd/program_slots_push.mojo) or a Hessian's product
through any of them was refused, and with them through every derivative rule of a library function whose formula
holds one (autograd/function_rules_special.mojo: a `where` that guards an edge, an `abs`, a `pow`, a `digamma`).

WHAT IS SERVED, each written from the first-order rule's own algebra (autograd/import_ops.mojo `imp_unary_vjp_value`,
`imp_binary_vjp_value`), as operations that are themselves differentiable to any order:
  erf          g * (2 / sqrt(pi)) exp(-x x)         softplus     g * sigmoid(x)
  sin          g * cos(x)                           cos          -(g * sin(x))
  abs          g * sign(x) (0 at 0)                 reciprocal   -(g * (y y)), y the node's value
  pow with a number p      g * (p * x^(p - 1)); 0 for p = 0
  floor, ceil, round, sign, logical_not, the test "is not zero"      0 (piecewise constant)
  the comparisons, logical and / or (two operands)                   0 into both operands
  where(c, a, b)           into a: where(c, g, 0); into b: where(c, 0, g); into c: 0
  every activation of one tensor (`_activation_slope`: gelu in both forms, silu, mish, leaky_relu, elu, selu, celu,
                           the hard sigmoid, swish and tanh, clip, softsign, tanhshrink, logsigmoid, the two shrinks,
                           threshold): each slope restated with the fused rule's own convention at its kink
  pow of two tensors (w1301c)   into a: g * (b * a^(b - 1)), 0 where b = 0; into b: g * (z * log a), 0 where a = 0
                           and b >= 0: the fused rule's two guards, as a `where`
  minimum, maximum (w1301c)     g to the operand taken, HALF of g to each at a tie, g to an operand that is a NaN: the
                           fused rule's weights, made from comparisons (constants of the graph)
  prelu (w1301c)           into the input: g for x > 0, else g * slope; into the slope: g * x for x <= 0
  expand                   the sum of g over the repeated axes              pad      the pad of the opposite signs
  cumsum                   the running sum of g the other way               argmax   0
  lgamma (w1301c)          g * digamma(x), a digamma node                   digamma  g * trigamma(x), a trigamma node
  log1p, expm1, arctan, arcsin, tan     g * the slope (`_elementary_slope`)
An operand that was broadcast is given the sum over what it was repeated along (autograd/higher_rankn.mojo `fold_nd`:
the rank-N sum, any rank; the first pass refused a `where` above two dimensions).
WHAT IS NOT, refused in words (`import_refusal`): the trigamma's own recorded form (the FOURTH derivative of lgamma,
the third of digamma: polygamma of order 3 is no tape operation); its first-order rule is written
(autograd/special_fn.mojo `spf_trigamma_vjp_value`, in its own kernel, OP_SPF_TRIGAMMA_VJP: audit w1333), so a second
derivative through digamma is served.

FIRST-ORDER VALUES UNDER create_graph may differ from the fused rule's in a few words, as autograd/higher.mojo says of
its own kinds: g * sign(x) and g * 0 give -0.0 or a NaN where the fused rule stores +0.0 for an infinite or a negative
upstream at a zero slope; a side of a kink is a constant 0 / 1 tensor (`indicator`), which answers 0 for a NaN input
where the fused rule passes the upstream (threshold) or stops it; intermediates stored here are flushed where the fused
rule keeps them in a register. One version, every vendor together: every operation here is a tape or import operation
whose kernel is already the same on every vendor.

CARE: reached by a recorded backward alone (create_graph, Session.hvp and jvp, the double pull), through the branch of
`lower_vjp` that custom nodes alone take: no tape kind pays a compare for it, and no first-order backward reaches it.
Once a node of such a backward. State: none. Unsafe memory operations: none."""
from std.memory import bitcast
from checks.numerics import GELU_TANH_COEF3, GELU_TANH_COEF_BITS, GELU_TANH_SCALE_BITS
from sequence.exec_trait import Exec
from sequence.ops import Args
from autograd.higher import indicator, sign
from autograd.higher_rankn import fold_nd
from autograd.import_api import (
    IMP_TAG_ARGMAX, IMP_TAG_BINARY, IMP_TAG_CUMSUM, IMP_TAG_PAD, IMP_TAG_UNARY, imp_binary, imp_cumsum, imp_pad,
    imp_unary, imp_where,
)
from autograd.import_ops import (
    IMP_ABS, IMP_COS, IMP_ERF, IMP_POW_SCALAR, IMP_RECIPROCAL, IMP_SIN, IMP_SOFTPLUS, IMP_TWO_OVER_SQRT_PI, IMP_WHERE,
    IMP_CLIP, IMP_ELU, IMP_GELU_ERF, IMP_HARD_SIGMOID, IMP_HARD_SWISH, IMP_LEAKY_RELU, IMP_SILU,
    # lane w1301c
    IMP_AND, IMP_BINARY_LAST, IMP_CELU, IMP_EQ, IMP_GE, IMP_GELU_TANH, IMP_GT, IMP_HARDSHRINK, IMP_HARDTANH,
    IMP_LOGSIGMOID, IMP_LT, IMP_MAXIMUM, IMP_MINIMUM, IMP_MISH, IMP_NE, IMP_POW, IMP_PRELU, IMP_SELU, IMP_SOFTSHRINK,
    IMP_SOFTSIGN, IMP_TAG_EXPAND, IMP_TANHSHRINK, IMP_THRESHOLD, IMP_UNARY_LAST, unary_has_gradient,
)
from autograd.nn_extra_bodies import SELU_NEGATIVE, SELU_SCALE
from autograd.nn_scatter import NN_SCATTER_ND_TAG  # lane w1453: ScatterND's node (its recorded rule for 'add')
from autograd.nn_scatter_ops import SCT_ND_ADD
from autograd.ops import ADD, CUSTOM, MULTIPLY
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_as_shape
from autograd.rankn_fold import rankn_binary
from autograd.special_api import SPF_ELEMENTARY, SPF_TAG_UNARY, spf_unary
from core.elementary_words import EW_ARCTAN, EW_EXPM1, EW_LOG1P, EW_TAN  # audit w1474a
from autograd.special_fn import SPF_DIGAMMA, SPF_LGAMMA, SPF_TRIGAMMA
from autograd.tape import Tape, Tensor, _fill

#: the bits of a `where`'s condition that count when it holds int32 words (autograd/import_api.mojo `_imp_bin_nd`,
#: saved.i8: the same number)
comptime _CONDITION_IDS = 0xFFFFFFFF


def import_recorded(op: Int, saved: Args) -> Bool:
    """Whether the custom node of kind `op` with the saved words `saved` is a node of the import family (or lgamma,
    digamma) whose recorded backward is written here (the module note, WHAT IS SERVED). Asked once an active custom
    node of a recorded backward, before any launch."""
    if op == CUSTOM + IMP_TAG_UNARY:
        return saved.i1 >= 1 and saved.i1 <= IMP_UNARY_LAST
    if op == CUSTOM + IMP_TAG_BINARY:
        return saved.i1 >= 1 and saved.i1 <= IMP_BINARY_LAST
    if (op == CUSTOM + IMP_TAG_EXPAND or op == CUSTOM + IMP_TAG_ARGMAX or op == CUSTOM + IMP_TAG_PAD
            or op == CUSTOM + IMP_TAG_CUMSUM):
        return True
    if op == CUSTOM + SPF_TAG_UNARY:
        return saved.i1 == SPF_LGAMMA or saved.i1 == SPF_DIGAMMA or saved.i1 >= SPF_ELEMENTARY
    if op == CUSTOM + NN_SCATTER_ND_TAG:
        # lane w1453 (audit w1430's T9): ScatterND that ADDS (`_scatter_add_recorded`): what a rule's "rows added at
        # places" is (autograd/function_rule_steps.mojo `_add_at`). The reduction that keeps the last row has a mask of
        # its own and stays a first-order rule
        return saved.i3 == SCT_ND_ADD
    return False


def _scatter_add_recorded[E: Exec](mut tape: Tape, mut ex: E, i: Int, upstream: Tensor, edge: Int) raises -> Tensor:
    """lane w1453 (audit w1430's T9: "the read at places and its scatter, each the other's adjoint"): THE VJP OF ScatterND
    WITH reduction 'add' AS RECORDED OPERATIONS (autograd/nn_scatter.mojo `nn_scatter_nd`; its first-order rule is
    `nn_scatter_nd_vjp`). The node is data with row u of updates ADDED at the row ids[u] of data seen as (R, S):
      into data      the upstream itself, in data's shape
      into updates   row u reads the upstream's row ids[u]: the tape's embedding of the upstream as a table (R, S) by the
                     node's own ids (saved.p0: U int32 words the forward checked), whose recorded rule is the scatter
                     again (autograd/higher_rankn.mojo `embedding_recorded`), so the pair is closed under differentiation
    The same words as the first-order rule's (a copy; OP_EMB_GATHER, the embedding's own gather). Once a node and edge
    of a recorded backward; no first-order backward reaches it."""
    var n = tape._nodes[i]
    var parent_shape = tape._shapes[tape._parents[n.start + edge]]
    if edge == 0:
        return rn_as_shape(tape, ex, upstream, parent_shape)
    var updates = n.saved.i0
    var width = n.saved.i2
    var rows = n.saved.i1 // width
    var table = rn_as_shape(tape, ex, upstream, ShapeN.matrix(rows, width))
    var rows_at = tape.embedding(ex, table, tape.ids(ex, n.saved.p0, updates))
    return rn_as_shape(tape, ex, rows_at, parent_shape)


def import_refusal(op: Int, saved: Args) -> String:
    """Why a recorded backward stops at the node of kind `op`: the words name the kind."""
    if op == CUSTOM + SPF_TAG_UNARY and saved.i1 == SPF_TRIGAMMA:
        return ("autograd: create_graph cannot differentiate a second time through the trigamma (a third time through "
                + "digamma, a fourth through lgamma): polygamma of order 3 is no tape operation. Its first-order "
                + "gradient is served: take one derivative fewer with create_graph, or call special.polygamma")
    return ("autograd: create_graph cannot differentiate a second time through the operation of kind "
            + String(saved.i1) + " of the import family (tag " + String(op - CUSTOM) + "): its second derivative is "
            + "not written; take the first-order gradient")


def _zeros[E: Exec](mut tape: Tape, mut ex: E, shape: ShapeN) raises -> Tensor:
    """A constant tensor of zeros of `shape` (a recorded zero, as the recorded backward makes one for an unreached
    leaf): the derivative of a piecewise constant operation."""
    var count = shape.count()
    var zero = tape._alloc(ex, count)
    _fill(ex, zero, count)
    return tape.variable_nd(ex, zero, shape, False)


def _side[E: Exec](mut tape: Tape, mut ex: E, x: Tensor) raises -> Tensor:
    """The constant 1 where x > 0, else 0 (autograd/higher.mojo `indicator`), in x's own shape of any rank (the
    indicator answers the matrix view)."""
    var shape = tape.shape_of(x)
    var flat = indicator(tape, ex, x)
    return rn_as_shape(tape, ex, flat, shape)


def _saved_int(saved: Args, k: Int) -> Int:
    """saved.i1 .. saved.i8 by number (k = 0 .. 7)."""
    if k == 0:
        return saved.i1
    if k == 1:
        return saved.i2
    if k == 2:
        return saved.i3
    if k == 3:
        return saved.i4
    if k == 4:
        return saved.i5
    if k == 5:
        return saved.i6
    if k == 6:
        return saved.i7
    return saved.i8


def _signed32(word: Int) -> Int:
    """The low 32 bits of `word` as a signed number."""
    var low = word & 0xFFFFFFFF
    if low >= (1 << 31):
        low -= 1 << 32
    return low


def _activation_slope[E: Exec](
    mut tape: Tape, mut ex: E, x: Tensor, kind: Int, f0: Float32, f1: Float32,
) raises -> Tensor:
    """THE SLOPE OF A KINKED OR SMOOTH ACTIVATION AS RECORDED OPERATIONS (lane w1301b; the rest of the kinds w1301c),
    each with the convention of its fused first-order rule at a kink (checks/numerics.mojo `identical_leaky_relu_vjp`,
    `identical_elu_vjp`, `identical_hardsigmoid_vjp`, `identical_hardswish_vjp`, `identical_mish_vjp_from`,
    `identical_gelu_tanh_vjp_from`; autograd/nn_extra_bodies.mojo for kinds 23 to 31; autograd/import_ops.mojo
    `imp_unary_vjp_value` for clip). A side of a kink is a CONSTANT of the graph (`indicator`: no gradient flows
    through it), so the second derivative is that of the side the point is on, and 0 for a piecewise linear activation:
      gelu (erf form)   Phi(x) + x phi(x), Phi = (1 + erf(x / sqrt 2)) / 2, phi = exp(-x x / 2) / sqrt(2 pi)
      gelu (tanh form)  (1 + t) / 2 + (x / 2) (1 - t t) k (1 + 0.134145 x x), t = tanh(k (x + 0.044715 x^3)),
                        k = sqrt(2 / pi): the fused rule's own constants (their float32 words)
      silu              s (1 + x (1 - s)), s = sigmoid(x)
      mish              t + (x s) (1 - t t), t = tanh(softplus(x)), s = sigmoid(x)
      leaky_relu        1 for x > 0, else alpha (at 0: alpha)
      elu               1 for x > 0, else alpha exp(x) (exp of x on the lower side alone: x times the side's constant)
      selu              scale for x > 0, else scale alpha exp(x)
      celu              1 for x > 0, else exp(x / alpha)
      hard sigmoid      a where 0 < a x + b < 1, else 0
      hard swish        h + a x inside that ramp, else h, h = clamp(a x + b, 0, 1)
      clip              1 where low <= x <= high (the bounds included), else 0
      hardtanh          1 where low < x < high (the bounds left out), else 0
      tanhshrink        tanh(x)^2                    logsigmoid       sigmoid(-x)
      hardshrink, softshrink     1 where x > lambda or x < -lambda, else 0
      threshold         1 where x > threshold, else 0
    (softsign's g / (1 + |x|)^2 is a quotient of the upstream itself: `lower_import_vjp`.)"""
    var one = tape.scalar(ex, Float32(1))
    if kind == IMP_GELU_ERF:
        var erfed = imp_unary(tape, ex, tape.scale(ex, x, Float32(0.7071067811865476)), IMP_ERF)
        var cdf = tape.scale(ex, tape.add(ex, one, erfed), Float32(0.5))
        var bell = tape.exp(ex, tape.scale(ex, tape.multiply(ex, x, x), Float32(-0.5)))
        var pdf = tape.scale(ex, bell, Float32(0.3989422804014327))
        return tape.add(ex, cdf, tape.multiply(ex, x, pdf))
    if kind == IMP_GELU_TANH:
        var k = bitcast[DType.float32](GELU_TANH_SCALE_BITS)
        var cubic = bitcast[DType.float32](GELU_TANH_COEF_BITS)
        var x2 = tape.multiply(ex, x, x)
        var x3 = tape.multiply(ex, x2, x)
        var poly = tape.add(ex, x, tape.scale(ex, x3, cubic))
        var t = tape.tanh(ex, tape.scale(ex, poly, k))
        var left = tape.scale(ex, tape.add(ex, one, t), Float32(0.5))
        var du = tape.scale(ex, tape.add(ex, one, tape.scale(ex, x2, GELU_TANH_COEF3)), k)
        var falling = tape.subtract(ex, one, tape.multiply(ex, t, t))
        var half = tape.scale(ex, x, Float32(0.5))
        var right = tape.multiply(ex, tape.multiply(ex, half, falling), du)
        return tape.add(ex, left, right)
    if kind == IMP_SILU:
        var s = tape.sigmoid(ex, x)
        var inner = tape.add(ex, one, tape.multiply(ex, x, tape.subtract(ex, one, s)))
        return tape.multiply(ex, s, inner)
    if kind == IMP_MISH:
        var t = tape.tanh(ex, imp_unary(tape, ex, x, IMP_SOFTPLUS))
        var s = tape.sigmoid(ex, x)
        var falling = tape.subtract(ex, one, tape.multiply(ex, t, t))
        var rising = tape.multiply(ex, tape.multiply(ex, x, s), falling)
        return tape.add(ex, t, rising)
    if kind == IMP_LEAKY_RELU or kind == IMP_ELU or kind == IMP_SELU or kind == IMP_CELU:
        var above = indicator(tape, ex, x)
        var below = tape.subtract(ex, one, above)
        var low = below
        if kind == IMP_LEAKY_RELU or kind == IMP_ELU:
            low = tape.scale(ex, below, f0)
        elif kind == IMP_SELU:
            low = tape.scale(ex, below, SELU_NEGATIVE)
            above = tape.scale(ex, above, SELU_SCALE)
        if kind == IMP_ELU or kind == IMP_SELU:
            # (exp(x * below): e^x on the lower side, 1 on the upper, so no infinity meets the upper side's 0)
            low = tape.multiply(ex, low, tape.exp(ex, tape.multiply(ex, x, below)))
        elif kind == IMP_CELU:
            # exp(x / alpha) on the lower side: the fused rule's own quotient
            var scaled = tape.divide(ex, tape.multiply(ex, x, below), tape.scalar(ex, f0))
            low = tape.multiply(ex, low, tape.exp(ex, scaled))
        return tape.add(ex, above, low)
    if kind == IMP_CLIP:
        var under = indicator(tape, ex, tape.subtract(ex, tape.scalar(ex, f0), x))
        var over = indicator(tape, ex, tape.subtract(ex, x, tape.scalar(ex, f1)))
        return tape.multiply(ex, tape.subtract(ex, one, under), tape.subtract(ex, one, over))
    if kind == IMP_HARDTANH:
        var past_low = indicator(tape, ex, tape.subtract(ex, x, tape.scalar(ex, f0)))
        var before_high = indicator(tape, ex, tape.subtract(ex, tape.scalar(ex, f1), x))
        return tape.multiply(ex, past_low, before_high)
    if kind == IMP_TANHSHRINK:
        var t = tape.tanh(ex, x)
        return tape.multiply(ex, t, t)
    if kind == IMP_LOGSIGMOID:
        return tape.sigmoid(ex, tape.scale(ex, x, Float32(-1)))
    if kind == IMP_HARDSHRINK or kind == IMP_SOFTSHRINK:
        # 1 where x > lambda or x < -lambda: 1 - (1 - [x > lambda]) (1 - [-lambda > x]), right for any lambda
        var right_of = indicator(tape, ex, tape.subtract(ex, x, tape.scalar(ex, f0)))
        var left_of = indicator(tape, ex, tape.subtract(ex, tape.scalar(ex, -f0), x))
        var neither = tape.multiply(ex, tape.subtract(ex, one, right_of), tape.subtract(ex, one, left_of))
        return tape.subtract(ex, one, neither)
    if kind == IMP_THRESHOLD:
        return indicator(tape, ex, tape.subtract(ex, x, tape.scalar(ex, f0)))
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


def _elementary_slope[E: Exec](mut tape: Tape, mut ex: E, function: Int, x: Tensor, y: Tensor) raises -> Tensor:
    """THE SLOPE OF log1p, expm1, arctan, arcsin AND tan AS RECORDED OPERATIONS (audit w1474a), y the node's value: y + 1 and
    1 + y y for expm1 and tan; 1 / (1 + x), 1 / (1 + x x) and 1 / sqrt((1 - x) (1 + x)) for the others: the first-order rule's
    operations in its order (core/elementary_words.mojo `uelementary_slope`), each differentiable again."""
    var one = tape.scalar(ex, Float32(1))
    if function == EW_EXPM1:
        return tape.add(ex, y, one)
    if function == EW_TAN:
        return tape.add(ex, one, tape.multiply(ex, y, y))
    var under = x
    if function == EW_ARCTAN:
        under = tape.multiply(ex, x, x)
    under = tape.add(ex, one, under)
    if function != EW_LOG1P and function != EW_ARCTAN:
        var less = tape.subtract(ex, one, x)
        under = tape.sqrt(ex, tape.multiply(ex, less, under))
    return tape.divide(ex, one, under)


def _pair_term[E: Exec](
    mut tape: Tape, mut ex: E, i: Int, g: Tensor, edge: Int, kind: Int,
) raises -> Tensor:
    """THE VJP TERM OF A PAIR OF THE IMPORT FAMILY AT EVERY OUTPUT ELEMENT (lane w1301c), before the fold of a broadcast
    operand: pow of two tensors, minimum, maximum, prelu, as recorded operations with the fused rule's guards and
    weights (autograd/import_ops.mojo `imp_binary_vjp_value`). The comparisons that make a guard or a weight are nodes
    whose own VJP is zero, so the guard is a constant of the graph."""
    var n = tape._nodes[i]
    var a = tape._handle(tape._parents[n.start])
    var b = tape._handle(tape._parents[n.start + 1])
    var zero = tape.scalar(ex, Float32(0))
    var one = tape.scalar(ex, Float32(1))
    if kind == IMP_POW:
        # audit w1333: EACH GUARDED BRANCH IS COMPUTED ON AN OPERAND MADE SAFE FIRST. A `where` routes the upstream of a
        # second backward, so the branch that is not read is sent 0; where that branch holds an infinity (a^(-1) at
        # a = 0, log 0), its own VJP is 0 times that infinity, a NaN, which then reaches the operand's gradient and,
        # through the fold of a broadcast operand, every element it was repeated to. With the exponent read as 1 where
        # it is 0 and the base as 1 where the guard is, the branch that is not read holds a finite number (1, and log 1
        # = 0) and its VJP is 0. The first-order words are the ones the form before gave: where a guard does not hold
        # the safe operand is the operand.
        if edge == 0:
            # g * (b * a^(b - 1)); 0 where b = 0 (the fused rule: 0 * a^(-1) is no number at a = 0)
            var live = imp_binary(tape, ex, b, zero, IMP_NE)
            var exponent = imp_where(tape, ex, live, b, one)
            var lower = tape.subtract(ex, exponent, one)
            var power = imp_binary(tape, ex, a, lower, IMP_POW)
            var base_slope = rankn_binary(tape, ex, exponent, power, MULTIPLY)
            var base_term = rankn_binary(tape, ex, g, base_slope, MULTIPLY)
            return imp_where(tape, ex, live, base_term, zero)
        # g * (z * log a); 0 where a = 0 and b >= 0 (the fused rule: 0 * log 0 is no number)
        var z = tape._handle(i)
        var at_zero = imp_binary(tape, ex, a, zero, IMP_EQ)
        var upward = imp_binary(tape, ex, b, zero, IMP_GE)
        var dead = imp_binary(tape, ex, at_zero, upward, IMP_AND)
        var base = imp_where(tape, ex, dead, one, a)
        var logged = tape.log(ex, base)
        var exponent_slope = rankn_binary(tape, ex, z, logged, MULTIPLY)
        var exponent_term = rankn_binary(tape, ex, g, exponent_slope, MULTIPLY)
        return imp_where(tape, ex, dead, zero, exponent_term)
    if kind == IMP_MINIMUM or kind == IMP_MAXIMUM:
        # the fused rule's weight of this operand: 1/2 at a tie, 1 where it is taken or is a NaN, else 0
        var mine = a
        var other = b
        if edge == 1:
            mine = b
            other = a
        var tie = imp_binary(tape, ex, mine, other, IMP_EQ)
        var taken = imp_binary(tape, ex, mine, other, IMP_GT if kind == IMP_MAXIMUM else IMP_LT)
        var no_number = imp_binary(tape, ex, mine, mine, IMP_NE)
        var half = tape.scale(ex, tie, Float32(0.5))
        var weight = rankn_binary(tape, ex, half, taken, ADD)
        weight = rankn_binary(tape, ex, weight, no_number, ADD)
        return rankn_binary(tape, ex, g, weight, MULTIPLY)
    # IMP_PRELU: a the input, b the slope
    var above = _side(tape, ex, a)
    var below = tape.subtract(ex, one, above)
    if edge == 0:
        var low = rankn_binary(tape, ex, below, b, MULTIPLY)
        var slope = rankn_binary(tape, ex, above, low, ADD)
        return rankn_binary(tape, ex, g, slope, MULTIPLY)
    var reach = tape.multiply(ex, below, a)
    return rankn_binary(tape, ex, g, reach, MULTIPLY)


def lower_import_vjp[E: Exec](mut tape: Tape, mut ex: E, i: Int, upstream: Tensor, edge: Int) raises -> Tensor:
    """The VJP of the import-family (or lgamma, digamma) node i into its input `edge` for the upstream gradient
    `upstream`, as recorded operations (the module note): a tensor with the input's count of rows and columns. A kind
    that is not served is refused in words."""
    var n = tape._nodes[i]
    var parent = tape._parents[n.start + edge]
    var parent_shape = tape._shapes[parent]
    var node_shape = tape._shapes[i]
    var kind = n.saved.i1
    if not import_recorded(n.op, n.saved):
        raise Error(import_refusal(n.op, n.saved))
    if n.op == CUSTOM + NN_SCATTER_ND_TAG:
        return _scatter_add_recorded(tape, ex, i, upstream, edge)  # (lane w1453)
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
        if not unary_has_gradient(kind):
            # floor, ceil, round, sign, logical_not, "is not zero": piecewise constant
            return _zeros(tape, ex, parent_shape)
        if kind == IMP_SOFTSIGN:
            # g / (1 + |x|)^2: the fused rule's own quotient of the upstream
            var size = imp_unary(tape, ex, x, IMP_ABS)
            var wide = tape.add(ex, tape.scalar(ex, Float32(1)), size)
            return tape.divide(ex, upstream, tape.multiply(ex, wide, wide))
        # every activation (lane w1301b, w1301c)
        return tape.multiply(ex, upstream, _activation_slope(tape, ex, x, kind, n.saved.f0, n.saved.f1))
    if n.op == CUSTOM + SPF_TAG_UNARY:
        # lane w1301c: lgamma' = digamma and digamma' = trigamma, each a NODE of the special family (its own VJP is
        # the family's first-order rule), where the fused rule computed the word inside its kernel
        var x = tape._handle(parent)
        if kind >= SPF_ELEMENTARY:
            return tape.multiply(ex, upstream, _elementary_slope(tape, ex, kind - SPF_ELEMENTARY, x, tape._handle(i)))
        var slope = spf_unary(tape, ex, x, SPF_DIGAMMA if kind == SPF_LGAMMA else SPF_TRIGAMMA)
        return tape.multiply(ex, upstream, slope)
    var g = rn_as_shape(tape, ex, upstream, node_shape)
    if n.op == CUSTOM + IMP_TAG_ARGMAX:
        return _zeros(tape, ex, parent_shape)
    if n.op == CUSTOM + IMP_TAG_EXPAND:
        return fold_nd(tape, ex, g, node_shape, parent_shape)
    if n.op == CUSTOM + IMP_TAG_PAD:
        # the pad of the opposite signs (a crop where the forward padded, zeros where it cropped): the pads are the
        # forward's numbers (autograd/import_api.mojo `imp_pad`: saved.i1 .. i8)
        var back = List[Int]()
        for k in range(parent_shape.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
            back.append(-_signed32(_saved_int(n.saved, k)))
        for k in range(parent_shape.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
            back.append(-_signed32(_saved_int(n.saved, k) >> 32))
        return imp_pad(tape, ex, g, back, Float32(0))
    if n.op == CUSTOM + IMP_TAG_CUMSUM:
        # the running sum of the upstream the other way, the same exclusive flag (the fused rule); the axis is read
        # from the node's outer count, length and inner count (saved.i1 .. i3)
        var axis = -1
        var before = 1
        for k in range(node_shape.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
            if (axis < 0 and before == n.saved.i1 and node_shape.d[k] == n.saved.i2
                    and before * n.saved.i2 * n.saved.i3 == node_shape.count()):
                axis = k
            before *= node_shape.d[k]
        if axis < 0:
            raise Error("autograd: internal: create_graph read no axis from a cumsum's node")
        return imp_cumsum(tape, ex, g, axis, n.saved.i5 == 1, n.saved.i4 == 0)
    # two operands, and where
    if kind == IMP_WHERE:
        if edge == 2:
            return _zeros(tape, ex, parent_shape)  # the condition: nothing passes
        var condition = tape._handle(tape._parents[n.start + 2])
        var nothing = tape.scalar(ex, Float32(0))
        var ids = n.saved.i8 == _CONDITION_IDS
        var routed = g
        if edge == 0:
            routed = imp_where(tape, ex, condition, g, nothing, ids)
        else:
            routed = imp_where(tape, ex, condition, nothing, g, ids)
        return fold_nd(tape, ex, routed, node_shape, parent_shape)
    if kind == IMP_POW or kind == IMP_MINIMUM or kind == IMP_MAXIMUM or kind == IMP_PRELU:
        var term = _pair_term(tape, ex, i, g, edge, kind)
        return fold_nd(tape, ex, term, node_shape, parent_shape)
    # a comparison, logical and / or: nothing passes
    return _zeros(tape, ex, parent_shape)
