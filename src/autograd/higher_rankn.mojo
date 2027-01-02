# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HIGHER-ORDER GRADIENTS THROUGH THE RANK-N FAMILY: THE RECORDED BACKWARD OF ITS NODES (lane w1301c, 2027-01-01;
~/mojolearn-evidence/w1301/second_order.tsv, the row "(T) the rank-N family").

The recorded backward (autograd/higher.mojo `lower_vjp`) refused every node of the rank-N family: a permutation (the
tape kind PERMUTE_N) had no rule there, and the others are custom nodes ("a fused kernel with a first-order rule only").
A program of tensors above two dimensions therefore stopped a second derivative at its first such node, and so did
every program made by Program.vmap, whose nodes are these (the units' axis is one more axis): Session.hvp, Session.jvp
and create_graph through a mapped program were refused.

WHAT IS WRITTEN, each VJP as the family's own forward operations, so the family is closed under differentiation (every
operation used below has its recorded form here, in autograd/higher.mojo or in autograd/higher_import.mojo):
  permute                        the upstream permuted back (`permute_recorded`; the order is read from the strides the
                                 view kept, `_permutation`)
  a pair with a middle axis broadcast (add, subtract, multiply, divide; tags 137 .. 140)
                                 the tape pair's own algebra (autograd/higher.mojo), then the sum over the axes the
                                 operand was repeated along (`fold_nd`: the rank-N sum)
  sum, mean over axes (141, 142) the upstream times a constant of the operand's shape that holds the factor (a
                                 broadcasting product: its own VJP is the sum again)
  max over axes (143)            the upstream times the 0 / 1 mask of the positions the forward took (the family's own
                                 VJP kernel run on ones: the tie rule is the forward's, the first position)
  the batched product (152)      G @ Y^T and X^T @ G as batched products, summed over the leading axes an operand was
                                 repeated along
  concat (160)                   the slice of the upstream an operand filled
  narrow, split, a slice with a step (161)
                                 the upstream between zeros (a slice with a step: zeros between its slices too)
  flip (162)                     the upstream flipped
  take, index, embedding         (the tape kind EMBEDDING) the one-hot matrix of the ids, transposed, times the upstream;
                                 a padding row gets zeros, scale_grad_by_freq divides a row by its count
  conv2d, conv1d (176)           dX: the upstream spread by the step, padded, convolved with the kernel flipped and its
                                 channel axes exchanged; dW: x convolved with the upstream as the kernel (step and tap
                                 spacing exchanged); the bias: the sum over the batch and the image. Groups included
  avg_pool (178)                 the upstream over the window's size, set back by the transposed convolution with a
                                 kernel of ones a channel
  max_pool (177)                 the upstream routed to each window's winner: the windows unfolded by a convolution with
                                 a one-hot kernel, a 0 / 1 mask from the winners the forward kept, the transposed
                                 convolution back
  softmax along an axis          a permutation, the tape's softmax, the permutation back: served by the rows above
WHAT IS NOT, refused in words: a convolution or a pool over a volume (rank 5); a pool that is not the plain one (taps
apart, the size rounded up, an average that leaves the padding out, a divisor given); batch norm (179) and the direct
3-D convolutions (180, 181), which have no recorded form (autograd/higher_ops.mojo `higher_refusal`).

FIRST-ORDER VALUES UNDER create_graph may differ from the fused rule's in a few words, as autograd/higher.mojo says of
its own kinds (one version, every vendor together; every operation here is a tape operation whose kernel is already
the same on every vendor): a sum over repeated axes is the rank-N fold where the fused rule's chain is the product's
own; an embedding's rows are summed by a product of matrices where the fused rule adds them in ascending position; a
pool's and a convolution's terms are added in a convolution's order.

CARE: reached by a recorded backward alone (create_graph, Session.hvp and jvp, the double pull), from the branches of
`lower_vjp` that these kinds alone take. Once a node and edge of such a backward; no first-order backward reaches it.
What the forwards pay for it: five float stores a recorded narrow, seven a recorded convolution, seven integer stores a
recorded pool (the steps, pads and windows as numbers of the host; the descriptors hold them on the device alone).
State: none. Unsafe memory operations: none."""
from std.collections import Array
from sequence.exec_trait import Exec
from sequence.ops import Args
from autograd.higher_loss_ops import onehot_into
from autograd.import_api import imp_binary, imp_cumsum, imp_pad, imp_where
from autograd.import_ops import IMP_ARGMAX_FLOAT, IMP_EQ, IMP_MAXIMUM, OP_IMP_ARGMAX
from autograd.ops import AXIS_ROWS, CUSTOM, DIVIDE, MULTIPLY, SUBTRACT, TRANSPOSE
from autograd.rankn import RN_MAX_RANK, ShapeN, rn_shape
from autograd.rankn_api import rn_as_shape, rn_inverse
from autograd.rankn_bmm import RN_BMM, rankn_matmul
from autograd.rankn_conv import _rankn_conv
from autograd.rankn_fold import RN_TAG_BINARY, RN_TAG_MAX, RN_TAG_MEAN, RN_TAG_SUM, rankn_binary, rankn_sum
from autograd.rankn_fold_ops import OP_RN_MAX_VJP
from autograd.rankn_layout import rankn_concat, rankn_flip, rankn_narrow
from autograd.rankn_layout_ops import RN_CONCAT, RN_FLIP, RN_NARROW
from autograd.rules_conv2d import RN_AVGPOOL2D, RN_CONV2D, RN_MAXPOOL2D
from autograd.session_ops_extra_rules import SOX_LSE_TAG  # lane w1446: logsumexp's node (a leaf of rules: tape and operations)
from autograd.tape import Tape, Tensor, _fill

#: what a shape made here is called in a refusal of its dimensions
comptime _WHAT = "create_graph"
#: the whole numbers a float32 word holds exactly lie below this (an id, a place in an image's plane)
comptime _EXACT = 1 << 24


def rankn_recorded(op: Int) -> Bool:
    """Whether the custom node of kind `op` is a node of the rank-N family whose recorded backward is written here (the
    module note). Asked once an active custom node of a recorded backward, before any launch."""
    var tag = op - CUSTOM
    if tag > RN_TAG_BINARY and tag <= RN_TAG_BINARY + DIVIDE:
        return True
    return (tag == RN_TAG_SUM or tag == RN_TAG_MEAN or tag == RN_TAG_MAX or tag == RN_BMM or tag == RN_CONCAT
            or tag == RN_NARROW or tag == RN_FLIP or tag == RN_CONV2D or tag == RN_MAXPOOL2D or tag == RN_AVGPOOL2D
            or tag == SOX_LSE_TAG)


def _filled[E: Exec](mut tape: Tape, mut ex: E, shape: ShapeN, value: Float32) raises -> Tensor:
    """A constant tensor of `shape` that holds `value` everywhere (no graph: a leaf that requires no gradient)."""
    var count = shape.count()
    var words = tape._alloc(ex, count)
    _fill(ex, words, count, value)
    return tape.variable_nd(ex, words, shape, False)


def fold_nd[E: Exec](mut tape: Tape, mut ex: E, c: Tensor, big: ShapeN, small: ShapeN) raises -> Tensor:
    """c (which holds the elements of shape `big`) summed over the axes along which a tensor of shape `small` was
    repeated to make `big` (NumPy's rule: `small` aligned from the right, an axis of 1 or a missing axis repeated), in
    the shape `small`: the VJP of a broadcast. The sum is the rank-N sum (autograd/rankn_fold.mojo `rankn_sum`), which
    is the tape's blocked fold on a matrix view wherever the axes allow it. c itself, viewed, where nothing was
    repeated."""
    var whole = rn_as_shape(tape, ex, c, big)
    if big.count() == small.count():
        return rn_as_shape(tape, ex, whole, small)
    var axes = List[Int]()
    var lead = big.ndim - small.ndim
    for j in range(big.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
        var k = j - lead
        var own = 1
        if k >= 0 and k < small.ndim:
            own = small.d[k]
        if own != big.d[j]:
            axes.append(j)
    var folded = rankn_sum(tape, ex, whole, axes)
    return rn_as_shape(tape, ex, folded, small)


# ---------------------------------------------------------------- permute
def _permutation(tape: Tape, i: Int) raises -> List[Int]:
    """The order of permutation node i: axis j of the node is axis order[j] of its operand. The tape keeps a permutation
    as a strided view (autograd/tape.mojo `Tape.permute`: saved.i1 .. i8 the strides of the operand's words along the
    node's axes), not its order; the order is read back by matching each of the node's strides and extents with the
    operand's. The operand's strides are the ones the view was recorded over (`Tape.operand_nd`): its own row-major
    strides where the view reads the operand's dense words, the operand's own view strides where the operand was a
    pending view then (the node's source is the operand's source). Two axes that match alike have one stride and one
    extent, so either order is the same view."""
    var n = tape._nodes[i]
    var parent = tape._parents[n.start]
    var p = tape._nodes[parent]
    var s = tape._shapes[parent]
    var o = tape._shapes[i]
    var over = s.strides()
    if Int(n.saved.p0) != Int(p.value):
        if p.op == TRANSPOSE:
            # (`operand_nd`: element (r, c) of a pending transpose is the source's (c, r))
            over = Array[Int, RN_MAX_RANK](fill=0)
            over[0] = 1
            over[1] = p.rows
        else:
            over = tape._view_strides(parent)
    var mine = tape._view_strides(i)
    var used = Array[Bool, RN_MAX_RANK](fill=False)
    var order = List[Int]()
    for j in range(o.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
        var found = -1
        for k in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
            if found < 0 and not used[k] and over[k] == mine[j] and s.d[k] == o.d[j]:
                found = k
        if found < 0:
            raise Error("autograd: internal: create_graph could not read a permutation's order from its strides")
        used[found] = True
        order.append(found)
    return order^


def permute_recorded[E: Exec](mut tape: Tape, mut ex: E, i: Int, upstream: Tensor) raises -> Tensor:
    """The VJP of permutation node i as a recorded operation: the upstream permuted back, in the operand's shape."""
    var order = _permutation(tape, i)
    var so = tape._shapes[i]
    var g = rn_as_shape(tape, ex, upstream, so)
    var back = rn_inverse(order)
    return tape.permute(ex, g, back)


# ---------------------------------------------------------------- pairs, sums, max
def _pair_recorded[E: Exec](mut tape: Tape, mut ex: E, i: Int, upstream: Tensor, edge: Int) raises -> Tensor:
    """A rank-N pair's VJP (add, subtract, multiply, divide with a middle axis broadcast): the tape pair's algebra
    (autograd/higher.mojo `lower_vjp`: g; -g; g times the other operand; g / y; -(g z) / y), then the fold."""
    var n = tape._nodes[i]
    var op = n.saved.i1
    var so = tape._shapes[i]
    var left = tape._handle(tape._parents[n.start])
    var right = tape._handle(tape._parents[n.start + 1])
    var to = tape._shapes[tape._parents[n.start + edge]]
    var g = rn_as_shape(tape, ex, upstream, so)
    var term = g
    if op == SUBTRACT:
        if edge == 1:
            term = tape.scale(ex, g, Float32(-1))
    elif op == MULTIPLY:
        if edge == 0:
            term = rankn_binary(tape, ex, g, right, MULTIPLY)
        else:
            term = rankn_binary(tape, ex, g, left, MULTIPLY)
    elif op == DIVIDE:
        if edge == 0:
            term = rankn_binary(tape, ex, g, right, DIVIDE)
        else:
            var z = tape._handle(i)
            var gz = rankn_binary(tape, ex, g, z, MULTIPLY)
            var q = rankn_binary(tape, ex, gz, right, DIVIDE)
            term = tape.scale(ex, q, Float32(-1))
    return fold_nd(tape, ex, term, so, to)


def _sum_recorded[E: Exec](mut tape: Tape, mut ex: E, i: Int, upstream: Tensor) raises -> Tensor:
    """A rank-N sum's or mean's VJP: the upstream (the kept shape) times a constant of the operand's shape that holds
    the node's factor (1, or 1 / the count): the first-order kernel's word, mul(upstream, factor), as a broadcasting
    product, whose own VJP is the sum over the same axes."""
    var n = tape._nodes[i]
    var sx = tape._shapes[tape._parents[n.start]]
    var so = tape._shapes[i]
    var g = rn_as_shape(tape, ex, upstream, so)
    var factor = _filled(tape, ex, sx, n.saved.f0)
    return rankn_binary(tape, ex, g, factor, MULTIPLY)


def _max_recorded[E: Exec](mut tape: Tape, mut ex: E, i: Int, upstream: Tensor) raises -> Tensor:
    """A rank-N max's VJP: the upstream times the 0 / 1 mask of the positions the forward took. The mask is the
    family's own VJP kernel (OP_RN_MAX_VJP) run on an upstream of ones into zeros, with the argmax the forward kept: a
    constant of the graph (the second derivative through a max is that of the side taken)."""
    var n = tape._nodes[i]
    var sx = tape._shapes[tape._parents[n.start]]
    var kept = n.saved.i0
    var ones = tape._alloc(ex, kept)
    _fill(ex, ones, kept, Float32(1))
    var words = tape._alloc(ex, sx.count())
    _fill(ex, words, sx.count())
    var a = Args()
    a.p0 = ones
    a.p1 = words
    a.p3 = n.saved.p10
    a.p11 = n.saved.p11
    ex.launch[OP_RN_MAX_VJP](a, kept)
    var mask = tape.variable_nd(ex, words, sx, False)
    var so = tape._shapes[i]
    var g = rn_as_shape(tape, ex, upstream, so)
    return rankn_binary(tape, ex, g, mask, MULTIPLY)


# ---------------------------------------------------------------- the batched product
def _last_two_exchanged[E: Exec](mut tape: Tape, mut ex: E, t: Tensor) raises -> Tensor:
    """t with its last two axes exchanged (a view)."""
    var nd = tape.shape_of(t).ndim
    var order = List[Int]()
    for k in range(nd - 2):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
        order.append(k)
    order.append(nd - 1)
    order.append(nd - 2)
    return tape.permute(ex, t, order)


def _product_recorded[E: Exec](mut tape: Tape, mut ex: E, i: Int, upstream: Tensor, edge: Int) raises -> Tensor:
    """The batched product's VJPs as batched products: dX = G @ Y^T, dY = X^T @ G (the transposes are views), then the
    sum over the leading axes the operand was repeated along. An operand of one dimension is its row, as the forward
    reads it (autograd/rankn_bmm.mojo `_mat`)."""
    var n = tape._nodes[i]
    var x_at = tape._parents[n.start]
    var y_at = tape._parents[n.start + 1]
    var so = tape._shapes[i]
    var sx = tape._shapes[x_at]
    var sy = tape._shapes[y_at]
    var x = tape._handle(x_at)
    var y = tape._handle(y_at)
    var g = rn_as_shape(tape, ex, upstream, so)
    if edge == 0:
        var yt = _last_two_exchanged(tape, ex, y)
        var dx = rankn_matmul(tape, ex, g, yt)
        var sdx = tape.shape_of(dx)
        return fold_nd(tape, ex, dx, sdx, sx)
    if sx.ndim < 2:
        x = tape.view_nd(ex, x, ShapeN.matrix(1, sx.count()))
    var xt = _last_two_exchanged(tape, ex, x)
    var dy = rankn_matmul(tape, ex, xt, g)
    var sdy = tape.shape_of(dy)
    return fold_nd(tape, ex, dy, sdy, sy)


# ---------------------------------------------------------------- concat, narrow, flip
def _with_axis(s: ShapeN, axis: Int, extent: Int) raises -> ShapeN:
    """s with the extent of `axis` replaced."""
    var dims = List[Int]()
    for k in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
        dims.append(extent if k == axis else s.d[k])
    return rn_shape(dims, _WHAT)


def _spread[E: Exec](mut tape: Tape, mut ex: E, g: Tensor, axis: Int, step: Int) raises -> Tensor:
    """g with step - 1 zeros behind each of its slices along `axis` (the axis becomes step times as long): the
    transpose of taking every step-th slice. One view, one constant, one concatenation along a new axis behind `axis`,
    one view. g itself for a step of 1."""
    if step == 1:
        return g
    var s = tape.shape_of(g)
    if s.ndim + 1 > RN_MAX_RANK:
        raise Error("autograd: create_graph cannot differentiate a second time through a slice with a step, or a "
                    + "convolution with a step, of a tensor of " + String(RN_MAX_RANK) + " dimensions: its recorded "
                    + "form needs one more axis; take the first-order gradient")
    var apart = List[Int]()
    var between = List[Int]()
    for k in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
        apart.append(s.d[k])
        between.append(s.d[k])
        if k == axis:
            apart.append(1)
            between.append(step - 1)
    var one = tape.view_nd(ex, g, rn_shape(apart, _WHAT))
    var parts = List[Tensor]()
    parts.append(one)
    parts.append(_filled(tape, ex, rn_shape(between, _WHAT), Float32(0)))
    var both = rankn_concat(tape, ex, parts, axis + 1)
    return tape.view_nd(ex, both, _with_axis(s, axis, s.d[axis] * step))


def _narrow_recorded[E: Exec](mut tape: Tape, mut ex: E, i: Int, upstream: Tensor) raises -> Tensor:
    """A narrow's VJP: the upstream at its slices of the operand's axis, zeros elsewhere, as a concatenation (a slice
    with a step: `_spread` first). The axis, the first slice and the step are the forward's numbers (autograd/
    rankn_layout.mojo `rankn_narrow`: saved.f0 .. f4)."""
    var n = tape._nodes[i]
    var sx = tape._shapes[tape._parents[n.start]]
    var so = tape._shapes[i]
    var axis = Int(n.saved.f0)
    var start = Int(n.saved.f1) + (Int(n.saved.f3) << 24)
    var step = Int(n.saved.f2) + (Int(n.saved.f4) << 24)
    if step < 1 or axis < 0 or axis >= so.ndim or so.ndim != sx.ndim:
        raise Error("autograd: internal: create_graph read no axis and step from a slice's node")
    var g = rn_as_shape(tape, ex, upstream, so)
    var body = _spread(tape, ex, g, axis, step)
    var covered = so.d[axis] * step
    var after = sx.d[axis] - start - covered
    if after < 0:
        # (the last slice's zeros lie past the operand's end)
        body = rankn_narrow(tape, ex, body, axis, 0, covered + after)
        after = 0
    var parts = List[Tensor]()
    if start > 0:
        parts.append(_filled(tape, ex, _with_axis(sx, axis, start), Float32(0)))
    parts.append(body)
    if after > 0:
        parts.append(_filled(tape, ex, _with_axis(sx, axis, after), Float32(0)))
    if len(parts) == 1:
        return rn_as_shape(tape, ex, body, sx)
    return rankn_concat(tape, ex, parts, axis)


def _concat_recorded[E: Exec](mut tape: Tape, mut ex: E, i: Int, upstream: Tensor, edge: Int) raises -> Tensor:
    """A concat's VJP into operand `edge`: the slice of the upstream that operand filled."""
    var n = tape._nodes[i]
    var axis = n.saved.i1
    var first = 0
    for j in range(edge):  # driver-loop: over concat operands
        first += tape._shapes[tape._parents[n.start + j]].d[axis]
    var own = tape._shapes[tape._parents[n.start + edge]]
    var so = tape._shapes[i]
    var g = rn_as_shape(tape, ex, upstream, so)
    var piece = rankn_narrow(tape, ex, g, axis, first, own.d[axis])
    return rn_as_shape(tape, ex, piece, own)


# ---------------------------------------------------------------- take, index, embedding
def embedding_recorded[E: Exec](mut tape: Tape, mut ex: E, i: Int, upstream: Tensor) raises -> Tensor:
    """The VJP of embedding node i (Tape.embedding; take and index are compositions over it) into its table, as recorded
    operations: hot^T @ upstream, hot the (positions, rows) one-hot matrix of the ids, a constant. The ids are the
    node's own (saved.p0: int32 words), made float values on the device; a position that picked the padding row is
    given a code outside the rows (a zero row of the one-hot matrix); scale_grad_by_freq divides a row by the count
    of positions that picked it. The one-hot matrix holds positions x rows words."""
    var n = tape._nodes[i]
    var count = n.saved.i0
    var vocab = n.saved.i1
    var width = n.saved.i2
    if vocab > _EXACT:
        raise Error("autograd: create_graph cannot differentiate a second time through a lookup in a table of more than "
                    + String(_EXACT) + " rows: a row's number is a float32 value in its recorded form; take the "
                    + "first-order gradient")
    var codes = tape._alloc(ex, count)
    var a = Args()
    a.p0 = n.saved.p0
    a.p1 = codes
    a.i1 = IMP_ARGMAX_FLOAT
    ex.launch[OP_IMP_ARGMAX](a, count)  # (int32 words to float values: the kernel argmax's float form runs)
    var picked = tape.variable(ex, codes, count, 1, False)
    if n.saved.i3 >= 0:
        var padding = tape.scalar(ex, Float32(n.saved.i3))
        var hit = imp_binary(tape, ex, picked, padding, IMP_EQ)
        var outside = tape.scalar(ex, Float32(-1))
        picked = imp_where(tape, ex, hit, outside, picked)
    var words = tape._alloc(ex, count * vocab)
    var from_codes = tape.value_of(ex, picked)
    onehot_into(ex, from_codes, words, count, vocab)
    var hot = tape.variable(ex, words, count, vocab, False)
    var g = rn_as_shape(tape, ex, upstream, ShapeN.matrix(count, width))
    var hot_t = tape.transpose(ex, hot)
    var d = tape.matmul(ex, hot_t, g)
    if n.saved.i5 == 1:
        var counts = tape.sum(ex, hot, AXIS_ROWS)
        var column = tape.transpose(ex, counts)
        var one = tape.scalar(ex, Float32(1))
        var per = imp_binary(tape, ex, column, one, IMP_MAXIMUM)
        d = tape.divide(ex, d, per)
    return d


# ---------------------------------------------------------------- conv2d and the pools
def _conv_dx[E: Exec](
    mut tape: Tape, mut ex: E, g: Tensor, w: Tensor, sx: ShapeN, groups: Int, step_h: Int, step_w: Int, pad_h: Int,
    pad_w: Int, gap_h: Int, gap_w: Int,
) raises -> Tensor:
    """THE TRANSPOSED CONVOLUTION AS A CONVOLUTION: the VJP into x (shape sx = (N, C, H, W)) of conv2d(x, w) with the
    given steps, pads, tap spacings and groups, for the upstream g (N, OC, OH, OW) and the kernel w (OC, C / groups,
    KH, KW), written with the family's forward operations:
        dx[n, c, h, w] = sum over o, i, j, kh, kw with i step - pad + kh gap = h of g[n, o, i, j] w[o, c, kh, kw]
    g is spread by the step (`_spread`: zeros between its rows and columns), padded by gap (K - 1) - pad before and by
    what brings the answer to H and W after (a negative pad crops: autograd/import_api.mojo `imp_pad`), and convolved
    at step 1 and the same tap spacing with the kernel whose two channel axes are exchanged (inside each group) and
    whose taps are flipped."""
    var sg = tape.shape_of(g)
    var sk = tape.shape_of(w)
    var out_channels = sk.d[0]
    var per_group = sk.d[1]
    var KH = sk.d[2]
    var KW = sk.d[3]
    var reach_h = gap_h * (KH - 1)
    var reach_w = gap_w * (KW - 1)
    var z = _spread(tape, ex, g, 2, step_h)
    z = _spread(tape, ex, z, 3, step_w)
    var before_h = reach_h - pad_h
    var before_w = reach_w - pad_w
    var after_h = sx.d[2] + pad_h - sg.d[2] * step_h
    var after_w = sx.d[3] + pad_w - sg.d[3] * step_w
    if before_h != 0 or before_w != 0 or after_h != 0 or after_w != 0:
        var pads: List[Int] = [0, 0, before_h, before_w, 0, 0, after_h, after_w]
        z = imp_pad(tape, ex, z, pads, Float32(0))
    var turned = w
    if groups == 1:
        var swap: List[Int] = [1, 0, 2, 3]
        turned = tape.permute(ex, w, swap)
    else:
        var five: List[Int] = [groups, out_channels // groups, per_group, KH, KW]
        var w5 = tape.view_nd(ex, w, rn_shape(five, _WHAT))
        var order: List[Int] = [0, 2, 1, 3, 4]
        var p5 = tape.permute(ex, w5, order)
        var four: List[Int] = [groups * per_group, out_channels // groups, KH, KW]
        turned = tape.view_nd(ex, p5, rn_shape(four, _WHAT))
    turned = rankn_flip(tape, ex, turned, (1 << 2) | (1 << 3))
    var none: Optional[Tensor] = None
    var dx = _rankn_conv(tape, ex, z, turned, none, 1, 1, 0, 0, groups, gap_h, gap_w)
    return rn_as_shape(tape, ex, dx, sx)


def _conv_dw[E: Exec](
    mut tape: Tape, mut ex: E, g: Tensor, x: Tensor, sk: ShapeN, groups: Int, step_h: Int, step_w: Int, pad_h: Int,
    pad_w: Int, gap_h: Int, gap_w: Int,
) raises -> Tensor:
    """The VJP into the kernel (shape sk = (OC, C / groups, KH, KW)) of conv2d(x, w), as a convolution:
        dw[o, c, kh, kw] = sum over n, i, j of g[n, o, i, j] x[n, c of o's group, i step - pad + kh gap, ...]
    x with its batch as channels ((C / groups, groups N, H, W): the batch a group) convolved with the upstream as the
    kernel ((OC, N, OH, OW)), the step and the tap spacing exchanged; the taps past KH and KW (where the forward's
    size was rounded down) are left out; the two leading axes exchanged back."""
    var sx = tape.shape_of(x)
    var swap: List[Int] = [1, 0, 2, 3]
    var turned = x
    if groups == 1:
        turned = tape.permute(ex, x, swap)
    else:
        var five: List[Int] = [sx.d[0], groups, sk.d[1], sx.d[2], sx.d[3]]
        var x5 = tape.view_nd(ex, x, rn_shape(five, _WHAT))
        var order: List[Int] = [2, 1, 0, 3, 4]
        var p5 = tape.permute(ex, x5, order)
        var four: List[Int] = [sk.d[1], groups * sx.d[0], sx.d[2], sx.d[3]]
        turned = tape.view_nd(ex, p5, rn_shape(four, _WHAT))
    var kernel = tape.permute(ex, g, swap)
    var none: Optional[Tensor] = None
    var c = _rankn_conv(tape, ex, turned, kernel, none, gap_h, gap_w, pad_h, pad_w, groups, step_h, step_w)
    var sc = tape.shape_of(c)
    if sc.d[2] > sk.d[2]:
        c = rankn_narrow(tape, ex, c, 2, 0, sk.d[2])
    if sc.d[3] > sk.d[3]:
        c = rankn_narrow(tape, ex, c, 3, 0, sk.d[3])
    var dw = tape.permute(ex, c, swap)
    return rn_as_shape(tape, ex, dw, sk)


def _conv_recorded[E: Exec](mut tape: Tape, mut ex: E, i: Int, upstream: Tensor, edge: Int) raises -> Tensor:
    """conv2d's (and conv1d's: the same node over (N, C, 1, L)) VJPs as recorded operations: `_conv_dx`, `_conv_dw`,
    and for the bias the sum of the upstream over the batch and the image. The steps, pads and tap spacings are the
    forward's numbers (autograd/rankn_conv.mojo `_rankn_conv`: saved.f0 .. f6)."""
    var n = tape._nodes[i]
    var so = tape._shapes[i]
    if n.saved.f6 != Float32(1) or so.ndim != 4:
        raise Error("autograd: create_graph cannot differentiate a second time through a convolution over a volume "
                    + "(conv3d): its recorded form is written for images (N, C, H, W) and sequences (N, C, L); take "
                    + "the first-order gradient")
    var step_h = Int(n.saved.f0)
    var step_w = Int(n.saved.f1)
    var pad_h = Int(n.saved.f2)
    var pad_w = Int(n.saved.f3)
    var gap_h = Int(n.saved.f4)
    var gap_w = Int(n.saved.f5)
    var groups = n.saved.i8
    var x_at = tape._parents[n.start]
    var w_at = tape._parents[n.start + 1]
    var sx = tape._shapes[x_at]
    var sk = tape._shapes[w_at]
    var x = tape._handle(x_at)
    var w = tape._handle(w_at)
    var g = rn_as_shape(tape, ex, upstream, so)
    if edge == 0:
        return _conv_dx(tape, ex, g, w, sx, groups, step_h, step_w, pad_h, pad_w, gap_h, gap_w)
    if edge == 1:
        return _conv_dw(tape, ex, g, x, sk, groups, step_h, step_w, pad_h, pad_w, gap_h, gap_w)
    var sb = tape._shapes[tape._parents[n.start + 2]]
    var axes: List[Int] = [0, 2, 3]
    var total = rankn_sum(tape, ex, g, axes)
    return rn_as_shape(tape, ex, total, sb)


def _unfold_kernel[E: Exec](mut tape: Tape, mut ex: E, channels: Int, KH: Int, KW: Int) raises -> Tensor:
    """The kernel (channels KH KW, 1, KH, KW) of the convolution with groups = channels that UNFOLDS an image: output
    channel c KH KW + q of it is tap q of channel c's window (a 1 at tap q, zeros elsewhere). A constant of the graph;
    channels (KH KW)^2 words, written on the host once a pool node of a recorded backward (the kernel's own words: no
    data is read) and uploaded once."""
    var taps = KH * KW
    var values = List[Float32](length=channels * taps * taps, fill=Float32(0))
    for c in range(channels):  # driver-loop: over the kernel's channels (its own words, no data)
        for q in range(taps):  # small-loop(taps: a pool's window)
            values[(c * taps + q) * taps + q] = Float32(1)
    var dims: List[Int] = [channels * taps, 1, KH, KW]
    return tape.tensor_nd(ex, values, rn_shape(dims, _WHAT), False)


def _pool_recorded[E: Exec](mut tape: Tape, mut ex: E, i: Int, upstream: Tensor, largest: Bool) raises -> Tensor:
    """A pool's VJP as recorded operations (the module note). The window, steps and pads are the forward's numbers
    (autograd/rankn_conv.mojo `_pool_words`: saved.i0 .. i3, i6, i7; i8 = 1 for the plain pool this is written for)."""
    var n = tape._nodes[i]
    var sx = tape._shapes[tape._parents[n.start]]
    var so = tape._shapes[i]
    if n.saved.i8 != 1 or sx.ndim != 4:
        raise Error("autograd: create_graph cannot differentiate a second time through this pool: its recorded form "
                    + "is written for max_pool and avg_pool over images (N, C, H, W) and sequences (N, C, L) with taps "
                    + "one apart, the size rounded down and the whole window counted; take the first-order gradient")
    var channels = sx.d[1]
    var KH = n.saved.i0
    var KW = n.saved.i1
    var taps = KH * KW
    var g = rn_as_shape(tape, ex, upstream, so)
    if not largest:
        # each window's upstream over the window's size (the first-order kernel's division), set back on every element
        # of the window: the transposed convolution with a kernel of ones a channel
        var size = tape.scalar(ex, Float32(taps))
        var share = tape.divide(ex, g, size)
        var ones_dims: List[Int] = [channels, 1, KH, KW]
        var ones = _filled(tape, ex, rn_shape(ones_dims, _WHAT), Float32(1))
        return _conv_dx(tape, ex, share, ones, sx, channels, n.saved.i2, n.saved.i3, n.saved.i6, n.saved.i7, 1, 1)
    var plane = sx.d[2] * sx.d[3]
    if plane >= _EXACT:
        raise Error("autograd: create_graph cannot differentiate a second time through a max pool of an image of "
                    + String(_EXACT) + " elements or more: a winner's place is a float32 value in its recorded form; "
                    + "take the first-order gradient")
    # every element's place in its plane, from 1 (h W + w + 1): a running sum of ones along the flattened plane
    var flat_dims: List[Int] = [sx.d[0], channels, plane]
    var flat = _filled(tape, ex, rn_shape(flat_dims, _WHAT), Float32(1))
    var counted = imp_cumsum(tape, ex, flat, 2)
    var places = tape.view_nd(ex, counted, sx)
    var picks = _unfold_kernel(tape, ex, channels, KH, KW)
    var none: Optional[Tensor] = None
    var seen = _rankn_conv(tape, ex, places, picks, none, n.saved.i2, n.saved.i3, n.saved.i6, n.saved.i7, channels, 1,
                           1)
    var ss = tape.shape_of(seen)
    if ss.d[2] != so.d[2] or ss.d[3] != so.d[3]:
        raise Error("autograd: internal: create_graph unfolded a max pool's windows to another size than the pool's")
    # the winners the forward kept (int32 words: h W + w), as float values, and one more: a padded place reads 0
    var kept = so.count()
    var won = tape._alloc(ex, kept)
    var a = Args()
    a.p0 = n.saved.p10
    a.p1 = won
    a.i1 = IMP_ARGMAX_FLOAT
    ex.launch[OP_IMP_ARGMAX](a, kept)
    var one_tap: List[Int] = [sx.d[0], channels, 1, so.d[2], so.d[3]]
    var all_taps: List[Int] = [sx.d[0], channels, taps, so.d[2], so.d[3]]
    var as_channels: List[Int] = [sx.d[0], channels * taps, so.d[2], so.d[3]]
    var winner = tape.variable_nd(ex, won, rn_shape(one_tap, _WHAT), False)
    var one = tape.scalar(ex, Float32(1))
    var winner_place = tape.add(ex, winner, one)
    var seen5 = tape.view_nd(ex, seen, rn_shape(all_taps, _WHAT))
    var winner5 = rn_as_shape(tape, ex, winner_place, rn_shape(one_tap, _WHAT))
    var mask = imp_binary(tape, ex, seen5, winner5, IMP_EQ)
    var g5 = tape.view_nd(ex, g, rn_shape(one_tap, _WHAT))
    var routed = rankn_binary(tape, ex, mask, g5, MULTIPLY)
    var r4 = tape.view_nd(ex, routed, rn_shape(as_channels, _WHAT))
    return _conv_dx(tape, ex, r4, picks, sx, channels, n.saved.i2, n.saved.i3, n.saved.i6, n.saved.i7, 1, 1)


# ---------------------------------------------------------------- logsumexp
def _lse_recorded[E: Exec](mut tape: Tape, mut ex: E, i: Int, upstream: Tensor) raises -> Tensor:
    """logsumexp's VJP as recorded operations (lane w1446; audit w1430's T9, lane w1439's K7): the node's operand is x with
    the axis last (autograd/session_ops_extra.mojo `sox_logsumexp`: `moved`), rows x cols; y, the node's own value, and the
    upstream are rows x 1. d x = upstream * exp(x - y), the first-order kernel's softmax of the row written with y: a
    subtraction and a product that broadcast along the columns, and exp. y is the node itself, so a backward through
    this answer passes its first-order rule again: the second derivative of logsumexp, softmax's own slope."""
    var n = tape._nodes[i]
    var parent = tape._parents[n.start]
    var sx = tape._shapes[parent]
    var wide: List[Int] = [n.saved.i0, n.saved.i1]
    var tall: List[Int] = [n.saved.i0, 1]
    var rows_cols = rn_shape(wide, _WHAT)
    var rows_one = rn_shape(tall, _WHAT)
    var x = rn_as_shape(tape, ex, tape._handle(parent), rows_cols)
    var y = rn_as_shape(tape, ex, tape._handle(i), rows_one)
    var g = rn_as_shape(tape, ex, upstream, rows_one)
    var weights = tape.exp(ex, rankn_binary(tape, ex, x, y, SUBTRACT))
    var term = rankn_binary(tape, ex, g, weights, MULTIPLY)
    return rn_as_shape(tape, ex, term, sx)


# ---------------------------------------------------------------- entry
def lower_rankn_vjp[E: Exec](mut tape: Tape, mut ex: E, i: Int, upstream: Tensor, edge: Int) raises -> Tensor:
    """The VJP of the rank-N custom node i into its input `edge` for the upstream gradient `upstream`, as recorded
    operations (the module note): a tensor of the input's shape. Called for the kinds `rankn_recorded` answers."""
    var n = tape._nodes[i]
    var tag = n.op - CUSTOM
    if tag > RN_TAG_BINARY and tag <= RN_TAG_BINARY + DIVIDE:
        return _pair_recorded(tape, ex, i, upstream, edge)
    if tag == RN_TAG_SUM or tag == RN_TAG_MEAN:
        return _sum_recorded(tape, ex, i, upstream)
    if tag == RN_TAG_MAX:
        return _max_recorded(tape, ex, i, upstream)
    if tag == RN_BMM:
        return _product_recorded(tape, ex, i, upstream, edge)
    if tag == RN_CONCAT:
        return _concat_recorded(tape, ex, i, upstream, edge)
    if tag == RN_NARROW:
        return _narrow_recorded(tape, ex, i, upstream)
    if tag == RN_FLIP:
        var so = tape._shapes[i]
        var g = rn_as_shape(tape, ex, upstream, so)
        return rankn_flip(tape, ex, g, n.saved.i2)
    if tag == RN_CONV2D:
        return _conv_recorded(tape, ex, i, upstream, edge)
    if tag == RN_MAXPOOL2D or tag == RN_AVGPOOL2D:
        return _pool_recorded(tape, ex, i, upstream, tag == RN_MAXPOOL2D)
    if tag == SOX_LSE_TAG:
        return _lse_recorded(tape, ex, i, upstream)
    raise Error("autograd: internal: create_graph has no recorded form for the rank-N tag " + String(tag))
