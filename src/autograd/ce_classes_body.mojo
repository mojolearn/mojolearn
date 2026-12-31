# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GENERAL CLASS-CODE CROSS-ENTROPY BODY, A LEAF (lane w601a, 2026-12-22): torch's cross_entropy / nll_loss over
class codes with class weights, ignore_index, label smoothing and the session's per-position weight, and the masked
mean over kept targets, moved here unchanged from autograd/session_loss_options.mojo (slo_class_loss,
slo_cross_entropy_classes, slo_codes_ids, slo_leading_shape) and autograd/nn_losses3.mojo
(nn_mean_over_kept), so that every caller of the one body compiles only what the body uses:
Session.cross_entropy and nll_loss (autograd/ops_api.mojo, session_ops_rest.mojo, session_loss_options.mojo), the
top-level mojolearn.cross_entropy (autograd/ce_classes_call.mojo, the training unit) and a compiled model's masked
loss (autograd/nn_losses3.mojo). This module imports the tape, the executor, the shape metadata and the loss and
one-word kernels' codes only (never sequence/recurrent, autograd/batch_source, the archive readers, core/label_encode
or the fit clock). The fused form of the same loss is Tape.cross_entropy_classes (autograd/tape.mojo); the header of
autograd/session_loss_options.mojo writes the class loss out.

Work splits across the executor's threads (one per word or per element); nothing here loops over data on the
host. Serial by nature: the shape and word admission of one call.
"""
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_FILL
from autograd.tape import Tape, Tensor
from autograd.constant_operand import constant_operand
from autograd.rankn import ShapeN
from autograd.ops import AXIS_COLS
from autograd.losses import REDUCTION_MEAN, REDUCTION_SUM, REDUCTION_NONE
from autograd.nn_losses import LS_NLL
from autograd.nn_losses3_ops import OP_NNL3_ZERO_WEIGHT_NAN, OP_NNL3_KEPT_SAFE, OP_NNL3_KEPT_NAN
from autograd.session_ops_extra_ops import OP_SOX_ONE_HOT_IGNORE, OP_SOX_CODES_IDS
from checks.numerics import identical_div

#: no ignore_index (a value no int32 target is)
comptime SLO_NO_IGNORE = -(1 << 40)


def slo_leading_shape(s: ShapeN) raises -> ShapeN:
    """s without its last axis (the per-position shape of (..., classes) scores); (rows,) for a matrix."""
    var d = List[Int]()
    for k in range(s.ndim - 1):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
        d.append(s.d[k])
    if len(d) == 0:
        d.append(1)
    return ShapeN.of(d)


def slo_constant[E: Exec](mut tape: Tape, mut ex: E, value: Float32, rows: Int, cols: Int) raises -> Tensor:
    """A (rows, cols) constant leaf of `value` in tape storage (one OP_FILL launch), no gradient."""
    var p = tape.reserve(ex, rows * cols)
    var a = Args()
    a.p0 = p
    a.f0 = value
    ex.launch[OP_FILL](a, rows * cols)
    return tape.variable(ex, p, rows, cols, False)


def _as_matrix[E: Exec](mut tape: Tape, mut ex: E, t: Tensor, s: ShapeN) raises -> Tensor:
    """`t` itself when its shape is `s`, else its free view of shape `s` (autograd/rankn_api.mojo rn_as_shape's rule,
    written here so this leaf does not compile the rank-N operations module): no launch, no new word."""
    if tape.shape_of(t).same(s):
        return t
    return tape.view_nd(ex, t, s)


def slo_codes_ids[E: Exec](mut tape: Tape, mut ex: E, codes: FP, n: Int) raises -> FP:
    """Float class codes as int32 words (OP_SOX_CODES_IDS, one launch)."""
    var ids = tape.reserve(ex, n)
    var a = Args()
    a.p0 = codes
    a.p1 = ids
    ex.launch[OP_SOX_CODES_IDS](a, n)
    return ids


def nn_mean_over_kept[E: Exec](mut tape: Tape, mut ex: E, total: Tensor, kept: Tensor) raises -> Tensor:
    """total / kept for a mean over the kept targets (`kept` a (1, 1) count or weight sum with no gradient), with
    PyTorch's values when nothing is kept (kept 0): the loss NaN and every gradient +0.0 (its nll_loss backward
    leaves the ignored rows at zero). Was tape.divide(total, kept): 0 / 0 in the forward and upstream / 0 = inf in
    the VJP, times the zero target rows, 0 * inf: a hardware NaN word (x86-64 0xFFC00000, NVIDIA 0x7FFFFFFF, arm64
    and Metal 0x7FC00000) in every gradient, which the next step wrote into every weight. Now the divide reads the
    denominator OP_NNL3_KEPT_SAFE wrote (the count, 1 when 0: the gradient is upstream * 0 = +0.0 on every row) and
    OP_NNL3_KEPT_NAN writes the one quiet NaN word into the loss when the count is 0 (a constant: no computed NaN).
    The divide's VJP reads its output only for the denominator, which takes no gradient. Cost: two one-thread
    launches a batch, only in the masked losses (fits and sessions that asked for ignore_index); a batch with a kept
    target has the same words as before. (Moved from autograd/nn_losses3.mojo, lane w601a.)"""
    var count = tape.value_of(ex, kept)
    var safe = tape.reserve(ex, 1)
    var a = Args()
    a.p0 = count
    a.p1 = safe
    ex.launch[OP_NNL3_KEPT_SAFE](a, 1)
    var mean = tape.divide(ex, total, tape.variable(ex, safe, 1, 1, False))
    var b = Args()
    b.p0 = count
    b.p1 = tape.value_of(ex, mean)
    ex.launch[OP_NNL3_KEPT_NAN](b, 1)
    return mean


def slo_class_loss[E: Exec](
    mut tape: Tape, mut ex: E, logp: Tensor, ids: FP, N: Int, C: Int, weight: Optional[Tensor], ignore: Int,
    smoothing: Float32, reduction: Int, position_weight: Optional[Tensor], leading: ShapeN, code_flag: Int = 0,
) raises -> Tensor:
    """The class loss (autograd/session_loss_options.mojo's header) over log-probabilities logp (N, C) and N int32
    ids (`ignore` the ignored id or SLO_NO_IGNORE), the class weights `weight` (C values) or none, label smoothing in
    [0, 1]. `position_weight` (Session.cross_entropy's per-position weight, N values) multiplies each row's loss and
    its weight in the mean's denominator. 'none' returns the losses in `leading` (the targets' shape). An id that is
    neither a class nor `ignore` gives a zero row and, with `code_flag` (a session's flag word), sets the flag (the
    deferred code check: the caller lists the call)."""
    var Y = tape.reserve(ex, N * C)
    var a = Args()
    a.p0 = ids
    a.p1 = Y
    a.i0 = C
    # SLO_NO_IGNORE is no int32 id, so with no ignore_index no row is taken as ignored
    a.i2 = ignore
    if code_flag != 0:
        a.p3 = FP(unsafe_from_address=code_flag)
        a.i3 = 1
    ex.launch[OP_SOX_ONE_HOT_IGNORE](a, N * C)
    var y = tape.variable(ex, Y, N, C, False)
    var w_row: Optional[Tensor] = None
    if weight:
        if tape.shape_of(weight.value()).count() != C:
            raise Error("ValueError: ops: weight must hold one value per class (" + String(C) + "), got "
                        + String(tape.shape_of(weight.value()).count()))
        w_row = Optional[Tensor](_as_matrix(tape, ex, tape.detach(ex, weight.value()), ShapeN.matrix(1, C)))
    var W = y
    if w_row:
        W = tape.multiply(ex, y, w_row.value())
    var T = W
    if smoothing > Float32(0):
        var kept = tape.sum(ex, y, AXIS_COLS)  # (N, 1): 1 a kept row, 0 an ignored one
        var spread: Tensor
        if w_row:
            spread = tape.multiply(ex, kept, w_row.value())
        else:
            spread = tape.multiply(ex, kept, slo_constant(tape, ex, Float32(1), 1, C))
        var share = identical_div(smoothing, Float32(C))
        T = tape.add(ex, tape.scale(ex, W, Float32(1) - smoothing), tape.scale(ex, spread, share))
    var pw: Optional[Tensor] = None
    if position_weight:
        if tape.shape_of(position_weight.value()).count() != N:
            raise Error("ValueError: ops: weight must hold one value per position (" + String(N) + "), got "
                        + String(tape.shape_of(position_weight.value()).count()))
        pw = Optional[Tensor](_as_matrix(tape, ex, tape.detach(ex, position_weight.value()), ShapeN.matrix(N, 1)))
    if reduction == REDUCTION_NONE or Bool(pw):
        # per-row losses: the terms -T logp summed along the classes (the fold, one launch a row block)
        var rows = tape.sum(ex, tape.loss_terms(ex, logp, T, LS_NLL, Float32(1)), AXIS_COLS)
        if pw:
            rows = tape.multiply(ex, rows, pw.value())
        if reduction == REDUCTION_NONE:
            return tape.view_nd(ex, rows, leading)
        var total = tape.sum(ex, rows)
        if reduction == REDUCTION_SUM:
            return total
        var denom = tape.sum(ex, tape.multiply(ex, tape.sum(ex, W, AXIS_COLS), pw.value()))
        # lane w451a-audit: a denominator of 0 (every position ignored or weighted 0) gives the loss NaN as the one
        # word and zero gradients, as the unweighted mean (was tape.divide: 0 / 0 and 0 * inf, the hardware's NaN words
        # in the loss and in every gradient)
        return nn_mean_over_kept(tape, ex, total, denom)
    if reduction == REDUCTION_SUM:
        return tape.loss_reduced(ex, logp, T, LS_NLL, Float32(1), False, False)
    if reduction != REDUCTION_MEAN:
        raise Error("ValueError: ops: reduction must be 'mean', 'sum' or 'none'")
    var weight_sum = tape.sum(ex, W)
    if w_row:
        # lane w451a-audit: targets KEPT whose class weights sum to 0 give PyTorch's values, the loss NaN and a NaN
        # gradient at each kept target (aten nll_loss: -w[t] / total_weight = 0 / 0), an ignored row still 0: the
        # mark of OP_NNL3_ZERO_WEIGHT_NAN (the one NaN word there, +0.0 everywhere else) is added to the target. The
        # lane returned zero gradients. Without class weights the sum is the kept count: 0 only when every target is
        # ignored, which `nn_mean_over_kept` answers (zero gradients, as PyTorch's). Cost: two N x C launches, only
        # for a weighted 'mean'
        var mark = tape.reserve(ex, N * C)
        var m = Args()
        m.p0 = tape.value_of(ex, weight_sum)
        m.p1 = tape.value_of(ex, y)
        m.p2 = mark
        ex.launch[OP_NNL3_ZERO_WEIGHT_NAN](m, N * C)
        T = tape.add(ex, T, tape.variable(ex, mark, N, C, False))
    var summed = tape.loss_reduced(ex, logp, T, LS_NLL, Float32(1), False, False)
    # every target ignored: PyTorch's NaN loss and zero gradients (was 0 / 0 and 0 * inf NaN words in every gradient)
    return nn_mean_over_kept(tape, ex, summed, weight_sum)


def slo_cross_entropy_classes[E: Exec](
    mut tape: Tape, mut ex: E, logits: Tensor, codes: Tensor, codes_are_ids: Bool, reduction: Int, has_ignore: Bool,
    ignore_index: Int, class_weight: Optional[Tensor], position_weight: Optional[Tensor], smoothing: Float32,
    code_flag: Int,
) raises -> Tensor:
    """cross_entropy over class codes with torch's options, the general form: logits (..., C), one code a position
    (float class values, or Session.ids), class weights (C), ignore_index, label_smoothing in [0, 1], the session's
    per-position weight; log_softmax over the classes, then slo_class_loss. Session.cross_entropy and the top-level
    mojolearn.cross_entropy call it for label smoothing, a position weight, ids codes or an ignore_index that is a
    class (every other class-code call is Tape.cross_entropy_classes, the fused form). A code that is neither a
    class nor ignore_index sets the code flag `code_flag` (0 for none; no launch, no wait of its own), refused by
    value and position at the caller's next read-back (the deferred code check)."""
    var zs = tape.shape_of(logits)
    var N = zs.rows()
    var C = zs.cols()
    if C < 1:
        raise Error("ValueError: ops: cross_entropy: logits need at least one class")
    if tape.shape_of(codes).count() != N:
        raise Error("ValueError: ops: cross_entropy: codes must hold one class code per position of the logits ("
                    + String(N) + ")")
    var words = tape.value_of(ex, codes)
    var ids = words
    if not codes_are_ids:
        # audit w1213a: class codes that require a gradient are refused here as the fused form refuses them
        # (Tape.cross_entropy_classes); they were a constant without a word. (28: session code OPS_CROSS_ENTROPY)
        constant_operand[28, 1](tape, codes, "cross_entropy", "target")
        ids = slo_codes_ids(tape, ex, words, N)
    var ignore = ignore_index if has_ignore else SLO_NO_IGNORE
    var z = _as_matrix(tape, ex, logits, ShapeN.matrix(N, C))
    var logp = tape.log_softmax(ex, z)
    return slo_class_loss(tape, ex, logp, ids, N, C, class_weight, ignore, smoothing, reduction, position_weight,
                          slo_leading_shape(zs), code_flag)


def slo_soft_cross_entropy[E: Exec](
    mut tape: Tape, mut ex: E, logits: Tensor, target: Tensor, reduction: Int, position_weight: Optional[Tensor],
    class_weight: Optional[Tensor], smoothing: Float32,
) raises -> Tensor:
    """cross_entropy against class probabilities (target of the logits' shape) with torch's options:
    target' = (1 - eps) target + eps / C; loss_i = -sum_c w[c] target'[i, c] log_softmax(logits)[i, c];
    'mean' over the positions (torch divides a probability target's loss by the positions, not the weights),
    'sum', 'none' (the positions' shape). A per-position weight (Session's) as weighted_reduce: sum(pw * loss) /
    sum(pw). Session.cross_entropy(probabilities=True) and the top-level mojolearn.cross_entropy with a floating
    target call it."""
    var zs = tape.shape_of(logits)
    if not zs.same(tape.shape_of(target)):
        raise Error("ValueError: cross_entropy: a target distribution must have the logits' shape")
    var rows = zs.rows()
    var cols = zs.cols()
    var z = _as_matrix(tape, ex, logits, ShapeN.matrix(rows, cols))
    var t = _as_matrix(tape, ex, target, ShapeN.matrix(rows, cols))
    if smoothing > Float32(0):
        t = tape.add(ex, tape.scale(ex, t, Float32(1) - smoothing),
                     slo_constant(tape, ex, identical_div(smoothing, Float32(cols)), 1, 1))
    if class_weight:
        if tape.shape_of(class_weight.value()).count() != cols:
            raise Error("ValueError: ops: class_weight must hold one value per class (" + String(cols) + ")")
        t = tape.multiply(ex, t, _as_matrix(tape, ex, tape.detach(ex, class_weight.value()), ShapeN.matrix(1, cols)))
    var ls = tape.log_softmax(ex, z)
    var terms = tape.scale(ex, tape.sum(ex, tape.multiply(ex, t, ls), AXIS_COLS), Float32(-1))
    if position_weight:
        if tape.shape_of(position_weight.value()).count() != rows:
            raise Error("ValueError: ops: weight must hold one value per position of the logits (" + String(rows)
                        + " values)")
        var pw = _as_matrix(tape, ex, tape.detach(ex, position_weight.value()), ShapeN.matrix(rows, 1))
        var weighted = tape.multiply(ex, terms, pw)
        if reduction == REDUCTION_NONE:
            return tape.view_nd(ex, weighted, slo_leading_shape(zs))
        if reduction == REDUCTION_SUM:
            return tape.sum(ex, weighted)
        # (lane w451a-audit: every position weighted 0 gives the NaN loss as the one word and zero gradients, as the
        # class loss's position-weighted mean; was 0 / 0 and 0 * inf, the hardware's words)
        return nn_mean_over_kept(tape, ex, tape.sum(ex, weighted), tape.sum(ex, pw))
    if reduction == REDUCTION_NONE:
        return tape.view_nd(ex, terms, slo_leading_shape(zs))
    if reduction == REDUCTION_SUM:
        return tape.sum(ex, terms)
    return tape.mean(ex, terms)
