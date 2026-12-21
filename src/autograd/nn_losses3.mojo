# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# `Sequential.compile(ignore_index=...)` and `loss="multi_margin"` (lane p090n-loss2, 2026-12-01).
#
# THE LOSS WORDS. compile stores ("loss_words") PyTorch's ignore_index of cross_entropy and nll (default -100) and
# MultiMarginLoss's p (default 1) only when one differs from its default; the fit's float words then carry them
# behind NN_LOSS_MARK, after the schedule's words and compile's training words (autograd/nn_optim.mojo
# NN_TRAIN_MARK), before the parameter groups' (a group block starts with its group count, never a mark):
# [NN_LOSS_MARK, ignore_index, p, token_mask] (token_mask: lane p090n-sambafix, autograd/nn_losses3_ops.mojo). Absent,
# the fit reads the defaults (autograd/model_execution.mojo
# model_fit_setup), so a model compiled without them keeps the options, fit words and checkpoint it had.
#
# IGNORE_INDEX. The labels are sorted into classes (`np.unique`) before the fit. A label equal to ignore_index is
# no class (PyTorch's targets are class indices, and ignore_index is one of their values; here the labels are the
# user's values, so ignore_index is compared with the labels): nn_ignore_class_drop finds its class once per fit
# on the host (a scan of the sorted classes), removes it from classes_ and remaps the device codes in one launch
# (autograd/nn_losses3_ops.mojo), and the fit trains the MASKED form of its loss (codes LOSS_CE_IGNORE,
# LOSS_NLL_IGNORE, set once per fit after check_fit): the one-hot target row of an ignored sample is all zero,
# so its term and its gradient are zero, and the mean divides by the batch's kept rows, the sum of the one-hot
# target counted on the device (a batch with no kept row gives PyTorch's values: the loss NaN, as its mean over no
# element, and zero gradients: `nn_mean_over_kept`).
# A fit whose labels hold no ignore_index finds no class, launches nothing and trains the loss it trained before,
# in the same words (the count equals the rows: nothing is masked).
#
# MULTI_MARGIN. torch.nn.MultiMarginLoss(p, margin) on (n_samples, classes) scores and class labels:
# each sample's sum over the classes i other than its own y of max(0, margin - x[y] + x[i]) ** p, divided by the
# classes; 'mean' averages the samples, 'sum' adds them.
#
# ONE BODY. These losses are recorded from the tape's own operations (log_softmax, multiply, subtract, add, relu,
# sum, divide, scale), whose bodies are each written once (autograd/ops.mojo, the fold): no second copy of any
# math, no custom backward rule, so a model of either description version (NeuralRules or ModelRules) trains
# them. The cost is a few launches a batch more than a fused node, paid only by the fits that ask for them.
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_FILL
from autograd.tape import Tape, Tensor
from autograd.losses import REDUCTION_SUM
from autograd.nn_losses3_ops import LOSS_CE_IGNORE, LOSS_MULTI_MARGIN, LOSS_NLL_IGNORE, OP_NNL3_IGNORE_REMAP
from autograd.nn_losses3_ops import OP_NNL3_KEPT_SAFE, OP_NNL3_KEPT_NAN
from autograd.nn_losses3_ops import OP_NNL3_ZERO_WEIGHT_NAN  # lane w600a (S2): kept targets of weight sum 0
from checks.numerics import identical_div
from core.cast_in import cast_w64_bits, label_kind_of
from core.label_encode import LABEL_KIND_F64, LABEL_KIND_I64
from std.memory import bitcast

comptime _BP = MutPointer[UInt8, MutUntrackedOrigin]


def nn_ignore_class(classes_addr: Int, count: Int, kind: Int, itemsize: Int, ignore_index: Int) raises -> Int:
    """The class of the sorted labels at `classes_addr` (`count` items of `itemsize` bytes, cast kind `kind`, the
    caller's label dtype) whose value is ignore_index, or -1. Each item is compared as the label sort keys it (a
    float label by its float64 value, an integer label by its int64 or uint64 value)."""
    if classes_addr == 0 or count <= 0:
        return -1
    var lk = label_kind_of(kind, itemsize, "y")
    var want: UInt64
    if lk == LABEL_KIND_F64:
        want = bitcast[DType.uint64](Float64(ignore_index))
    elif lk == LABEL_KIND_I64:
        want = bitcast[DType.uint64](Int64(ignore_index))
    else:
        if ignore_index < 0:
            return -1  # an unsigned label is never negative
        want = UInt64(ignore_index)
    var bp = _BP(unsafe_from_address=classes_addr)
    for c in range(count):  # driver-loop: over the sorted classes (host words), once per fit
        var raw = UInt64(0)
        for j in range(itemsize):  # small-loop(at most 8 bytes of one label)
            raw |= UInt64(bp.unsafe_load(c * itemsize + j)) << UInt64(8 * j)
        if cast_w64_bits(raw, kind, itemsize) == want:
            return c
    return -1


def nn_ignore_class_drop[E: Exec](
    mut ex: E, codes: Int, n: Int, count: Int, classes_addr: Int, kind: Int, itemsize: Int, ignore_index: Int,
) raises -> Int:
    """Drop ignore_index's class from a fit's sorted labels: the `count` classes at `classes_addr` (host) lose it
    (the classes after it move down one item) and the `n` codes at `codes` (executor words) are remapped in one
    launch. Returns the class count after the drop: `count` itself when no label is ignore_index (nothing is
    read but the classes, nothing launched) or when the sort refused a NaN (count -2)."""
    if count <= 0:
        return count
    var k = nn_ignore_class(classes_addr, count, kind, itemsize, ignore_index)
    if k < 0:
        return count
    var a = Args()
    a.p0 = FP(unsafe_from_address=codes)
    a.i0 = k
    ex.launch[OP_NNL3_IGNORE_REMAP](a, n)
    var bp = _BP(unsafe_from_address=classes_addr)
    for i in range(k * itemsize, (count - 1) * itemsize):  # driver-loop: the class bytes after k, once per fit
        bp.unsafe_store(i, bp.unsafe_load(i + itemsize))
    return count - 1


def _constant[E: Exec](mut tape: Tape, mut ex: E, value: Float32) raises -> Tensor:
    """A (1, 1) leaf holding `value` (tape storage until the reset), no gradient."""
    var cell = tape.reserve(ex, 1)
    var a = Args()
    a.p0 = cell
    a.f0 = value
    ex.launch[OP_FILL](a, 1)
    return tape.variable(ex, cell, 1, 1, False)


def nn_masked_class_loss[E: Exec](
    mut tape: Tape, mut ex: E, nll: Bool, reduction: Int, pred: Tensor, target: Tensor, weights: Int = 0,
    classes: Int = 0,
) raises -> Tensor:
    """cross_entropy (logits) or nll (log-probabilities, `nll`) of `pred` (B, classes) against one-hot rows
    `target` (B, classes), an ignored sample's row all zero: -sum(log p * target), divided for 'mean' by the
    kept rows (the sum of the target). The batch's curve word is the caller's (the fold word is disarmed).

    PER-CLASS WEIGHTS (lane w600a, S2: compile(weight=), torch's CrossEntropyLoss / NLLLoss `weight`;
    torch/nn/functional.py cross_entropy, aten LossNLL.cpp): `weights` the address of `classes` float32 words in the
    executor's memory (uploaded once a fit; 0: none, the unweighted body above, unchanged word for word). Each target
    row is scaled by its class's weight, W = target * w (a (1, C) row broadcast), so the loss is
    -sum_i w[y_i] logp[i, y_i] ('sum') and that divided by sum_i w[y_i] over the kept targets ('mean'), torch's
    weighted mean; an ignored row stays zero in W and adds to neither. Kept targets whose weights sum to 0 give
    torch's values for 'mean': the loss NaN and a NaN gradient at each kept target (the mark of
    OP_NNL3_ZERO_WEIGHT_NAN, as autograd/session_loss_options.mojo slo_class_loss adds it), an ignored row 0. Cost,
    only for a weighted fit: one multiply a batch, and for 'mean' the mark's two launches."""
    _ = tape.disarm_fold_word(pred)
    var logp = pred
    if not nll:
        logp = tape.log_softmax(ex, pred)
    var rows = target
    var denom_rows = target
    if weights != 0:
        var w_row = tape.variable(ex, FP(unsafe_from_address=weights), 1, classes, False)
        rows = tape.multiply(ex, target, w_row)
        denom_rows = rows
        if reduction != REDUCTION_SUM:
            var weight_sum = tape.sum(ex, rows)
            var n = tape.rows(pred) * tape.cols(pred)
            var mark = tape.reserve(ex, n)
            var m = Args()
            m.p0 = tape.value_of(ex, weight_sum)
            m.p1 = tape.value_of(ex, target)
            m.p2 = mark
            ex.launch[OP_NNL3_ZERO_WEIGHT_NAN](m, n)
            rows = tape.add(ex, rows, tape.variable(ex, mark, tape.rows(pred), tape.cols(pred), False))
    var weighted = tape.multiply(ex, logp, rows)
    var picked = tape.sum(ex, weighted)
    var total = tape.scale(ex, picked, Float32(-1))
    if reduction == REDUCTION_SUM:
        return total
    var kept = tape.sum(ex, denom_rows)
    return nn_mean_over_kept(tape, ex, total, kept)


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
    target has the same words as before."""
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


def nn_multi_margin_loss[E: Exec](
    mut tape: Tape, mut ex: E, pred: Tensor, target: Tensor, margin: Float32, p: Int, reduction: Int,
) raises -> Tensor:
    """torch.nn.MultiMarginLoss(p, margin) of scores `pred` (B, C) against one-hot rows `target` (B, C):
    sum over i != y of max(0, margin - x[y] + x[i]) ** p / C, averaged over the rows ('mean') or added ('sum')."""
    _ = tape.disarm_fold_word(pred)
    var rows = tape.rows(pred)
    var C = tape.cols(pred)
    # x[y] of each row (the one-hot row picks it), then margin - x[y] + x[i] for every class
    var own_terms = tape.multiply(ex, pred, target)
    var own = tape.sum(ex, own_terms, 1)
    var diff = tape.subtract(ex, pred, own)
    var margin_leaf = _constant(tape, ex, margin)
    var gap = tape.add(ex, diff, margin_leaf)
    var hinge = tape.relu(ex, gap)
    if p == 2:
        hinge = tape.multiply(ex, hinge, hinge)
    # the sample's own class is not a term (its gap is the margin itself)
    var one = _constant(tape, ex, Float32(1))
    var others = tape.subtract(ex, one, target)
    var terms = tape.multiply(ex, hinge, others)
    var total = tape.sum(ex, terms)
    var count = C if reduction == REDUCTION_SUM else C * rows
    return tape.scale(ex, total, identical_div(Float32(1), Float32(count)))


def nn_loss3_model_loss[E: Exec](
    mut tape: Tape, mut ex: E, code: Int, reduction: Int, scalar: Float32, p: Int, pred: Tensor, target: Tensor,
    weights: Int = 0, classes: Int = 0,
) raises -> Tensor:
    """The batch loss of this lane's codes (autograd/model.mojo model_loss reaches it past every older code):
    multi_margin (`scalar` its margin, `p` its exponent) and the masked cross_entropy and nll."""
    if code == LOSS_MULTI_MARGIN:
        return nn_multi_margin_loss(tape, ex, pred, target, scalar, p, reduction)
    if code == LOSS_CE_IGNORE or code == LOSS_NLL_IGNORE:
        # lane w600a (S2): compile(weight=)'s per-class weights (0: none), uploaded once a fit
        return nn_masked_class_loss(tape, ex, code == LOSS_NLL_IGNORE, reduction, pred, target, weights, classes)
    raise Error("model: loss code " + String(code) + " is not a loss")
