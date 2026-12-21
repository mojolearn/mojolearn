# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TORCH'S LOSS OPTIONS FOR THE SESSION'S LOSSES (2026-12-16): class weights, ignore_index and label smoothing for
nll_loss and cross_entropy, reduction='none' where a loss has no per-element form of its own, kl_div's
log_target, binary_cross_entropy_with_logits' element weight and per-class pos_weight.

ONE GENERAL BODY per loss, composed of tape operations that already run one order on the host and on every vendor
(one_hot words, multiply, the blocked fold's sum, divide, log_softmax, exp, subtract, the elementwise loss terms),
so the forward, the gradient and the bits across vendors are theirs by construction. A weight of ones, no ignored
target and no smoothing give the unweighted loss. Session.cross_entropy without these options keeps its old
codes (28 / 95 / 184 / 185), chosen per call from the words (never per element); nll_loss runs this body for every
call (its old path searched the ids with a wait; this one launches as many kernels or fewer and waits for none).

THE CLASS LOSS (slo_class_loss), torch.nn.functional.nll_loss / cross_entropy with class indices, written out:
  Y[i, c]  = 1 if target_i == c and target_i is not ignore_index, else 0          (one launch, OP_SOX_ONE_HOT_IGNORE)
  W[i, c]  = Y[i, c] * w[c]                                                        (w = weight, or ones)
  R[i]     = sum_c Y[i, c]  (1 for a kept row, 0 for an ignored one)
  T[i, c]  = (1 - eps) W[i, c] + (eps / C) R[i] w[c]                               (eps = label_smoothing)
  loss_i   = -sum_c T[i, c] logp[i, c]                                             (LS_NLL's terms: 0 where T is 0)
  'none' -> loss (N,); 'sum' -> sum_i loss_i; 'mean' -> sum_i loss_i / sum_{i, c} W[i, c]
(torch: (1 - eps) nll_loss(weight, ignore_index) + eps / C * smooth, smooth_i = -sum_c w[c] logp[i, c] masked at
the ignored rows, the weighted mean divided by the kept targets' weights for both parts: aten LossNLL.cpp
cross_entropy_loss_label_smoothing). Every target is ignored -> 'mean' is NaN with zero gradients, torch's values
(autograd/ce_classes_body.mojo nn_mean_over_kept). Targets kept but weighted 0 in all -> 'mean' is NaN with a NaN
gradient at each kept target and zero on the ignored rows, torch's values (OP_NNL3_ZERO_WEIGHT_NAN's mark). The
gradient reaches logp only (T is a constant: the weight is detached, as torch gives none to a loss weight).

ADMISSION of the targets costs no launch and no wait (AGENTS.md "No refactor adds cost on a hot path"): the
one-hot launch reads each id once, writes a zero row for an id that is neither a class nor ignore_index (nothing
is read for it) and sets the session's code flag (`code_flag`, the deferred code check of autograd/ops_api.mojo);
the session's next read-back reads the flag after its own wait and, when it is set, runs slo_admit_ids below (the
embedding's first-bad search) over the listed calls to refuse the code by value and position. Float class codes
(Session.cross_entropy) become int32 words first (OP_SOX_CODES_IDS: a fraction or a NaN becomes INT32_MIN, which
no class is, named by its float value).

Work splits across the executor's threads (one per word or per element); nothing here loops over data on the
host. Serial by nature: the shape and word admission of one call.
"""
from std.memory import bitcast
from std.sys.compile import is_defined
from sequence.exec_trait import Exec
from sequence.ops import FP, Args
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_as_shape
from autograd.ops import AXIS_COLS
from autograd.losses import REDUCTION_MEAN, REDUCTION_SUM, REDUCTION_BATCHMEAN, REDUCTION_NONE
from autograd.loss_ops import LS_BCE_LOGITS
from autograd.nn_losses import LS_NLL
# lane w601a: the class-code body and its helpers, from their leaf
from autograd.ce_classes_body import SLO_NO_IGNORE, slo_constant, slo_leading_shape, nn_mean_over_kept
from autograd.embedding_ops import embedding_check_words, embedding_first_bad
from autograd.session_ops_extra_ops import OP_SOX_IDS_KEEP, OP_SOX_ONE_HOT_IGNORE, OP_SOX_CODES_IDS
from checks.numerics import identical_div

# lane w601a: SLO_NO_IGNORE, the smoothing fault switches, slo_leading_shape, slo_constant (was _constant),
# slo_codes_ids, slo_class_loss and slo_cross_entropy_classes are in the leaf autograd/ce_classes_body.mojo (the one
# class-code body the training unit also compiles); this module imports them from there.


def slo_admit_ids[E: Exec](
    mut tape: Tape, mut ex: E, ids: FP, n: Int, classes: Int, ignore: Int, values: FP, float_values: Bool,
    name: String, word: String,
) raises -> Bool:
    """Refuse a target that is neither a class in [0, classes) nor `ignore` (SLO_NO_IGNORE: none), naming its value
    (from `values`: the ids, or the float codes they came from) and position. Returns True when an ignored target
    may be present: always when `ignore` is a class, else when the search met one. One two-word read-back; a second
    one only when an ignored id outside the classes was met."""
    var cw = embedding_check_words(n)
    var sa = tape.reserve(ex, cw)
    var sb = tape.reserve(ex, cw)
    var found = embedding_first_bad(ex, ids, n, classes, sa, sb, values)
    var ignore_is_class = ignore >= 0 and ignore < classes
    if found[0] >= 0:
        var as_id = found[1]
        if float_values:
            # the word is the float code's bits; the id it became is INT32_MIN unless it is a whole number
            var v = bitcast[DType.float32](Int32(found[1]))
            as_id = Int(v) if (v == v and v >= Float32(-2147483648.0) and v < Float32(2147483648.0)
                               and Float32(Int(v)) == v) else Int(-2147483648)
        if ignore == SLO_NO_IGNORE or as_id != ignore:
            _refuse_word(found, float_values, classes, ignore, name, word)
        # an ignored target outside the classes: search again with it replaced by a class
        var keep = tape.reserve(ex, n)
        var a = Args()
        a.p0 = ids
        a.p1 = keep
        a.i2 = ignore
        ex.launch[OP_SOX_IDS_KEEP](a, n)
        var again = embedding_first_bad(ex, keep, n, classes, sa, sb, values)
        if again[0] >= 0:
            _refuse_word(again, float_values, classes, ignore, name, word)
        return True
    return ignore_is_class


def _refuse_word(
    found: Tuple[Int, Int], float_values: Bool, classes: Int, ignore: Int, name: String, word: String,
) raises:
    var shown = String(found[1])
    if float_values:
        shown = String(bitcast[DType.float32](Int32(found[1])))
    var tail = String(" and ignore_index is None")
    if ignore != SLO_NO_IGNORE:
        tail = " and is not ignore_index (" + String(ignore) + ")"
    raise Error("ValueError: ops: " + name + ": " + word + " " + shown + " at position " + String(found[0])
                + " is outside [0, " + String(classes) + ")" + tail)


def slo_soft_cross_entropy[E: Exec](
    mut tape: Tape, mut ex: E, logits: Tensor, target: Tensor, reduction: Int, position_weight: Optional[Tensor],
    class_weight: Optional[Tensor], smoothing: Float32,
) raises -> Tensor:
    """cross_entropy against class probabilities (target of the logits' shape) with torch's options:
    target' = (1 - eps) target + eps / C; loss_i = -sum_c w[c] target'[i, c] log_softmax(logits)[i, c];
    'mean' over the positions (torch divides a probability target's loss by the positions, not the weights),
    'sum', 'none' (the positions' shape). A per-position weight (Session's) as weighted_reduce: sum(pw * loss) /
    sum(pw)."""
    var zs = tape.shape_of(logits)
    if not zs.same(tape.shape_of(target)):
        raise Error("ValueError: cross_entropy: a target distribution must have the logits' shape")
    var rows = zs.rows()
    var cols = zs.cols()
    var z = rn_as_shape(tape, ex, logits, ShapeN.matrix(rows, cols))
    var t = rn_as_shape(tape, ex, target, ShapeN.matrix(rows, cols))
    if smoothing > Float32(0):
        t = tape.add(ex, tape.scale(ex, t, Float32(1) - smoothing),
                     slo_constant(tape, ex, identical_div(smoothing, Float32(cols)), 1, 1))
    if class_weight:
        if tape.shape_of(class_weight.value()).count() != cols:
            raise Error("ValueError: ops: class_weight must hold one value per class (" + String(cols) + ")")
        t = tape.multiply(ex, t, rn_as_shape(tape, ex, tape.detach(ex, class_weight.value()), ShapeN.matrix(1, cols)))
    var ls = tape.log_softmax(ex, z)
    var terms = tape.scale(ex, tape.sum(ex, tape.multiply(ex, t, ls), AXIS_COLS), Float32(-1))
    if position_weight:
        if tape.shape_of(position_weight.value()).count() != rows:
            raise Error("ValueError: ops: weight must hold one value per position of the logits (" + String(rows)
                        + " values)")
        var pw = rn_as_shape(tape, ex, tape.detach(ex, position_weight.value()), ShapeN.matrix(rows, 1))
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


def slo_kl_div_log_target[E: Exec](
    mut tape: Tape, mut ex: E, log_prob: Tensor, log_target: Tensor, reduction: Int,
) raises -> Tensor:
    """torch's kl_div(input, target, log_target=True): exp(t) (t - p) per element (t the target's
    log-probabilities, p the input's), both operands taking their gradients; 'batchmean' divides the sum by the
    rows of the input's matrix view (its first axis for (N, C)), 'mean' by the elements, 'none' keeps the shape."""
    var s = tape.shape_of(log_prob)
    if not s.same(tape.shape_of(log_target)):
        raise Error("ValueError: ops: kl_div: target must have the input's shape")
    var terms = tape.multiply(ex, tape.exp(ex, log_target), tape.subtract(ex, log_target, log_prob))
    if reduction == REDUCTION_NONE:
        if s.ndim != 2:
            return tape.view_nd(ex, terms, s)
        return terms
    if reduction == REDUCTION_SUM:
        return tape.sum(ex, terms)
    if reduction == REDUCTION_MEAN:
        return tape.mean(ex, terms)
    if reduction != REDUCTION_BATCHMEAN:
        raise Error("ValueError: ops: kl_div: reduction must be 'mean', 'sum', 'batchmean' or 'none'")
    # torch's batchmean: the sum over every element divided by input.size(0)
    var first = s.d[0] if s.ndim >= 1 else 1
    return tape.scale(ex, tape.sum(ex, terms), identical_div(Float32(1), Float32(first)))


def slo_bce_with_logits[E: Exec](
    mut tape: Tape, mut ex: E, x: Tensor, y: Tensor, reduction: Int, pos_weight_scalar: Float32,
    weight: Optional[Tensor], pos_weight: Optional[Tensor],
) raises -> Tensor:
    """torch's binary_cross_entropy_with_logits with an element weight (broadcast to the input) and a per-class
    pos_weight (broadcast along the last axis): l = (1 - y) x + (1 + (pw - 1) y) softplus(-x), times weight;
    softplus(-x) is LS_BCE_LOGITS's term at y = 1 and (1 - y) x + softplus(-x) its term at y (the stable forms,
    one launch each). 'mean' over the elements (torch: the weight rescales, it does not normalize)."""
    var s = tape.shape_of(x)
    if not s.same(tape.shape_of(y)):
        raise Error("ValueError: ops: binary_cross_entropy_with_logits: target must have the input's shape")
    var rows = s.rows()
    var cols = s.cols()
    var x2 = rn_as_shape(tape, ex, x, ShapeN.matrix(rows, cols))
    var y2 = rn_as_shape(tape, ex, y, ShapeN.matrix(rows, cols))
    var terms: Tensor
    if pos_weight:
        if tape.shape_of(pos_weight.value()).count() != cols:
            raise Error("ValueError: ops: binary_cross_entropy_with_logits: pos_weight must hold one value per class"
                        + " (the input's last axis, " + String(cols) + ")")
        var base = tape.loss_terms(ex, x2, y2, LS_BCE_LOGITS, Float32(1))
        var ones = slo_constant(tape, ex, Float32(1), rows, cols)
        var sp_neg = tape.loss_terms(ex, x2, ones, LS_BCE_LOGITS, Float32(1))  # softplus(-x)
        var pw = rn_as_shape(tape, ex, tape.detach(ex, pos_weight.value()), ShapeN.matrix(1, cols))
        var extra = tape.multiply(ex, tape.multiply(ex, tape.subtract(ex, pw, slo_constant(tape, ex, Float32(1), 1, 1)),
                                                    y2), sp_neg)
        terms = tape.add(ex, base, extra)
    else:
        terms = tape.loss_terms(ex, x2, y2, LS_BCE_LOGITS, pos_weight_scalar)
    if weight:
        var ws = tape.shape_of(weight.value())
        var w2: Tensor
        if ws.count() == rows * cols:
            w2 = rn_as_shape(tape, ex, tape.detach(ex, weight.value()), ShapeN.matrix(rows, cols))
        elif ws.count() == cols:
            w2 = rn_as_shape(tape, ex, tape.detach(ex, weight.value()), ShapeN.matrix(1, cols))
        elif ws.count() == rows:
            w2 = rn_as_shape(tape, ex, tape.detach(ex, weight.value()), ShapeN.matrix(rows, 1))
        elif ws.count() == 1:
            w2 = rn_as_shape(tape, ex, tape.detach(ex, weight.value()), ShapeN.matrix(1, 1))
        else:
            raise Error("ValueError: ops: binary_cross_entropy_with_logits: weight must broadcast to the input: one"
                        + " value per element, per row, per class or one value")
        terms = tape.multiply(ex, terms, w2)
    if reduction == REDUCTION_NONE:
        return tape.view_nd(ex, terms, s)
    if reduction == REDUCTION_SUM:
        return tape.sum(ex, terms)
    return tape.mean(ex, terms)
