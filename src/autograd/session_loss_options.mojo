# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TORCH'S LOSS OPTIONS FOR THE SESSION'S LOSSES (2026-12-16): class weights, ignore_index and label smoothing for
nll_loss and cross_entropy, reduction='none' where a loss has no per-element form of its own, kl_div's
log_target, binary_cross_entropy_with_logits' element weight and per-class pos_weight.

ONE GENERAL BODY per loss, composed of tape operations that already run one order on the host and on every vendor
(one_hot words, multiply, the blocked fold's sum, divide, log_softmax, exp, subtract, the elementwise loss terms),
so the forward, the gradient and the bits across vendors are theirs by construction. A weight of ones, no ignored
target and no smoothing give the unweighted loss; the callers keep their old one-node path for exactly that case,
chosen per call from the words (never per element), so an existing call pays nothing.

THE CLASS LOSS (slo_class_loss), torch.nn.functional.nll_loss / cross_entropy with class indices, written out:
  Y[i, c]  = 1 if target_i == c and target_i is not ignore_index, else 0          (one launch, OP_SOX_ONE_HOT_IGNORE)
  W[i, c]  = Y[i, c] * w[c]                                                        (w = weight, or ones)
  R[i]     = sum_c Y[i, c]  (1 for a kept row, 0 for an ignored one)
  T[i, c]  = (1 - eps) W[i, c] + (eps / C) R[i] w[c]                               (eps = label_smoothing)
  loss_i   = -sum_c T[i, c] logp[i, c]                                             (LS_NLL's terms: 0 where T is 0)
  'none' -> loss (N,); 'sum' -> sum_i loss_i; 'mean' -> sum_i loss_i / sum_{i, c} W[i, c]
(torch: (1 - eps) nll_loss(weight, ignore_index) + eps / C * smooth, smooth_i = -sum_c w[c] logp[i, c] masked at
the ignored rows, the weighted mean divided by the kept targets' weights for both parts: aten LossNLL.cpp
cross_entropy_loss_label_smoothing). Every target is ignored -> 'mean' is 0 / 0 = NaN, as torch's. The
gradient reaches logp only (T is a constant: the weight is detached, as torch gives none to a loss weight).

ADMISSION of the targets runs where they are: the embedding's first-bad search over the ids (one read-back of
two words), the ids with the ignored id replaced by 0 first when ignore_index is not a class (OP_SOX_IDS_KEEP);
a target that is neither a class nor ignore_index is refused naming its value and position before any kernel
reads it. Float class codes (Session.cross_entropy) become int32 words first (OP_SOX_CODES_IDS: a fraction or a
NaN becomes INT32_MIN and is refused, named by its float value).

Work splits across the executor's threads (one per word or per element); nothing here loops over data on the
host. Serial by nature: the shape and word admission of one call.
"""
from std.memory import bitcast
from std.sys.compile import is_defined
from sequence.exec_trait import Exec
from sequence.ops import FP, Args
from sequence.recurrent import fill
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_as_shape
from autograd.ops import AXIS_COLS
from autograd.losses import REDUCTION_MEAN, REDUCTION_SUM, REDUCTION_BATCHMEAN, REDUCTION_NONE
from autograd.loss_ops import LS_BCE_LOGITS
from autograd.nn_losses import LS_NLL
from autograd.embedding_ops import embedding_check_words, embedding_first_bad
from autograd.session_ops_extra_ops import OP_SOX_IDS_KEEP, OP_SOX_ONE_HOT_IGNORE, OP_SOX_CODES_IDS
from checks.numerics import identical_div

#: no ignore_index (a value no int32 target is)
comptime SLO_NO_IGNORE = -(1 << 40)

# Planted faults (checks/native_tests/session_nn_options.mojo case 1 and the verify test
# identity.session-options.class-losses catch them; off in every build): the class weight dropped from the
# smoothing part, on the device executor or on the host one.
comptime SLO_SABOTAGE_SMOOTH_WEIGHT = is_defined["MOJOLEARN_SLO_SABOTAGE_SMOOTH_WEIGHT"]()
comptime SLO_SABOTAGE_SMOOTH_WEIGHT_HOST = is_defined["MOJOLEARN_SLO_SABOTAGE_SMOOTH_WEIGHT_HOST"]()


def slo_leading_shape(s: ShapeN) raises -> ShapeN:
    """s without its last axis (the per-position shape of (..., classes) scores); (rows,) for a matrix."""
    var d = List[Int]()
    for k in range(s.ndim - 1):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
        d.append(s.d[k])
    if len(d) == 0:
        d.append(1)
    return ShapeN.of(d)


def _constant[E: Exec](mut tape: Tape, mut ex: E, value: Float32, rows: Int, cols: Int) raises -> Tensor:
    var p = tape.reserve(ex, rows * cols)
    fill(ex, p, rows * cols, value)
    return tape.variable(ex, p, rows, cols, False)


def slo_codes_ids[E: Exec](mut tape: Tape, mut ex: E, codes: FP, n: Int) raises -> FP:
    """Float class codes as int32 words (OP_SOX_CODES_IDS, one launch)."""
    var ids = tape.reserve(ex, n)
    var a = Args()
    a.p0 = codes
    a.p1 = ids
    ex.launch[OP_SOX_CODES_IDS](a, n)
    return ids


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


def slo_admit_codes[E: Exec](
    mut tape: Tape, mut ex: E, codes: Tensor, rows: Int, classes: Int, name: String,
) raises:
    """The class codes (float values, one a row) of a class loss that takes no ignore_index (Session.cross_entropy
    with ignore_index=None, its weighted form): a code that is not a whole class in [0, classes), torch's -100
    included, is refused naming its value and position before the loss kernel runs. Two launches and one two-word
    read-back a call; the codes are read only within their `rows` words (the caller checked the count)."""
    if tape.shape_of(codes).count() != rows:
        raise Error("ValueError: ops: " + name + ": takes one class code per row of logits (" + String(rows)
                    + "), got " + String(tape.shape_of(codes).count()))
    var words = tape.value_of(ex, codes)
    var ids = slo_codes_ids(tape, ex, words, rows)
    _ = slo_admit_ids(tape, ex, ids, rows, classes, SLO_NO_IGNORE, words, True, name, "target class code")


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


def slo_class_loss[E: Exec](
    mut tape: Tape, mut ex: E, logp: Tensor, ids: FP, N: Int, C: Int, weight: Optional[Tensor], ignore: Int,
    smoothing: Float32, reduction: Int, position_weight: Optional[Tensor], leading: ShapeN,
) raises -> Tensor:
    """The class loss of the header over log-probabilities logp (N, C) and N admitted int32 ids (`ignore` the
    ignored id or SLO_NO_IGNORE), the class weights `weight` (C values) or none, label smoothing in [0, 1].
    `position_weight` (Session.cross_entropy's per-position weight, N values) multiplies each row's loss and its
    weight in the mean's denominator. 'none' returns the losses in `leading` (the targets' shape)."""
    var Y = tape.reserve(ex, N * C)
    var a = Args()
    a.p0 = ids
    a.p1 = Y
    a.i0 = C
    # no ignore_index: the admitted ids are all classes and -1 is none of them, so no row is zeroed
    a.i2 = ignore if ignore != SLO_NO_IGNORE else -1
    ex.launch[OP_SOX_ONE_HOT_IGNORE](a, N * C)
    var y = tape.variable(ex, Y, N, C, False)
    var w_row: Optional[Tensor] = None
    if weight:
        if tape.shape_of(weight.value()).count() != C:
            raise Error("ValueError: ops: weight must hold one value per class (" + String(C) + "), got "
                        + String(tape.shape_of(weight.value()).count()))
        w_row = Optional[Tensor](rn_as_shape(tape, ex, tape.detach(ex, weight.value()), ShapeN.matrix(1, C)))
    var W = y
    if w_row:
        W = tape.multiply(ex, y, w_row.value())
    var T = W
    if smoothing > Float32(0):
        var kept = tape.sum(ex, y, AXIS_COLS)  # (N, 1): 1 a kept row, 0 an ignored one
        var spread: Tensor
        comptime if (SLO_SABOTAGE_SMOOTH_WEIGHT and E.IS_DEVICE) or (SLO_SABOTAGE_SMOOTH_WEIGHT_HOST and not E.IS_DEVICE):
            spread = tape.multiply(ex, kept, _constant(tape, ex, Float32(1), 1, C))  # SABOTAGE: weight dropped
        else:
            if w_row:
                spread = tape.multiply(ex, kept, w_row.value())
            else:
                spread = tape.multiply(ex, kept, _constant(tape, ex, Float32(1), 1, C))
        var share = identical_div(smoothing, Float32(C))
        T = tape.add(ex, tape.scale(ex, W, Float32(1) - smoothing), tape.scale(ex, spread, share))
    var pw: Optional[Tensor] = None
    if position_weight:
        if tape.shape_of(position_weight.value()).count() != N:
            raise Error("ValueError: ops: weight must hold one value per position (" + String(N) + "), got "
                        + String(tape.shape_of(position_weight.value()).count()))
        pw = Optional[Tensor](rn_as_shape(tape, ex, tape.detach(ex, position_weight.value()), ShapeN.matrix(N, 1)))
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
        return tape.divide(ex, total, denom)
    var summed = tape.loss_reduced(ex, logp, T, LS_NLL, Float32(1), False, False)
    if reduction == REDUCTION_SUM:
        return summed
    if reduction != REDUCTION_MEAN:
        raise Error("ValueError: ops: reduction must be 'mean', 'sum' or 'none'")
    return tape.divide(ex, summed, tape.sum(ex, W))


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
                     _constant(tape, ex, identical_div(smoothing, Float32(cols)), 1, 1))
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
        return tape.divide(ex, tape.sum(ex, weighted), tape.sum(ex, pw))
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
        var ones = _constant(tape, ex, Float32(1), rows, cols)
        var sp_neg = tape.loss_terms(ex, x2, ones, LS_BCE_LOGITS, Float32(1))  # softplus(-x)
        var pw = rn_as_shape(tape, ex, tape.detach(ex, pos_weight.value()), ShapeN.matrix(1, cols))
        var extra = tape.multiply(ex, tape.multiply(ex, tape.subtract(ex, pw, _constant(tape, ex, Float32(1), 1, 1)),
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
