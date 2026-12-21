# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Element bodies of the loss and metric family, shared by HostExec and
# DeviceExec (sequence/dispatch.mojo routes OP_LS_FIRST..OP_LS_LAST here).
#
# Every reduction in this family is the tape's blocked fold
# (autograd/fold.mojo, OP_AG_REDUCE_PART / OP_AG_REDUCE_FOLD); these bodies
# only compute per-element or per-row terms, their VJPs, the AUC sort and
# rank counts, and one-word epilogues. Each body reads and writes only the
# slots listed in its docstring, never reads back a slot it writes, and
# loads through branches, never through a pointer select (Metal rule,
# autograd/ops.mojo _ld_right).
#
# Class codes and binary labels travel as float values (Float32(code)),
# exact below 2^24. The AUC path keeps its counts as float values too, so
# it refuses n >= 2^24 on the host (autograd/metrics.mojo).
from std.math import nan
from sequence.ops import Args, FP, ld, st, add, sub, mul
from checks.numerics import (
    ftz, identical_div, identical_exp, identical_log, identical_log1p, identical_sigmoid,
    identical_sqrt,
)
from autograd.row_ops import ROW_COOP, ROW_SORT_PAD, row_ce_fwd, row_ce_grad, row_bitonic_exchange, ce_code_flag
from autograd.row_ops import row_ce_kept_fwd, row_ce_kept_grad, op_ce_kept_mean
# nn-losses begin
from autograd.nn_losses import (
    LS_SMOOTH_L1, LS_NLL, LS_KL_DIV, smooth_l1_term, smooth_l1_dp, nll_term, nll_dp, nll_dy, kl_div_term,
    kl_div_dp, kl_div_dy, bce_logits_term, bce_logits_dp, bce_logits_dy,
)
# nn-losses end
# lane p090n-optim: BCELoss, PoissonNLLLoss, SoftMarginLoss, HingeEmbeddingLoss (autograd/nn_losses2.mojo)
from autograd.nn_losses2 import LS2_FIRST, LS2_LAST, LS_HINGE_EMBEDDING, ls2_dp, ls2_dy, ls2_kind, ls2_term

# Codes 1000..1010 are the autograd ops (autograd/ops.mojo); this family is
# the contiguous range below, asserted free in sequence/dispatch.mojo.
# 1200 / 1201 were OP_LS_ELEM_FWD / OP_LS_ELEM_VJP, one kernel for every kind with the kind in a.i0 (deleted
# 2026-12-16: Apple's shader compiler does not finish that kernel); the per-kind codes below replace them.
comptime OP_LS_CE_FWD = 1202
comptime OP_LS_CE_VJP = 1203
comptime OP_LS_METRIC_TERM = 1204
comptime OP_LS_PACK = 1205
comptime OP_LS_BITONIC = 1206
comptime OP_LS_SCAN_PART = 1207
comptime OP_LS_SCAN_OFFS = 1208
comptime OP_LS_SCAN_FILL = 1209
comptime OP_LS_AUC_TERM = 1210
comptime OP_LS_FINISH = 1211
# torch's cross_entropy over class codes with ignore_index and a per-class weight, fused (lane w601a; the slots and
# rows: autograd/row_ops.mojo row_ce_kept_fwd; the node: Tape.cross_entropy_classes). The W forms read the class
# weights; each form is its own code, so the unweighted rows load no weight (no run-time choice in the kernel).
comptime OP_LS_CE_KEPT_FWD = 1212
comptime OP_LS_CE_KEPT_WFWD = 1213
comptime OP_LS_CE_KEPT_VJP = 1214
comptime OP_LS_CE_KEPT_WVJP = 1215
comptime OP_LS_CE_KEPT_MEAN = 1216
# One code per elementwise kind and form: OP_LS_KIND_FWD + kind (the terms), OP_LS_KIND_DP + kind (the
# prediction's gradient), OP_LS_KIND_DY + kind (the target's); kinds 1 .. LS_KIND_SLOTS - 1.
comptime LS_KIND_SLOTS = 20
comptime OP_LS_KIND_FWD = 1220
comptime OP_LS_KIND_DP = 1240
comptime OP_LS_KIND_DY = 1260
comptime OP_LS_FIRST = 1200
comptime OP_LS_LAST = OP_LS_KIND_DY + LS_KIND_SLOTS - 1

# Elementwise loss kinds (the kind of OP_LS_KIND_FWD / _DP / _DY + kind).
comptime LS_MSE = 1
comptime LS_MAE = 2
comptime LS_HUBER = 3
comptime LS_BCE_LOGITS = 4
# TOMBSTONE: LS_LOG_PROB (5) / LS_BINARY_LOG_PROB (6) (dead: reached only from autograd/checks/losses.mojo) deleted 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/AUTOGRAD_LOSS_LOG_PROB_KINDS.patch
# (codes 5 and 6 stay unused so LS_CROSS_ENTROPY keeps its word)
# Row loss from logits and integer codes (OP_LS_CE_FWD / OP_LS_CE_VJP).
comptime LS_CROSS_ENTROPY = 7

# Metric term kinds (a.i0 of OP_LS_METRIC_TERM).
comptime MT_EQUAL = 1
comptime MT_ARGMAX_EQUAL = 2
comptime MT_LOG_LOSS = 3
comptime MT_SQUARED = 4
comptime MT_ABSOLUTE = 5
comptime MT_CENTERED = 6

# One-word epilogues (a.i0 of OP_LS_FINISH).
comptime FIN_SQRT = 1
comptime FIN_R2 = 2
comptime FIN_AUC = 3

# Label value of a padding slot in the AUC sort (real labels are 0 or 1).
comptime AUC_PAD = ROW_SORT_PAD


@always_inline
def _div(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(a, b))


@always_inline
def _abs(x: Float32) -> Float32:
    return x if x >= 0 else -x


@always_inline
def _sign(x: Float32) -> Float32:
    if x > 0:
        return Float32(1)
    if x < 0:
        return Float32(-1)
    return Float32(0)


@always_inline
def clip_probability(p: Float32) -> Float32:
    """Float32 epsilon clipping, the bounds of metrics/impl/log_loss.mojo and
    sequence/mlp.mojo _clip: [2^-23, 1 - 2^-23]."""
    comptime EPS: Float32 = 1.1920928955078125e-07
    if p < EPS:
        return EPS
    if p > Float32(1.0) - EPS:
        return Float32(1.0) - EPS
    return p


# nn-losses begin
def ls_elem_kind(kind: Int) -> Bool:
    """True for the elementwise loss kinds (OP_LS_KIND_FWD + kind, Tape.loss_terms and loss_reduced, the loss
    fold)."""
    return (kind == LS_MSE or kind == LS_MAE or kind == LS_HUBER or kind == LS_BCE_LOGITS or kind == LS_SMOOTH_L1
            or kind == LS_NLL or kind == LS_KL_DIV) or ls2_kind(kind)  # lane p090n-optim: after the older kinds


def ls_check_param(kind: Int, delta: Float32) raises:
    """The refusals of an elementwise kind's scalar: the Huber delta and the BCE pos_weight must be positive, the
    smooth L1 beta non-negative (all finite)."""
    if not ls_elem_kind(kind):
        raise Error("unknown elementwise loss kind " + String(kind))
    var finite = delta == delta and abs(delta) < Float32(3.4028234663852886e38)
    if kind == LS_HUBER and not (delta > 0 and finite):
        raise Error("Huber delta must be positive")
    if kind == LS_BCE_LOGITS and not (delta > 0 and finite):
        raise Error("bce_with_logits pos_weight must be positive")
    if kind == LS_SMOOTH_L1 and not (delta >= 0 and finite):
        raise Error("smooth_l1 beta must be non-negative")
    # lane p090n-optim: the hinge margin is any finite number (the other kinds of the lane take no scalar)
    if kind == LS_HINGE_EMBEDDING and not finite:
        raise Error("hinge_embedding margin must be finite")
# nn-losses end


# THE KIND IS A COMPILE-TIME PARAMETER (2026-12-16). Apple's shader compiler never finishes a kernel that picks its
# loss formula by a run-time kind (loss_term with a.i0: 100 % CPU, no return; every kind compiled as its own kernel
# builds in 30 to 80 ms; docs/MODULAR_ASKS.md). Each elementwise kind is therefore its own launch code
# (OP_LS_KIND_FWD / _DP / _DY + kind here, OP_AGS_LOSS_PART / _DP / _DY + kind in autograd/fold_ops.mojo),
# chosen once per launch on the host (autograd/loss_launch.mojo), never per element, on every column. The
# formulas and their words are the ones the run-time switch had, kind for kind.
@always_inline
def loss_term[KIND: Int](p: Float32, y: Float32, delta: Float32) -> Float32:
    """The per-element loss of prediction p against target y."""
    comptime if KIND == LS_MSE:
        # sub then mul: the bits of the tape's subtract + multiply (mse_loss)
        var d = sub(p, y)
        return mul(d, d)
    elif KIND == LS_MAE:
        return _abs(sub(p, y))
    elif KIND == LS_HUBER:
        # torch.nn.HuberLoss: 0.5 d^2 if |d| < delta, else delta (|d| - delta / 2)
        var d = sub(p, y)
        var ad = _abs(d)
        if ad < delta:
            return mul(Float32(0.5), mul(d, d))
        return mul(delta, sub(ad, mul(Float32(0.5), delta)))
    elif KIND == LS_BCE_LOGITS:
        # p is the logit: max(p, 0) - p y + log1p(exp(-|p|)), torch's stable form; delta is pos_weight
        # (1: the unweighted words; autograd/nn_losses.mojo)
        return bce_logits_term(p, y, delta)
    elif KIND == LS_SMOOTH_L1:
        return smooth_l1_term(p, y, delta)
    elif KIND == LS_NLL:
        return nll_term(p, y)
    elif KIND == LS_KL_DIV:
        return kl_div_term(p, y)
    elif KIND >= LS2_FIRST and KIND <= LS2_LAST:
        return ls2_term[KIND](p, y, delta)
    else:
        comptime assert False, "loss_term: not an elementwise loss kind"
        return Float32(0)


@always_inline
def loss_term_dp[KIND: Int](p: Float32, y: Float32, delta: Float32, g: Float32) -> Float32:
    """g * d loss_term / d p (every elementwise kind, ls_elem_kind)."""
    comptime if KIND == LS_MSE:
        # 2 (g d): the bits of the tape's multiply VJP added to itself
        return mul(Float32(2), mul(g, sub(p, y)))
    elif KIND == LS_MAE:
        return mul(g, _sign(sub(p, y)))
    elif KIND == LS_HUBER:
        var d = sub(p, y)
        if _abs(d) < delta:
            return mul(g, d)
        return mul(g, mul(delta, _sign(d)))
    elif KIND == LS_SMOOTH_L1:
        return smooth_l1_dp(p, y, delta, g)
    elif KIND == LS_NLL:
        return nll_dp(p, y, g)
    elif KIND == LS_KL_DIV:
        return kl_div_dp(p, y, g)
    elif KIND >= LS2_FIRST and KIND <= LS2_LAST:
        return ls2_dp[KIND](p, y, delta, g)
    elif KIND == LS_BCE_LOGITS:
        # delta is pos_weight
        return bce_logits_dp(p, y, delta, g)
    else:
        comptime assert False, "loss_term_dp: not an elementwise loss kind"
        return Float32(0)


@always_inline
def loss_term_dy[KIND: Int](p: Float32, y: Float32, delta: Float32, g: Float32) -> Float32:
    """g * d loss_term / d y (every elementwise kind, ls_elem_kind)."""
    comptime if KIND == LS_BCE_LOGITS:
        return bce_logits_dy(p, y, delta, g)
    elif KIND == LS_NLL:
        return nll_dy(p, y, g)
    elif KIND == LS_KL_DIV:
        return kl_div_dy(p, y, g)
    elif KIND >= LS2_FIRST and KIND <= LS2_LAST:
        return ls2_dy[KIND](p, y, delta, g)
    else:
        return -loss_term_dp[KIND](p, y, delta, g)


@always_inline
def op_ls_kind_fwd[KIND: Int](t: Int, a: Args):
    """OP_LS_KIND_FWD + KIND: p0 prediction, p1 target, p2 terms; f0 delta (Huber, pos_weight, beta, margin).
    Thread t = element t."""
    st(a.p2, t, loss_term[KIND](ld(a.p0, t), ld(a.p1, t), a.f0))


@always_inline
def op_ls_kind_vjp[KIND: Int, OPERAND: Int](t: Int, a: Args):
    """OP_LS_KIND_DP + KIND (OPERAND 0, the prediction's gradient) and OP_LS_KIND_DY + KIND (OPERAND 1, the
    target's): p0 prediction, p1 target, p2 upstream (the terms' gradient), p3 destination; f0 delta.
    Thread t = element t."""
    var p = ld(a.p0, t)
    var y = ld(a.p1, t)
    var g = ld(a.p2, t)
    comptime if OPERAND == 0:
        st(a.p3, t, loss_term_dp[KIND](p, y, a.f0, g))
    else:
        st(a.p3, t, loss_term_dy[KIND](p, y, a.f0, g))


# TOMBSTONE-NOTE (lane w530-t5, 2026-12-20): _row_max and _row_expsum (the FAST build's serial copies of the softmax
# row's maximum and sum) are gone with the three `not ROW_COOP` branches that used them: every build takes
# row_ce_fwd / row_ce_grad, core/lse_line.mojo's line, the one body of log-sum-exp and softmax. Bits change in `fast`
# only. Code recoverable at 5027208c0e.


@always_inline
def op_ls_ce_fwd(t: Int, a: Args):
    """Softmax cross-entropy of row t from logits: p0 logits (rows x i1),
    p1 codes (rows, float values), p2 row loss. log(sum exp(z - m)) -
    (z_y - m), the max subtracted first: the row loss of sequence/ops.mojo
    op_ce, term for term. A code outside [0, i1) gives NaN. Under ROW_COOP
    (autograd/row_ops.mojo, the IDENTICAL default) the exponential sum is
    the fold32 order (row_ce_fwd; DeviceExec runs rows of >= 32 columns on
    a coop cell, sequence/coop.mojo coop_row_ce_fwd, the same adds)."""
    row_ce_fwd(t, a)


@always_inline
def op_ls_ce_vjp(t: Int, a: Args):
    """Row t of the cross-entropy VJP: p0 logits (rows x i1), p1 codes, p2
    upstream (rows), p3 destination (rows x i1) = (softmax - onehot) * g:
    op_ce's gradient expression with its scale replaced by the upstream.
    Under ROW_COOP the sum is the fold32 order (row_ce_grad)."""
    row_ce_grad(t, a, ld(a.p2, t))


@always_inline
def op_ls_metric_term(t: Int, a: Args):
    """Per-element or per-row metric terms into p2[t]. i0 kind:
      MT_EQUAL        element t: 1 if code p0[t] equals code p1[t], else 0.
      MT_ARGMAX_EQUAL row t: 1 if p0[t] is the first maximum of row t of
                      p1 (rows x i1 scores), else 0.
      MT_LOG_LOSS     row t: -log(clip(probability of class p0[t])), p1 the
                      rows x i1 probabilities; i1 = 1 holds the positive
                      class only (1 - p for a negative row, then clipped).
      MT_SQUARED      element t: (p0[t] - p1[t])^2.
      MT_ABSOLUTE     element t: |p0[t] - p1[t]|.
      MT_CENTERED     element t: (p0[t] - p1[0])^2, p1 one word (the mean)."""
    var kind = a.i0
    if kind == MT_EQUAL:
        var same = Int(ld(a.p0, t)) == Int(ld(a.p1, t))
        st(a.p2, t, Float32(1) if same else Float32(0))
    elif kind == MT_ARGMAX_EQUAL:
        var cols = a.i1
        var base = t * cols
        var best = 0
        var m = ld(a.p1, base)
        for c in range(1, cols):
            var v = ld(a.p1, base + c)
            if v > m:
                m = v
                best = c
        st(a.p2, t, Float32(1) if best == Int(ld(a.p0, t)) else Float32(0))
    elif kind == MT_LOG_LOSS:
        var cols = a.i1
        var y = Int(ld(a.p0, t))
        var q: Float32
        if cols == 1:
            var p = ld(a.p1, t)
            q = p if y == 1 else sub(Float32(1), p)
        else:
            if y < 0 or y >= cols:
                a.p2.unsafe_store(t, nan[DType.float32]())
                return
            q = ld(a.p1, t * cols + y)
        st(a.p2, t, -ftz(identical_log(clip_probability(q))))
    elif kind == MT_SQUARED:
        var d = sub(ld(a.p0, t), ld(a.p1, t))
        st(a.p2, t, mul(d, d))
    elif kind == MT_ABSOLUTE:
        st(a.p2, t, _abs(sub(ld(a.p0, t), ld(a.p1, t))))
    else:
        var d = sub(ld(a.p0, t), ld(a.p1, 0))
        st(a.p2, t, mul(d, d))


@always_inline
def op_ls_pack(t: Int, a: Args):
    """AUC sort input, thread t < padded length: p0 scores, p1 labels (n,
    float 0/1), p2 keys, p3 sort labels; i0 n. Slots t >= n are padding
    (label AUC_PAD), ordered after every real row by the sort."""
    if t < a.i0:
        st(a.p2, t, ld(a.p0, t))
        st(a.p3, t, Float32(1) if ld(a.p1, t) == Float32(1) else Float32(0))
    else:
        st(a.p2, t, Float32(0))
        st(a.p3, t, AUC_PAD)


@always_inline
def op_ls_bitonic(t: Int, a: Args):
    """One compare-exchange stage of a bitonic sort network over the padded
    power-of-two length: p0 keys, p1 labels (exchanged together), i0 the
    merge size k, i1 the partner distance j. Thread t owns the pair
    (i, i + j), i = 2 j (t // j) + t % j; ascending when i & k == 0. The
    pairs of a stage are disjoint, so the network is the same on every
    executor and the result is independent of thread order."""
    var j = a.i1
    row_bitonic_exchange(a.p0, a.p1, 2 * j * (t // j) + t % j, j, a.i0)


@always_inline
def op_ls_scan_part(t: Int, a: Args):
    """Block t of i1 rows of the n = i0 sorted labels p0: p1[t] = the count
    of positive labels in the block (an exact integer)."""
    var lo = t * a.i1
    var hi = min(lo + a.i1, a.i0)
    var c = Float32(0)
    for k in range(lo, hi):
        if ld(a.p0, k) == Float32(1):
            c = add(c, Float32(1))
    st(a.p1, t, c)


@always_inline
def op_ls_scan_offs(t: Int, a: Args):
    """p1[t] = the block counts p0[0:t] added ascending (exclusive offset of
    block t). Thread t = block t; i0 blocks (unused by the body)."""
    var s = Float32(0)
    for b in range(t):
        s = add(s, ld(a.p0, b))
    st(a.p1, t, s)


@always_inline
def op_ls_scan_fill(t: Int, a: Args):
    """Exclusive positive counts of the sorted labels: p2[k] = positives in
    p0[0:k] for k in block t (i1 rows a block, n = i0, i2 blocks), from the
    block's offset p1[t]; the last block also writes p2[n] (all positives)."""
    var lo = t * a.i1
    var hi = min(lo + a.i1, a.i0)
    var run = ld(a.p1, t)
    for k in range(lo, hi):
        st(a.p2, k, run)
        if ld(a.p0, k) == Float32(1):
            run = add(run, Float32(1))
    if t == a.i2 - 1:
        st(a.p2, a.i0, run)


@always_inline
def _lower_bound(keys: FP, n: Int, v: Float32) -> Int:
    var lo = 0
    var hi = n
    while lo < hi:
        var mid = (lo + hi) // 2
        if ld(keys, mid) < v:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def _upper_bound(keys: FP, n: Int, v: Float32) -> Int:
    var lo = 0
    var hi = n
    while lo < hi:
        var mid = (lo + hi) // 2
        if ld(keys, mid) <= v:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def op_ls_auc_term(t: Int, a: Args):
    """Row t of the sorted (p0 keys, p1 labels), n = i0, p2 the exclusive
    positive counts (n + 1 words), p3 terms. A positive row in the tie
    group [i, j) of its score counts 2 x (negatives below i) + (negatives
    in the group), the tie-aware pair count of metrics/impl/binary_ranking
    .mojo; the term is that count over 2 x negatives. Negative rows give 0.
    The group bounds are binary searches, so ties cost no serial walk."""
    var n = a.i0
    if ld(a.p1, t) != Float32(1):
        st(a.p3, t, Float32(0))
        return
    var v = ld(a.p0, t)
    var i = _lower_bound(a.p0, n, v)
    var j = _upper_bound(a.p0, n, v)
    var pi = Int(ld(a.p2, i))
    var pj = Int(ld(a.p2, j))
    var negatives = n - Int(ld(a.p2, n))
    if negatives == 0:
        st(a.p3, t, Float32(0))
        return
    var c = 2 * (i - pi) + (j - i) - (pj - pi)
    st(a.p3, t, _div(Float32(c), Float32(2 * negatives)))


@always_inline
def op_ls_finish(t: Int, a: Args):
    """One-word epilogue into p2[0]. i0 mode:
      FIN_SQRT  sqrt(p0[0]).
      FIN_R2    1 - p0[0] / p1[0] (residual over total sum of squares); a
                constant target gives 1 for a perfect fit, else 0.
      FIN_AUC   p0[0] (the folded terms) / positives, positives = p1[i1]
                of the n = i1 rows; -1 when a class is missing."""
    var mode = a.i0
    if mode == FIN_SQRT:
        st(a.p2, 0, ftz(identical_sqrt(ld(a.p0, 0))))
    elif mode == FIN_R2:
        var ssr = ld(a.p0, 0)
        var sst = ld(a.p1, 0)
        if sst == Float32(0):
            st(a.p2, 0, Float32(1) if ssr == Float32(0) else Float32(0))
        else:
            st(a.p2, 0, sub(Float32(1), _div(ssr, sst)))
    else:
        var n = a.i1
        var positives = Int(ld(a.p1, n))
        if positives == 0 or positives == n:
            st(a.p2, 0, Float32(-1))
        else:
            st(a.p2, 0, _div(ld(a.p0, 0), Float32(positives)))


@always_inline
def apply_losses[OP: Int](t: Int, a: Args):
    comptime if OP > OP_LS_KIND_FWD and OP < OP_LS_KIND_FWD + LS_KIND_SLOTS:
        op_ls_kind_fwd[OP - OP_LS_KIND_FWD](t, a)
    elif OP > OP_LS_KIND_DP and OP < OP_LS_KIND_DP + LS_KIND_SLOTS:
        op_ls_kind_vjp[OP - OP_LS_KIND_DP, 0](t, a)
    elif OP > OP_LS_KIND_DY and OP < OP_LS_KIND_DY + LS_KIND_SLOTS:
        op_ls_kind_vjp[OP - OP_LS_KIND_DY, 1](t, a)
    elif OP == OP_LS_CE_FWD:
        op_ls_ce_fwd(t, a)
    elif OP == OP_LS_CE_VJP:
        op_ls_ce_vjp(t, a)
    elif OP == OP_LS_CE_KEPT_FWD:
        row_ce_kept_fwd[False](t, a)
    elif OP == OP_LS_CE_KEPT_WFWD:
        row_ce_kept_fwd[True](t, a)
    elif OP == OP_LS_CE_KEPT_VJP:
        row_ce_kept_grad[False](t, a)
    elif OP == OP_LS_CE_KEPT_WVJP:
        row_ce_kept_grad[True](t, a)
    elif OP == OP_LS_CE_KEPT_MEAN:
        op_ce_kept_mean(t, a)
    elif OP == OP_LS_METRIC_TERM:
        op_ls_metric_term(t, a)
    elif OP == OP_LS_PACK:
        op_ls_pack(t, a)
    elif OP == OP_LS_BITONIC:
        op_ls_bitonic(t, a)
    elif OP == OP_LS_SCAN_PART:
        op_ls_scan_part(t, a)
    elif OP == OP_LS_SCAN_OFFS:
        op_ls_scan_offs(t, a)
    elif OP == OP_LS_SCAN_FILL:
        op_ls_scan_fill(t, a)
    elif OP == OP_LS_AUC_TERM:
        op_ls_auc_term(t, a)
    elif OP == OP_LS_FINISH:
        op_ls_finish(t, a)
