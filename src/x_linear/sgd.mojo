# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PLAIN SGD: SGDClassifier, SGDRegressor, Perceptron, PassiveAggressive*,
SGDOneClassSVM (lane/algos-linear, 2026-09-27).

Reference: scikit-learn `sklearn/linear_model/_sgd_fast.pyx.tp`, `_plain_sgd`
(the epoch loop, lines ~458-628: the optimal/invscaling rates, the PA-I/PA-II
step, weight decay, Tsuruoka's cumulative L1 penalty `l1penalty`, the
objective-based stopping with `n_iter_no_change`, the adaptive rate's divide
by five) and the loss classes at the top of that file. Differences, named:
  * float32 throughout (theirs accumulates in float64);
  * (lane/neural-pass139) the per-sample path keeps their lazy `wscale`
    (w = wscale * v; the decay multiplies wscale only, the step adds
    update / wscale * x to v, the fold into v below 1e-9) with wscale a
    float-float pair (hi, lo) built from fma's exact transforms
    (`ws_decay`, `ws_mul`, `ws_div`, `ws_clip`), since float32 cannot hold
    1 - eta * alpha at 1M rows x 20 epochs (eta * alpha ~ 5e-8); the
    minibatch path and the warp form still multiply w directly;
  * (lane/neural-pass139) the per-sample one-class intercept (near 1) is a
    float-float (`ff_add`), the hinge decided on the margin p - 1
    (`oc_hinge`), and every SGD path returns offset_ = 1 - intercept for
    k == 1 (`oc_offset`), since float32 near 1 drops the late steps;
  * the shuffle is Fisher-Yates over splitmix64 (x_linear/ops.mojo), not
    their `SequentialDataset.shuffle` over numpy's MT19937, so a fit agrees
    with theirs in quality, not in bits; the OvR problem c is seeded
    `seed + 1000003 * c`;
  * (lane/neural-pass139) each sample's predictor w . x_i is MB_DBLK-column
    blocks, each a chain from zero, folded ascending (`mb_dot` with
    MB_DBLK), and the objective's penalty norms the same blocks
    (`sgd_reg_blocked`): the host's `sgd_one` and the device's
    team-parallel per-sample kernel (x_linear/device.mojo `_sgd_ps_grid`)
    run the same chains.
"""
from x_decomp.ops import (
    FP, IP, fa, fs, fm, fd, fmad, fsqrt, fexp, flog, fabs, fmax, fmin,
    ld, st, ldi, sti, i2f, fill, row_dot, shuffle, perm_fill, perm_key, perm_at, axpy_acc, scale_acc, ftzv, fz, xmad,
    fsign, X_LINEAR_HOST_SABOTAGE,
)
from std.memory import bitcast
from std.sys import llvm_intrinsic
from std.sys.info import is_gpu
from std.sys.info import is_apple_gpu
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, NUMERIC_FAST
from x_linear.team import Team, team_at
from x_linear.vfold import vdot, vabssum, vsum
from checks.numerics import identical_pow

comptime L_HINGE = 0
comptime L_LOG = 1
comptime L_MODHUBER = 2
comptime L_SQHINGE = 3
comptime L_PERCEPTRON = 4
comptime L_SQUARED = 10
comptime L_HUBER = 11
comptime L_EPSINS = 12
comptime L_SQEPSINS = 13

comptime LR_CONSTANT = 0
comptime LR_OPTIMAL = 1
comptime LR_INVSCALING = 2
comptime LR_ADAPTIVE = 3
comptime LR_PA1 = 5
comptime LR_PA2 = 6

comptime P_NONE = 0
comptime P_L2 = 1
comptime P_L1 = 2
comptime P_EN = 3


def sgd_loss(kind: Int, y: Float32, p: Float32, eps: Float32) -> Float32:
    if kind == L_HINGE or kind == L_PERCEPTRON:
        var thr = Float32(1) if kind == L_HINGE else Float32(0)
        var z = fm(p, y)
        return fs(thr, z) if z <= thr else Float32(0)
    if kind == L_LOG:
        var z = fm(p, y)
        if z > 18:
            return fexp(-z)
        if z < -18:
            return -z
        return flog(fa(Float32(1), fexp(-z)))
    if kind == L_MODHUBER:
        var z = fm(p, y)
        if z >= 1:
            return Float32(0)
        if z >= -1:
            var t = fs(Float32(1), z)
            return fm(t, t)
        return fm(Float32(-4), z)
    if kind == L_SQHINGE:
        var z = fs(Float32(1), fm(p, y))
        return fm(z, z) if z > 0 else Float32(0)
    if kind == L_SQUARED:
        var r = fs(p, y)
        return fm(Float32(0.5), fm(r, r))
    if kind == L_HUBER:
        var r = fs(p, y)
        var ar = fabs(r)
        if ar <= eps:
            return fm(Float32(0.5), fm(r, r))
        return fs(fm(eps, ar), fm(Float32(0.5), fm(eps, eps)))
    if kind == L_EPSINS:
        var r = fs(fabs(fs(y, p)), eps)
        return r if r > 0 else Float32(0)
    # L_SQEPSINS
    var r = fs(fabs(fs(y, p)), eps)
    return fm(r, r) if r > 0 else Float32(0)


def sgd_dloss(kind: Int, y: Float32, p: Float32, eps: Float32) -> Float32:
    if kind == L_HINGE or kind == L_PERCEPTRON:
        var thr = Float32(1) if kind == L_HINGE else Float32(0)
        return -y if fm(p, y) <= thr else Float32(0)
    if kind == L_LOG:
        var z = fm(p, y)
        if z > 18:
            return fm(-y, fexp(-z))
        if z < -18:
            return -y
        return fd(-y, fa(fexp(z), Float32(1)))
    if kind == L_MODHUBER:
        var z = fm(p, y)
        if z >= 1:
            return Float32(0)
        if z >= -1:
            return fm(fm(Float32(2), fs(Float32(1), z)), -y)
        return fm(Float32(-4), y)
    if kind == L_SQHINGE:
        var z = fs(Float32(1), fm(p, y))
        return fm(fm(Float32(-2), y), z) if z > 0 else Float32(0)
    if kind == L_SQUARED:
        return fs(p, y)
    if kind == L_HUBER:
        var r = fs(p, y)
        if fabs(r) <= eps:
            return r
        return eps if r > 0 else -eps
    if kind == L_EPSINS:
        var z = fs(y, p)
        if z > eps:
            return Float32(-1)
        if z < -eps:
            return Float32(1)
        return Float32(0)
    var z = fs(y, p)
    if z > eps:
        return fm(Float32(-2), fs(z, eps))
    if z < -eps:
        return fm(Float32(2), fs(-z, eps))
    return Float32(0)


# ------------------------------------------------ the host row chains (lane/neural-pass81)
# lane/neural-pass81 (2026-10-01; re-applied on cgr3-pr85 to the blocked
# predictor of lane/neural-pass139): the host's per-row folds without the
# per-step flush on the chain. `fmad(a, b, acc)` flushes its accumulator
# before and after each fused multiply-add; the operand flushes do not
# depend on the chain, the result flush does, and it was most of the row's
# latency. Here the chain runs the bare multiply-add (`xmad`) on flushed
# operands and, off the chain, notes whether any partial sum was subnormal.
# When none was, every flush of the accumulator returned its operand
# unchanged, so the bare chain IS the flushed chain, step by step, bit for
# bit; when one was, the row's fold is recomputed with the flushed steps.
# Host only, IDENTICAL only; the device keeps its kernels' words.
comptime SGD_HOST_TRACK = (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL and not X_LINEAR_HOST_SABOTAGE
)


@always_inline
def _subnormal8(v: SIMD[DType.float32, 8]) -> SIMD[DType.bool, 8]:
    var b = bitcast[DType.uint32](v)
    return (b & UInt32(0x7F800000)).eq(UInt32(0)) & (b & UInt32(0x007FFFFF)).ne(UInt32(0))


@always_inline
def _subnormal(v: Float32) -> Bool:
    var b = bitcast[DType.uint32](v)
    return ((b & UInt32(0x7F800000)) == UInt32(0)) & ((b & UInt32(0x007FFFFF)) != UInt32(0))


@always_inline
def _mb_dot_tracked(x: FP, i: Int, d: Int, w: FP, woff: Int, blk: Int) -> Float32:
    """`mb_dot(x, i, d, w, woff, blk)` (blk > 0) by the tracked chains above:
    the same blk-column blocks from zero, 8 advancing together, each in
    column order, folded ascending with fa; the same words."""
    var base = i * d
    var nb = (d + blk - 1) // blk
    var total = Float32(0)
    var hit = SIMD[DType.bool, 8](fill=False)
    var g0 = 0
    while g0 < nb:
        var accs = SIMD[DType.float32, 8](0)
        for k in range(blk):
            comptime for b in range(8):
                var j = (g0 + b) * blk + k
                if g0 + b < nb and j < d:
                    accs[b] = xmad(fz(ld(x, base + j)), fz(ld(w, woff + j)), accs[b])
            hit = hit | _subnormal8(accs)
        comptime for b in range(8):
            if g0 + b < nb:
                total = fa(total, accs[b])
        g0 += 8
    if hit.reduce_or():
        return mb_dot(x, i, d, w, woff, blk)
    return total


@always_inline
def _sq_tracked(x: FP, i: Int, d: Int) -> Float32:
    """sum_j fmad(x_ij, x_ij, .), j ascending (the PA rates' |x_i|^2) by the
    tracked chain above; the same word."""
    var acc = Float32(0)
    var sub = False
    for j in range(d):
        var xj = fz(ld(x, i * d + j))
        acc = xmad(xj, xj, acc)
        sub = sub | _subnormal(acc)
    if sub:
        acc = Float32(0)
        for j in range(d):
            var xj = ld(x, i * d + j)
            acc = fmad(xj, xj, acc)
    return acc


@always_inline
def _prefetch_row(x: FP, off: Int, d: Int):
    var j = 0
    while j < d:
        llvm_intrinsic["llvm.prefetch.p0", NoneType]((x.unsafe_offset(off).unsafe_offset(j)).unsafe_bitcast[NoneType](), Int32(0), Int32(3), Int32(1))
        j += 16


# THE WARM START (lane w520-s1, scikit-learn's partial_fit, warm_start and
# fit(coef_init=, intercept_init=, offset_init=)): the fit request's int
# words 14..16 (SGD_IP_WARM, SGD_IP_T0, SGD_IP_EPOCH_BASE) and, when warm,
# the start words behind the targets and weights in the target block:
# [coef (P x d) | intercept (P)], SGDOneClassSVM's intercept word its
# offset_ (the start intercept is 1 - offset_, `oc_offset`'s inverse). As in
# scikit-learn's `_plain_sgd`, a call starts from the weights and the
# intercept and continues t; its own state (wscale 1, q and u zero, the
# adaptive eta at eta0, the stopping words) starts fresh. The epoch base
# offsets the shuffle's epoch key, so a later partial_fit call draws a new
# order (scikit-learn's random state moves on between calls). Cold (word 14
# zero, or a request of 14 words): zero weights, the kind's start intercept,
# t = 1 and base 0, the words every fit had. Read once per problem, outside
# every loop.
comptime SGD_IP_WARM = 14
comptime SGD_IP_T0 = 15
comptime SGD_IP_EPOCH_BASE = 16
# THE FIT HISTORY (lane w530-t11, store_history): int word 17, 1 when the result words carry the history block
# (x_linear/sgd_loop_words.mojo `sgd_history_word`); 0 (every other caller, and a request of fewer words) keeps none.
# Read once per fit; it picks the HIST variant of the epoch loop per problem.
comptime SGD_IP_HISTORY = 17
# AVERAGED SGD AND EARLY STOPPING (lane w698, scikit-learn's `average`, `early_stopping` and `validation_fraction`;
# x_linear/sgd_member.mojo reads them once per fit). Int words 18..20; a request of fewer words (the checks' callers:
# padded by x_linear/x_linear_host_impl.mojo on the host, read behind a length test on the device) asks for neither:
#   SGD_IP_AVG    the average's start A, 0 off: the weights are averaged over every step from the A-th sample on
#                 (scikit-learn's `0 < average <= t`, t counting samples from 1; average=True is 1, an int k is k);
#   SGD_IP_AVG_U  the minibatch fits' sample counter at the call's start (1 for a fit; a partial_fit continues it); the
#                 per-sample fit's own t counts the same samples;
#   SGD_IP_VAL    early stopping's held-out row count n_val (0 off). The ORDER WORDS follow the start words in the
#                 target block: n Int32 bit patterns, [the n - n_val training rows ascending | the n_val held-out rows
#                 ascending], drawn once a fit by the member (`_validation_order`, core/holdout_split.mojo: an integer function of
#                 the seed that both columns read as words). The held-out rows are never trained on: every epoch's
#                 order is the training rows (`sgd_order_fill`, x_linear/sgd_end.mojo `sgd_perm_es_kernel`).
# The default fit (neither asked) runs the variants instantiated with AVG = ES = False: the statements it ran before.
comptime SGD_IP_AVG = 18
comptime SGD_IP_AVG_U = 19
comptime SGD_IP_VAL = 20
comptime SGD_IP_WORDS = 21


@fieldwise_init
struct SgdExt(Copyable, Movable):
    """One problem's averaged-SGD and early-stopping words (lane w698, the module note above); `sgd_ext_off()` asks
    for neither. `avg` / `avg_b`: the addresses of its d running-average weights and of its running-average
    intercept (SGDOneClassSVM: the intercept, 1 - offset_), read only by the AVG variants; `avg_a` the start A;
    `avg_u` the minibatch fits' sample counter at the start. `order` the order words (Int32), `n_tr` / `n_val` the
    training and held-out row counts; `terms` n_val float32 scratch words of the score; `val_den` the score's
    denominator (`sgd_val_den_t`, once a fit); `regression` the score is R^2 (else the accuracy); read only by the ES
    variants."""
    var avg: Int
    var avg_b: Int
    var avg_s: Int
    var avg_a: Int
    var avg_u: Int
    var order: Int
    var n_tr: Int
    var n_val: Int
    var terms: Int
    var val_den: Float32
    var regression: Bool


def sgd_ext_off() -> SgdExt:
    """No average, no early stopping."""
    return SgdExt(0, 0, 0, 0, 1, 0, 0, 0, 0, Float32(1), False)


@always_inline
def sgd_avg_span(u0: Int, rows: Int, a: Int) -> Tuple[Int, Int]:
    """(m, W) of one step over the sample counts u0 .. u0 + rows - 1 (scikit-learn's t, from 1) with the average from
    count `a`: m the step's counts at or past a, W every count averaged so far, this step's included. One sample
    (rows 1): m = 1 and W = t - a + 1 from t = a on, scikit-learn's divisor; a minibatch step weighs its iterate by
    the samples it covers. ONE body: the host's per-sample and minibatch fits, the device's three-launch driver and
    its per-sample kernel all call it."""
    var m = max(0, u0 + rows - max(u0, a))
    return (m, max(0, u0 + rows - a))


@always_inline
def sgd_avg_into(avg: Float32, w: Float32, mf: Float32, wf: Float32) -> Float32:
    """The running mean's step: avg + (w - avg) m / W as fa(avg, fd(fm(fs(w, avg), m), W)) (m = 1: scikit-learn's
    dense (w - avg) / (t - average + 1), the multiply by 1 exact). Every column's average runs this statement."""
    return fa(avg, fd(fm(fs(w, avg), mf), wf))


@always_inline
def sgd_avg_weights(avgp: FP, w: FP, woff: Int, d: Int, hi: Float32, lo: Float32, mf: Float32, wf: Float32):
    """The d running-average weights after a step: w_j = wscale v_j (`ws_mul`; the minibatch passes (1, 0))."""
    for j in range(d):
        st(avgp, j, sgd_avg_into(ld(avgp, j), ws_mul(ld(w, woff + j), hi, lo), mf, wf))


@always_inline
def sgd_val_pred(x: FP, i: Int, d: Int, w: FP, woff: Int, hi: Float32, lo: Float32, b: Float32) -> Float32:
    """Row i's decision for the validation score: the training predictor's blocked dot (`mb_dot` with MB_DBLK, the
    same words on the host and in a device thread), times wscale, plus the intercept."""
    return fa(ws_mul(mb_dot(x, i, d, w, woff, MB_DBLK), hi, lo), b)


@always_inline
def sgd_val_term(p: Float32, y: Float32, sw: Float32, regression: Bool) -> Float32:
    """A held-out row's term of scikit-learn's `score` (`_ValidationScoreCallback`, sample weights included; sw 1
    without them): R^2's sw (y - p)^2, or the accuracy's sw where the class (+1 when p > 0, else -1, scikit-learn's
    binary `predict`) is the row's target."""
    if regression:
        var r = fs(y, p)
        return fm(sw, fm(r, r))
    var pred = Float32(1) if p > 0 else Float32(-1)
    return sw if pred == y else Float32(0)


@always_inline
def sgd_val_score(num: Float32, den: Float32, regression: Bool) -> Float32:
    """The validation score from its folded terms: the accuracy num / den, or R^2 1 - num / den (r2_score's
    force_finite: den 0 gives 1 for a perfect fit, else 0)."""
    if regression:
        if den == 0:
            return Float32(1) if num == 0 else Float32(0)
        return fs(Float32(1), fd(num, den))
    return fd(num, den)


@always_inline
def sgd_es_patience(score: Float32, best: Float32, no_improve: Int, tol: Float32) -> Tuple[Float32, Int]:
    """scikit-learn's early-stopping rule (`_plain_sgd`): an epoch whose score is below best_score + tol counts as no
    improvement (tol None, -3.0e38, never counts), the count restarts otherwise, and the best score is kept. The
    best starts at -3.0e38 (their -inf). Returns (best, no_improve). ONE body: every column's ES epoch end."""
    var ni = 0
    if tol > Float32(-3.0e38) and score < fa(best, tol):
        ni = no_improve + 1
    var b = best
    if score > b:
        b = score
    return (b, ni)


def sgd_val_den_t(t: Team, lab: FP, swp: FP, has_sw: Bool, order: IP, n_tr: Int, n_val: Int, regression: Bool,
                  terms: FP, parts: FP) -> Float32:
    """The validation score's denominator, once a fit (the held-out rows do not change): the accuracy's weight sum
    (n_val without weights), or R^2's sum sw (y - ybar)^2 with ybar the weighted mean of the held-out targets `lab`
    (r2_score with sample_weight). Each sum is `vsum`'s order; a team of one (the host) and a device block give the
    same words. `terms` n_val scratch words; every thread returns the denominator."""
    if not regression and not has_sw:
        return i2f(n_val)
    if not regression:
        for r in range(t.tid, n_val, t.nt):
            st(terms, r, ld(swp, ldi(order, n_tr + r)))
        t.sync()
        return vsum(t, terms, 0, n_val, parts)
    for r in range(t.tid, n_val, t.nt):
        var i = ldi(order, n_tr + r)
        st(terms, r, fm(ld(swp, i) if has_sw else Float32(1), ld(lab, i)))
    t.sync()
    var num = vsum(t, terms, 0, n_val, parts)
    var wsum = i2f(n_val)
    if has_sw:
        for r in range(t.tid, n_val, t.nt):
            st(terms, r, ld(swp, ldi(order, n_tr + r)))
        t.sync()
        wsum = vsum(t, terms, 0, n_val, parts)
    var ybar = fd(num, wsum)
    for r in range(t.tid, n_val, t.nt):
        var i = ldi(order, n_tr + r)
        var dy = fs(ld(lab, i), ybar)
        st(terms, r, fm(ld(swp, i) if has_sw else Float32(1), fm(dy, dy)))
    t.sync()
    return vsum(t, terms, 0, n_val, parts)


def sgd_val_score_t(t: Team, terms: FP, n_val: Int, den: Float32, regression: Bool, parts: FP) -> Float32:
    """The epoch's validation score from its n_val terms (`sgd_val_term`, written before): `vsum`, then
    `sgd_val_score`. Every thread returns it; R^2 of fewer than two rows is
    undefined (NaN, scikit-learn's r2_score), which never counts against the patience and is never the best."""
    if regression and n_val < 2:
        return bitcast[DType.float32](UInt32(0x7FC00000))
    return sgd_val_score(vsum(t, terms, 0, n_val, parts), den, regression)


def sgd_val_score_host(x: FP, ys: FP, swp: FP, has_sw: Bool, d: Int, w: FP, woff: Int, hi: Float32, lo: Float32,
                       b: Float32, ext: SgdExt) -> Float32:
    """The host column's epoch score: every held-out row's term (`sgd_val_pred`, `sgd_val_term`), then
    `sgd_val_score_t` on a team of one (the device's block fold's words). Serial inside the problem's worker, after
    the epoch it scores (serial by nature, the samples' order is the algorithm); the problems are the parallel units
    (x_linear/sgd_host.mojo `par_rows`)."""
    var order = IP(unsafe_from_address=ext.order)
    var terms = FP(unsafe_from_address=ext.terms)
    for r in range(ext.n_val):
        var i = ldi(order, ext.n_tr + r)
        var p = sgd_val_pred(x, i, d, w, woff, hi, lo, b)
        st(terms, r, sgd_val_term(p, ld(ys, i), ld(swp, i) if has_sw else Float32(1), ext.regression))
    return sgd_val_score_t(team_at(0, 1, terms, 0, 0, 0), terms, ext.n_val, ext.val_den, ext.regression, terms)


def sgd_order_fill(idx: IP, ext: SgdExt, shuffled: Bool, key: UInt64):
    """Early stopping's epoch order: idx[r] = order[perm_at(r, n_tr, key)] (shuffled: the training rows in the epoch's
    keyed order) or order[r] (the training rows ascending: scikit-learn's unshuffled pass, which skips the held-out
    rows). Once an epoch (shuffled) or once a fit."""
    var order = IP(unsafe_from_address=ext.order)
    for r in range(ext.n_tr):
        var pos = perm_at(r, ext.n_tr, key) if shuffled else r
        sti(idx, r, ldi(order, pos))


@always_inline
def sgd_history_keep(hist: Int, epoch: Int, mean_obj: Float32):
    """store_history (lane w530-t11): the problem's history block at `hist` ([count | values]) records `epoch`'s
    mean objective, the value its stopping test compared. HIST variants only; the device's epoch ends write the same
    two words (x_linear/sgd_end.mojo)."""
    var hp = FP(unsafe_from_address=hist)
    st(hp, 1 + epoch, mean_obj)
    st(hp, 0, i2f(epoch + 1))


@fieldwise_init
struct SgdStart(Copyable, Movable):
    """One problem's start (module note THE WARM START): `init` the address
    of its d start weights (0: cold), `intercept` its start intercept word
    (SGDOneClassSVM: its offset_), `t0` the first t, `epoch_base` the
    shuffle's first epoch key."""
    var init: Int
    var intercept: Float32
    var t0: Int
    var epoch_base: Int


def sgd_start_cold() -> SgdStart:
    """The cold start: zero weights, the kind's start intercept, t = 1."""
    return SgdStart(0, Float32(0), 1, 0)


def sgd_start_of(warm: Bool, block: Int, problems: Int, d: Int, c: Int, t0: Int, epoch_base: Int) -> SgdStart:
    """Problem c's start from the request's words: `block` the address of
    the start words [coef (P x d) | intercept (P)] (read only when warm)."""
    if not warm or block == 0:
        return sgd_start_cold()
    var words = FP(unsafe_from_address=block)
    return SgdStart(block + 4 * c * d, ld(words, problems * d + c), max(t0, 1), max(epoch_base, 0))


@always_inline
def sgd_start_weights(w: FP, woff: Int, d: Int, start: SgdStart):
    """The problem's d weights at its start: zeros, or the start words."""
    if start.init == 0:
        fill(w, woff, d, Float32(0))
        return
    var src = FP(unsafe_from_address=start.init)
    for j in range(d):
        st(w, woff + j, ld(src, j))


@always_inline
def sgd_start_intercept(start: SgdStart, one_class: Bool) -> Float32:
    """The problem's start intercept: the kind's (1 for SGDOneClassSVM, else
    0), or the start word (SGDOneClassSVM's offset_ o gives 1 - o)."""
    if start.init == 0:
        return Float32(1) if one_class else Float32(0)
    return fs(Float32(1), start.intercept) if one_class else start.intercept


def sgd_one[HIST: Bool = False, AVG: Bool = False, ES: Bool = False](
    x: FP, ys: FP, n: Int, d: Int,
    loss: Int, penalty: Int, alpha: Float32, l1_ratio_in: Float32,
    lr: Int, eta0: Float32, power_t: Float32, eps: Float32,
    fit_intercept: Bool, max_iter: Int, tol: Float32, n_iter_no_change: Int,
    do_shuffle: Bool, seed: UInt64, one_class: Bool,
    w: FP, woff: Int, b: FP, boff: Int, q: FP, idx: IP,
    swp: FP, has_sw: Bool, wpos: Float32, wneg: Float32, has_cw: Bool,
    start: SgdStart, ext: SgdExt, hist: Int = 0,
) -> Int:
    """One binary/regression problem on targets `ys`. Returns epochs run,
    or -1 on a non-finite weight (their ValueError). `start` (lane
    w520-s1): a warm start (partial_fit, warm_start, coef_init) begins from
    its words, at its t and epoch base; `sgd_start_cold()` the cold start.
    `HIST` / `hist` (lane w530-t11, store_history): the variant that keeps
    each epoch's mean objective in the problem's history block at `hist`
    when the stopping test runs (`sgd_history_keep`). `AVG` / `ES` (lane
    w698, compile-time variants chosen once per problem; `ext` their words,
    read by them alone): AVG keeps the running average of the weights and
    the intercept after every step from the ext.avg_a-th sample on
    (`sgd_avg_span`, `sgd_avg_into`; scikit-learn's ASGD in the dense form,
    taken where `_plain_sgd` calls `add_average`: after the L2 shrink and
    the update, before the L1 truncation. With an L1 term scikit-learn's
    lazy (a, b) bookkeeping then also adds every later truncation to the
    whole past of the average, a drift that grows with the steps and is no
    average of iterates; it is not reproduced here);
    ES trains on the ext.n_tr training rows only, computes no training
    objective (scikit-learn's `_plain_sgd` with early_stopping) and stops
    on the held-out score (`sgd_val_score_host`, `sgd_es_patience`); its
    HIST variant records each epoch's score."""
    var l1_ratio = l1_ratio_in
    if penalty == P_L2:
        l1_ratio = Float32(0)
    elif penalty == P_L1:
        l1_ratio = Float32(1)
    sgd_start_weights(w, woff, d, start)
    fill(q, 0, d, Float32(0))
    var intercept = sgd_start_intercept(start, one_class)
    var il = Float32(0)  # one-class: the intercept's low word
    # the shuffled rows miss the caches: the host fetches ~2 KB of rows ahead
    var pf_ahead = max(1, min(16, 2048 // (4 * d + 1)))
    # the rows an epoch visits: every row, or (ES) the training rows, in the order words' ascending order
    var rows = n
    comptime if ES:
        rows = ext.n_tr
        sgd_order_fill(idx, ext, False, UInt64(0))
    else:
        for i in range(n):
            sti(idx, i, i)
    var rng = seed
    var eta = eta0
    var optimal_init = Float32(0)
    if lr == LR_OPTIMAL:
        var typw = fsqrt(fd(Float32(1), fsqrt(alpha)))
        var g0 = sgd_dloss(loss, Float32(1), -typw, eps)
        var initial_eta0 = fd(typw, fmax(Float32(1), g0))
        optimal_init = fd(Float32(1), fm(initial_eta0, alpha))
    var u = Float32(0)
    var t = start.t0
    # ES: the best validation score starts at -3.0e38 (their -inf), the loss rule's best objective at 3.0e38
    var best = Float32(-3.0e38) if ES else Float32(3.0e38)
    var no_improve = 0
    var decay_factor = fm(fs(Float32(1), l1_ratio), alpha)
    # their WeightVector's wscale, a float-float (hi, lo): w = wscale * v
    var whi = Float32(1)
    var wlo = Float32(0)
    var epochs = 0
    for epoch in range(max_iter):
        epochs = epoch + 1
        var objective = Float32(0)
        if do_shuffle:
            comptime if ES:
                sgd_order_fill(idx, ext, True, perm_key(seed, start.epoch_base + epoch))
            else:
                perm_fill(idx, n, perm_key(seed, start.epoch_base + epoch))
        for r in range(rows):
            var i = ldi(idx, r)
            var y = ld(ys, i)
            # lane/neural-pass139: the predictor as MB_DBLK-column blocks,
            # each from zero, folded ascending (`mb_dot`; the device's
            # team-parallel per-sample kernel takes the same words)
            var dotv: Float32
            comptime if not is_gpu() and SGD_HOST_TRACK:
                if r + pf_ahead < rows:
                    _prefetch_row(x, Int(ldi(idx, r + pf_ahead)) * d, d)
                dotv = _mb_dot_tracked(x, i, d, w, woff, MB_DBLK)
            else:
                dotv = mb_dot(x, i, d, w, woff, MB_DBLK)
            var dotw = ws_mul(dotv, whi, wlo)
            # one-class: the intercept is the float-float (intercept, il)
            var p = fa(fa(dotw, il), intercept) if one_class else fa(dotw, intercept)
            if lr == LR_OPTIMAL:
                eta = fd(Float32(1), fm(alpha, fs(fa(optimal_init, i2f(t)), Float32(1))))
            elif lr == LR_INVSCALING:
                eta = fd(eta0, identical_pow(i2f(t), power_t))
            var oc = one_class and loss == L_HINGE
            var och = oc_hinge(dotw, intercept, il)
            var cur = och[0] if oc else sgd_loss(loss, y, p, eps)
            # ES (lane w698): no training objective (scikit-learn computes none with early_stopping); `cur` still
            # feeds the passive-aggressive step below
            comptime if not ES:
                objective = fa(objective, cur)
                if lr != LR_PA1 and lr != LR_PA2:
                    if penalty != P_NONE and tol > Float32(-3.0e38):
                        # lane/neural-pass139: the norms as MB_DBLK-weight blocks
                        # (`sgd_reg_blocked`); only `tol` reads the objective
                        var nrm = sgd_reg_blocked(w, woff, d)
                        # wscale's norms: wscale^2 |v|^2 and wscale |v|_1
                        var n2 = fm(fm(whi, whi), nrm[0])
                        var n1 = fm(whi, nrm[1])
                        var reg = fa(fm(fm(fs(Float32(1), l1_ratio), Float32(0.5)), n2), fm(l1_ratio, n1))
                        objective = fa(objective, fm(alpha, reg))
                    if one_class:
                        objective = fa(objective, fm(intercept, alpha))
            var update: Float32
            if lr == LR_PA1 or lr == LR_PA2:
                var sq = Float32(0)
                comptime if not is_gpu() and SGD_HOST_TRACK:
                    sq = _sq_tracked(x, i, d)
                else:
                    for j in range(d):
                        var xj = ld(x, i * d + j)
                        sq = fmad(xj, xj, sq)
                if lr == LR_PA1:
                    if sq == 0:
                        continue
                    update = fmin(eta0, fd(cur, sq))
                else:
                    update = fd(cur, fa(sq, fd(Float32(0.5), eta0)))
                if loss == L_HINGE:
                    update = fm(update, y)
                elif fs(y, p) < 0:
                    update = -update
            else:
                var dl = och[1] if oc else sgd_dloss(loss, y, p, eps)
                if dl < Float32(-1e12):
                    dl = Float32(-1e12)
                elif dl > Float32(1e12):
                    dl = Float32(1e12)
                update = fm(-eta, dl)
            if has_cw or has_sw:
                # theirs: update *= class_weight * sample_weight
                var cw = Float32(1)
                if has_cw:
                    cw = wpos if y > 0 else wneg
                var swi = ld(swp, i) if has_sw else Float32(1)
                update = fm(update, fm(cw, swi))
            if penalty == P_L2 or penalty == P_EN:
                # their w.scale: wscale *= max(0, 1 - decay_factor * eta),
                # folded into v below 1e-9 (their reset_wscale)
                var ws = ws_decay(whi, wlo, fm(decay_factor, eta))
                whi = ws[0]
                wlo = ws[1]
                if whi < WS_RESET:
                    ws_fold(w, woff, d, whi, wlo)
                    whi = Float32(1)
                    wlo = Float32(0)
            if update != 0:
                axpy_acc(w, woff, ws_div(update, whi, wlo), x, i * d, d)
            if fit_intercept:
                var iu = update
                if one_class:
                    iu = fs(iu, fm(eta, alpha))
                if iu != 0:
                    if one_class:
                        var ia = ff_add(intercept, il, iu)
                        intercept = ia[0]
                        il = ia[1]
                    else:
                        intercept = fa(intercept, iu)
            comptime if AVG:
                # the average of the iterates (lane w698): sample t is averaged from t = ext.avg_a on, after its
                # shrink and its update and BEFORE its L1 truncation below, `_plain_sgd`'s statement order (a
                # passive-aggressive row skipped above is not a step, as in theirs)
                var span = sgd_avg_span(t, 1, ext.avg_a)
                if span[0] > 0:
                    var mf = i2f(span[0])
                    var wf = i2f(span[1])
                    sgd_avg_weights(FP(unsafe_from_address=ext.avg), w, woff, d, whi, wlo, mf, wf)
                    var ab = FP(unsafe_from_address=ext.avg_b)
                    st(ab, 0, sgd_avg_into(ld(ab, 0), fa(intercept, il) if one_class else intercept, mf, wf))
            if penalty == P_L1 or penalty == P_EN:
                u = fa(u, fm(fm(l1_ratio, eta), alpha))
                _l1_clip(w, woff, q, u, d, whi)
            t += 1
        # their floating-point under-/overflow check
        var finite = intercept == intercept and fabs(intercept) < Float32(3.0e38)
        for j in range(d):
            var wj = ws_mul(ld(w, woff + j), whi, wlo)
            if not (wj == wj and fabs(wj) < Float32(3.0e38)):
                finite = False
        if not finite:
            st(b, boff, Float32(0))
            fill(w, woff, d, Float32(0))
            return -1
        comptime if ES:
            # early stopping (lane w698): the held-out score of this epoch's weights, scikit-learn's rule on it
            if tol > Float32(-3.0e38):
                var score = sgd_val_score_host(x, ys, swp, has_sw, d, w, woff, whi, wlo, intercept, ext)
                comptime if HIST:
                    sgd_history_keep(hist, epoch, score)  # store_history: the score the test compares
                var pat = sgd_es_patience(score, best, no_improve, tol)
                best = pat[0]
                no_improve = pat[1]
        else:
            var mean_obj = fd(objective, i2f(n))
            comptime if HIST:
                if tol > Float32(-3.0e38):
                    sgd_history_keep(hist, epoch, mean_obj)  # store_history (lane w530-t11)
            if tol > Float32(-3.0e38) and mean_obj > fs(best, tol):
                no_improve += 1
            else:
                no_improve = 0
            if mean_obj < best:
                best = mean_obj
        if no_improve >= n_iter_no_change:
            if lr == LR_ADAPTIVE and eta > Float32(1e-6):
                eta = fd(eta, Float32(5))
                no_improve = 0
            else:
                break
    # coef = wscale * v
    for j in range(d):
        st(w, woff + j, ws_mul(ld(w, woff + j), whi, wlo))
    # one-class: the slot holds offset_ = 1 - intercept (`oc_offset`)
    st(b, boff, oc_offset(intercept, il) if one_class else intercept)
    comptime if AVG:
        st(FP(unsafe_from_address=ext.avg_s), 0, i2f(1 if t > ext.avg_a else 0))
        if one_class:
            # the average's intercept word in the slot's convention too: SGDOneClassSVM's offset_ = 1 - intercept
            var ab = FP(unsafe_from_address=ext.avg_b)
            st(ab, 0, fs(Float32(1), ld(ab, 0)))
    return epochs


# `sgd_fit`'s target for problem c (the device per-sample kernel's too).
@always_inline
def _sgd_target(k: Int, c: Int, v: Float32) -> Float32:
    """`sgd_fit`'s `ys[i]` for label v (problem c of k classes)."""
    if k == 0:
        return v
    if k == 1:
        return Float32(1)
    if k == 2:
        return Float32(1) if v == Float32(1) else Float32(-1)
    return Float32(1) if v == i2f(c) else Float32(-1)


# TOMBSTONE: MOJOLEARN_SGD_PERC_AVG (loser, REVERTED rab5-perc) deleted 2026-11-15 by lane/expdel-03-linear; code recoverable at 8b2e35c54e.
# Restore: git apply experiments/removed/MOJOLEARN_SGD_PERC_AVG.patch; record in docs/TOMBSTONES.md.
# The SGD_PERC_QOLD marker below moved here from x_linear/sgd_avg.mojo (file deleted with SGD_PERC_AVG).
# TOMBSTONE: MOJOLEARN_SGD_PERC_QOLD (DROPPED-quality) deleted 2026-10-04 by 170cbedc0; code recoverable at 170cbedc0^.
# Restore: git apply experiments/removed/MOJOLEARN_SGD_PERC_QOLD.patch; record in docs/TOMBSTONES.md.


@always_inline
def sgd_mb_on(batch: Int, k: Int, lr: Int) -> Bool:
    """Whether a problem takes the minibatch form (lane/neural-pass103): a batch
    size was given. Since lane/neural-pass132 the one-class problem and the
    passive-aggressive rates take it too (see `mb_row`, `sgd_mb_one`)."""
    return batch > 0


@always_inline
def _clip_one(z: Float32, uq_pos: Float32, uq_neg: Float32) -> Float32:
    """Tsuruoka's cumulative clip of one weight (fa(u, q) and fs(u, q) given)."""
    if z > 0:
        return fmax(Float32(0), fs(z, uq_pos))
    if z < 0:
        return fmin(Float32(0), fa(z, uq_neg))
    return z


# ------------------------------------------------ wscale as float-float (lane/neural-pass139)
# Their WeightVector (`_weight_vector.pyx.tp`): w = wscale * v with wscale a
# float64 scalar. Ours is a float-float pair (hi, lo), hi + lo the value,
# |lo| <= ulp(hi) / 2, every statement one of the lane's identical ops
# (fa / fs / fm / fd / fmad: one rounding each, the flush around it), so
# every column rounds alike and Apple needs no FP64. With wscale = (1, 0)
# (the PA rates, penalty none and L1, which never scale) each statement
# reduces exactly: `ws_mul(a, 1, 0)` = fm(a, 1) = a, `ws_div(a, 1, 0)` =
# fd(a, 1) = a, `ws_clip(..., 1)` = the old clip. Host `sgd_one` and the
# device's `_sgd_ps_kernel_body` run the same statements.
comptime WS_RESET = Float32(1e-9)


@always_inline
def ws_mul(a: Float32, hi: Float32, lo: Float32) -> Float32:
    """a * (hi + lo) rounded once to float32: fmad(a, hi, fm(a, lo)); a zero
    lo is fm(a, hi) (so wscale = (1, 0) returns a, its sign and an infinity
    included)."""
    if lo == 0:
        return fm(a, hi)
    return fmad(a, hi, fm(a, lo))


@always_inline
def ws_div(a: Float32, hi: Float32, lo: Float32) -> Float32:
    """a / (hi + lo): c0 = fd(a, hi), then c0 (1 - lo / hi) as
    fmad(c0, fd(fs(0, lo), hi), c0); a zero lo is fd(a, hi)."""
    if lo == 0:
        return fd(a, hi)
    var c0 = fd(a, hi)
    return fmad(c0, fd(fs(Float32(0), lo), hi), c0)


@always_inline
def ws_decay(hi: Float32, lo: Float32, s: Float32) -> Tuple[Float32, Float32]:
    """Their `w.scale(max(0, 1 - s))` for s = decay_factor * eta (float32):
    (hi + lo) - s (hi + lo) in float-float. A factor fs(1, s) <= 0 is
    (0, 0) (their scale(0); the caller's reset then zeroes v).
      ph = fm(s, hi); pe = fmad(s, hi, -ph)       (two-prod: s hi = ph + pe)
      pl = fmad(s, lo, pe)                        (s lo + pe)
      sh = fs(hi, ph); bb = fs(sh, hi)            (two-sum of hi and -ph)
      er = fa(fs(hi, fs(sh, bb)), fs(-ph, bb))
      tl = fa(er, fs(lo, pl))
      nh = fa(sh, tl); nl = fs(tl, fs(nh, sh))    (fast two-sum)"""
    if fs(Float32(1), s) <= 0:
        return (Float32(0), Float32(0))
    var ph = fm(s, hi)
    var pe = fmad(s, hi, -ph)
    var pl = fmad(s, lo, pe)
    var sh = fs(hi, ph)
    var bb = fs(sh, hi)
    var er = fa(fs(hi, fs(sh, bb)), fs(-ph, bb))
    var tl = fa(er, fs(lo, pl))
    var nh = fa(sh, tl)
    var nl = fs(tl, fs(nh, sh))
    return (nh, nl)


@always_inline
def ff_add(h: Float32, l: Float32, a: Float32) -> Tuple[Float32, Float32]:
    """(h + l) + a in float-float (the one-class intercept's step):
      sh = fa(h, a); bb = fs(sh, h)               (two-sum of h and a)
      er = fa(fs(h, fs(sh, bb)), fs(a, bb))
      tl = fa(er, l)
      nh = fa(sh, tl); nl = fs(tl, fs(nh, sh))    (fast two-sum)"""
    var sh = fa(h, a)
    var bb = fs(sh, h)
    var er = fa(fs(h, fs(sh, bb)), fs(a, bb))
    var tl = fa(er, l)
    var nh = fa(sh, tl)
    var nl = fs(tl, fs(nh, sh))
    return (nh, nl)


@always_inline
def oc_hinge(dotw: Float32, ih: Float32, il: Float32) -> Tuple[Float32, Float32]:
    """The one-class hinge (y = 1, threshold 1) on p = dotw + (ih + il),
    decided on the margin m = p - 1 = fa(fa(fs(ih, 1), il), dotw) (ih - 1
    exact for ih in [0.5, 2]): (loss, dloss) = (fs(0, m), -1) when m <= 0,
    else (0, 0). Their dloss decides z <= 1 in float64; float32's p near 1
    cannot."""
    var m = fa(fa(fs(ih, Float32(1)), il), dotw)
    if m <= 0:
        return (fs(Float32(0), m), Float32(-1))
    return (Float32(0), Float32(0))


@always_inline
def oc_offset(ih: Float32, il: Float32) -> Float32:
    """offset_ = 1 - (ih + il) rounded once: fs(fs(1, ih), il) (1 - ih
    exact for ih in [0.5, 2])."""
    return fs(fs(Float32(1), ih), il)


def ws_fold(w: FP, woff: Int, d: Int, hi: Float32, lo: Float32):
    """Their `reset_wscale`: v_j = ws_mul(v_j, hi, lo) (the caller then sets
    wscale = (1, 0))."""
    for j in range(d):
        st(w, woff + j, ws_mul(ld(w, woff + j), hi, lo))


@always_inline
def ws_clip(z: Float32, u: Float32, qj: Float32, wf: Float32) -> Tuple[Float32, Float32]:
    """Their `l1penalty` for one weight v_j = z with wscale wf (> 0, hi of
    the pair): (the new v_j, the new q_j).
      z > 0: v = fmax(0, fs(z, fd(fa(u, q), wf)))
      z < 0: v = fmin(0, fa(z, fd(fs(u, q), wf)))
      q' = fa(q, fm(wf, fs(v, z)))
    wf = 1 is `_clip_one` and the old q statement, bit for bit."""
    var nz = z
    if z > 0:
        nz = fmax(Float32(0), fs(z, fd(fa(u, qj), wf)))
    elif z < 0:
        nz = fmin(Float32(0), fa(z, fd(fs(u, qj), wf)))
    return (nz, fa(qj, fm(wf, fs(nz, z))))


def _l1_clip(w: FP, woff: Int, q: FP, u: Float32, d: Int, wf: Float32 = Float32(1)):
    """The cumulative L1 penalty over every weight (their `l1penalty`); each
    weight and its q entry are updated on their own, so lanes are
    independent and the vector form is the scalar loop bit for bit. wf (the
    wscale's hi) != 1 runs `ws_clip` per weight, which at wf = 1 is the
    statements below exactly."""
    if wf != 1:
        for j in range(d):
            var r = ws_clip(ld(w, woff + j), u, ld(q, j), wf)
            st(w, woff + j, r[0])
            st(q, j, r[1])
        return
    comptime if is_gpu():
        for j in range(d):
            var z = ld(w, woff + j)
            var nz = _clip_one(z, fa(u, ld(q, j)), fs(u, ld(q, j)))
            st(w, woff + j, nz)
            st(q, j, fa(ld(q, j), fs(nz, z)))
    else:
        comptime V = 8
        var uv = ftzv[V](SIMD[DType.float32, V](u))
        var zero = SIMD[DType.float32, V](0)
        var j = 0
        while j + V <= d:
            var z = w.unsafe_load[width=V](woff + j)
            var qv = ftzv[V](q.unsafe_load[width=V](j))
            var zf = ftzv[V](z)
            var pos = ftzv[V](zf - ftzv[V](uv + qv))   # fs(z, fa(u, q))
            var neg = ftzv[V](zf + ftzv[V](uv - qv))   # fa(z, fs(u, q))
            var pmax = zero.ge(pos).select(zero, pos)  # fmax(0, pos)
            var nmin = zero.le(neg).select(zero, neg)  # fmin(0, neg)
            var nz = z.gt(zero).select(pmax, z.lt(zero).select(nmin, z))
            w.unsafe_store[width=V](woff + j, nz)
            q.unsafe_store[width=V](j, ftzv[V](qv + ftzv[V](ftzv[V](nz) - zf)))
            j += V
        while j < d:
            var z = ld(w, woff + j)
            var nz = _clip_one(z, fa(u, ld(q, j)), fs(u, ld(q, j)))
            st(w, woff + j, nz)
            st(q, j, fa(ld(q, j), fs(nz, z)))
            j += 1


def sgd_team_rows(ip: IP) -> Int:
    """Row buffers of an SGD fit's team scratch (the host binding's; the
    device runs SGD on the grid, x_linear/device.mojo `_sgd_mb_grid` /
    `_sgd_ps_grid`, and never a team)."""
    var k = ldi(ip, 0)
    var problems = k if k > 2 else 1
    return 2 * problems + 1

# ------------------------------------------------ minibatch SGD (lane/neural-pass103)
# MINIBATCH SGD (lane/neural-pass103, 2026-10-01; Andrew: SGD on the device as
# minibatch SGD with a fixed in-batch combine order, cuML MBSGD's form, batch
# 4096). SGDClassifier and SGDRegressor (losses and penalties of x_linear/sgd.mojo).
#
# Per epoch the rows are visited in the per-sample fit's order (the splitmix
# Fisher-Yates of x_linear/ops.mojo `shuffle`, seeded per problem as before),
# MB_BATCH rows a batch. Per batch, at the weights the batch starts from:
#   * every row's prediction p_i = fa(row_dot(x_i, w), b) and loss derivative
#     dl_i = clip(sgd_dloss(y_i, p_i), +-1e12), times its class and sample
#     weights (as the per-sample update);
#   * every gradient sum G_j = sum_i dl_i x_ij (and G_b = sum_i dl_i) in the
#     blocked order: the batch's rows MB_SUB at a time from zero (batch
#     positions ascending), the partials folded ascending with fa;
#   * the step, t the batch count from 1: w_j = w_j - eta_t (G_j / bs + the
#     penalty's gradient: alpha w_j (l2), alpha sign(w_j) (l1), alpha (l1_ratio
#     sign(w_j) + (1 - l1_ratio) w_j) (elasticnet)); b = b - eta_t G_b / bs;
#     eta_t sgd_one's schedule with t counting batches.
# lane/neural-pass132 (2026-10-02; GPU-only rule: Perceptron, PA and the
# one-class SVM ran per sample on the host inside the device binding):
#   * passive-aggressive (pa1 / pa2): row i's own PA step u_i (theirs, at the
#     batch's starting weights) is its dl_i = -u_i and the rate is 1, so the
#     batch moves by the MEAN of its rows' PA steps (no penalty, as theirs);
#   * one-class: the intercept starts at 1 and every batch also takes their
#     offset step, b = b - eta_t G_b / bs - eta_t alpha; the epoch objective
#     adds alpha b (theirs adds alpha times the intercept per row);
#   * Perceptron is the perceptron loss at a constant rate (already covered).
# The epoch objective (only with tol) is the per-batch loss sums in the same
# blocked order, batches ascending, over n, plus alpha times the penalty at the
# epoch's end; the stopping and the adaptive rate are sgd_one's. Every value
# is a fixed chain of IDENTICAL operations: the host and every device give the
# same words (the device runs a batch as three grid launches).

comptime MB_BATCH_DEFAULT = 4096
comptime MB_SUB = 256


@always_inline
def mb_subs(bs: Int, sub: Int = MB_SUB) -> Int:
    return (bs + sub - 1) // sub


# lane/neural-pass135 (2026-10-02; new bits for batch <= MB_SMALL_BATCH, the
# Perceptron / PA / opt-in one-class defaults): the column partials over
# MB_SUB_SMALL-row sub-blocks and each row's linear predictor as MB_DBLK-
# column blocks, each from zero, folded ascending. Every dependent chain is
# about 8x shorter (the peer's MI325X ran these one-block batches
# latency-bound: perceptron istella 10.7 s against the host's 9.6).
# SGDClassifier / SGDRegressor at their batch 4096 keep #103's chains.
comptime MB_SMALL_BATCH = 256
comptime MB_SUB_SMALL = 32
comptime MB_DBLK = 32


@always_inline
def mb_sub_size(batch: Int) -> Int:
    return MB_SUB_SMALL if batch <= MB_SMALL_BATCH else MB_SUB


@always_inline
def mb_dblk(batch: Int) -> Int:
    return MB_DBLK if batch <= MB_SMALL_BATCH else 0


@always_inline
def mb_optimal_init(loss: Int, alpha: Float32, eps: Float32) -> Float32:
    """sgd_one's optimal-rate offset."""
    var typw = fsqrt(fd(Float32(1), fsqrt(alpha)))
    var g0 = sgd_dloss(loss, Float32(1), -typw, eps)
    var initial_eta0 = fd(typw, fmax(Float32(1), g0))
    return fd(Float32(1), fm(initial_eta0, alpha))


@always_inline
def mb_eta(lr: Int, eta: Float32, eta0: Float32, alpha: Float32, power_t: Float32, opt_init: Float32, t: Int) -> Float32:
    """The rate of batch t (from 1): sgd_one's schedule with t counting batches;
    `eta` is the constant / adaptive rate; 1 for the PA rates (the step is in
    each row's dl, `mb_row`)."""
    if lr == LR_PA1 or lr == LR_PA2:
        return Float32(1)
    if lr == LR_OPTIMAL:
        return fd(Float32(1), fm(alpha, fs(fa(opt_init, i2f(t)), Float32(1))))
    if lr == LR_INVSCALING:
        return fd(eta0, identical_pow(i2f(t), power_t))
    return eta


@always_inline
def mb_row(x: FP, ys: FP, i: Int, d: Int, w: FP, woff: Int, b: Float32, loss: Int, eps: Float32,
           swp: FP, has_sw: Bool, wpos: Float32, wneg: Float32, has_cw: Bool,
           lr: Int, eta0: Float32, dblk: Int = 0) -> Tuple[Float32, Float32]:
    """(dl_i weighted, loss_i) of row i at (w, b); with a PA rate dl_i is minus
    the row's PA step (sgd_one's statements, eta0 = C)."""
    return mb_row_dot(x, ys, i, d, mb_dot(x, i, d, w, woff, dblk), b, loss, eps, swp, has_sw, wpos, wneg, has_cw,
                      lr, eta0, swp, False)


@always_inline
def mb_rowsq(x: FP, i: Int, d: Int) -> Float32:
    """Row i's squared norm, j ascending, one fmad a term (the PA rates' |x|^2)."""
    var sq = Float32(0)
    for j in range(d):
        var xj = ld(x, i * d + j)
        sq = fmad(xj, xj, sq)
    return sq


@always_inline
def mb_block_dot(x: FP, i: Int, d: Int, w: FP, woff: Int, blk: Int) -> Float32:
    """Block blk (MB_DBLK columns) of row i's predictor from zero: `mb_dot`'s
    chain for that block, with all MB_DBLK loads issued before it (the
    device's one-task-per-block form, lane/neural-pass132 AMD fix)."""
    var j0 = blk * MB_DBLK
    var m = min(MB_DBLK, d - j0)
    var xv = SIMD[DType.float32, MB_DBLK]()
    var wv = SIMD[DType.float32, MB_DBLK]()
    comptime for u in range(MB_DBLK):
        if u < m:
            xv[u] = ld(x, i * d + j0 + u)
            wv[u] = ld(w, woff + j0 + u)
    var acc = Float32(0)
    comptime for u in range(MB_DBLK):
        if u < m:
            acc = fmad(xv[u], wv[u], acc)
    return acc


@always_inline
def sgd_reg_block(w: FP, woff: Int, d: Int, blk: Int) -> Tuple[Float32, Float32]:
    """Block blk (MB_DBLK weights) of sgd_one's penalty norms from zero
    (lane/neural-pass139): (the fmad chain of w_j^2, the fa chain of |w_j|),
    j ascending, with all the block's loads issued first."""
    var j0 = blk * MB_DBLK
    var m = min(MB_DBLK, d - j0)
    var wv = SIMD[DType.float32, MB_DBLK]()
    comptime for u in range(MB_DBLK):
        if u < m:
            wv[u] = ld(w, woff + j0 + u)
    var n2 = Float32(0)
    var n1 = Float32(0)
    comptime for u in range(MB_DBLK):
        if u < m:
            n2 = fmad(wv[u], wv[u], n2)
            n1 = fa(n1, fabs(wv[u]))
    return (n2, n1)


@always_inline
def sgd_reg_blocked(w: FP, woff: Int, d: Int) -> Tuple[Float32, Float32]:
    """sgd_one's (sum w_j^2, sum |w_j|): the `sgd_reg_block` partials folded
    ascending from zero with fa, as the device folds them."""
    var nb = (d + MB_DBLK - 1) // MB_DBLK
    var n2 = Float32(0)
    var n1 = Float32(0)
    for b in range(nb):
        var pr = sgd_reg_block(w, woff, d, b)
        n2 = fa(n2, pr[0])
        n1 = fa(n1, pr[1])
    return (n2, n1)


@always_inline
def mb_row_dot(x: FP, ys: FP, i: Int, d: Int, dot: Float32, b: Float32, loss: Int, eps: Float32,
               swp: FP, has_sw: Bool, wpos: Float32, wneg: Float32, has_cw: Bool,
               lr: Int, eta0: Float32, sqp: FP, has_sq: Bool) -> Tuple[Float32, Float32]:
    """`mb_row` from the row's predictor dot (w . x_i, before the intercept);
    has_sq: the PA rates' |x_i|^2 read from sqp[i] (`mb_rowsq`, the same
    chain computed once a fit)."""
    var y = ld(ys, i)
    var p = fa(dot, b)
    var dl: Float32
    if lr == LR_PA1 or lr == LR_PA2:
        var cur = sgd_loss(loss, y, p, eps)
        var sq = ld(sqp, i) if has_sq else mb_rowsq(x, i, d)
        var update = Float32(0)
        if lr == LR_PA1:
            if sq != 0:
                update = fmin(eta0, fd(cur, sq))
        else:
            update = fd(cur, fa(sq, fd(Float32(0.5), eta0)))
        if loss == L_HINGE:
            update = fm(update, y)
        elif fs(y, p) < 0:
            update = -update
        dl = -update
    else:
        dl = sgd_dloss(loss, y, p, eps)
        if dl < Float32(-1e12):
            dl = Float32(-1e12)
        elif dl > Float32(1e12):
            dl = Float32(1e12)
    if has_cw or has_sw:
        var cw = Float32(1)
        if has_cw:
            cw = wpos if y > 0 else wneg
        var swi = ld(swp, i) if has_sw else Float32(1)
        dl = fm(dl, fm(cw, swi))
    return (dl, sgd_loss(loss, y, p, eps))


comptime MB_PF = 16


@always_inline
def mb_dot(x: FP, i: Int, d: Int, w: FP, woff: Int, blk: Int = 0) -> Float32:
    """`row_dot` (j ascending, one fmad a term) with MB_PF terms' loads in
    flight on the device (lane/neural-pass134); the host's is row_dot.
    blk > 0 (lane/neural-pass135): blk-column blocks, each from zero, folded
    ascending; up to 8 blocks advance together (independent chains), each
    block's terms in column order: host and device the same words."""
    if blk > 0:
        var base = i * d
        var nb = (d + blk - 1) // blk
        var total = Float32(0)
        var g0 = 0
        while g0 < nb:
            var accs = SIMD[DType.float32, 8](0)
            for k in range(blk):
                comptime for b in range(8):
                    var j = (g0 + b) * blk + k
                    if g0 + b < nb and j < d:
                        accs[b] = fmad(ld(x, base + j), ld(w, woff + j), accs[b])
            comptime for b in range(8):
                if g0 + b < nb:
                    total = fa(total, accs[b])
            g0 += 8
        return total
    comptime if is_gpu():
        var acc = Float32(0)
        var j = 0
        var base = i * d
        while j + MB_PF <= d:
            var xv = SIMD[DType.float32, MB_PF]()
            var wv = SIMD[DType.float32, MB_PF]()
            comptime for u in range(MB_PF):
                xv[u] = ld(x, base + j + u)
                wv[u] = ld(w, woff + j + u)
            comptime for u in range(MB_PF):
                acc = fmad(xv[u], wv[u], acc)
            j += MB_PF
        while j < d:
            acc = fmad(ld(x, base + j), ld(w, woff + j), acc)
            j += 1
        return acc
    return row_dot(x, i, d, w, woff)


@always_inline
def mb_part(x: FP, d: Int, idx: IP, start: Int, dlv: FP, lv: FP, j: Int, s: Int, bs: Int,
            sub: Int = MB_SUB) -> Float32:
    """Sub-block s (`sub` rows) of the batch at position `start` (bs rows),
    from zero: j < d the column j's dl x chain, j == d the intercept's dl
    fold, j == d + 1 the loss fold. dlv / lv are indexed by batch position."""
    var lo = s * sub
    var hi = min(bs, lo + sub)
    var acc = Float32(0)
    if j < d:
        var r = lo
        comptime if is_gpu():
            # lane/neural-pass134: MB_PF rows' loads in flight before their
            # fmads (the same fmads in the same order; the chain no longer
            # waits on an idx load and then an x load each step)
            while r + MB_PF <= hi:
                var xv = SIMD[DType.float32, MB_PF]()
                var dv = SIMD[DType.float32, MB_PF]()
                comptime for u in range(MB_PF):
                    xv[u] = ld(x, Int(ldi(idx, start + r + u)) * d + j)
                    dv[u] = ld(dlv, r + u)
                comptime for u in range(MB_PF):
                    acc = fmad(dv[u], xv[u], acc)
                r += MB_PF
        while r < hi:
            var i = Int(ldi(idx, start + r))
            acc = fmad(ld(dlv, r), ld(x, i * d + j), acc)
            r += 1
    elif j == d:
        for r in range(lo, hi):
            acc = fa(acc, ld(dlv, r))
    else:
        for r in range(lo, hi):
            acc = fa(acc, ld(lv, r))
    return acc


@always_inline
def mb_step(wj: Float32, g: Float32, bs: Int, eta: Float32, alpha: Float32, l1r: Float32, penalty: Int,
            bsum: Bool = False) -> Float32:
    """w_j after the batch: g the folded gradient sum. `bsum` (lane/neural-
    pass132, Perceptron and the one-class SVM) is the per-sample fit's step
    over the batch with its rows' gradients taken at the batch's start: the
    SUM of the gradients, the L2 part as sgd_one's per-row decay applied bs
    times (max(0, 1 - eta (1 - l1_ratio) alpha)^bs), the L1 part bs times
    alpha l1_ratio sign(w_j)."""
    if bsum:
        var w = wj
        if penalty == P_L2 or penalty == P_EN:
            var decay = fm(fs(Float32(1), l1r), alpha)
            w = fm(w, identical_pow(fmax(Float32(0), fs(Float32(1), fm(decay, eta))), i2f(bs)))
        var gs = g
        if penalty == P_L1 or penalty == P_EN:
            gs = fa(gs, fm(fm(i2f(bs), fm(alpha, l1r)), fsign(wj)))
        return fs(w, fm(eta, gs))
    var gm = fd(g, i2f(bs))
    if penalty == P_L2:
        gm = fmad(alpha, wj, gm)
    elif penalty == P_L1:
        gm = fa(gm, fm(alpha, fsign(wj)))
    elif penalty == P_EN:
        gm = fa(gm, fm(alpha, fa(fm(l1r, fsign(wj)), fm(fs(Float32(1), l1r), wj))))
    return fs(wj, fm(eta, gm))


@always_inline
def mb_bias_step(b: Float32, gb: Float32, bs: Int, eta: Float32, alpha: Float32, one_class: Bool,
                 bsum: Bool = False) -> Float32:
    """The intercept after the batch: gb the folded dl sum; the one-class
    problem also takes their offset step (bs of them with `bsum`)."""
    if bsum:
        var nb = fs(b, fm(eta, gb))
        if one_class:
            nb = fs(nb, fm(fm(i2f(bs), eta), alpha))
        return nb
    var nb = fs(b, fm(eta, fd(gb, i2f(bs))))
    if one_class:
        nb = fs(nb, fm(eta, alpha))
    return nb


# fix-l1-linear (2026-10-04), ported by hand from lane/neural-pass139
# 69dedf9dc + 6742f58be onto today's minibatch drivers (host `sgd_mb_one`,
# device chunk / fused / three-launch forms in x_linear/device.mojo).
# The one-class minibatch intercept. With w near 0 every row's margin is
# nearly one value, while the batch's intercept step eta_b (k / bs - nu) (k
# flagged rows) is orders above the margins' spread: the explicit step is
# bang-bang, every row flagged then none, and the final intercept lands
# anywhere in that cycle (istella nu 0.1 flagged 0.374 of the training rows
# at batch 256, sklearn 0.055). Their per-sample fit moves the intercept
# after EVERY row, so each row's flag sees the steps of the rows before it.
# The minibatch takes the same feedback in one parallel step: the IMPLICIT
# step, delta = eta (k / bs - nu) with k the rows flagged at the moved
# intercept, m_r + delta <= 0. k - C(k) (C(k) the rows flagged at delta_k)
# is strictly increasing in k, so the least k with k >= C(k) is unique and a
# bisection over k in [0, bs] finds it with integer counts (exact in any
# order, so the device's split counts equal the host's); each count is a
# parallel pass over the batch. Its fixed point: E[delta] = 0 gives
# E[k] / bs = nu, sklearn's stationary point, with no overshoot past the
# batch's own nu-quantile. The rows' dl (the weights' step) are then the
# flags at the moved intercept, exactly k of them: when rows tie (every
# margin is 0 at w = 0) C jumps past k at the solution, so the jump rows
# fill the count in batch position order (`oc_solve`). The intercept is a
# float-float (hi, lo) (`ff_add`), the result `oc_offset`.
# Mode `ocm`: 0 the old statements (not one-class, or the arm off), 1 the
# float-float explicit step (sample weights, or no intercept), 2 the
# implicit step. New bits for the one-class minibatch on every column
# (host `sgd_mb_one` and every device driver take the same `ocm`).
# IDENTICAL only (FAST keeps its form).
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella, EXP:2438 DELETED; non-owner sites) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 9ff89ae635.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-21-linear.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_SGD_OC_MB_IMPLICIT_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 561bfcf338.
# Restore: git apply experiments/removed/MOJOLEARN_SGD_OC_MB_IMPLICIT_OFF.patch; record in docs/TOMBSTONES.md.
comptime SGD_OC_MB_IMPLICIT = (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
)

# fix-l1-linear (lane/neural-pass139's default): SGDOneClassSVM's default
# batch_size is None, sent as -1 ("auto"); in IDENTICAL with the implicit
# step on it resolves to the minibatch at MB_BATCH_DEFAULT (4096, the mean
# step, like SGDClassifier / SGDRegressor), which runs on the device grid
# in parallel instead of the per-sample chain (one sample after the next).
# Elsewhere (FAST) auto is the per-sample fit, the old
# default. An explicit batch_size is always kept.
# TOMBSTONE: MOJOLEARN_SGD_OC_IDN_MB_DEFAULT_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 51028ea5eb.
# Restore: git apply experiments/removed/MOJOLEARN_SGD_OC_IDN_MB_DEFAULT_OFF.patch; record in docs/TOMBSTONES.md.
comptime SGD_OC_IDN_MB_DEFAULT = (
    SGD_OC_MB_IMPLICIT
)


# lane sk-kernels (2026-10-15): the default minibatch of SGDClassifier,
# SGDRegressor, Perceptron and the passive-aggressive pair ("auto", sent as
# -cap with cap >= 2: 4096 for the SGD pair, 256 for the others) follows the
# row count. A fixed batch of `cap` rows gives a fit on n < cap rows ONE step
# per epoch, so `max_iter` epochs are at most `max_iter` steps and the
# `n_iter_no_change` test stops it after a handful: scikit-learn's own checks
# (check_class_weight_classifiers, check_regressors_train, ~100-300 rows)
# saw a few steps and poor fits. Cost reasoning: every step is a fixed number
# of grid launches (three per batch, see the minibatch notes above), so the
# step count per epoch is what a small fit pays for, while the rows per step
# set how much of the device one launch fills. The rule keeps at least
# SGD_AUTO_STEPS steps per epoch (batch = n // SGD_AUTO_STEPS, at least 1)
# and never exceeds `cap`: once n >= SGD_AUTO_STEPS * cap the batch is `cap`,
# the old default, word for word; below it the batch shrinks smoothly with n
# (no threshold on any one shape; every n gets the same steps-per-epoch
# floor). 32 steps an epoch: enough updates for the n_iter_no_change window
# (5 epochs = 160 steps) to see the loss settle, while a batch still
# averages >= 1 row and the launch count of a small fit stays below
# scikit-learn's per-sample n steps. New bits for every fit with
# n < SGD_AUTO_STEPS * cap on the host column and every device together.
# TOMBSTONE: MOJOLEARN_SGD_ADAPTIVE_BATCH_OFF (unmeasured old path, EXP:16 PENDING) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 5d8783f621.
# Restore: git apply experiments/removed/MOJOLEARN_SGD_ADAPTIVE_BATCH_OFF.patch; record in docs/TOMBSTONES.md.
# lane sgd-quality (2026-10-17): the step floor is 256 steps an epoch (was 32).
# Quality: the live test of 0.8.50/0.8.51 (Apple M4, raw breast_cancer, 569
# rows, 3-fold cv accuracy) had 'auto' at 32 steps trail per-sample updates
# and scikit-learn (SGDClassifier 0.687 vs 0.807 vs 0.849); a float64 model
# of `sgd_mb_one` (lane notes, plan SGD_QUALITY_2026-10-17 (git history)) puts the
# loss on the step count on unscaled data at every size (synthetic 10k rows,
# features scaled up to 1000x, summed step: hinge accuracy 0.75 at 32 steps, 0.79 at 128,
# 0.86 at 512, 0.87 per-sample, scikit-learn 0.89; SGDRegressor on raw
# diabetes R2 0.16 at 32 steps, 0.39 at 256 and per-sample, scikit-learn
# 0.39). Cost reasoning: while a batch fits one block (batch <= XG_TPB) the
# device runs SGD_CHUNK_DEFAULT (64) steps in one launch (x_linear/device.mojo
# chunk arm), so a step costs a block barrier, not a launch: 256 steps an
# epoch is four launches. From n > 256 * XG_TPB (65,536) rows the batch
# outgrows one block and each step is three grid launches again, so the SGD
# pair (cap 4096) pays up to 8x the 32-step floor's launches between 65,536
# and 1,048,576 rows (speed A/B owed against the _OFF arm). Any n below
# 2 * 256 rows trains on single rows (the
# per-sample fit's steps); the cap binds from n >= 256 * cap (65,536 rows at
# cap 256, 1,048,576 at cap 4096), a smooth rule with no shape threshold.
# New bits for 'auto' fits of every SGD-family estimator except
# SGDOneClassSVM, on the host column and every device together.
# TOMBSTONE: MOJOLEARN_SGD_AUTO_STEPS_256_OFF (unmeasured old path, EXP:17 no A/B recorded) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 735cd099cb.
# Restore: git apply experiments/removed/MOJOLEARN_SGD_AUTO_STEPS_256_OFF.patch; record in docs/TOMBSTONES.md.
comptime SGD_AUTO_STEPS = 256


@always_inline
def sgd_batch(ipb: Int, k: Int, n: Int) -> Int:
    """The minibatch size of a fit from ip[12]: positive is the caller's,
    0 the per-sample fit, -1 "auto" for SGDOneClassSVM (k == 1, see
    SGD_OC_IDN_MB_DEFAULT; the per-sample fit for any other k, as before),
    and -cap (cap >= 2) the row-count default of the other SGD estimators:
    n // SGD_AUTO_STEPS, at least 1, at most cap."""
    if ipb > 0:
        return ipb
    if ipb < -1 and k != 1:
        var cap = -ipb
        return max(1, min(cap, n // SGD_AUTO_STEPS))
    if ipb < 0 and k == 1:
        comptime if SGD_OC_IDN_MB_DEFAULT:
            return MB_BATCH_DEFAULT
    return 0


@always_inline
def mb_oc_mode(one_class: Bool, fit_intercept: Bool, has_sw: Bool) -> Int:
    comptime if not SGD_OC_MB_IMPLICIT:
        return 0
    if not one_class:
        return 0
    if fit_intercept and not has_sw:
        return 2
    return 1


@always_inline
def oc_margin(dot: Float32, ih: Float32, il: Float32) -> Float32:
    """`oc_hinge`'s margin m = (ih - 1) + il + dot."""
    return fa(fa(fs(ih, Float32(1)), il), dot)


@always_inline
def mb_oc_row(dot: Float32, ih: Float32, il: Float32, ocm: Int, swi: Float32, has_sw: Bool) -> Tuple[Float32, Float32]:
    """A one-class row of the batch: ocm 2 (the margin, 0), the implicit step
    then converts it (`oc_hinge_at`); ocm 1 (dl weighted, loss) of `oc_hinge`."""
    if ocm == 2:
        return (oc_margin(dot, ih, il), Float32(0))
    var h = oc_hinge(dot, ih, il)
    var dl = fm(h[1], swi) if has_sw else h[1]
    return (dl, h[0])


@always_inline
def oc_delta(k: Int, bs: Int, eta: Float32, alpha: Float32, bsum: Bool) -> Float32:
    """The intercept step with k rows flagged: mean eta (k / bs - alpha), sum
    eta (k - bs alpha). Nondecreasing in k."""
    if bsum:
        return fm(eta, fs(i2f(k), fm(i2f(bs), alpha)))
    return fm(eta, fs(fd(i2f(k), i2f(bs)), alpha))


@always_inline
def oc_count(mv: FP, lo: Int, hi: Int, step: Int, dlt: Float32) -> Int:
    """Rows r = lo, lo + step, .. < hi flagged at the step dlt: fa(m_r, dlt) <= 0."""
    var c = 0
    var r = lo
    while r < hi:
        if fa(ld(mv, r), dlt) <= 0:
            c += 1
        r += step
    return c


@always_inline
def oc_tie(m0: Float32, dhi: Float32, dlo: Float32) -> Bool:
    """A row flagged at the step dlo = delta_{k-1} but not at dhi = delta_k:
    its margin sits in the jump of C at the solution (`oc_solve`)."""
    return fa(m0, dlo) <= 0 and fa(m0, dhi) > 0


@always_inline
def oc_count_tie(mv: FP, lo: Int, hi: Int, step: Int, dhi: Float32, dlo: Float32, cut: Int) -> Int:
    """Rows r = lo, lo + step, .. < min(hi, cut) in the jump (`oc_tie`)."""
    var c = 0
    var r = lo
    var e = min(hi, cut)
    while r < e:
        if oc_tie(ld(mv, r), dhi, dlo):
            c += 1
        r += step
    return c


@always_inline
def oc_hinge_at(m0: Float32, r: Int, dhi: Float32, dlo: Float32, cut: Int) -> Tuple[Float32, Float32]:
    """(dl, loss) of batch row r of margin m0 after the step dhi: flagged
    when fa(m0, dhi) <= 0 (`oc_count`'s flag), or when it is a jump row
    (`oc_tie`) before position cut (loss 0: its margin is at the jump)."""
    var m = fa(m0, dhi)
    if m <= 0:
        return (Float32(-1), fs(Float32(0), m))
    if r < cut and fa(m0, dlo) <= 0:
        return (Float32(-1), Float32(0))
    return (Float32(0), Float32(0))


def oc_solve(mv: FP, bs: Int, eta: Float32, alpha: Float32, bsum: Bool) -> Tuple[Float32, Float32, Int]:
    """The implicit step (host): k* the least k in [0, bs] with k >= C(k), by
    bisection; dhi = delta_{k*}. C jumps at k* when rows share a margin
    (every row at w = 0): C(k* - 1) >= k* > C(k*) can hold, and flagging
    only the C(k*) rows past the step would flag none of a tied batch, so
    the weights never move. Exactly k* rows are flagged: the C(k*) and the
    first (batch position, a shuffled order) k* - C(k*) of the jump rows
    (`oc_tie` with dlo = delta_{k* - 1}), the cut found by a second
    bisection over positions. Returns (dhi, dlo, cut); the device runs the
    same probes with the counts split over a block (x_linear/device.mojo
    `sgd_mb_oc_team`)."""
    var lo = 0
    var hi = bs
    while lo < hi:
        var mid = (lo + hi) // 2
        var c = oc_count(mv, 0, bs, 1, oc_delta(mid, bs, eta, alpha, bsum))
        if mid >= c:
            hi = mid
        else:
            lo = mid + 1
    var dhi = oc_delta(lo, bs, eta, alpha, bsum)
    if lo == 0:
        return (dhi, dhi, 0)
    var dlo = oc_delta(lo - 1, bs, eta, alpha, bsum)
    var need = lo - oc_count(mv, 0, bs, 1, dhi)
    var a = 0
    var b = bs
    while a < b:
        var mid = (a + b) // 2
        if oc_count_tie(mv, 0, bs, 1, dhi, dlo, mid) >= need:
            b = mid
        else:
            a = mid + 1
    return (dhi, dlo, a)


@always_inline
def mb_oc_bias_step(ih: Float32, il: Float32, gb: Float32, bs: Int, eta: Float32, alpha: Float32, bsum: Bool,
                    ocm: Int, dlt: Float32) -> Tuple[Float32, Float32]:
    """The one-class intercept (float-float, `ff_add`) after the batch: ocm 2
    the implicit step dlt; ocm 1 `mb_bias_step`'s explicit step as one word."""
    if ocm == 2:
        return ff_add(ih, il, dlt)
    var a: Float32
    if bsum:
        a = fs(fm(fs(Float32(0), eta), gb), fm(fm(i2f(bs), eta), alpha))
    else:
        a = fs(fm(fs(Float32(0), eta), fd(gb, i2f(bs))), fm(eta, alpha))
    return ff_add(ih, il, a)


@always_inline
def mb_penalty_t(v: Team, w: FP, woff: Int, d: Int, alpha: Float32, l1r: Float32, penalty: Int,
                 parts: FP) -> Float32:
    """alpha times the penalty (sgd_one's reg) at w; ||w||^2 and ||w||_1 in
    the vfold order (lane cgr4-device-optim; they were ascending chains), so
    the device's epoch-end block (x_linear/sgd_end.mojo) folds the same
    words. Every thread returns it."""
    if penalty == P_NONE:
        return Float32(0)
    var n2 = vdot(v, w, woff, w, woff, d, parts)
    var n1 = vabssum(v, w, woff, d, parts)
    var l1 = Float32(0) if penalty == P_L2 else (Float32(1) if penalty == P_L1 else l1r)
    return fm(alpha, fa(fm(fm(fs(Float32(1), l1), Float32(0.5)), n2), fm(l1, n1)))


def mb_penalty(w: FP, woff: Int, d: Int, alpha: Float32, l1r: Float32, penalty: Int) -> Float32:
    """`mb_penalty_t` on one thread."""
    return mb_penalty_t(team_at(0, 1, w, 0, 0, 0), w, woff, d, alpha, l1r, penalty, w)


def sgd_mb_one[HIST: Bool = False, AVG: Bool = False, ES: Bool = False](
    x: FP, ys: FP, n: Int, d: Int, loss: Int, penalty: Int, alpha: Float32, l1r: Float32,
    lr: Int, eta0: Float32, power_t: Float32, eps: Float32, fit_intercept: Bool, max_iter: Int, tol: Float32,
    nic: Int, do_shuffle: Bool, seed: UInt64, w: FP, woff: Int, b: FP, boff: Int, idx: IP,
    swp: FP, has_sw: Bool, wpos: Float32, wneg: Float32, has_cw: Bool, batch: Int, scratch: FP,
    begin: SgdStart, ext: SgdExt, one_class: Bool = False, bsum: Bool = False, hist: Int = 0,
) -> Int:
    """One problem on the host (the CPU binding's form of the device's batches).
    scratch: dl batch | loss batch | partials (d + 2) * subs. `begin`: the
    warm or cold start (THE WARM START above; not named `start`, the batch
    loop's row cursor below). `HIST` / `hist`: as `sgd_one` (lane w530-t11).
    `AVG` / `ES` / `ext` (lane w698): as `sgd_one`; a batch step's iterate is
    averaged with the weight of the samples it covers (`sgd_avg_span` over
    the sample counter ext.avg_u), the device's three-launch driver's words.
    Returns epochs, -1 on a non-finite weight."""
    # lane sgd-quality (2026-10-17): the penalty's l1_ratio as the device
    # drivers take it (x_linear/device.mojo `_sgd_mb_grid`: 0 for 'l2', 1 for
    # 'l1'). The summed step (`mb_step` bsum) reads it for 'l2' and 'l1' too,
    # where the host used the raw l1_ratio (default 0.15): its decay was
    # (1 - 0.15) alpha against the device's alpha, so a summed fit with
    # penalty 'l2' or 'l1' (Perceptron(penalty=...), SGDClassifier's 'auto')
    # differed between the host column and the devices. New host bits for
    # those fits only (the mean step reads l1_ratio for 'elasticnet' only).
    var l1e = Float32(0) if penalty == P_L2 else (Float32(1) if penalty == P_L1 else l1r)
    var dlv = scratch
    var lv = scratch.unsafe_offset(batch)
    var parts = lv.unsafe_offset(batch)
    var sub = mb_sub_size(batch)
    var dblk = mb_dblk(batch)
    var nsub = mb_subs(batch, sub)
    sgd_start_weights(w, woff, d, begin)
    var bias = sgd_start_intercept(begin, one_class)
    var epoch_base = begin.epoch_base
    var bl = Float32(0)  # one-class (SGD_OC_MB_IMPLICIT): the intercept's low word
    var ocm = mb_oc_mode(one_class, fit_intercept, has_sw)
    # the rows an epoch visits: every row, or (ES, lane w698) the training rows of the order words
    var rows = n
    comptime if ES:
        rows = ext.n_tr
        sgd_order_fill(idx, ext, False, UInt64(0))
    else:
        for i in range(n):
            sti(idx, i, i)
    var rng = seed
    var eta = eta0
    var opt_init = mb_optimal_init(loss, alpha, eps) if lr == LR_OPTIMAL else Float32(0)
    var t = begin.t0
    var u = ext.avg_u  # AVG: the sample counter (`sgd_avg_span`); unread otherwise
    var best = Float32(-3.0e38) if ES else Float32(3.0e38)
    var no_improve = 0
    var need_obj = tol > Float32(-3.0e38)
    # the training objective's sums: only the loss rule reads them (ES computes none, as scikit-learn's)
    var sum_obj = need_obj and not ES
    var epochs = 0
    for epoch in range(max_iter):
        epochs = epoch + 1
        if do_shuffle:
            comptime if ES:
                sgd_order_fill(idx, ext, True, perm_key(seed, epoch_base + epoch))
            else:
                perm_fill(idx, n, perm_key(seed, epoch_base + epoch))
        var objective = Float32(0)
        var start = 0
        while start < rows:
            var bs = min(batch, rows - start)
            var et = mb_eta(lr, eta, eta0, alpha, power_t, opt_init, t)
            for r in range(bs):
                var ir = Int(ldi(idx, start + r))
                if ocm != 0:
                    var oc = mb_oc_row(mb_dot(x, ir, d, w, woff, dblk), bias, bl, ocm,
                                       ld(swp, ir) if has_sw else Float32(1), has_sw)
                    st(dlv, r, oc[0])
                    st(lv, r, oc[1])
                    continue
                var dl_l = mb_row(x, ys, ir, d, w, woff, bias, loss, eps, swp, has_sw, wpos, wneg, has_cw,
                                  lr, eta0, dblk)
                st(dlv, r, dl_l[0])
                st(lv, r, dl_l[1])
            var dlt = Float32(0)
            if ocm == 2:
                # the implicit intercept step, then each row's (dl, loss) at it
                var so = oc_solve(dlv, bs, et, alpha, bsum)
                dlt = so[0]
                for r in range(bs):
                    var o = oc_hinge_at(ld(dlv, r), r, so[0], so[1], so[2])
                    st(dlv, r, o[0])
                    st(lv, r, o[1])
            var subs = mb_subs(bs, sub)
            for j in range(d + 2):
                for s in range(subs):
                    st(parts, j * nsub + s, mb_part(x, d, idx, start, dlv, lv, j, s, bs, sub))
            for j in range(d):
                var g = Float32(0)
                for s in range(subs):
                    g = fa(g, ld(parts, j * nsub + s))
                st(w, woff + j, mb_step(ld(w, woff + j), g, bs, et, alpha, l1e, penalty, bsum))
            if fit_intercept:
                var gb = Float32(0)
                for s in range(subs):
                    gb = fa(gb, ld(parts, d * nsub + s))
                if ocm != 0:
                    var nb = mb_oc_bias_step(bias, bl, gb, bs, et, alpha, bsum, ocm, dlt)
                    bias = nb[0]
                    bl = nb[1]
                else:
                    bias = mb_bias_step(bias, gb, bs, et, alpha, one_class, bsum)
            if sum_obj:
                var lb = Float32(0)
                for s in range(subs):
                    lb = fa(lb, ld(parts, (d + 1) * nsub + s))
                objective = fa(objective, lb)
            comptime if AVG:
                # the average of the iterates (lane w698): this step's, weighted by its samples past the start
                var span = sgd_avg_span(u, bs, ext.avg_a)
                if span[0] > 0:
                    var mf = i2f(span[0])
                    var wf = i2f(span[1])
                    sgd_avg_weights(FP(unsafe_from_address=ext.avg), w, woff, d, Float32(1), Float32(0), mf, wf)
                    var ab = FP(unsafe_from_address=ext.avg_b)
                    st(ab, 0, sgd_avg_into(ld(ab, 0), fa(bias, bl) if ocm != 0 else bias, mf, wf))
                u += bs
            t += bs if bsum else 1  # bsum: the per-sample schedule counts rows
            start += bs
        var finite = bias == bias and fabs(bias) < Float32(3.0e38)
        for j in range(d):
            var wj = ld(w, woff + j)
            if not (wj == wj and fabs(wj) < Float32(3.0e38)):
                finite = False
        if not finite:
            st(b, boff, Float32(0))
            fill(w, woff, d, Float32(0))
            return -1
        if need_obj:
            comptime if ES:
                # early stopping (lane w698): the held-out score of this epoch's weights, scikit-learn's rule on it
                var score = sgd_val_score_host(x, ys, swp, has_sw, d, w, woff, Float32(1), Float32(0), bias, ext)
                comptime if HIST:
                    sgd_history_keep(hist, epoch, score)  # store_history: the score the test compares
                var pat = sgd_es_patience(score, best, no_improve, tol)
                best = pat[0]
                no_improve = pat[1]
            else:
                var mean_obj = fa(fd(objective, i2f(n)), mb_penalty(w, woff, d, alpha, l1r, penalty))
                if one_class:
                    mean_obj = fa(mean_obj, fm(alpha, bias))
                comptime if HIST:
                    sgd_history_keep(hist, epoch, mean_obj)  # store_history (lane w530-t11)
                if mean_obj > fs(best, tol):
                    no_improve += 1
                else:
                    no_improve = 0
                if mean_obj < best:
                    best = mean_obj
            if no_improve >= nic:
                if lr == LR_ADAPTIVE and eta > Float32(1e-6):
                    eta = fd(eta, Float32(5))
                    no_improve = 0
                else:
                    break
    # one-class: the slot holds offset_ = 1 - intercept (`oc_offset`; bl is 0 with ocm 0)
    st(b, boff, (oc_offset(bias, bl) if ocm != 0 else fs(Float32(1), bias)) if one_class else bias)
    comptime if AVG:
        st(FP(unsafe_from_address=ext.avg_s), 0, i2f(1 if u > ext.avg_a else 0))
        if one_class:
            # the average's intercept word in the slot's convention: offset_ = 1 - the averaged intercept
            var ab = FP(unsafe_from_address=ext.avg_b)
            st(ab, 0, fs(Float32(1), ld(ab, 0)))
    return epochs
