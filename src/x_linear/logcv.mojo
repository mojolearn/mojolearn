# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LogisticRegressionCV (lane/algos-linear, 2026-09-27).

Reference: scikit-learn `sklearn/linear_model/_logistic.py`
(`LogisticRegressionCV.fit`, `_log_reg_scoring_path`,
`_logistic_regression_path`) and `sklearn/linear_model/_linear_loss.py`
(`LinearModelLoss`: objective (1/n) sum loss_i + 1/(2 C n) ||W||^2, the
intercepts unpenalized): binary log loss for two classes, the multinomial
(softmax) loss for more; the Cs path runs in the given order with warm
starts on each fold's training rows (their StratifiedKFold ids, built
from the labels by `lcv_fold_table` on whichever column fits, cgr-linear);
accuracy on the held-out rows; the first best mean over folds
wins. Their solver is L-BFGS and so is this one (x_linear/lbfgs.mojo);
with an elastic-net ratio above 0 (l1_ratios), which their L-BFGS refuses,
it is OWL-QN (that file's `owl_*`), a path of Cs per fold and ratio.
Named difference: the refit on all rows starts from zero (theirs from the
mean of the folds' coefficients at the best C; the objective is convex, so
both reach the same minimizer). float32 throughout.

Per-call objective parameters: ip block [K', fit_intercept, fold (-1 all)],
fp block [C]; y = labels (0..K-1 as float32) | fold ids | weights (optional).
The caller passes zeros for the fold ids; the host binding fills them
(`logcv_fold_ids`) and the device binding builds them on the grid
(x_linear/logcv_grid.mojo) from the same table.
"""
from x_decomp.ops import (
    FP, IP, fa, fs, fm, fd, fmad, fexp, flog, fabs, fmax, ld, st, ldi, sti, i2f, fill, copy, row_dot,
    axpy_acc, row_dots,
)
from std.sys.info import is_gpu
from x_linear.lbfgs import lbfgs, lbfgs_work, Objective
from x_linear.team import Team, team_at
from x_linear.cv_roles import cv_train, cv_test

comptime LCV_ROLES_AFTER = 3
"""n-word blocks between the fold words (y + n) and the per-split roles of
a cv that is not a partition (x_linear/cv_roles.mojo, lane sk-last): the fit
weights and the raw weights (y: labels n | fold words n | fit weights n |
raw weights n | roles F*n; Python sends unit weights when there are none,
so such a fit always has sample_weight set). A held-out row is a split's
test row; a training row its training row; any other row is skipped by
both."""
from x_linear.vfold import vwabs, vwsq
from core.d64_words import D64, D64_ZERO, ddiv, dfrom_int
from x_metrics.common import ldi as ldi_word, sti as sti_word
from x_metrics.tail import ld64, st64
from x_metrics.wsum import WSUM_BLOCK, wsum_leaf_at
from max.gpu import WARP_SIZE
from x_linear.tops import fold_fa, fold_fa_ix, chain_fmad, chain_fmad_ix, fold_parts, fold_blocks, FOLD_BLOCK
from checks.numerics import identical_sigmoid, identical_softplus, ftz
from glm.impl.linear_model.qn import QN_SOLVER_SAG, QN_SOLVER_SAGA, qn_solver_word


# ------------------------------------------------ StratifiedKFold ids (cgr-linear)
# scikit-learn's StratifiedKFold(n_splits=k, shuffle=False)._make_test_folds
# in integers: classes renumbered by first appearance; their sorted labels
# dealt round-robin to the k folds give alloc[f][class]; within a class the
# rows take folds 0, 0, .., 1, 1, .. in row order, alloc[f][class] of each.
# A class's table row holds the fold bounds (k + 1 cumulative counts), so a
# row's fold is the f with bound[f] <= its rank in its class < bound[f + 1].
@always_inline
def _lcv_mod_count(x: Int, f: Int, k: Int) -> Int:
    """#{p in [0, x): p % k == f}."""
    return (x - f + k - 1) // k if x > f else 0


def lcv_fold_table(counts: IP, first: IP, K: Int, k: Int, order: IP, table: IP):
    """table[c * (k + 1) + f]: class c's fold bounds, from the class counts and
    first rows (order: K words of scratch). K x k integer work, one thread."""
    for c in range(K):
        sti(order, c, c)
    # classes by first appearance (insertion sort; firsts are distinct)
    for a in range(1, K):
        var c = ldi(order, a)
        var b = a - 1
        while b >= 0 and ldi(first, ldi(order, b)) > ldi(first, c):
            sti(order, b + 1, ldi(order, b))
            b -= 1
        sti(order, b + 1, c)
    var s0 = 0
    for e in range(K):
        var c = ldi(order, e)
        var s1 = s0 + ldi(counts, c)
        var acc = 0
        for f in range(k):
            sti(table, c * (k + 1) + f, acc)
            acc += _lcv_mod_count(s1, f, k) - _lcv_mod_count(s0, f, k)
        sti(table, c * (k + 1) + k, acc)
        s0 = s1


@always_inline
def lcv_fold_of(table: IP, c: Int, k: Int, rank: Int) -> Int:
    var f = 0
    while f + 1 < k and ldi(table, c * (k + 1) + f + 1) <= rank:
        f += 1
    return f


def lcv_caller_folds(n_ip: Int, ip6: Int) -> Bool:
    """ip[6] = 1 (sent only then, so the int-cv calls keep their 6 words):
    the caller's y already holds the row fold ids of an explicit cv
    (a splitter or (train, test) splits, python `_cv_fold_ids`), and no
    binding builds StratifiedKFold ids over them."""
    return n_ip > 6 and ip6 != 0


def logcv_fold_ids(y: FP, n: Int, ip: IP):
    """The host column's fold ids into y[n, 2n) (ip[2] = K', ip[4] = k)."""
    var K = max(ldi(ip, 2), 2)
    var k = ldi(ip, 4)
    var counts = List[Int32](length=K, fill=Int32(0))
    var first = List[Int32](length=K, fill=Int32(n))
    var order = List[Int32](length=K, fill=Int32(0))
    var table = List[Int32](length=K * (k + 1), fill=Int32(0))
    var cp = IP(unsafe_from_address=Int(counts.unsafe_ptr()))
    var fp_ = IP(unsafe_from_address=Int(first.unsafe_ptr()))
    for i in range(n):
        var c = Int(ld(y, i))
        if ldi(cp, c) == 0:
            sti(fp_, c, i)
        sti(cp, c, ldi(cp, c) + 1)
    var tp = IP(unsafe_from_address=Int(table.unsafe_ptr()))
    lcv_fold_table(cp, fp_, K, k, IP(unsafe_from_address=Int(order.unsafe_ptr())), tp)
    for c in range(K):
        sti(cp, c, 0)
    for i in range(n):
        var c = Int(ld(y, i))
        var r = ldi(cp, c)
        st(y, n + i, i2f(lcv_fold_of(tp, c, k, r)))
        sti(cp, c, r + 1)
    _ = counts^
    _ = first^
    _ = order^
    _ = table^


# ------------------------------------------------ held-out score
# accuracy_score's one body (x_metrics/wsum.mojo: float64 sums of the right rows' weights and of all weights, leaves of
# WSUM_BLOCK rows and their tree fold; lane w999, it was two float32 chains) over every row, a row outside the fold's test
# rows weighing 0. `hits` holds 2 n words: each row's match (int32: 0 right, -1 not), then its weight.
def lcv_hit_row(i: Int, x: FP, y: FP, n: Int, d: Int, kpp: Int, fi: Bool, th: FP, toff: Int, f: Int, weighted: Bool,
                hits: FP):
    """Row i's two words: the raw weights are at y + 3n, 1 a row without them."""
    var right = False
    var weight = Float32(0)
    if cv_test(y.unsafe_offset(n), i, f, LCV_ROLES_AFTER):
        right = _predict_code(x, i, d, kpp, fi, th, toff) == Int(ld(y, i))
        weight = ld(y, 3 * n + i) if weighted else Float32(1)
    sti_word(hits, i, 0 if right else -1)
    st(hits, n + i, weight)


@always_inline
def lcv_score_leaf(b: Int, hits: FP, n: Int, weighted: Bool, slots: FP):
    """Leaf b of the two sums (4 words at 4 b of `slots`). Rows that weigh 1 are counted: the sums' own numbers."""
    if weighted:
        wsum_leaf_at(b, hits, 0, hits, n, slots, 0, n, 1)
        return
    var lo = b * WSUM_BLOCK
    var right = 0
    var tested = 0
    for i in range(lo, min(n, lo + WSUM_BLOCK)):
        if ld(hits, n + i) != 0:
            tested += 1
            if ldi_word(hits, i) == 0:
                right += 1
    st64(slots, 4 * b, dfrom_int(right))
    st64(slots, 4 * b + 2, dfrom_int(tested))


@always_inline
def lcv_score_word(slots: FP) -> D64:
    """The accuracy of the folded leaves (float64 bits); 0 when the test rows weigh nothing."""
    var total = ld64(slots, 2)
    return D64_ZERO if total == D64_ZERO else ddiv(ld64(slots, 0), total)


def logcv_rows(t: Team, y: FP, n: Int, fold: Int, kp: Int) -> Int:
    """The lead writes the training rows of `fold` (every row with another
    fold id), ascending, into team row buffer K' + 1 as int32; returns their
    count to every thread. Rows of fold < 0: every row, no list."""
    if fold < 0:
        return n
    var ix = t.row(kp + 1).unsafe_bitcast[Int32]()
    var cnt = 0
    if t.lead():
        for i in range(n):
            if cv_train(y.unsafe_offset(n), i, fold, LCV_ROLES_AFTER):
                ix.unsafe_store(cnt, Int32(i))
                cnt += 1
    return t.bcast_int(cnt, 5)


def _logcv_part(o: Int, x: FP, y: FP, n: Int, d: Int, kp: Int, fi: Bool, sw: Bool, fold: Int, ix: IP, cnt: Int,
                bk: Int, t: Team) -> Float32:
    return logcv_part_rows(o, x, y, n, d, kp, fi, sw, fold, ix, cnt, bk, t.row(0))


@always_inline
def logcv_part_rows(o: Int, x: FP, y: FP, n: Int, d: Int, kp: Int, fi: Bool, sw: Bool, fold: Int, ix: IP, cnt: Int,
                    bk: Int, rows: FP) -> Float32:
    """Task o of block bk (training positions [bk*B, ...)) from zero: o < p the
    gradient cell (class k, column j; j == d the intercept), o == p the loss,
    o == p + 1 the weight sum (lane/neural-pass97 blocked order)."""
    var stride = d + 1
    var p = kp * stride
    var lo = bk * FOLD_BLOCK
    var cb = min(FOLD_BLOCK, cnt - lo)
    if o < p:
        var k = o // stride
        var j = o - k * stride
        var rk = rows.unsafe_offset(k * n)
        if j < d:
            if fold >= 0:
                return chain_fmad_ix(rk, x, j, d, ix.unsafe_offset(lo), cb)
            return chain_fmad(rk, lo, 1, x, lo * d + j, d, cb)
        if not fi:
            return Float32(0)
        if fold >= 0:
            return fold_fa_ix(rk, ix.unsafe_offset(lo), cb)
        return fold_fa(rk, lo, 1, cb)
    if o == p:
        var lt = rows.unsafe_offset(kp * n)
        if fold >= 0:
            return fold_fa_ix(lt, ix.unsafe_offset(lo), cb)
        return fold_fa(lt, lo, 1, cb)
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C13_LOGCV_WEIGHTS (unmeasured opt-in arm; non-owner sites) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at e7b27dab14.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C13_LOGCV_WEIGHTS.expdel2-21-linear.patch; record in docs/TOMBSTONES.md.
    if not sw:
        return Float32(0)
    if fold >= 0:
        return fold_fa_ix(y, ix.unsafe_offset(lo), cb, 2 * n)
    return fold_fa(y, 2 * n + lo, 1, cb)


@always_inline
def logcv_map_row(i: Int, x: FP, y: FP, n: Int, d: Int, kp: Int, fi: Bool, sw: Bool, th: FP, toff: Int, rows: FP):
    """Training row i's residuals (rows[k * n + i]) and loss term
    (rows[kp * n + i]): the team map's statements (lane/neural-pass127: the
    grid objective runs the same function)."""
    var stride = d + 1
    var wi = Float32(1)
    if sw:
        wi = ld(y, 2 * n + i)
    var label = Int(ld(y, i))
    if kp == 1:
        var z = fa(row_dot(x, i, d, th, toff), ld(th, toff + d) if fi else Float32(0))
        var yi = Float32(1) if label == 1 else Float32(0)
        var li = fs(ftz(identical_softplus(z)), fm(yi, z))
        var r = fs(ftz(identical_sigmoid(z)), yi)
        if sw:
            li = fm(wi, li)
            r = fm(wi, r)
        st(rows, i, r)
        st(rows.unsafe_offset(kp * n), i, li)
    else:
        # the logits are recomputed per pass (no scratch): max, sum, residuals
        var zmax = Float32(-3.0e38)
        for k in range(kp):
            var z = fa(row_dot(x, i, d, th, toff + k * stride), ld(th, toff + k * stride + d) if fi else Float32(0))
            zmax = fmax(zmax, z)
        var se = Float32(0)
        var zy = Float32(0)
        for k in range(kp):
            var z = fa(row_dot(x, i, d, th, toff + k * stride), ld(th, toff + k * stride + d) if fi else Float32(0))
            se = fa(se, fexp(fs(z, zmax)))
            if k == label:
                zy = z
        var lse = fa(zmax, flog(se))
        st(rows.unsafe_offset(kp * n), i, fm(wi, fs(lse, zy)) if sw else fs(lse, zy))
        for k in range(kp):
            var z = fa(row_dot(x, i, d, th, toff + k * stride), ld(th, toff + k * stride + d) if fi else Float32(0))
            var r = fexp(fs(z, lse))
            if k == label:
                r = fs(r, Float32(1))
            if sw:
                r = fm(wi, r)
            st(rows.unsafe_offset(k * n), i, r)


#: the request's fit_intercept word (ip[1]): 0 none, 1 an intercept without a penalty, 2 one penalized as the coefficients
#: are, solver='liblinear''s objective (scikit-learn's _fit_liblinear: a column whose every value is s = intercept_scaling
#: joins X, its weight is penalized as the others, and the intercept b is s times it, so the penalty holds b / s). s is
#: then the request's float word behind the ratios (`lcv_scaling_at`); the fits read it as a number, X gains no column
comptime LCV_INTERCEPT_PENALIZED = 2


@always_inline
def lcv_scaling_at(nc: Int, ratios: Int) -> Int:
    """Where s above stands in the request's float words: read once per fit, and only for a penalized intercept; the fits
    take 0 for an intercept without a penalty, or none (`scaling` below)."""
    return 1 + nc + ratios


def logcv_finish_t(v: Team, g: FP, goff: Int, th: FP, toff: Int, kp: Int, d: Int, sw: Bool, c: Float32,
                   cnt: Int, acc: Float32, wrows: Float32, parts: FP, scaling: Float32) -> Float32:
    """The objective's last step on the folded sums, on a team (the device
    L-BFGS's finish block) or a team of one: the gradient scaled and
    penalized in place a thread a cell, ||W||^2 in the vfold order (lane
    cgr4-device-optim; it was one ascending chain). Every thread returns
    the loss. `scaling`: the s above, of the two classes' one row (0:
    the intercepts have no penalty)."""
    var stride = d + 1
    var cntf = wrows if sw else i2f(cnt)
    var inv_n = fd(Float32(1), cntf)
    var lam = fd(Float32(1), fm(c, cntf))
    var reg = vwsq(v, th, toff, d, stride, kp, parts)
    var last = Float32(0)  # the intercept's own strength
    if scaling > 0:
        var weight = fd(ld(th, toff + d), scaling)
        reg = fa(reg, fm(weight, weight))
        last = fd(fd(lam, scaling), scaling)
    for o in range(v.tid, kp * stride, v.nt):
        var gv = fm(ld(g, goff + o), inv_n)
        if o % stride < d:
            gv = fmad(lam, ld(th, toff + o), gv)
        elif scaling > 0:
            gv = fmad(last, ld(th, toff + o), gv)
        st(g, goff + o, gv)
    v.sync()
    return fa(fm(acc, inv_n), fm(fm(Float32(0.5), lam), reg))


def logcv_finish(g: FP, goff: Int, th: FP, toff: Int, kp: Int, d: Int, sw: Bool, c: Float32, cnt: Int,
                 acc: Float32, wrows: Float32, scaling: Float32) -> Float32:
    """`logcv_finish_t` on one thread."""
    return logcv_finish_t(team_at(0, 1, g, 0, 0, 0), g, goff, th, toff, kp, d, sw, c, cnt, acc, wrows, g, scaling)


def logcv_finish_l1_t(v: Team, g: FP, goff: Int, th: FP, toff: Int, kp: Int, d: Int, sw: Bool, c: Float32,
                      cnt: Int, acc: Float32, wrows: Float32, parts: FP, ratio: Float32, lam: FP, scaling: Float32) -> Float32:
    """`logcv_finish_t` with an elastic-net ratio above 0 (lane w999; scikit-learn's l1_ratio): the penalty
    (ratio sum |w| + (1 - ratio) sum w^2 / 2) / (C sum of the weights). The gradient is the smooth part's; the l1 term's
    weight goes to lam[0], and the intercept's own (0: none) to lam[1], for the solver's pseudo-gradient
    (x_linear/lbfgs.mojo `owl_gradient`)."""
    var stride = d + 1
    var cntf = wrows if sw else i2f(cnt)
    var inv_n = fd(Float32(1), cntf)
    var strength = fd(Float32(1), fm(c, cntf))
    var lam1 = fm(ratio, strength)
    var lam2 = fm(fs(Float32(1), ratio), strength)
    var reg = vwsq(v, th, toff, d, stride, kp, parts)
    var size = vwabs(v, th, toff, d, stride, kp, parts)
    var last1 = Float32(0)  # the intercept's own strengths
    var last2 = Float32(0)
    if scaling > 0:
        var weight = fd(ld(th, toff + d), scaling)
        reg = fa(reg, fm(weight, weight))
        size = fa(size, fabs(weight))
        last1 = fd(lam1, scaling)
        last2 = fd(fd(lam2, scaling), scaling)
    for o in range(v.tid, kp * stride, v.nt):
        var gv = fm(ld(g, goff + o), inv_n)
        if o % stride < d:
            gv = fmad(lam2, ld(th, toff + o), gv)
        elif scaling > 0:
            gv = fmad(last2, ld(th, toff + o), gv)
        st(g, goff + o, gv)
    if v.lead():
        st(lam, 0, lam1)
        st(lam, 1, last1)
    v.sync()
    return fa(fa(fm(acc, inv_n), fm(fm(Float32(0.5), lam2), reg)), fm(lam1, size))


def _logistic_objective_team(t: Team, x: FP, y: FP, n: Int, d: Int, ip: IP, fp: FP, th: FP, toff: Int, g: FP, goff: Int) -> Float32:
    """Team form: each training row's residuals (row buffers 0..K'-1) and
    loss term (row buffer K') across the team; the lead folds the loss in
    ascending row order; one thread per gradient cell folds its rows
    ascending (x_linear/tops.mojo chains). The one-thread sequence, value
    for value. Held-out rows are skipped, never added as zeros: a fold's
    training rows are the ascending list `logcv_rows` left in row buffer
    K' + 1, its count in ip[4]."""
    var kp = ldi(ip, 0)
    var fi = ldi(ip, 1) != 0
    var fold = ldi(ip, 2)
    var c = ld(fp, 0)
    var sw = ldi(ip, 3) != 0
    var stride = d + 1
    var p = kp * stride
    var lt = t.row(kp)
    var ix = t.row(kp + 1).unsafe_bitcast[Int32]()
    var cnt = ldi(ip, 4) if fold >= 0 else n
    for q in range(t.tid, cnt, t.nt):
        var i = Int(ix.unsafe_load(q)) if fold >= 0 else q
        logcv_map_row(i, x, y, n, d, kp, fi, sw, th, toff, t.row(0))
    t.sync()
    var sl = t.slot_at.unsafe_origin_cast[MutAnyOrigin]()
    var base = ((p + WARP_SIZE - 1) // WARP_SIZE) * WARP_SIZE
    var roles = t.nt >= base + 2 * WARP_SIZE
    var nbk = fold_blocks(cnt)
    var tasks = (p + 2) * nbk
    # the blocked order (lane/neural-pass97): (cell, block) tasks across the
    # team, the gradient cells, the loss (p) and the weight sum (p + 1),
    # each FOLD_BLOCK training rows from zero into team row K' + 2, then
    # each cell's partials folded blocks ascending
    var scr = t.row(kp + 2)
    if tasks <= n:
        for q in range(t.tid, tasks, t.nt):
            var bk = q // (p + 2)
            var o = q - bk * (p + 2)
            st(scr, o * nbk + bk, _logcv_part(o, x, y, n, d, kp, fi, sw, fold, ix, cnt, bk, t))
        t.sync()
        for o in range(t.tid, p, t.nt):
            st(g, goff + o, fold_parts(scr, o * nbk, nbk))
    else:
        for o in range(t.tid, p, t.nt):
            var accb = Float32(0)
            for bk in range(nbk):
                accb = fa(accb, _logcv_part(o, x, y, n, d, kp, fi, sw, fold, ix, cnt, bk, t))
            st(g, goff + o, accb)
    t.sync()
    var out = Float32(0)
    if t.lead():
        var wrows = Float32(0)
        var acc = Float32(0)
        var scr = t.row(kp + 2)
        if tasks <= n:
            acc = fold_parts(scr, p * nbk, nbk)
            if sw:
                wrows = fold_parts(scr, (p + 1) * nbk, nbk)
        else:
            for bk in range(nbk):
                acc = fa(acc, _logcv_part(p, x, y, n, d, kp, fi, sw, fold, ix, cnt, bk, t))
                if sw:
                    wrows = fa(wrows, _logcv_part(p + 1, x, y, n, d, kp, fi, sw, fold, ix, cnt, bk, t))
        out = logcv_finish(g, goff, th, toff, kp, d, sw, c, cnt, acc, wrows, ld(fp, 4))
    return t.bcast(out)


def _predict_code(x: FP, i: Int, d: Int, kp: Int, fi: Bool, th: FP, toff: Int) -> Int:
    var stride = d + 1
    if kp == 1:
        var z = fa(row_dot(x, i, d, th, toff), ld(th, toff + d) if fi else Float32(0))
        return 1 if z > 0 else 0
    var best = 0
    var bz = Float32(0)
    for k in range(kp):
        var z = fa(row_dot(x, i, d, th, toff + k * stride), ld(th, toff + k * stride + d) if fi else Float32(0))
        if k == 0 or z > bz:  # DEVIATION 5005: the first max
            best = k
            bz = z
    return best


#: ip[11] of a fit request (lane w1289): 0 the L-BFGS of this module, else glm/impl/linear_model/qn.mojo's
#: QN_SOLVER_NEWTON_CG, QN_SOLVER_NEWTON_CHOLESKY, QN_SOLVER_SAG or QN_SOLVER_SAGA: each fit is LogisticRegression's
#: solver of that name over every row, a row outside the fold's training rows weighing 0 (x_linear/logcv_newton_host.mojo,
#: logcv_newton.mojo). ip[12]: the seed of the rows 'sag' and 'saga' draw, its low 32 bits as a signed word
comptime LCV_IP_SOLVER = 11
comptime LCV_IP_SEED = 12
comptime LCV_IP_WORDS = 13


def lcv_solver_word(method: Int, seed: Int) -> Int:
    """QNParams.solver of a request's two words. Once a fit."""
    return qn_solver_word(method, seed) if method == QN_SOLVER_SAG or method == QN_SOLVER_SAGA else method


@always_inline
def lcv_newton_weight(y: FP, n: Int, i: Int, fold: Int, sw: Bool) -> Float32:
    """Row i's weight in the Newton fit of `fold` (-1: every row's)."""
    if not cv_train(y.unsafe_offset(n), i, fold, LCV_ROLES_AFTER):
        return Float32(0)
    return ld(y, 2 * n + i) if sw else Float32(1)


#: The fold's training rows step of `logcv_fit` (count to every thread; the
#: list for the objective) and its held-out score step (the lead's value);
#: the grid fit passes device forms (x_linear/logcv_grid.mojo, cgr-linear).
comptime LcvRows = def(Team, FP, Int, Int, Int) thin -> Int
comptime LcvScore = def(Team, FP, FP, Int, Int, Int, Bool, FP, Int, Int, FP, Bool) thin -> D64
def logcv_team_rows(ip: IP) -> Int:
    """Row buffers a LogisticRegressionCV fit needs: K' residuals, the loss
    term, the fold's training row list."""
    return ldi(ip, 2) + 3  # + the blocked partials (lane/neural-pass97 order)
