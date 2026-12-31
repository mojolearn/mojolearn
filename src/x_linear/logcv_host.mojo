# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LogisticRegressionCV's fit on the host column (the CPU-only install and the host binding,
bindings/_mojolearn_x_linear_host.mojo, through x_linear/dispatch_host.mojo
`fit_dispatch`).

lane debt-host-call (2026-10-21): these functions moved here verbatim out of
x_linear/logcv.mojo, which the device binding imports, because their row passes
run on the host thread pool (`par_rows`, x_linear/ops.mojo) and no
GPU-reachable module calls host threads (the x_linear/isotonic_host.mojo
precedent). The device binding runs this fit on its grid driver
(x_linear/device.mojo `fit_device`, `logcv_fit_grid` in x_linear/logcv_grid.mojo); the statements here are unchanged,
so the host column's bits are unchanged.
"""
from x_linear.tops import FOLD_BLOCK
from x_linear.ops_host import par_rows
from x_decomp.ops import copy, i2f, sti
from x_decomp.ops import FP, IP, axpy_acc, fa, fexp, fill, flog, fm, fmax, fs, ld, ldi, row_dots, st
from x_linear.lbfgs import Objective, lbfgs
from x_linear.team import Team, team_at
from x_linear.cv_roles import cv_train
from checks.numerics import ftz, identical_sigmoid, identical_softplus
from std.sys.info import is_gpu
from core.d64_words import D64, D64_ZERO, dadd, dlt
from x_linear.ridgecv import kf_leaves_fold
from x_metrics.tail import ld64, st64
from x_metrics.wsum import wsum_blocks
from x_linear.logcv_newton_host import LcvNewtonHost
from x_linear.logcv import (
    LCV_INTERCEPT_PENALIZED,
    LCV_IP_SEED,
    LCV_IP_SOLVER,
    lcv_solver_word,
    LCV_ROLES_AFTER,
    LcvRows,
    LcvScore,
    _logistic_objective_team,
    lcv_hit_row,
    lcv_scaling_at,
    lcv_score_leaf,
    lcv_score_word,
    logcv_finish,
    logcv_finish_l1_t,
    logcv_rows,
)


def _logistic_objective_host[L1: Bool = False](x: FP, y: FP, n: Int, d: Int, ip: IP, fp: FP, th: FP, toff: Int, g: FP, goff: Int, sc: FP) -> Float32:
    """L1: with the elastic-net ratio fp[1] (`logcv_finish_l1_t`, the l1
    weights into fp[2] and fp[3]). fp[4]: the scaling (`lcv_scaling_at`).
    Map, then fold (x_linear/ops.mojo, lane linear-cpu): each training
    row's loss term and gradient coefficients go to the scratch `sc`
    (L: n | R: n * K'), then one pass folds them in ascending row order,
    the order the one-pass loop used."""
    var kp = ldi(ip, 0)
    var fi = ldi(ip, 1) != 0
    var fold = ldi(ip, 2)
    var c = ld(fp, 0)
    var sw = ldi(ip, 3) != 0
    var stride = d + 1
    var p = kp * stride
    var sl = sc
    var sr = sl.unsafe_offset(n)

    def rows_map(lo: Int, hi: Int) {imm x, imm y, imm n, imm d, imm th, imm toff, imm kp, imm fi,
                                     imm fold, imm sw, imm stride, imm sl, imm sr}:
        # the linear predictors first (eight rows at a time on the host)
        if kp == 1:
            row_dots(x, lo, hi, d, th, toff, sl)
        else:
            for k in range(kp):
                row_dots(x, lo, hi, d, th, toff + k * stride, sl)
                for i in range(lo, hi):
                    st(sr, i * kp + k, fa(ld(sl, i), ld(th, toff + k * stride + d) if fi else Float32(0)))
        for i in range(lo, hi):
            if fold >= 0 and not cv_train(y.unsafe_offset(n), i, fold, LCV_ROLES_AFTER):
                continue
            var wi = ld(y, 2 * n + i) if sw else Float32(1)
            var label = Int(ld(y, i))
            if kp == 1:
                var z = fa(ld(sl, i), ld(th, toff + d) if fi else Float32(0))
                var yi = Float32(1) if label == 1 else Float32(0)
                var li = fs(ftz(identical_softplus(z)), fm(yi, z))
                var r = fs(ftz(identical_sigmoid(z)), yi)
                if sw:
                    li = fm(wi, li)
                    r = fm(wi, r)
                st(sl, i, li)
                st(sr, i, r)
            else:
                var zmax = Float32(-3.0e38)
                for k in range(kp):
                    zmax = fmax(zmax, ld(sr, i * kp + k))
                var se = Float32(0)
                var zy = Float32(0)
                for k in range(kp):
                    var z = ld(sr, i * kp + k)
                    se = fa(se, fexp(fs(z, zmax)))
                    if k == label:
                        zy = z
                var lse = fa(zmax, flog(se))
                st(sl, i, fm(wi, fs(lse, zy)) if sw else fs(lse, zy))
                for k in range(kp):
                    var r = fexp(fs(ld(sr, i * kp + k), lse))
                    if k == label:
                        r = fs(r, Float32(1))
                    if sw:
                        r = fm(wi, r)
                    st(sr, i * kp + k, r)

    par_rows(rows_map, n, work=2 * n * kp * (d + 64))
    fill(g, goff, p, Float32(0))
    var rows = 0
    var wrows = Float32(0)
    var acc = Float32(0)
    # the blocked order (lane/neural-pass97): every accumulator from zero
    # over FOLD_BLOCK training rows, folded into its total at each block's
    # end (the team's partials, folded blocks ascending)
    var pl = List[Float32](length=max(p, 1), fill=Float32(0))
    var pg = FP(unsafe_from_address=Int(pl.unsafe_ptr()))
    var pacc = Float32(0)
    var pw = Float32(0)
    for i in range(n):
        if fold >= 0 and not cv_train(y.unsafe_offset(n), i, fold, LCV_ROLES_AFTER):
            continue
        if rows > 0 and rows % FOLD_BLOCK == 0:
            for o in range(p):
                st(g, goff + o, fa(ld(g, goff + o), ld(pg, o)))
                st(pg, o, Float32(0))
            acc = fa(acc, pacc)
            pacc = Float32(0)
            if sw:
                wrows = fa(wrows, pw)
                pw = Float32(0)
        rows += 1
        if sw:
            pw = fa(pw, ld(y, 2 * n + i))
        pacc = fa(pacc, ld(sl, i))
        for k in range(kp):
            var r = ld(sr, i * kp + k)
            axpy_acc(pg, k * stride, r, x, i * d, d)
            if fi:
                st(pg, k * stride + d, fa(ld(pg, k * stride + d), r))
    if rows > 0:
        for o in range(p):
            st(g, goff + o, fa(ld(g, goff + o), ld(pg, o)))
        acc = fa(acc, pacc)
        if sw:
            wrows = fa(wrows, pw)
    _ = pl^
    comptime if L1:
        return logcv_finish_l1_t(team_at(0, 1, g, 0, 0, 0), g, goff, th, toff, kp, d, sw, c, rows, acc, wrows, g,
                                 ld(fp, 1), fp.unsafe_offset(2), ld(fp, 4))
    else:
        return logcv_finish(g, goff, th, toff, kp, d, sw, c, rows, acc, wrows, ld(fp, 4))


def logistic_objective(t: Team, x: FP, y: FP, n: Int, d: Int, ip: IP, fp: FP, th: FP, toff: Int, g: FP, goff: Int, sc: FP) -> Float32:
    """The device runs the team schedule, the host the map-then-fold
    schedule over `sc` (lane linear-cpu). The same bits either way."""
    comptime if is_gpu():
        return _logistic_objective_team(t, x, y, n, d, ip, fp, th, toff, g, goff)
    else:
        return _logistic_objective_host(x, y, n, d, ip, fp, th, toff, g, goff, sc)


def logistic_objective_l1(t: Team, x: FP, y: FP, n: Int, d: Int, ip: IP, fp: FP, th: FP, toff: Int, g: FP, goff: Int, sc: FP) -> Float32:
    """`logistic_objective` with an elastic-net ratio above 0 (lane w999), the host's: a device fit has its own kernels
    (x_linear/logcv_grid.mojo)."""
    return _logistic_objective_host[True](x, y, n, d, ip, fp, th, toff, g, goff, sc)


def lcv_score_default(t: Team, x: FP, y: FP, n: Int, d: Int, kpp: Int, fi: Bool, fw: FP, th: Int, f: Int,
                      hitr: FP, weighted: Bool) -> D64:
    """The held-out accuracy (float64 bits): each row's two words (`lcv_hit_row`), the leaves of the two sums, each a
    row or leaf pass across the host's cores, and the leaves' fold. `hitr` holds 2 n words."""
    var fwp = fw

    def rows_hit(lo: Int, hi: Int) {imm x, imm y, imm n, imm d, imm kpp, imm fi, imm fwp, imm th, imm hitr, imm f,
                                    imm weighted}:
        for i in range(lo, hi):
            lcv_hit_row(i, x, y, n, d, kpp, fi, fwp, th, f, weighted, hitr)

    par_rows(rows_hit, n, work=2 * n * kpp * (d + 4))
    var leaves = wsum_blocks(n)
    var words = List[Float32](length=4 * leaves, fill=Float32(0))
    var slots = FP(unsafe_from_address=Int(words.unsafe_ptr()))

    def leaf_sums(lo: Int, hi: Int) {imm hitr, imm n, imm weighted, imm slots}:
        for b in range(lo, hi):
            lcv_score_leaf(b, hitr, n, weighted, slots)

    par_rows(leaf_sums, leaves, 16, 64 * n)  # a row: two binary64 sums in integers
    kf_leaves_fold(slots, leaves)
    var score = lcv_score_word(slots)
    _ = len(words)  # read and written through its address above
    return score


def _logcv_minimize[obj: Objective](t: Team, x: FP, y: FP, n: Int, d: Int, iw: IP, cptr: FP, fw: FP, th: Int, p: Int,
                                    max_iter: Int, tol: Float32, work: Int, sc: FP) -> Int:
    """One fit at cptr's [C, ratio]: the plain minimizer for ratio 0, OWL-QN above it."""
    if ld(cptr, 1) > 0:
        return lbfgs[logistic_objective_l1, False, True](t, x, y, n, d, iw, cptr, fw, th, p, max_iter, tol, fw, work, sc,
                                                         d + 1)
    return lbfgs[obj](t, x, y, n, d, iw, cptr, fw, th, p, max_iter, tol, fw, work, sc)


def logcv_fit[obj: Objective = logistic_objective, rows: LcvRows = logcv_rows, score: LcvScore = lcv_score_default](
    t: Team, x: FP, y: FP, n: Int, d: Int, ip: IP, fp: FP, res: FP, fw: FP, iw: IP
) raises:
    """ip: [max_iter, fit_intercept, K', n_Cs, n_folds, sample_weight]; fp: [tol, Cs...(, ratios...)(, s)].
    ip[LCV_IP_SOLVER] (lane w1289), ip[LCV_IP_SEED]: Newton's method, 'sag' or 'saga' in place of L-BFGS for every fit
    (x_linear/logcv_newton_host.mojo).
    fit_intercept 2: an intercept penalized as s times a coefficient (x_linear/logcv.mojo LCV_INTERCEPT_PENALIZED).
    ip[10] = L > 0 (lane w999): L elastic-net ratios follow the Cs, and every fold's block below is L paths of Cs, each
    from zeros. L > 1 leaves the choice to the caller (the final fit is then made by a second request: n_folds 0, the
    chosen C and ratio); the final fit's ratio is the first.
    With sample_weight, y = labels | folds | fit weights (sample x class) |
    score weights (sample): the loss sum and the penalty scale use sum(w)
    of the training rows (their LinearModelLoss), the held-out accuracy is
    weighted by the raw sample weights (their scorer's sample_weight).
    res: coef K'*d | intercept K' | C_ | n_iter | scores F*nC, float64 (two words each).
    fw: theta P | C, ratio, the l1 weight, the intercept's, s: 5 | objective scratch n*(K'+1) (the host's map) | lbfgs work, then owl_work.  iw: [K', fit_intercept, fold, sample_weight, training rows].
    Team rows: K' + 1 (logcv_team_rows)."""
    var max_iter = ldi(ip, 0)
    var fi = ldi(ip, 1)
    var kp = ldi(ip, 2)
    var nc = ldi(ip, 3)
    var nf = ldi(ip, 4)
    var tol = ld(fp, 0)
    var stride = d + 1
    var p = kp * stride
    var th = 0
    var cslot = p
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C13_LOGCV_WEIGHTS (unmeasured opt-in arm; non-owner sites) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at e7b27dab14.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C13_LOGCV_WEIGHTS.expdel2-21-linear.patch; record in docs/TOMBSTONES.md.
    var extra = 5
    var ratios = ldi(ip, 10)
    var paths = max(ratios, 1)
    var per = paths * nc
    var work = p + extra + n * (kp + 1)
    var sc = kp * d + kp + 2
    # ip[7] (lane w520-s1a): keep every fold's and C's theta after the scores (coefs_paths_); the caller pads a shorter
    # request with 0 (x_linear/x_linear_host_impl.mojo)
    var keep_paths = ldi(ip, 7) != 0
    # ip[9] (lane w708): keep every fold's and C's iteration count (n_iter_) after the scores and the kept thetas: F nC
    # words (largest index iters_at + F nC - 1); the caller pads a shorter request with 0
    var keep_iters = ldi(ip, 9) != 0
    var iters_at = sc + nf * per * (2 + (p if keep_paths else 0))
    if t.lead():
        sti(iw, 0, kp)
        sti(iw, 1, fi)
        sti(iw, 3, ldi(ip, 5))
        st(fw, cslot + 4, ld(fp, lcv_scaling_at(nc, ratios)) if fi == LCV_INTERCEPT_PENALIZED else Float32(0))
    var cptr = fw.unsafe_offset(cslot)
    var hitr = t.row(0)
    var newton = Optional[LcvNewtonHost]()
    if ldi(ip, LCV_IP_SOLVER) != 0:  # (a host fit is a team of one)
        newton = Optional[LcvNewtonHost](
            LcvNewtonHost(x, d, lcv_solver_word(ldi(ip, LCV_IP_SOLVER), ldi(ip, LCV_IP_SEED))))
    for f in range(nf):
        var cnt = rows(t, y, n, f, kp)
        if newton:
            newton.value().keep(x, y, n, d, f, ldi(ip, 5) != 0)
        if t.lead():
            sti(iw, 2, f)
            sti(iw, 4, cnt)
        for at in range(per):
            var ci = at % nc
            if t.lead():
                if ci == 0:  # a path of Cs starts from zeros
                    fill(fw, th, p, Float32(0))
                    st(fw, cslot + 1, ld(fp, 1 + nc + at // nc) if ratios > 0 else Float32(0))
                st(fw, cslot, ld(fp, 1 + ci))
            t.sync()
            var used = 0
            if newton:
                used = newton.value().minimize(d, kp, fi != 0, ld(fw, cslot), ld(fw, cslot + 1), fw, max_iter, tol)
            else:
                used = _logcv_minimize[obj](t, x, y, n, d, iw, cptr, fw, th, p, max_iter, tol, work, cptr.unsafe_offset(extra))
            # the held-out accuracy, float64 (weighted by the raw sample weights at y + 3n)
            var sc_v = score(t, x, y, n, d, kp if kp > 1 else 1, fi != 0, fw, th, f, hitr, ldi(ip, 5) != 0)
            if t.lead():
                st64(res, sc + 2 * (f * per + at), sc_v)
                if keep_paths:
                    # coefs_paths_ (lane w520-s1a): this fold's and C's theta (P words, class k at k (d + 1)), kept
                    # after the scores: a store of the words the fit holds, no extra pass
                    copy(res, sc + 2 * nf * per + (f * per + at) * p, fw, th, p)
                if keep_iters:
                    st(res, iters_at + f * per + at, i2f(used if used >= 0 else -used))
            t.sync()
    var best = 0
    if t.lead():
        var bs = D64_ZERO
        for ci in range(nc):
            var acc = D64_ZERO
            for f in range(nf):
                acc = dadd(acc, ld64(res, sc + 2 * (f * per + ci)))
            if ci == 0 or dlt(bs, acc):  # DEVIATION 5005: the first C of equal sums over the folds
                best = ci
                bs = acc
        sti(iw, 2, -1)
        st(fw, cslot, ld(fp, 1 + best))
        st(fw, cslot + 1, ld(fp, 1 + nc) if ratios > 0 else Float32(0))
        fill(fw, th, p, Float32(0))
    best = t.bcast_int(best, 3)
    # ip[8] = 1 (lane w706, refit=False): no final fit (0 iterations, the zero theta; the member averages the kept
    # paths); the caller pads a shorter request with 0
    var last_iter = 0 if ldi(ip, 8) != 0 else max_iter
    var it = 0
    if newton:
        if last_iter > 0:
            newton.value().keep(x, y, n, d, -1, ldi(ip, 5) != 0)
        it = newton.value().minimize(d, kp, fi != 0, ld(fw, cslot), ld(fw, cslot + 1), fw, last_iter, tol)
    else:
        it = _logcv_minimize[obj](t, x, y, n, d, iw, cptr, fw, th, p, last_iter, tol, work, cptr.unsafe_offset(extra))
    if not t.lead():
        return
    for k in range(kp):
        for j in range(d):
            st(res, k * d + j, ld(fw, th + k * stride + j))
        st(res, kp * d + k, ld(fw, th + k * stride + d) if fi != 0 else Float32(0))
    st(res, kp * d + kp, ld(fp, 1 + best))
    st(res, kp * d + kp + 1, i2f(it if it >= 0 else -it))
