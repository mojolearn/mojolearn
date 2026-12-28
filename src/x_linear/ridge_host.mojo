# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Ridge's fit on the host column (the CPU-only install and the host binding,
bindings/_mojolearn_x_linear_host.mojo, through x_linear/dispatch_host.mojo
`fit_dispatch`).

lane debt-host-call (2026-10-21): these functions moved here verbatim out of
x_linear/ridge.mojo, which the device binding imports, because their row passes
run on the host thread pool (`par_rows`, x_linear/ops.mojo) and no
GPU-reachable module calls host threads (the x_linear/isotonic_host.mojo
precedent). The device binding runs this fit on its grid driver
(x_linear/device.mojo `fit_device`, `_ridge_device` and x_linear/ridge_grid.mojo); the statements here are unchanged,
so the host column's bits are unchanged.
"""
from x_linear.tops import FOLD_BLOCK, fold_fa_blocked
from x_linear.ops_host import par_rows
from x_decomp.ops import (
    FP,
    IP,
    add_acc,
    axpy_acc,
    axpy_centered,
    centered_gram,
    chol_solve,
    cholesky,
    copy,
    fa,
    fd,
    fill,
    fm,
    fs,
    i2f,
    ld,
    ldi,
    st,
    sti,
)
from x_linear.team import Team, solo
from std.sys.info import is_gpu
from x_linear.ridge import (
    BIG_ERR,
    _chol_trusted,
    _loo_rows,
    ridge_rhs_at,
    ridge_loo_mean,
    ridge_ff_solve,
    ridge_ff_unit,
    ridge_ff_units,
    _ridge_solve_best,
    ridge_err_part,
    RIDGE_IP_STORE,
    ridge_cv_at,
    ridge_cv_cell,
    RIDGE_IP_PER_TARGET,
    ridge_per_target_at,
    ridge_per_target_status,
    ridge_take_target,
    RIDGE_IP_POSITIVE,
    RIDGE_IP_MAX_ITER,
)
from x_linear.ridge_positive import (  # positive=True (lane w708)
    NN_RUN, NN_UNTRUSTED, NN_CUT, nn_words, nn_ff_words, nn_step, nn_take, nn_ff_step, nn_ff_take,
)
from x_linear.ridge import ridge_predict_cell  # `scoring` with cv=None (lane w708a)
from x_linear.ridge_words import RIDGE_LOO_NONE, RIDGE_LOO_KEEP, RIDGE_LOO_PREDICT


@fieldwise_init
struct _Positive(ImplicitlyCopyable, Movable):
    """positive=True's words of one fit: whether it is asked, the gradient tolerance and the most pivoting steps."""
    var on: Bool
    var tol: Float32
    var cap: Int


def _ridge_positive_host(fw: FP, d: Int, t_n: Int, fi: Bool, alpha: Float32, pos: _Positive, res: FP, a_n: Int) -> Bool:
    """The non-negative fit of every target from the statistics in fw (`ridge_fit`'s layout), and the result words:
    `_ridge_solve_best`'s counterpart. The targets are independent and run across the host's cores, each on its own
    `nn_words` scratch. False (status 1) when a target's free block is not trusted in float32."""
    var gg = d
    var ym = d + 2 * d * d + d
    var xty = ym + t_n
    var states = List[Int32](length=t_n, fill=Int32(NN_RUN))
    var states_p = IP(unsafe_from_address=Int(states.unsafe_ptr()))
    var tol = pos.tol
    var cap = pos.cap

    def targets(lo: Int, hi: Int) {imm fw, imm d, imm t_n, imm fi, imm alpha, imm tol, imm cap, imm res, imm gg, imm ym,
                                   imm xty, imm states_p}:
        var words = List[Float32](length=nn_words(d), fill=Float32(0))
        var s = FP(unsafe_from_address=Int(words.unsafe_ptr()))
        var t = solo(s, 0, 0, 0)  # a team of one reads no scratch of its own
        for tt in range(lo, hi):
            fill(s, d * d, nn_words(d) - d * d, Float32(0))
            var state = NN_RUN
            while state == NN_RUN:  # the pivoting steps of one target
                state = nn_step(t, fw.unsafe_offset(gg), fw.unsafe_offset(xty + tt * d), d, alpha, tol, cap, s)
            if state != NN_UNTRUSTED:
                nn_take(s, d, tt, t_n, fi, fw, ld(fw, ym + tt), res)
            sti(states_p, tt, state)
        _ = len(words)  # read and written through its address above

    par_rows(targets, t_n, 1, work=t_n * (4 * d * d * d + 64))
    var trusted = True
    var cut = False
    for tt in range(t_n):  # small-loop(the targets' states)
        trusted = trusted and Int(states[tt]) != NN_UNTRUSTED
        cut = cut or Int(states[tt]) == NN_CUT
    _ = len(states)
    st(res, t_n * d + t_n, alpha)
    st(res, t_n * d + t_n + 1, Float32(1) if cut else Float32(0))
    st(res, t_n * d + t_n + 2 + a_n, Float32(0) if trusted else Float32(1))
    return trusted


def _ridge_ff_positive_host(sh: FP, sl: FP, d: Int, t_n: Int, fi: Bool, alpha: Float32, pos: _Positive, res: FP) -> Bool:
    """`_ridge_positive_host` over the float-float statistics: every target again, across the host's cores. False when
    float-float cannot factor a free block either."""
    var states = List[Int32](length=t_n, fill=Int32(NN_RUN))
    var states_p = IP(unsafe_from_address=Int(states.unsafe_ptr()))
    var tol = pos.tol
    var cap = pos.cap

    def targets(lo: Int, hi: Int) {imm sh, imm sl, imm d, imm t_n, imm fi, imm alpha, imm tol, imm cap, imm res,
                                   imm states_p}:
        var words = List[Float32](length=nn_ff_words(d), fill=Float32(0))
        var s = FP(unsafe_from_address=Int(words.unsafe_ptr()))
        for tt in range(lo, hi):
            fill(s, 0, nn_ff_words(d), Float32(0))
            var state = NN_RUN
            while state == NN_RUN:  # the pivoting steps of one target
                state = nn_ff_step(d, t_n, tt, alpha, tol, cap, sh, sl, s)
            if state != NN_UNTRUSTED:
                nn_ff_take(d, t_n, tt, fi, sh, sl, s, res)
            sti(states_p, tt, state)
        _ = len(words)  # read and written through its address above

    par_rows(targets, t_n, 1, work=16 * t_n * (4 * d * d * d + 64))
    var ok = True
    var cut = False
    for tt in range(t_n):  # small-loop(the targets' states)
        ok = ok and Int(states[tt]) != NN_UNTRUSTED
        cut = cut or Int(states[tt]) == NN_CUT
    _ = len(states)
    st(res, t_n * d + t_n + 1, Float32(1) if cut else Float32(0))
    return ok


def _ridge_ff_host(x: FP, y: FP, n: Int, d: Int, t_n: Int, fi: Bool, sw: Bool, wo: Int, alpha: Float32,
                   res: FP, a_n: Int, pos: _Positive):
    """The float-float refit on the host: the means, then the cells, as
    independent units across the host's cores (each writes its own words);
    the solve on the calling thread, or with `pos.on` (positive=True) the
    non-negative one. Status 2 in res when float-float cannot factor it
    either."""
    var units = ridge_ff_units(n, d, t_n)
    var nm = d + t_n
    var words = d + t_n + d * d + d * t_n
    var hb = List[Float32](length=2 * words + 2 * d + 2 * d * d, fill=Float32(0))
    var sh = FP(unsafe_from_address=Int(hb.unsafe_ptr()))
    var sl = sh.unsafe_offset(words)
    var bh = sl.unsafe_offset(words)
    var bl = bh.unsafe_offset(d)
    var fh = bl.unsafe_offset(d)
    var fl = fh.unsafe_offset(d * d)

    def means(lo: Int, hi: Int) {imm x, imm y, imm n, imm d, imm t_n, imm fi, imm sw, imm wo, imm sh, imm sl}:
        for u in range(lo, hi):
            ridge_ff_unit(u, x, y, n, d, t_n, fi, sw, wo, sh, sl)

    def cells(lo: Int, hi: Int) {imm x, imm y, imm n, imm d, imm t_n, imm fi, imm sw, imm wo, imm sh, imm sl, imm nm}:
        for u in range(lo, hi):
            ridge_ff_unit(nm + u, x, y, n, d, t_n, fi, sw, wo, sh, sl)

    # TOMBSTONE: MOJOLEARN_CLASSICAL_RIDGECV_FF_BLOCKED (unmeasured opt-in arm; non-owner sites) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 5ff76a71a1.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_RIDGECV_FF_BLOCKED.expdel2-21-linear.patch; record in docs/TOMBSTONES.md.
    par_rows(means, nm, 1, work=16 * nm * n)
    par_rows(cells, units - nm, 1, work=16 * (units - nm) * n)
    var ok: Bool
    if pos.on:
        ok = _ridge_ff_positive_host(sh, sl, d, t_n, fi, alpha, pos, res)
    else:
        ok = ridge_ff_solve(d, t_n, fi, alpha, sh, sl, bh, bl, res, fh, fl)
    st(res, t_n * d + t_n + 2 + a_n, Float32(0) if ok else Float32(2))
    _ = hb^


def _ridge_fit_host[PER_TARGET: Bool](x: FP, y: FP, n: Int, d: Int, ip: IP, fp: FP, res: FP, fw: FP, iw: IP):
    """ip: [n_targets T, fit_intercept, n_alphas A, sample_weight]; fp: alphas (A).
    With sample_weight, y = targets n*T | weights n (weighted means, the
    weighted Gram, and their weighted GCV errors w_i e_i^2 / (1 - h_i)^2).
    y: n x T row-major. A == 1: fit; A > 1 (T == 1): leave-one-out choice.
    res: coef T*d | intercept T | alpha | best_score | A mean squared LOO errors.
    PER_TARGET (alpha_per_target, lane w708; chosen once per fit by `ridge_fit`): the leave-one-out runs for one
    alpha too and each target keeps its own alpha's solve (`ridge_take_target`); False compiles none of it.
    fw: see ridge_fit. The host schedule (lane linear-cpu): one row pass per
    block for the means, Gram and X'Y, the leave-one-out rows mapped."""
    var t_n = ldi(ip, 0)
    var fi = ldi(ip, 1) != 0
    var a_n = ldi(ip, 2)
    var xm = 0
    var gg = d
    var mm = gg + d * d
    var rhs = mm + d * d
    var ym = rhs + d
    var xty = ym + t_n
    var zz = xty + d * t_n
    var la = zz + d
    # lane w550-a3a: the leave-one-out terms of T targets (n each, target-major) and the other targets' right-hand
    # solves after them (`ridge_rhs_at`); one target: the words of before (lb = la + n)
    var lb = la + n * t_n
    var rx = lb + n * t_n
    var sw = ldi(ip, 3) != 0
    var wo = n * t_n
    var wsum = Float32(0)
    if sw:
        wsum = fold_fa_blocked(y, wo, 1, n)
    fill(fw, xm, d, Float32(0))
    fill(fw, ym, t_n, Float32(0))
    fill(fw, xty, d * t_n, Float32(0))
    if sw:
        # cgr-linear: the weighted statistics in the blocked order (see
        # `ridge_w_part`), each block's partials from zero, added ascending
        var scr = List[Float32](length=d * d + d * t_n + d + t_n, fill=Float32(0))
        var sp = FP(unsafe_from_address=Int(scr.unsafe_ptr()))
        if fi:
            var lo = 0
            while lo < n:
                var hi = min(lo + FOLD_BLOCK, n)
                fill(sp, 0, d + t_n, Float32(0))
                for i in range(lo, hi):
                    var wi = ld(y, wo + i)
                    axpy_acc(sp, 0, wi, x, i * d, d)
                    axpy_acc(sp, d, wi, y, i * t_n, t_n)
                add_acc(fw, xm, sp, 0, d)
                add_acc(fw, ym, sp, d, t_n)
                lo = hi
            for j in range(d):
                st(fw, xm + j, fd(ld(fw, xm + j), wsum))
            for tt in range(t_n):
                st(fw, ym + tt, fd(ld(fw, ym + tt), wsum))
        fill(fw, gg, d * d, Float32(0))
        var lo2 = 0
        while lo2 < n:
            var hi = min(lo2 + FOLD_BLOCK, n)
            fill(sp, 0, d * d + d * t_n, Float32(0))
            for i in range(lo2, hi):
                var wi = ld(y, wo + i)
                for j in range(d):
                    var a = fm(wi, fs(ld(x, i * d + j), ld(fw, xm + j)))
                    axpy_centered(sp, j * d + j, a, x, i * d + j, fw, xm + j, d - j)
                for tt in range(t_n):
                    var b = fs(ld(y, i * t_n + tt), ld(fw, ym + tt))
                    axpy_centered[True](sp, d * d + tt * d, b, x, i * d, fw, xm, d, wi)
            add_acc(fw, gg, sp, 0, d * d)
            add_acc(fw, xty, sp, d * d, d * t_n)
            lo2 = hi
        for j in range(d):
            for k in range(j + 1, d):
                st(fw, gg + k * d + j, ld(fw, gg + j * d + k))
        _ = scr^
    else:
        # one pass over the rows; every mean, Gram entry and X'y entry is its
        # own accumulator, rows ascending (lane linear-cpu; the device's
        # moments grid folds the same chains)
        if fi:
            for i in range(n):
                add_acc(fw, xm, x, i * d, d)
                add_acc(fw, ym, y, i * t_n, t_n)
            for j in range(d):
                st(fw, xm + j, fd(ld(fw, xm + j), i2f(n)))
            for tt in range(t_n):
                st(fw, ym + tt, fd(ld(fw, ym + tt), i2f(n)))
        centered_gram(x, n, d, fw, xm, fw, gg)
        for i in range(n):
            for tt in range(t_n):
                var b = fs(ld(y, i * t_n + tt), ld(fw, ym + tt))
                axpy_centered(fw, xty + tt * d, b, x, i * d, fw, xm, d)
    var best = 0
    var best_err = Float32(0)
    # ip[RIDGE_IP_STORE] (read once per fit; the entry pads ip): RIDGE_LOO_SCORE and RIDGE_LOO_KEEP run the
    # leave-one-out for one alpha too (scikit-learn's _RidgeGCV scores every alpha it is given); KEEP
    # (store_cv_results) keeps every sample's error as well
    var loo_word = ldi(ip, RIDGE_IP_STORE)
    var predicted = loo_word == RIDGE_LOO_PREDICT  # (lane w708a) the predictions a scorer reads, in the errors' place
    var store = loo_word == RIDGE_LOO_KEEP or predicted
    var cv_at = ridge_cv_at(d, t_n, a_n)
    # the per-target choices' words (PER_TARGET only)
    var pt = ridge_per_target_at(n, d, t_n, a_n, store)
    if a_n > 1 or loo_word != RIDGE_LOO_NONE or PER_TARGET:
        for a in range(a_n):
            var alpha = ld(fp, a)
            copy(fw, mm, fw, gg, d * d)
            for j in range(d):
                st(fw, mm + j * d + j, fa(ld(fw, mm + j * d + j), alpha))
            var okf = cholesky(fw, mm, d)
            if not _chol_trusted(okf, fw, mm, gg, d, alpha):
                # (lane/neural-pass93) no LOO error from an untrusted factor
                st(res, t_n * d + t_n + 2 + a, BIG_ERR)
                if a == 0:
                    best_err = BIG_ERR
                comptime if PER_TARGET:
                    for tt in range(t_n):  # small-loop(the targets nothing took yet)
                        ridge_take_target(tt, a, BIG_ERR, False, fw, 0, xm, ym, d, t_n, fi, res, pt)
                continue
            # every target's right-hand solve from the one factor (lane w550-a3a; one target: rhs, as before)
            for tt in range(t_n):  # driver-loop: over the targets (one factor for all)
                var at = ridge_rhs_at(rhs, rx, d, tt)
                copy(fw, at, fw, xty + tt * d, d)
                chol_solve(fw, mm, d, fw, at)
            # map: each row's leave-one-out residual (its own solve), then
            # the fold of err rows ascending (lane linear-cpu)
            var fwp = fw

            def rows_loo(lo: Int, hi: Int) {imm x, imm y, imm n, imm d, imm fwp, imm ym, imm xm, imm rhs,
                                            imm zz, imm mm, imm sw, imm fi, imm wo, imm wsum, imm la, imm lb,
                                            imm t_n, imm rx}:
                # (audit w550-a3a) the one-target body or the targets' body, chosen once per row block
                comptime if is_gpu():
                    if t_n == 1:
                        _loo_rows[False](x, y, n, d, fwp, ym, xm, rhs, fwp.unsafe_offset(zz), mm, sw, fi, wo, wsum, fwp.unsafe_offset(la),
                                         fwp.unsafe_offset(lb), lo, hi, t_n, rx)
                    else:
                        _loo_rows[True](x, y, n, d, fwp, ym, xm, rhs, fwp.unsafe_offset(zz), mm, sw, fi, wo, wsum, fwp.unsafe_offset(la),
                                        fwp.unsafe_offset(lb), lo, hi, t_n, rx)
                else:
                    var zb = List[Float32](length=max(d, 1), fill=Float32(0))
                    var zp = FP(unsafe_from_address=Int(zb.unsafe_ptr()))
                    if t_n == 1:
                        _loo_rows[False](x, y, n, d, fwp, ym, xm, rhs, zp, mm, sw, fi, wo, wsum, fwp.unsafe_offset(la), fwp.unsafe_offset(lb),
                                         lo, hi, t_n, rx)
                    else:
                        _loo_rows[True](x, y, n, d, fwp, ym, xm, rhs, zp, mm, sw, fi, wo, wsum, fwp.unsafe_offset(la), fwp.unsafe_offset(lb),
                                        lo, hi, t_n, rx)
                    _ = zb^

            par_rows(rows_loo, n, work=4 * n * (d + t_n) * (d + 4))
            if store:
                # cv_results_[:, :, a]: one word per (sample, target), split across the workers (paid only with
                # store_cv_results; the default fit never enters this branch)
                var resp = res

                def rows_cv(lo: Int, hi: Int) {imm fwp, imm la, imm lb, imm n, imm t_n, imm a_n, imm a, imm resp,
                                               imm cv_at, imm predicted, imm y}:
                    if predicted:  # one compare a row block
                        for c in range(lo, hi):
                            ridge_predict_cell(y, fwp.unsafe_offset(lb), n, t_n, a_n, a, c, resp, cv_at)
                        return
                    for c in range(lo, hi):  # the block's (sample, target) cells
                        ridge_cv_cell(fwp.unsafe_offset(la), fwp.unsafe_offset(lb), n, t_n, a_n, a, c, resp, cv_at)

                par_rows(rows_cv, n * t_n, work=16 * n * t_n)
            # each target's error in the blocked order (cgr-linear), then their mean (scikit-learn's mean over the
            # samples and the targets; one target: its error)
            var err = Float32(0)
            for tt in range(t_n):  # small-loop(the targets' errors)
                var e_t = Float32(0)
                var lo3 = 0
                while lo3 < n:
                    e_t = fa(e_t, ridge_err_part(fw.unsafe_offset(la).unsafe_offset(tt * n), fw.unsafe_offset(lb).unsafe_offset(tt * n), lo3, min(FOLD_BLOCK, n - lo3)))
                    lo3 += FOLD_BLOCK
                e_t = fd(e_t, i2f(n))
                comptime if PER_TARGET:
                    ridge_take_target(tt, a, e_t, True, fw, ridge_rhs_at(rhs, rx, d, tt), xm, ym, d, t_n, fi, res, pt)
                err = e_t if tt == 0 else fa(err, e_t)
            err = ridge_loo_mean(err, t_n)
            st(res, t_n * d + t_n + 2 + a, err)
            if a == 0 or err < best_err:  # DEVIATION 5005: the first minimum
                best = a
                best_err = err
    var pos = _Positive(False, Float32(0), 0)
    comptime if PER_TARGET:
        # every target holds its coefficients already; only a grid without one trusted factor is refitted
        if not ridge_per_target_status(res, fp, d, t_n, a_n, pt):
            _ridge_ff_host(x, y, n, d, t_n, fi, sw, wo, ld(fp, 0), res, a_n, pos)
    else:
        if ldi(ip, RIDGE_IP_POSITIVE) != 0:  # positive=True (lane w708), one compare a fit
            pos = _Positive(True, ld(fp, a_n), ldi(ip, RIDGE_IP_MAX_ITER))
            if not _ridge_positive_host(fw, d, t_n, fi, ld(fp, best), pos, res, a_n):
                _ridge_ff_host(x, y, n, d, t_n, fi, sw, wo, ld(fp, best), res, a_n, pos)
        elif not _ridge_solve_best(fp, res, fw, d, t_n, fi, best, best_err, a_n):
            _ridge_ff_host(x, y, n, d, t_n, fi, sw, wo, ld(fp, best), res, a_n, pos)


def ridge_fit(t: Team, x: FP, y: FP, n: Int, d: Int, ip: IP, fp: FP, res: FP, fw: FP, iw: IP):
    """ip: [n_targets T, fit_intercept, n_alphas A, sample_weight]; fp: alphas (A).
    With sample_weight, y = targets n*T | weights n (weighted means, the
    weighted Gram, and their weighted GCV errors w_i e_i^2 / (1 - h_i)^2).
    y: n x T row-major. A == 1: fit; A > 1 (T == 1): leave-one-out choice.
    res: coef T*d | intercept T | alpha | best_score | A mean squared LOO errors.
    fw: xm d | G d*d | M d*d | rhs d | ym T | xty d*T | z d | loo terms 2n
    (z and the loo terms: the host schedule's; the team keeps them in its
    own words and row buffer).
    The host column's entry; the device binding runs x_linear/ridge_grid.mojo
    (the statistics, every leave-one-out row and the error folds on the grid,
    the factors on one block team), the same words."""
    comptime if not is_gpu():
        # alpha_per_target (ip[RIDGE_IP_PER_TARGET]; the entry pads ip), read once per fit
        if ldi(ip, RIDGE_IP_PER_TARGET) != 0:
            _ridge_fit_host[True](x, y, n, d, ip, fp, res, fw, iw)
        else:
            _ridge_fit_host[False](x, y, n, d, ip, fp, res, fw, iw)
