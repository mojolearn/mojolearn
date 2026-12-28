# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LassoCV and ElasticNetCV: a warm-started coordinate-descent path per fold
(lane/algos-linear, 2026-09-27).

Reference: scikit-learn `sklearn/linear_model/_coordinate_descent.py`
(`LinearModelCV.fit`, `_alpha_grid`, `_path_residuals`) and
`sklearn/linear_model/_cd_fast.pyx` (`enet_coordinate_descent_gram`,
`gap_enet_gram`, `dual_gap_formulation_A`):
  * the grid: alpha_max = max|Xc'yc| / (n l1_ratio) on the FULL data,
    geometric down to alpha_max * eps (their np.geomspace), one grid per
    l1_ratio, computed once and shared by every fold;
  * each fold (their KFold, the fold ids come from Python) centers its own
    training rows, runs the path from w = 0 with warm starts, and scores the
    held-out rows with intercept = y_mean - x_mean'w;
  * the Gram CD: l1 = alpha l1_ratio n, l2 = alpha (1 - l1_ratio) n,
    cyclic coordinates, w_j = sign(t) max(|t| - l1, 0) / (Q_jj + l2) with
    t = q_j - (Qw)_j + w_j Q_jj, and the duality-gap check (tol * |y|^2)
    whenever max|dw| / max|w| <= tol or at the last sweep;
  * the mean over folds picks (l1_ratio, alpha), the first minimum winning,
    and the refit on all rows starts from w = 0.
Named differences: no gap-safe screening (theirs `do_screening`; it only
skips coordinates), and the refit uses the Gram form (theirs sets
precompute=False for the refit; the same minimizer). float32 throughout.
"""
from x_decomp.ops import (
    FP, IP, fa, fs, fm, fd, fmad, fabs, fmax, fexp, flog, fsign, ld, st, ldi, i2f, fill, copy,
    add_acc, axpy_centered,
)
from core.classical_identical_controls.linear_controls import ENETCV_FOLD_BLOCKS, ENETCV_SCORE_BLOCKS
from x_linear.enetcv_blocks import fb_host_stats, fb_host_prep
from std.sys.info import is_gpu
from x_linear.team import Team
from x_linear.cv_roles import cv_train, cv_test
from x_linear.tops import upper_cell, fold_fa_ix, fold_sq_ix, chain_cfmad_ix
from solver.impl.cd_gram_rows import gram_cd_serial, gram_cd_team, gram_gap  # the one Gram CD body (T = 1 here)
from solver.impl.cd_gram_rule import cd_gram_element_col, cd_gram_element_row  # lane w742: a given Gram's check


#: ip[8] of `enetcv_fit` (lane w550-a3, 2026-12-20): THE PATH (scikit-learn's enet_path and lasso_path): no folds (ip[3]
#: is 0, one l1_ratio), the grid from all rows, then the warm-started path over every alpha on all rows, each point's
#: coefficients, duality gap and iteration count recorded after the fit's words (`ecv_path_base`); nothing is chosen
#: and nothing refitted. y is [targets n | n zero fold ids].
comptime ECV_IP_PATH = 8
#: ip[9]: the path starts from the caller's coefficients (scikit-learn's coef_init): d float words after the l1_ratio
#: and the explicit alphas in fp; 0 starts from zero
comptime ECV_IP_COEF_INIT = 9
#: ip[10] (lane w689): scikit-learn's selection='random' (1) or 'cyclic' (0): every descent of the fit (each fold's
#: path, each l1_ratio, the refit; the path functions' every alpha) draws its coordinates (solver/impl/cd_selection.mojo)
comptime ECV_IP_RANDOM = 10
#: ip[11] (lane w689): random_state, the draws' seed (its low 32 bits); unread when ip[10] is 0
comptime ECV_IP_SEED = 11
#: ip[12] (lanes w742, w850): a Gram matrix the caller gives (scikit-learn's precompute as an array): where its d x d
#: words start in y, after the targets, fold ids, weights and roles; 0 none given. The caller reads, after the fit's
#: words (`ecv_gram_at`), what decides about it for each fold's training rows and for all rows (`ecv_gram_record`).
#: Every set of rows the fit did not center descends on the matrix in the place of its own (scikit-learn's `_pre_fit`).
comptime ECV_IP_GRAM = 12
#: ip[13] (lane w849): a path request's X'y as the caller gave it (scikit-learn's Xy): where its d words start in fp,
#: after the alphas and coef_init; 0 none given. It stands in the place of the X'y of the rows, in the grid and in
#: every descent
comptime ECV_IP_XY = 13
#: the request's int words with the path, selection, Gram and X'y words (every caller sends them all)
comptime ECV_IP_WORDS = 14


@always_inline
def ecv_gram_record(res: FP, at: Int, fw: FP, xm: Int, gg: Int, d: Int):
    """Two words of one set of rows (a fold's training rows, or all of them) at res[at]: 1 when every column mean the
    fit centers at is 0 to numpy.allclose's bound (always, without an intercept: the means are 0), and the element of
    their Gram matrix scikit-learn compares with a given one (solver/impl/cd_gram_rule.mojo). ONE body: the host's fit
    and the device's (x_linear/cd_grid.mojo) call it; d + 1 words read, once per set of rows, only when asked."""
    var centered = Float32(1)
    for j in range(d):  # the columns' means
        if not fabs(ld(fw, xm + j)) <= Float32(1e-8):  # CD_GRAM_MEAN_ATOL; a NaN mean is not 0
            centered = Float32(0)
    st(res, at, centered)
    st(res, at + 1, ld(fw, gg + cd_gram_element_row(d) * d + cd_gram_element_col(d)))


@always_inline
def ecv_gram_at(ip: IP, d: Int) -> Int:
    """The first word of the Gram record: after a path request's words, or after the refit's gap word. The host's fit
    and the device's kernels (x_linear/cd_grid.mojo) read this one rule, once per fit or launch."""
    var a_n = ldi(ip, 2)
    if ldi(ip, ECV_IP_PATH) != 0:
        return ecv_path_words(d, a_n)
    return d + 5 + ldi(ip, 4) * a_n * (1 + ldi(ip, 3))


@always_inline
def ecv_gram_given(res: FP, at: Int, fw: FP, xm: Int, gg: Int, d: Int, given: FP):
    """The host's reading of a given Gram matrix for one set of rows: the record at res[at] (`ecv_gram_record`), then,
    where the rows were not centered, the matrix over their own at fw[gg]. Once per set of rows, only when asked."""
    ecv_gram_record(res, at, fw, xm, gg, d)
    if ld(res, at) != Float32(0):
        copy(fw, gg, given, 0, d * d)


@always_inline
def ecv_path_base(d: Int, a_n: Int) -> Int:
    """The first word of the path record: after coef d | intercept | alpha_ | l1_ratio_ | n_iter | alphas A | the gap."""
    return d + 5 + a_n


@always_inline
def ecv_path_words(d: Int, a_n: Int) -> Int:
    """The result words of a path request: the fit's words, then A x d coefficients (row k: alpha k's), A duality gaps
    (the Gram form's, not divided by the rows) and A iteration counts."""
    return ecv_path_base(d, a_n) + a_n * d + 2 * a_n


@always_inline
def ecv_record_point(res: FP, fw: FP, w: Int, d: Int, a_n: Int, k: Int, gap: Float32, iters: Int):
    """Path point k (the lead's): the d coefficients at fw[w:], the gap and the iteration count into the path record.
    ONE body: the host's path and the device's (x_linear/cd_grid.mojo) call it. d + 2 words per alpha."""
    var base = ecv_path_base(d, a_n)
    copy(res, base + k * d, fw, w, d)
    st(res, base + a_n * d + k, gap)
    st(res, base + a_n * d + a_n + k, i2f(iters))


@always_inline
def ecv_corr_term[positive: Bool](v: Float32) -> Float32:
    """One feature's term of alpha_max's maximum (scikit-learn's `_alpha_grid`): |X'y_j|, or with positive=True X'y_j
    itself (alpha_max = max(0, max_j X'y_j) / (n l1_ratio)); the maximum starts from 0. Lane w550-a3: the grid took
    |X'y_j| for a positive fit too (scikit-learn's grid for positive=True starts at the largest POSITIVE correlation).
    (audit w550-a3a) positive is a compile-time parameter: the caller chooses the loop once, so no branch per feature."""
    comptime if positive:
        return v
    else:
        return fabs(v)


def alpha_grid_value(amax: Float32, eps: Float32, k: Int, a_n: Int) -> Float32:
    """DEVIATION 5009: alpha_k = alpha_max * exp((k / (A - 1)) * log(eps)),
    the portable exp and log (their np.geomspace is 10 ** linspace of
    log10s; eps ** (k / (A - 1)) is another legal spelling with other bits)."""
    var frac = fd(i2f(k), i2f(a_n - 1)) if a_n > 1 else Float32(0)
    return fm(amax, fexp(fm(frac, flog(eps))))


@always_inline
def enet_gram_cd(fw: FP, gg: Int, q: Int, qw: Int, w: Int, d: Int, ynorm2: Float32,
                 l1: Float32, l2: Float32, max_iter: Int, tol: Float32, positive: Bool = False,
                 random: Bool = False, seed: Int = 0, call: Int = 0) -> Int:
    """Their enet_coordinate_descent_gram without screening; w warm, Qw is
    recomputed from w at entry. Returns the sweeps run. THE ONE BODY is solver/impl/cd_gram_rows.mojo
    `gram_cd_serial` at T = 1 (one target: its statements are this loop's, statement for statement; the multi-task
    classes run the same skeleton at T = 0; one body since the merge of lanes w550-a3 and w550-a4). `random` (lane
    w689, selection='random'): the body's drawing instantiation with `seed` and `call` (the alpha's index along the
    path, 0 for the refit), chosen here once per descent, outside its sweeps."""
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C18_RESIDUAL_NEXT (unqualified opt-in arm, neutral) deleted 2026-11-15 by lane/expdel2-09-base (non-owner; owner lane/expdel2-06-base); code recoverable at 60ab6074d0.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C18_RESIDUAL_NEXT.expdel2-09-base.patch; record in docs/TOMBSTONES.md.
    if random:
        return gram_cd_serial[1, True](fw, gg, q, qw, w, 0, d, 1, ynorm2, l1, l2, max_iter, tol, positive, 0, seed,
                                       call)
    return gram_cd_serial[1](fw, gg, q, qw, w, 0, d, 1, ynorm2, l1, l2, max_iter, tol, positive, 0)


@always_inline
def ecv_gap(fw: FP, q: Int, qw: Int, w: Int, d: Int, ynorm2: Float32, l1: Float32, l2: Float32,
            positive: Bool) -> Float32:
    """gap_enet_gram, formulation A (l1 > 0), or B when l1 == 0 < l2, or the gradient norm when both are zero: the
    one body solver/impl/cd_gram_rows.mojo `gram_gap` at T = 1, for the host's path and refit here and the grid
    form's refit (x_linear/cd_grid.mojo), so the device's dual_gap_ word is the host's (lane w520-s1a)."""
    return gram_gap[1](fw, q, qw, w, d, 1, ynorm2, l1, l2, positive)


def _prep_team(t: Team, x: FP, y: FP, n: Int, d: Int, fid: FP, fold: Int, fi: Bool,
          fw: FP, xm: Int, gg: Int, q: Int, sc: Int):
    """Centers the rows whose fold id != `fold` (all rows when fold < 0):
    x means, Gram, X'y; fw[sc:sc+3] = (y mean, |yc|^2, rows).
    Team form: the lead lists the training rows (ascending, team row 1) and
    the held-out rows (team row 2); one thread per mean, Gram cell and X'y
    cell folds its rows ascending (x_linear/tops.mojo chains); the y folds
    on the lead."""
    var tr = t.row(1).unsafe_bitcast[Int32]()
    var te = t.row(2).unsafe_bitcast[Int32]()
    var ym = Float32(0)
    var rows = 0
    if t.lead():
        var nte = 0
        for i in range(n):
            if fold < 0 or Int(ld(fid, i)) != fold:
                tr.unsafe_store(rows, Int32(i))
                rows += 1
            else:
                te.unsafe_store(nte, Int32(i))
                nte += 1
        if fi:
            ym = fd(fold_fa_ix(y, tr, rows), i2f(rows))
        var yn = Float32(0)
        for k in range(rows):
            var r = fs(ld(y, Int(tr.unsafe_load(k))), ym)
            yn = fmad(r, r, yn)
        st(fw, sc, ym)
        st(fw, sc + 1, yn)
        st(fw, sc + 2, i2f(rows))
    rows = t.bcast_int(rows, 1)
    ym = t.bcast(ym, 2)
    for j in range(t.tid, d, t.nt):
        var acc = Float32(0)
        if fi:
            acc = fd(fold_fa_ix(x, tr, rows, j, d), i2f(rows))
        st(fw, xm + j, acc)
    t.sync()
    var cells = d * (d + 1) // 2
    for c in range(t.tid, cells + d, t.nt):
        if c < cells:
            var jk = upper_cell(c, d)
            var j = jk[0]
            var k = jk[1]
            var acc = chain_cfmad_ix(x, j, d, ld(fw, xm + j), x, k, d, ld(fw, xm + k), tr, rows)
            st(fw, gg + j * d + k, acc)
            st(fw, gg + k * d + j, acc)
        else:
            var j = c - cells
            st(fw, q + j, chain_cfmad_ix(x, j, d, ld(fw, xm + j), y, 0, 1, ym, tr, rows))
    t.sync()


def _prep_host(x: FP, y: FP, n: Int, d: Int, fid: FP, fold: Int, fi: Bool,
          fw: FP, xm: Int, gg: Int, q: Int, sc: Int):
    """Centers the rows whose fold id != `fold` (all rows when fold < 0):
    x means, Gram, X'y; fw[sc:sc+3] = (y mean, |yc|^2, rows). Each mean,
    Gram entry and X'y entry is its own accumulator folded rows ascending,
    walked as one row pass per stage (lane linear-cpu)."""
    var rows = 0
    var ym = Float32(0)
    var yacc = Float32(0)
    fill(fw, xm, d, Float32(0))
    for i in range(n):
        if fold < 0 or Int(ld(fid, i)) != fold:
            rows += 1
            if fi:
                add_acc(fw, xm, x, i * d, d)
                yacc = fa(yacc, ld(y, i))
    if fi:
        for j in range(d):
            st(fw, xm + j, fd(ld(fw, xm + j), i2f(rows)))
        ym = fd(yacc, i2f(rows))
    var yn = Float32(0)
    for i in range(n):
        if fold < 0 or Int(ld(fid, i)) != fold:
            var r = fs(ld(y, i), ym)
            yn = fmad(r, r, yn)
    for j in range(d):
        fill(fw, gg + j * d + j, d - j, Float32(0))
    fill(fw, q, d, Float32(0))
    for i in range(n):
        if fold < 0 or Int(ld(fid, i)) != fold:
            for j in range(d):
                var a = fs(ld(x, i * d + j), ld(fw, xm + j))
                axpy_centered(fw, gg + j * d + j, a, x, i * d + j, fw, xm + j, d - j)
            axpy_centered(fw, q, fs(ld(y, i), ym), x, i * d, fw, xm, d)
    for j in range(d):
        for k in range(j + 1, d):
            st(fw, gg + k * d + j, ld(fw, gg + j * d + k))
    st(fw, sc, ym)
    st(fw, sc + 1, yn)
    st(fw, sc + 2, i2f(rows))


def _prep(t: Team, x: FP, y: FP, n: Int, d: Int, fid: FP, fold: Int, fi: Bool,
          fw: FP, xm: Int, gg: Int, q: Int, sc: Int):
    """The device runs the team schedule (which also lists the fold's rows in
    team rows 1 and 2), the host one row pass per stage (lane linear-cpu)."""
    comptime if is_gpu():
        _prep_team(t, x, y, n, d, fid, fold, fi, fw, xm, gg, q, sc)
    else:
        _prep_host(x, y, n, d, fid, fold, fi, fw, xm, gg, q, sc)


def _prep_cv(t: Team, x: FP, y: FP, n: Int, d: Int, fid: FP, fold: Int, fi: Bool,
             fw: FP, xm: Int, gg: Int, q: Int, sc: Int, wk: FP, f_n: Int):
    """`_prep`, or on the host column under ENETCV_FOLD_BLOCKS the device
    grid's fold-block statistics (x_linear/enetcv_blocks.mojo, same cells;
    wk: the host binding's extra words, `fb_host_words`)."""
    comptime if ENETCV_FOLD_BLOCKS and not is_gpu():
        fb_host_prep(wk, d, f_n, fold, fi, fw, xm, gg, q, sc)
    else:
        _prep(t, x, y, n, d, fid, fold, fi, fw, xm, gg, q, sc)


def enetcv_fit(t: Team, x: FP, y: FP, n: Int, d: Int, ip: IP, fp: FP, res: FP, fw: FP, iw: IP):
    """ip: [max_iter, fit_intercept, n_alphas A, n_folds F, n_l1 L, explicit_alphas, positive].
    fp: [eps, tol, l1_ratios (L), explicit alphas (A, descending) if given].
    y: targets n | fold ids n (as float32) | with ip[12] the given Gram matrix d*d at y[ip[12]].
    res: coef d | intercept | alpha_ | l1_ratio_ | n_iter | alphas L*A | mse L*A*F | the refit's gap, and with ip[12]
    the Gram record 2 (F + 1) (`ecv_gram_record`: the folds, then all rows).
    fw: xm d | G d*d | q d | Qw d | w d | scalars 3 | path A*(d+1) | path errors A
    (the path words: the host schedule's, lane linear-cpu).
    Team form: the row passes (`_prep`, the held-out residuals) across the
    team; the coordinate descent (d x d) and every fold of the scores on the lead."""
    var max_iter = ldi(ip, 0)
    var fi = ldi(ip, 1) != 0
    var a_n = ldi(ip, 2)
    var f_n = ldi(ip, 3)
    var l_n = ldi(ip, 4)
    var explicit = ldi(ip, 5) != 0
    var positive = ldi(ip, 6) != 0
    # lane w689 (selection='random'): read once per fit; each descent draws with call = its alpha's index
    var random = ldi(ip, ECV_IP_RANDOM) != 0
    var seed = ldi(ip, ECV_IP_SEED)
    var eps = ld(fp, 0)
    var tol = ld(fp, 1)
    var fid = y.unsafe_offset(n)
    var xm = 0
    var gg = d
    var q = gg + d * d
    var qw = q + d
    var w = qw + d
    var sc = w + d
    var pb = sc + 3
    var pacc = pb + a_n * (d + 1)
    var alphas = d + 4
    var mse = alphas + l_n * a_n
    var rr = t.row(0)
    # the host column's fold-block statistics past the fit's own words (the
    # host binding sizes them under ENETCV_FOLD_BLOCKS)
    var wk = fw.unsafe_offset(d * d).unsafe_offset(4 * d).unsafe_offset(3).unsafe_offset(a_n * (d + 2))
    var weighted = ecv_weighted(ip)
    if ldi(ip, ECV_IP_PATH) != 0:
        # lane w550-a3: THE PATH (scikit-learn's enet_path / lasso_path): the statistics of all rows (`_prep`: the
        # fold-block route needs folds, and a path has none), the grid, then every alpha warm-started on all rows
        _prep(t, x, y, n, d, fid, -1, fi, fw, xm, gg, q, sc)
        if t.lead():
            if ldi(ip, ECV_IP_XY) != 0:
                copy(fw, q, fp, ldi(ip, ECV_IP_XY), d)
            ecv_alphas(res, alphas, fp, 1, a_n, explicit, eps, fw, q, d, n, positive)
        t.sync()
        if not t.lead():
            return
        if ldi(ip, ECV_IP_GRAM) != 0:
            # lane w850: precompute given as the matrix; every alpha descends on it
            ecv_gram_given(res, ecv_gram_at(ip, d), fw, xm, gg, d, y.unsafe_offset(ldi(ip, ECV_IP_GRAM)))
        var l1r_p = ld(fp, 2)
        var rows_p = ld(fw, sc + 2)
        fill(fw, w, d, Float32(0))
        if ldi(ip, ECV_IP_COEF_INIT) != 0:
            copy(fw, w, fp, 3 + (a_n if explicit else 0), d)  # coef_init after the one l1_ratio and the alphas
        var gap_p = Float32(0)
        var iters_p = 0
        var l1_p = Float32(0)
        var l2_p = Float32(0)
        for k in range(a_n):  # driver-loop: over the alpha grid (each point warm-starts the next)
            var alpha = ld(res, alphas + k)
            l1_p = fm(fm(alpha, l1r_p), rows_p)
            l2_p = fm(fm(alpha, fs(Float32(1), l1r_p)), rows_p)
            iters_p = enet_gram_cd(fw, gg, q, qw, w, d, ld(fw, sc + 1), l1_p, l2_p, max_iter, tol, positive, random,
                                   seed, k)
            gap_p = ecv_gap(fw, q, qw, w, d, ld(fw, sc + 1), l1_p, l2_p, positive)
            ecv_record_point(res, fw, w, d, a_n, k, gap_p, iters_p)
        # the fit's words: the last point (scikit-learn's path ends at the smallest alpha)
        ecv_finish(res, fw, xm, w, sc, d, fi, ld(res, alphas + a_n - 1) if a_n > 0 else Float32(0), l1r_p, iters_p,
                   gap_p, alphas + a_n)
        return
    comptime if ENETCV_FOLD_BLOCKS and not is_gpu():
        if not weighted:
            fb_host_stats(x, y, n, d, f_n, wk)
    # lane w742: what decides about a given Gram matrix, two words a fold and two for all rows, after the refit's gap;
    # read once per fit, tested once a fold. Lane w850: where the rows were not centered their descent reads the matrix
    var gram = ldi(ip, ECV_IP_GRAM) != 0
    var record = ecv_gram_at(ip, d)
    # the grids, on all rows
    if weighted:
        _prep_w(t, x, y, n, d, fid, -1, fi, fw, xm, gg, q, sc)
    else:
        _prep_cv(t, x, y, n, d, fid, -1, fi, fw, xm, gg, q, sc, wk, f_n)
    if t.lead():
        ecv_alphas(res, alphas, fp, l_n, a_n, explicit, eps, fw, q, d, n, positive)
    t.sync()
    # the path on each fold
    for f in range(f_n):
        if weighted:
            _prep_w(t, x, y, n, d, fid, f, fi, fw, xm, gg, q, sc)
        else:
            _prep_cv(t, x, y, n, d, fid, f, fi, fw, xm, gg, q, sc, wk, f_n)
        if gram and t.lead():
            ecv_gram_given(res, record + 2 * f, fw, xm, gg, d, y.unsafe_offset(ldi(ip, ECV_IP_GRAM)))
        var ym = ld(fw, sc)
        var yn = ld(fw, sc + 1)
        var rows = Int(ld(fw, sc + 2))
        var n_te = n - rows
        for l in range(l_n):
            var l1r = ld(fp, 2 + l)
            comptime if is_gpu():
                if t.lead():
                    fill(fw, w, d, Float32(0))
                for k in range(a_n):
                    var b = ym
                    if t.lead():
                        var alpha = ld(res, alphas + l * a_n + k)
                        var l1 = fm(fm(alpha, l1r), i2f(rows))
                        var l2 = fm(fm(alpha, fs(Float32(1), l1r)), i2f(rows))
                        _ = enet_gram_cd(fw, gg, q, qw, w, d, yn, l1, l2, max_iter, tol, positive, random, seed, k)
                        for j in range(d):
                            b = fs(b, fm(ld(fw, xm + j), ld(fw, w + j)))
                    b = t.bcast(b, 4)
                    var te = t.row(2).unsafe_bitcast[Int32]()
                    for qq in range(t.tid, n_te, t.nt):
                        var i = Int(te.unsafe_load(qq))
                        var p = b
                        for j in range(d):
                            p = fmad(ld(x, i * d + j), ld(fw, w + j), p)
                        st(rr, i, fs(p, ld(y, i)))
                    t.sync()
                    if t.lead():
                        var acc = fold_sq_ix(rr, te, n_te)
                        st(res, mse + (l * a_n + k) * f_n + f, fd(acc, i2f(n_te)) if n_te > 0 else Float32(0))
                    t.sync()
            else:
                # the host: the whole path, then one pass over the held-out rows
                fill(fw, w, d, Float32(0))
                for k in range(a_n):
                    var alpha = ld(res, alphas + l * a_n + k)
                    var l1 = fm(fm(alpha, l1r), i2f(rows))
                    var l2 = fm(fm(alpha, fs(Float32(1), l1r)), i2f(rows))
                    _ = enet_gram_cd(fw, gg, q, qw, w, d, yn, l1, l2, max_iter, tol, positive, random, seed, k)
                    var b = ym
                    for j in range(d):
                        b = fs(b, fm(ld(fw, xm + j), ld(fw, w + j)))
                    copy(fw, pb + k * (d + 1), fw, w, d)
                    st(fw, pb + k * (d + 1) + d, b)
                if weighted:
                    # the weighted held-out scores (`ecv_w_held`, the device
                    # grid's `ecv_score_w_kernel` statements)
                    for k in range(a_n):
                        st(res, mse + (l * a_n + k) * f_n + f,
                           ecv_w_held(x, y, y.unsafe_offset(2 * n), fid, n, d, f, fw, pb + k * (d + 1)))
                    continue
                # the held-out squared errors of the whole path, one row pass:
                # alpha k's sum is its own accumulator, rows ascending
                comptime if ENETCV_SCORE_BLOCKS > 0:
                    # lane/classical-cv-folds: the device's (path, alpha, row
                    # block) partials folded blocks ascending (`esb_host_score`)
                    esb_host_score(x, y, fid, n, d, f, a_n, fw, pb, pacc)
                else:
                    fill(fw, pacc, a_n, Float32(0))
                    for i in range(n):
                        if Int(ld(fid, i)) == f:
                            for k in range(a_n):
                                var o = pb + k * (d + 1)
                                var p = ld(fw, o + d)
                                for j in range(d):
                                    p = fmad(ld(x, i * d + j), ld(fw, o + j), p)
                                var r = fs(p, ld(y, i))
                                st(fw, pacc + k, fmad(r, r, ld(fw, pacc + k)))
                for k in range(a_n):
                    st(res, mse + (l * a_n + k) * f_n + f, fd(ld(fw, pacc + k), i2f(n_te)) if n_te > 0 else Float32(0))
    if t.lead():
        ecv_choose(res, fp, d, l_n, a_n, f_n)
    t.sync()
    # the refit on all rows, from zero
    if weighted:
        _prep_w(t, x, y, n, d, fid, -1, fi, fw, xm, gg, q, sc)
    else:
        _prep_cv(t, x, y, n, d, fid, -1, fi, fw, xm, gg, q, sc, wk, f_n)
    if not t.lead():
        return
    if gram:
        ecv_gram_given(res, record + 2 * f_n, fw, xm, gg, d, y.unsafe_offset(ldi(ip, ECV_IP_GRAM)))
    var l1r = ld(res, d + 2)
    var alpha = ld(res, d + 1)
    fill(fw, w, d, Float32(0))
    var l1_refit = fm(fm(alpha, l1r), i2f(n))
    var l2_refit = fm(fm(alpha, fs(Float32(1), l1r)), i2f(n))
    var iters = enet_gram_cd(fw, gg, q, qw, w, d, ld(fw, sc + 1), l1_refit, l2_refit, max_iter, tol, positive, random,
                             seed, 0)
    # dual_gap_ (lane w520-s1a): the refit's duality gap at its final w, the value its last check computed (Qw is the
    # final G w); O(d) once per fit, no pass over the rows. The member divides by the rows (scikit-learn's / n_samples)
    var gap = ecv_gap(fw, q, qw, w, d, ld(fw, sc + 1), l1_refit, l2_refit, positive)
    ecv_finish(res, fw, xm, w, sc, d, fi, alpha, l1r, iters, gap, mse + l_n * a_n * f_n)


def ecv_alphas(res: FP, alphas: Int, fp: FP, l_n: Int, a_n: Int, explicit: Bool, eps: Float32,
               fw: FP, q: Int, d: Int, n: Int, positive: Bool):
    """The grid of each l1_ratio from the full data's X'y at fw[q:q+d]
    (their `_alpha_grid`), or the explicit alphas, into res[alphas:].
    FOLD (lane w550-a3): this held a second copy of `ecv_alpha_cell`'s statements; it now runs that cell's two
    bodies, ONE for the host and the device. (audit w550-a3a) The maximum over X'y (`ecv_corr_max`) is taken ONCE
    per fit (X'y does not depend on the l1_ratio; the old host body took it once per l1_ratio), never per alpha; the
    device's one-cell-per-thread kernel takes it per
    thread as before."""
    var qmax = Float32(0)
    if not explicit:
        qmax = ecv_corr_max(fw, q, d, positive)
    for l in range(l_n):  # driver-loop: over the l1_ratio grid
        for k in range(a_n):  # driver-loop: over the alpha grid
            ecv_alpha_value(res, alphas, fp, l_n, a_n, explicit, eps, qmax, n, l, k)


@always_inline
def ecv_corr_max(fw: FP, q: Int, d: Int, positive: Bool) -> Float32:
    """alpha_max's maximum over the d features' X'y at fw[q:q+d] (`ecv_corr_term`), from 0. ONE body: the host's
    grid (once per fit) and the device's cell (once per thread). The sign rule is chosen once, outside the loop."""
    var qmax = Float32(0)
    if positive:
        for j in range(d):
            qmax = fmax(qmax, ecv_corr_term[True](ld(fw, q + j)))
    else:
        for j in range(d):
            qmax = fmax(qmax, ecv_corr_term[False](ld(fw, q + j)))
    return qmax


@always_inline
def ecv_alpha_value(res: FP, alphas: Int, fp: FP, l_n: Int, a_n: Int, explicit: Bool, eps: Float32,
                    qmax: Float32, n: Int, l: Int, k: Int):
    """Cell (l, k)'s alpha from the maximum `qmax` (unused for explicit alphas): the explicit alpha, the floor or
    the grid value. ONE body: `ecv_alphas` (host) and `ecv_alpha_cell` (device)."""
    if explicit:
        st(res, alphas + l * a_n + k, ld(fp, 2 + l_n + k))
        return
    var l1r = ld(fp, 2 + l)
    var amax = fd(qmax, fm(i2f(n), l1r))
    if amax <= Float32(1e-6):
        st(res, alphas + l * a_n + k, Float32(1e-6))
        return
    st(res, alphas + l * a_n + k, alpha_grid_value(amax, eps, k, a_n))


def ecv_alpha_cell(res: FP, alphas: Int, fp: FP, l_n: Int, a_n: Int, explicit: Bool, eps: Float32,
                   fw: FP, q: Int, d: Int, n: Int, l: Int, k: Int, positive: Bool):
    """Cell (l, k) of `ecv_alphas`, with its statements: the device runs one
    cell per thread, the host loops them (same values, same chains).
    positive (lane w550-a3): alpha_max from the largest positive X'y_j (`ecv_corr_term`), as scikit-learn's grid."""
    var qmax = Float32(0)
    if not explicit:
        qmax = ecv_corr_max(fw, q, d, positive)
    ecv_alpha_value(res, alphas, fp, l_n, a_n, explicit, eps, qmax, n, l, k)


def ecv_choose(res: FP, fp: FP, d: Int, l_n: Int, a_n: Int, f_n: Int):
    """The choice: the smallest mean over folds, first on a tie; alpha_
    and l1_ratio_ into res[d + 1], res[d + 2]."""
    var alphas = d + 4
    var mse = alphas + l_n * a_n
    var best_l = 0
    var best_k = 0
    var best = Float32(0)
    for l in range(l_n):
        for k in range(a_n):
            var acc = Float32(0)
            for f in range(f_n):
                acc = fa(acc, ld(res, mse + (l * a_n + k) * f_n + f))
            var m = fd(acc, i2f(f_n))
            if (l == 0 and k == 0) or m < best:  # DEVIATION 5005: the first minimum
                best = m
                best_l = l
                best_k = k
    st(res, d + 1, ld(res, alphas + best_l * a_n + best_k))
    st(res, d + 2, ld(fp, 2 + best_l))


def ecv_finish(res: FP, fw: FP, xm: Int, w: Int, sc: Int, d: Int, fi: Bool, alpha: Float32,
               l1r: Float32, iters: Int, gap: Float32, gap_at: Int):
    """The refit's coef, intercept, alpha_, l1_ratio_, n_iter into res, and its duality gap (the Gram form's, not
    divided by the rows) at res[gap_at], the word after mse_path_ (lane w520-s1a: dual_gap_)."""
    copy(res, 0, fw, w, d)
    var b = ld(fw, sc)
    for j in range(d):
        b = fs(b, fm(ld(fw, xm + j), ld(fw, w + j)))
    st(res, d, b if fi else Float32(0))
    st(res, d + 1, alpha)
    st(res, d + 2, l1r)
    st(res, d + 3, i2f(iters))
    st(res, gap_at, gap)


# ------------------------------------------------ the grid form (lane/neural-pass109)
# x_linear/cd_grid.mojo runs LassoCV / ElasticNetCV as launches over the
# whole device: every fold's means, Gram and X'y at once (one thread per
# value), one block per (fold, l1_ratio) path, one thread per held-out sum.
# The helpers below are the host schedule's statements with the fold's rows
# chosen by their fold id (rows ascending), so every word is the host's.


@always_inline
def _ecv_row(fid: FP, i: Int, fold: Int, held: Bool) -> Bool:
    """Row i is in the fold's held-out rows (held) or its training rows
    (all rows when fold < 0). A partition's fold ids test as before; per-split
    roles (x_linear/cv_roles.mojo, lane sk-last: ShuffleSplit and other
    splits that are not a partition) sit after the weights (y: targets n |
    fold words n | weights n | roles F*n), so they ride the weighted arm,
    the only arm whose every row test is this one."""
    if held:
        return cv_test(fid, i, fold, ECV_ROLES_AFTER)
    return cv_train(fid, i, fold, ECV_ROLES_AFTER)


comptime ECV_ROLES_AFTER = 2
"""n-word blocks between the fold words and the roles: the weights, then
the roles (fid + n is the weights, fid + 2n split 0's roles)."""


def ecv_rows(fid: FP, n: Int, fold: Int) -> Int:
    var rows = 0
    for i in range(n):
        if _ecv_row(fid, i, fold, False):
            rows += 1
    return rows


# Rows whose loads a grid chain issues before folding them (scheduling
# only: the folds still take the rows one at a time, ascending).
comptime ECV_U = 32
comptime ECV_UH = 8


def ecv_fold_fa(v: FP, off: Int, step: Int, fid: FP, n: Int, fold: Int) -> Float32:
    """acc = fa(acc, v[off + i*step]) over the fold's training rows ascending
    (`add_acc` per column, the y sum of `_prep_host`)."""
    var acc = Float32(0)
    var i0 = 0
    while i0 + ECV_U <= n:
        var bv = SIMD[DType.float32, ECV_U]()
        var bf = SIMD[DType.float32, ECV_U]()
        comptime for u in range(ECV_U):
            bv[u] = ld(v, off + (i0 + u) * step)
            bf[u] = ld(fid, i0 + u)
        comptime for u in range(ECV_U):
            if fold < 0 or Int(bf[u]) != fold:
                acc = fa(acc, bv[u])
        i0 += ECV_U
    for i in range(i0, n):
        if _ecv_row(fid, i, fold, False):
            acc = fa(acc, ld(v, off + i * step))
    return acc


def ecv_cfmad(a: FP, aoff: Int, astep: Int, ma: Float32, b: FP, boff: Int, bstep: Int, mb: Float32,
              fid: FP, n: Int, fold: Int) -> Float32:
    """acc = fmad(a_i - ma, b_i - mb, acc) over the fold's training rows
    ascending: a Gram, X'y or |yc|^2 entry of `_prep_host`."""
    var acc = Float32(0)
    var i0 = 0
    while i0 + ECV_U <= n:
        var ba = SIMD[DType.float32, ECV_U]()
        var bb = SIMD[DType.float32, ECV_U]()
        var bf = SIMD[DType.float32, ECV_U]()
        comptime for u in range(ECV_U):
            ba[u] = ld(a, aoff + (i0 + u) * astep)
            bb[u] = ld(b, boff + (i0 + u) * bstep)
            bf[u] = ld(fid, i0 + u)
        comptime for u in range(ECV_U):
            if fold < 0 or Int(bf[u]) != fold:
                acc = fmad(fs(ba[u], ma), fs(bb[u], mb), acc)
        i0 += ECV_U
    for i in range(i0, n):
        if _ecv_row(fid, i, fold, False):
            acc = fmad(fs(ld(a, aoff + i * astep), ma), fs(ld(b, boff + i * bstep), mb), acc)
    return acc


def ecv_held_sse(x: FP, y: FP, fid: FP, n: Int, d: Int, fold: Int, wb: FP, o: Int) -> Float32:
    """The held-out squared errors of the path point at wb[o:o+d+1] (coef,
    intercept), rows ascending: the host schedule's per-alpha accumulator.
    ECV_UH rows' predictions run side by side (each its own chain over j),
    then fold in row order; a block with no held-out row is skipped."""
    var acc = Float32(0)
    var b0 = ld(wb, o + d)
    var i0 = 0
    while i0 + ECV_UH <= n:
        var held = SIMD[DType.bool, ECV_UH](fill=False)
        var any = False
        comptime for u in range(ECV_UH):
            held[u] = Int(ld(fid, i0 + u)) == fold
            any = any or held[u]
        if any:
            var pv = SIMD[DType.float32, ECV_UH](b0)
            for j in range(d):
                var wj = ld(wb, o + j)
                comptime for u in range(ECV_UH):
                    pv[u] = fmad(ld(x, (i0 + u) * d + j), wj, pv[u])
            comptime for u in range(ECV_UH):
                if held[u]:
                    var r = fs(pv[u], ld(y, i0 + u))
                    acc = fmad(r, r, acc)
        i0 += ECV_UH
    for i in range(i0, n):
        if _ecv_row(fid, i, fold, True):
            var p = b0
            for j in range(d):
                p = fmad(ld(x, i * d + j), ld(wb, o + j), p)
            var r = fs(p, ld(y, i))
            acc = fmad(r, r, acc)
    return acc


# ------------------------------------------------ sample_weight (lane sk-round2, 2026-10-15)
# scikit-learn's weighted LassoCV / ElasticNetCV (`LinearModelCV.fit`,
# `_path_residuals`, `_alpha_grid`): each prep (a fold's training rows, or
# every row) rescales its weights to sum to its row count (sw * rows /
# sum(sw)), centers on the weighted means and forms the weighted Gram, X'y
# and |yc|^2, so the unweighted CD with l1 = alpha l1_ratio rows runs the
# weighted objective; a held-out score is sum(w r^2) / sum(w) over the
# held-out rows with their raw weights. The weights ride in y after the fold
# ids (y: targets n | fold ids n | weights n) and ip[7] = 1 selects this
# arm. The device runs one thread per value through these functions and the
# host column loops them, so every word is the same statements, rows
# ascending. The unweighted routes (fold blocks, score blocks, staged
# kernels) are untouched; the weighted arm bypasses them.


def ecv_weighted(ip: IP) -> Bool:
    """ip[7] (always sent by the Python layer) selects the weighted arm."""
    return ldi(ip, 7) != 0


def ecv_w_ratio(wv: FP, fid: FP, n: Int, fold: Int, rows: Int) -> Float32:
    """rows / sum(w) over the prep's rows ascending: scikit-learn's rescale
    of the training weights to sum to the training row count."""
    var acc = Float32(0)
    for i in range(n):
        if _ecv_row(fid, i, fold, False):
            acc = fa(acc, ld(wv, i))
    return fd(i2f(rows), acc)


def ecv_w_mean(v: FP, off: Int, step: Int, wv: FP, ratio: Float32, fid: FP, n: Int, fold: Int,
               rows: Int) -> Float32:
    """The weighted mean sum(w' v) / rows (w' = w ratio, which sums to rows)
    over the prep's rows ascending."""
    var acc = Float32(0)
    for i in range(n):
        if _ecv_row(fid, i, fold, False):
            acc = fmad(fm(ld(wv, i), ratio), ld(v, off + i * step), acc)
    return fd(acc, i2f(rows))


def ecv_w_cfmad(a: FP, aoff: Int, astep: Int, ma: Float32, b: FP, boff: Int, bstep: Int, mb: Float32,
                wv: FP, ratio: Float32, fid: FP, n: Int, fold: Int) -> Float32:
    """acc = fmad(w' (a_i - ma), b_i - mb, acc) over the prep's rows
    ascending: a weighted Gram, X'y or |yc|^2 entry."""
    var acc = Float32(0)
    for i in range(n):
        if _ecv_row(fid, i, fold, False):
            var wi = fm(ld(wv, i), ratio)
            acc = fmad(fm(wi, fs(ld(a, aoff + i * astep), ma)), fs(ld(b, boff + i * bstep), mb), acc)
    return acc


def ecv_w_held(x: FP, y: FP, wv: FP, fid: FP, n: Int, d: Int, fold: Int, wb: FP, o: Int) -> Float32:
    """The weighted held-out mean squared error of the path point at
    wb[o:o+d+1]: sum(w r^2) / sum(w) over the fold's rows ascending (0 when
    they weigh nothing), each prediction a chain over j from the intercept."""
    var acc = Float32(0)
    var ws = Float32(0)
    var b0 = ld(wb, o + d)
    for i in range(n):
        if _ecv_row(fid, i, fold, True):
            var p = b0
            for j in range(d):
                p = fmad(ld(x, i * d + j), ld(wb, o + j), p)
            var r = fs(p, ld(y, i))
            var wi = ld(wv, i)
            acc = fmad(fm(wi, r), r, acc)
            ws = fa(ws, wi)
    if ws > Float32(0):
        return fd(acc, ws)
    return Float32(0)


def ecv_w_mean_cell(x: FP, y: FP, n: Int, d: Int, fid: FP, fold: Int, fi: Bool, fw: FP, xm: Int, sc: Int,
                    j: Int):
    """Value j of a weighted prep's means: column j's mean into fw[xm + j]
    (j < d), or (j == d) the y mean and the row count into fw[sc], fw[sc + 2]."""
    var wv = y.unsafe_offset(2 * n)
    var rows = ecv_rows(fid, n, fold)
    var ratio = ecv_w_ratio(wv, fid, n, fold, rows)
    if j < d:
        st(fw, xm + j, ecv_w_mean(x, j, d, wv, ratio, fid, n, fold, rows) if fi else Float32(0))
    else:
        st(fw, sc, ecv_w_mean(y, 0, 1, wv, ratio, fid, n, fold, rows) if fi else Float32(0))
        st(fw, sc + 2, i2f(rows))


def ecv_w_gram_cell(x: FP, y: FP, n: Int, d: Int, fid: FP, fold: Int, fw: FP, xm: Int, gg: Int, q: Int,
                    sc: Int, c: Int):
    """Value c of a weighted prep's Gram (upper cell, mirrored), X'y entry or
    |yc|^2, from the means `ecv_w_mean_cell` wrote."""
    var wv = y.unsafe_offset(2 * n)
    var cells = d * (d + 1) // 2
    var rows = ecv_rows(fid, n, fold)
    var ratio = ecv_w_ratio(wv, fid, n, fold, rows)
    var ym = ld(fw, sc)
    if c < cells:
        var jk = upper_cell(c, d)
        var j = jk[0]
        var k = jk[1]
        var acc = ecv_w_cfmad(x, j, d, ld(fw, xm + j), x, k, d, ld(fw, xm + k), wv, ratio, fid, n, fold)
        st(fw, gg + j * d + k, acc)
        st(fw, gg + k * d + j, acc)
    elif c < cells + d:
        var j = c - cells
        st(fw, q + j, ecv_w_cfmad(x, j, d, ld(fw, xm + j), y, 0, 1, ym, wv, ratio, fid, n, fold))
    else:
        st(fw, sc + 1, ecv_w_cfmad(y, 0, 1, ym, y, 0, 1, ym, wv, ratio, fid, n, fold))


def _prep_w(t: Team, x: FP, y: FP, n: Int, d: Int, fid: FP, fold: Int, fi: Bool,
            fw: FP, xm: Int, gg: Int, q: Int, sc: Int):
    """A weighted prep on the lead: every mean, then every Gram / X'y /
    |yc|^2 value, through the cell functions the device grid runs."""
    if t.lead():
        for j in range(d + 1):
            ecv_w_mean_cell(x, y, n, d, fid, fold, fi, fw, xm, sc, j)
        for c in range(d * (d + 1) // 2 + d + 1):
            ecv_w_gram_cell(x, y, n, d, fid, fold, fw, xm, gg, q, sc, c)
    t.sync()


# ------------------------------------------------ ENETCV_SCORE_BLOCKS (lane/classical-cv-folds, 2026-10-07)
# Rows per block 1024 by default in IDENTICAL (promoted 2026-10-11 over the
# 2026-10-08 4096 default, avg NV/AMD ratio 0.935, NV v0063/v0064, AMD
# a1645/a1646; numbers at linear_controls.mojo ENETCV_SCORE_BLOCKS);
# `-D MOJOLEARN_CLASSICAL_ENETCV_SCORE_BLOCKS_OFF` (or =4096) the old 4096
# default; FAST keeps the unblocked path (a fixed count, not a data shape): the held-out
# squared errors of a path point as block partials. The fold's held-out rows
# lie in its span [lo, lo + span) (KFold: exactly them; a row of another
# fold inside the span is skipped by its id). Block b of the span folds the
# path point's squared errors over its held-out rows ascending from zero
# (`ecv_held_sse`'s statements per row); the block partials are folded
# blocks ascending (fa from zero, the kf_sq / kf_score shape). Changes
# bits (the fold order; the host column and both GPU vendors together).
# Cost reasoning (no shape rule): the incumbent runs one block per (fold,
# l1_ratio) path over every held-out row for every alpha (n/k * A * d
# multiply-adds on one block); here span / ESB_ROWS blocks per path share
# that work, and the fold adds A * span / ESB_ROWS additions per path.
comptime ESB_ROWS = ENETCV_SCORE_BLOCKS if ENETCV_SCORE_BLOCKS > 0 else 1
"""Rows of a fold's span one score block owns (1 is a placeholder in FAST)."""


@always_inline
def esb_blocks(span: Int) -> Int:
    return (span + ESB_ROWS - 1) // ESB_ROWS


def esb_part(x: FP, y: FP, fid: FP, d: Int, f: Int, lo: Int, span: Int, b: Int, wb: FP, o: Int) -> Float32:
    """Block b of fold f's span: the squared errors of the path point
    wb[o:o+d+1] (coef, intercept) over the block's held-out rows ascending,
    from zero: the row's prediction a chain over j from the intercept, the
    residual squared into the accumulator (fmad)."""
    var b0 = ld(wb, o + d)
    var acc = Float32(0)
    var r_lo = lo + b * ESB_ROWS
    var r_hi = min(r_lo + ESB_ROWS, lo + span)
    for i in range(r_lo, r_hi):
        if Int(ld(fid, i)) == f:
            var p = b0
            for j in range(d):
                p = fmad(ld(x, i * d + j), ld(wb, o + j), p)
            var r = fs(p, ld(y, i))
            acc = fmad(r, r, acc)
    return acc


def esb_host_score(x: FP, y: FP, fid: FP, n: Int, d: Int, f: Int, a_n: Int, fw: FP, pb: Int, pacc: Int):
    """The host column: fold f's span from a walk over the fold ids (the
    device's `ecv_span_*` words: (lo, hi - lo), (0, 0) without a row), then
    alpha k's block partials folded blocks ascending into fw[pacc + k]
    (`esb_score_kernel` and `esb_fold_kernel`'s words)."""
    var lo = n
    var hi = 0
    for i in range(n):
        if Int(ld(fid, i)) == f:
            if i < lo:
                lo = i
            hi = i + 1
    var span = 0
    if hi > 0:
        span = hi - lo
    else:
        lo = 0
    fill(fw, pacc, a_n, Float32(0))
    for b in range(esb_blocks(span)):
        for k in range(a_n):
            st(fw, pacc + k, fa(ld(fw, pacc + k), esb_part(x, y, fid, d, f, lo, span, b, fw, pb + k * (d + 1))))


@always_inline
def t_enet_gram_cd(t: Team, fw: FP, gg: Int, q: Int, qw: Int, w: Int, d: Int, ynorm2: Float32,
                   l1: Float32, l2: Float32, max_iter: Int, tol: Float32, positive: Bool = False,
                   random: Bool = False, seed: Int = 0, call: Int = 0) -> Int:
    """`enet_gram_cd` on the team. Coordinate j is updated by thread
    j % nt, which owns w[j] and Qw[k] for k = tid, tid + nt, ...; it
    publishes (new w_j, old w_j) through a broadcast slot (double buffered
    by the barrier count) and every thread applies the Qw update to the
    entries it owns. The statements per word are the serial loop's; the
    convergence test reads the same broadcast words in every thread, so the
    sweep count is uniform. The gap runs on the lead after a barrier. A team
    of one runs `enet_gram_cd`. THE ONE BODY: solver/impl/cd_gram_rows.mojo
    `gram_cd_team` at T = 1 (these statements, statement for statement)."""
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C18_RESIDUAL_NEXT (unqualified opt-in arm, neutral) deleted 2026-11-15 by lane/expdel2-09-base (non-owner; owner lane/expdel2-06-base); code recoverable at 60ab6074d0.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C18_RESIDUAL_NEXT.expdel2-09-base.patch; record in docs/TOMBSTONES.md.
    # lane w689 (selection='random'): the drawing instantiation, chosen once per descent (every thread of the team reads
    # the same `random`, so the whole team takes the same body)
    if random:
        return gram_cd_team[1, True](t, fw, gg, q, qw, w, 0, d, 1, ynorm2, l1, l2, max_iter, tol, positive, 0, seed,
                                     call)
    return gram_cd_team[1](t, fw, gg, q, qw, w, 0, d, 1, ynorm2, l1, l2, max_iter, tol, positive, 0)
