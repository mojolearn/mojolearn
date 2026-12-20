# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BayesianRidge and ARDRegression (lane/algos-linear, 2026-09-27).

Reference: scikit-learn `sklearn/linear_model/_bayes.py`:
  * `BayesianRidge.fit` / `_update_coef_`: the evidence iteration
    gamma = sum(alpha ev / (lambda + alpha ev)), lambda = (gamma + 2 l1) /
    (|w|^2 + 2 l2), alpha = (n - gamma + 2 a1) / (sse + 2 a2), stopping on
    sum|w_old - w| < tol, then one last coefficient update. Theirs takes the
    SVD of X; here the eigenpairs of the centered Gram X'X come from the
    executor eigh op (x_decomp/eigh_ops.mojo `eigh_op_dense`, the
    round-robin Jacobi; its host twin `eigh_op_dense_host` on the host
    column; lane n9b-device-svd-qr, was the team's cyclic `jacobi_eig`),
    ev = S^2, and
    w = V diag(1 / (ev + lambda/alpha)) V' X'y.
  * `ARDRegression.fit` / `_update_sigma`: sigma = inv(diag(lambda_keep) +
    alpha X_keep'X_keep) by Cholesky (theirs pinvh; the Woodbury branch for
    n < d is the same matrix), coef_keep = alpha sigma X_keep'y, pruning at
    lambda >= threshold_lambda, and the final sigma/coef update.
Centering (fit_intercept) is their `_preprocess_data`: column means and the
target mean, rows ascending. float32 throughout.
"""
from core.classical_fast_nvamd import CF_X_LINEAR_GRAM_SSE
from x_decomp.ops import (
    FP, IP, fa, fs, fm, fd, fmad, fabs, fmax, fsqrt, flog, ld, st, ldi, sti, i2f, fill, copy,
    cholesky, chol_solve, centered_gram, centered_xty, mean_of,
    add_acc, axpy_acc, axpy_centered,
)
from x_linear.bayes_words import bayes_score_at, ard_score_at
from std.sys.info import is_gpu
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from x_linear.team import Team
from x_linear.tops import fold_parts, fold_blocks, fold_fa_blocked, FOLD_BLOCK, upper_cell, t_col_means, t_centered_gram, t_centered_xty, t_sum, t_mean, fold_sq, chain_cfmad, t_cholesky


def _center(x: FP, y: FP, n: Int, d: Int, fi: Bool, fw: FP, xm: Int, iw: IP) -> Float32:
    if fi:
        fill(fw, xm, d, Float32(0))
        for i in range(n):
            add_acc(fw, xm, x, i * d, d)
        for j in range(d):
            st(fw, xm + j, fd(ld(fw, xm + j), i2f(n)))
        return mean_of(y, n)
    fill(fw, xm, d, Float32(0))
    return Float32(0)


# ------------------------------------------------ the blocked order (lane/neural-pass97 order)
@always_inline
def _sse_part(rb: FP, y: FP, n: Int, sw: Bool, lo: Int, cnt: Int) -> Float32:
    """The squared-residual sum (weighted with sw) of rows [lo, lo + cnt) from zero."""
    var acc = Float32(0)
    for i in range(lo, lo + cnt):
        var r = ld(rb, i)
        acc = fmad(fm(ld(y, n + i), r), r, acc) if sw else fmad(r, r, acc)
    return acc


def _sse_blocked(rb: FP, y: FP, n: Int, sw: Bool) -> Float32:
    """The squared-residual sum in the blocked order: FOLD_BLOCK rows from
    zero, the partials folded blocks ascending."""
    var acc = Float32(0)
    var lo = 0
    while lo < n:
        acc = fa(acc, _sse_part(rb, y, n, sw, lo, min(FOLD_BLOCK, n - lo)))
        lo += FOLD_BLOCK
    return acc


def _intercept(d: Int, fw: FP, xm: Int, ym: Float32, coef: FP, coff: Int) -> Float32:
    var acc = Float32(0)
    for j in range(d):
        acc = fmad(ld(fw, xm + j), ld(coef, coff + j), acc)
    return fs(ym, acc)


# lane fast-2-classical (2026-12-02): `or CF_X_LINEAR_GRAM_SSE` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime X_LINEAR_GRAM_SSE = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_X_LINEAR_GRAM_SSE
#: |error| <= mag * 2^-12 must stay <= 2^-8 * sse: mag * 2^-4 <= sse
comptime GRAM_SSE_TRUST = Float32(0.0625)


def _t_sse_delta(t: Team, fw: FP, gg: Int, xty: Int, res: FP, w0: Int, d: Int, s0: Float32) -> Float32:
    """s0 + dw'(G (w + w0) - 2 q) on the team (G intact at gg, q at xty, w in
    res, w0 at fw[w0, w0 + d)): thread j's term dw_j ((G (w + w0))_j - 2 q_j)
    in team row 0 and its magnitude |dw_j| (sum_k |G_jk| |w_k + w0_k| + 2 |q_j|)
    in row 1, the lead's sums. Returns -1 when the bound says untrusted."""
    var pr = t.row(0)
    var pm = t.row(1)
    for j in range(t.tid, d, t.nt):
        var dw = fs(ld(res, j), ld(fw, w0 + j))
        var c = Float32(0)
        var m = Float32(0)
        if dw != 0:
            var g = Float32(0)
            var ga = Float32(0)
            for k in range(d):
                var gjk = ld(fw, gg + j * d + k)
                var ws = fa(ld(res, k), ld(fw, w0 + k))
                g = fmad(gjk, ws, g)
                ga = fmad(fabs(gjk), fabs(ws), ga)
            var q = ld(fw, xty + j)
            c = fm(dw, fs(g, fm(Float32(2), q)))
            m = fm(fabs(dw), fa(ga, fm(Float32(2), fabs(q))))
        st(pr, j, c)
        st(pm, j, m)
    t.sync()
    var s = Float32(-1)
    if t.lead():
        var acc = Float32(0)
        var mag = Float32(0)
        for j in range(d):
            acc = fa(acc, ld(pr, j))
            mag = fa(mag, ld(pm, j))
        var v = fa(s0, acc)
        if fm(mag, GRAM_SSE_TRUST) <= v:
            s = v
    return t.bcast(s)


def _var(y: FP, n: Int) -> Float32:
    var m = mean_of(y, n)
    var acc = Float32(0)
    for i in range(n):
        var r = fs(ld(y, i), m)
        acc = fmad(r, r, acc)
    return fd(acc, i2f(n))


def bayes_ymean(y: FP, n: Int, fi: Bool) -> Float32:
    """BayesianRidge's target mean (0 without an intercept) in the blocked
    order: FOLD_BLOCK rows from zero, the partials folded blocks ascending
    (the grid driver folds the same partials, x_linear/device.mojo)."""
    if not fi:
        return Float32(0)
    return fd(fold_fa_blocked(y, 0, 1, n), i2f(n))


# the weighted statistics' row-block partials (cgr-linear): w at y + n,
# each from zero over rows [lo, lo + cnt) ascending
@always_inline
def bayes_wy_part(y: FP, n: Int, lo: Int, cnt: Int) -> Float32:
    """sum w_i y_i."""
    var acc = Float32(0)
    for i in range(lo, lo + cnt):
        acc = fmad(ld(y, n + i), ld(y, i), acc)
    return acc


@always_inline
def bayes_wx_part(x: FP, y: FP, n: Int, d: Int, j: Int, lo: Int, cnt: Int) -> Float32:
    """sum w_i x_ij."""
    var acc = Float32(0)
    for i in range(lo, lo + cnt):
        acc = fmad(ld(y, n + i), ld(x, i * d + j), acc)
    return acc


@always_inline
def bayes_wgram_part(x: FP, y: FP, n: Int, d: Int, fw: FP, j: Int, k: Int, lo: Int, cnt: Int) -> Float32:
    """sum (w_i (x_ij - xm_j)) (x_ik - xm_k), the means at fw[0, d)."""
    var mj = ld(fw, j)
    var mk = ld(fw, k)
    var acc = Float32(0)
    for i in range(lo, lo + cnt):
        acc = fmad(fm(ld(y, n + i), fs(ld(x, i * d + j), mj)), fs(ld(x, i * d + k), mk), acc)
    return acc


@always_inline
def bayes_wxty_part(x: FP, y: FP, n: Int, d: Int, fw: FP, j: Int, ym: Float32, lo: Int, cnt: Int) -> Float32:
    """sum (y_i - ym) (w_i (x_ij - xm_j))."""
    var mj = ld(fw, j)
    var acc = Float32(0)
    for i in range(lo, lo + cnt):
        acc = fmad(fs(ld(y, i), ym), fm(ld(y, n + i), fs(ld(x, i * d + j), mj)), acc)
    return acc


@always_inline
def bayes_wvar_part(y: FP, n: Int, m: Float32, lo: Int, cnt: Int) -> Float32:
    """sum w_i (y_i - m)^2."""
    var acc = Float32(0)
    for i in range(lo, lo + cnt):
        var r = fs(ld(y, i), m)
        acc = fmad(fm(ld(y, n + i), r), r, acc)
    return acc


@always_inline
def bayes_yvar_part(y: FP, m: Float32, lo: Int, cnt: Int) -> Float32:
    """sum (y_i - m)^2 over rows [lo, lo + cnt) from zero, rows ascending."""
    var acc = Float32(0)
    for i in range(lo, lo + cnt):
        var r = fs(ld(y, i), m)
        acc = fmad(r, r, acc)
    return acc


def bayes_yvar(y: FP, n: Int) -> Float32:
    """`_var` (the starting alpha's target variance) in the blocked order:
    the blocked mean, each block's squared deviations from zero, the
    partials folded blocks ascending."""
    var m = fd(fold_fa_blocked(y, 0, 1, n), i2f(n))
    var acc = Float32(0)
    var lo = 0
    while lo < n:
        acc = fa(acc, bayes_yvar_part(y, m, lo, min(FOLD_BLOCK, n - lo)))
        lo += FOLD_BLOCK
    return fd(acc, i2f(n))


#: The one refusal of an unconverged eigendecomposition of BayesianRidge's
#: centered Gram (the executor eigh op's status word, or its host twin's
#: unconverged count). Lane m3-linalg-and-housekeeping (2026-11-09): Apple
#: raised (its Metal witness was withheld, then the witness abort) while
#: NVIDIA, AMD and the host column went on with the unconverged answer; now
#: every column raises this text.
comptime BAYES_EIGH_REFUSAL = (
    "mojolearn BayesianRidge: the eigendecomposition of the centered Gram matrix did not converge (or met a NaN);"
    " an unconverged fit is refused, not returned"
)


#: Null-direction floor (FAST lane/apple-fast-bayesq, then every vendor,
#: every mode and the host column in lane/fix-bayes-null, 2026-10-03):
#: `bayes_eig_prep` drops the eigen-directions of the centered Gram below the
#: float32 noise floor d * eps * max ev (ev and V'X'y set to 0). The float32
#: Gram + Jacobi resolves eigenvalues only to about eps * max ev: on istella
#: (35 of 220 directions below 1e-12 max ev in float64: 19 constant columns
#: plus exact collinearities) the null directions came back as noise
#: eigenvalues of a few units with noise V'X'y, so z_k = vty_k / (ev_k +
#: lam/alpha) was huge there; the evidence iteration drove lambda to 1e-8 and
#: held-out r2 was -4.2e4 IDENTICAL, -3.2e4 FAST (scikit-learn float64:
#: 0.3287). See docs/apple-fast/notes/bayesq.md@d1c4050591. One code path: the device
#: team kernel and the host column (nt = 1) both run it, same order.


def bayes_eig_prep(t: Team, fw: FP, fp: FP, d: Int, yvar: Float32) -> Tuple[Float32, Float32]:
    """The d x d half of the prep after the eigendecomposition of G (no row
    passes): fw holds diag(w) at G's place and V (eigenvector j in column
    j) at vv, as `bayes_eig_place` leaves the executor eigh op's answer;
    the lead's eigenvalues and V'X'y, the starting alpha (the lead's, from
    yvar, when alpha_init is none) and lambda."""
    var gg = d
    var xty = gg + d * d
    var vv = xty + d
    var vty = vv + d * d
    var old = vty + d
    var tmp = old + d
    var alpha = ld(fp, 5)
    # TOMBSTONE: the team's cyclic Jacobi of G here (`t_jacobi_eig(t, fw, gg, fw, vv, d, 60)`) deleted 2026-11-09 by
    # lane n9b-device-svd-qr; code recoverable at 5b5490960d. Restore: git apply experiments/removed/N9B_BAYES_EIGH.patch
    if t.lead():
        for j in range(d):
            var ev = ld(fw, gg + j * d + j)
            st(fw, tmp + j, fmax(Float32(0), ev))
            var acc = Float32(0)
            for k in range(d):
                acc = fmad(ld(fw, vv + k * d + j), ld(fw, xty + k), acc)
            st(fw, vty + j, acc)
        # eigenvalues below the float32 noise floor (d eps max ev, the
        # pinv/matrix_rank cut) are null directions: ev 0 and V'X'y 0, so
        # z_k = 0 at every lam/alpha and gamma takes nothing from them
        var emax = Float32(0)
        for j in range(d):
            emax = fmax(emax, ld(fw, tmp + j))
        var tau = fm(fm(emax, i2f(d)), Float32(1.1920929e-07))
        for j in range(d):
            if ld(fw, tmp + j) <= tau:
                st(fw, tmp + j, Float32(0))
                st(fw, vty + j, Float32(0))
        if alpha < 0:
            alpha = fd(Float32(1), fa(yvar, Float32(1.1920929e-07)))
    alpha = t.bcast(alpha, 2)
    var lam = ld(fp, 6)
    if lam < 0:
        lam = Float32(1)
    return (alpha, lam)


def bayes_prep(t: Team, x: FP, y: FP, n: Int, d: Int, ip: IP, fp: FP, res: FP, fw: FP, iw: IP) -> Tuple[Float32, Float32, Float32]:
    """ip: [max_iter, fit_intercept, sample_weight]; fp: [tol, alpha_1, alpha_2, lambda_1,
    lambda_2, alpha_init (<0: none), lambda_init (<0: none)].
    With sample_weight, y = targets n | weights n: weighted centering, the
    sqrt(w)-rescaled Gram, X'y and sse, the weighted variance and sum(w) in
    the alpha update (theirs, sw_sum).
    res: coef d, intercept, alpha_, lambda_, n_iter.
    fw: xm d | G d*d | xty d | V d*d | vty d | old d | tmp d, then at
    3d^2 + 5d the host's sse scratch n (lane linear-cpu).
    The host column's row passes (the device's are the grid driver's,
    x_linear/device.mojo); returns (yvar, ym, wsum). The eigendecomposition
    of G and `bayes_eig_prep` follow in the caller (x_linear/bayes_host.mojo
    `bayes_ridge_fit`)."""
    var max_iter = ldi(ip, 0)
    var fi = ldi(ip, 1) != 0
    var tol = ld(fp, 0)
    var a1 = ld(fp, 1)
    var a2 = ld(fp, 2)
    var l1 = ld(fp, 3)
    var l2 = ld(fp, 4)
    var xm = 0
    var gg = d
    var xty = gg + d * d
    var vv = xty + d
    var vty = vv + d * d
    var old = vty + d
    var tmp = old + d
    var sw = ldi(ip, 2) != 0
    var wsum = i2f(n)
    var ym = Float32(0)
    var wyvar = Float32(0)
    # TOMBSTONE: the device team's row passes here (`comptime if is_gpu()`: dead since cgr-linear moved every
    # device BayesianRidge onto the grid driver, x_linear/device.mojo) deleted 2026-11-09 by lane n9b-device-svd-qr;
    # code recoverable at 5b5490960d. Restore: git apply experiments/removed/N9B_BAYES_EIGH.patch
    # the host's row passes: one pass per statistic, vector accumulators
    if sw:
        # cgr-linear: the weighted statistics in the blocked order (each
        # FOLD_BLOCK rows from zero, the blocks folded ascending), the
        # order the grid driver folds them (x_linear/device.mojo)
        wsum = fold_fa_blocked(y, n, 1, n)
        var scr = List[Float32](length=d * d + d, fill=Float32(0))
        var sp = FP(unsafe_from_address=Int(scr.unsafe_ptr()))
        var ywm = Float32(0)
        fill(fw, xm, d, Float32(0))
        var lo = 0
        while lo < n:
            var hi = min(lo + FOLD_BLOCK, n)
            ywm = fa(ywm, bayes_wy_part(y, n, lo, hi - lo))
            if fi:
                fill(sp, 0, d, Float32(0))
                for i in range(lo, hi):
                    axpy_acc(sp, 0, ld(y, n + i), x, i * d, d)
                add_acc(fw, xm, sp, 0, d)
            lo = hi
        ywm = fd(ywm, wsum)
        if fi:
            ym = ywm
            for j in range(d):
                st(fw, xm + j, fd(ld(fw, xm + j), wsum))
        fill(fw, gg, d * d, Float32(0))
        fill(fw, xty, d, Float32(0))
        lo = 0
        while lo < n:
            var hi = min(lo + FOLD_BLOCK, n)
            fill(sp, 0, d * d + d, Float32(0))
            for i in range(lo, hi):
                var wi = ld(y, n + i)
                for j in range(d):
                    var a = fm(wi, fs(ld(x, i * d + j), ld(fw, xm + j)))
                    axpy_centered(sp, j * d + j, a, x, i * d + j, fw, xm + j, d - j)
                axpy_centered[True](sp, d * d, fs(ld(y, i), ym), x, i * d, fw, xm, d, wi)
            add_acc(fw, gg, sp, 0, d * d)
            add_acc(fw, xty, sp, d * d, d)
            lo = hi
        _ = scr^  # read and written through their addresses above (Mojo frees a List at its last named use)
        for j in range(d):
            for k in range(j + 1, d):
                st(fw, gg + k * d + j, ld(fw, gg + j * d + k))
        if ld(fp, 5) < 0:
            # np.average((y - y_mean) ** 2, weights=sample_weight), blocked
            var acc = Float32(0)
            lo = 0
            while lo < n:
                acc = fa(acc, bayes_wvar_part(y, n, ywm, lo, min(FOLD_BLOCK, n - lo)))
                lo += FOLD_BLOCK
            wyvar = fd(acc, wsum)
    else:
        _ = _center(x, y, n, d, fi, fw, xm, iw)
        ym = bayes_ymean(y, n, fi)
        centered_gram(x, n, d, fw, xm, fw, gg)
        var yc = ym
        # X'y on centered data
        fill(fw, xty, d, Float32(0))
        for i in range(n):
            var b = fs(ld(y, i), yc)
            axpy_centered(fw, xty, b, x, i * d, fw, xm, d)
    var yvar = Float32(0)
    if t.lead() and ld(fp, 5) < 0:
        if sw:
            yvar = wyvar
        else:
            yvar = bayes_yvar(y, n)
    return (yvar, ym, wsum)


def bayes_eig_place(t: Team, fw: FP, w: FP, v: FP, d: Int):
    """The eigh op's answer into the prep's layout: G's place = diag(w) (w
    ascending, the op's order), V's place = v (eigenvector j in column j).
    Copies across the team, then a team barrier."""
    var gg = d
    var vv = gg + d * d + d
    for c in range(t.tid, d * d, t.nt):
        var i = c // d
        st(fw, gg + c, ld(w, i) if c == i * d + i else Float32(0))
        st(fw, vv + c, ld(v, c))
    t.sync()


@always_inline
def bayes_coef_one(fw: FP, d: Int, j: Int, ratio: Float32) -> Float32:
    """coef_j = sum_k V_jk vty_k / (ev_k+ + ratio), k ascending."""
    var vv = d + d * d + d
    var vty = vv + d * d
    var tmp = vty + 2 * d
    var acc = Float32(0)
    for k in range(d):
        acc = fmad(ld(fw, vv + j * d + k), fd(ld(fw, vty + k), fa(ld(fw, tmp + k), ratio)), acc)
    return acc


def bayes_coef(fw: FP, res: FP, d: Int, lam: Float32, alpha: Float32):
    """coef = V diag(1/(ev + lam/alpha)) V' X'y (the lead's); the grid driver
    runs `bayes_coef_one` a thread a coefficient."""
    var ratio = fd(lam, alpha)
    for j in range(d):
        st(res, j, bayes_coef_one(fw, d, j, ratio))


#: log(2 pi) in float32 (scikit-learn's `_log_marginal_likelihood` constant)
comptime LOG_2PI = Float32(1.8378770664093453)


@always_inline
def bayes_score(fw: FP, res: FP, d: Int, fp: FP, lam: Float32, alpha: Float32, sse: Float32, wsum: Float32) -> Float32:
    """scikit-learn's BayesianRidge `_log_marginal_likelihood` (compute_score; lane w520-s1a) at (lambda, alpha), the
    coefficients in res[0:d] and their sse: logdet sigma = -sum_k log(lambda + alpha ev_k) over the clamped
    eigenvalues the iterations use (an eigenvalue scikit-learn pads with zero for n < d is a zero here too), O(d)."""
    var a1 = ld(fp, 1)
    var a2 = ld(fp, 2)
    var l1 = ld(fp, 3)
    var l2 = ld(fp, 4)
    var tmp = d + d * d + d + d * d + d + d
    var logdet = Float32(0)
    var wn = Float32(0)
    for k in range(d):
        logdet = fs(logdet, flog(fa(lam, fm(alpha, ld(fw, tmp + k)))))
    for j in range(d):
        wn = fmad(ld(res, j), ld(res, j), wn)
    var s = fs(fm(l1, flog(lam)), fm(l2, lam))
    s = fa(s, fs(fm(a1, flog(alpha)), fm(a2, alpha)))
    var inner = fa(fm(i2f(d), flog(lam)), fm(wsum, flog(alpha)))
    inner = fs(inner, fm(alpha, sse))
    inner = fs(inner, fm(lam, wn))
    inner = fa(inner, logdet)
    inner = fs(inner, fm(wsum, LOG_2PI))
    return fa(s, fm(Float32(0.5), inner))


def bayes_score_final(fw: FP, res: FP, d: Int, fp: FP, lam: Float32, alpha: Float32, sse: Float32, wsum: Float32,
                      iters: Int):
    """compute_score's last entry (scikit-learn's score after the loop's final coefficient update), at index iters
    of the scores (the lead's; the caller ran the one residual pass of the final coefficients for `sse`)."""
    if ld(fp, 7) != Float32(0):
        st(res, bayes_score_at(d) + iters, bayes_score(fw, res, d, fp, lam, alpha, sse, wsum))


def bayes_step(fw: FP, res: FP, d: Int, fp: FP, lam_in: Float32, alpha_in: Float32, sse: Float32, wsum: Float32,
               it: Int) -> Tuple[Float32, Float32, Int]:
    """One iteration's lead update from its sse: (lambda, alpha, stop); on a
    stop the final coefficients are written (their post-loop update). With
    compute_score (fp[7], lane w520-s1a) the iteration's score at its
    lambda, alpha and coefficients first (scikit-learn's order)."""
    if ld(fp, 7) != Float32(0):
        st(res, bayes_score_at(d) + it, bayes_score(fw, res, d, fp, lam_in, alpha_in, sse, wsum))
    var tol = ld(fp, 0)
    var a1 = ld(fp, 1)
    var a2 = ld(fp, 2)
    var l1 = ld(fp, 3)
    var l2 = ld(fp, 4)
    var old = d + d * d + d + d * d + d
    var tmp = old + d
    var lam = lam_in
    var alpha = alpha_in
    var stop = 0
    var gamma = Float32(0)
    for k in range(d):
        var aev = fm(alpha, ld(fw, tmp + k))
        gamma = fa(gamma, fd(aev, fa(lam, aev)))
    var wn = Float32(0)
    for j in range(d):
        wn = fmad(ld(res, j), ld(res, j), wn)
    lam = fd(fa(gamma, fm(Float32(2), l1)), fa(wn, fm(Float32(2), l2)))
    alpha = fd(fa(fs(wsum, gamma), fm(Float32(2), a1)), fa(sse, fm(Float32(2), a2)))
    if it != 0:
        var delta = Float32(0)
        for j in range(d):
            delta = fa(delta, fabs(fs(ld(fw, old + j), ld(res, j))))
        if delta < tol:
            # their loop breaks here and the update below the loop runs
            bayes_coef(fw, res, d, lam, alpha)
            stop = 1
    if stop == 0:
        copy(fw, old, res, 0, d)
    return (lam, alpha, stop)


def bayes_finish(fw: FP, res: FP, d: Int, fi: Bool, ym: Float32, alpha: Float32, lam: Float32, iters: Int):
    st(res, d, _intercept(d, fw, 0, ym, res, 0) if fi else Float32(0))
    st(res, d + 1, alpha)
    st(res, d + 2, lam)
    st(res, d + 3, i2f(iters))


# ------------------------------------------------ the posterior words (lane mf-iterimp2, 2026-11-23)
# scikit-learn publishes sigma_ and X_offset_ after every fit and its
# predict(return_std=True) reads them (`_bayes.py` predict:
# sqrt(sum((X - X_offset_) @ sigma_ * (X - X_offset_), axis=1) + 1 / alpha_)).
# BayesianRidge keeps the factor (V, ev) its fit holds and answers from it
# (sigma_ = V diag(1 / (alpha_ ev + lambda_)) V' is formed only when read);
# ARDRegression keeps the sigma its fit holds. Every cell is independent
# (one word each): the host splits them across its workers, the device
# across one block's threads; the words do not depend on the split. Layout:
# x_linear/bayes_words.mojo.


@always_inline
def bayes_posterior_cell(fw: FP, res: FP, d: Int, fi: Bool, c: Int):
    """Cell c of [V (d*d) | ev (d) | X_offset_ (d)] after `bayes_finish`, at
    res[d + 4 + c]: the eigenvectors (eigenvector m in column m) and the
    clamped eigenvalues `bayes_eig_prep` kept, as the fit holds them (a
    copy), and the column means (fw[0, d)), zeros without an intercept."""
    var vv = d + d * d + d
    var tmp = vv + d * d + 2 * d
    if c < d * d:
        st(res, d + 4 + c, ld(fw, vv + c))
    elif c < d * d + d:
        st(res, d + 4 + c, ld(fw, tmp + c - d * d))
    else:
        var j = c - d * d - d
        st(res, d + 4 + c, ld(fw, j) if fi else Float32(0))


@always_inline
def bayes_sigma_cell(v: FP, ev: FP, d: Int, alpha: Float32, lam: Float32, c: Int) -> Float32:
    """sigma_[j, k] (c = j * d + k) = sum_m V[j, m] V[k, m] / (alpha_ ev_m +
    lambda_), m ascending: scikit-learn's posterior covariance from the
    factor, for the public attribute's first read."""
    var j = c // d
    var k = c - j * d
    var acc = Float32(0)
    for m in range(d):
        var den = fmad(alpha, ld(ev, m), lam)
        acc = fa(acc, fd(fm(ld(v, j * d + m), ld(v, k * d + m)), den))
    return acc


@always_inline
def bayes_factor_std_row(x: FP, i: Int, d: Int, v: FP, ev: FP, offset: FP, alpha: Float32,
                         lam: Float32) -> Float32:
    """BayesianRidge's row i predictive standard deviation from the factor,
    never forming sigma_: xc = X[i] - X_offset_, t_m = sum_j V[j, m] xc_j
    (j ascending), sqrt(sum_m t_m^2 / (alpha_ ev_m + lambda_) + 1 / alpha_)
    (m ascending). The one body of the host workers and the device threads."""
    var s = Float32(0)
    for m in range(d):
        var t = Float32(0)
        for j in range(d):
            t = fmad(ld(v, j * d + m), fs(ld(x, i * d + j), ld(offset, j)), t)
        s = fa(s, fd(fm(t, t), fmad(alpha, ld(ev, m), lam)))
    return fsqrt(fa(s, fd(Float32(1), alpha)))


@always_inline
def ard_kept_count(iw: IP, d: Int) -> Int:
    """dk: the features the last sigma kept (iw's keep flags, `ard_update`)."""
    var dk = 0
    for j in range(d):
        dk += ldi(iw, j)
    return dk


@always_inline
def ard_posterior_cell(fw: FP, iw: IP, res: FP, d: Int, dk: Int, fi: Bool, c: Int):
    """Cell c of [dk | X_offset_ (d) | sigma_ (dk*dk)] after `ard_finish`,
    at res[2d + 3 + c]: the kept count, the column means (zeros without an
    intercept) and the last sigma over the kept features, as `ard_layout`
    holds it (dk x dk, kept features ascending; none when nothing is kept)."""
    var o = ard_layout(d)
    if c == 0:
        st(res, 2 * d + 3, i2f(dk))
    elif c <= d:
        st(res, 2 * d + 3 + c, ld(fw, c - 1) if fi else Float32(0))
    else:
        st(res, 2 * d + 3 + c, ld(fw, o[4] + c - d - 1))


@always_inline
def ard_std_row(x: FP, i: Int, d: Int, sigma: FP, dk: Int, offset: FP, cols: IP, has_cols: Bool,
                  alpha: Float32) -> Float32:
    """ARDRegression's row i predictive standard deviation (scikit-learn
    `_bayes.py` predict(return_std=True)) from its sigma_: xc = (X[i] -
    X_offset_)[cols] (every column when not `has_cols`), t_k = sum_j xc_j
    sigma_[j, k] (j ascending), sqrt(sum_k t_k xc_k + 1 / alpha_) (k
    ascending)."""
    var s = Float32(0)
    for k in range(dk):
        var ck = ldi(cols, k) if has_cols else k
        var xk = fs(ld(x, i * d + ck), ld(offset, ck))
        var t = Float32(0)
        for j in range(dk):
            var cj = ldi(cols, j) if has_cols else j
            t = fmad(fs(ld(x, i * d + cj), ld(offset, cj)), ld(sigma, j * dk + k), t)
        s = fmad(t, xk, s)
    return fsqrt(fa(s, fd(Float32(1), alpha)))

#: QUALITY FIX (lane apple-fast-q-reg, 2026-10-04), the FAST default on every
#: vendor. Audit
#: (board-quality-audit-2026-10-04, M3 0.8.34): ard istella r2 -0.1387
#: (FAST) / -0.1249 (IDENTICAL) vs scikit-learn 0.3274; taxi (11 features)
#: equal. Cause: `_ard_sigma` factors diag(lambda) + alpha G in float32 as
#: it stands and ignores `cholesky`'s False (`_ = cholesky(...)` below):
#: Istella's 220 columns span many orders of magnitude, so a pivot goes
#: non-positive, the factor is left half-written and sigma and the
#: coefficients are garbage (worse than the mean). scikit-learn takes pinvh
#: of the same matrix. Here, FAST: the matrix is equilibrated to unit
#: diagonal (A~ = S A S, S = diag(1 / sqrt(A_jj)), recomputed from G and
#: lambda), factored, and on a non-positive pivot refactored with a ridge
#: of dk * eps32 on A~'s diagonal (x10 a retry, ARD_EQ_TRIES); sigma =
#: S inv(A~) S. Same team split as before; no host step.
#: OUTCOME (M3 afc_ab_def, full board size, 1 run per arm, 2026-10-04, tag
#: rab5-ard): ard istella r2 0.2826 -> 0.3270 (scikit-learn 0.3274) BUT
#: 67.2 -> 1348.1 ms. KEPT for correctness; the speed fix is owed in lane
#: apple-fast-general-speed.
#: IDENTICAL TOO (lane quality-fix-identical, 2026-10-15): the same audit
#: holds for identical on NVIDIA, AMD and Apple (r2 -0.1249 vs 0.3274;
#: quality-vs-opponent-20261015), so the equilibrated sigma is now the rule
#: in every mode, on every vendor and in the host column (the device driver
#: x_linear/ard_grid.mojo and the host `ard_fit` both reach it through
#: `_t_ard_sigma`). Bits change for every ARD fit in identical, on all
#: columns together.
# TOMBSTONE: MOJOLEARN_ARD_SIGMA_QOLD (unmeasured old path, EXP:2124 owed, no A/B recorded) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 085dcde095.
# Restore: git apply experiments/removed/MOJOLEARN_ARD_SIGMA_QOLD.patch; record in docs/TOMBSTONES.md.
comptime ARD_EQ_TRIES = 8


@always_inline
def _ard_eq_scale(fw: FP, gg: Int, lamo: Int, alpha: Float32, d: Int, j: Int) -> Float32:
    """1 / sqrt(alpha G_jj + lambda_j): feature j's equilibration factor."""
    return fd(Float32(1), fsqrt(fa(fm(alpha, ld(fw, gg + j * d + j)), ld(fw, lamo + j))))


@always_inline
def _ard_eq_row(fw: FP, gg: Int, aa: Int, lamo: Int, alpha: Float32, iw: IP, keep: Int, d: Int, dk: Int,
                a: Int, ridge: Float32):
    """Row a of the equilibrated A~ (+ ridge on its diagonal)."""
    var ja = ldi(iw, keep + d + a)
    var sa = _ard_eq_scale(fw, gg, lamo, alpha, d, ja)
    for b in range(dk):
        var jb = ldi(iw, keep + d + b)
        var v = fm(alpha, ld(fw, gg + ja * d + jb))
        if a == b:
            v = fa(v, ld(fw, lamo + ja))
        v = fm(fm(v, sa), _ard_eq_scale(fw, gg, lamo, alpha, d, jb))
        if a == b:
            v = fa(v, ridge)
        st(fw, aa + a * dk + b, v)


@always_inline
def _ard_eq_col(fw: FP, gg: Int, aa: Int, sg: Int, lamo: Int, alpha: Float32, iw: IP, keep: Int, d: Int,
                dk: Int, c: Int):
    """Column c of sigma = S inv(A~) S from the factor of A~."""
    for r in range(dk):
        st(fw, sg + c * dk + r, Float32(1) if r == c else Float32(0))
    chol_solve(fw, aa, dk, fw, sg + c * dk)
    var sc = _ard_eq_scale(fw, gg, lamo, alpha, d, ldi(iw, keep + d + c))
    for r in range(dk):
        var sr = _ard_eq_scale(fw, gg, lamo, alpha, d, ldi(iw, keep + d + r))
        st(fw, sg + c * dk + r, fm(fm(ld(fw, sg + c * dk + r), sr), sc))


@always_inline
def _ard_eq_next_ridge(ridge: Float32, dk: Int) -> Float32:
    if ridge == Float32(0):
        return fm(Float32(1.1920929e-07), i2f(max(dk, 1)))
    return fm(ridge, Float32(10))


def _ard_sigma_eq(d: Int, fw: FP, gg: Int, aa: Int, sg: Int, lamo: Int, alpha: Float32, iw: IP, keep: Int) -> Int:
    """ARD_EQ's sigma on one thread. Returns dk."""
    var dk = 0
    for j in range(d):
        if ldi(iw, keep + j) != 0:
            sti(iw, keep + d + dk, j)
            dk += 1
    var ridge = Float32(0)
    for _ in range(ARD_EQ_TRIES):
        for a in range(dk):
            _ard_eq_row(fw, gg, aa, lamo, alpha, iw, keep, d, dk, a, ridge)
        if cholesky(fw, aa, dk):
            break
        ridge = _ard_eq_next_ridge(ridge, dk)
    for c in range(dk):
        _ard_eq_col(fw, gg, aa, sg, lamo, alpha, iw, keep, d, dk, c)
    return dk


def _t_ard_sigma_eq(t: Team, d: Int, fw: FP, gg: Int, aa: Int, sg: Int, lamo: Int, alpha: Float32, iw: IP,
                    keep: Int) -> Int:
    """ARD_EQ's sigma on the team: rows and columns split as in
    `_t_ard_sigma`; `t_cholesky`'s result is uniform, so is the retry."""
    var dk = 0
    if t.lead():
        for j in range(d):
            if ldi(iw, keep + j) != 0:
                sti(iw, keep + d + dk, j)
                dk += 1
    dk = t.bcast_int(dk, 0)
    var ridge = Float32(0)
    for _ in range(ARD_EQ_TRIES):
        for a in range(t.tid, dk, t.nt):
            _ard_eq_row(fw, gg, aa, lamo, alpha, iw, keep, d, dk, a, ridge)
        t.sync()
        if t_cholesky(t, fw, aa, dk):
            break
        ridge = _ard_eq_next_ridge(ridge, dk)
    for c in range(t.tid, dk, t.nt):
        _ard_eq_col(fw, gg, aa, sg, lamo, alpha, iw, keep, d, dk, c)
    t.sync()
    return dk


def _ard_sigma(d: Int, fw: FP, gg: Int, aa: Int, sg: Int, lamo: Int, alpha: Float32, iw: IP, keep: Int) -> Int:
    """sigma (dk x dk, over the kept features in ascending order) = inv(diag(lambda) + alpha G). Returns dk."""
    return _ard_sigma_eq(d, fw, gg, aa, sg, lamo, alpha, iw, keep)


comptime ARD_TEAM_MIN = 32


def _t_ard_sigma(t: Team, d: Int, fw: FP, gg: Int, aa: Int, sg: Int, lamo: Int, alpha: Float32, iw: IP, keep: Int) -> Int:
    """`_ard_sigma` on the team (lane/neural-pass86, 2026-10-01): the kept
    list on the lead, the rows of diag(lambda) + alpha G split across the
    team, the Cholesky by `t_cholesky`, then the dk columns of the inverse,
    each its own `chol_solve` reading only the factor, split across the team.
    Every word is `_ard_sigma`'s. On the device the whole of it ran on the
    lead thread every iteration (ARD at 220 features: about 57 ms an
    iteration on the M4's GPU)."""
    # TOMBSTONE: MOJOLEARN_X_LINEAR_ARD_LEAD (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at a33761f577.
    # Restore: git apply experiments/removed/MOJOLEARN_X_LINEAR_ARD_LEAD.patch; record in docs/TOMBSTONES.md.
    if t.nt <= 1:
        return _ard_sigma(d, fw, gg, aa, sg, lamo, alpha, iw, keep)
    if d >= ARD_TEAM_MIN:
        return _t_ard_sigma_eq(t, d, fw, gg, aa, sg, lamo, alpha, iw, keep)
    # below ARD_TEAM_MIN features the column barriers of `t_cholesky` cost
    # more than the lead's serial factor (ARD taxi, 11 features: 32.6 to
    # 36.7 ms on the L40S); the lead runs `_ard_sigma`, the same words
    var dk1 = 0
    if t.lead():
        dk1 = _ard_sigma(d, fw, gg, aa, sg, lamo, alpha, iw, keep)
    return t.bcast_int(dk1, 0)


def _t_ard_coef(t: Team, d: Int, dk: Int, fw: FP, sg: Int, xty: Int, alpha: Float32, iw: IP, keep: Int, res: FP):
    """`_ard_coef` with its dk outputs split across the team (each its own
    chain over b ascending); the same words."""
    if t.nt <= 1:
        _ard_coef(d, dk, fw, sg, xty, alpha, iw, keep, res)
        return
    for j in range(t.tid, d, t.nt):
        st(res, j, Float32(0))
    t.sync()
    for a in range(t.tid, dk, t.nt):
        var acc = Float32(0)
        for b in range(dk):
            acc = fmad(ld(fw, sg + b * dk + a), ld(fw, xty + ldi(iw, keep + d + b)), acc)
        st(res, ldi(iw, keep + d + a), fm(alpha, acc))
    t.sync()


def _ard_coef(d: Int, dk: Int, fw: FP, sg: Int, xty: Int, alpha: Float32, iw: IP, keep: Int, res: FP):
    fill(res, 0, d, Float32(0))
    for a in range(dk):
        var acc = Float32(0)
        for b in range(dk):
            acc = fmad(ld(fw, sg + b * dk + a), ld(fw, xty + ldi(iw, keep + d + b)), acc)
        st(res, ldi(iw, keep + d + a), fm(alpha, acc))


def ard_update(fw: FP, res: FP, iw: IP, d: Int, nf: Float32, dk: Int, sse: Float32, alpha_in: Float32,
               fp: FP, it: Int) -> Tuple[Float32, Int, Bool]:
    """One ARD iteration's lead update after its sse (nf = the row count):
    the lambdas, alpha, the pruning, the stop rule. Returns (alpha, stop,
    any_kept); the host loop and the grid driver (x_linear/ard_grid.mojo)
    run these statements."""
    var tol = ld(fp, 0)
    var a1 = ld(fp, 1)
    var a2 = ld(fp, 2)
    var l1 = ld(fp, 3)
    var l2 = ld(fp, 4)
    var thr = ld(fp, 5)
    var o = ard_layout(d)
    var sg = o[4]
    var lamo = o[5]
    var old = o[6]
    var keep = 0
    var stop = 0
    # compute_score (fp[6], lane w520-s1a): log det of this iteration's sigma, the covariance actually solved: the sigma
    # step factored A~ = S A S (+ the ridge `_ard_eq_next_ridge` added when a factor failed) as L L' and formed sigma =
    # S inv(L L') S, so log det sigma = 2 sum_a (log s_a - log L_aa) with the ridge inside L: read before the lambdas
    # move, O(dk)
    var scored = ld(fp, 6) != Float32(0)
    var logdet = Float32(0)
    if scored:
        var gg = o[1]
        var aa = o[3]
        for a in range(dk):
            var j = ldi(iw, keep + d + a)
            var sa = _ard_eq_scale(fw, gg, lamo, alpha_in, d, j)
            logdet = fa(logdet, fm(Float32(2), fs(flog(sa), flog(ld(fw, aa + a * dk + a)))))
    var gsum = Float32(0)
    for a in range(dk):
        var j = ldi(iw, keep + d + a)
        var gam = fs(Float32(1), fm(ld(fw, lamo + j), ld(fw, sg + a * dk + a)))
        gsum = fa(gsum, gam)
        var cj = ld(res, j)
        st(fw, lamo + j, fd(fa(gam, fm(Float32(2), l1)), fa(fm(cj, cj), fm(Float32(2), l2))))
    var alpha = fd(fa(fs(nf, gsum), fm(Float32(2), a1)), fa(sse, fm(Float32(2), a2)))
    var any_kept = False
    for j in range(d):
        var k = 1 if ld(fw, lamo + j) < thr else 0
        sti(iw, keep + j, k)
        if k == 0:
            st(res, j, Float32(0))
        else:
            any_kept = True
    if scored:
        # scikit-learn's ARD objective after the update and the pruning (its order): the new lambdas (every feature)
        # and alpha, the pruned coefficients, this iteration's sse and sigma
        var s = fs(fm(a1, flog(alpha)), fm(a2, alpha))
        var lam_terms = Float32(0)
        var log_lams = Float32(0)
        var quad = Float32(0)
        for j in range(d):
            var lj = ld(fw, lamo + j)
            var cj = ld(res, j)
            lam_terms = fa(lam_terms, fs(fm(l1, flog(lj)), fm(l2, lj)))
            log_lams = fa(log_lams, flog(lj))
            quad = fmad(fm(lj, cj), cj, quad)
        s = fa(lam_terms, s)
        s = fa(s, fm(Float32(0.5), fa(fa(logdet, fm(nf, flog(alpha))), log_lams)))
        s = fs(s, fm(Float32(0.5), fa(fm(alpha, sse), quad)))
        st(res, ard_score_at(d) + it, s)
    if it > 0:
        var delta = Float32(0)
        for j in range(d):
            delta = fa(delta, fabs(fs(ld(fw, old + j), ld(res, j))))
        if delta < tol:
            stop = 1
    if stop == 0:
        copy(fw, old, res, 0, d)
        if not any_kept:
            stop = 1
    return (alpha, stop, any_kept)


@always_inline
def ard_layout(d: Int) -> Array[Int, 8]:
    """fw: xm d | G d*d | xty d | A d*d | sigma d*d | lambda d | old d | sse scratch n."""
    var o = Array[Int, 8](fill=0)
    o[0] = 0
    o[1] = d
    o[2] = d + d * d
    o[3] = o[2] + d
    o[4] = o[3] + d * d
    o[5] = o[4] + d * d
    o[6] = o[5] + d
    o[7] = o[6] + d
    return o^


def ard_finish(fw: FP, res: FP, d: Int, fi: Bool, ym: Float32, alpha: Float32, any_kept: Bool, iters: Int):
    """The result words after the last sigma and coefficients."""
    var o = ard_layout(d)
    if not any_kept:
        fill(res, 0, d, Float32(0))
    st(res, d, _intercept(d, fw, 0, ym, res, 0) if fi else Float32(0))
    st(res, d + 1, alpha)
    copy(res, d + 2, fw, o[5], d)
    st(res, d + 2 + d, i2f(iters))
