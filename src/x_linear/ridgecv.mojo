# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RidgeCV with cv = k (lane/neural-pass91, 2026-10-01): the mean held-out
R^2 of every alpha over scikit-learn's KFold(k) (contiguous folds, the first
n % k one row longer, no shuffle), the scores their GridSearchCV ranks
(scoring None: Ridge.score, r2_score). The Python side takes the first best
alpha and refits Ridge on every row (their refit=True).

Per fold f, every value is one chain in a fixed order (the means and the
Gram / X'y cells compensated, `_two_sum`, since lane/gap-board-refusals), the same on the host
and on every device: the training means (rows ascending, the fold's rows
skipped), the centered Gram and X'y cells (fmad of the centered words, rows
ascending), the solve (G + alpha I by `cholesky` / `chol_solve`), the
held-out predictions (`row_dot` plus the intercept ym - xm.w) and the R^2,
float64 (`kf_score_word`); the fold scores are summed folds
ascending and divided by k. Without an intercept nothing is centered. The
fit itself: x_linear/ridgecv_host.mojo (the host column, its passes across
the cores) and x_linear/device.mojo `_ridge_kfold_grid`.
"""
from core.d64_words import D64, D64_INF, D64_NAN, D64_ONE, D64_ZERO, ddiv, dsub
from x_decomp.ops import FP, fa, fs, fm, fd, fmad, ld, st, i2f, cholesky, chol_solve, row_dot
from core.nan_canon import nan_f32  # the one float32 NaN word, a constant (never a run-time 0 / 0)
from x_linear.deviance import DEV_SQUARE, deviance_leaf, deviance_mean_leaf
from x_linear.ridge import chol_trusted, ridge_ff_solve
from x_metrics.tail import ld64
from x_metrics.wsum import wsum_fold_at, wsum_fold_units


@always_inline
def kf_start(n: Int, k: Int, f: Int) -> Int:
    return f * (n // k) + min(f, n % k)


@always_inline
def kf_end(n: Int, k: Int, f: Int) -> Int:
    return kf_start(n, k, f) + n // k + (1 if f < n % k else 0)


from x_linear.classical_fold_stats import running_two_sum as _two_sum  # the k-fold chains' compensated add


def kf_mean(v: FP, step: Int, off: Int, n: Int, s: Int, e: Int) -> Float32:
    """The mean of v[off + i*step] over the rows outside [s, e), ascending
    (the compensated chain `_two_sum`)."""
    var acc = Float32(0)
    var cc = Float32(0)
    for i in range(s):
        _two_sum(acc, cc, ld(v, off + i * step))
    for i in range(e, n):
        _two_sum(acc, cc, ld(v, off + i * step))
    return fd(fa(acc, cc), i2f(n - (e - s)))


def kf_cross(a: FP, astep: Int, aoff: Int, ma: Float32, b: FP, bstep: Int, boff: Int, mb: Float32,
             n: Int, s: Int, e: Int) -> Float32:
    """The sum of (a_i - ma)(b_i - mb) over the rows outside [s, e),
    ascending: each product rounded once (fm), summed by the compensated
    chain `_two_sum`."""
    var acc = Float32(0)
    var cc = Float32(0)
    for i in range(s):
        _two_sum(acc, cc, fm(fs(ld(a, aoff + i * astep), ma), fs(ld(b, boff + i * bstep), mb)))
    for i in range(e, n):
        _two_sum(acc, cc, fm(fs(ld(a, aoff + i * astep), ma), fs(ld(b, boff + i * bstep), mb)))
    return fa(acc, cc)


def kf_solve(g: FP, xty: FP, xm: FP, ym: Float32, d: Int, alpha: Float32, fi: Bool, aw: FP, w: FP) -> Tuple[Float32, Bool]:
    """w = (G + alpha I)^-1 X'y (aw: d*d scratch); (the intercept, whether the
    float32 factor is trusted: x_linear/ridge.mojo `chol_trusted`). An
    untrusted alpha is solved again in float-float by the caller."""
    for j in range(d):
        for k in range(d):
            var v = ld(g, j * d + k)
            if j == k:
                v = fa(v, alpha)
            st(aw, j * d + k, v)
    for j in range(d):
        st(w, j, ld(xty, j))
    var ok = cholesky(aw, 0, d)
    if not chol_trusted(ok, aw, g, d, alpha):
        return (Float32(0), False)
    chol_solve(aw, 0, d, w, 0)
    if not fi:
        return (Float32(0), True)
    var acc = Float32(0)
    for j in range(d):
        acc = fmad(ld(xm, j), ld(w, j), acc)
    return (fs(ym, acc), True)


def kf_ff_solve(d: Int, fi: Bool, alpha: Float32, sh: FP, sl: FP, bh: FP, bl: FP, fh: FP, fl: FP,
                tmp: FP, w: FP) -> Float32:
    """The float-float solve of one alpha from the fold's float-float
    statistics (ridge_ff_unit over the training rows): w and the intercept,
    or NaN words when float-float cannot factor it either."""
    if ridge_ff_solve(d, 1, fi, alpha, sh, sl, bh, bl, tmp, fh, fl):
        for j in range(d):
            st(w, j, ld(tmp, j))
        return ld(tmp, d)
    var nan = nan_f32()  # the one float32 NaN word, a constant
    for j in range(d):
        st(w, j, nan)
    return nan


@always_inline
def kf_pred(x: FP, i: Int, d: Int, w: FP, b: Float32) -> Float32:
    return fa(row_dot(x, i, d, w, 0), b)


# The held-out R^2 (lane w999; it was a float32 chain of its own, widened): the square deviance's leaves of
# x_linear/deviance.mojo, float64 words on every column, so a split is scored by the body a fitted regressor's rows are
# (`xl_r2_split_run`): the leaves of sum(y), their fold, then per alpha the leaves of the two sums of squares and their
# fold. A leaf is WSUM_BLOCK rows; the device runs a thread per (alpha, leaf), then a thread per alpha.
@always_inline
def kf_mean_leaf(b: Int, y: FP, s: Int, e: Int, means: FP):
    """Leaf b of the held-out targets' mean: [sum of y, rows] (4 words at 4 b of `means`)."""
    deviance_mean_leaf(b, y.unsafe_offset(s), y, False, 0, e - s, means)


@always_inline
def kf_sq_leaf(b: Int, y: FP, p: FP, s: Int, e: Int, means: FP, slots: FP):
    """Leaf b of the held-out rows' two sums of squares, halved: [about the predictions p[0, e - s), about the mean]."""
    deviance_leaf[DEV_SQUARE, False](b, p, y.unsafe_offset(s), y, False, e - s, D64_ZERO, means, slots)


@always_inline
def kf_leaves_fold(slots: FP, nb: Int):
    """The leaves' fixed tree fold (x_metrics/wsum.mojo) into slot 0, on one thread."""
    var stride = 1
    while stride < nb:
        for t in range(wsum_fold_units(nb, stride)):
            wsum_fold_at(t, slots, 0, stride, nb)
        stride *= 2


@always_inline
def r2_of_squares(residual: D64, total: D64) -> D64:
    """1 - residual / total; a target with no variance scores 1 when it is predicted exactly, else 0 (r2_score's
    force_finite)."""
    if (residual & D64_INF) == D64_INF:  # a system singular in float32: its predictions are no number, whatever the target
        return D64_NAN
    if total == D64_ZERO:
        return D64_ONE if residual == D64_ZERO else D64_ZERO
    return dsub(D64_ONE, ddiv(residual, total))


@always_inline
def kf_score_word(slots: FP) -> D64:
    """The R^2 of folded leaves (`kf_leaves_fold`)."""
    return r2_of_squares(ld64(slots, 0), ld64(slots, 2))


def ridge_best_alpha(scores: MutPointer[Float64, MutUntrackedOrigin], na: Int) -> Int:
    """The first alpha with the largest finite mean score (a NaN score, a
    system singular in float32, never wins), or -1 when every score is NaN
    (lane py-runtime round 2; it was Python's loop in RidgeCV._fit_kfold).
    Comparisons only: no arithmetic, no bits to move."""
    var best = -1
    for i in range(na):  # small-loop(na: alpha count): one comparison per candidate alpha
        var v = scores[unsafe_offset=i]
        if v == v and (best < 0 or v > scores[unsafe_offset=best]):
            best = i
    return best
