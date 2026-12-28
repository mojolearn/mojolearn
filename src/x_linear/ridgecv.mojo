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
ascending and divided by k. Without an intercept nothing is centered.
"""
from core.d64_words import D64, D64_INF, D64_NAN, D64_ONE, D64_ZERO, dadd, ddiv, dfrom_int, dsub
from x_decomp.ops import FP, IP, fa, fs, fm, fd, fmad, ld, st, ldi, i2f, cholesky, chol_solve, row_dot, seq_rows
from core.nan_canon import nan_f32  # the one float32 NaN word, a constant (never a run-time 0 / 0)
from x_linear.deviance import DEV_SQUARE, deviance_leaf, deviance_mean_leaf
from x_linear.ridge import chol_trusted, ridge_ff_unit, ridge_ff_units, ridge_ff_solve
from x_metrics.tail import ld64, st64
from x_metrics.wsum import wsum_blocks, wsum_fold_at, wsum_fold_units
from core.classical_identical_controls.linear_controls import C13_FOLD_STATS
from x_linear.classical_fold_stats import fold_stat_words, kfold_mean_cell, kfold_gram_cell, kfold_combine_unit


@always_inline
def kf_start(n: Int, k: Int, f: Int) -> Int:
    return f * (n // k) + min(f, n % k)


@always_inline
def kf_end(n: Int, k: Int, f: Int) -> Int:
    return kf_start(n, k, f) + n // k + (1 if f < n % k else 0)


@always_inline
def _two_sum(mut s: Float32, mut c: Float32, v: Float32):
    """s += v with the rounding error carried in c (Knuth's TwoSum, every
    step one rounded fa/fs, branch-free): the k-fold chains run over up to
    n rows, and a plain float32 chain loses ~n*eps of the cell (Istella-S,
    800,000 training rows: 5e-4 of a Gram diagonal, hundreds of units, so
    G + alpha I was indefinite in float32 for every alpha). The compensated
    chain keeps the cell to a few rounding errors."""
    var t = fa(s, v)
    var bp = fs(t, s)
    var ap = fs(t, bp)
    c = fa(c, fa(fs(s, ap), fs(v, bp)))
    s = t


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


def ridge_kfold_fit(x: FP, y: FP, n: Int, d: Int, ip: IP, fp: FP, res: FP, fw: FP):
    """ip: [k, fit_intercept, n_alphas]; fp: alphas. res: the mean score of
    each alpha, a float64 word (two result words). The host form: cells and rows as independent units."""
    var k = ldi(ip, 0)
    var fi = ldi(ip, 1) != 0
    var na = ldi(ip, 2)
    var xm = fw
    var ymp = xm.unsafe_offset(d)
    var g = ymp.unsafe_offset(1)
    var xty = g.unsafe_offset(d * d)
    var aw = xty.unsafe_offset(d)
    var w = aw.unsafe_offset(d * d)
    var bb = w.unsafe_offset(na * d)
    var p = bb.unsafe_offset(na)
    var sums = List[D64](length=na, fill=D64_ZERO)
    # the held-out leaves: the mean's, then one alpha's
    var leaves = wsum_blocks(n // k + 1)
    var slot_words = List[Float32](length=8 * leaves, fill=Float32(0))
    var means_at = FP(unsafe_from_address=Int(slot_words.unsafe_ptr()))
    var slots_at = means_at.unsafe_offset(4 * leaves)
    # float-float scratch (lane/neural-pass93): stats hi | lo, b hi | lo, factor hi | lo, tmp d + 1
    var ffw = d + 1 + d * d + d
    var ffl = List[Float32](length=2 * ffw + 2 * d + 2 * d * d + d + 1, fill=Float32(0))
    var ffb = FP(unsafe_from_address=Int(ffl.unsafe_ptr()))
    # C13: one immutable compensated cache for the disjoint contiguous folds.
    # Default ON in IDENTICAL since lane/ridgecv-c13 (2026-10-07): full Taxi
    # 0.09x and full Istella 0.80-0.86x of the incumbent on NVIDIA and AMD with
    # equal r2/rmse and equal NVIDIA/AMD output hashes. The _OFF switch was
    # deleted 2026-10-08 (grid ge123e6f9: off 1.19x/1.11x istella, 19.5x/18.0x
    # taxi slower NV/AMD, quality same; main bc10b8b56): the per-fold passes
    # below are the FAST route only (linear_controls.mojo).
    var fold_words = List[Float32](length=k * fold_stat_words(d) if C13_FOLD_STATS else 1, fill=Float32(0))
    var fold_cache = FP(unsafe_from_address=Int(fold_words.unsafe_ptr()))
    comptime if C13_FOLD_STATS:
        for f in range(k):
            for j in range(d + 1):
                kfold_mean_cell(x, y, n, d, k, f, j, fi, fold_cache)
            for i in range(d + 1):
                for j in range(i, d + 1):
                    kfold_gram_cell(x, y, n, d, k, f, i, j, fold_cache)
    for f in range(k):
        var s = kf_start(n, k, f)
        var e = kf_end(n, k, f)

        def means(lo: Int, hi: Int) {imm x, imm y, imm n, imm d, imm s, imm e, imm fi, imm xm, imm ymp}:
            for j in range(lo, hi):
                if j < d:
                    st(xm, j, kf_mean(x, d, j, n, s, e) if fi else Float32(0))
                else:
                    st(ymp, 0, kf_mean(y, 1, 0, n, s, e) if fi else Float32(0))

        comptime if not C13_FOLD_STATS:
            seq_rows(means, d + 1, 1)

        def cells(lo: Int, hi: Int) {imm x, imm y, imm n, imm d, imm s, imm e, imm xm, imm ymp, imm g, imm xty}:
            for j in range(lo, hi):
                var mj = ld(xm, j)
                for c in range(j, d):
                    var v = kf_cross(x, d, j, mj, x, d, c, ld(xm, c), n, s, e)
                    st(g, j * d + c, v)
                    st(g, c * d + j, v)
                st(xty, j, kf_cross(x, d, j, mj, y, 1, 0, ld(ymp, 0), n, s, e))

        comptime if C13_FOLD_STATS:
            for u in range(d + 1 + d * d + d):
                kfold_combine_unit(u, fold_cache, d, k, f, xm, g, xty)
        else:
            seq_rows(cells, d, 1)
        var have_ff = False
        for a in range(na):
            var r = kf_solve(g, xty, xm, ld(ymp, 0), d, ld(fp, a), fi, aw, w.unsafe_offset(a * d))
            if r[1]:
                st(bb, a, r[0])
                continue
            # lane/neural-pass93: this alpha in float-float over the fold's training rows
            if not have_ff:
                _kf_ff_stats_host(x, y, n, d, fi, s, e, ffb)
                have_ff = True
            st(bb, a, kf_ff_solve(d, fi, ld(fp, a), ffb, ffb.unsafe_offset(ffw), ffb.unsafe_offset(2 * ffw), ffb.unsafe_offset(2 * ffw).unsafe_offset(d),
                                  ffb.unsafe_offset(2 * ffw).unsafe_offset(2 * d), ffb.unsafe_offset(2 * ffw).unsafe_offset(2 * d).unsafe_offset(d * d),
                                  ffb.unsafe_offset(2 * ffw).unsafe_offset(2 * d).unsafe_offset(2 * d * d), w.unsafe_offset(a * d)))
        var nb = wsum_blocks(e - s)
        for b in range(nb):
            kf_mean_leaf(b, y, s, e, means_at)
        kf_leaves_fold(means_at, nb)
        for a in range(na):
            for i in range(s, e):
                st(p, i - s, kf_pred(x, i, d, w.unsafe_offset(a * d), ld(bb, a)))
            for b in range(nb):
                kf_sq_leaf(b, y, p, s, e, means_at, slots_at)
            kf_leaves_fold(slots_at, nb)
            sums[a] = dadd(sums[a], kf_score_word(slots_at))
    for a in range(na):
        st64(res, 2 * a, ddiv(sums[a], dfrom_int(k)))
    _ = len(slot_words)  # read and written through its address above
    _ = ffl^
    _ = fold_words^


def _kf_ff_stats_host(x: FP, y: FP, n: Int, d: Int, fi: Bool, s: Int, e: Int, ffb: FP):
    """ridge_ff_unit's float-float statistics over the rows outside [s, e).
    The same words as the device's float-float statistics."""
    var ffw = d + 1 + d * d + d
    var sh = ffb
    var sl = ffb.unsafe_offset(ffw)
    # TOMBSTONE: MOJOLEARN_CLASSICAL_RIDGECV_FF_BLOCKED (unmeasured opt-in arm; non-owner sites) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at 5ff76a71a1.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_RIDGECV_FF_BLOCKED.expdel2-21-linear.patch; record in docs/TOMBSTONES.md.
    var units = ridge_ff_units(n, d, 1)

    def means(lo: Int, hi: Int) {imm x, imm y, imm n, imm d, imm fi, imm sh, imm sl, imm s, imm e}:
        for u in range(lo, hi):
            ridge_ff_unit(u, x, y, n, d, 1, fi, False, n, sh, sl, s, e)

    def cells(lo: Int, hi: Int) {imm x, imm y, imm n, imm d, imm fi, imm sh, imm sl, imm s, imm e}:
        for u in range(lo, hi):
            ridge_ff_unit(d + 1 + u, x, y, n, d, 1, fi, False, n, sh, sl, s, e)

    seq_rows(means, d + 1, 1)
    seq_rows(cells, units - (d + 1), 1)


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
