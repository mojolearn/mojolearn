# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CELLS OF THE LINEAR-EXT FAMILY (lane w550-a4, 2026-12-20; ~/mojolearn-evidence/briefs-20261220b/w523-result.md
task A4): orthogonal matching pursuit (OrthogonalMatchingPursuit, OrthogonalMatchingPursuitCV, orthogonal_mp,
orthogonal_mp_gram), multi-task coordinate descent (MultiTaskElasticNet, MultiTaskLasso and their CV forms), RANSAC
and Theil-Sen regression.

ONE BODY PER OPERATION (AGENTS.md): every cell is an `@always_inline` function of one independent output (a Gram
word, a mean, a subset's least-squares solution, a trial's inlier count, a solution's distance), called by a device
kernel (one thread per unit, x_linear/linext_device.mojo) and by the host column's loop over the same units
(x_linear/linext_host.mojo, split across the host's workers). A cell's statements fix its fold order (every sum
ascending over its index), so the CPU and every GPU vendor give the same bits. The bodies of other operations are
CALLED, never copied: the OMP pursuit is x_decomp/cells.mojo `omp_row_path` (sparse_encode's), the multi-task sweep
solver/impl/cd_gram_rows.mojo, the random subsets randstreams/stream.mojo's counter-based permutation, the arithmetic
x_decomp/ops.mojo's seams (flushed operands, pinned products and multiply-adds, portable sqrt).

DATA. X is n x d row-major float32, Y n x T row-major (T = 1 for a vector y), sample weights n words (a cell told
has_w False never reads them). A SPLIT is a row role table of n words per split (0 unused, 1 train, 2 test): a plain
fit is one split of all-train rows; the CV forms add one split per fold and keep the all-rows split last.

THE SPLIT BLOCK (float32 words at `sb + s * lx_split_words(d, T)`): xm (d), ym (T), wsum (1: the training weight sum,
or the training row count), cnt (1: the training row count), G (d x d), XtY (d x T, or T x d when `tmajor`: OMP reads
one target per row), yn2 (T: each target's centred squared norm).
"""
from std.memory import bitcast
from x_decomp.ops import FP, IP, fa, fs, fm, fd, fmad, fsqrt, fabs, fmax, fmin, ld, st, ldi, sti, i2f
from randstreams.stream import rs_stream, rs_permutation_half, rs_permutation_walk
from x_linear.cd import alpha_grid_value

#: scikit-learn's _EPSILON of the Weiszfeld step and of RANSAC's trial bound (np.finfo(np.double).eps), as float32
comptime LX_EPS64 = Float32(2.220446049250313e-16)
#: Householder's rank cut: a pivot whose |r| is at most this times the largest |r| of its factor is a zero pivot
comptime LX_QR_RANK_CUT = Float32(1.1920928955078125e-07)


# ---------------------------------------------------------------- the split block


@always_inline
def lx_split_words(d: Int, tn: Int) -> Int:
    """Words of one split block: xm d, ym T, wsum 1, cnt 1, G d*d, XtY d*T, yn2 T."""
    return d + tn + 2 + d * d + d * tn + tn


@always_inline
def lx_sb_xm(d: Int, tn: Int) -> Int:
    return 0


@always_inline
def lx_sb_ym(d: Int, tn: Int) -> Int:
    return d


@always_inline
def lx_sb_wsum(d: Int, tn: Int) -> Int:
    return d + tn


@always_inline
def lx_sb_cnt(d: Int, tn: Int) -> Int:
    return d + tn + 1


@always_inline
def lx_sb_g(d: Int, tn: Int) -> Int:
    return d + tn + 2


@always_inline
def lx_sb_xty(d: Int, tn: Int) -> Int:
    return d + tn + 2 + d * d


@always_inline
def lx_sb_yn2(d: Int, tn: Int) -> Int:
    return d + tn + 2 + d * d + d * tn


@always_inline
def lx_train(roles: FP, s: Int, n: Int, i: Int) -> Bool:
    return ld(roles, s * n + i) == Float32(1)


@always_inline
def lx_test(roles: FP, s: Int, n: Int, i: Int) -> Bool:
    return ld(roles, s * n + i) == Float32(2)


@always_inline
def lx_stats_cell(x: FP, y: FP, sw: FP, has_w: Bool, roles: FP, n: Int, d: Int, tn: Int, center: Bool, ws: FP,
                  sb: Int, s: Int, c: Int):
    """Split s's statistic c (c < d: X column c's training mean; d <= c < d + T: y column c - d's; c = d + T: the
    training weight sum (the row count without weights); c = d + T + 1: the training row count), rows ascending.
    Weighted means are numpy's np.average(weights=sample_weight); without `center` (fit_intercept False) the means are
    0, as scikit-learn's _preprocess_data leaves the data."""
    var base = sb + s * lx_split_words(d, tn)
    if c < d + tn:
        if not center:
            st(ws, base + c, Float32(0))
            return
        var acc = Float32(0)
        var den = Float32(0)
        for i in range(n):
            if not lx_train(roles, s, n, i):
                continue
            var v = ld(x, i * d + c) if c < d else ld(y, i * tn + (c - d))
            if has_w:
                var wi = ld(sw, i)
                acc = fmad(wi, v, acc)
                den = fa(den, wi)
            else:
                acc = fa(acc, v)
                den = fa(den, Float32(1))
        st(ws, base + c, fd(acc, den) if den > 0 else Float32(0))
        return
    var total = Float32(0)
    var count = 0
    for i in range(n):
        if not lx_train(roles, s, n, i):
            continue
        count += 1
        total = fa(total, ld(sw, i) if has_w else Float32(1))
    if c == d + tn:
        st(ws, base + c, total)
    else:
        st(ws, base + c, i2f(count))


@always_inline
def lx_gram_cells(d: Int, tn: Int) -> Int:
    """The Gram cells of one split: G d*d, XtY d*T, yn2 T."""
    return d * d + d * tn + tn


@always_inline
def lx_gram_cell(x: FP, y: FP, sw: FP, has_w: Bool, roles: FP, n: Int, d: Int, tn: Int, tmajor: Bool, ws: FP,
                 sb: Int, s: Int, c: Int):
    """Split s's Gram cell c over its training rows (ascending), centred by the split's means and weighted by the
    rescaled weights w_i cnt / wsum (scikit-learn's `sample_weight * (n_samples / sum(sample_weight))` and
    _rescale_data's sqrt(w) rows, whose product is w): c < d*d G[j, k]; then XtY[j, t] (stored at XtY[t, j] when
    `tmajor`); then yn2[t] = sum w (y_t - ym_t)^2."""
    var base = sb + s * lx_split_words(d, tn)
    var xm = base + lx_sb_xm(d, tn)
    var ym = base + lx_sb_ym(d, tn)
    var scale = Float32(1)
    if has_w:
        var wsum = ld(ws, base + lx_sb_wsum(d, tn))
        scale = fd(ld(ws, base + lx_sb_cnt(d, tn)), wsum) if wsum > 0 else Float32(0)
    var g = d * d
    var acc = Float32(0)
    if c < g:
        var j = c // d
        var k = c - j * d
        var mj = ld(ws, xm + j)
        var mk = ld(ws, xm + k)
        for i in range(n):
            if not lx_train(roles, s, n, i):
                continue
            var a = fs(ld(x, i * d + j), mj)
            var b = fs(ld(x, i * d + k), mk)
            if has_w:
                # the weight times the rounded product, so G[j, k] and G[k, j] are the same word
                acc = fmad(fm(ld(sw, i), scale), fm(a, b), acc)
            else:
                acc = fmad(a, b, acc)
        st(ws, base + lx_sb_g(d, tn) + c, acc)
        return
    if c < g + d * tn:
        var r = c - g
        var j = r // tn
        var t = r - j * tn
        var mj = ld(ws, xm + j)
        var mt = ld(ws, ym + t)
        for i in range(n):
            if not lx_train(roles, s, n, i):
                continue
            var a = fs(ld(x, i * d + j), mj)
            var b = fs(ld(y, i * tn + t), mt)
            if has_w:
                acc = fmad(fm(ld(sw, i), scale), fm(a, b), acc)
            else:
                acc = fmad(a, b, acc)
        st(ws, base + lx_sb_xty(d, tn) + (t * d + j if tmajor else r), acc)
        return
    var t = c - g - d * tn
    var mt = ld(ws, ym + t)
    for i in range(n):
        if not lx_train(roles, s, n, i):
            continue
        var b = fs(ld(y, i * tn + t), mt)
        if has_w:
            acc = fmad(fm(ld(sw, i), scale), fm(b, b), acc)
        else:
            acc = fmad(b, b, acc)
    st(ws, base + lx_sb_yn2(d, tn) + t, acc)


@always_inline
def lx_yn2_total(ws: FP, sb: Int, s: Int, d: Int, tn: Int) -> Float32:
    """||Yc||_F^2 of split s: the targets' squared norms summed in target order."""
    var base = sb + s * lx_split_words(d, tn) + lx_sb_yn2(d, tn)
    var acc = Float32(0)
    for t in range(tn):
        acc = fa(acc, ld(ws, base + t))
    return acc


# ---------------------------------------------------------------- linear predictions


@always_inline
def lx_predict_cell(x: FP, coef: FP, intercept: FP, d: Int, tn: Int, cell: Int, dst: FP):
    """dst[i, t] = sum_j x[i, j] coef[t, j] (j ascending) + intercept[t]: X @ coef_.T + intercept_ (cell = i T + t)."""
    var i = cell // tn
    var t = cell - i * tn
    var acc = Float32(0)
    for j in range(d):
        acc = fmad(ld(x, i * d + j), ld(coef, t * d + j), acc)
    st(dst, cell, fa(acc, ld(intercept, t)))


@always_inline
def lx_intercept_cell(ws: FP, sb: Int, s: Int, d: Int, tn: Int, w: FP, woff: Int, wmajor_feature: Bool, t: Int) -> Float32:
    """scikit-learn's _set_intercept: ym_t - sum_j xm_j W[j, t] (j ascending) of split s, with W's word (j, t) at
    w[woff + j T + t] (feature-major, the multi-task layout) or w[woff + t d + j] (target-major, coef_'s)."""
    var base = sb + s * lx_split_words(d, tn)
    var acc = Float32(0)
    for j in range(d):
        var wv = ld(w, woff + j * tn + t) if wmajor_feature else ld(w, woff + t * d + j)
        acc = fmad(ld(ws, base + lx_sb_xm(d, tn) + j), wv, acc)
    return fs(ld(ws, base + lx_sb_ym(d, tn) + t), acc)


@always_inline
def lx_test_row_sse(x: FP, y: FP, roles: FP, n: Int, d: Int, tn: Int, s: Int, w: FP, woff: Int, b: FP, boff: Int,
                    i: Int) -> Float32:
    """sum_t (b_t + x_i . W[:, t] - y_it)^2 of a test row of split s (0 for any other row), the multi-task layout."""
    if not lx_test(roles, s, n, i):
        return Float32(0)
    var acc = Float32(0)
    for t in range(tn):
        var p = Float32(0)
        for j in range(d):
            p = fmad(ld(x, i * d + j), ld(w, woff + j * tn + t), p)
        var r = fs(fa(p, ld(b, boff + t)), ld(y, i * tn + t))
        acc = fmad(r, r, acc)
    return acc


@always_inline
def lx_transpose_cell(src: FP, rows: Int, cols: Int, dst: FP, cell: Int):
    """dst[c, r] = src[r, c] (cell = c * rows + r): the multi-task W (features x tasks) as coef_ (tasks x features),
    a least-squares solution's rows as coef_; no arithmetic."""
    var c = cell // rows
    var r = cell - c * rows
    st(dst, cell, ld(src, r * cols + c))


@always_inline
def lx_omp_mse_cell(x: FP, y: FP, roles: FP, n: Int, d: Int, ws: FP, sb: Int, s: Int, path: FP, poff: Int, step: Int,
                    na: Float32) -> Float32:
    """OrthogonalMatchingPursuitCV's `_omp_path_residues` for fold s, path step `step` (step + 1 atoms): the mean over
    the fold's test rows (ascending) of (x_c . coefs[step] - y_c)^2, x and y centred by the fold's TRAINING means
    (scikit-learn subtracts them from the test rows); NaN for a step the fold's path did not reach."""
    if not (i2f(step) < na):
        return bitcast[DType.float32](UInt32(0x7FC00000))
    var base = sb + s * lx_split_words(d, 1)
    var acc = Float32(0)
    var cnt = 0
    for i in range(n):
        if not lx_test(roles, s, n, i):
            continue
        var p = Float32(0)
        for j in range(d):
            p = fmad(ld(path, poff + step * d + j), fs(ld(x, i * d + j), ld(ws, base + lx_sb_xm(d, 1) + j)), p)
        var r = fs(p, fs(ld(y, i), ld(ws, base + lx_sb_ym(d, 1))))
        acc = fmad(r, r, acc)
        cnt += 1
    return fd(acc, i2f(cnt)) if cnt > 0 else Float32(0)


@always_inline
def lx_mt_grid_cell(ws: FP, sb: Int, s_all: Int, d: Int, tn: Int, ro: Int, r: Int, a_n: Int, a: Int,
                    eps: Float32) -> Float32:
    """MultiTaskElasticNetCV's alpha grid word (r, a): scikit-learn's multi-output _alpha_grid on ALL rows,
    alpha_max = max_j ||X'Y[j, :]|| / (n l1_ratio) (the centred X'Y of the all-rows split), then the geometric grid of
    the library's coordinate-descent path (x_linear/cd.mojo `alpha_grid_value`, the one grid body); at most 1e-6 the
    grid is that floor (float32's resolution, as ElasticNetCV's)."""
    var base = sb + s_all * lx_split_words(d, tn)
    var qmax = Float32(0)
    for j in range(d):
        var acc = Float32(0)
        for t in range(tn):
            var v = ld(ws, base + lx_sb_xty(d, tn) + j * tn + t)
            acc = fmad(v, v, acc)
        qmax = fmax(qmax, fsqrt(acc))
    var amax = fd(qmax, fm(ld(ws, base + lx_sb_cnt(d, tn)), ld(ws, ro + r)))
    if amax <= Float32(1e-6):
        return Float32(1e-6)
    return alpha_grid_value(amax, eps, a, a_n)


# ---------------------------------------------------------------- ordered keys (the exact median)


@always_inline
def lx_key(v: Float32) -> UInt32:
    """The float's bits as an unsigned key in the float order (negative: all bits flipped; else the sign bit set);
    -0.0 and +0.0 are told apart (-0.0 first), which no median value depends on."""
    var b = bitcast[DType.uint32](v)
    if (b & UInt32(0x80000000)) != 0:
        return ~b
    return b | UInt32(0x80000000)


@always_inline
def lx_unkey(k: UInt32) -> Float32:
    if (k & UInt32(0x80000000)) != 0:
        return bitcast[DType.float32](k & UInt32(0x7FFFFFFF))
    return bitcast[DType.float32](~k)


@always_inline
def lx_count_le_cell(v: FP, count: Int, center: Float32, absdev: Bool, key: UInt32, lo: Int, hi: Int) -> Int:
    """How many of v[lo:hi] (or |v - center| with `absdev`) have a key <= `key`: one chunk of the order statistic's
    count (an integer: no fold order to fix)."""
    var c = 0
    for i in range(lo, min(hi, count)):
        var x = ld(v, i)
        if absdev:
            x = fabs(fs(x, center))
        if lx_key(x) <= key:
            c += 1
    return c


# ---------------------------------------------------------------- least squares of a few rows (Householder QR)


@always_inline
def lx_qr_factor(a: FP, m: Int, p: Int, cols: Int, vd: FP, voff: Int) -> Int:
    """Householder QR of the m x p left block of the m x cols row-major matrix at a (cols >= p; the columns past p
    are right-hand sides, transformed with it: Q'B). The reflector of column c keeps its vector below the diagonal
    (a[r, c], r > c) and its leading word at vd[voff + c]; the diagonal holds R's. Every sum ascending over rows.
    Returns min(m, p), the reflectors made (a zero column makes none: its vd word 0)."""
    var steps = min(m, p)
    for c in range(steps):
        var sigma = Float32(0)
        for r in range(c, m):
            var v = ld(a, r * cols + c)
            sigma = fmad(v, v, sigma)
        if sigma == 0:
            st(vd, voff + c, Float32(0))
            continue
        var acc0 = ld(a, c * cols + c)
        var nrm = fsqrt(sigma)
        var alpha = -nrm if acc0 >= 0 else nrm
        var v0 = fs(acc0, alpha)
        # ||v||^2 = sigma - a_cc^2 + v0^2
        var vn2 = fmad(v0, v0, fs(sigma, fm(acc0, acc0)))
        st(vd, voff + c, v0)
        if vn2 > 0:
            for q in range(c + 1, cols):
                var dotv = fm(v0, ld(a, c * cols + q))
                for r in range(c + 1, m):
                    dotv = fmad(ld(a, r * cols + c), ld(a, r * cols + q), dotv)
                var f = fd(fm(Float32(2), dotv), vn2)
                st(a, c * cols + q, fs(ld(a, c * cols + q), fm(f, v0)))
                for r in range(c + 1, m):
                    st(a, r * cols + q, fs(ld(a, r * cols + q), fm(f, ld(a, r * cols + c))))
        st(a, c * cols + c, alpha)
    return steps


@always_inline
def lx_rank_scale(a: FP, steps: Int, cols: Int) -> Float32:
    """The largest |R_cc| of a factor (the rank cut's scale)."""
    var big = Float32(0)
    for c in range(steps):
        big = fmax(big, fabs(ld(a, c * cols + c)))
    return big


@always_inline
def lx_qr_back(a: FP, p: Int, cols: Int, tn: Int, xo: FP, xoff: Int):
    """Solve R x_t = (Q'b_t)[:p] by back substitution for each right-hand side t (column p + t of a), x row-major
    p x T at xo[xoff]; a zero pivot (|R_cc| at most LX_QR_RANK_CUT times the largest) gives x_c = 0 (a basic solution
    of a rank-deficient subset; LAPACK's gelsd would give the minimum-norm one: the documented difference)."""
    var cut = fm(LX_QR_RANK_CUT, lx_rank_scale(a, p, cols))
    for t in range(tn):
        var cc = p - 1
        while cc >= 0:
            var r = ld(a, cc * cols + cc)
            var acc = ld(a, cc * cols + p + t)
            for k in range(cc + 1, p):
                acc = fs(acc, fm(ld(a, cc * cols + k), ld(xo, xoff + k * tn + t)))
            st(xo, xoff + cc * tn + t, fd(acc, r) if fabs(r) > cut else Float32(0))
            cc -= 1


@always_inline
def lx_lq_min_norm(a: FP, m: Int, p: Int, tn: Int, b: FP, boff: Int, vd: FP, voff: Int, xo: FP, xoff: Int):
    """The minimum-norm solution of the underdetermined m x p system (m < p), scikit-learn's lstsq answer there:
    `a` holds A' (p x m row-major), factored here as A' = Q R (R m x m), then R' z = b (forward), x = Q [z; 0]
    (the reflectors applied in reverse order), each target t of b (m x T at b[boff]) into x (p x T at xo[xoff])."""
    var steps = lx_qr_factor(a, p, m, m, vd, voff)
    var cut = fm(LX_QR_RANK_CUT, lx_rank_scale(a, steps, m))
    for t in range(tn):
        for k in range(p):
            st(xo, xoff + k * tn + t, Float32(0))
        for c in range(steps):
            var acc = ld(b, boff + c * tn + t)
            for k in range(c):
                acc = fs(acc, fm(ld(a, k * m + c), ld(xo, xoff + k * tn + t)))
            var r = ld(a, c * m + c)
            st(xo, xoff + c * tn + t, fd(acc, r) if fabs(r) > cut else Float32(0))
        var cc = steps - 1
        while cc >= 0:
            var v0 = ld(vd, voff + cc)
            if v0 != 0:
                var vn2 = fm(v0, v0)
                for r in range(cc + 1, p):
                    vn2 = fmad(ld(a, r * m + cc), ld(a, r * m + cc), vn2)
                var dotv = fm(v0, ld(xo, xoff + cc * tn + t))
                for r in range(cc + 1, p):
                    dotv = fmad(ld(a, r * m + cc), ld(xo, xoff + r * tn + t), dotv)
                var f = fd(fm(Float32(2), dotv), vn2)
                st(xo, xoff + cc * tn + t, fs(ld(xo, xoff + cc * tn + t), fm(f, v0)))
                for r in range(cc + 1, p):
                    st(xo, xoff + r * tn + t, fs(ld(xo, xoff + r * tn + t), fm(f, ld(a, r * m + cc))))
            cc -= 1


@always_inline
def lx_row_word(x: FP, y: FP, sw: FP, has_w: Bool, d: Int, tn: Int, intercept: Bool, i: Int, q: Int,
                weight: Float32) -> Float32:
    """Column q of the least-squares row of data row i: [1 | x_i | y_i] (the leading 1 only with an intercept),
    times sqrt(w_i) when weighted (`weight` is that root, read once per row by the caller)."""
    var p = d + 1 if intercept else d
    var v: Float32
    if intercept and q == 0:
        v = Float32(1)
    elif q < p:
        v = ld(x, i * d + (q - 1 if intercept else q))
    else:
        v = ld(y, i * tn + (q - p))
    if has_w:
        v = fm(v, weight)
    return v


@always_inline
def lx_subset_lstsq(x: FP, y: FP, sw: FP, has_w: Bool, idx: IP, ioff: Int, m: Int, d: Int, tn: Int, intercept: Bool,
                    scr: FP, soff: Int, xo: FP, xoff: Int):
    """THE LEAST SQUARES OF A FEW ROWS (RANSAC's trial fits and its consensus refit's blocks, Theil-Sen's subsets):
    the rows idx[ioff : ioff + m] of [1 | X] (p = d + 1 with an intercept, else d) against Y, each row times sqrt(w),
    solved by Householder QR (m >= p) or as the minimum-norm solution (m < p, scikit-learn's underdetermined Theil-Sen
    subsets). The p x T solution at xo[xoff] (row 0 the intercept when `intercept`). Scratch at scr[soff]:
    lx_subset_scratch(m, p, T) words."""
    var p = d + 1 if intercept else d
    var cols = p + tn
    if m >= p:
        for r in range(m):
            var i = ldi(idx, ioff + r)
            var wr = fsqrt(ld(sw, i)) if has_w else Float32(1)
            for q in range(cols):
                st(scr, soff + r * cols + q, lx_row_word(x, y, sw, has_w, d, tn, intercept, i, q, wr))
        _ = lx_qr_factor(scr.unsafe_offset(soff), m, p, cols, scr, soff + m * cols)
        lx_qr_back(scr.unsafe_offset(soff), p, cols, tn, xo, xoff)
        return
    # m < p: A' (p x m) then b (m x T) after it
    var bo = soff + p * m
    for r in range(m):
        var i = ldi(idx, ioff + r)
        var wr = fsqrt(ld(sw, i)) if has_w else Float32(1)
        for q in range(p):
            st(scr, soff + q * m + r, lx_row_word(x, y, sw, has_w, d, tn, intercept, i, q, wr))
        for t in range(tn):
            st(scr, bo + r * tn + t, lx_row_word(x, y, sw, has_w, d, tn, intercept, i, p + t, wr))
    lx_lq_min_norm(scr.unsafe_offset(soff), m, p, tn, scr, bo, scr, bo + m * tn, xo, xoff)


@always_inline
def lx_subset_scratch(m: Int, p: Int, tn: Int) -> Int:
    """Scratch words of `lx_subset_lstsq`: the matrix and the reflector words (either branch)."""
    return max(m * (p + tn) + p, p * m + m * tn + m) + 1


@always_inline
def lx_block_r(x: FP, y: FP, sw: FP, has_w: Bool, mask: FP, n: Int, lo: Int, rows: Int, d: Int, tn: Int,
               intercept: Bool, scr: FP, soff: Int, stack: FP, stoff: Int):
    """One block of the consensus refit's TSQR (rows lo .. lo + rows - 1, a row with mask 0 a zero row): the block's
    [R | Q'B] (p x (p + T), zero below R's diagonal) at stack[stoff]. The refit then factors the stacked blocks with
    the same `lx_qr_factor` (`lx_stack_solve`): the least squares of the inliers in two stages of the one QR."""
    var p = d + 1 if intercept else d
    var cols = p + tn
    var m = min(rows, n - lo)
    for r in range(m):
        var i = lo + r
        var keep = ld(mask, i) != 0
        var wr = fsqrt(ld(sw, i)) if has_w else Float32(1)
        for q in range(cols):
            st(scr, soff + r * cols + q, lx_row_word(x, y, sw, has_w, d, tn, intercept, i, q, wr) if keep else Float32(0))
    var steps = lx_qr_factor(scr.unsafe_offset(soff), m, p, cols, scr, soff + m * cols)
    for r in range(p):
        for q in range(cols):
            var v = Float32(0)
            if r < steps and q >= r:
                v = ld(scr, soff + r * cols + q)
            st(stack, stoff + r * cols + q, v)


@always_inline
def lx_stack_solve(stack: FP, blocks: Int, p: Int, tn: Int, scr: FP, soff: Int, xo: FP, xoff: Int):
    """The second stage: the blocks' p x (p + T) words stacked (blocks p rows), factored in place by the one QR and
    back-substituted into x (p x T)."""
    var cols = p + tn
    var m = blocks * p
    _ = lx_qr_factor(stack, m, p, cols, scr, soff)
    lx_qr_back(stack, p, cols, tn, xo, xoff)


# ---------------------------------------------------------------- random and enumerated subsets


@always_inline
def lx_subset_draw(seed: UInt64, stream: UInt64, n: Int, m: Int, idx: IP, ioff: Int):
    """m distinct rows of n for one subset: the first m elements of stream `stream`'s permutation of [0, n)
    (randstreams/stream.mojo's Feistel walk: a pure function of (seed, stream, j), so every column draws the same
    rows; scikit-learn's sample_without_replacement / random_state.choice draw other rows from another generator:
    the documented difference). Sorted ascending, so a subset's rows enter its QR in row order."""
    var s = rs_stream(seed, stream)
    var h = rs_permutation_half(UInt64(n))
    for j in range(m):
        sti(idx, ioff + j, Int(rs_permutation_walk(s, UInt64(n), h, UInt64(j))))
    for a in range(1, m):
        var v = ldi(idx, ioff + a)
        var b = a - 1
        while b >= 0 and ldi(idx, ioff + b) > v:
            sti(idx, ioff + b + 1, ldi(idx, ioff + b))
            b -= 1
        sti(idx, ioff + b + 1, v)


@always_inline
def lx_binom_capped(n: Int, m: Int, cap: Int) -> Int:
    """C(n, m), or cap + 1 once it passes cap (an exact integer product, never overflowing past the cap's size)."""
    if m < 0 or m > n:
        return 0
    var k = min(m, n - m)
    var c = 1
    for i in range(1, k + 1):
        c = c * (n - k + i) // i
        if c > cap:
            return cap + 1
    return c


@always_inline
def lx_combination(n: Int, m: Int, rank: Int, idx: IP, ioff: Int):
    """The rank-th m-subset of [0, n) in lexicographic order (itertools.combinations' order, scikit-learn's Theil-Sen
    when every subset is taken), by the combinatorial number system."""
    var x = rank
    var v = 0
    for pos in range(m):
        while True:
            var below = lx_binom_capped(n - v - 1, m - pos - 1, x)
            if x < below:
                sti(idx, ioff + pos, v)
                v += 1
                break
            x -= below
            v += 1


# ---------------------------------------------------------------- RANSAC's trials


@always_inline
def lx_trial_eval(x: FP, y: FP, sw: FP, has_w: Bool, n: Int, d: Int, tn: Int, intercept: Bool, coef: FP,
                  coff: Int, squared: Bool, thr: Float32, res: FP, roff: Int):
    """One RANSAC trial over every row: the loss of row i (scikit-learn's absolute_error |y - y_pred| or squared_error
    (y - y_pred)^2, summed over targets), inlier when it is <= residual_threshold; then the trial model's score on its
    inliers, r2_score(uniform_average) with the inliers' weights (per target 1 - SS_res / SS_tot about the weighted
    inlier mean, 1.0 / 0.0 for SS_tot == 0 as force_finite, NaN with fewer than two inliers). res[roff] = the inlier
    count (exact as float32 below 2^24 rows), res[roff + 1] = the score. Rows ascending, targets ascending."""
    var p = d + 1 if intercept else d
    var count = 0
    for i in range(n):
        if lx_trial_loss(x, y, n, d, tn, intercept, coef, coff, squared, i) <= thr:
            count += 1
    st(res, roff, i2f(count))
    if count < 2:
        st(res, roff + 1, bitcast[DType.float32](UInt32(0x7FC00000)))
        return
    var score = Float32(0)
    for t in range(tn):
        var wsum = Float32(0)
        var ysum = Float32(0)
        for i in range(n):
            if lx_trial_loss(x, y, n, d, tn, intercept, coef, coff, squared, i) > thr:
                continue
            var wi = ld(sw, i) if has_w else Float32(1)
            wsum = fa(wsum, wi)
            ysum = fmad(wi, ld(y, i * tn + t), ysum)
        var ym = fd(ysum, wsum)
        var ss_res = Float32(0)
        var ss_tot = Float32(0)
        for i in range(n):
            if lx_trial_loss(x, y, n, d, tn, intercept, coef, coff, squared, i) > thr:
                continue
            var wi = ld(sw, i) if has_w else Float32(1)
            var yt = ld(y, i * tn + t)
            var e = fs(yt, lx_trial_pred(x, d, tn, intercept, coef, coff, i, t))
            var dv = fs(yt, ym)
            ss_res = fmad(fm(wi, e), e, ss_res)
            ss_tot = fmad(fm(wi, dv), dv, ss_tot)
        var r2: Float32
        if ss_tot == 0:
            r2 = Float32(1) if ss_res == 0 else Float32(0)
        else:
            r2 = fs(Float32(1), fd(ss_res, ss_tot))
        score = fa(score, r2)
    st(res, roff + 1, fd(score, i2f(tn)))


@always_inline
def lx_trial_pred(x: FP, d: Int, tn: Int, intercept: Bool, coef: FP, coff: Int, i: Int, t: Int) -> Float32:
    """The trial model's prediction of row i, target t: [1 | x_i] . coef[:, t] (coef p x T, row 0 the intercept),
    features ascending, the intercept added last."""
    var acc = Float32(0)
    var first = 1 if intercept else 0
    for j in range(d):
        acc = fmad(ld(x, i * d + j), ld(coef, coff + (j + first) * tn + t), acc)
    if intercept:
        acc = fa(acc, ld(coef, coff + t))
    return acc


@always_inline
def lx_trial_loss(x: FP, y: FP, n: Int, d: Int, tn: Int, intercept: Bool, coef: FP, coff: Int, squared: Bool,
                  i: Int) -> Float32:
    """Row i's loss under one trial model (targets ascending)."""
    var acc = Float32(0)
    for t in range(tn):
        var r = fs(ld(y, i * tn + t), lx_trial_pred(x, d, tn, intercept, coef, coff, i, t))
        acc = fmad(r, r, acc) if squared else fa(acc, fabs(r))
    return acc


# ---------------------------------------------------------------- Theil-Sen's spatial median (modified Weiszfeld)


@always_inline
def ts_mean_cell(sol: FP, nsub: Int, p: Int, c: Int) -> Float32:
    """np.mean(X, axis=0)'s word c over the subset solutions (k ascending)."""
    var acc = Float32(0)
    for k in range(nsub):
        acc = fa(acc, ld(sol, k * p + c))
    return fd(acc, i2f(nsub))


@always_inline
def ts_norm_cell(sol: FP, med: FP, p: Int, k: Int) -> Float32:
    """||X[k] - x_old|| (coordinates ascending)."""
    var acc = Float32(0)
    for c in range(p):
        var dv = fs(ld(sol, k * p + c), ld(med, c))
        acc = fmad(dv, dv, acc)
    return fsqrt(acc)


@always_inline
def ts_fold_cell(sol: FP, med: FP, norms: FP, nsub: Int, p: Int, c: Int) -> Float32:
    """One sum of `_modified_weiszfeld_step` over the solutions whose distance is >= _EPSILON (k ascending): c < p
    sum X[k, c] / norm_k; c == p sum 1 / norm_k; p < c <= 2p sum (X[k, c'] - x_old[c']) / norm_k (c' = c - p - 1);
    c == 2p + 1 the count of those solutions."""
    var acc = Float32(0)
    for k in range(nsub):
        var nk = ld(norms, k)
        if not (nk >= LX_EPS64):
            continue
        if c < p:
            acc = fa(acc, fd(ld(sol, k * p + c), nk))
        elif c == p:
            acc = fa(acc, fd(Float32(1), nk))
        elif c <= 2 * p:
            var cc = c - p - 1
            acc = fa(acc, fd(fs(ld(sol, k * p + cc), ld(med, cc)), nk))
        else:
            acc = fa(acc, Float32(1))
    return acc


@always_inline
def ts_update(med: FP, folds: FP, nsub: Int, p: Int, dst: FP) -> Float32:
    """`_modified_weiszfeld_step`'s result into dst (p words) from the folds; returns sum (x_old - x_new)^2.
    is_x_old_in_X = (count < nsub); quotient_norm = ||sum of unit directions||; a quotient at most _EPSILON takes the
    direction 1.0 and the norm 1.0, as scikit-learn."""
    var qn = Float32(0)
    for c in range(p):
        var v = ld(folds, p + 1 + c)
        qn = fmad(v, v, qn)
    qn = fsqrt(qn)
    var inside = Float32(1) if ld(folds, 2 * p + 1) < i2f(nsub) else Float32(0)
    var plain = not (qn > LX_EPS64)
    if plain:
        qn = Float32(1)
    var r = fd(inside, qn)
    var keep = fmax(Float32(0), fs(Float32(1), r))
    var mix = fmin(Float32(1), r)
    var change = Float32(0)
    for c in range(p):
        var direction = Float32(1) if plain else fd(ld(folds, c), ld(folds, p))
        var old = ld(med, c)
        var nw = fa(fm(keep, direction), fm(mix, old))
        var dv = fs(old, nw)
        change = fmad(dv, dv, change)
        st(dst, c, nw)
    return change
