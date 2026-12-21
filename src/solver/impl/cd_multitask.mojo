# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MULTI-TASK COORDINATE DESCENT (lane w550-a4, 2026-12-20; ~/mojolearn-evidence/briefs-20261220b/w523-result.md task
A4): scikit-learn 1.9.1's `enet_coordinate_descent_multi_task` (sklearn/linear_model/_cd_fast.pyx) and its dual gap
(`gap_enet_multi_task`, `dual_gap_formulation_A`), for MultiTaskElasticNet, MultiTaskLasso and their CV forms.

THE SAME LOOP AS THE LIBRARY'S GRAM COORDINATE DESCENT (x_linear/cd.mojo `enet_gram_cd` / `t_enet_gram_cd`, the body
ElasticNetCV and the coordinate-descent paths run), with the one change the mathematics asks for: a coefficient is a
ROW of W (one word per task) and the scalar soft-threshold becomes the block soft-threshold of that row by its l2 norm.
Everything else is that loop's: the Gram form (q = X'Y, Qw = G W kept up to date by the moved row times G's column),
cyclic coordinates, a coordinate with G_jj == 0 skipped, the candidate test `w_max == 0 or dw_max / w_max <= tol or the
last sweep`, the gap formulation A (B when l1 == 0 < l2; the gradient norm when both are 0) against tol * ||Y||_F^2, the
team schedule (coordinate j's row is computed by thread j % nt, every Qw word by exactly one thread, the barrier and the
lead's gap broadcast; a team of one is the serial loop). With one task the block threshold IS the scalar one
(sqrt(t^2) = |t| exactly), so this is not a second solver: it is the same sweep over rows of T words. The scalar body is
not edited (x_linear/cd.mojo is another lane's file this round; folding the two into one source is a later merge of two
identical loops, named in the lane's report).

Named differences from scikit-learn, as ElasticNetCV's: no gap-safe screening (theirs only skips coordinates the gap
proves are zero), the Gram form (theirs updates the n x T residual; the same minimizer), float32 throughout with every
sum in ascending index order, the norm of a row sqrt(sum of squares) ascending (theirs BLAS nrm2's scaled sum).

LAYOUT (float32 words of one workspace `fw`, offsets in words): gg the d x d Gram (row-major), q X'Y (d x T, feature
row-major), qw G W (d x T), w W (d x T: row j = feature j's coefficient of every task; coef_ is its transpose), old
2 x T words (the moved row's previous words, double buffered by the coordinate count, as the scalar team's slots).

No allocation, no launch: plain functions over a pointer, inlined into the device team kernel and the host loop alike
(x_linear/linext_run.mojo)."""
from x_decomp.ops import FP, fa, fs, fm, fd, fmad, fsqrt, fabs, fmax, ld, st
from x_linear.team import Team


@always_inline
def mt_row_norm(fw: FP, off: Int, tn: Int) -> Float32:
    """sqrt(sum_t v_t^2) of the T words at fw[off], t ascending."""
    var acc = Float32(0)
    for t in range(tn):
        var v = ld(fw, off + t)
        acc = fmad(v, v, acc)
    return fsqrt(acc)


@always_inline
def mt_init_qw_cell(fw: FP, gg: Int, w: Int, qw: Int, d: Int, tn: Int, cell: Int):
    """Qw[k, t] = sum_l G[k, l] W[l, t], l ascending: cell = k * T + t."""
    var k = cell // tn
    var t = cell - k * tn
    var acc = Float32(0)
    for l in range(d):
        acc = fmad(ld(fw, gg + k * d + l), ld(fw, w + l * tn + t), acc)
    st(fw, qw + cell, acc)


@always_inline
def mt_block_update(fw: FP, gg: Int, q: Int, qw: Int, w: Int, old: Int, j: Int, d: Int, tn: Int, l1: Float32,
                    l2: Float32):
    """Coordinate j's row (the block soft-threshold): the previous row saved at fw[old], then
    tmp_t = q[j, t] - Qw[j, t] + W[j, t] G_jj, nn = ||tmp||, W[j, :] = tmp max(1 - l1 / nn, 0) / (G_jj + l2)
    (scikit-learn's `_scal` of the copied tmp; nn == 0 gives the zero row when l1 > 0, as their 1 - l1 / 0 = -inf
    does, and tmp / (G_jj + l2) when l1 == 0). The tmp words are written into the row first, then scaled."""
    var gjj = ld(fw, gg + j * d + j)
    for t in range(tn):
        var wj = ld(fw, w + j * tn + t)
        st(fw, old + t, wj)
        st(fw, w + j * tn + t, fa(fs(ld(fw, q + j * tn + t), ld(fw, qw + j * tn + t)), fm(wj, gjj)))
    var nn = mt_row_norm(fw, w + j * tn, tn)
    var shrink = Float32(1)
    if l1 > 0:
        shrink = fmax(fs(Float32(1), fd(l1, nn)), Float32(0)) if nn > 0 else Float32(0)
    var scale = fd(shrink, fa(gjj, l2))
    for t in range(tn):
        st(fw, w + j * tn + t, fm(ld(fw, w + j * tn + t), scale))


@always_inline
def mt_qw_update_row(fw: FP, gg: Int, qw: Int, w: Int, old: Int, j: Int, d: Int, tn: Int, k: Int):
    """Qw[k, t] += G[j, k] (W[j, t] - old_t) for the moved row j, every task t of Qw's row k (nothing for a word
    that did not move, scikit-learn's `if W[t, j] != w_j[t]`). A team deals Qw by ROWS (k = tid, tid + nt, ...), so
    the owner of the next coordinate (thread j' % nt) has updated Qw's row j' itself before it reads it (the scalar
    team's ownership rule, x_linear/cd.mojo `t_enet_gram_cd`)."""
    var gk = ld(fw, gg + j * d + k)
    for t in range(tn):
        var nw = ld(fw, w + j * tn + t)
        var ow = ld(fw, old + t)
        if nw != ow:
            st(fw, qw + k * tn + t, fmad(fs(nw, ow), gk, ld(fw, qw + k * tn + t)))


@always_inline
def mt_moves(fw: FP, w: Int, old: Int, j: Int, tn: Int) -> Tuple[Float32, Float32]:
    """(max_t |W[j, t] - old_t|, max_t |W[j, t]|) of the moved row (scikit-learn's diff_abs_max, abs_max)."""
    var dmax = Float32(0)
    var amax = Float32(0)
    for t in range(tn):
        var nw = ld(fw, w + j * tn + t)
        var dv = fabs(fs(nw, ld(fw, old + t)))
        if dv > dmax:
            dmax = dv
        if fabs(nw) > amax:
            amax = fabs(nw)
    return (dmax, amax)


def mt_gap(fw: FP, q: Int, qw: Int, w: Int, d: Int, tn: Int, ynorm2: Float32, l1: Float32, l2: Float32) -> Float32:
    """`gap_enet_multi_task` from the Gram words (x_linear/cd.mojo `_gap`'s statements over rows of T words):
    ||W||_F^2, W.q, W.Qw and the l21 norm, R.R = ||Y||^2 + W.Qw - 2 W.q, R.Y = ||Y||^2 - W.q; XtA = (q - Qw) - l2 W,
    its largest row norm the dual norm; formulation A when l1 > 0, B when l1 == 0 < l2 (the dual norm then the squared
    Frobenius norm of q - Qw), the gradient's squared norm when both are 0. Every sum ascending (feature, then task)."""
    var wl2 = Float32(0)
    var qdw = Float32(0)
    var wqw = Float32(0)
    var wl21 = Float32(0)
    for j in range(d):
        for t in range(tn):
            var c = j * tn + t
            var wv = ld(fw, w + c)
            wl2 = fmad(wv, wv, wl2)
            qdw = fmad(wv, ld(fw, q + c), qdw)
            wqw = fmad(wv, ld(fw, qw + c), wqw)
        wl21 = fa(wl21, mt_row_norm(fw, w + j * tn, tn))
    var r2 = fs(fa(ynorm2, wqw), fm(Float32(2), qdw))
    var ry = fs(ynorm2, qdw)
    var dual_norm = Float32(0)
    if l1 == 0:
        for c in range(d * tn):
            var a = fs(ld(fw, q + c), ld(fw, qw + c))
            dual_norm = fmad(a, a, dual_norm)
        if l2 == 0:
            return dual_norm
        var g = fs(fa(r2, fm(fm(Float32(0.5), l2), wl2)), ry)
        return fa(g, fm(fd(Float32(1), fm(Float32(2), l2)), dual_norm))
    for j in range(d):
        var acc = Float32(0)
        for t in range(tn):
            var c = j * tn + t
            var a = fs(fs(ld(fw, q + c), ld(fw, qw + c)), fm(l2, ld(fw, w + c)))
            acc = fmad(a, a, acc)
        dual_norm = fmax(dual_norm, fsqrt(acc))
    var base = fa(r2, fm(l2, wl2))
    var primal = fa(fm(Float32(0.5), base), fm(l1, wl21))
    var scale = fd(l1, dual_norm) if dual_norm > l1 else Float32(1)
    var dual = fa(fm(fm(Float32(-0.5), fm(scale, scale)), base), fm(scale, ry))
    return fs(primal, dual)


def mt_gram_cd(t: Team, fw: FP, gg: Int, q: Int, qw: Int, w: Int, old: Int, d: Int, tn: Int, ynorm2: Float32,
               l1: Float32, l2: Float32, max_iter: Int, tol: Float32, gap_at: Int) -> Int:
    """The multi-task sweep on the team from the warm W at fw[w] (Qw recomputed from it at entry, as `enet_gram_cd`):
    returns the sweeps run (scikit-learn's n_iter + 1 at the stop; 0 when the starting gap already passes) and leaves
    the last gap computed at fw[gap_at] (written by the lead). The candidate test and the gap read the same words in
    every thread, so the sweep count is uniform and every barrier is reached by the whole team."""
    for k in range(t.tid, d, t.nt):
        for tt in range(tn):
            mt_init_qw_cell(fw, gg, w, qw, d, tn, k * tn + tt)
    t.sync()
    var tol_s = fm(tol, ynorm2)
    var g0 = Float32(0)
    if t.lead():
        g0 = mt_gap(fw, q, qw, w, d, tn, ynorm2, l1, l2)
        st(fw, gap_at, g0)
    if t.bcast(g0, 6) <= tol_s:
        return 0
    var nb = 0
    for it in range(max_iter):
        var w_max = Float32(0)
        var dw_max = Float32(0)
        for j in range(d):
            if ld(fw, gg + j * d + j) == 0:
                continue
            var ob = old + (nb & 1) * tn
            nb += 1
            if j % t.nt == t.tid:
                mt_block_update(fw, gg, q, qw, w, ob, j, d, tn, l1, l2)
            t.sync()
            for k in range(t.tid, d, t.nt):
                mt_qw_update_row(fw, gg, qw, w, ob, j, d, tn, k)
            var mv = mt_moves(fw, w, ob, j, tn)
            if mv[0] > dw_max:
                dw_max = mv[0]
            if mv[1] > w_max:
                w_max = mv[1]
        if w_max == 0 or fd(dw_max, w_max) <= tol or it == max_iter - 1:
            t.sync()
            var g = Float32(0)
            if t.lead():
                g = mt_gap(fw, q, qw, w, d, tn, ynorm2, l1, l2)
                st(fw, gap_at, g)
            if t.bcast(g, 6) <= tol_s:
                return it + 1
    return max_iter
