# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GRAM COORDINATE DESCENT, ONE BODY FOR ONE TARGET AND FOR ROWS OF T TARGETS (lane w550-a4, 2026-12-20; one body
since audit w550-a4a): scikit-learn 1.9.1's `enet_coordinate_descent_gram` / `gap_enet_gram` (ElasticNetCV, the
coordinate-descent paths, x_linear/cd.mojo and cd_grid.mojo: their `enet_gram_cd`, `ecv_gap` and `t_enet_gram_cd`
are one-line calls of `gram_cd_serial[1]`, `gram_gap[1]` and `gram_cd_team[1]` (old = 0, tn = 1, gap_at = 0), the
statements of the loops they ran before, statement for statement) and
`enet_coordinate_descent_multi_task` / `gap_enet_multi_task` (MultiTaskElasticNet, MultiTaskLasso and their CV forms,
x_linear/linext_mt.mojo: T = 0, the task count at run time), sklearn/linear_model/_cd_fast.pyx.

THE COMPILE-TIME PARAMETER T. A coefficient is a ROW of W (T words) and the soft-threshold of a row is the block
soft-threshold by its l2 norm; with one target the row is one word and the block threshold is the scalar one. T = 1
compiles to the scalar loop's own statements (the instruction sequence ElasticNetCV ran before this body was shared:
w_j = sign(t) max(|t| - l1, 0) / (Q_jj + l2), `positive`, the moved word published through the team's broadcast slot,
|w| for the l1 norm and |a| for the dual norm); T = 0 is the multi-task form (the block threshold
W[j, :] = tmp max(1 - l1 / ||tmp||, 0) / (G_jj + l2), the moved row's previous words kept in the workspace, the l21 norm
and the largest row norm for the dual norm). Everything else is one skeleton: the Gram form (q = X'Y, Qw = G W kept up
to date by the moved row times G's column), cyclic coordinates, a coordinate with G_jj == 0 skipped, the candidate test
`w_max == 0 or dw_max / w_max <= tol or the last sweep`, the gap formulation A (B when l1 == 0 < l2; the gradient norm
when both are 0) against tol * ||Y||_F^2, and the team schedule (coordinate j's row computed by thread j % nt, every Qw
word updated by exactly one thread, the barrier and the lead's gap broadcast; a team of one runs the serial form).

Named differences from scikit-learn: no gap-safe screening (theirs only skips coordinates the gap proves are zero), the
Gram form (theirs updates the n x T residual for the multi-task form; the same minimizer), float32 throughout with
every sum in ascending index order, a row's norm sqrt(sum of squares) ascending (theirs BLAS nrm2's scaled sum).

LAYOUT (float32 words of one workspace `fw`, offsets in words): gg the d x d Gram (row-major), q X'Y (d x T, feature
row-major), qw G W (d x T), w W (d x T: row j = feature j's coefficient of every task; coef_ is its transpose), old
2 x T words (T = 0 only: the moved row's previous words, double buffered by the coordinate count in a team). With T = 1
the vectors are d words and `old` / `gap_at` are not read.

No allocation, no launch: plain functions over a pointer, inlined into the device team kernels and the host loops
alike."""
from x_decomp.ops import FP, fa, fs, fm, fd, fmad, fsqrt, fabs, fmax, fsign, ld, st
from x_linear.team import Team
from solver.impl.cd_selection import cd_random_coordinate  # lane w689: selection='random', a pure integer draw


@always_inline
def _tw[T: Int](tn: Int) -> Int:
    """The row width: T when fixed at compile time (1: the scalar loop's index arithmetic folds away), else tn."""
    comptime if T > 0:
        return T
    else:
        return tn


@always_inline
def mt_row_norm(fw: FP, off: Int, tn: Int) -> Float32:
    """sqrt(sum_t v_t^2) of the T words at fw[off], t ascending (the multi-task row norm)."""
    var acc = Float32(0)
    for t in range(tn):
        var v = ld(fw, off + t)
        acc = fmad(v, v, acc)
    return fsqrt(acc)


@always_inline
def gram_row_norm[T: Int](fw: FP, off: Int, tn: Int) -> Float32:
    """A coefficient row's l2 norm: |w| for one target (the scalar loop's l1 term), else `mt_row_norm`."""
    comptime if T == 1:
        return fabs(ld(fw, off))
    else:
        return mt_row_norm(fw, off, tn)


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
def mt_block_update(fw: FP, q: Int, qw: Int, w: Int, old: Int, j: Int, gjj: Float32, tn: Int, l1: Float32,
                    l2: Float32):
    """Coordinate j's row (the block soft-threshold): the previous row saved at fw[old], then
    tmp_t = q[j, t] - Qw[j, t] + W[j, t] G_jj, nn = ||tmp||, W[j, :] = tmp max(1 - l1 / nn, 0) / (G_jj + l2)
    (scikit-learn's `_scal` of the copied tmp; nn == 0 gives the zero row when l1 > 0, as their 1 - l1 / 0 = -inf
    does, and tmp / (G_jj + l2) when l1 == 0). The tmp words are written into the row first, then scaled. G_jj is
    the word the sweep's skip test read (read once per coordinate)."""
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
def gram_scalar_update(fw: FP, q: Int, qw: Int, w: Int, j: Int, qjj: Float32, wj: Float32, l1: Float32,
                       l2: Float32, positive: Bool) -> Float32:
    """One target's coordinate j (the scalar soft-threshold, scikit-learn's enet_coordinate_descent_gram):
    t = q_j - Qw_j + w_j Q_jj, w_j = sign(t) max(|t| - l1, 0) / (Q_jj + l2) (0 when positive and t < 0), stored;
    returns the new word. Q_jj and the old w_j are the words the caller read (each once per coordinate, as
    x_linear/cd.mojo's loop read them)."""
    var tt = fa(fs(ld(fw, q + j), ld(fw, qw + j)), fm(wj, qjj))
    var nw = fd(fm(fsign(tt), fmax(fs(fabs(tt), l1), Float32(0))), fa(qjj, l2))
    if positive and tt < 0:
        nw = Float32(0)  # theirs: positive and tmp < 0 -> w_j = 0
    st(fw, w + j, nw)
    return nw


@always_inline
def mt_qw_update_row(fw: FP, gg: Int, qw: Int, w: Int, old: Int, j: Int, d: Int, tn: Int, k: Int):
    """Qw[k, t] += G[j, k] (W[j, t] - old_t) for the moved row j, every task t of Qw's row k (nothing for a word
    that did not move, scikit-learn's `if W[t, j] != w_j[t]`). A team deals Qw by ROWS (k = tid, tid + nt, ...), so
    the owner of the next coordinate (thread j' % nt) has updated Qw's row j' itself before it reads it."""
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


def gram_gap[T: Int](fw: FP, q: Int, qw: Int, w: Int, d: Int, tn: Int, ynorm2: Float32, l1: Float32, l2: Float32,
                     positive: Bool) -> Float32:
    """`gap_enet_gram` (T = 1) / `gap_enet_multi_task` (T = 0) from the Gram words: ||W||_F^2, W.q, W.Qw and the l1
    (l21) norm, R.R = ||Y||^2 + W.Qw - 2 W.q, R.Y = ||Y||^2 - W.q; XtA = (q - Qw) - l2 W, its largest |word| (row
    norm) the dual norm (`positive`, T = 1 only: the largest word); formulation A when l1 > 0, B when l1 == 0 < l2 (the
    dual norm then the squared Frobenius norm of q - Qw), the gradient's squared norm when both are 0. Every sum
    ascending (feature, then task)."""
    var tw = _tw[T](tn)
    var wl2 = Float32(0)
    var qdw = Float32(0)
    var wqw = Float32(0)
    var wl1 = Float32(0)
    for j in range(d):
        for t in range(tw):
            var c = j * tw + t
            var wv = ld(fw, w + c)
            wl2 = fmad(wv, wv, wl2)
            qdw = fmad(wv, ld(fw, q + c), qdw)
            wqw = fmad(wv, ld(fw, qw + c), wqw)
        wl1 = fa(wl1, gram_row_norm[T](fw, w + j * tw, tw))
    var r2 = fs(fa(ynorm2, wqw), fm(Float32(2), qdw))
    var ry = fs(ynorm2, qdw)
    var dual_norm = Float32(0)
    if l1 == 0:
        for c in range(d * tw):
            var a = fs(ld(fw, q + c), ld(fw, qw + c))
            dual_norm = fmad(a, a, dual_norm)
        if l2 == 0:
            return dual_norm
        var g = fs(fa(r2, fm(fm(Float32(0.5), l2), wl2)), ry)
        return fa(g, fm(fd(Float32(1), fm(Float32(2), l2)), dual_norm))
    for j in range(d):
        comptime if T == 1:
            var a = fs(fs(ld(fw, q + j), ld(fw, qw + j)), fm(l2, ld(fw, w + j)))
            dual_norm = fmax(dual_norm, a if positive else fabs(a))
        else:
            var acc = Float32(0)
            for t in range(tw):
                var c = j * tw + t
                var a = fs(fs(ld(fw, q + c), ld(fw, qw + c)), fm(l2, ld(fw, w + c)))
                acc = fmad(a, a, acc)
            dual_norm = fmax(dual_norm, fsqrt(acc))
    var base = fa(r2, fm(l2, wl2))
    var primal = fa(fm(Float32(0.5), base), fm(l1, wl1))
    var scale = fd(l1, dual_norm) if dual_norm > l1 else Float32(1)
    var dual = fa(fm(fm(Float32(-0.5), fm(scale, scale)), base), fm(scale, ry))
    return fs(primal, dual)


@always_inline
def gram_start_passes[T: Int](g0: Float32, tol_s: Float32) -> Bool:
    """Whether the start's duality gap `g0` ends the descent before its first sweep, `tol_s` = tol ||Y||_F^2. T = 1:
    scikit-learn's Gram form, `0 <= gap <= tol` (the caller's own Gram words can give a start that is not converged a
    negative gap; lane w778). T = 0 (lane w824): its multi-task form, `gap <= tol` of a gap computed from the residual,
    which is never below zero but by the last bits. Ours is computed from the Gram words, so a gap a few last bits of
    ||Y||_F^2 below zero is a converged one, as long as those bits are within the tolerance: |gap| <= tol. Lane w778's
    rule for both forms swept there again, and a cross-validated path chose the alpha after scikit-learn's."""
    comptime if T == 1:
        return g0 >= 0 and g0 <= tol_s
    else:
        return fabs(g0) <= tol_s


def gram_cd_serial[T: Int, RANDOM: Bool = False](fw: FP, gg: Int, q: Int, qw: Int, w: Int, old: Int, d: Int, tn: Int,
                           ynorm2: Float32, l1: Float32, l2: Float32, max_iter: Int, tol: Float32, positive: Bool,
                           gap_at: Int, seed: Int = 0, call: Int = 0) -> Int:
    """The sweep from the warm W at fw[w], Qw recomputed from it at entry: returns the sweeps run (scikit-learn's
    n_iter + 1 at the stop; 0 when the starting gap already passes, `gram_start_passes`). T = 0 also leaves the last gap
    computed at fw[gap_at] and keeps the moved row's previous words at fw[old].

    RANDOM (lane w689, scikit-learn's selection='random'; the caller chooses the instantiation once per fit): visit
    `jj` of sweep `it` updates coordinate `cd_random_coordinate(seed, call, it, jj, d)` (solver/impl/cd_selection.mojo,
    with replacement; `call` the descent's index in the fit, the alpha's along a path) instead of `jj`. Every other
    statement is the cyclic one's; a coordinate drawn twice in one sweep is updated twice, as scikit-learn's is."""
    var tw = _tw[T](tn)
    for k in range(d):
        for tt in range(tw):
            mt_init_qw_cell(fw, gg, w, qw, d, tw, k * tw + tt)
    var tol_s = fm(tol, ynorm2)
    var g0 = gram_gap[T](fw, q, qw, w, d, tw, ynorm2, l1, l2, positive)
    comptime if T != 1:
        st(fw, gap_at, g0)
    if gram_start_passes[T](g0, tol_s):
        return 0
    for it in range(max_iter):
        var w_max = Float32(0)
        var dw_max = Float32(0)
        for jj in range(d):
            var j = jj
            comptime if RANDOM:
                j = cd_random_coordinate(seed, call, it, jj, d)
            var qjj = ld(fw, gg + j * d + j)
            if qjj == 0:
                continue
            comptime if T == 1:
                var wj = ld(fw, w + j)
                var nw = gram_scalar_update(fw, q, qw, w, j, qjj, wj, l1, l2, positive)
                if nw != wj:
                    var delta = fs(nw, wj)
                    for k in range(d):
                        var updated = fmad(delta, ld(fw, gg + j * d + k), ld(fw, qw + k))
                        st(fw, qw + k, updated)
                var dw = fabs(fs(nw, wj))
                if dw > dw_max:
                    dw_max = dw
                if fabs(nw) > w_max:
                    w_max = fabs(nw)
            else:
                mt_block_update(fw, q, qw, w, old, j, qjj, tw, l1, l2)
                for k in range(d):
                    mt_qw_update_row(fw, gg, qw, w, old, j, d, tw, k)
                var mv = mt_moves(fw, w, old, j, tw)
                if mv[0] > dw_max:
                    dw_max = mv[0]
                if mv[1] > w_max:
                    w_max = mv[1]
        if w_max == 0 or fd(dw_max, w_max) <= tol or it == max_iter - 1:
            var g = gram_gap[T](fw, q, qw, w, d, tw, ynorm2, l1, l2, positive)
            comptime if T != 1:
                st(fw, gap_at, g)
            if g <= tol_s:
                return it + 1
    return max_iter


def gram_cd_team[T: Int, RANDOM: Bool = False](t: Team, fw: FP, gg: Int, q: Int, qw: Int, w: Int, old: Int, d: Int,
                         tn: Int, ynorm2: Float32, l1: Float32, l2: Float32, max_iter: Int, tol: Float32,
                         positive: Bool, gap_at: Int, seed: Int = 0, call: Int = 0) -> Int:
    """RANDOM / `seed` / `call` (lane w689): `gram_cd_serial`'s; every thread draws the same coordinate for a visit, so
    the owner rule below (thread j % nt computes row j and owns Qw's row j) holds for a drawn j as for a cyclic one.

    `gram_cd_serial` on the team; a team of one runs the serial form. Coordinate j's row is computed by thread
    j % nt; T = 1 publishes (new w_j, old w_j) through the team's broadcast slot (double buffered by the coordinate
    count), T = 0 keeps the previous row at fw[old + (count & 1) T]; every thread then updates the Qw rows it owns
    (k = tid, tid + nt, ...). The candidate test and the gap read the same words in every thread, so the sweep count
    is uniform and every barrier is reached by the whole team. The gap runs on the lead after a barrier."""
    if t.nt <= 1:
        return gram_cd_serial[T, RANDOM](fw, gg, q, qw, w, old, d, tn, ynorm2, l1, l2, max_iter, tol, positive, gap_at,
                                         seed, call)
    var tw = _tw[T](tn)
    var slot = t.slot_at.unsafe_origin_cast[MutAnyOrigin]()
    for k in range(t.tid, d, t.nt):
        for tt in range(tw):
            mt_init_qw_cell(fw, gg, w, qw, d, tw, k * tw + tt)
    t.sync()
    var tol_s = fm(tol, ynorm2)
    var g0 = Float32(0)
    if t.lead():
        g0 = gram_gap[T](fw, q, qw, w, d, tw, ynorm2, l1, l2, positive)
        comptime if T != 1:
            st(fw, gap_at, g0)
    g0 = t.bcast(g0, 6)
    if gram_start_passes[T](g0, tol_s):
        return 0
    var nb = 0
    for it in range(max_iter):
        var w_max = Float32(0)
        var dw_max = Float32(0)
        for jj in range(d):
            var j = jj
            comptime if RANDOM:
                j = cd_random_coordinate(seed, call, it, jj, d)
            var qjj = ld(fw, gg + j * d + j)
            if qjj == 0:
                continue
            comptime if T == 1:
                var s = 8 + (nb & 1) * 2
                nb += 1
                if j % t.nt == t.tid:
                    var wj0 = ld(fw, w + j)
                    var nw0 = gram_scalar_update(fw, q, qw, w, j, qjj, wj0, l1, l2, positive)
                    slot.unsafe_store(s, nw0)
                    slot.unsafe_store(s + 1, wj0)
                t.sync()
                var nw = slot.unsafe_load(s)
                var wj = slot.unsafe_load(s + 1)
                if nw != wj:
                    var delta = fs(nw, wj)
                    for k in range(t.tid, d, t.nt):
                        var updated = fmad(delta, ld(fw, gg + j * d + k), ld(fw, qw + k))
                        st(fw, qw + k, updated)
                var dw = fabs(fs(nw, wj))
                if dw > dw_max:
                    dw_max = dw
                if fabs(nw) > w_max:
                    w_max = fabs(nw)
            else:
                var ob = old + (nb & 1) * tw
                nb += 1
                if j % t.nt == t.tid:
                    mt_block_update(fw, q, qw, w, ob, j, qjj, tw, l1, l2)
                t.sync()
                for k in range(t.tid, d, t.nt):
                    mt_qw_update_row(fw, gg, qw, w, ob, j, d, tw, k)
                var mv = mt_moves(fw, w, ob, j, tw)
                if mv[0] > dw_max:
                    dw_max = mv[0]
                if mv[1] > w_max:
                    w_max = mv[1]
                comptime if RANDOM:
                    # audit w689a: a drawn coordinate can repeat at the next visit, whose owner then rewrites W's row
                    # j (mt_block_update) while the other threads may still read it here (mt_qw_update_row, mt_moves);
                    # the cyclic order never visits one row twice in a row, so only the drawing instantiation pays
                    # this barrier (every thread draws the same j, so the whole team reaches it)
                    t.sync()
        if w_max == 0 or fd(dw_max, w_max) <= tol or it == max_iter - 1:
            t.sync()
            var g = Float32(0)
            if t.lead():
                g = gram_gap[T](fw, q, qw, w, d, tw, ynorm2, l1, l2, positive)
                comptime if T != 1:
                    st(fw, gap_at, g)
            if t.bcast(g, 6) <= tol_s:
                return it + 1
    return max_iter
