# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of every linear-mixed-model step (GPU-gap round, lane cov-nf-b, 2026-12-01), over float64 words
(core/d64_words.mojo). The host column (mixedmodels/lmm.mojo) and the device column (mixedmodels/lmm_device.mojo)
both call these bodies. Each is the statement-for-statement transcription of the float64 code it replaced (git
history of mixedmodels/lmm.mojo and mixedmodels/common.mojo), so the host words do not change: `mul` is `dmul`,
`logd` is `dlog`, `+ - /` and the root are IEEE, the folds keep their order (rows in order inside a group,
coefficients ascending, leaves of MMW_LEAF_GROUPS groups ascending then the fixed pairwise tree).

THE UNITS. The sufficient statistics: one element of a block of a group's rows per unit, then one element of a group for its
blocks (once per fit; mixedmodels/blocks_words.mojo THE FOLD). One objective evaluation: the factor L of
theta (one thread), the leaves (one thread each), the tree levels (one launch each), the finish (one thread: the
p x p Cholesky, beta, RSS and the objective word). After the optimizer: the covariances (one thread), the BLUPs (one
group per thread), the fitted values (one row per thread).
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_TWO, D64_HALF, D64_INF, dadd, dsub, dmul, ddiv, dlog, dgt, dabs, dfrom_int,
)
from cholesky.chol_cell import chol_forward_d64
from mixedmodels.gee_words import WP, SP, MMW_LEAF_GROUPS, mmw_chol, mmw_lsolve, mmw_ltsolve
from mixedmodels.blocks_words import RowBlock, mmw_chain_w

comptime I32W = MutPointer[Int32, MutAnyOrigin]

#: 2 pi as its float64 word (mixedmodels/common.mojo MM_TWO_PI)
comptime MMW_TWO_PI = UInt64(0x401921FB54442D18)

#: the words of one evaluation's result (`lmm_finish_w`): the objective, the RSS, sum log|V_i|, and whether
#: X'V^-1X was not positive definite (1 or 0, an integer word)
comptime LMM_EV_F = 0
comptime LMM_EV_RSS = 1
comptime LMM_EV_LOGDET = 2
comptime LMM_EV_LEN = 3


@always_inline
def lmm_stat_width(p: Int, q: Int) -> Int:
    """Words of one group's sufficient statistics: Z'Z (q q), Z'X (q p), Z'y (q), X'X (p p), X'y (p), y'y (1)."""
    return q * q + q * p + q + p * p + p + 1


@always_inline
def lmm_eval_width(p: Int) -> Int:
    """Words of one leaf's partial: X'V^-1X (p p), X'V^-1y (p), y'V^-1y, sum log|V_i|."""
    return p * p + p + 2


@always_inline
def lmm_work_width(p: Int, q: Int) -> Int:
    """Words of one leaf's (or one BLUP group's) workspace: T, M (q q each), W (q p), w (q)."""
    return 2 * q * q + q * p + q


@always_inline
def mmw_lsolve_cols(l: WP, lat: Int, n: Int, b: WP, bat: Int, cols: Int):
    """B <- L^-1 B for the n x cols row-major block at b[bat], column by column (mm_lsolve_cols)."""
    for c in range(cols):  # small-loop(columns)
        chol_forward_d64(l, lat, n, b, bat + c, cols, bat + c, cols)


@always_inline
def mmw_chol_logdet(l: WP, lat: Int, n: Int) -> D64:
    """log |L L^T| = 2 sum_i log L_ii (ascending; mm_chol_logdet)."""
    var s = D64_ZERO
    for i in range(n):  # small-loop
        s = dadd(s, dlog(l[unsafe_offset=lat + i * n + i]))
    return dmul(D64_TWO, s)


@always_inline
def mmw_theta_lower(theta: WP, q: Int, dst: WP):
    """mm_theta_lower: the lower-triangular L (row-major, upper triangle zero) of the row-wise words theta."""
    var t = 0
    for i in range(q):  # small-loop
        for j in range(q):  # small-loop
            if j <= i:
                dst[unsafe_offset=i * q + j] = theta[unsafe_offset=t]
                t += 1
            else:
                dst[unsafe_offset=i * q + j] = D64_ZERO


@always_inline
def _suff_column(e: Int, p: Int, q: Int, mut a: Int) -> Int:
    """Element e of a group's statistics is the product of two columns of [Z, X, y]: the second, and the first in a."""
    var at = e
    if at < q * q:  # Z'Z
        a = at // q
        return at % q
    at -= q * q
    if at < q * p:  # Z'X
        a = at // p
        return q + at % p
    at -= q * p
    if at < q:  # Z'y
        a = at
        return q + p
    at -= q
    if at < p * p:  # X'X
        a = q + at // p
        return q + at % p
    a = q + at - p * p  # X'y, then y'y
    return q + p


@always_inline
def lmm_suff_unit_w(unit: Int, rows: WP, p: Int, q: Int, starts: SP, cut: SP, groups: Int, st: WP):
    """`lmm_suff_element_w` of element unit % width of block unit // width: a thread's unit."""
    var width = lmm_stat_width(p, q)
    var block = unit // width
    lmm_suff_element_w(RowBlock(block, 0, groups, starts, cut), block, unit % width, width, rows, p, q, cut, groups, st)


@always_inline
def lmm_suff_block_w(block: Int, rows: WP, p: Int, q: Int, starts: SP, cut: SP, groups: Int, st: WP):
    """Every element of one block in one pass over its rows, its group found once: a host task's unit. Each element is
    `lmm_suff_element_w`'s chain of the same terms in the same order; one thread makes them all, so it reads a row once and
    adds along it."""
    var width = lmm_stat_width(p, q)
    var b = RowBlock(block, 0, groups, starts, cut)
    var stride = q + p + 1
    var zz = _suff_place(b, block, cut, groups) * width
    var zx = zz + q * q
    var zy = zx + q * p
    var xx = zy + q
    var xy = xx + p * p
    for e in range(width):  # small-loop(the statistics' words)
        st[unsafe_offset=zz + e] = D64_ZERO
    for j in range(b.j0, b.j1):  # the block's rows, in order
        var z = j * stride
        var x = z + q
        var y = rows[unsafe_offset=x + p]
        for a in range(q):  # small-loop
            var za = rows[unsafe_offset=z + a]
            for c in range(q):  # small-loop
                st[unsafe_offset=zz + a * q + c] = dadd(st[unsafe_offset=zz + a * q + c], dmul(za, rows[unsafe_offset=z + c]))
            for c in range(p):  # small-loop
                st[unsafe_offset=zx + a * p + c] = dadd(st[unsafe_offset=zx + a * p + c], dmul(za, rows[unsafe_offset=x + c]))
            st[unsafe_offset=zy + a] = dadd(st[unsafe_offset=zy + a], dmul(za, y))
        for a in range(p):  # small-loop
            var xa = rows[unsafe_offset=x + a]
            for c in range(p):  # small-loop
                st[unsafe_offset=xx + a * p + c] = dadd(st[unsafe_offset=xx + a * p + c], dmul(xa, rows[unsafe_offset=x + c]))
            st[unsafe_offset=xy + a] = dadd(st[unsafe_offset=xy + a], dmul(xa, y))
        st[unsafe_offset=xy + p] = dadd(st[unsafe_offset=xy + p], dmul(y, y))


@always_inline
def _suff_place(b: RowBlock, block: Int, cut: SP, groups: Int) -> Int:
    """Where block `block` of rows, which is `b`, has its statistics: place g is group g's first block's, the other blocks
    stand after the groups, one after another (one buffer, so that no thread chooses between two)."""
    return b.g if block == Int(cut[unsafe_offset=b.g]) else groups + block - b.g - 1  # g + 1 first blocks before it


@always_inline
def lmm_suff_element_w(b: RowBlock, block: Int, e: Int, width: Int, rows: WP, p: Int, q: Int, cut: SP, groups: Int, st: WP):
    """Element e of the `width` sufficient statistics of block `block` of rows, which is `b` (mixedmodels/blocks_words.mojo THE
    FOLD); `rows` holds [z_j, x_j, y_j] in group order."""
    var a = 0
    var c = _suff_column(e, p, q, a)
    var stride = q + p + 1
    var v = D64_ZERO
    for j in range(b.j0, b.j1):  # the block's rows, in order
        v = dadd(v, dmul(rows[unsafe_offset=j * stride + a], rows[unsafe_offset=j * stride + c]))
    st[unsafe_offset=_suff_place(b, block, cut, groups) * width + e] = v


@always_inline
def lmm_suff_fold_w(unit: Int, p: Int, q: Int, cut: SP, groups: Int, st: WP):
    """Element unit % width of group unit // width's statistics: its first block's, then the others', in order."""
    var width = lmm_stat_width(p, q)
    var g = unit // width
    var first = Int(cut[unsafe_offset=g])
    var others = Int(cut[unsafe_offset=g + 1]) - first - 1
    if others < 1:
        return
    st[unsafe_offset=unit] = mmw_chain_w(st[unsafe_offset=unit], st, (groups + first - g) * width + unit % width, width,
                                         others)


@always_inline
def lmm_m_factor_w(st: WP, sat: Int, q: Int, lw: WP, ws: WP, t_at: Int, m_at: Int):
    """T = Z'Z L, M = I + L' T (lower triangle), then M's Cholesky factor in place (every pivot >= 1 in exact
    arithmetic: I plus a positive semidefinite matrix)."""
    var zz = sat
    for k in range(q):  # small-loop: T = Z'Z L
        for j in range(q):  # small-loop
            var s = D64_ZERO
            for l in range(q):  # small-loop
                s = dadd(s, dmul(st[unsafe_offset=zz + k * q + l], lw[unsafe_offset=l * q + j]))
            ws[unsafe_offset=t_at + k * q + j] = s
    for i in range(q):  # small-loop: M = I + L' T (the lower triangle; the factor reads only it)
        for j in range(q):  # small-loop
            if j <= i:
                var s = D64_ZERO
                for k in range(q):  # small-loop
                    s = dadd(s, dmul(lw[unsafe_offset=k * q + i], ws[unsafe_offset=t_at + k * q + j]))
                ws[unsafe_offset=m_at + i * q + j] = dadd(D64_ONE, s) if i == j else s
            else:
                ws[unsafe_offset=m_at + i * q + j] = D64_ZERO
    _ = mmw_chol(ws, m_at, q)


@always_inline
def lmm_group_body_w(st: WP, sat: Int, p: Int, q: Int, lw: WP, ws: WP, wat: Int, acc: WP, aat: Int):
    """One group's X'V^-1X (p p, both triangles), X'V^-1y (p), y'V^-1y and log|V| added into acc[aat]."""
    var zx = sat + q * q
    var zy = zx + q * p
    var xx = zy + q
    var xy = xx + p * p
    var yy = xy + p
    var t_at = wat
    var m_at = t_at + q * q
    var w_at = m_at + q * q
    var v_at = w_at + q * p
    lmm_m_factor_w(st, sat, q, lw, ws, t_at, m_at)
    for i in range(q):  # small-loop: W = L' Z'X, w = L' Z'y
        for c in range(p):  # small-loop
            var s = D64_ZERO
            for k in range(q):  # small-loop
                s = dadd(s, dmul(lw[unsafe_offset=k * q + i], st[unsafe_offset=zx + k * p + c]))
            ws[unsafe_offset=w_at + i * p + c] = s
        var s2 = D64_ZERO
        for k in range(q):  # small-loop
            s2 = dadd(s2, dmul(lw[unsafe_offset=k * q + i], st[unsafe_offset=zy + k]))
        ws[unsafe_offset=v_at + i] = s2
    mmw_lsolve_cols(ws, m_at, q, ws, w_at, p)
    mmw_lsolve(ws, m_at, q, ws, v_at)
    for a in range(p):  # small-loop
        for c in range(a, p):  # small-loop
            var s = D64_ZERO
            for i in range(q):  # small-loop
                s = dadd(s, dmul(ws[unsafe_offset=w_at + i * p + a], ws[unsafe_offset=w_at + i * p + c]))
            var v = dsub(st[unsafe_offset=xx + a * p + c], s)
            acc[unsafe_offset=aat + a * p + c] = dadd(acc[unsafe_offset=aat + a * p + c], v)
            if c != a:
                acc[unsafe_offset=aat + c * p + a] = dadd(acc[unsafe_offset=aat + c * p + a], v)
        var s3 = D64_ZERO
        for i in range(q):  # small-loop
            s3 = dadd(s3, dmul(ws[unsafe_offset=w_at + i * p + a], ws[unsafe_offset=v_at + i]))
        acc[unsafe_offset=aat + p * p + a] = dadd(acc[unsafe_offset=aat + p * p + a], dsub(st[unsafe_offset=xy + a], s3))
    var s4 = D64_ZERO
    for i in range(q):  # small-loop
        s4 = dadd(s4, dmul(ws[unsafe_offset=v_at + i], ws[unsafe_offset=v_at + i]))
    acc[unsafe_offset=aat + p * p + p] = dadd(acc[unsafe_offset=aat + p * p + p], dsub(st[unsafe_offset=yy], s4))
    acc[unsafe_offset=aat + p * p + p + 1] = dadd(acc[unsafe_offset=aat + p * p + p + 1], mmw_chol_logdet(ws, m_at, q))


@always_inline
def lmm_leaf_w(leaf: Int, g_count: Int, st: WP, p: Int, q: Int, lw: WP, ws: WP, parts: WP):
    """Leaf `leaf`'s partial (lmm_eval_width words at parts[leaf width]): zeroed, then its groups ascending; its
    workspace is ws[leaf lmm_work_width]."""
    var width = lmm_eval_width(p)
    var at = leaf * width
    for k in range(width):  # small-loop
        parts[unsafe_offset=at + k] = D64_ZERO
    var swidth = lmm_stat_width(p, q)
    var g1 = min((leaf + 1) * MMW_LEAF_GROUPS, g_count)
    for g in range(leaf * MMW_LEAF_GROUPS, g1):  # the leaf's groups, ascending
        lmm_group_body_w(st, g * swidth, p, q, lw, ws, leaf * lmm_work_width(p, q), parts, at)


@always_inline
def lmm_finish_w(parts: WP, p: Int, n: Int, reml: Bool, work: WP, beta: WP, ev: WP):
    """The profiled objective from the folded totals (leaf 0 of `parts`): X'V^-1X's Cholesky factor (work, p p),
    beta = (X'V^-1X)^-1 X'V^-1y, RSS, then f (ML or REML); f = +infinity when the factor fails or RSS is not > 0
    (PINNED). ev: [f, RSS, sum log|V_i|]."""
    for k in range(p * p):  # small-loop
        work[unsafe_offset=k] = parts[unsafe_offset=k]
    ev[unsafe_offset=LMM_EV_LOGDET] = parts[unsafe_offset=p * p + p + 1]
    ev[unsafe_offset=LMM_EV_RSS] = D64_ZERO
    if not mmw_chol(work, 0, p):
        ev[unsafe_offset=LMM_EV_F] = D64_INF
        return
    for k in range(p):  # small-loop
        beta[unsafe_offset=k] = parts[unsafe_offset=p * p + k]
    mmw_lsolve(work, 0, p, beta, 0)
    mmw_ltsolve(work, 0, p, beta, 0)
    var s = D64_ZERO
    for k in range(p):  # small-loop
        s = dadd(s, dmul(beta[unsafe_offset=k], parts[unsafe_offset=p * p + k]))
    var rss = dsub(parts[unsafe_offset=p * p + p], s)
    ev[unsafe_offset=LMM_EV_RSS] = rss
    if not dgt(rss, D64_ZERO):
        ev[unsafe_offset=LMM_EV_F] = D64_INF
        return
    var logdet = parts[unsafe_offset=p * p + p + 1]
    if reml:
        var dof = dfrom_int(n - p)
        ev[unsafe_offset=LMM_EV_F] = dadd(dadd(logdet, mmw_chol_logdet(work, 0, p)),
                            dmul(dof, dadd(D64_ONE, dlog(ddiv(dmul(MMW_TWO_PI, rss), dof)))))
    else:
        var nf = dfrom_int(n)
        ev[unsafe_offset=LMM_EV_F] = dadd(logdet, dmul(nf, dadd(D64_ONE, dlog(ddiv(dmul(MMW_TWO_PI, rss), nf)))))


@always_inline
def lmm_cov_w(parts: WP, p: Int, q: Int, lw: WP, rss: D64, n: Int, reml: Bool, work: WP, xinv: WP, cov_re: WP,
              scale_out: WP) -> Bool:
    """After the optimizer: scale = RSS / dof, xinv = (X'V^-1X)^-1 (mm_spd_inverse: Cholesky, one solve per unit
    vector, the lower triangle mirrored), cov_re = scale L L' (mm_llt). work: p p + p p + p words. False when
    X'V^-1X is singular (nothing written but the scale). The fixed effects' covariance is `lmm_hess_cov_w`'s from
    xinv (lane oracle-2: this wrote the GLS form scale xinv as cov_fe, below statsmodels' bse_fe)."""
    var dof = dfrom_int(n - p) if reml else dfrom_int(n)
    var scale = ddiv(rss, dof)
    scale_out[unsafe_offset=0] = scale
    var f_at = 0
    var inv_at = p * p
    var col_at = 2 * p * p
    for k in range(p * p):  # small-loop
        work[unsafe_offset=f_at + k] = parts[unsafe_offset=k]
    if not mmw_chol(work, f_at, p):
        return False
    for j in range(p):  # small-loop(columns of the inverse)
        for i in range(p):  # small-loop
            work[unsafe_offset=col_at + i] = D64_ONE if i == j else D64_ZERO
        mmw_lsolve(work, f_at, p, work, col_at)
        mmw_ltsolve(work, f_at, p, work, col_at)
        for i in range(j, p):  # small-loop(the lower triangle of column j)
            work[unsafe_offset=inv_at + i * p + j] = work[unsafe_offset=col_at + i]
    for i in range(p):  # small-loop(mirror)
        for j in range(i + 1, p):  # small-loop
            work[unsafe_offset=inv_at + i * p + j] = work[unsafe_offset=inv_at + j * p + i]
    for k in range(p * p):  # small-loop
        xinv[unsafe_offset=k] = work[unsafe_offset=inv_at + k]
    for i in range(q):  # small-loop
        for j in range(i + 1):  # small-loop
            var s = D64_ZERO
            for k in range(q):  # small-loop
                s = dadd(s, dmul(lw[unsafe_offset=i * q + k], lw[unsafe_offset=j * q + k]))
            cov_re[unsafe_offset=i * q + j] = dmul(scale, s)
            cov_re[unsafe_offset=j * q + i] = cov_re[unsafe_offset=i * q + j]
    return True


# ---------------------------------------------------------------- the fixed effects' covariance (statsmodels')
#
# STATSMODELS' bse_fe (lane oracle-2, 2026-12-05). statsmodels' MixedLM.fit publishes cov_params() = inv(-H), H the
# observed Hessian of the profile (RE)ML log-likelihood (the scale profiled out) in the fixed effects and the
# random-effects covariance's lower-triangle entries, unscaled (`MixedLM.hessian`), and bse_fe its fixed block's
# root diagonal. That block is the GLS scale (X'V^-1X)^-1 (`lmm_cov_w`) only when the cross block H_fr is zero; at an
# (RE)ML optimum it is not (dH/dbeta dPsi = X'V^-1 dV V^-1 r), so the GLS form gave bse 2e-4 to 4e-3 relative below
# statsmodels' (checks/oracle_fixtures/mixedmodels/MixedLM.oracle). Per group, with S = Z'V^-1Z, G = Z'V^-1X and
# h = Z'V^-1 r (r = y - X beta; V = I + Z L L' Z', all from the sufficient statistics through M = I + L'Z'ZL = R R'),
# parameter j = (a, b), a >= b, in statsmodels' order (a ascending, b <= a ascending), "sym" when a == b:
#   H_fr acc   [j, :] += G_a h_b (+ G_b h_a)                     B[j] += h_a h_b (x 2 off the diagonal)
#   for j2 = (c, d) <= j:  D += 2 h_c (S_da h_b (+ S_db h_a)) (+ 2 h_d (S_ca h_b (+ S_cb h_a)) when c != d)
#                          R += (S_da S_bc (+ S_db S_ac) (+ S_ca S_bd (+ S_cb S_ad))) / 2
#   REML: xtax[j] += G_a' G_b (+ G_b' G_a); F[j, j2] += um + um' with um = G_c' (S_da G_b (+ S_db G_a)) (+ the d form)
# (the bracketed terms only off the diagonal of the pair they belong to: the first pair's for (+ ...) after its
# factor, the second pair's for the d forms), then H_ff = -fac X'V^-1X / rss, H_fr = -fac acc / rss,
# H_rr = R - fac / 2 (D / rss - B B' / rss^2) (+ REML: (tr(Q_j Q_j2) - tr(Xi F[j, j2])) / 2, Q_j = Xi xtax[j],
# Xi = (X'V^-1X)^-1), fac = n - p (REML) or n. F enters only through tr(Xi F), linear, so each group adds
# 2 G_c Xi u (one word per pair) instead of a p x p block. The derivation reproduces the three MixedLM fixture cases'
# bse_fe to the printed digits (~/mojolearn-evidence/briefs-20261205/logs/oracle-2/probe/mixed_hess.py, numpy).
# Units: one leaf of MMW_LEAF_GROUPS groups per thread / task, the fixed tree, one finishing thread (the (p + k)
# square inverse); once per fit, after the optimizer, beside the BLUPs.


@always_inline
def lmm_re_count(q: Int) -> Int:
    """k, the random-effects covariance's lower-triangle entries (statsmodels' k_re2)."""
    return (q * (q + 1)) // 2


@always_inline
def _pair_row(j: Int) -> Int:
    """a of parameter j = (a, b): the largest a with a (a + 1) / 2 <= j."""
    var a = 0
    while ((a + 1) * (a + 2)) // 2 <= j:  # small-loop(at most q steps)
        a += 1
    return a


@always_inline
def lmm_hess_width(p: Int, q: Int, reml: Bool) -> Int:
    """Words of one leaf's partial: H_fr acc (k p), B (k), D and R (k k each, lower triangles used), then REML's
    xtax (k p p) and traces tr(Xi F) (k k, lower). An ML fit reads neither (every access is under `reml`), so its
    leaves, its tree and its device buffer carry k p p + k k words fewer (lane audit-o2: they were folded as zeros)."""
    return lmm_hess_width_k(p, lmm_re_count(q), reml)


@always_inline
def lmm_hess_width_k(p: Int, k: Int, reml: Bool) -> Int:
    """`lmm_hess_width` for k covariance parameters."""
    var w = k * p + k + 2 * k * k
    if reml:
        w += k * p * p + k * k
    return w


@always_inline
def lmm_hess_work_width(p: Int, q: Int) -> Int:
    """Words of one leaf's workspace: T, M, U, S (q q each), W, G (q p each), v, h, u (q, q, p)."""
    return 4 * q * q + 2 * q * p + 2 * q + p


@always_inline
def lmm_hess_finish_width(p: Int, q: Int, reml: Bool) -> Int:
    """Words of the finishing thread's workspace: -H and its inverse ((p + k) squared each), then REML's Q (k p p;
    read only under `reml`)."""
    return lmm_hess_finish_width_k(p, lmm_re_count(q), reml)


@always_inline
def lmm_hess_finish_width_k(p: Int, k: Int, reml: Bool) -> Int:
    """`lmm_hess_finish_width` for k covariance parameters."""
    var w = p + k
    return 2 * w * w + (k * p * p if reml else 0)


struct LmmPlaces(ImplicitlyCopyable, Movable):
    """The parts of a workspace of `lmm_hess_work_width` words that starts at wat: T, M, U, S, W, G, v, h, x."""
    var t: Int
    var m: Int
    var u: Int
    var s: Int
    var w: Int
    var g: Int
    var v: Int
    var h: Int
    var x: Int

    @always_inline
    def __init__(out self, wat: Int, p: Int, q: Int):
        self.t = wat
        self.m = self.t + q * q
        self.u = self.m + q * q
        self.s = self.u + q * q
        self.w = self.s + q * q
        self.g = self.w + q * p
        self.v = self.g + q * p
        self.h = self.v + q
        self.x = self.h + q


@always_inline
def lmm_group_solve_w(st: WP, sat: Int, p: Int, q: Int, lw: WP, beta: WP, ws: WP, at: LmmPlaces):
    """One group's S = Z'V^-1Z, G = Z'V^-1X and h = Z'V^-1 (y - X beta) from its sufficient statistics at st[sat]."""
    var zz = sat
    var zx = zz + q * q
    var zy = zx + q * p
    var t_at = at.t
    var m_at = at.m
    var u_at = at.u
    var s_at = at.s
    var w_at = at.w
    var g_at = at.g
    var v_at = at.v
    var h_at = at.h
    lmm_m_factor_w(st, sat, q, lw, ws, t_at, m_at)
    for i in range(q):  # small-loop: W = L' Z'X, v = L' Z'y, U = T' (T = Z'Z L), each then R^-1 times it
        for c in range(p):  # small-loop
            var s = D64_ZERO
            for k in range(q):  # small-loop
                s = dadd(s, dmul(lw[unsafe_offset=k * q + i], st[unsafe_offset=zx + k * p + c]))
            ws[unsafe_offset=w_at + i * p + c] = s
        var s2 = D64_ZERO
        for k in range(q):  # small-loop
            s2 = dadd(s2, dmul(lw[unsafe_offset=k * q + i], st[unsafe_offset=zy + k]))
        ws[unsafe_offset=v_at + i] = s2
        for c in range(q):  # small-loop
            ws[unsafe_offset=u_at + i * q + c] = ws[unsafe_offset=t_at + c * q + i]
    mmw_lsolve_cols(ws, m_at, q, ws, w_at, p)
    mmw_lsolve(ws, m_at, q, ws, v_at)
    mmw_lsolve_cols(ws, m_at, q, ws, u_at, q)
    for a in range(q):  # small-loop: S = Z'Z - U'U, G = Z'X - U'W, h = Z'y - U'v - G beta (V^-1 = I - Z L M^-1 L' Z')
        for b in range(q):  # small-loop
            var s = D64_ZERO
            for i in range(q):  # small-loop
                s = dadd(s, dmul(ws[unsafe_offset=u_at + i * q + a], ws[unsafe_offset=u_at + i * q + b]))
            ws[unsafe_offset=s_at + a * q + b] = dsub(st[unsafe_offset=zz + a * q + b], s)
        for c in range(p):  # small-loop
            var s = D64_ZERO
            for i in range(q):  # small-loop
                s = dadd(s, dmul(ws[unsafe_offset=u_at + i * q + a], ws[unsafe_offset=w_at + i * p + c]))
            ws[unsafe_offset=g_at + a * p + c] = dsub(st[unsafe_offset=zx + a * p + c], s)
        var uv = D64_ZERO
        for i in range(q):  # small-loop
            uv = dadd(uv, dmul(ws[unsafe_offset=u_at + i * q + a], ws[unsafe_offset=v_at + i]))
        var hv = dsub(st[unsafe_offset=zy + a], uv)
        for c in range(p):  # small-loop
            hv = dsub(hv, dmul(ws[unsafe_offset=g_at + a * p + c], beta[unsafe_offset=c]))
        ws[unsafe_offset=h_at + a] = hv


@always_inline
def lmm_hess_group_w[VC: Bool = False](st: WP, sat: Int, p: Int, q: Int, lw: WP, beta: WP, xinv: WP, reml: Bool,
                                       ws: WP, wat: Int, acc: WP, aat: Int, q0: Int, comps: Int, comp: WP):
    """One group's terms of the observed information (the note above) added into acc[aat] (lmm_hess_width words).
    VC (mixedmodels/lmm_general_words.mojo): the first q0 random effects have a free covariance, effect a >= q0 the
    variance component comp[a] of `comps`. A component's parameter is the sum of its effects' diagonal entries, so the
    pairs (a, a) of its effects add into one parameter; two of them make a term twice, once in each order. Without VC
    q0, comps and comp are not read."""
    var at = LmmPlaces(wat, p, q)
    lmm_group_solve_w(st, sat, p, q, lw, beta, ws, at)
    var s_at = at.s
    var g_at = at.g
    var h_at = at.h
    var x_at = at.x
    var own = lmm_re_count(q0) if VC else 0  # the free covariance's pairs
    var kpairs = own + q - q0 if VC else lmm_re_count(q)
    var kre = own + comps if VC else kpairs
    var hf = aat
    var bb = hf + kre * p
    var dd = bb + kre
    var rr = dd + kre * kre
    var xa = rr + kre * kre
    var ft = xa + kre * p * p
    for pair1 in range(kpairs):  # small-loop(over the pairs of random effects)
        var j1 = pair1
        var a1 = _pair_row(j1)
        var b1 = j1 - (a1 * (a1 + 1)) // 2
        comptime if VC:
            if pair1 >= own:
                a1 = q0 + pair1 - own
                b1 = a1
                j1 = own + Int(comp[unsafe_offset=a1])
        var s1 = a1 == b1
        var ha1 = ws[unsafe_offset=h_at + a1]
        var hb1 = ws[unsafe_offset=h_at + b1]
        for c in range(p):  # small-loop
            var v = dmul(ws[unsafe_offset=g_at + a1 * p + c], hb1)
            if not s1:
                v = dadd(v, dmul(ws[unsafe_offset=g_at + b1 * p + c], ha1))
            acc[unsafe_offset=hf + j1 * p + c] = dadd(acc[unsafe_offset=hf + j1 * p + c], v)
        var bv = dmul(ha1, hb1)
        if not s1:
            bv = dmul(D64_TWO, bv)
        acc[unsafe_offset=bb + j1] = dadd(acc[unsafe_offset=bb + j1], bv)
        if reml:
            for c in range(p):  # small-loop
                for e in range(p):  # small-loop
                    var v = dmul(ws[unsafe_offset=g_at + a1 * p + c], ws[unsafe_offset=g_at + b1 * p + e])
                    if not s1:
                        v = dadd(v, dmul(ws[unsafe_offset=g_at + b1 * p + c], ws[unsafe_offset=g_at + a1 * p + e]))
                    acc[unsafe_offset=xa + j1 * p * p + c * p + e] = dadd(acc[unsafe_offset=xa + j1 * p * p + c * p + e], v)
        for pair2 in range(pair1 + 1):  # small-loop(the pairs up to the first: the lower triangles)
            var j2 = pair2
            var a2 = _pair_row(j2)
            var b2 = j2 - (a2 * (a2 + 1)) // 2
            comptime if VC:
                if pair2 >= own:
                    a2 = q0 + pair2 - own
                    b2 = a2
                    j2 = own + Int(comp[unsafe_offset=a2])
            var s2 = a2 == b2
            # statsmodels' re = S[b2, a1] z_b1' (+ S[b2, b1] z_a1'), le the same with a2 for b2
            var t1 = dmul(ws[unsafe_offset=s_at + b2 * q + a1], hb1)
            var r1 = dmul(ws[unsafe_offset=s_at + b2 * q + a1], ws[unsafe_offset=s_at + b1 * q + a2])
            if not s1:
                t1 = dadd(t1, dmul(ws[unsafe_offset=s_at + b2 * q + b1], ha1))
                r1 = dadd(r1, dmul(ws[unsafe_offset=s_at + b2 * q + b1], ws[unsafe_offset=s_at + a1 * q + a2]))
            var vt = dmul(D64_TWO, dmul(ws[unsafe_offset=h_at + a2], t1))
            var fv = D64_ZERO
            if reml:
                # tr(Xi (um + um')) = 2 G_a2 Xi u, u = S[b2, a1] G_b1 (+ S[b2, b1] G_a1)
                for e in range(p):  # small-loop
                    var u = dmul(ws[unsafe_offset=s_at + b2 * q + a1], ws[unsafe_offset=g_at + b1 * p + e])
                    if not s1:
                        u = dadd(u, dmul(ws[unsafe_offset=s_at + b2 * q + b1], ws[unsafe_offset=g_at + a1 * p + e]))
                    ws[unsafe_offset=x_at + e] = u
                fv = _xinv_form(ws, g_at + a2 * p, xinv, x_at, p)
            if not s2:
                var t2 = dmul(ws[unsafe_offset=s_at + a2 * q + a1], hb1)
                var r2 = dmul(ws[unsafe_offset=s_at + a2 * q + a1], ws[unsafe_offset=s_at + b1 * q + b2])
                if not s1:
                    t2 = dadd(t2, dmul(ws[unsafe_offset=s_at + a2 * q + b1], ha1))
                    r2 = dadd(r2, dmul(ws[unsafe_offset=s_at + a2 * q + b1], ws[unsafe_offset=s_at + a1 * q + b2]))
                vt = dadd(vt, dmul(D64_TWO, dmul(ws[unsafe_offset=h_at + b2], t2)))
                r1 = dadd(r1, r2)
                if reml:
                    for e in range(p):  # small-loop
                        var u = dmul(ws[unsafe_offset=s_at + a2 * q + a1], ws[unsafe_offset=g_at + b1 * p + e])
                        if not s1:
                            u = dadd(u, dmul(ws[unsafe_offset=s_at + a2 * q + b1], ws[unsafe_offset=g_at + a1 * p + e]))
                        ws[unsafe_offset=x_at + e] = u
                    fv = dadd(fv, _xinv_form(ws, g_at + b2 * p, xinv, x_at, p))
            comptime if VC:
                if j1 == j2 and pair1 != pair2:  # two effects of one component
                    vt = dmul(D64_TWO, vt)
                    r1 = dmul(D64_TWO, r1)
                    fv = dmul(D64_TWO, fv)
            acc[unsafe_offset=dd + j1 * kre + j2] = dadd(acc[unsafe_offset=dd + j1 * kre + j2], vt)
            acc[unsafe_offset=rr + j1 * kre + j2] = dadd(acc[unsafe_offset=rr + j1 * kre + j2], dmul(D64_HALF, r1))
            if reml:
                acc[unsafe_offset=ft + j1 * kre + j2] = dadd(acc[unsafe_offset=ft + j1 * kre + j2], fv)


@always_inline
def _xinv_form(ws: WP, g_at: Int, xinv: WP, u_at: Int, p: Int) -> D64:
    """2 g' Xi u for the p words g at ws[g_at] and u at ws[u_at] (tr(Xi (g u' + u g')), Xi symmetric)."""
    var s = D64_ZERO
    for c in range(p):  # small-loop
        var row = D64_ZERO
        for e in range(p):  # small-loop
            row = dadd(row, dmul(xinv[unsafe_offset=c * p + e], ws[unsafe_offset=u_at + e]))
        s = dadd(s, dmul(ws[unsafe_offset=g_at + c], row))
    return dmul(D64_TWO, s)


@always_inline
def lmm_hess_leaf_w(leaf: Int, g_count: Int, st: WP, p: Int, q: Int, lw: WP, beta: WP, xinv: WP, reml: Bool, ws: WP,
                    parts: WP):
    """Leaf `leaf`'s partial of the observed information (lmm_hess_width words at parts[leaf width]): zeroed, then
    its groups ascending; its workspace is ws[leaf lmm_hess_work_width]."""
    var width = lmm_hess_width(p, q, reml)
    var at = leaf * width
    for k in range(width):  # small-loop
        parts[unsafe_offset=at + k] = D64_ZERO
    var swidth = lmm_stat_width(p, q)
    var g1 = min((leaf + 1) * MMW_LEAF_GROUPS, g_count)
    for g in range(leaf * MMW_LEAF_GROUPS, g1):  # the leaf's groups, ascending
        lmm_hess_group_w(st, g * swidth, p, q, lw, beta, xinv, reml, ws, leaf * lmm_hess_work_width(p, q), parts, at, 0,
                         0, xinv)


@always_inline
def mmw_gj_inverse(a: WP, at: Int, n: Int, inv: WP, iat: Int) -> Bool:
    """inv <- a^-1 by Gauss-Jordan elimination with partial pivoting (the largest |entry| of the column, the first on
    a tie: numpy's inv is LU with partial pivoting), `a` overwritten. False on a pivot that is not > 0 in magnitude."""
    for i in range(n):  # small-loop
        for j in range(n):  # small-loop
            inv[unsafe_offset=iat + i * n + j] = D64_ONE if i == j else D64_ZERO
    for col in range(n):  # small-loop(the pivot columns)
        var piv = col
        var best = dabs(a[unsafe_offset=at + col * n + col])
        for r in range(col + 1, n):  # small-loop
            var v = dabs(a[unsafe_offset=at + r * n + col])
            if dgt(v, best):
                best = v
                piv = r
        if not dgt(best, D64_ZERO):
            return False
        if piv != col:
            for j in range(n):  # small-loop(the row swap)
                var t = a[unsafe_offset=at + col * n + j]
                a[unsafe_offset=at + col * n + j] = a[unsafe_offset=at + piv * n + j]
                a[unsafe_offset=at + piv * n + j] = t
                var t2 = inv[unsafe_offset=iat + col * n + j]
                inv[unsafe_offset=iat + col * n + j] = inv[unsafe_offset=iat + piv * n + j]
                inv[unsafe_offset=iat + piv * n + j] = t2
        var d = a[unsafe_offset=at + col * n + col]
        for j in range(n):  # small-loop
            a[unsafe_offset=at + col * n + j] = ddiv(a[unsafe_offset=at + col * n + j], d)
            inv[unsafe_offset=iat + col * n + j] = ddiv(inv[unsafe_offset=iat + col * n + j], d)
        for r in range(n):  # small-loop(the other rows)
            if r == col:
                continue
            var f = a[unsafe_offset=at + r * n + col]
            for j in range(n):  # small-loop
                a[unsafe_offset=at + r * n + j] = dsub(a[unsafe_offset=at + r * n + j], dmul(f, a[unsafe_offset=at + col * n + j]))
                inv[unsafe_offset=iat + r * n + j] = dsub(inv[unsafe_offset=iat + r * n + j], dmul(f, inv[unsafe_offset=iat + col * n + j]))
    return True


@always_inline
def lmm_hess_cov_w(hp: WP, xvx: WP, xinv: WP, rss: D64, n: Int, p: Int, q: Int, reml: Bool, work: WP,
                   cov: WP) -> Bool:
    """cov = inv(-H) (the note above), (p + k) squared words over the fixed effects and Psi's lower triangle row by row,
    k = lmm_re_count(q), from the folded partial hp (leaf 0), X'V^-1X, its inverse
    Xi and the RSS at the optimum. work: lmm_hess_finish_width words. False when -H is singular (statsmodels'
    np.linalg.inv raises there); cov is then unwritten."""
    return lmm_hess_cov_k_w(hp, xvx, xinv, rss, n - p if reml else n, p, lmm_re_count(q), reml, xinv, False, work, cov)


@always_inline
def lmm_hess_cov_k_w(hp: WP, xvx: WP, xinv: WP, rss: D64, dof: Int, p: Int, k: Int, reml: Bool, free: WP, masked: Bool,
                     work: WP, cov: WP) -> Bool:
    """`lmm_hess_cov_w` for k covariance parameters and the residual degrees of freedom `dof`. `masked`: free[i] is 0
    for a parameter held fixed (the p fixed effects, then the k): its row and column leave the information, and its
    covariance is 0."""
    var w = p + k
    var hf = 0
    var bb = hf + k * p
    var dd = bb + k
    var rr = dd + k * k
    var xa = rr + k * k
    var ft = xa + k * p * p
    var nh = 0
    var inv_at = w * w
    var ql = 2 * w * w
    var fac = dfrom_int(dof)
    var rss2 = dmul(rss, rss)
    for c in range(p):  # small-loop: -H_ff = fac X'V^-1X / rss
        for e in range(p):  # small-loop
            work[unsafe_offset=nh + c * w + e] = ddiv(dmul(fac, xvx[unsafe_offset=c * p + e]), rss)
    for j in range(k):  # small-loop: -H_fr = fac acc / rss, both blocks
        for c in range(p):  # small-loop
            var v = ddiv(dmul(fac, hp[unsafe_offset=hf + j * p + c]), rss)
            work[unsafe_offset=nh + (p + j) * w + c] = v
            work[unsafe_offset=nh + c * w + p + j] = v
    if reml:
        for j in range(k):  # small-loop: Q_j = Xi xtax[j]
            for c in range(p):  # small-loop
                for e in range(p):  # small-loop
                    var s = D64_ZERO
                    for t in range(p):  # small-loop
                        s = dadd(s, dmul(xinv[unsafe_offset=c * p + t], hp[unsafe_offset=xa + j * p * p + t * p + e]))
                    work[unsafe_offset=ql + j * p * p + c * p + e] = s
    for j1 in range(k):  # small-loop: -H_rr, from the lower triangles
        for j2 in range(j1 + 1):  # small-loop
            var dv = ddiv(hp[unsafe_offset=dd + j1 * k + j2], rss)
            var bv = ddiv(dmul(hp[unsafe_offset=bb + j1], hp[unsafe_offset=bb + j2]), rss2)
            var h = dsub(hp[unsafe_offset=rr + j1 * k + j2], dmul(dmul(D64_HALF, fac), dsub(dv, bv)))
            if reml:
                var tr = D64_ZERO
                for c in range(p):  # small-loop: tr(Q_j1 Q_j2)
                    for e in range(p):  # small-loop
                        tr = dadd(tr, dmul(work[unsafe_offset=ql + j1 * p * p + c * p + e], work[unsafe_offset=ql + j2 * p * p + e * p + c]))
                h = dadd(h, dmul(D64_HALF, dsub(tr, hp[unsafe_offset=ft + j1 * k + j2])))
            var neg = dsub(D64_ZERO, h)
            work[unsafe_offset=nh + (p + j1) * w + p + j2] = neg
            work[unsafe_offset=nh + (p + j2) * w + p + j1] = neg
    if masked:
        for i in range(w):  # small-loop(the parameters)
            if dgt(free[unsafe_offset=i], D64_ZERO):
                continue
            for j in range(w):  # small-loop
                work[unsafe_offset=nh + i * w + j] = D64_ZERO
                work[unsafe_offset=nh + j * w + i] = D64_ZERO
            work[unsafe_offset=nh + i * w + i] = D64_ONE
    if not mmw_gj_inverse(work, nh, w, work, inv_at):
        return False
    for c in range(w):  # small-loop
        for e in range(w):  # small-loop
            cov[unsafe_offset=c * w + e] = work[unsafe_offset=inv_at + c * w + e]
    if masked:
        for c in range(w):  # small-loop
            if not dgt(free[unsafe_offset=c], D64_ZERO):
                cov[unsafe_offset=c * w + c] = D64_ZERO
    return True


@always_inline
def lmm_blup_w(g: Int, st: WP, p: Int, q: Int, lw: WP, beta: WP, ws: WP, wat: Int, dst: WP):
    """Group g's BLUP b = L M^-1 L' (Z'y - Z'X beta) into dst[g q] (q words). Workspace at ws[wat]: T, M, t."""
    var sat = g * lmm_stat_width(p, q)
    var zx = sat + q * q
    var zy = zx + q * p
    var t_at = wat
    var m_at = t_at + q * q
    var v_at = m_at + q * q
    lmm_m_factor_w(st, sat, q, lw, ws, t_at, m_at)
    for i in range(q):  # small-loop: t = L' (Z'y - Z'X beta)
        var s = D64_ZERO
        for k in range(q):  # small-loop
            var dot = D64_ZERO
            for c in range(p):  # small-loop (mm_rowdot)
                dot = dadd(dot, dmul(st[unsafe_offset=zx + k * p + c], beta[unsafe_offset=c]))
            var r = dsub(st[unsafe_offset=zy + k], dot)
            s = dadd(s, dmul(lw[unsafe_offset=k * q + i], r))
        ws[unsafe_offset=v_at + i] = s
    mmw_lsolve(ws, m_at, q, ws, v_at)
    mmw_ltsolve(ws, m_at, q, ws, v_at)
    for i in range(q):  # small-loop: b = L t
        var s = D64_ZERO
        for k in range(q):  # small-loop
            s = dadd(s, dmul(lw[unsafe_offset=i * q + k], ws[unsafe_offset=v_at + k]))
        dst[unsafe_offset=g * q + i] = s


@always_inline
def mm_fitted_row_w(i: Int, x: WP, z: WP, codes: I32W, p: Int, q: Int, beta: WP, blups: WP, y: WP, fitted: WP,
                    resid: WP):
    """Row i's x_i . beta + z_i . b_(group of i) and y_i - fitted_i (input order; mm_lmm_fitted, mm_resid)."""
    var fixed = D64_ZERO
    for k in range(p):  # small-loop
        fixed = dadd(fixed, dmul(x[unsafe_offset=i * p + k], beta[unsafe_offset=k]))
    var g = Int(codes[unsafe_offset=i])
    var rand = D64_ZERO
    for a in range(q):  # small-loop
        rand = dadd(rand, dmul(z[unsafe_offset=i * q + a], blups[unsafe_offset=g * q + a]))
    var f = dadd(fixed, rand)
    fitted[unsafe_offset=i] = f
    resid[unsafe_offset=i] = dsub(y[unsafe_offset=i], f)


@always_inline
def mm_gather_part_w(k: Int, src: WP, cols: Int, order: SP, dst: WP, to: Int):
    """Sorted position k's row of the row-major block `src` (the layout's input row order[k]) into dst[to]."""
    var r = Int(order[unsafe_offset=k])
    for c in range(cols):  # small-loop(columns)
        dst[unsafe_offset=to + c] = src[unsafe_offset=r * cols + c]


@always_inline
def mm_gather_row_w(k: Int, src: WP, cols: Int, order: SP, dst: WP):
    """`mm_gather_part_w` where dst has the rows of `src` alone."""
    mm_gather_part_w(k, src, cols, order, dst, k * cols)
