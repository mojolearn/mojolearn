# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of every linear-mixed-model step (GPU-gap round, lane cov-nf-b, 2026-12-01), over float64 words
(core/d64_words.mojo). The host column (mixedmodels/lmm.mojo) and the device column (mixedmodels/lmm_device.mojo)
both call these bodies. Each is the statement-for-statement transcription of the float64 code it replaced (git
history of mixedmodels/lmm.mojo and mixedmodels/common.mojo), so the host words do not change: `mul` is `dmul`,
`logd` is `dlog`, `+ - /` and the root are IEEE, the folds keep their order (rows in order inside a group,
coefficients ascending, leaves of MMW_LEAF_GROUPS groups ascending then the fixed pairwise tree).

THE UNITS. The sufficient statistics: one group per unit (once per fit). One objective evaluation: the factor L of
theta (one thread), the leaves (one thread each), the tree levels (one launch each), the finish (one thread: the
p x p Cholesky, beta, RSS and the objective word). After the optimizer: the covariances (one thread), the BLUPs (one
group per thread), the fitted values (one row per thread).
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_TWO, D64_INF, dadd, dsub, dmul, ddiv, dlog, dgt, dfrom_int,
)
from mixedmodels.gee_words import WP, SP, MMW_LEAF_GROUPS, mmw_chol, mmw_lsolve, mmw_ltsolve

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
        for i in range(n):  # small-loop
            var v = b[bat + i * cols + c]
            for k in range(i):  # small-loop
                v = dsub(v, dmul(l[lat + i * n + k], b[bat + k * cols + c]))
            b[bat + i * cols + c] = ddiv(v, l[lat + i * n + i])


@always_inline
def mmw_chol_logdet(l: WP, lat: Int, n: Int) -> D64:
    """log |L L^T| = 2 sum_i log L_ii (ascending; mm_chol_logdet)."""
    var s = D64_ZERO
    for i in range(n):  # small-loop
        s = dadd(s, dlog(l[lat + i * n + i]))
    return dmul(D64_TWO, s)


@always_inline
def mmw_theta_lower(theta: WP, q: Int, dst: WP):
    """mm_theta_lower: the lower-triangular L (row-major, upper triangle zero) of the row-wise words theta."""
    var t = 0
    for i in range(q):  # small-loop
        for j in range(q):  # small-loop
            if j <= i:
                dst[i * q + j] = theta[t]
                t += 1
            else:
                dst[i * q + j] = D64_ZERO


@always_inline
def lmm_suff_body_w(y: WP, x: WP, z: WP, p: Int, q: Int, starts: SP, g: Int, st: WP):
    """Group g's sufficient statistics into st[g width] (each sum over the group's rows, in order)."""
    var r0 = Int(starts[g])
    var r1 = Int(starts[g + 1])
    var sat = g * lmm_stat_width(p, q)
    var zz = sat
    var zx = zz + q * q
    var zy = zx + q * p
    var xx = zy + q
    var xy = xx + p * p
    var yy = xy + p
    for k in range(lmm_stat_width(p, q)):  # small-loop
        st[sat + k] = D64_ZERO
    for j in range(r0, r1):  # the group's rows, in order
        var yj = y[j]
        for a in range(q):  # small-loop
            var za = z[j * q + a]
            for c in range(q):  # small-loop
                st[zz + a * q + c] = dadd(st[zz + a * q + c], dmul(za, z[j * q + c]))
            for c in range(p):  # small-loop
                st[zx + a * p + c] = dadd(st[zx + a * p + c], dmul(za, x[j * p + c]))
            st[zy + a] = dadd(st[zy + a], dmul(za, yj))
        for a in range(p):  # small-loop
            var xa = x[j * p + a]
            for c in range(p):  # small-loop
                st[xx + a * p + c] = dadd(st[xx + a * p + c], dmul(xa, x[j * p + c]))
            st[xy + a] = dadd(st[xy + a], dmul(xa, yj))
        st[yy] = dadd(st[yy], dmul(yj, yj))


@always_inline
def lmm_m_factor_w(st: WP, sat: Int, q: Int, lw: WP, ws: WP, t_at: Int, m_at: Int):
    """T = Z'Z L, M = I + L' T (lower triangle), then M's Cholesky factor in place (every pivot >= 1 in exact
    arithmetic: I plus a positive semidefinite matrix)."""
    var zz = sat
    for k in range(q):  # small-loop: T = Z'Z L
        for j in range(q):  # small-loop
            var s = D64_ZERO
            for l in range(q):  # small-loop
                s = dadd(s, dmul(st[zz + k * q + l], lw[l * q + j]))
            ws[t_at + k * q + j] = s
    for i in range(q):  # small-loop: M = I + L' T (the lower triangle; the factor reads only it)
        for j in range(q):  # small-loop
            if j <= i:
                var s = D64_ZERO
                for k in range(q):  # small-loop
                    s = dadd(s, dmul(lw[k * q + i], ws[t_at + k * q + j]))
                ws[m_at + i * q + j] = dadd(D64_ONE, s) if i == j else s
            else:
                ws[m_at + i * q + j] = D64_ZERO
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
                s = dadd(s, dmul(lw[k * q + i], st[zx + k * p + c]))
            ws[w_at + i * p + c] = s
        var s2 = D64_ZERO
        for k in range(q):  # small-loop
            s2 = dadd(s2, dmul(lw[k * q + i], st[zy + k]))
        ws[v_at + i] = s2
    mmw_lsolve_cols(ws, m_at, q, ws, w_at, p)
    mmw_lsolve(ws, m_at, q, ws, v_at)
    for a in range(p):  # small-loop
        for c in range(a, p):  # small-loop
            var s = D64_ZERO
            for i in range(q):  # small-loop
                s = dadd(s, dmul(ws[w_at + i * p + a], ws[w_at + i * p + c]))
            var v = dsub(st[xx + a * p + c], s)
            acc[aat + a * p + c] = dadd(acc[aat + a * p + c], v)
            if c != a:
                acc[aat + c * p + a] = dadd(acc[aat + c * p + a], v)
        var s3 = D64_ZERO
        for i in range(q):  # small-loop
            s3 = dadd(s3, dmul(ws[w_at + i * p + a], ws[v_at + i]))
        acc[aat + p * p + a] = dadd(acc[aat + p * p + a], dsub(st[xy + a], s3))
    var s4 = D64_ZERO
    for i in range(q):  # small-loop
        s4 = dadd(s4, dmul(ws[v_at + i], ws[v_at + i]))
    acc[aat + p * p + p] = dadd(acc[aat + p * p + p], dsub(st[yy], s4))
    acc[aat + p * p + p + 1] = dadd(acc[aat + p * p + p + 1], mmw_chol_logdet(ws, m_at, q))


@always_inline
def lmm_leaf_w(leaf: Int, g_count: Int, st: WP, p: Int, q: Int, lw: WP, ws: WP, parts: WP):
    """Leaf `leaf`'s partial (lmm_eval_width words at parts[leaf width]): zeroed, then its groups ascending; its
    workspace is ws[leaf lmm_work_width]."""
    var width = lmm_eval_width(p)
    var at = leaf * width
    for k in range(width):  # small-loop
        parts[at + k] = D64_ZERO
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
        work[k] = parts[k]
    ev[LMM_EV_LOGDET] = parts[p * p + p + 1]
    ev[LMM_EV_RSS] = D64_ZERO
    if not mmw_chol(work, 0, p):
        ev[LMM_EV_F] = D64_INF
        return
    for k in range(p):  # small-loop
        beta[k] = parts[p * p + k]
    mmw_lsolve(work, 0, p, beta, 0)
    mmw_ltsolve(work, 0, p, beta, 0)
    var s = D64_ZERO
    for k in range(p):  # small-loop
        s = dadd(s, dmul(beta[k], parts[p * p + k]))
    var rss = dsub(parts[p * p + p], s)
    ev[LMM_EV_RSS] = rss
    if not dgt(rss, D64_ZERO):
        ev[LMM_EV_F] = D64_INF
        return
    var logdet = parts[p * p + p + 1]
    if reml:
        var dof = dfrom_int(n - p)
        ev[LMM_EV_F] = dadd(dadd(logdet, mmw_chol_logdet(work, 0, p)),
                            dmul(dof, dadd(D64_ONE, dlog(ddiv(dmul(MMW_TWO_PI, rss), dof)))))
    else:
        var nf = dfrom_int(n)
        ev[LMM_EV_F] = dadd(logdet, dmul(nf, dadd(D64_ONE, dlog(ddiv(dmul(MMW_TWO_PI, rss), nf)))))


@always_inline
def lmm_cov_w(parts: WP, p: Int, q: Int, lw: WP, rss: D64, n: Int, reml: Bool, work: WP, cov_fe: WP, cov_re: WP,
              scale_out: WP) -> Bool:
    """After the optimizer: scale = RSS / dof, cov_fe = scale (X'V^-1X)^-1 (mm_spd_inverse: Cholesky, one solve per
    unit vector, the lower triangle mirrored), cov_re = scale L L' (mm_llt). work: p p + p p + p words. False when
    X'V^-1X is singular (nothing written but the scale)."""
    var dof = dfrom_int(n - p) if reml else dfrom_int(n)
    var scale = ddiv(rss, dof)
    scale_out[0] = scale
    var f_at = 0
    var inv_at = p * p
    var col_at = 2 * p * p
    for k in range(p * p):  # small-loop
        work[f_at + k] = parts[k]
    if not mmw_chol(work, f_at, p):
        return False
    for j in range(p):  # small-loop(columns of the inverse)
        for i in range(p):  # small-loop
            work[col_at + i] = D64_ONE if i == j else D64_ZERO
        mmw_lsolve(work, f_at, p, work, col_at)
        mmw_ltsolve(work, f_at, p, work, col_at)
        for i in range(j, p):  # small-loop(the lower triangle of column j)
            work[inv_at + i * p + j] = work[col_at + i]
    for i in range(p):  # small-loop(mirror)
        for j in range(i + 1, p):  # small-loop
            work[inv_at + i * p + j] = work[inv_at + j * p + i]
    for k in range(p * p):  # small-loop
        cov_fe[k] = dmul(scale, work[inv_at + k])
    for i in range(q):  # small-loop
        for j in range(i + 1):  # small-loop
            var s = D64_ZERO
            for k in range(q):  # small-loop
                s = dadd(s, dmul(lw[i * q + k], lw[j * q + k]))
            cov_re[i * q + j] = dmul(scale, s)
            cov_re[j * q + i] = cov_re[i * q + j]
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
                dot = dadd(dot, dmul(st[zx + k * p + c], beta[c]))
            var r = dsub(st[zy + k], dot)
            s = dadd(s, dmul(lw[k * q + i], r))
        ws[v_at + i] = s
    mmw_lsolve(ws, m_at, q, ws, v_at)
    mmw_ltsolve(ws, m_at, q, ws, v_at)
    for i in range(q):  # small-loop: b = L t
        var s = D64_ZERO
        for k in range(q):  # small-loop
            s = dadd(s, dmul(lw[i * q + k], ws[v_at + k]))
        dst[g * q + i] = s


@always_inline
def mm_fitted_row_w(i: Int, x: WP, z: WP, codes: I32W, p: Int, q: Int, beta: WP, blups: WP, y: WP, fitted: WP,
                    resid: WP):
    """Row i's x_i . beta + z_i . b_(group of i) and y_i - fitted_i (input order; mm_lmm_fitted, mm_resid)."""
    var fixed = D64_ZERO
    for k in range(p):  # small-loop
        fixed = dadd(fixed, dmul(x[i * p + k], beta[k]))
    var g = Int(codes[i])
    var rand = D64_ZERO
    for a in range(q):  # small-loop
        rand = dadd(rand, dmul(z[i * q + a], blups[g * q + a]))
    var f = dadd(fixed, rand)
    fitted[i] = f
    resid[i] = dsub(y[i], f)


@always_inline
def mm_gather_row_w(k: Int, src: WP, cols: Int, order: SP, dst: WP):
    """Sorted position k's row of the row-major block `src` (the layout's input row order[k]) into dst[k cols]."""
    var r = Int(order[k])
    for c in range(cols):  # small-loop(columns)
        dst[k * cols + c] = src[r * cols + c]
