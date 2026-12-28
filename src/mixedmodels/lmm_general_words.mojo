# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MixedLM WITH VARIANCE COMPONENTS, FIXED PARAMETERS OR PENALTIES (lane w988, 2026-12-28): the bodies that
mixedmodels/lmm_words.mojo has not, over float64 words, run by mixedmodels/lmm_general.mojo on the host cores and by
mixedmodels/lmm_general_device.mojo as kernels. A plain fit runs mixedmodels/lmm_words.mojo alone.

THE MODEL (statsmodels' `exog_vc`): y_i = X_i beta + Z_i b_i + sum over components c of E_ic u_ic + e_i, b_i ~ N(0,
sigma^2 Psi) of q0 effects, every element of u_ic an independent N(0, sigma^2 gamma_c). It is the linear mixed model
with the random design [Z, E_1, E_2, ..] of q columns and the factor L = diag(L0, tau_1 I, tau_2 I, ..), tau_c^2 =
gamma_c: a group whose E has fewer columns than another's has columns of zeros, which add nothing. So every body of
lmm_words.mojo serves it with that L; the parameters are theta = (L0 row by row, tau).

PARAMETERS HELD FIXED (statsmodels' `free`): a mask over (beta, theta), 0 where the start's value stays. A fixed
coefficient leaves the normal equations: X'V^-1X keeps 1 on its diagonal, and its column times its value goes to the
right side, so the solve returns it, its log-determinant is the free coefficients', and REML counts those alone. A
fixed theta is not searched.

THE PENALTIES, on -2 log-likelihood: + 2 sum w_j beta_j^2 (statsmodels 0.15 base/_penalties.py `L2`: w beta^2 taken from
the log-likelihood) and - 2 a log|Psi| (its `PSD`: -a log|Psi|; plus infinity when Psi is singular). As there
(regression/mixed_linear_model.py `loglike` and the end of `fit`), the coefficients stay the generalized least squares
ones at each covariance: the penalties choose the covariance.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_TWO, D64_HALF, D64_INF, dadd, dsub, dmul, ddiv, dlog, dgt, dabs, dfrom_int,
)
from mixedmodels.gee_words import WP, MMW_LEAF_GROUPS, mmw_chol, mmw_lsolve, mmw_ltsolve
from mixedmodels.lmm_words import (
    MMW_TWO_PI, LMM_EV_F, LMM_EV_RSS, LMM_EV_LOGDET, lmm_re_count, lmm_stat_width, lmm_hess_width_k,
    lmm_hess_work_width, lmm_hess_group_w, mmw_chol_logdet, LmmPlaces, lmm_group_solve_w,
)


@always_inline
def lmg_theta_count(q0: Int, comps: Int) -> Int:
    return lmm_re_count(q0) + comps


@always_inline
def lmg_lower_w(theta: WP, q0: Int, q: Int, comp: WP, dst: WP):
    """L (q x q) of theta: L0's lower triangle row by row, then each component's tau on its effects' diagonal."""
    var t = 0
    for i in range(q):  # small-loop
        for j in range(q):  # small-loop
            var v = D64_ZERO
            if i < q0 and j <= i:
                v = theta[unsafe_offset=t]
                t += 1
            elif i >= q0 and i == j:
                v = theta[unsafe_offset=lmm_re_count(q0) + Int(comp[unsafe_offset=i])]
            dst[unsafe_offset=i * q + j] = v


@always_inline
def _held(free: WP, i: Int) -> Bool:
    return not dgt(free[unsafe_offset=i], D64_ZERO)


@always_inline
def _normal(parts: WP, p: Int, free: WP, dst: WP):
    """X'V^-1X with a fixed coefficient's row and column those of the identity."""
    for i in range(p):  # small-loop
        for j in range(p):  # small-loop
            var v = parts[unsafe_offset=i * p + j]
            if _held(free, i) or _held(free, j):
                v = D64_ONE if i == j else D64_ZERO
            dst[unsafe_offset=i * p + j] = v


@always_inline
def lmg_finish_w(parts: WP, p: Int, n: Int, dof: Int, reml: Bool, free: WP, start: WP, fe_pen: WP, cov_pen: D64, lw: WP,
                 q0: Int, q: Int, work: WP, beta: WP, ev: WP):
    """`lmm_finish_w` for the general fit: beta (the fixed coefficients at the start's values), RSS = (y - X beta)' V^-1
    (y - X beta) and the penalized objective; `dof` n less the free coefficients for REML, else n. work: p p."""
    ev[unsafe_offset=LMM_EV_LOGDET] = parts[unsafe_offset=p * p + p + 1]
    ev[unsafe_offset=LMM_EV_RSS] = D64_ZERO
    ev[unsafe_offset=LMM_EV_F] = D64_INF
    _normal(parts, p, free, work)
    if not mmw_chol(work, 0, p):
        return
    for i in range(p):  # small-loop
        var v = start[unsafe_offset=i]
        if not _held(free, i):
            v = parts[unsafe_offset=p * p + i]
            for j in range(p):  # small-loop
                if _held(free, j):
                    v = dsub(v, dmul(parts[unsafe_offset=i * p + j], start[unsafe_offset=j]))
        beta[unsafe_offset=i] = v
    mmw_lsolve(work, 0, p, beta, 0)
    mmw_ltsolve(work, 0, p, beta, 0)
    var rss = parts[unsafe_offset=p * p + p]
    for i in range(p):  # small-loop: + beta' (X'V^-1X beta - 2 X'V^-1y)
        var s = dmul(D64_TWO, parts[unsafe_offset=p * p + i])
        for j in range(p):  # small-loop
            s = dsub(s, dmul(parts[unsafe_offset=i * p + j], beta[unsafe_offset=j]))
        rss = dsub(rss, dmul(beta[unsafe_offset=i], s))
    ev[unsafe_offset=LMM_EV_RSS] = rss
    if not dgt(rss, D64_ZERO):
        return
    var f = parts[unsafe_offset=p * p + p + 1]
    if reml:
        f = dadd(f, mmw_chol_logdet(work, 0, p))
    var d = dfrom_int(dof)
    f = dadd(f, dmul(d, dadd(D64_ONE, dlog(ddiv(dmul(MMW_TWO_PI, rss), d)))))
    for i in range(p):  # small-loop(the fixed effects' penalty)
        f = dadd(f, dmul(D64_TWO, dmul(fe_pen[unsafe_offset=i], dmul(beta[unsafe_offset=i], beta[unsafe_offset=i]))))
    if dgt(cov_pen, D64_ZERO):
        for a in range(q0):  # small-loop(log|Psi| = 2 sum log |L_aa|)
            var l = dabs(lw[unsafe_offset=a * q + a])
            if not dgt(l, D64_ZERO):
                return
            f = dsub(f, dmul(dmul(dmul(D64_TWO, D64_TWO), cov_pen), dlog(l)))
    ev[unsafe_offset=LMM_EV_F] = f


@always_inline
def _inverse(parts: WP, p: Int, free: WP, work: WP, xinv: WP) -> Bool:
    """X'V^-1X's inverse over the free coefficients (0 elsewhere). work: p p + p. False when it has no factor."""
    _normal(parts, p, free, work)
    if not mmw_chol(work, 0, p):
        return False
    var col = p * p
    for j in range(p):  # small-loop(columns of the inverse)
        for i in range(p):  # small-loop
            work[unsafe_offset=col + i] = D64_ONE if i == j else D64_ZERO
        mmw_lsolve(work, 0, p, work, col)
        mmw_ltsolve(work, 0, p, work, col)
        for i in range(j, p):  # small-loop(column j from its diagonal down, and its mirror)
            var v = D64_ZERO if _held(free, i) or _held(free, j) else work[unsafe_offset=col + i]
            xinv[unsafe_offset=i * p + j] = v
            xinv[unsafe_offset=j * p + i] = v
    return True


@always_inline
def lmg_cov_w(parts: WP, p: Int, q0: Int, q: Int, comps: Int, theta: WP, lw: WP, rss: D64, dof: Int, free: WP, work: WP,
              xinv: WP, cov_re: WP, vcomp: WP, scale_out: WP) -> Bool:
    """`lmm_cov_w` for the general fit: the scale, X'V^-1X's inverse over the free coefficients (0 elsewhere), cov_re =
    scale L0 L0' (q0 x q0) and vcomp = scale tau^2. work: p p + p. False when the information is singular."""
    var scale = ddiv(rss, dfrom_int(dof))
    scale_out[unsafe_offset=0] = scale
    if not _inverse(parts, p, free, work, xinv):
        return False
    for i in range(q0):  # small-loop
        for j in range(i + 1):  # small-loop
            var s = D64_ZERO
            for k in range(q0):  # small-loop
                s = dadd(s, dmul(lw[unsafe_offset=i * q + k], lw[unsafe_offset=j * q + k]))
            cov_re[unsafe_offset=i * q0 + j] = dmul(scale, s)
            cov_re[unsafe_offset=j * q0 + i] = cov_re[unsafe_offset=i * q0 + j]
    for c in range(comps):  # small-loop
        var tau = theta[unsafe_offset=lmm_re_count(q0) + c]
        vcomp[unsafe_offset=c] = dmul(scale, dmul(tau, tau))
    return True


@always_inline
def lmg_hess_leaf_w(leaf: Int, g_count: Int, st: WP, p: Int, q0: Int, q: Int, comps: Int, comp: WP, lw: WP, beta: WP,
                    xinv: WP, reml: Bool, ws: WP, parts: WP):
    """`lmm_hess_leaf_w` in the parameters (beta, Psi's lower triangle, gamma)."""
    var width = lmm_hess_width_k(p, lmg_theta_count(q0, comps), reml)
    var at = leaf * width
    for k in range(width):  # small-loop
        parts[unsafe_offset=at + k] = D64_ZERO
    var swidth = lmm_stat_width(p, q)
    for g in range(leaf * MMW_LEAF_GROUPS, min((leaf + 1) * MMW_LEAF_GROUPS, g_count)):  # the leaf's groups, ascending
        lmm_hess_group_w[True](st, g * swidth, p, q, lw, beta, xinv, reml, ws, leaf * lmm_hess_work_width(p, q), parts,
                               at, q0, comps, comp)


# ---------------------------------------------------------------- the objective's gradient (lane w1054)
#
# THE GRADIENT of the penalized profiled objective f in theta, for the methods that need one. V moves by Z dPsi Z', and
# with a group's S = Z'V^-1Z, G = Z'V^-1X, h = Z'V^-1 (y - X beta) and Xi = (X'V^-1X)^-1 (free coefficients):
#   d log|V| = tr(S dPsi),   d log|X'V^-1X| = -tr(G Xi G' dPsi) (REML),   d RSS = -h' dPsi h (beta minimizes RSS),
#   d beta = -Xi G' dPsi h, so the fixed effects' penalty 2 sum w beta^2 moves by -m' dPsi h, m = G Xi (4 w beta).
# So df = tr(E dPsi) - (dof / RSS) tr(B dPsi), E = sum of S - G Xi G' - (m h' + h m') / 2 and B = sum of h h', both
# symmetric, and with Psi = L L': df / dL_ab = 2 (D L)_ab, D = E - (dof / RSS) B. cov_pen adds -4 a / L_aa on the
# diagonal of L0; a component's tau stands on its effects' diagonal, whose derivatives add.


@always_inline
def lmg_grad_width(q: Int) -> Int:
    """Words of one leaf's partial: E, then B (q q each, their lower triangles used)."""
    return 2 * q * q


@always_inline
def lmg_grad_ready_w(parts: WP, p: Int, free: WP, fe_pen: WP, beta: WP, work: WP, xinv: WP):
    """What every leaf reads: Xi (p p), then 4 w beta (p). work: p p + p. The objective was finite here, so X'V^-1X has
    a factor."""
    if not _inverse(parts, p, free, work, xinv):
        for k in range(p * p):  # small-loop
            xinv[unsafe_offset=k] = D64_ZERO
    for i in range(p):  # small-loop
        xinv[unsafe_offset=p * p + i] = dmul(dmul(D64_TWO, D64_TWO), dmul(fe_pen[unsafe_offset=i], beta[unsafe_offset=i]))


@always_inline
def lmg_grad_leaf_w(leaf: Int, g_count: Int, st: WP, p: Int, q: Int, lw: WP, beta: WP, xinv: WP, reml: Bool, ws: WP,
                    parts: WP):
    """Leaf `leaf`'s partial of E and B: zeroed, then its groups ascending; workspace ws[leaf lmm_hess_work_width]."""
    var e_at = leaf * lmg_grad_width(q)
    var b_at = e_at + q * q
    for k in range(lmg_grad_width(q)):  # small-loop
        parts[unsafe_offset=e_at + k] = D64_ZERO
    var at = LmmPlaces(leaf * lmm_hess_work_width(p, q), p, q)
    for g in range(leaf * MMW_LEAF_GROUPS, min((leaf + 1) * MMW_LEAF_GROUPS, g_count)):  # the leaf's groups, ascending
        lmm_group_solve_w(st, g * lmm_stat_width(p, q), p, q, lw, beta, ws, at)
        for a in range(q):  # small-loop(the random effects)
            var m = D64_ZERO
            for c in range(p):  # small-loop: x = Xi G_a, m_a = x' (4 w beta)
                var s = D64_ZERO
                for e in range(p):  # small-loop
                    s = dadd(s, dmul(xinv[unsafe_offset=c * p + e], ws[unsafe_offset=at.g + a * p + e]))
                ws[unsafe_offset=at.x + c] = s
                m = dadd(m, dmul(s, xinv[unsafe_offset=p * p + c]))
            ws[unsafe_offset=at.v + a] = m  # v was read by the group's solve
            for b in range(a + 1):  # small-loop(the lower triangle)
                var v = ws[unsafe_offset=at.s + a * q + b]
                if reml:
                    for c in range(p):  # small-loop
                        v = dsub(v, dmul(ws[unsafe_offset=at.x + c], ws[unsafe_offset=at.g + b * p + c]))
                var cross = dadd(dmul(m, ws[unsafe_offset=at.h + b]),
                                 dmul(ws[unsafe_offset=at.v + b], ws[unsafe_offset=at.h + a]))
                v = dsub(v, dmul(D64_HALF, cross))
                var k = a * q + b
                parts[unsafe_offset=e_at + k] = dadd(parts[unsafe_offset=e_at + k], v)
                parts[unsafe_offset=b_at + k] = dadd(parts[unsafe_offset=b_at + k],
                                                     dmul(ws[unsafe_offset=at.h + a], ws[unsafe_offset=at.h + b]))


@always_inline
def lmg_grad_finish_w(hp: WP, rss: D64, dof: Int, cov_pen: D64, lw: WP, q0: Int, q: Int, comps: Int, comp: WP, dst: WP):
    """df / dtheta from the folded partial hp (leaf 0): L0's lower triangle row by row, then the components' taus."""
    var fac = ddiv(dfrom_int(dof), rss)
    var own = lmm_re_count(q0)
    for c in range(comps):  # small-loop
        dst[unsafe_offset=own + c] = D64_ZERO
    var t = 0
    for a in range(q):  # small-loop(the random effects)
        for b in range(a + 1 if a < q0 else 1):  # small-loop(row a of L0; a component's effect has its diagonal)
            var col = b if a < q0 else a
            var s = D64_ZERO
            for k in range(col, q0 if a < q0 else a + 1):  # small-loop: (D L)_a,col, L lower triangular
                var i = max(a, k) * q + min(a, k)
                var d = dsub(hp[unsafe_offset=i], dmul(fac, hp[unsafe_offset=q * q + i]))
                s = dadd(s, dmul(d, lw[unsafe_offset=k * q + col]))
            var v = dmul(D64_TWO, s)
            if a >= q0:
                var to = own + Int(comp[unsafe_offset=a])
                dst[unsafe_offset=to] = dadd(dst[unsafe_offset=to], v)
                continue
            if col == a and dgt(cov_pen, D64_ZERO):
                v = dsub(v, ddiv(dmul(dmul(D64_TWO, D64_TWO), cov_pen), lw[unsafe_offset=a * q + a]))
            dst[unsafe_offset=t] = v
            t += 1
