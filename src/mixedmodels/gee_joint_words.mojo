# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE JACOBIAN OF A GEE FIT'S ESTIMATING EQUATIONS at its answer (lane w1116), over float64 words: one body for the
host column (mixedmodels/gee_joint.mojo) and the device column (mixedmodels/gee_joint_device.mojo), as
mixedmodels/gee_words.mojo's bodies are. Nothing here is reached by a fit: it runs when `score_jacobian`,
`score_residual` or `dep_params_held` is first read (mixedmodels/mixedmodels_member.mojo `_gee_joint`).

THE SYSTEM. A fit's answer (beta, alpha) is the solution of
    F_k(beta, alpha) = U_k = sum_i X~_i' R_i(alpha)^-1 r~_i = 0,    k < p,
    F_p(beta, alpha) = alpha - h(beta) = 0,
U the estimating function of mixedmodels/gee.mojo's note (canonical links, no weights) and h the dependence
parameter's estimator from the Pearson residuals at beta (`gee_alpha_w`). Its Jacobian, (p + 1) x (p + 1) row-major:
    J[k][l] = dU_k / d beta_l = -B_kl + C_kl,    J[k][p] = dU_k / d alpha,
    J[p][l] = -dh / d beta_l,                     J[p][p] = 1.
B = sum_i X~_i' R_i^-1 X~_i is the matrix the fit steps with. It is the whole of -dU / d beta only for the Gaussian
family or independence; elsewhere the scaled rows and the residuals move with beta inside R^-1 and C holds what B
leaves out.

THE ROW. With mu_j the mean, v_j its variance, s_j = sqrt(v_j) and a_j = v'(mu_j) / 2 (0 Gaussian, 1/2 - mu_j
binomial, 1/2 Poisson), the canonical link gives d mu_j / d beta_l = v_j x_jl, so for the row's words
    p_j = s_j x_j (the scaled row),  q_j = a_j x_j,  r_j the Pearson residual,  t_j = p_j + q_j r_j:
    d p_jk / d beta_l = q_jl p_jk,        d r_j / d beta_l = -t_jl.
Hence C_kl = sum_i sum_jj' M_jj' (q_jl p_jk r_j' - p_jk q_j'l r_j'), M = R_i^-1, which is 0 at independence, and in
closed form, one pass over the group's rows:
  * exchangeable, c = alpha / (1 - alpha + m alpha), with the group's sums SP_k = sum p_jk, SQ_l = sum q_jl r_j,
    Sr = sum r_j, G_kl = sum p_jk q_jl, E_k = sum p_jk r_j:
        C_kl     = c / (1 - alpha) (SP_k SQ_l - Sr G_kl),
        dU_k/da  = (E_k - c SP_k Sr) / (1 - alpha)^2 - SP_k Sr / ((1 - alpha) (1 - alpha + m alpha)^2);
  * AR(1), over the pairs of rows that follow one another (j - 1, j):
        C_kl     = alpha / (1 - alpha^2) sum_pairs (q_(j-1)l - q_jl) (p_jk r_(j-1) - p_(j-1)k r_j),
        dU_k/da  = (2 alpha I_k - A_k) / (1 - alpha^2) + 2 alpha (N_k + alpha^2 I_k - alpha A_k) / (1 - alpha^2)^2,
    N_k = sum p_jk r_j, I_k the same over the rows with one on each side, A_k = sum_pairs (p_(j-1)k r_j + p_jk r_(j-1));
    a one-row group adds nothing.
THE ESTIMATOR'S ROW (h of `gee_alpha_w`; the residual sums of `gee_resid_body_w`):
  * exchangeable: h = (P / phi) / (pairs - ddof), phi = SS / (n - ddof), SS = sum r^2, P = sum_i (Sr_i^2 - ss_i) / 2:
        dSS_l = -2 sum_j r_j t_jl,    dP_l = -sum_i (Sr_i sum_j t_jl - sum_j r_j t_jl),
        dh_l = (dP_l - (P / SS) dSS_l) / (phi (pairs - ddof));
  * AR(1): h = L1 / L0, L1 = sum_i adj_i / (m_i - 1), L0 = sum_i ss_i / m_i (groups m_i > 1), adj_i = sum_pairs r_(j-1) r_j:
        dL1_l = -sum_i [sum_pairs (t_(j-1)l r_j + r_(j-1) t_jl)] / (m_i - 1),    dL0_l = -2 sum_i [sum_j r_j t_jl] / m_i,
        dh_l = (dL1_l - h dL0_l) / L0.
A dependence parameter that the fit does not estimate (independence, update_dep False), that sits on one of its
clamps, or that the estimator's guard set to 0 does not move with beta: its row is (0, .., 0, 1) and the held code
says which (GEE_HELD_*). NOT DIFFERENTIATED: the clamp of the linear predictor inside the mean (at +-30 for the
binomial family, 700 for Poisson); a row there is read as if it were not clamped.

THE FOLD is the fit's: rows of a group in order, the groups of a leaf ascending, the leaves by the fixed pairwise
tree (`mmw_tree_pair`), so both columns compute the same words.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, dadd, dsub, dmul, ddiv, dneg, dlt, dgt, dcanon, dfrom_int, disnan,
)
from mixedmodels.gee_words import (
    WP, SP, MMW_FAMILY_BINOMIAL, MMW_FAMILY_POISSON, MMW_COV_EXCHANGEABLE, MMW_COV_AR1, MMW_ALPHA_HI, MMW_ALPHA_GAP,
    MMW_LEAF_GROUPS, mmw_dot, mmw_sqrt, mmw_mean, mmw_variance, gee_work_width, gee_group_body_w,
)

#: `dep_params_held`: why the dependence parameter's row is, or is not, the estimator's derivative
comptime GEE_HELD_FREE = 0     # estimated, strictly inside its clamps: the row is -dh / d beta
comptime GEE_HELD_UPPER = 1    # on (or past) the upper clamp
comptime GEE_HELD_LOWER = -1   # on (or past) the lower clamp
comptime GEE_HELD_ZERO = 2     # the estimator's guard gave 0 (no pairs left after ddof, a scale that is not positive)
comptime GEE_HELD_FIXED = 3    # not estimated: independence, or update_dep False


@always_inline
def gee_joint_width(p: Int) -> Int:
    """Words of a leaf's partial: B (p p) and u (p) as `gee_group_body_w` adds them, C (p p), dU / d alpha (p), the
    estimator's three sums (`gee_resid_body_w`'s), then the two rows of their derivatives (2 p)."""
    return 2 * p * p + 4 * p + 3


@always_inline
def gee_joint_out(p: Int) -> Int:
    """Words `gee_joint_close_w` writes: J ((p + 1)^2), F (p + 1), the held code, the estimator's value."""
    return (p + 1) * (p + 1) + p + 3


@always_inline
def gee_joint_work(p: Int) -> Int:
    """Words of a leaf's workspace: `gee_group_body_w`'s, then the current and the previous row (3 p + 1 each: p, q,
    t, r), eight sums of p words (SP, SQ, ST, RT, E, I, A, DA) and G (p p)."""
    return gee_work_width(p) + p * p + 14 * p + 2


@always_inline
def gee_joint_row_w(family: Int, y: WP, x: WP, off: WP, p: Int, beta: WP, j: Int, ws: WP, at: Int):
    """Row j's words at ws[at] (THE ROW): p_j (p words), q_j (p), t_j (p), then r_j. p_j and r_j are
    `gee_scaled_row_w`'s, by its statements."""
    var mu = mmw_mean(family, dadd(mmw_dot(x, j * p, beta, 0, p), off[unsafe_offset=j]))
    var s = mmw_sqrt(mmw_variance(family, mu))
    var r = ddiv(dsub(y[unsafe_offset=j], mu), s)
    var a = D64_ZERO
    if family == MMW_FAMILY_BINOMIAL:
        a = dsub(D64_HALF, mu)
    elif family == MMW_FAMILY_POISSON:
        a = D64_HALF
    for k in range(p):  # small-loop(coefficients)
        var xk = x[unsafe_offset=j * p + k]
        var pk = dmul(s, xk)
        var qk = dmul(a, xk)
        ws[unsafe_offset=at + k] = pk
        ws[unsafe_offset=at + p + k] = qk
        ws[unsafe_offset=at + 2 * p + k] = dadd(pk, dmul(qk, r))
    ws[unsafe_offset=at + 3 * p] = r


@always_inline
def gee_joint_group_w(family: Int, cov: Int, alpha: D64, y: WP, x: WP, off: WP, p: Int, r0: Int, r1: Int, beta: WP,
                      ws: WP, wat: Int, acc: WP, aat: Int):
    """One group's part of a leaf's partial at acc[aat] (`gee_joint_width`): B and u by the fit's own body, then, for
    a structure with a parameter, C, dU / d alpha, the estimator's sums and their derivatives (the module note's
    formulas). The workspace at ws[wat] is `gee_joint_work` words."""
    gee_group_body_w(family, cov, alpha, y, x, off, p, r0, r1, beta, False, ws, wat, acc, aat)
    if cov != MMW_COV_EXCHANGEABLE and cov != MMW_COV_AR1:
        return
    var m = r1 - r0
    var cur = wat + gee_work_width(p)
    var prv = cur + 3 * p + 1
    var sp_at = prv + 3 * p + 1
    var sq_at = sp_at + p
    var st_at = sq_at + p
    var rt_at = st_at + p
    var e_at = rt_at + p
    var i_at = e_at + p
    var pa_at = i_at + p
    var da_at = pa_at + p
    var g_at = da_at + p
    for k in range(8 * p + p * p):  # small-loop(the group's sums)
        ws[unsafe_offset=sp_at + k] = D64_ZERO
    var ss = D64_ZERO
    var sr = D64_ZERO
    var adj = D64_ZERO
    var exchangeable = cov == MMW_COV_EXCHANGEABLE
    for j in range(r0, r1):  # the group's rows, in order
        gee_joint_row_w(family, y, x, off, p, beta, j, ws, cur)
        var r = ws[unsafe_offset=cur + 3 * p]
        ss = dadd(ss, dmul(r, r))
        sr = dadd(sr, r)
        var inside = j > r0 and j < r1 - 1
        for k in range(p):  # small-loop(coefficients)
            var pk = ws[unsafe_offset=cur + k]
            var pr = dmul(pk, r)
            ws[unsafe_offset=rt_at + k] = dadd(ws[unsafe_offset=rt_at + k], dmul(r, ws[unsafe_offset=cur + 2 * p + k]))
            ws[unsafe_offset=e_at + k] = dadd(ws[unsafe_offset=e_at + k], pr)
            if exchangeable:
                ws[unsafe_offset=sp_at + k] = dadd(ws[unsafe_offset=sp_at + k], pk)
                ws[unsafe_offset=sq_at + k] = dadd(ws[unsafe_offset=sq_at + k], dmul(ws[unsafe_offset=cur + p + k], r))
                ws[unsafe_offset=st_at + k] = dadd(ws[unsafe_offset=st_at + k], ws[unsafe_offset=cur + 2 * p + k])
                for l in range(p):  # small-loop(coefficients)
                    ws[unsafe_offset=g_at + k * p + l] = dadd(ws[unsafe_offset=g_at + k * p + l],
                                                              dmul(pk, ws[unsafe_offset=cur + p + l]))
            elif inside:
                ws[unsafe_offset=i_at + k] = dadd(ws[unsafe_offset=i_at + k], pr)
        if not exchangeable:
            if j > r0:
                var rp = ws[unsafe_offset=prv + 3 * p]
                adj = dadd(adj, dmul(rp, r))
                for k in range(p):  # small-loop(coefficients)
                    var pk = ws[unsafe_offset=cur + k]
                    var ppk = ws[unsafe_offset=prv + k]
                    ws[unsafe_offset=pa_at + k] = dadd(ws[unsafe_offset=pa_at + k], dadd(dmul(ppk, r), dmul(pk, rp)))
                    ws[unsafe_offset=da_at + k] = dsub(ws[unsafe_offset=da_at + k],
                                                       dadd(dmul(ws[unsafe_offset=prv + 2 * p + k], r),
                                                            dmul(rp, ws[unsafe_offset=cur + 2 * p + k])))
                    var cross = dsub(dmul(pk, rp), dmul(ppk, r))
                    for l in range(p):  # small-loop(coefficients)
                        var step = dsub(ws[unsafe_offset=prv + p + l], ws[unsafe_offset=cur + p + l])
                        ws[unsafe_offset=g_at + k * p + l] = dadd(ws[unsafe_offset=g_at + k * p + l], dmul(step, cross))
            for k in range(3 * p + 1):  # small-loop(the row's words)
                ws[unsafe_offset=prv + k] = ws[unsafe_offset=cur + k]
    var c_at = aat + p * p + p
    var a_at = c_at + p * p
    var s_at = a_at + p
    var d0_at = s_at + 3
    var d1_at = d0_at + p
    acc[unsafe_offset=s_at] = dadd(acc[unsafe_offset=s_at], ss)
    if exchangeable:
        var less = dsub(D64_ONE, alpha)
        var spread = dadd(less, dmul(dfrom_int(m), alpha))
        var share = ddiv(alpha, spread)
        var factor = ddiv(share, less)
        for k in range(p):  # small-loop(coefficients)
            var spk = ws[unsafe_offset=sp_at + k]
            for l in range(p):  # small-loop(coefficients)
                var v = dsub(dmul(spk, ws[unsafe_offset=sq_at + l]), dmul(sr, ws[unsafe_offset=g_at + k * p + l]))
                acc[unsafe_offset=c_at + k * p + l] = dadd(acc[unsafe_offset=c_at + k * p + l], dmul(factor, v))
            var both = dmul(spk, sr)
            var first = ddiv(dsub(ws[unsafe_offset=e_at + k], dmul(share, both)), dmul(less, less))
            var second = ddiv(both, dmul(less, dmul(spread, spread)))
            acc[unsafe_offset=a_at + k] = dadd(acc[unsafe_offset=a_at + k], dsub(first, second))
            var rt = ws[unsafe_offset=rt_at + k]
            acc[unsafe_offset=d0_at + k] = dsub(acc[unsafe_offset=d0_at + k], dadd(rt, rt))
            acc[unsafe_offset=d1_at + k] = dsub(acc[unsafe_offset=d1_at + k], dsub(dmul(sr, ws[unsafe_offset=st_at + k]), rt))
        acc[unsafe_offset=s_at + 1] = dadd(acc[unsafe_offset=s_at + 1], dmul(D64_HALF, dsub(dmul(sr, sr), ss)))
        acc[unsafe_offset=s_at + 2] = dadd(acc[unsafe_offset=s_at + 2], dfrom_int((m * (m - 1)) // 2))
    elif m > 1:
        var square = dmul(alpha, alpha)
        var less = dsub(D64_ONE, square)
        var factor = ddiv(alpha, less)
        var twice = dadd(alpha, alpha)
        var pairs = dfrom_int(m - 1)
        var rows = dfrom_int(m)
        for k in range(p):  # small-loop(coefficients)
            for l in range(p):  # small-loop(coefficients)
                acc[unsafe_offset=c_at + k * p + l] = dadd(acc[unsafe_offset=c_at + k * p + l],
                                                           dmul(factor, ws[unsafe_offset=g_at + k * p + l]))
            var ik = ws[unsafe_offset=i_at + k]
            var ak = ws[unsafe_offset=pa_at + k]
            var top = dsub(dadd(ws[unsafe_offset=e_at + k], dmul(square, ik)), dmul(alpha, ak))
            var moved = dadd(ddiv(dsub(dmul(twice, ik), ak), less), ddiv(dmul(twice, top), dmul(less, less)))
            acc[unsafe_offset=a_at + k] = dadd(acc[unsafe_offset=a_at + k], moved)
            var rt = ws[unsafe_offset=rt_at + k]
            acc[unsafe_offset=d0_at + k] = dsub(acc[unsafe_offset=d0_at + k], ddiv(dadd(rt, rt), rows))
            acc[unsafe_offset=d1_at + k] = dadd(acc[unsafe_offset=d1_at + k], ddiv(ws[unsafe_offset=da_at + k], pairs))
        acc[unsafe_offset=s_at + 1] = dadd(acc[unsafe_offset=s_at + 1], ddiv(adj, pairs))
        acc[unsafe_offset=s_at + 2] = dadd(acc[unsafe_offset=s_at + 2], ddiv(ss, rows))


@always_inline
def gee_joint_leaf_w(leaf: Int, g_count: Int, family: Int, cov: Int, alpha: D64, y: WP, x: WP, off: WP, p: Int,
                     starts: SP, beta: WP, ws: WP, parts: WP, width: Int):
    """Leaf `leaf`'s partial (`width` = gee_joint_width words at parts[width leaf]): zeroed, then its groups in
    ascending order; its workspace is ws[leaf gee_joint_work]."""
    var at = leaf * width
    for k in range(width):  # small-loop
        parts[unsafe_offset=at + k] = D64_ZERO
    var wsize = gee_joint_work(p)
    var g1 = min((leaf + 1) * MMW_LEAF_GROUPS, g_count)
    for g in range(leaf * MMW_LEAF_GROUPS, g1):  # the leaf's groups, ascending
        gee_joint_group_w(family, cov, alpha, y, x, off, p, Int(starts[unsafe_offset=g]),
                          Int(starts[unsafe_offset=g + 1]), beta, ws, leaf * wsize, parts, at)


@always_inline
def gee_joint_close_w(tot: WP, p: Int, n: Int, ddof: Int, cov: Int, max_size: Int, estimated: Bool, alpha: D64,
                      dst: WP):
    """The folded sums (leaf 0's words) into dst (`gee_joint_out` words): J row-major ((p + 1)^2), then F (p + 1: U at
    the answer, then alpha less the estimator's value there), the held code and the estimator's value before its
    clamps (0 where the guard answered, or nothing is estimated). The estimator's tests are `gee_alpha_w`'s, in its
    order and on its words."""
    var w = p + 1
    var c_at = p * p + p
    var a_at = c_at + p * p
    var s_at = a_at + p
    var d0_at = s_at + 3
    var d1_at = d0_at + p
    var f_at = w * w
    for k in range(p):  # small-loop(coefficients)
        for l in range(p):  # small-loop(coefficients)
            dst[unsafe_offset=k * w + l] = dsub(tot[unsafe_offset=c_at + k * p + l], tot[unsafe_offset=k * p + l])
        dst[unsafe_offset=k * w + p] = tot[unsafe_offset=a_at + k]
        dst[unsafe_offset=p * w + k] = D64_ZERO
        dst[unsafe_offset=f_at + k] = tot[unsafe_offset=p * p + k]
    dst[unsafe_offset=p * w + p] = D64_ONE
    dst[unsafe_offset=f_at + p] = D64_ZERO
    var held = dfrom_int(GEE_HELD_FIXED)
    var value = D64_ZERO
    if estimated:
        var a = D64_ZERO
        var ratio = D64_ZERO
        var under = D64_ONE
        var answered = True
        if cov == MMW_COV_AR1:
            if not dgt(tot[unsafe_offset=s_at + 2], D64_ZERO):
                answered = False
            else:
                a = ddiv(tot[unsafe_offset=s_at + 1], tot[unsafe_offset=s_at + 2])
                ratio = a
                under = tot[unsafe_offset=s_at + 2]
        else:
            var phi = ddiv(tot[unsafe_offset=s_at], dfrom_int(n - ddof))
            var denom = dsub(tot[unsafe_offset=s_at + 2], dfrom_int(ddof))
            if not dgt(denom, D64_ZERO) or not dgt(phi, D64_ZERO):
                answered = False
            else:
                a = ddiv(ddiv(tot[unsafe_offset=s_at + 1], phi), denom)
                ratio = ddiv(tot[unsafe_offset=s_at + 1], tot[unsafe_offset=s_at])
                under = dmul(phi, denom)
        if answered and disnan(a):
            answered = False
        var applied = D64_ZERO
        if not answered:
            held = dfrom_int(GEE_HELD_ZERO)
        else:
            value = a
            var hi = MMW_ALPHA_HI
            var lo = dneg(MMW_ALPHA_HI)
            if cov == MMW_COV_EXCHANGEABLE and max_size > 1:
                lo = dadd(ddiv(dneg(D64_ONE), dfrom_int(max_size - 1)), MMW_ALPHA_GAP)
            if not dlt(a, hi):
                held = D64_ONE
                applied = hi
            elif not dgt(a, lo):
                held = dneg(D64_ONE)
                applied = lo
            else:
                held = D64_ZERO
                applied = a
                for l in range(p):  # small-loop(coefficients)
                    var moved = dsub(tot[unsafe_offset=d1_at + l], dmul(ratio, tot[unsafe_offset=d0_at + l]))
                    dst[unsafe_offset=p * w + l] = dneg(ddiv(moved, under))
        dst[unsafe_offset=f_at + p] = dsub(alpha, applied)
    dst[unsafe_offset=f_at + w] = held
    dst[unsafe_offset=f_at + w + 1] = dcanon(value)
