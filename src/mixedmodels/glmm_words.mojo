# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of every generalized-linear-mixed-model step (GPU-gap round, lane cov-nf-b, 2026-12-01), over
float64 words (core/d64_words.mojo). The host column (mixedmodels/glmm.mojo) and the device column
(mixedmodels/glmm_device.mojo) both call these bodies. Each is the statement-for-statement transcription of the
float64 code it replaced (git history of mixedmodels/glmm.mojo and mixedmodels/common.mojo), so the host words of the
fit do not change. ONE EXCEPTION, BITS CHANGE: the Poisson log-likelihood's constant sum log y! was `log_gamma(y + 1)`
(core/tails64.mojo, a host-only float64 routine); it is now `glmm_log_factorial_w`, a pinned definition both columns
compute (the exact sum of logs for y <= 64, Stirling's series to the 1 / (1680 y^7) term beyond), so `llf`, `aic` and
`bic` of a Poisson fit change in the last bits on every column together; the fit itself does not. (Lane w530-t1: log y!
is now the product's one float64 log-gamma, core/special_d64.mojo `sd_gammaln`, which runs on every column.)

THE UNITS. One objective evaluation: one thread per leaf of MMW_LEAF_GROUPS groups (each group's inner Newton search
for its mode is that thread's serial loop over its own rows), the tree levels, the finish word. After the
optimizer: the information (one thread per leaf, then the tree), the covariances (one thread), the conditional
modes (one thread per group), the fitted means (one thread per row), the log-factorial constant (one thread per leaf
of MMW_ROW_CHUNK rows, then the tree).
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_INF, dadd, dsub, dmul, ddiv, dexp, dlog, dabs, dlt, dle, dgt,
    dfrom_int, dneg,
)
from mixedmodels.gee_words import (
    WP, SP, MMW_LEAF_GROUPS, MMW_FAMILY_BINOMIAL, MMW_FAMILY_POISSON, MMW_POISSON_ETA_CAP, mmw_dot, mmw_mean,
    mmw_variance, mmw_chol, mmw_lsolve, mmw_ltsolve,
)
from mixedmodels.lmm_words import I32W, mmw_lsolve_cols, mmw_chol_logdet
from core.special_d64 import sd_gammaln  # lane w530-t1: the one float64 log-gamma

comptime GLMM_INNER_STEPS_W = 50
comptime GLMM_HALVINGS_W = 30
#: GLMM_INNER_TOL 1e-10 as its word
comptime GLMM_INNER_TOL_W = UInt64(0x3DDB7CDFD9D7BDBB)
#: rows per leaf of a row sum (mixedmodels/common.mojo MM_ROW_CHUNK)
comptime MMW_ROW_CHUNK = 4096


@always_inline
def mmw_negll(family: Int, y: D64, eta: D64) -> D64:
    """mm_negll_body: binomial softplus(eta) - y eta (the side that does not overflow), Poisson exp(eta) - y eta
    (eta clamped at 700 inside exp), Gaussian (y - eta)^2 / 2."""
    if family == MMW_FAMILY_BINOMIAL:
        var soft = D64_ZERO
        if dgt(eta, D64_ZERO):
            soft = dadd(eta, dlog(dadd(D64_ONE, dexp(dneg(eta)))))
        else:
            soft = dlog(dadd(D64_ONE, dexp(eta)))
        return dsub(soft, dmul(y, eta))
    if family == MMW_FAMILY_POISSON:
        var e = eta
        if dgt(e, MMW_POISSON_ETA_CAP):
            e = MMW_POISSON_ETA_CAP
        return dsub(dexp(e), dmul(y, eta))
    var r = dsub(y, eta)
    return dmul(D64_HALF, dmul(r, r))


# THE STEPS OF A GROUP'S SEARCH. `glmm_group_body_w` below makes them for a short group in one thread;
# mixedmodels/glmm_blocks_words.mojo makes the sums over a long group's rows a block a thread and calls the same steps.


@always_inline
def glmm_row_w(j: Int, x: WP, z: WP, p: Int, q: Int, point: WP, lw: WP, xb: WP, zl: WP):
    """Row j's x_j . beta and its row of Z L, once per evaluation."""
    xb[unsafe_offset=j] = mmw_dot(x, j * p, point, 0, p)
    for a in range(q):  # small-loop
        var s = D64_ZERO
        for k in range(q):  # small-loop
            s = dadd(s, dmul(z[unsafe_offset=j * q + k], lw[unsafe_offset=k * q + a]))
        zl[unsafe_offset=j * q + a] = s


@always_inline
def glmm_rows_h_w(family: Int, y: WP, xb: WP, zl: WP, q: Int, j0: Int, j1: Int, u: WP, uat: Int) -> D64:
    """The terms of h(u) of the rows j0 .. j1 - 1, in order."""
    var s = D64_ZERO
    for j in range(j0, j1):  # the rows, in order
        var eta = dadd(xb[unsafe_offset=j], mmw_dot(zl, j * q, u, uat, q))
        s = dadd(s, mmw_negll(family, y[unsafe_offset=j], eta))
    return s


@always_inline
def glmm_penalized_w(s: D64, q: Int, u: WP, uat: Int) -> D64:
    """h(u) from its rows' sum: + u'u / 2."""
    var uu = D64_ZERO
    for a in range(q):  # small-loop
        uu = dadd(uu, dmul(u[unsafe_offset=uat + a], u[unsafe_offset=uat + a]))
    return dadd(s, dmul(D64_HALF, uu))


@always_inline
def glmm_h_w(family: Int, y: WP, xb: WP, zl: WP, q: Int, r0: Int, r1: Int, u: WP, uat: Int) -> D64:
    """h(u) of the group: the rows' terms in order, then + u'u / 2."""
    return glmm_penalized_w(glmm_rows_h_w(family, y, xb, zl, q, r0, r1, u, uat), q, u, uat)


@always_inline
def glmm_prior_w(q: Int, u: WP, uat: Int, sums: WP, gat: Int, hat: Int):
    """The random effects' own part of g and H, the rows' sums there: + u, + I."""
    for a in range(q):  # small-loop
        sums[unsafe_offset=gat + a] = dadd(sums[unsafe_offset=gat + a], u[unsafe_offset=uat + a])
        sums[unsafe_offset=hat + a * q + a] = dadd(sums[unsafe_offset=hat + a * q + a], D64_ONE)


@always_inline
def glmm_direction_w(q: Int, sums: WP, gat: Int, hat: Int, ws: WP, dat: Int) -> Bool:
    """Newton's direction d = H^-1 g into ws[dat]; H is overwritten by its factor, False when it has none."""
    if not mmw_chol(sums, hat, q):
        return False
    for a in range(q):  # small-loop
        ws[unsafe_offset=dat + a] = sums[unsafe_offset=gat + a]
    mmw_lsolve(sums, hat, q, ws, dat)
    mmw_ltsolve(sums, hat, q, ws, dat)
    return True


@always_inline
def glmm_trial_w(q: Int, ws: WP, uat: Int, dat: Int, step: D64, tat: Int):
    """The trial point u - step d into ws[tat]."""
    for a in range(q):  # small-loop
        ws[unsafe_offset=tat + a] = dsub(ws[unsafe_offset=uat + a], dmul(step, ws[unsafe_offset=dat + a]))


@always_inline
def glmm_accepted_w(ht: D64, hcur: D64) -> Bool:
    """PINNED TIE RULE: an equal value is accepted."""
    return dle(ht, hcur)


@always_inline
def glmm_moved_w(q: Int, ws: WP, tat: Int, uat: Int) -> Bool:
    """u becomes the trial point; whether some element moved by GLMM_INNER_TOL or more (the search goes on)."""
    var largest = D64_ZERO
    for a in range(q):  # small-loop
        var moved = dabs(dsub(ws[unsafe_offset=tat + a], ws[unsafe_offset=uat + a]))
        if dgt(moved, largest):
            largest = moved
        ws[unsafe_offset=uat + a] = ws[unsafe_offset=tat + a]
    return not dlt(largest, GLMM_INNER_TOL_W)


@always_inline
def glmm_term_w(q: Int, sums: WP, hat: Int, hcur: D64) -> D64:
    """The group's Laplace term 2 h + log|H| at its mode (H overwritten by its factor); +infinity without one."""
    if not mmw_chol(sums, hat, q):
        return D64_INF
    var term = dadd(dmul(D64_TWO, hcur), mmw_chol_logdet(sums, hat, q))
    if not dlt(term, D64_INF):
        return D64_INF
    return term


@always_inline
def glmm_slope_w(family: Int, y: WP, xb: WP, zl: WP, q: Int, j: Int, u: WP, uat: Int, mut v: D64) -> D64:
    """Row j's mu - y at u, and its variance in v."""
    var mu = mmw_mean(family, dadd(xb[unsafe_offset=j], mmw_dot(zl, j * q, u, uat, q)))
    v = mmw_variance(family, mu)
    return dsub(mu, y[unsafe_offset=j])


@always_inline
def glmm_grad_hess_w(family: Int, y: WP, xb: WP, zl: WP, q: Int, r0: Int, r1: Int, u: WP, uat: Int, ws: WP, gat: Int,
                     hat: Int):
    """g = L'Z'(mu - y) + u (q words at ws[gat]) and the lower triangle of H = L'Z'WZL + I (q q at ws[hat])."""
    for a in range(q):  # small-loop
        ws[unsafe_offset=gat + a] = D64_ZERO
        for b in range(q):  # small-loop
            ws[unsafe_offset=hat + a * q + b] = D64_ZERO
    for j in range(r0, r1):  # the group's rows, in order
        var v = D64_ZERO
        var e = glmm_slope_w(family, y, xb, zl, q, j, u, uat, v)
        for a in range(q):  # small-loop
            var za = zl[unsafe_offset=j * q + a]
            ws[unsafe_offset=gat + a] = dadd(ws[unsafe_offset=gat + a], dmul(e, za))
            var vza = dmul(v, za)
            for b in range(a + 1):  # small-loop(the lower triangle)
                ws[unsafe_offset=hat + a * q + b] = dadd(ws[unsafe_offset=hat + a * q + b], dmul(vza, zl[unsafe_offset=j * q + b]))
    glmm_prior_w(q, u, uat, ws, gat, hat)


@always_inline
def glmm_group_body_w(family: Int, y: WP, x: WP, z: WP, p: Int, q: Int, r0: Int, r1: Int, point: WP, lw: WP,
                      xb: WP, zl: WP, ws: WP, wat: Int, modes: WP, mat: Int) -> D64:
    """The group's Laplace term f_i (its mode u^_i into modes[mat]); beta is point[0 .. p]. Workspace at ws[wat]:
    u, g, d, trial (q each), H (q q)."""
    var u_at = wat
    var g_at = u_at + q
    var d_at = g_at + q
    var t_at = d_at + q
    var h_at = t_at + q
    for j in range(r0, r1):  # the group's rows
        glmm_row_w(j, x, z, p, q, point, lw, xb, zl)
    for a in range(q):  # small-loop
        ws[unsafe_offset=u_at + a] = D64_ZERO
    var hcur = glmm_h_w(family, y, xb, zl, q, r0, r1, ws, u_at)
    for _ in range(GLMM_INNER_STEPS_W):  # driver-loop: the pinned Newton steps (each reads the last)
        glmm_grad_hess_w(family, y, xb, zl, q, r0, r1, ws, u_at, ws, g_at, h_at)
        if not glmm_direction_w(q, ws, g_at, h_at, ws, d_at):
            break
        var step = D64_ONE
        var accepted = False
        for _h in range(GLMM_HALVINGS_W + 1):  # small-loop: step 1, then at most GLMM_HALVINGS halvings
            glmm_trial_w(q, ws, u_at, d_at, step, t_at)
            var ht = glmm_h_w(family, y, xb, zl, q, r0, r1, ws, t_at)
            if glmm_accepted_w(ht, hcur):
                accepted = True
                hcur = ht
                break
            step = dmul(D64_HALF, step)
        if not accepted:
            break
        if not glmm_moved_w(q, ws, t_at, u_at):
            break
    glmm_grad_hess_w(family, y, xb, zl, q, r0, r1, ws, u_at, ws, g_at, h_at)
    for a in range(q):  # small-loop
        modes[unsafe_offset=mat + a] = ws[unsafe_offset=u_at + a]
    return glmm_term_w(q, ws, h_at, hcur)


@always_inline
def glmm_lower_w(point: WP, p: Int, q: Int, dst: WP):
    """The factor L of the point's theta words (point[p ..], row-wise; mm_theta_lower)."""
    var t = 0
    for i in range(q):  # small-loop
        for j in range(q):  # small-loop
            if j <= i:
                dst[unsafe_offset=i * q + j] = point[unsafe_offset=p + t]
                t += 1
            else:
                dst[unsafe_offset=i * q + j] = D64_ZERO


@always_inline
def glmm_leaf_w(leaf: Int, g_count: Int, family: Int, y: WP, x: WP, z: WP, p: Int, q: Int, starts: SP, point: WP,
                lw: WP, xb: WP, zl: WP, ws: WP, modes: WP, parts: WP):
    """Leaf `leaf`'s word: the sum of its groups' terms, ascending (from zero); workspace ws[leaf (4 q + q q)]."""
    var s = D64_ZERO
    var wsize = 4 * q + q * q
    var g1 = min((leaf + 1) * MMW_LEAF_GROUPS, g_count)
    for g in range(leaf * MMW_LEAF_GROUPS, g1):  # the leaf's groups, ascending
        s = dadd(s, glmm_group_body_w(family, y, x, z, p, q, Int(starts[unsafe_offset=g]), Int(starts[unsafe_offset=g + 1]), point, lw, xb, zl,
                                      ws, leaf * wsize, modes, g * q))
    parts[unsafe_offset=leaf] = s


@always_inline
def glmm_total_w(parts: WP, ev: WP):
    """The objective from the folded leaves: +infinity unless finite (glmm_eval's tail)."""
    var total = parts[unsafe_offset=0]
    ev[unsafe_offset=0] = total if dlt(total, D64_INF) else D64_INF


@always_inline
def glmm_info_body_w(family: Int, x: WP, p: Int, q: Int, r0: Int, r1: Int, xb: WP, zl: WP, modes: WP, mat: Int,
                     ws: WP, wat: Int, acc: WP, aat: Int):
    """The group's X'WX - D'D at its mode added into acc[aat] (p p, both triangles). Workspace: H (q q), D (q p)."""
    var h_at = wat
    var d_at = h_at + q * q
    for a in range(q * q):  # small-loop
        ws[unsafe_offset=h_at + a] = D64_ZERO
    for a in range(q * p):  # small-loop
        ws[unsafe_offset=d_at + a] = D64_ZERO
    for j in range(r0, r1):  # the group's rows, in order
        var eta = dadd(xb[unsafe_offset=j], mmw_dot(zl, j * q, modes, mat, q))
        var v = mmw_variance(family, mmw_mean(family, eta))
        for a in range(q):  # small-loop
            var vza = dmul(v, zl[unsafe_offset=j * q + a])
            for b in range(a + 1):  # small-loop
                ws[unsafe_offset=h_at + a * q + b] = dadd(ws[unsafe_offset=h_at + a * q + b], dmul(vza, zl[unsafe_offset=j * q + b]))
            for c in range(p):  # small-loop
                ws[unsafe_offset=d_at + a * p + c] = dadd(ws[unsafe_offset=d_at + a * p + c], dmul(vza, x[unsafe_offset=j * p + c]))
        for a in range(p):  # small-loop
            var vxa = dmul(v, x[unsafe_offset=j * p + a])
            for c in range(a, p):  # small-loop
                var w = dmul(vxa, x[unsafe_offset=j * p + c])
                acc[unsafe_offset=aat + a * p + c] = dadd(acc[unsafe_offset=aat + a * p + c], w)
                if c != a:
                    acc[unsafe_offset=aat + c * p + a] = dadd(acc[unsafe_offset=aat + c * p + a], w)
    glmm_info_close_w(p, q, ws, h_at, d_at, acc, aat)


@always_inline
def glmm_info_close_w(p: Int, q: Int, ws: WP, h_at: Int, d_at: Int, acc: WP, aat: Int):
    """D'D taken off acc[aat], where the group's X'WX stands: H is L'Z'WZL's lower triangle at ws[h_at], D = C^-1 (L'Z'WX at
    ws[d_at]) with C the factor of H + I (both overwritten)."""
    for a in range(q):  # small-loop
        ws[unsafe_offset=h_at + a * q + a] = dadd(ws[unsafe_offset=h_at + a * q + a], D64_ONE)
    if not mmw_chol(ws, h_at, q):
        return
    mmw_lsolve_cols(ws, h_at, q, ws, d_at, p)
    for a in range(p):  # small-loop
        for c in range(a, p):  # small-loop
            var s = D64_ZERO
            for i in range(q):  # small-loop
                s = dadd(s, dmul(ws[unsafe_offset=d_at + i * p + a], ws[unsafe_offset=d_at + i * p + c]))
            acc[unsafe_offset=aat + a * p + c] = dsub(acc[unsafe_offset=aat + a * p + c], s)
            if c != a:
                acc[unsafe_offset=aat + c * p + a] = dsub(acc[unsafe_offset=aat + c * p + a], s)


@always_inline
def glmm_info_leaf_w(leaf: Int, g_count: Int, family: Int, x: WP, p: Int, q: Int, starts: SP, xb: WP, zl: WP,
                     modes: WP, ws: WP, parts: WP):
    """Leaf `leaf`'s information partial (p p words, zeroed then its groups ascending); workspace ws[leaf (q q +
    q p)]."""
    var width = p * p
    var at = leaf * width
    for k in range(width):  # small-loop
        parts[unsafe_offset=at + k] = D64_ZERO
    var wsize = q * q + q * p
    var g1 = min((leaf + 1) * MMW_LEAF_GROUPS, g_count)
    for g in range(leaf * MMW_LEAF_GROUPS, g1):  # the leaf's groups, ascending
        glmm_info_body_w(family, x, p, q, Int(starts[unsafe_offset=g]), Int(starts[unsafe_offset=g + 1]), xb, zl, modes, g * q, ws, leaf * wsize,
                         parts, at)


@always_inline
def glmm_cov_w(info: WP, p: Int, q: Int, lw: WP, work: WP, cov_fe: WP, cov_re: WP) -> Bool:
    """cov_fe = (information)^-1 (mm_spd_inverse), cov_re = L L' (mm_llt with scale 1). work: 2 p p + p words.
    False when the information is singular."""
    var f_at = 0
    var inv_at = p * p
    var col_at = 2 * p * p
    for k in range(p * p):  # small-loop
        work[unsafe_offset=f_at + k] = info[unsafe_offset=k]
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
        cov_fe[unsafe_offset=k] = work[unsafe_offset=inv_at + k]
    for i in range(q):  # small-loop
        for j in range(i + 1):  # small-loop
            var s = D64_ZERO
            for k in range(q):  # small-loop
                s = dadd(s, dmul(lw[unsafe_offset=i * q + k], lw[unsafe_offset=j * q + k]))
            cov_re[unsafe_offset=i * q + j] = dmul(D64_ONE, s)
            cov_re[unsafe_offset=j * q + i] = cov_re[unsafe_offset=i * q + j]
    return True


@always_inline
def glmm_mode_w(g: Int, q: Int, lw: WP, modes: WP, dst: WP):
    """Group g's conditional mode b = L u (q words)."""
    for a in range(q):  # small-loop
        var s = D64_ZERO
        for k in range(q):  # small-loop
            s = dadd(s, dmul(lw[unsafe_offset=a * q + k], modes[unsafe_offset=g * q + k]))
        dst[unsafe_offset=g * q + a] = s


@always_inline
def glmm_mean_row_w(i: Int, family: Int, x: WP, z: WP, codes: I32W, p: Int, q: Int, point: WP, blups: WP, y: WP,
                    mu: WP, resid: WP):
    """Row i's fitted mean g^-1(x_i . beta + z_i . b_(group)) and residual (input order; glmm_means, mm_resid)."""
    var g = Int(codes[unsafe_offset=i])
    var eta = dadd(mmw_dot(x, i * p, point, 0, p), mmw_dot(z, i * q, blups, g * q, q))
    var m = mmw_mean(family, eta)
    mu[unsafe_offset=i] = m
    resid[unsafe_offset=i] = dsub(y[unsafe_offset=i], m)


@always_inline
def glmm_log_factorial_w(y: D64) -> D64:
    """log y! for a whole y >= 0 (both columns): 0 for y <= 1, else log Gamma(y + 1) by the product's one float64
    log-gamma (core/special_d64.mojo `sd_gammaln`, the public `special.gammaln` body, binary64 words on every column).
    Lane w530-t1 (2026-12-20): was a pinned definition of its own (the exact sum of logs to 64, a Stirling series
    beyond), written because the float64 log-gamma was host-only; it is not now. Bits change in the last digits of a
    Poisson fit's `llf`, `aic` and `bic` on every column together; the fit itself does not."""
    if dle(y, D64_ONE):
        return D64_ZERO
    return sd_gammaln(dadd(y, D64_ONE))


@always_inline
def glmm_logfact_leaf_w(leaf: Int, n: Int, y: WP, parts: WP):
    """Leaf `leaf`'s word: sum of log y! over its MMW_ROW_CHUNK rows, ascending (mm_row_sum's leaves)."""
    var s = D64_ZERO
    for k in range(leaf * MMW_ROW_CHUNK, min((leaf + 1) * MMW_ROW_CHUNK, n)):  # the leaf's rows, ascending
        s = dadd(s, glmm_log_factorial_w(y[unsafe_offset=k]))
    parts[unsafe_offset=leaf] = s
