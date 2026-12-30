# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ANALYTIC DERIVATIVES of MixedGLM's Laplace objective in (beta, theta) at a point (lane w1116c): the gradient and
the Hessian of the SAME objective the fit minimises (mixedmodels/glmm_words.mojo), with no difference of values. ONE
BODY over float64 words: the host column (mixedmodels/glmm_curvature.mojo) and the device column
(mixedmodels/glmm_curvature_device.mojo) call `glmm_deriv_leaf_w` for the leaves of groups, after one evaluation of
the objective at the point has left every row's x . beta and Z L and every group's mode.

THE OBJECTIVE of one group: f = 2 h(u^) + log|H(u^)|, with for its rows j
    eta_j = x_j . beta + a_j . u,   a_j = z_j L   (the row of Z L; theta is L's lower triangle row by row),
    h(u) = sum_j b(eta_j) - y_j eta_j + u'u / 2,   H = h_uu = sum_j v_j a_j a_j' + I,
and u^ the mode, h_u(u^) = 0. Along the row, e = mu - y, v, t, k are b's first to fourth derivatives in eta (the
cumulants: binomial v = mu (1 - mu), t = v (1 - 2 mu), k = v - 6 v^2; Poisson mu each; Gaussian 1, 0, 0).

THE GRADIENT. With psi a parameter, f_psi = 2 h_psi + tr(H^-1 H_psi) - tau' H^-1 h_{u psi}, where tau = d log|H| / du
= sum_j t_j s_j a_j, s_j = a_j' H^-1 a_j (the mode moves by du^/dpsi = -H^-1 h_{u psi}, and 2 h_u = 0 there). Written
out with c_j = H^-1 a_j, w = H^-1 tau and rho_j = 2 e_j + t_j s_j - v_j (a_j . w):
    f_beta      = sum_j rho_j x_j
    f_L[k, a]   = sum_j z_jk (u^_a rho_j + 2 v_j c_ja - e_j w_a).

THE HESSIAN, column by column: column d is the derivative of that gradient along the unit direction of parameter d,
every quantity above differentiated in turn (no difference is taken). Along d, with ex_j the row's explicit change of
eta (x_jd for a coefficient; z_jk u^_a for L[k, a]) and da_j the row's change of a_j (z_jk e_a for L[k, a], else 0):
    du     = -H^-1 sum_j (v_j ex_j a_j + e_j da_j)
    deta_j = ex_j + a_j . du;   de = v deta, dv = t deta, dt = k deta
    dH     = sum_j dv_j a_j a_j' + v_j (da_j a_j' + a_j da_j')
    dc_j   = H^-1 (da_j - dH c_j);   ds_j = 2 da_j . c_j - c_j' dH c_j
    dtau   = sum_j (dt_j s_j + t_j ds_j) a_j + t_j s_j da_j;   dw = H^-1 (dtau - dH w)
    drho_j = 2 de_j + dt_j s_j + t_j ds_j - dv_j (a_j . w) - v_j (da_j . w + a_j . dw)
    column d of beta's rows     = sum_j drho_j x_j
    column d of L[k, a]'s row   = sum_j z_jk (du_a rho_j + u^_a drho_j + 2 dv_j c_ja + 2 v_j dc_ja - de_j w_a - e_j dw_a).

WHAT IS EXACT AND WHAT IS NOT. These are the exact derivatives of the objective AT ITS EXACT MODES. The fit's inner
search stops when a step moves no element by 1e-10 (GLMM_INNER_TOL), so h_u is of that order, and so is these values'
error. Not differentiated: the clamps of the linear predictor inside the mean (the logistic at +-30, the exponential
at 700), where the objective is flat by construction. A group whose H has no factor adds one to the last word of the
leaf's partial and nothing else; the caller refuses in words.

THE UNITS: one thread (or host task) per leaf of MMW_LEAF_GROUPS groups, a group's rows and its K directions that
thread's serial loops, then the fixed tree over the leaves' K + K K + 1 words. Row words: `glmm_deriv_row_words(q)` a
row (each row is one group's); a leaf's working words: `glmm_deriv_work_words(q)`.

Nothing here imports a GPU module."""
from core.d64_words import D64, D64_ZERO, D64_ONE, D64_TWO, dadd, dsub, dmul, dneg, dfrom_int
from mixedmodels.gee_words import (
    WP, SP, MMW_LEAF_GROUPS, MMW_FAMILY_BINOMIAL, MMW_FAMILY_POISSON, mmw_dot, mmw_mean, mmw_variance, mmw_chol,
    mmw_lsolve, mmw_ltsolve,
)

#: a row's words: e, v, t, k, s, a . w, ds, then c (q) and dc (q)
comptime _R_E = 0
comptime _R_V = 1
comptime _R_T = 2
comptime _R_K = 3
comptime _R_S = 4
comptime _R_AW = 5
comptime _R_DS = 6
comptime _R_C = 7


@always_inline
def glmm_deriv_row_words(q: Int) -> Int:
    return _R_C + 2 * q


@always_inline
def glmm_deriv_work_words(q: Int) -> Int:
    """A leaf's working words: H's factor and dH (q q each), tau, w, du, dtau, dw (q each)."""
    return 2 * q * q + 5 * q


@always_inline
def glmm_deriv_width(p: Int, q: Int) -> Int:
    """A leaf's partial: the gradient (K), the Hessian (K K, row-major), the count of groups with no factor."""
    var k = p + (q * (q + 1)) // 2
    return k + k * k + 1


@always_inline
def _third_w(family: Int, mu: D64, v: D64) -> D64:
    """b''' in eta: the variance's derivative."""
    if family == MMW_FAMILY_BINOMIAL:
        return dmul(v, dsub(D64_ONE, dmul(D64_TWO, mu)))
    if family == MMW_FAMILY_POISSON:
        return v
    return D64_ZERO


@always_inline
def _fourth_w(family: Int, v: D64) -> D64:
    """b'''' in eta."""
    if family == MMW_FAMILY_BINOMIAL:
        return dsub(v, dmul(dfrom_int(6), dmul(v, v)))
    if family == MMW_FAMILY_POISSON:
        return v
    return D64_ZERO


@always_inline
def _solve_w(ws: WP, h_at: Int, q: Int, b: WP, bat: Int):
    """b <- H^-1 b from H's factor."""
    mmw_lsolve(ws, h_at, q, b, bat)
    mmw_ltsolve(ws, h_at, q, b, bat)


@always_inline
def glmm_deriv_group_w(family: Int, y: WP, x: WP, z: WP, p: Int, q: Int, r0: Int, r1: Int, xb: WP, zl: WP,
                       modes: WP, mat: Int, rows: WP, rw: Int, ws: WP, wat: Int, acc: WP, aat: Int):
    """One group's gradient and Hessian (the module note) added into acc[aat ..]; its mode at modes[mat ..], its rows'
    x . beta and Z L in xb and zl (the objective's last evaluation)."""
    var nt = (q * (q + 1)) // 2
    var kk = p + nt
    var h_at = wat
    var dh_at = h_at + q * q
    var tau_at = dh_at + q * q
    var w_at = tau_at + q
    var du_at = w_at + q
    var dtau_at = du_at + q
    var dw_at = dtau_at + q
    for a in range(q * q):  # small-loop
        ws[unsafe_offset=h_at + a] = D64_ZERO
    for a in range(q):  # small-loop
        ws[unsafe_offset=tau_at + a] = D64_ZERO
    # the rows' cumulants at the mode, and H
    for j in range(r0, r1):  # the group's rows, in order
        var mu = mmw_mean(family, dadd(xb[unsafe_offset=j], mmw_dot(zl, j * q, modes, mat, q)))
        var v = mmw_variance(family, mu)
        var rb = j * rw
        rows[unsafe_offset=rb + _R_E] = dsub(mu, y[unsafe_offset=j])
        rows[unsafe_offset=rb + _R_V] = v
        rows[unsafe_offset=rb + _R_T] = _third_w(family, mu, v)
        rows[unsafe_offset=rb + _R_K] = _fourth_w(family, v)
        for a in range(q):  # small-loop
            var vza = dmul(v, zl[unsafe_offset=j * q + a])
            for b in range(a + 1):  # small-loop(the lower triangle)
                ws[unsafe_offset=h_at + a * q + b] = dadd(ws[unsafe_offset=h_at + a * q + b],
                                                         dmul(vza, zl[unsafe_offset=j * q + b]))
    for a in range(q):  # small-loop
        ws[unsafe_offset=h_at + a * q + a] = dadd(ws[unsafe_offset=h_at + a * q + a], D64_ONE)
    if not mmw_chol(ws, h_at, q):
        acc[unsafe_offset=aat + kk + kk * kk] = dadd(acc[unsafe_offset=aat + kk + kk * kk], D64_ONE)
        return
    # c_j = H^-1 a_j, s_j, tau
    for j in range(r0, r1):  # the group's rows, in order
        var rb = j * rw
        for a in range(q):  # small-loop
            rows[unsafe_offset=rb + _R_C + a] = zl[unsafe_offset=j * q + a]
        _solve_w(ws, h_at, q, rows, rb + _R_C)
        var s = mmw_dot(zl, j * q, rows, rb + _R_C, q)
        rows[unsafe_offset=rb + _R_S] = s
        var ts = dmul(rows[unsafe_offset=rb + _R_T], s)
        for b in range(q):  # small-loop
            ws[unsafe_offset=tau_at + b] = dadd(ws[unsafe_offset=tau_at + b], dmul(ts, zl[unsafe_offset=j * q + b]))
    for a in range(q):  # small-loop
        ws[unsafe_offset=w_at + a] = ws[unsafe_offset=tau_at + a]
    _solve_w(ws, h_at, q, ws, w_at)
    # the gradient
    for j in range(r0, r1):  # the group's rows, in order
        var rb = j * rw
        var aw = mmw_dot(zl, j * q, ws, w_at, q)
        rows[unsafe_offset=rb + _R_AW] = aw
        var e = rows[unsafe_offset=rb + _R_E]
        var v = rows[unsafe_offset=rb + _R_V]
        var rho = dsub(dadd(dmul(D64_TWO, e), dmul(rows[unsafe_offset=rb + _R_T], rows[unsafe_offset=rb + _R_S])),
                       dmul(v, aw))
        for k in range(p):  # small-loop
            acc[unsafe_offset=aat + k] = dadd(acc[unsafe_offset=aat + k], dmul(rho, x[unsafe_offset=j * p + k]))
        var tt = 0
        for k in range(q):  # small-loop(theta's words, row by row)
            var zk = z[unsafe_offset=j * q + k]
            for a in range(k + 1):  # small-loop
                var inner = dsub(dadd(dmul(modes[unsafe_offset=mat + a], rho),
                                      dmul(D64_TWO, dmul(v, rows[unsafe_offset=rb + _R_C + a]))),
                                 dmul(e, ws[unsafe_offset=w_at + a]))
                acc[unsafe_offset=aat + p + tt] = dadd(acc[unsafe_offset=aat + p + tt], dmul(zk, inner))
                tt += 1
    # the Hessian, a column a direction
    for d in range(kk):  # the parameters, in order (each reads the group's rows four times)
        # theta word d - p is L[dk, da]
        var dk = 0
        var da = 0
        if d >= p:
            var left = d - p
            while left > dk:  # small-loop(find the row of the lower triangle: at most q steps)
                dk += 1
                left -= dk
            da = left
        # du = -H^-1 sum_j (v_j ex_j a_j + e_j da_j)
        for b in range(q):  # small-loop
            ws[unsafe_offset=du_at + b] = D64_ZERO
        for j in range(r0, r1):  # the group's rows, in order
            var rb = j * rw
            var ex = D64_ZERO
            if d < p:
                ex = x[unsafe_offset=j * p + d]
            else:
                ex = dmul(z[unsafe_offset=j * q + dk], modes[unsafe_offset=mat + da])
                ws[unsafe_offset=du_at + da] = dadd(ws[unsafe_offset=du_at + da],
                                                    dmul(rows[unsafe_offset=rb + _R_E], z[unsafe_offset=j * q + dk]))
            var vex = dmul(rows[unsafe_offset=rb + _R_V], ex)
            for b in range(q):  # small-loop
                ws[unsafe_offset=du_at + b] = dadd(ws[unsafe_offset=du_at + b], dmul(vex, zl[unsafe_offset=j * q + b]))
        _solve_w(ws, h_at, q, ws, du_at)
        for b in range(q):  # small-loop
            ws[unsafe_offset=du_at + b] = dneg(ws[unsafe_offset=du_at + b])
        # dH, both triangles
        for a in range(q * q):  # small-loop
            ws[unsafe_offset=dh_at + a] = D64_ZERO
        for j in range(r0, r1):  # the group's rows, in order
            var rb = j * rw
            var ex = D64_ZERO
            if d < p:
                ex = x[unsafe_offset=j * p + d]
            else:
                ex = dmul(z[unsafe_offset=j * q + dk], modes[unsafe_offset=mat + da])
            var deta = dadd(ex, mmw_dot(zl, j * q, ws, du_at, q))
            var dv = dmul(rows[unsafe_offset=rb + _R_T], deta)
            for a in range(q):  # small-loop
                var dva = dmul(dv, zl[unsafe_offset=j * q + a])
                for b in range(q):  # small-loop
                    ws[unsafe_offset=dh_at + a * q + b] = dadd(ws[unsafe_offset=dh_at + a * q + b],
                                                              dmul(dva, zl[unsafe_offset=j * q + b]))
            if d >= p:
                var vz = dmul(rows[unsafe_offset=rb + _R_V], z[unsafe_offset=j * q + dk])
                for b in range(q):  # small-loop
                    var edge = dmul(vz, zl[unsafe_offset=j * q + b])
                    ws[unsafe_offset=dh_at + da * q + b] = dadd(ws[unsafe_offset=dh_at + da * q + b], edge)
                    ws[unsafe_offset=dh_at + b * q + da] = dadd(ws[unsafe_offset=dh_at + b * q + da], edge)
        # dc_j, ds_j, dtau
        for b in range(q):  # small-loop
            ws[unsafe_offset=dtau_at + b] = D64_ZERO
        for j in range(r0, r1):  # the group's rows, in order
            var rb = j * rw
            var c_at = rb + _R_C
            var dc_at = c_at + q
            var ex = D64_ZERO
            if d < p:
                ex = x[unsafe_offset=j * p + d]
            else:
                ex = dmul(z[unsafe_offset=j * q + dk], modes[unsafe_offset=mat + da])
            var deta = dadd(ex, mmw_dot(zl, j * q, ws, du_at, q))
            var dt = dmul(rows[unsafe_offset=rb + _R_K], deta)
            var bend = D64_ZERO
            for a in range(q):  # small-loop(dH c, row by row)
                var m = mmw_dot(ws, dh_at + a * q, rows, c_at, q)
                bend = dadd(bend, dmul(rows[unsafe_offset=c_at + a], m))
                rows[unsafe_offset=dc_at + a] = dneg(m)
            var ds = dneg(bend)
            if d >= p:
                var zk = z[unsafe_offset=j * q + dk]
                rows[unsafe_offset=dc_at + da] = dadd(rows[unsafe_offset=dc_at + da], zk)
                ds = dadd(ds, dmul(D64_TWO, dmul(zk, rows[unsafe_offset=c_at + da])))
            _solve_w(ws, h_at, q, rows, dc_at)
            rows[unsafe_offset=rb + _R_DS] = ds
            var t3 = rows[unsafe_offset=rb + _R_T]
            var s = rows[unsafe_offset=rb + _R_S]
            var lead = dadd(dmul(dt, s), dmul(t3, ds))
            for b in range(q):  # small-loop
                ws[unsafe_offset=dtau_at + b] = dadd(ws[unsafe_offset=dtau_at + b],
                                                     dmul(lead, zl[unsafe_offset=j * q + b]))
            if d >= p:
                ws[unsafe_offset=dtau_at + da] = dadd(ws[unsafe_offset=dtau_at + da],
                                                      dmul(dmul(t3, s), z[unsafe_offset=j * q + dk]))
        # dw = H^-1 (dtau - dH w)
        for a in range(q):  # small-loop
            ws[unsafe_offset=dw_at + a] = dsub(ws[unsafe_offset=dtau_at + a], mmw_dot(ws, dh_at + a * q, ws, w_at, q))
        _solve_w(ws, h_at, q, ws, dw_at)
        # the column
        for j in range(r0, r1):  # the group's rows, in order
            var rb = j * rw
            var ex = D64_ZERO
            if d < p:
                ex = x[unsafe_offset=j * p + d]
            else:
                ex = dmul(z[unsafe_offset=j * q + dk], modes[unsafe_offset=mat + da])
            var deta = dadd(ex, mmw_dot(zl, j * q, ws, du_at, q))
            var e = rows[unsafe_offset=rb + _R_E]
            var v = rows[unsafe_offset=rb + _R_V]
            var t3 = rows[unsafe_offset=rb + _R_T]
            var s = rows[unsafe_offset=rb + _R_S]
            var aw = rows[unsafe_offset=rb + _R_AW]
            var ds = rows[unsafe_offset=rb + _R_DS]
            var de = dmul(v, deta)
            var dv = dmul(t3, deta)
            var dt = dmul(rows[unsafe_offset=rb + _R_K], deta)
            var daw = mmw_dot(zl, j * q, ws, dw_at, q)
            if d >= p:
                daw = dadd(daw, dmul(z[unsafe_offset=j * q + dk], ws[unsafe_offset=w_at + da]))
            var rho = dsub(dadd(dmul(D64_TWO, e), dmul(t3, s)), dmul(v, aw))
            var drho = dadd(dmul(D64_TWO, de), dadd(dmul(dt, s), dmul(t3, ds)))
            drho = dsub(dsub(drho, dmul(dv, aw)), dmul(v, daw))
            for k in range(p):  # small-loop
                var at = aat + kk + k * kk + d
                acc[unsafe_offset=at] = dadd(acc[unsafe_offset=at], dmul(drho, x[unsafe_offset=j * p + k]))
            var tt = 0
            for k in range(q):  # small-loop(theta's words, row by row)
                var zk = z[unsafe_offset=j * q + k]
                for a in range(k + 1):  # small-loop
                    var c_a = rows[unsafe_offset=rb + _R_C + a]
                    var dc_a = rows[unsafe_offset=rb + _R_C + q + a]
                    var inner = dadd(dmul(ws[unsafe_offset=du_at + a], rho), dmul(modes[unsafe_offset=mat + a], drho))
                    inner = dadd(inner, dmul(D64_TWO, dadd(dmul(dv, c_a), dmul(v, dc_a))))
                    inner = dsub(dsub(inner, dmul(de, ws[unsafe_offset=w_at + a])), dmul(e, ws[unsafe_offset=dw_at + a]))
                    var at = aat + kk + (p + tt) * kk + d
                    acc[unsafe_offset=at] = dadd(acc[unsafe_offset=at], dmul(zk, inner))
                    tt += 1


@always_inline
def glmm_deriv_leaf_w(leaf: Int, g_count: Int, family: Int, y: WP, x: WP, z: WP, p: Int, q: Int, starts: SP, xb: WP,
                      zl: WP, modes: WP, rows: WP, ws: WP, parts: WP):
    """Leaf `leaf`'s partial (`glmm_deriv_width` words, zeroed, then its groups ascending); its working words at
    ws[leaf glmm_deriv_work_words(q)], every row's at rows[j glmm_deriv_row_words(q)]."""
    var width = glmm_deriv_width(p, q)
    var at = leaf * width
    for k in range(width):  # small-loop
        parts[unsafe_offset=at + k] = D64_ZERO
    var wsize = glmm_deriv_work_words(q)
    var rw = glmm_deriv_row_words(q)
    var g1 = min((leaf + 1) * MMW_LEAF_GROUPS, g_count)
    for g in range(leaf * MMW_LEAF_GROUPS, g1):  # the leaf's groups, ascending
        glmm_deriv_group_w(family, y, x, z, p, q, Int(starts[unsafe_offset=g]), Int(starts[unsafe_offset=g + 1]), xb,
                           zl, modes, g * q, rows, rw, ws, leaf * wsize, parts, at)
