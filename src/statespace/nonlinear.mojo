# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The extended and unscented Kalman filters, each in the covariance form and in the square-root (Cholesky) form
(lane nf-kalman, 2026-12-01): ONE body for one filter's whole recursion, called by the device kernel (one thread
per filter) and the host column (one task per block of filters). No launch, no allocation, no Python.

THE MODELS ARE BUILT IN (no Python callable is ever called): additive Gaussian noise, x_{t+1} = f(x_t) + w_t,
z_t = h(x_t) + v_t, w ~ N(0, Q), v ~ N(0, R), the state at step 0 BEFORE observation 0 (pykalman's convention).
  transition "constant_velocity" (SS_TM_CV): state (px, py, vx, vy); px += dt vx, py += dt vy.
  transition "constant_turn" (SS_TM_CT): state (px, py, vx, vy, omega), the coordinated turn of rate omega over dt:
      px += a vx - b vy, py += b vx + a vy, (vx, vy) rotated by omega dt, with a = sin(omega dt) / omega,
      b = (1 - cos(omega dt)) / omega. PINNED DECISION: |omega dt| < 0.25 (strict, flushed word) takes the
      four-term series in v = u^2, u = omega dt (Horner, the pinned helpers): a = dt (1 - v/6 + v^2/120 - v^3/5040),
      b = dt u (1/2 - v/24 + v^2/720 - v^3/40320), da/domega = dt^2 u (-1/3 + v/30 - v^2/840 + v^3/45360),
      db/domega = dt^2 (1/2 - v/8 + v^2/144 - v^3/5760); their first omitted terms are below 1e-9 relative at
      the cutoff, so omega = 0 is the constant-velocity limit, exactly. (audit-p3-n-seqss: the cutoff was 1e-3 with two
      terms: just above it the closed forms' cancellation, dt cos u - a ~ dt u^2 / 3 out of words ~ dt, gave da/domega
      about 20% relative error in float32 and a jump at the cutoff; at 0.25 that cancellation costs ~3e-6.)
  THE CALLER'S OWN (SS_TM_USER, SS_OM_USER; lane S3): f and h are saved programs of the state, lowered to plans the evaluator
      runs inside the unit (usermodel/eval.mojo `um_outputs`, as the particle filter's: seqmc/pf.mojo); the extended filter's
      Jacobians are the evaluator's forward sweeps, a column each (`um_jacobian_column`). `UM` chooses them at compile time, so
      a built-in model's kernel holds none of it. Any n and m up to 16; no angle is wrapped.
  observation "position" (SS_OM_POS): (px, py).
  observation "range_bearing" (SS_OM_RB): (r, theta) from the sensor (sx, sy): r = |(px - sx, py - sy)|,
      theta = atan2(py - sy, px - sx) (statespace/arith.mojo `s_atan2`). PINNED DECISIONS: every bearing
      innovation and sigma-point deviation is wrapped into [-pi, pi) (`wrap_angle`); the unscented mean bearing is
      atan2 of the weighted sums of sin and cos; a state at range 0 is refused by name.

EXTENDED (covariance): x_p = f(x_f), P_p = F P_f F' + Q with F the Jacobian at x_f; the update is the linear one
with H the Jacobian at x_p and v = z - h(x_p) (statespace/kalman.mojo `kf_update_v`).
UNSCENTED (covariance): the 2n + 1 scaled sigma points of (x, P) (Cholesky of P, refused by name when not
positive definite) with Merwe's weights: lambda = alpha^2 (n + kappa) - n, Wm_0 = lambda / (n + lambda),
Wc_0 = Wm_0 + 1 - alpha^2 + beta, W_i = 1 / (2 (n + lambda)), points x +- sqrt(n + lambda) L_i. Every weighted sum
over the points is one `tdot[4 nb]` (a fixed tree, statespace/arith.mojo).
SQUARE ROOT. The factor S (P = S S') is carried instead of P. Extended: S_p = tria([F S_f, chol Q]); the update
triangularizes the array [[chol R, H S_p], [0, S_p]] into [[S_e, 0], [Kb, S_f]] and x_f = x_p + Kb S_e^{-1} v: the
linear filter's own bodies (statespace/kalman.mojo `sqrt_predict`, `sqrt_update`) with F and H the Jacobians.
Unscented: S_p = tria([sqrt(W_1) (X_i - x_p), chol Q]) then a rank-one update (Wc_0 >= 0) or downdate (Wc_0 < 0,
PINNED on the word) with sqrt(|Wc_0|) (X_0 - x_p); the observation factor S_z likewise; S_f is S_p downdated by
each column of K S_z (`chol_rank1`, refused by name when a downdate loses definiteness). `tria` is Householder QR
(statespace/mat.mojo). Q and R must be positive definite in the square-root forms (their factors are taken once).
The covariance returned is S S' (lower triangle, mirrored).
Every step adds -1/2 (m log 2 pi + log det S + v' S^{-1} v) to the log-likelihood terms, as the linear filter.
"""
from statespace.arith import (
    SP, sadd, ssub, smul, sdiv, ssqrt, ssin, scos, sload, sneg, s_atan2, wrap_angle, tdot,
)
from statespace.mat import (
    mirror_lower, copy_words, chol_lower, chol_solve_cols, mat_mul, sym_mul_bt_add, tria, chol_rank1,
    lower_times_upper,
)
from statespace.request import (
    SS_NMAT, SS_NVEC, SS_NSIG, SS_KIND_EKF, SS_KIND_UKF, SS_TM_CV, SS_TM_CT, SS_OM_POS, SS_OM_RB, ss_status,
    bits_f32, SS_ST_S_NOT_PD, SS_ST_P_NOT_PD, SS_ST_DOWNDATE, SS_ST_Q_NOT_PD, SS_ST_R_NOT_PD, SS_ST_RANGE_ZERO,
    SS_X_PRED, SS_X_GAIN,
)
from statespace.kalman import (
    wmat, wvec, per, obs_missing, kf_update_v, kept_or_slot, ll_term, sqrt_predict, sqrt_update, W_PP, W_PF, W_HP, W_S, W_KT, W_FP, W_A, W_LP, W_D,
    W_E, W_G, W_T, V_XP, V_XF, V_V, V_W, V_U, V_LG, V_C, V_T1, V_T2, x_pred_put, x_update_put, gain_t_from_sqrt,
)
from usermodel.eval import um_header, um_jacobian_column, um_outputs
from usermodel.words import UH_SLOTS

#: the square-root forms' compound matrix (slots 14 .. 16) and the unscented reflector (slot 17)
comptime W_TRIA = 14
comptime W_REFL = 17
#: the threshold of the constant-turn series (module docstring)
comptime SS_CT_SERIES = Float32(0.25)


@always_inline
def wsig(ws: SP, nb: Int, which: Int) -> SP:
    """Sigma-point set `which` (0 .. SS_NSIG - 1): 2 nb + 1 rows of nb words."""
    return ws.unsafe_offset(SS_NMAT * nb * nb).unsafe_offset(SS_NVEC * nb).unsafe_offset(which * (2 * nb + 1) * nb)


@always_inline
def wweights(ws: SP, nb: Int) -> SP:
    """The unscented weights: Wm (2 nb + 1 words), then Wc (2 nb + 1 words)."""
    return ws.unsafe_offset(SS_NMAT * nb * nb).unsafe_offset(SS_NVEC * nb).unsafe_offset(SS_NSIG * (2 * nb + 1) * nb)


# ---------------------------------------------------------------- the built-in models


@always_inline
def _ct_coef(w: Float32, dt: Float32, cf: SP):
    """cf = (sin u, cos u, a, b, da/domega, db/domega) for u = omega dt (module docstring, the pinned series)."""
    var u = smul(w, dt)
    var s = ssin(u)
    var c = scos(u)
    cf[unsafe_offset=0] = s
    cf[unsafe_offset=1] = c
    if abs(u) < SS_CT_SERIES:
        # the four-term series in v = u^2, Horner from the highest term (module docstring)
        var v = smul(u, u)
        var dt2 = smul(dt, dt)
        var pa = sadd(Float32(-0.16666666666666666), smul(v, sadd(Float32(0.008333333333333333),
                                                                  smul(v, Float32(-0.0001984126984126984)))))
        cf[unsafe_offset=2] = smul(dt, sadd(Float32(1.0), smul(v, pa)))
        var pb = sadd(Float32(-0.041666666666666664), smul(v, sadd(Float32(0.001388888888888889),
                                                                   smul(v, Float32(-2.48015873015873e-05)))))
        cf[unsafe_offset=3] = smul(dt, smul(u, sadd(Float32(0.5), smul(v, pb))))
        var pd = sadd(Float32(0.03333333333333333), smul(v, sadd(Float32(-0.0011904761904761906),
                                                                 smul(v, Float32(2.2045855379188714e-05)))))
        cf[unsafe_offset=4] = smul(dt2, smul(u, sadd(Float32(-0.3333333333333333), smul(v, pd))))
        var pe = sadd(Float32(-0.125), smul(v, sadd(Float32(0.006944444444444444),
                                                    smul(v, Float32(-0.00017361111111111112)))))
        cf[unsafe_offset=5] = smul(dt2, sadd(Float32(0.5), smul(v, pe)))
    else:
        var a = sdiv(s, w)
        var bq = sdiv(ssub(Float32(1.0), c), w)
        cf[unsafe_offset=2] = a
        cf[unsafe_offset=3] = bq
        cf[unsafe_offset=4] = sdiv(ssub(smul(dt, c), a), w)
        cf[unsafe_offset=5] = sdiv(ssub(smul(dt, s), bq), w)


@always_inline
def nl_f(tmodel: Int, dt: Float32, x: SP, y: SP, cf: SP):
    """y = f(x) (y never aliases x)."""
    var px = sload(x, 0)
    var py = sload(x, 1)
    var vx = sload(x, 2)
    var vy = sload(x, 3)
    if tmodel == SS_TM_CV:
        y[unsafe_offset=0] = sadd(px, smul(dt, vx))
        y[unsafe_offset=1] = sadd(py, smul(dt, vy))
        y[unsafe_offset=2] = vx
        y[unsafe_offset=3] = vy
        return
    var w = sload(x, 4)
    _ct_coef(w, dt, cf)
    var s = cf[unsafe_offset=0]
    var c = cf[unsafe_offset=1]
    var a = cf[unsafe_offset=2]
    var bq = cf[unsafe_offset=3]
    y[unsafe_offset=0] = sadd(px, ssub(smul(a, vx), smul(bq, vy)))
    y[unsafe_offset=1] = sadd(py, sadd(smul(bq, vx), smul(a, vy)))
    y[unsafe_offset=2] = ssub(smul(c, vx), smul(s, vy))
    y[unsafe_offset=3] = sadd(smul(s, vx), smul(c, vy))
    y[unsafe_offset=4] = w


@always_inline
def nl_fjac(tmodel: Int, dt: Float32, x: SP, n: Int, j: SP, cf: SP):
    """j (n x n) = the Jacobian of f at x."""
    for i in range(n * n):
        j[unsafe_offset=i] = Float32(0.0)
    for i in range(n):
        j[unsafe_offset=i * n + i] = Float32(1.0)
    if tmodel == SS_TM_CV:
        j[unsafe_offset=0 * n + 2] = dt
        j[unsafe_offset=1 * n + 3] = dt
        return
    var vx = sload(x, 2)
    var vy = sload(x, 3)
    _ct_coef(sload(x, 4), dt, cf)
    var s = cf[unsafe_offset=0]
    var c = cf[unsafe_offset=1]
    var a = cf[unsafe_offset=2]
    var bq = cf[unsafe_offset=3]
    var da = cf[unsafe_offset=4]
    var db = cf[unsafe_offset=5]
    j[unsafe_offset=0 * n + 2] = a
    j[unsafe_offset=0 * n + 3] = sneg(bq)
    j[unsafe_offset=0 * n + 4] = ssub(smul(vx, da), smul(vy, db))
    j[unsafe_offset=1 * n + 2] = bq
    j[unsafe_offset=1 * n + 3] = a
    j[unsafe_offset=1 * n + 4] = sadd(smul(vx, db), smul(vy, da))
    j[unsafe_offset=2 * n + 2] = c
    j[unsafe_offset=2 * n + 3] = sneg(s)
    j[unsafe_offset=2 * n + 4] = sneg(smul(dt, sadd(smul(s, vx), smul(c, vy))))
    j[unsafe_offset=3 * n + 2] = s
    j[unsafe_offset=3 * n + 3] = c
    j[unsafe_offset=3 * n + 4] = smul(dt, ssub(smul(c, vx), smul(s, vy)))


@always_inline
def nl_h(omodel: Int, sx: Float32, sy: Float32, x: SP, z: SP) -> Bool:
    """z = h(x); False at range 0 (range-bearing)."""
    if omodel == SS_OM_POS:
        z[unsafe_offset=0] = sload(x, 0)
        z[unsafe_offset=1] = sload(x, 1)
        return True
    var dx = ssub(sload(x, 0), sx)
    var dy = ssub(sload(x, 1), sy)
    var r2 = sadd(smul(dx, dx), smul(dy, dy))
    if not (r2 > Float32(0.0)):
        return False
    z[unsafe_offset=0] = ssqrt(r2)
    z[unsafe_offset=1] = s_atan2(dy, dx)
    return True


@always_inline
def nl_hjac(omodel: Int, sx: Float32, sy: Float32, x: SP, n: Int, j: SP) -> Bool:
    """j (2 x n) = the Jacobian of h at x; False at range 0."""
    for i in range(2 * n):
        j[unsafe_offset=i] = Float32(0.0)
    if omodel == SS_OM_POS:
        j[unsafe_offset=0] = Float32(1.0)
        j[unsafe_offset=n + 1] = Float32(1.0)
        return True
    var dx = ssub(sload(x, 0), sx)
    var dy = ssub(sload(x, 1), sy)
    var r2 = sadd(smul(dx, dx), smul(dy, dy))
    if not (r2 > Float32(0.0)):
        return False
    var r = ssqrt(r2)
    j[unsafe_offset=0] = sdiv(dx, r)
    j[unsafe_offset=1] = sdiv(dy, r)
    j[unsafe_offset=n + 0] = sneg(sdiv(dy, r2))
    j[unsafe_offset=n + 1] = sdiv(dx, r2)
    return True


@always_inline
def _innovation(omodel: Int, z: SP, zh: SP, m: Int, v: SP):
    """v = z - zh, the bearing component wrapped (range-bearing)."""
    for k in range(m):
        v[unsafe_offset=k] = ssub(sload(z, k), zh[unsafe_offset=k])
    if omodel == SS_OM_RB:
        v[unsafe_offset=1] = wrap_angle(v[unsafe_offset=1])


@always_inline
def user_jacobian(plan: SP, scr: SP, x: SP, n: Int, m: Int, y: SP, j: SP):
    """y = the program's m values at x, and j (m x n) its Jacobian there. `scr`: request.mojo `ss_user_words`."""
    um_outputs(plan, scr, x, y)
    var slots = um_header(plan, UH_SLOTS)
    var column = scr.unsafe_offset(2 * slots)
    for c in range(n):  # small-loop(the state's numbers)
        um_jacobian_column(plan, scr, scr.unsafe_offset(slots), c, column)
        for i in range(m):  # small-loop(the program's values)
            j[unsafe_offset=i * n + c] = column[unsafe_offset=i]


# ---------------------------------------------------------------- unscented pieces


@always_inline
def _ukf_weights(n: Int, alpha: Float32, beta: Float32, kappa: Float32, wts: SP) -> Float32:
    """Merwe's weights (module docstring): Wm at wts[0 .. 2n], Wc at wts[2n + 1 .. 4n + 1]; returns
    gamma = sqrt(n + lambda). The door refuses alpha <= 0 and n + kappa <= 0, so n + lambda > 0."""
    var nf = Float32(n)
    var a2 = smul(alpha, alpha)
    var lam = ssub(smul(a2, sadd(nf, kappa)), nf)
    var nl = sadd(nf, lam)
    var wm0 = sdiv(lam, nl)
    var wi = sdiv(Float32(1.0), smul(Float32(2.0), nl))
    var npts = 2 * n + 1
    wts[unsafe_offset=0] = wm0
    wts[unsafe_offset=npts] = sadd(wm0, sadd(ssub(Float32(1.0), a2), beta))
    for s in range(1, npts):
        wts[unsafe_offset=s] = wi
        wts[unsafe_offset=npts + s] = wi
    return ssqrt(nl)


@always_inline
def _sigma(n: Int, x: SP, l: SP, gamma: Float32, sig: SP):
    """The 2 n + 1 points (rows of n words): x, x + gamma L_i, x - gamma L_i (L lower, column i)."""
    for j in range(n):
        sig[unsafe_offset=j] = sload(x, j)
    for i in range(n):
        for j in range(n):
            var d = smul(gamma, l[unsafe_offset=j * n + i])
            sig[unsafe_offset=(1 + i) * n + j] = sadd(sload(x, j), d)
            sig[unsafe_offset=(1 + n + i) * n + j] = ssub(sload(x, j), d)


@always_inline
def _weighted_mean[WT: Int](npts: Int, wm: SP, pts: SP, width: Int, dst: SP):
    for j in range(width):
        dst[unsafe_offset=j] = tdot[WT](wm, 1, pts.unsafe_offset(j), width, npts)


@always_inline
def _bearing_mean[WT: Int](npts: Int, wm: SP, pts: SP, width: Int, tmp: SP) -> Float32:
    """atan2(sum Wm sin theta, sum Wm cos theta) over component 1 of the points (module docstring)."""
    for s in range(npts):
        tmp[unsafe_offset=2 * s] = ssin(pts[unsafe_offset=s * width + 1])
        tmp[unsafe_offset=2 * s + 1] = scos(pts[unsafe_offset=s * width + 1])
    return s_atan2(tdot[WT](wm, 1, tmp, 2, npts), tdot[WT](wm, 1, tmp.unsafe_offset(1), 2, npts))


@always_inline
def _weighted_cov[WT: Int](npts: Int, wc: SP, d: SP, width: Int, e: SP, add: SP, dst: SP):
    """dst (width x width, lower, mirrored) = sum_s Wc_s d_s d_s' + add, via e = Wc (row-scaled d)."""
    for s in range(npts):
        for j in range(width):
            e[unsafe_offset=s * width + j] = smul(wc[unsafe_offset=s], d[unsafe_offset=s * width + j])
    for i in range(width):
        for j in range(i + 1):
            dst[unsafe_offset=i * width + j] = sadd(tdot[WT](e.unsafe_offset(i), width, d.unsafe_offset(j), width, npts), sload(add, i * width + j))
    mirror_lower(dst, width)


# ---------------------------------------------------------------- the filter

@always_inline
def nl_filter_one[W: Int, UM: Bool](
    b: Int, nt: Int, n: Int, m: Int, nb: Int, kind: Int, tmodel: Int, omodel: Int, sqrt_form: Int,
    p_dt: Int, p_sx: Int, p_sy: Int, p_alpha: Int, p_beta: Int, p_kappa: Int,
    x: SP, q: SP, q_per: Int, r: SP, r_per: Int, x0: SP, x0_per: Int, p0: SP, p0_per: Int,
    mean: SP, keep_mean: Int, cov: SP, keep_cov: Int, llt: SP, ws: SP,
    xmask: Int, x_innov: SP, x_scov: SP, x_gain: SP, x_pmean: SP, x_pcov: SP, ut: SP, uo: SP, us: SP,
) -> Int32:
    """Filter b over its nt steps (module docstring): filtered means (B, T, n) and covariances (B, T, n, n) when
    kept, the log-likelihood terms (B, T). With xmask (statespace/request.mojo SS_X_*; the means and covariances
    kept) the asked intermediate results too, time first (statespace/kalman.mojo, THE INTERMEDIATE RESULTS; the gain
    is the filtered one, P_p H' S^{-1}). Returns the status word. UM: the caller's own models, their plans at ut and uo
    and this filter's words for them at us (read by that instance alone).
    The keep flags choose the body's output pointers by a branch, never a conditional expression (Metal;
    kalman.mojo `kept_or_slot`)."""
    if xmask != 0 and keep_mean != 0 and keep_cov != 0:
        return _nl_filter_body[W, True, True, True, UM](
            b, nt, n, m, nb, kind, tmodel, omodel, sqrt_form, p_dt, p_sx, p_sy, p_alpha, p_beta, p_kappa, x, q,
            q_per, r, r_per, x0, x0_per, p0, p0_per, mean, keep_mean, cov, keep_cov, llt, ws,
            xmask, x_innov, x_scov, x_gain, x_pmean, x_pcov, ut, uo, us)
    if keep_mean != 0:
        if keep_cov != 0:
            return _nl_filter_body[W, True, True, False, UM](
                b, nt, n, m, nb, kind, tmodel, omodel, sqrt_form, p_dt, p_sx, p_sy, p_alpha, p_beta, p_kappa, x, q,
                q_per, r, r_per, x0, x0_per, p0, p0_per, mean, keep_mean, cov, keep_cov, llt, ws,
                0, x_innov, x_scov, x_gain, x_pmean, x_pcov, ut, uo, us)
        return _nl_filter_body[W, True, False, False, UM](
            b, nt, n, m, nb, kind, tmodel, omodel, sqrt_form, p_dt, p_sx, p_sy, p_alpha, p_beta, p_kappa, x, q,
            q_per, r, r_per, x0, x0_per, p0, p0_per, mean, keep_mean, cov, keep_cov, llt, ws,
            0, x_innov, x_scov, x_gain, x_pmean, x_pcov, ut, uo, us)
    if keep_cov != 0:
        return _nl_filter_body[W, False, True, False, UM](
            b, nt, n, m, nb, kind, tmodel, omodel, sqrt_form, p_dt, p_sx, p_sy, p_alpha, p_beta, p_kappa, x, q,
            q_per, r, r_per, x0, x0_per, p0, p0_per, mean, keep_mean, cov, keep_cov, llt, ws,
            0, x_innov, x_scov, x_gain, x_pmean, x_pcov, ut, uo, us)
    return _nl_filter_body[W, False, False, False, UM](
        b, nt, n, m, nb, kind, tmodel, omodel, sqrt_form, p_dt, p_sx, p_sy, p_alpha, p_beta, p_kappa, x, q,
        q_per, r, r_per, x0, x0_per, p0, p0_per, mean, keep_mean, cov, keep_cov, llt, ws,
        0, x_innov, x_scov, x_gain, x_pmean, x_pcov, ut, uo, us)


@always_inline
def _nl_filter_body[W: Int, KM: Bool, KC: Bool, KX: Bool, UM: Bool](
    b: Int, nt: Int, n: Int, m: Int, nb: Int, kind: Int, tmodel: Int, omodel: Int, sqrt_form: Int,
    p_dt: Int, p_sx: Int, p_sy: Int, p_alpha: Int, p_beta: Int, p_kappa: Int,
    x: SP, q: SP, q_per: Int, r: SP, r_per: Int, x0: SP, x0_per: Int, p0: SP, p0_per: Int,
    mean: SP, keep_mean: Int, cov: SP, keep_cov: Int, llt: SP, ws: SP,
    xmask: Int, x_innov: SP, x_scov: SP, x_gain: SP, x_pmean: SP, x_pcov: SP, ut: SP, uo: SP, us: SP,
) -> Int32:
    """`nl_filter_one`'s one body; KM / KC are its keep flags (keep_mean / keep_cov != 0), KX the intermediate
    results (xmask != 0: KM and KC hold; their scratch is slot W_PF, which the kept covariances leave free), UM the
    caller's own models."""
    comptime WT = 4 * W
    var dt = bits_f32(p_dt)
    var sx = bits_f32(p_sx)
    var sy = bits_f32(p_sy)
    var qb = per(q, q_per, b, n * n)
    var rb = per(r, r_per, b, m * m)
    var x0b = per(x0, x0_per, b, n)
    var p0b = per(p0, p0_per, b, n * n)
    var xs = n if keep_mean != 0 else 0
    var cs = n * n if keep_cov != 0 else 0
    var xbase = kept_or_slot[KM](mean.unsafe_offset(b * nt * n), wvec(ws, nb, V_XF))
    var cbase = kept_or_slot[KC](cov.unsafe_offset(b * nt * n * n), wmat(ws, nb, W_PF))
    var xp = wvec(ws, nb, V_XP)
    var pp = wmat(ws, nb, W_PP)
    var sp = wmat(ws, nb, W_G)
    var sf = wmat(ws, nb, W_T)
    var sq = wmat(ws, nb, W_A)
    var sr = wmat(ws, nb, W_D)
    var fj = wmat(ws, nb, W_E)
    var hj = wmat(ws, nb, W_LP)
    var lz = wmat(ws, nb, W_S)
    var kt = wmat(ws, nb, W_KT)
    var pxz = wmat(ws, nb, W_HP)
    var tmp = wmat(ws, nb, W_FP)
    var at = wmat(ws, nb, W_TRIA)
    var v = wvec(ws, nb, V_V)
    var w = wvec(ws, nb, V_W)
    var u = wvec(ws, nb, V_U)
    var lg = wvec(ws, nb, V_LG)
    var zh = wvec(ws, nb, V_C)
    # the constant-turn coefficients (6 words over V_T1 and V_T2: constant turn has n = 5, so nb >= 8); the
    # covariance-form extended update leaves its log-likelihood term in word 0 (kalman.mojo `kf_update_v`)
    var cf = wvec(ws, nb, V_T1)
    var refl_e = wvec(ws, nb, V_T2)  # 2 nb words (slots V_T2, V_T3): the extended form's reflector
    var refl_u = wmat(ws, nb, W_REFL)
    var sigx = wsig(ws, nb, 0)
    var sigy = wsig(ws, nb, 1)
    var sige = wsig(ws, nb, 2)
    var wm = wweights(ws, nb)
    var wc = wm.unsafe_offset(2 * n + 1)
    var npts = 2 * n + 1
    var gamma = Float32(0.0)
    var sqrt_on = sqrt_form != 0
    var down0 = False
    var sw0 = Float32(0.0)
    var swi = Float32(0.0)
    if kind == SS_KIND_UKF:
        gamma = _ukf_weights(n, bits_f32(p_alpha), bits_f32(p_beta), bits_f32(p_kappa), wm)
        # PINNED DECISION: Wc_0 < 0 (on the word) makes the zeroth point's rank-one step a downdate
        down0 = wc[unsafe_offset=0] < Float32(0.0)
        sw0 = ssqrt(abs(wc[unsafe_offset=0]))
        swi = ssqrt(wc[unsafe_offset=1])
    if sqrt_on:
        copy_words(sq, qb, n * n)
        if chol_lower[W](sq, n) != 0:
            return ss_status(SS_ST_Q_NOT_PD, 0)
        copy_words(sr, rb, m * m)
        if chol_lower[W](sr, m) != 0:
            return ss_status(SS_ST_R_NOT_PD, 0)
    var lt = llt.unsafe_offset(b * nt)
    var steps = nt
    comptime if KX:
        if (xmask & SS_X_PRED) != 0:
            steps = nt + 1  # the prediction past the data (step T): its predict only, then the loop ends
    for t in range(steps):  # the recursion over time (serial by nature)
        var xf = xbase.unsafe_offset(t * xs)
        var pf = cbase.unsafe_offset(t * cs)
        # ------------------------------------------------ predict
        if t == 0:
            copy_words(xp, x0b, n)
            if sqrt_on:
                copy_words(sp, p0b, n * n)
                if chol_lower[W](sp, n) != 0:
                    return ss_status(SS_ST_P_NOT_PD, 0)
            else:
                copy_words(pp, p0b, n * n)
        else:
            var xprev = xbase.unsafe_offset((t - 1) * xs)
            var pprev = cbase.unsafe_offset((t - 1) * cs)
            if kind == SS_KIND_EKF:
                comptime if UM:
                    user_jacobian(ut, us, xprev, n, n, xp, fj)
                else:
                    nl_fjac(tmodel, dt, xprev, n, fj, cf)
                    nl_f(tmodel, dt, xprev, xp, cf)
                if sqrt_on:
                    # the linear filter's square-root time update with F the Jacobian (kalman.mojo `sqrt_predict`)
                    sqrt_predict[W](n, fj, sf, sq, at, refl_u, sp)
                else:
                    mat_mul[W](fj, pprev, tmp, n, n, n)
                    sym_mul_bt_add[W](tmp, fj, qb, pp, n, n)
            else:
                if sqrt_on:
                    _sigma(n, xprev, sf, gamma, sigx)
                else:
                    copy_words(tmp, pprev, n * n)
                    if chol_lower[W](tmp, n) != 0:
                        return ss_status(SS_ST_P_NOT_PD, t)
                    _sigma(n, xprev, tmp, gamma, sigx)
                for s in range(npts):
                    comptime if UM:
                        um_outputs(ut, us, sigx.unsafe_offset(s * n), sigy.unsafe_offset(s * n))
                    else:
                        nl_f(tmodel, dt, sigx.unsafe_offset(s * n), sigy.unsafe_offset(s * n), cf)
                _weighted_mean[WT](npts, wm, sigy, n, xp)
                for s in range(npts):
                    for j in range(n):
                        sigy[unsafe_offset=s * n + j] = ssub(sigy[unsafe_offset=s * n + j], xp[unsafe_offset=j])
                if sqrt_on:
                    for s in range(1, npts):
                        for i in range(n):
                            at[unsafe_offset=(s - 1) * n + i] = smul(swi, sigy[unsafe_offset=s * n + i])
                    for j in range(n):
                        for i in range(n):
                            at[unsafe_offset=(2 * n + j) * n + i] = sq[unsafe_offset=i * n + j]
                    tria[WT](at, 3 * n, n, refl_u)
                    copy_words(sp, at, n * n)
                    for i in range(n):
                        u[unsafe_offset=i] = smul(sw0, sigy[unsafe_offset=i])
                    if chol_rank1(sp, n, u, down0) != 0:
                        return ss_status(SS_ST_DOWNDATE, t)
                else:
                    _weighted_cov[WT](npts, wc, sigy, n, sige, qb, pp)
        comptime if KX:
            if (xmask & SS_X_PRED) != 0:
                # step t's predicted mean and covariance (the factor's S_p S_p' in the square-root forms)
                if sqrt_on:
                    x_pred_put[W](b, t, nt + 1, n, xp, sp, True, x_pmean, x_pcov, 1, wmat(ws, nb, W_PF))
                else:
                    x_pred_put[W](b, t, nt + 1, n, xp, pp, False, x_pmean, x_pcov, 1, wmat(ws, nb, W_PF))
            if t == nt:
                break  # the prediction past the data: no observation, no kept row
        # ------------------------------------------------ update
        var z = x.unsafe_offset((b * nt + t) * m)
        if obs_missing(z, m):
            copy_words(xf, xp, n)
            if sqrt_on:
                copy_words(sf, sp, n * n)
                if keep_cov != 0:
                    lower_times_upper[W](sf, n, pf)
            else:
                copy_words(pf, pp, n * n)
            lt[unsafe_offset=t] = Float32(0.0)
            comptime if KX:
                # a missing step: NaN innovation and covariance, a zero gain (kalman.mojo `x_update_put`)
                x_update_put[W, False](b, t, nt, n, m, True, xmask, v, lz, kt, fj, x_innov, x_scov, x_gain, 1, wmat(ws, nb, W_PF))
            continue
        if kind == SS_KIND_EKF:
            comptime if UM:
                user_jacobian(uo, us, xp, n, m, zh, hj)
            else:
                if not nl_hjac(omodel, sx, sy, xp, n, hj):
                    return ss_status(SS_ST_RANGE_ZERO, t)
                _ = nl_h(omodel, sx, sy, xp, zh)
            _innovation(omodel, z, zh, m, v)
            if sqrt_on:
                # the linear filter's square-root update with H the Jacobian (kalman.mojo `sqrt_update`)
                if sqrt_update[W](n, m, hj, sr, sp, v, xp, xf, sf, lz, w, lg, at, refl_e, lt.unsafe_offset(t)) != 0:
                    return ss_status(SS_ST_S_NOT_PD, t)
                if keep_cov != 0:
                    lower_times_upper[W](sf, n, pf)
                comptime if KX:
                    # K' from the triangularized array (slot W_KT, unused by this form), then the step's words
                    if (xmask & SS_X_GAIN) != 0:
                        gain_t_from_sqrt[W](n, m, at, lz, kt)
                    x_update_put[W, False](b, t, nt, n, m, False, xmask, v, lz, kt, fj, x_innov, x_scov, x_gain, 1,
                                           wmat(ws, nb, W_PF))
            else:
                if kf_update_v[W](n, m, nb, hj, rb, xp, pp, xf, pf, ws) != 0:
                    return ss_status(SS_ST_S_NOT_PD, t)
                lt[unsafe_offset=t] = cf[unsafe_offset=0]
                comptime if KX:
                    # `kf_update_v` left S's factor in slot W_S (lz) and K' in W_KT (kt)
                    x_update_put[W, False](b, t, nt, n, m, False, xmask, v, lz, kt, fj, x_innov, x_scov, x_gain, 1,
                                           wmat(ws, nb, W_PF))
            continue
        # unscented update: the points of (x_p, P_p)
        if sqrt_on:
            _sigma(n, xp, sp, gamma, sigx)
        else:
            copy_words(tmp, pp, n * n)
            if chol_lower[W](tmp, n) != 0:
                return ss_status(SS_ST_P_NOT_PD, t)
            _sigma(n, xp, tmp, gamma, sigx)
        for s in range(npts):
            comptime if UM:
                um_outputs(uo, us, sigx.unsafe_offset(s * n), sigy.unsafe_offset(s * m))
            else:
                if not nl_h(omodel, sx, sy, sigx.unsafe_offset(s * n), sigy.unsafe_offset(s * m)):
                    return ss_status(SS_ST_RANGE_ZERO, t)
        _weighted_mean[WT](npts, wm, sigy, m, zh)
        if omodel == SS_OM_RB:
            zh[unsafe_offset=1] = _bearing_mean[WT](npts, wm, sigy, m, sige)
        for s in range(npts):
            for k in range(m):
                sigy[unsafe_offset=s * m + k] = ssub(sigy[unsafe_offset=s * m + k], zh[unsafe_offset=k])
            if omodel == SS_OM_RB:
                sigy[unsafe_offset=s * m + 1] = wrap_angle(sigy[unsafe_offset=s * m + 1])
            for j in range(n):
                sigx[unsafe_offset=s * n + j] = ssub(sigx[unsafe_offset=s * n + j], xp[unsafe_offset=j])
        if sqrt_on:
            for s in range(1, npts):
                for k in range(m):
                    at[unsafe_offset=(s - 1) * m + k] = smul(swi, sigy[unsafe_offset=s * m + k])
            for j in range(m):
                for k in range(m):
                    at[unsafe_offset=(2 * n + j) * m + k] = sr[unsafe_offset=k * m + j]
            tria[WT](at, 2 * n + m, m, refl_u)
            copy_words(lz, at, m * m)
            for k in range(m):
                u[unsafe_offset=k] = smul(sw0, sigy[unsafe_offset=k])
            if chol_rank1(lz, m, u, down0) != 0:
                return ss_status(SS_ST_DOWNDATE, t)
        else:
            _weighted_cov[WT](npts, wc, sigy, m, sige, rb, lz)
            if chol_lower[W](lz, m) != 0:
                return ss_status(SS_ST_S_NOT_PD, t)
        # P_xz (n x m) = sum Wc dx dz'
        for s in range(npts):
            for j in range(n):
                sige[unsafe_offset=s * n + j] = smul(wc[unsafe_offset=s], sigx[unsafe_offset=s * n + j])
        for i in range(n):
            for k in range(m):
                pxz[unsafe_offset=i * m + k] = tdot[WT](sige.unsafe_offset(i), n, sigy.unsafe_offset(k), m, npts)
        # K' = S^{-1} P_xz'
        for k in range(m):
            for i in range(n):
                kt[unsafe_offset=k * n + i] = pxz[unsafe_offset=i * m + k]
        chol_solve_cols[W](lz, m, kt, n)
        _innovation(omodel, z, zh, m, v)
        lt[unsafe_offset=t] = ll_term[W](m, lz, v, w, lg)
        comptime if KX:
            # the step's innovation, S = L L' (L in lz, both forms) and the filtered gain (K' in kt)
            x_update_put[W, False](b, t, nt, n, m, False, xmask, v, lz, kt, fj, x_innov, x_scov, x_gain, 1,
                                   wmat(ws, nb, W_PF))
        for i in range(n):
            xf[unsafe_offset=i] = sadd(xp[unsafe_offset=i], tdot[W](kt.unsafe_offset(i), n, v, 1, m))
        if sqrt_on:
            # U = K S_z (n x m); S_f = S_p downdated by each column of U
            for i in range(n):
                for j in range(m):
                    tmp[unsafe_offset=i * m + j] = tdot[W](kt.unsafe_offset(i), n, lz.unsafe_offset(j), m, m)
            copy_words(sf, sp, n * n)
            for j in range(m):
                for i in range(n):
                    u[unsafe_offset=i] = tmp[unsafe_offset=i * m + j]
                if chol_rank1(sf, n, u, True) != 0:
                    return ss_status(SS_ST_DOWNDATE, t)
            if keep_cov != 0:
                lower_times_upper[W](sf, n, pf)
        else:
            for i in range(n):
                for j in range(i + 1):
                    pf[unsafe_offset=i * n + j] = ssub(pp[unsafe_offset=i * n + j], tdot[W](pxz.unsafe_offset(i * m), 1, kt.unsafe_offset(j), n, m))
            mirror_lower(pf, n)
    return Int32(0)
