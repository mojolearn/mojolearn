# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The linear Kalman filter, the Rauch-Tung-Striebel smoother and the information filter (lane nf-kalman,
2026-12-01): ONE body per operation for ONE filter (its whole time recursion), called by the device kernels (one
thread per filter, statespace/device.mojo) and the host column (one task per block of filters,
statespace/host.mojo). The recursion over time is serial by nature (step t reads step t - 1); the B filters are the
parallel axis. No launch, no allocation, no Python: every body is `@always_inline`.

THE MODEL (pykalman's names and conventions): x_0 ~ N(initial_state_mean, initial_state_covariance) is the state at
step 0 BEFORE observation 0 is seen (no transition is applied at step 0); x_{t+1} = F x_t + b + w_t, w ~ N(0, Q);
z_t = H x_t + d + v_t, v ~ N(0, R). F transition_matrices, b transition_offsets, Q transition_covariance,
H observation_matrices, d observation_offsets, R observation_covariance.

THE FILTER (square-root form; lane fix-statespace-sqrt, orchestrator 2026-12-04). The factor S (P = S S', lower)
is carried instead of P, so every covariance is a product S S' and positive semidefinite by construction: in float32
the covariance forms (the short form, then the Joseph form) left H P_p H' + R indefinite after the
statsmodels-compatible 1e6 approximate diffuse start, whose ~0.06 rounding in P swamps a small irregular variance.
Q, R and P0 are factored once (`chol_psd`, statespace/mat.mojo: positive semidefinite, a zero column where the
matrix is singular; a negative diagonal word is refused by name). Predict: x_p = F x_f + b; S_p = tria([F S_f, S_Q])
(`sqrt_predict`). Update (`sqrt_update`): the array [[S_R, H S_p], [0, S_p]] is triangularized (`tria`, Householder
QR, statespace/mat.mojo) into [[L, 0], [Kb, S_f]] with L L' = S = H P_p H' + R (so S >= R always; refused by name
when a diagonal word of L is not positive), Kb = P_p H' L^{-T}; v = z - H x_p - d, w = L^{-1} v, x_f = x_p + Kb w.
The step's log-likelihood term is -1/2 (m log 2 pi + 2 sum_k log L_kk + |w|^2); the terms are summed afterwards over
time as a fixed tree (statespace/arith.mojo `tree_sum`). The covariances returned are S S' (lower, mirrored). The
extended filter's square-root form runs the same two bodies (statespace/nonlinear.mojo), so on a linear model it
writes these words.
MISSING OBSERVATIONS (pykalman's masked-row rule): a step whose observation has any NaN word skips the update
(x_f = x_p, S_f = S_p) and adds a log-likelihood term of exactly 0.

THE SMOOTHER (RTS, square-root form): it reads the factors the filter keeps when the smoother follows (S_f,t in the
covariance output, S_p,t+1 in the predicted one). J_t = P_f,t F' P_p,t+1^{-1}, its transpose by two triangular
solves with S_p,t+1 (refused by name when a diagonal word of S_p,t+1 is not positive) of F S_f S_f';
x_s,t = x_f,t + J_t (x_s,t+1 - x_p,t+1); S_s,t = tria([(I - J_t F) S_f,t, J_t S_Q, J_t S_s,t+1]), the factor of
P_s,t = P_f,t + J_t (P_s,t+1 - P_p,t+1) J_t'. It runs in place over the filtered outputs, from T - 2 down to 0, and
replaces each factor by its S S' once no later step reads it.

THE COVARIANCE FORMS kept here: `kf_predict` and `kf_update` / `kf_update_v` (the Joseph form
P_f = (I - K H) P_p (I - K H)' + K R K') serve the extended filter's covariance form (statespace/nonlinear.mojo) and the structural fit's
likelihood after its exact diffuse burn (statespace/structural.mojo), which start from a well-scaled covariance.

THE INFORMATION FILTER: Y = P^{-1}, y = P^{-1} x. Predict, valid for a singular Y (a diffuse prior):
M = F^{-T} Y_f F^{-1}, G = (I + M Q)^{-1}, Y_p = G M (lower, mirrored), y_p = G F^{-T} y_f + Y_p b. Update:
Y_f = Y_p + H' R^{-1} H, y_f = y_p + H' R^{-1} (z - d). F^{-1}, R^{-1} and the two products with H are made once per
filter (Gauss-Jordan with partial pivoting, statespace/mat.mojo; a singular F or R is refused by name).
"""
from std.math import nan
from statespace.arith import SP, sadd, ssub, smul, slog, sload, is_missing, tdot, tree_sum, SS_LOG_2PI
from statespace.mat import (
    mirror_lower, copy_words, chol_lower, chol_psd, chol_solve_cols, chol_forward_vec, gj_inverse, mat_mul,
    sym_mul_bt_add, tria, lower_times_upper,
)
from statespace.request import (
    SS_NMAT, ss_status, SS_ST_S_NOT_PD, SS_ST_PRED_NOT_PD, SS_ST_F_SINGULAR, SS_ST_R_SINGULAR, SS_ST_P0_SINGULAR,
    SS_ST_G_SINGULAR, SS_ST_COV_NEGATIVE, SS_X_INNOV, SS_X_SCOV, SS_X_GAIN, SS_X_PRED,
)

# workspace matrix slots (nb x nb words each; statespace/request.mojo `ss_ws_words`)
comptime W_PP = 0
comptime W_PF = 1
comptime W_HP = 2
comptime W_S = 3
comptime W_KT = 4
comptime W_FP = 5
comptime W_A = 6
comptime W_LP = 7
comptime W_D = 8
comptime W_E = 9
comptime W_G = 10
comptime W_AUG = 11  # two slots: 11 and 12 (n x 2n)
comptime W_T = 13
# the linear square-root bodies' compound array A' (statespace/mat.mojo `tria`): slots 2 .. 5 (W_HP .. W_FP), up to
# (m + n)^2 <= 4 nb^2 words; slots 14 .. 17 stay free for the structural fit's model (statespace/structural.mojo)
comptime W_SQA = 2
# the Joseph update's I - K H and (I - K H) P_p (slots 18 and 19; statespace/request.mojo SS_NMAT)
comptime W_JA = 18
comptime W_JT = 19
# workspace vector slots (nb words each)
comptime V_XP = 0
comptime V_XF = 1
comptime V_V = 2
comptime V_W = 3
comptime V_DX = 4
comptime V_U = 5
comptime V_LG = 6
comptime V_C = 7
comptime V_X0 = 8
comptime V_T1 = 9
comptime V_T2 = 10
comptime V_T3 = 11


@always_inline
def wmat(ws: SP, nb: Int, slot: Int) -> SP:
    return ws.unsafe_offset(slot * nb * nb)


@always_inline
def wvec(ws: SP, nb: Int, slot: Int) -> SP:
    return ws.unsafe_offset(SS_NMAT * nb * nb).unsafe_offset(slot * nb)


@always_inline
def per(p: SP, flag: Int, b: Int, words: Int) -> SP:
    """Filter b's model array: the shared words (flag 0) or entry b of a per-filter array."""
    if flag != 0:
        return p.unsafe_offset(b * words)
    return p


@always_inline
def obs_missing(z: SP, m: Int) -> Bool:
    """PINNED DECISION (statespace/arith.mojo `is_missing`): the step is missing when ANY of its m words is a NaN."""
    var missing = False
    for k in range(m):
        if is_missing(z[unsafe_offset=k]):
            missing = True
    return missing


@always_inline
def kf_update[W: Int](
    n: Int, m: Int, nb: Int, z: SP, hb: SP, rb: SP, dofb: SP, xp: SP, pp: SP, xf: SP, pf: SP, ws: SP,
) -> Int:
    """The update of one step (module docstring), from (xp, pp) into (xf, pf). Returns 0 with the step's
    log-likelihood term in ws's V_T1 word 0, or 1 when S is not positive definite. `pf` and `pp` never alias."""
    var v = wvec(ws, nb, V_V)
    for k in range(m):
        v[unsafe_offset=k] = ssub(sload(z, k), sadd(tdot[W](hb.unsafe_offset(k * n), 1, xp, 1, n), sload(dofb, k)))
    return kf_update_v[W](n, m, nb, hb, rb, xp, pp, xf, pf, ws)


@always_inline
def kf_update_v[W: Int](n: Int, m: Int, nb: Int, hb: SP, rb: SP, xp: SP, pp: SP, xf: SP, pf: SP, ws: SP) -> Int:
    """The covariance-form update with the innovation v already in ws's V_V slot (the structural likelihood's
    z - H x_p - d, the extended filter's z - h(x_p) with its bearing wrapped): S, its factor, the gain, the posterior
    and the step's term."""
    var hp = wmat(ws, nb, W_HP)
    var s = wmat(ws, nb, W_S)
    var kt = wmat(ws, nb, W_KT)
    var v = wvec(ws, nb, V_V)
    var w = wvec(ws, nb, V_W)
    var lg = wvec(ws, nb, V_LG)
    mat_mul[W](hb, pp, hp, m, n, n)
    sym_mul_bt_add[W](hp, hb, rb, s, m, n)
    if chol_lower[W](s, m) != 0:
        return 1
    for i in range(m * n):
        kt[unsafe_offset=i] = hp[unsafe_offset=i]
    chol_solve_cols[W](s, m, kt, n)
    var term = ll_term[W](m, s, v, w, lg)
    for i in range(n):
        xf[unsafe_offset=i] = sadd(xp[unsafe_offset=i], tdot[W](kt.unsafe_offset(i), n, v, 1, m))
    # JOSEPH FORM (orchestrator, 2026-12-04): P_f = (I - K H) P_p (I - K H)' + K R K', the lower triangle formed
    # and mirrored. The short form P_p - K H P_p subtracts two words near the approximate diffuse prior (1e6 x the
    # series scale, statsmodels' start) and in float32 left P_f indefinite where the diffuse part collapses (the
    # structural fit's smoother refused S at step 6 = the state count); the Joseph form is a congruence plus a
    # positive term, so the posterior stays positive semidefinite. K[i, k] = kt[k n + i].
    var ja = wmat(ws, nb, W_JA)
    var jt = wmat(ws, nb, W_JT)
    for i in range(n):
        for l in range(n):
            var kh = tdot[W](kt.unsafe_offset(i), n, hb.unsafe_offset(l), n, m)
            ja[unsafe_offset=i * n + l] = ssub(Float32(1.0), kh) if i == l else ssub(Float32(0.0), kh)
    mat_mul[W](ja, pp, jt, n, n, n)
    # R K' (m x n) into hp, which the gain no longer needs
    for k in range(m):
        for j in range(n):
            hp[unsafe_offset=k * n + j] = tdot[W](rb.unsafe_offset(k * m), 1, kt.unsafe_offset(j), n, m)
    for i in range(n):
        for j in range(i + 1):
            pf[unsafe_offset=i * n + j] = sadd(tdot[W](jt.unsafe_offset(i * n), 1, ja.unsafe_offset(j * n), 1, n), tdot[W](kt.unsafe_offset(i), n, hp.unsafe_offset(j), n, m))
    mirror_lower(pf, n)
    var slot = wvec(ws, nb, V_T1)
    slot[unsafe_offset=0] = term
    return 0


@always_inline
def kf_predict[W: Int](n: Int, nb: Int, fb: SP, qb: SP, bob: SP, xf: SP, pf: SP, xp: SP, pp: SP, ws: SP):
    """x_p = F x_f + b; P_p = F P_f F' + Q (lower, mirrored). `pp` never aliases `pf`."""
    var fp = wmat(ws, nb, W_FP)
    lin_predict_mean[W](n, fb, bob, xf, xp)
    mat_mul[W](fb, pf, fp, n, n, n)
    sym_mul_bt_add[W](fp, fb, qb, pp, n, n)


@always_inline
def ll_term[W: Int](m: Int, lz: SP, v: SP, w: SP, lg: SP) -> Float32:
    """-1/2 (m log 2 pi + 2 sum log L_kk + |L^{-1} v|^2) for the lower factor L (m x m, at `lz`) of the innovation
    covariance; w = L^{-1} v is left at `w`, `lg` holds m words of scratch."""
    chol_forward_vec[W](lz, m, v, w)
    var quad = tdot[W](w, 1, w, 1, m)
    for k in range(m):
        lg[unsafe_offset=k] = slog(lz[unsafe_offset=k * m + k])
    var logdet = smul(Float32(2.0), tree_sum(lg, m))
    return smul(Float32(-0.5), sadd(sadd(smul(Float32(m), SS_LOG_2PI), logdet), quad))


@always_inline
def sqrt_predict[W: Int](n: Int, fb: SP, sf: SP, sq: SP, at: SP, refl: SP, sp: SP):
    """The square-root time update (module docstring): S_p = tria([F S_f, S_Q]) into `sp` (n x n, lower). `at` holds
    2 n x n words (A' : rows r < n are (F S_f)' row r, rows n + j are S_Q column j), `refl` 2 n words. `fb` is F (the
    linear model's) or the Jacobian at x_f (the extended filter's)."""
    for rr in range(n):
        for i in range(n):
            at[unsafe_offset=rr * n + i] = tdot[W](fb.unsafe_offset(i * n), 1, sf.unsafe_offset(rr), n, n)
    for j in range(n):
        for i in range(n):
            at[unsafe_offset=(n + j) * n + i] = sq[unsafe_offset=i * n + j]
    tria[2 * W](at, 2 * n, n, refl)
    copy_words(sp, at, n * n)


@always_inline
def sqrt_update[W: Int](
    n: Int, m: Int, hb: SP, sr: SP, sp: SP, v: SP, xp: SP, xf: SP, sf: SP, lz: SP, w: SP, lg: SP, at: SP, refl: SP,
    term: SP,
) -> Int:
    """The square-root measurement update (module docstring) with the innovation v already formed: triangularizes
    A' ((m + n) x (m + n)) = [[S_R', 0], [(H S_p)', S_p']] at `at` ((m + n)^2 words; `refl` m + n words), takes
    L (m x m) into `lz`, S_f into `sf`, the step's log-likelihood term into term[0] and x_f = x_p + Kb L^{-1} v into
    `xf`. Returns 0, or 1 when a diagonal word of L is not positive (S is not positive definite). `hb` is H or the
    Jacobian at x_p."""
    var c = m + n
    for i in range(c * c):
        at[unsafe_offset=i] = Float32(0.0)
    for i in range(m):
        for j in range(m):
            at[unsafe_offset=i * c + j] = sr[unsafe_offset=j * m + i]
    for rr in range(n):
        for j in range(m):
            at[unsafe_offset=(m + rr) * c + j] = tdot[W](hb.unsafe_offset(j * n), 1, sp.unsafe_offset(rr), n, n)
        for j in range(n):
            at[unsafe_offset=(m + rr) * c + m + j] = sp[unsafe_offset=j * n + rr]
    tria[2 * W](at, c, c, refl)
    for i in range(m):
        for j in range(m):
            lz[unsafe_offset=i * m + j] = at[unsafe_offset=i * c + j]
        if not (lz[unsafe_offset=i * m + i] > Float32(0.0)):
            return 1
    for i in range(n):
        for j in range(n):
            sf[unsafe_offset=i * n + j] = at[unsafe_offset=(m + i) * c + m + j]
    term[unsafe_offset=0] = ll_term[W](m, lz, v, w, lg)
    # Kb is rows m .. m + n - 1, columns 0 .. m - 1 of the triangularized array
    for i in range(n):
        xf[unsafe_offset=i] = sadd(xp[unsafe_offset=i], tdot[W](at.unsafe_offset((m + i) * c), 1, w, 1, m))
    return 0


@always_inline
def lin_predict_mean[W: Int](n: Int, fb: SP, bob: SP, xprev: SP, xp: SP):
    """The linear time update of the mean, x_p = F x_prev + b (n words): ONE body for the filter's steps, its last
    prediction past the data (`_kf_filter_body`, return_predicted) and the covariance form's `kf_predict`."""
    for i in range(n):
        xp[unsafe_offset=i] = sadd(tdot[W](fb.unsafe_offset(i * n), 1, xprev, 1, n), sload(bob, i))


# ---------------------------------------------------------------- THE INTERMEDIATE RESULTS (task T10, 2026-12-22)
#
# statsmodels' filter results, asked by the caller (statespace/request.mojo SS_X_*, the addresses of the outputs):
# forecasts_error v_t, forecasts_error_cov S_t = H P_p H' + R, kalman_gain (statsmodels' K_t = F P_p H' S^{-1}, the
# gain into the next predicted state: the linear filters; the nonlinear filters write the filtered gain
# P_p H' S^{-1}, their transition being no matrix), predicted_state / predicted_state_cov (steps 0 .. T: the last is
# the prediction past the data, as statsmodels' nobs + 1 columns). A caller who asks nothing runs the body's variant
# KX = False, the code it ran before: no store, no branch, no copy. In the KX variant the asked words are written
# once per step from what the step already holds (v, L of S, the triangularized array's Kb, x_p, S_p), at most one
# small triangular solve and one product more per step. A missing step (any NaN word: the step is skipped whole, the
# update not made) has a zero gain; the linear filters write statsmodels' innovation z - H x_p - d there (NaN in the
# missing words) and its covariance H P_p H' + R (`x_missing_linear_put`), the nonlinear ones NaN for both.


@always_inline
def xo(b: Int, t: Int, j: Int, steps: Int, w: Int, tmajor: Int) -> Int:
    """The word of element j (of w per step) at step t of filter b in an intermediate result of `steps` steps per
    filter: time first, (B, steps, w), the filters' layout (tmajor 1), or time last, (B, w, steps), statsmodels'
    layout of the structural fit (tmajor 0)."""
    if tmajor != 0:
        return (b * steps + t) * w + j
    return (b * w + j) * steps + t


@always_inline
def x_put(dst: SP, b: Int, t: Int, src: SP, w: Int, steps: Int, tmajor: Int):
    """The w words at `src` as step t of filter b of the intermediate result at `dst` (`xo`)."""
    for j in range(w):
        dst[unsafe_offset=xo(b, t, j, steps, w, tmajor)] = src[unsafe_offset=j]


@always_inline
def x_fill(dst: SP, b: Int, t: Int, w: Int, steps: Int, tmajor: Int, value: Float32):
    """Step t of filter b of the intermediate result at `dst` set to `value` (w words)."""
    for j in range(w):
        dst[unsafe_offset=xo(b, t, j, steps, w, tmajor)] = value


@always_inline
def gain_t_from_sqrt[W: Int](n: Int, m: Int, at: SP, lz: SP, kt: SP):
    """K' (m x n, K[i, k] = kt[k n + i]) of the filtered gain K = P_p H' S^{-1}, from the square-root update
    (`sqrt_update`): its triangularized array holds Kb = P_p H' L^{-T} at rows m .. m + n - 1, columns 0 .. m - 1
    (row stride m + n), and L (m x m) is at `lz`. H P_p = L Kb' (L lower), then the two triangular solves with L
    (`chol_solve_cols`, the body every gain of this family is solved with)."""
    var c = m + n
    for k in range(m):
        for i in range(n):
            kt[unsafe_offset=k * n + i] = tdot[W](lz.unsafe_offset(k * m), 1, at.unsafe_offset((m + i) * c), 1, k + 1)
    chol_solve_cols[W](lz, m, kt, n)


@always_inline
def x_gain_put[W: Int, TRANSITION: Bool](
    b: Int, t: Int, nt: Int, n: Int, m: Int, kt: SP, fb: SP, dst: SP, tmajor: Int,
):
    """Step t's gain (n x m, row-major per step) from K' at `kt`: statsmodels' F K when TRANSITION (the linear
    filters: F at `fb`), else the filtered gain K (the nonlinear filters)."""
    for i in range(n):
        for k in range(m):
            var g: Float32
            comptime if TRANSITION:
                g = tdot[W](fb.unsafe_offset(i * n), 1, kt.unsafe_offset(k * n), 1, n)
            else:
                g = kt[unsafe_offset=k * n + i]
            dst[unsafe_offset=xo(b, t, i * m + k, nt, n * m, tmajor)] = g


@always_inline
def x_pred_put[W: Int](
    b: Int, t: Int, steps: Int, n: Int, xp: SP, pp: SP, is_factor: Bool, x_pmean: SP, x_pcov: SP, tmajor: Int,
    tmp: SP,
):
    """Step t's predicted mean (n words at `xp`) and covariance: the n x n at `pp`, or S_p S_p' when it holds the
    factor S_p (formed in `tmp`, n x n words of workspace)."""
    x_put(x_pmean, b, t, xp, n, steps, tmajor)
    if is_factor:
        lower_times_upper[W](pp, n, tmp)
        x_put(x_pcov, b, t, tmp, n * n, steps, tmajor)
    else:
        x_put(x_pcov, b, t, pp, n * n, steps, tmajor)


@always_inline
def x_update_put[W: Int, TRANSITION: Bool](
    b: Int, t: Int, nt: Int, n: Int, m: Int, missing: Bool, xmask: Int, v: SP, lz: SP, kt: SP, fb: SP,
    x_innov: SP, x_scov: SP, x_gain: SP, tmajor: Int, tmp: SP,
):
    """Step t's innovation (v, m words), its covariance S = L L' (L at `lz`; formed in `tmp`, m x m words) and its
    gain (K' at `kt`, `x_gain_put`), each when asked; a missing step: NaN, NaN and 0."""
    if missing:
        if (xmask & SS_X_INNOV) != 0:
            x_fill(x_innov, b, t, m, nt, tmajor, nan[DType.float32]())
        if (xmask & SS_X_SCOV) != 0:
            x_fill(x_scov, b, t, m * m, nt, tmajor, nan[DType.float32]())
        if (xmask & SS_X_GAIN) != 0:
            x_fill(x_gain, b, t, n * m, nt, tmajor, Float32(0.0))
        return
    if (xmask & SS_X_INNOV) != 0:
        x_put(x_innov, b, t, v, m, nt, tmajor)
    if (xmask & SS_X_SCOV) != 0:
        lower_times_upper[W](lz, m, tmp)
        x_put(x_scov, b, t, tmp, m * m, nt, tmajor)
    if (xmask & SS_X_GAIN) != 0:
        x_gain_put[W, TRANSITION](b, t, nt, n, m, kt, fb, x_gain, tmajor)


@always_inline
def x_missing_linear_put[W: Int](
    b: Int, t: Int, nt: Int, n: Int, m: Int, xmask: Int, z: SP, hb: SP, dofb: SP, rb: SP, xp: SP, sp: SP, v: SP,
    x_innov: SP, x_scov: SP, x_gain: SP, tmajor: Int, hs: SP, tmp: SP,
):
    """A missing step of a linear filter, as statsmodels fills it: the innovation z - H x_p - d (NaN in the missing
    words; the filter's own form of it, `_kf_filter_body`), its covariance H P_p H' + R = (H S_p)(H S_p)' + R (H S_p
    formed in `hs`, m x n words; S in `tmp`, m x m) and a zero gain (no update is made)."""
    if (xmask & SS_X_INNOV) != 0:
        for k in range(m):
            v[unsafe_offset=k] = ssub(sload(z, k), sadd(tdot[W](hb.unsafe_offset(k * n), 1, xp, 1, n), sload(dofb, k)))
        x_put(x_innov, b, t, v, m, nt, tmajor)
    if (xmask & SS_X_SCOV) != 0:
        for k in range(m):
            for j in range(n):
                hs[unsafe_offset=k * n + j] = tdot[W](hb.unsafe_offset(k * n), 1, sp.unsafe_offset(j), n, n)
        for k in range(m):
            for l in range(k + 1):
                tmp[unsafe_offset=k * m + l] = sadd(tdot[W](hs.unsafe_offset(k * n), 1, hs.unsafe_offset(l * n), 1, n), sload(rb, k * m + l))
        mirror_lower(tmp, m)
        x_put(x_scov, b, t, tmp, m * m, nt, tmajor)
    if (xmask & SS_X_GAIN) != 0:
        x_fill(x_gain, b, t, n * m, nt, tmajor, Float32(0.0))


@always_inline
def kept_or_slot[KEEP: Bool](kept: SP, slot: SP) -> SP:
    """`kept` when KEEP, else the workspace `slot`, decided at compile time. Lane nf-integrate-1 (2026-12-01): a
    runtime conditional expression between an output pointer and a workspace pointer (thread-local words on
    Apple) reads zeros on Metal; the callers branch on the keep flags and call a body specialised per choice."""
    comptime if KEEP:
        return kept
    else:
        return slot


@always_inline
def kf_filter_one[W: Int](
    b: Int, nt: Int, n: Int, m: Int, nb: Int,
    x: SP, f: SP, f_per: Int, h: SP, h_per: Int, q: SP, q_per: Int, r: SP, r_per: Int,
    bo: SP, bo_per: Int, dof: SP, dof_per: Int, x0: SP, x0_per: Int, p0: SP, p0_per: Int,
    mean: SP, keep_mean: Int, cov: SP, keep_cov: Int, pmean: SP, pcov: SP, keep_pred: Int, llt: SP, ws: SP,
    xmask: Int, x_innov: SP, x_scov: SP, x_gain: SP, x_pmean: SP, x_pcov: SP, tmajor: Int,
) -> Int32:
    """Filter b over its nt steps (module docstring). Filtered means go to `mean` (B, T, n) when kept, else to one
    workspace slot (overwritten step by step), the predicted means to `pmean` likewise; filtered covariances S_f S_f'
    go to `cov` (B, T, n, n) when kept. With keep_pred (the smoother follows) `cov` and `pcov` receive the factors
    S_f and S_p instead, which `kf_smooth_one` reads and turns into covariances. The log-likelihood terms go to llt
    (B, T). With xmask (statespace/request.mojo SS_X_*; the means and covariances kept) the asked intermediate
    results are written too (the section above; tmajor their layout, `xo`). Returns the status word (0 or the
    refusal).
    The keep flags choose the body's output pointers by a branch, never a conditional expression (Metal)."""
    if xmask != 0 and keep_mean != 0 and keep_cov != 0:
        # the intermediate results asked: the filter op and the structural fit's filter keep both outputs
        if keep_pred != 0:
            return _kf_filter_body[W, True, True, True, True](
                b, nt, n, m, nb, x, f, f_per, h, h_per, q, q_per, r, r_per, bo, bo_per, dof, dof_per, x0,
                x0_per, p0, p0_per, mean, keep_mean, cov, keep_cov, pmean, pcov, keep_pred, llt, ws,
                xmask, x_innov, x_scov, x_gain, x_pmean, x_pcov, tmajor)
        return _kf_filter_body[W, True, True, False, True](
            b, nt, n, m, nb, x, f, f_per, h, h_per, q, q_per, r, r_per, bo, bo_per, dof, dof_per, x0,
            x0_per, p0, p0_per, mean, keep_mean, cov, keep_cov, pmean, pcov, keep_pred, llt, ws,
            xmask, x_innov, x_scov, x_gain, x_pmean, x_pcov, tmajor)
    if keep_pred != 0:
        if keep_mean != 0:
            if keep_cov != 0:
                return _kf_filter_body[W, True, True, True, False](
                    b, nt, n, m, nb, x, f, f_per, h, h_per, q, q_per, r, r_per, bo, bo_per, dof, dof_per, x0,
                    x0_per, p0, p0_per, mean, keep_mean, cov, keep_cov, pmean, pcov, keep_pred, llt, ws,
                    0, x_innov, x_scov, x_gain, x_pmean, x_pcov, tmajor)
            return _kf_filter_body[W, True, False, True, False](
                b, nt, n, m, nb, x, f, f_per, h, h_per, q, q_per, r, r_per, bo, bo_per, dof, dof_per, x0,
                x0_per, p0, p0_per, mean, keep_mean, cov, keep_cov, pmean, pcov, keep_pred, llt, ws,
                0, x_innov, x_scov, x_gain, x_pmean, x_pcov, tmajor)
        if keep_cov != 0:
            return _kf_filter_body[W, False, True, True, False](
                b, nt, n, m, nb, x, f, f_per, h, h_per, q, q_per, r, r_per, bo, bo_per, dof, dof_per, x0,
                x0_per, p0, p0_per, mean, keep_mean, cov, keep_cov, pmean, pcov, keep_pred, llt, ws,
                0, x_innov, x_scov, x_gain, x_pmean, x_pcov, tmajor)
        return _kf_filter_body[W, False, False, True, False](
            b, nt, n, m, nb, x, f, f_per, h, h_per, q, q_per, r, r_per, bo, bo_per, dof, dof_per, x0,
            x0_per, p0, p0_per, mean, keep_mean, cov, keep_cov, pmean, pcov, keep_pred, llt, ws,
            0, x_innov, x_scov, x_gain, x_pmean, x_pcov, tmajor)
    if keep_mean != 0:
        if keep_cov != 0:
            return _kf_filter_body[W, True, True, False, False](
                b, nt, n, m, nb, x, f, f_per, h, h_per, q, q_per, r, r_per, bo, bo_per, dof, dof_per, x0,
                x0_per, p0, p0_per, mean, keep_mean, cov, keep_cov, pmean, pcov, keep_pred, llt, ws,
                0, x_innov, x_scov, x_gain, x_pmean, x_pcov, tmajor)
        return _kf_filter_body[W, True, False, False, False](
            b, nt, n, m, nb, x, f, f_per, h, h_per, q, q_per, r, r_per, bo, bo_per, dof, dof_per, x0,
            x0_per, p0, p0_per, mean, keep_mean, cov, keep_cov, pmean, pcov, keep_pred, llt, ws,
            0, x_innov, x_scov, x_gain, x_pmean, x_pcov, tmajor)
    if keep_cov != 0:
        return _kf_filter_body[W, False, True, False, False](
            b, nt, n, m, nb, x, f, f_per, h, h_per, q, q_per, r, r_per, bo, bo_per, dof, dof_per, x0,
            x0_per, p0, p0_per, mean, keep_mean, cov, keep_cov, pmean, pcov, keep_pred, llt, ws,
            0, x_innov, x_scov, x_gain, x_pmean, x_pcov, tmajor)
    return _kf_filter_body[W, False, False, False, False](
        b, nt, n, m, nb, x, f, f_per, h, h_per, q, q_per, r, r_per, bo, bo_per, dof, dof_per, x0,
        x0_per, p0, p0_per, mean, keep_mean, cov, keep_cov, pmean, pcov, keep_pred, llt, ws,
        0, x_innov, x_scov, x_gain, x_pmean, x_pcov, tmajor)


@always_inline
def _kf_filter_body[W: Int, KM: Bool, KC: Bool, KP: Bool, KX: Bool](
    b: Int, nt: Int, n: Int, m: Int, nb: Int,
    x: SP, f: SP, f_per: Int, h: SP, h_per: Int, q: SP, q_per: Int, r: SP, r_per: Int,
    bo: SP, bo_per: Int, dof: SP, dof_per: Int, x0: SP, x0_per: Int, p0: SP, p0_per: Int,
    mean: SP, keep_mean: Int, cov: SP, keep_cov: Int, pmean: SP, pcov: SP, keep_pred: Int, llt: SP, ws: SP,
    xmask: Int, x_innov: SP, x_scov: SP, x_gain: SP, x_pmean: SP, x_pcov: SP, tmajor: Int,
) -> Int32:
    """`kf_filter_one`'s one body; KM / KC / KP are its keep flags (keep_mean / keep_cov / keep_pred != 0), KX the
    intermediate results (xmask != 0: KM and KC hold)."""
    var fb = per(f, f_per, b, n * n)
    var hb = per(h, h_per, b, m * n)
    var qb = per(q, q_per, b, n * n)
    var rb = per(r, r_per, b, m * m)
    var bob = per(bo, bo_per, b, n)
    var dofb = per(dof, dof_per, b, m)
    var x0b = per(x0, x0_per, b, n)
    var p0b = per(p0, p0_per, b, n * n)
    var xs = n if keep_mean != 0 else 0
    var ps = n if keep_pred != 0 else 0
    var xbase = kept_or_slot[KM](mean.unsafe_offset(b * nt * n), wvec(ws, nb, V_XF))
    var pbase = kept_or_slot[KP](pmean.unsafe_offset(b * nt * n), wvec(ws, nb, V_XP))
    # the covariance outputs are written under compile-time branches only (KC / KP), never through a runtime choice
    # of pointer (Metal, `kept_or_slot`)
    var cb = cov.unsafe_offset(b * nt * n * n)
    var pcb = pcov.unsafe_offset(b * nt * n * n)
    var sp = wmat(ws, nb, W_PP)  # S_p of the current step
    var sf = wmat(ws, nb, W_PF)  # S_f of the current step (the next step's predict reads it)
    var at = wmat(ws, nb, W_SQA)
    var lz = wmat(ws, nb, W_A)
    var sr = wmat(ws, nb, W_E)
    var sq = wmat(ws, nb, W_G)
    var v = wvec(ws, nb, V_V)
    var w = wvec(ws, nb, V_W)
    var lg = wvec(ws, nb, V_LG)
    var refl = wvec(ws, nb, V_T2)  # 2 nb words (slots V_T2, V_T3) >= m + n
    copy_words(sq, qb, n * n)
    if chol_psd[W](sq, n) != 0:
        return ss_status(SS_ST_COV_NEGATIVE, 0)
    copy_words(sr, rb, m * m)
    if chol_psd[W](sr, m) != 0:
        return ss_status(SS_ST_COV_NEGATIVE, 0)
    var lt = llt.unsafe_offset(b * nt)
    for t in range(nt):  # the recursion over time (serial by nature)
        var xp = pbase.unsafe_offset(t * ps)
        var xf = xbase.unsafe_offset(t * xs)
        if t == 0:
            copy_words(xp, x0b, n)
            copy_words(sp, p0b, n * n)
            if chol_psd[W](sp, n) != 0:
                return ss_status(SS_ST_COV_NEGATIVE, 0)
        else:
            lin_predict_mean[W](n, fb, bob, xbase.unsafe_offset((t - 1) * xs), xp)
            sqrt_predict[W](n, fb, sf, sq, at, refl, sp)
        comptime if KX:
            if (xmask & SS_X_PRED) != 0:
                # the predicted mean and covariance S_p S_p' of step t (scratch: slot W_T, which this body leaves free)
                x_pred_put[W](b, t, nt + 1, n, xp, sp, True, x_pmean, x_pcov, tmajor, wmat(ws, nb, W_T))
        var z = x.unsafe_offset((b * nt + t) * m)
        var missing = obs_missing(z, m)
        if missing:
            copy_words(xf, xp, n)
            copy_words(sf, sp, n * n)
            lt[unsafe_offset=t] = Float32(0.0)
        else:
            for k in range(m):
                v[unsafe_offset=k] = ssub(sload(z, k), sadd(tdot[W](hb.unsafe_offset(k * n), 1, xp, 1, n), sload(dofb, k)))
            if sqrt_update[W](n, m, hb, sr, sp, v, xp, xf, sf, lz, w, lg, at, refl, lt.unsafe_offset(t)) != 0:
                return ss_status(SS_ST_S_NOT_PD, t)
        comptime if KX:
            # the step's innovation, its covariance L L' and statsmodels' gain F K (K' formed in slot W_D from the
            # triangularized array `at`, which the next step's predict overwrites; S in slot W_LP: both free here).
            # A missing step: statsmodels' innovation and covariance, H S_p formed in `at` (unused by a skipped step)
            if missing:
                x_missing_linear_put[W](b, t, nt, n, m, xmask, z, hb, dofb, rb, xp, sp, v, x_innov, x_scov, x_gain,
                                        tmajor, at, wmat(ws, nb, W_LP))
            else:
                var kt = wmat(ws, nb, W_D)
                if (xmask & SS_X_GAIN) != 0:
                    gain_t_from_sqrt[W](n, m, at, lz, kt)
                x_update_put[W, True](b, t, nt, n, m, False, xmask, v, lz, kt, fb, x_innov, x_scov, x_gain, tmajor,
                                      wmat(ws, nb, W_LP))
        comptime if KP:
            # the smoother follows: it reads the factors (kf_smooth_one turns them into covariances)
            copy_words(pcb.unsafe_offset(t * n * n), sp, n * n)
            comptime if KC:
                copy_words(cb.unsafe_offset(t * n * n), sf, n * n)
        else:
            comptime if KC:
                lower_times_upper[W](sf, n, cb.unsafe_offset(t * n * n))
    comptime if KX:
        if (xmask & SS_X_PRED) != 0 and nt > 0:
            # statsmodels' last predicted state, past the data: x_p,T = F x_f,T-1 + b, S_p,T = tria([F S_f, S_Q])
            # (the steps' own bodies, into workspace: the kept rows end at T - 1)
            var xq = wvec(ws, nb, V_U)
            lin_predict_mean[W](n, fb, bob, xbase.unsafe_offset((nt - 1) * xs), xq)
            sqrt_predict[W](n, fb, sf, sq, at, refl, sp)
            x_pred_put[W](b, nt, nt + 1, n, xq, sp, True, x_pmean, x_pcov, tmajor, wmat(ws, nb, W_T))
    return Int32(0)


@always_inline
def kf_smooth_one[W: Int](
    b: Int, nt: Int, n: Int, nb: Int, f: SP, f_per: Int, q: SP, q_per: Int, mean: SP, cov: SP, pmean: SP,
    pcov: SP, ws: SP,
) -> Int32:
    """The square-root RTS pass of filter b IN PLACE over its filtered outputs (module docstring), from step T - 2
    down to 0: `cov` holds the filtered factors S_f and `pcov` the predicted factors S_p (`kf_filter_one` with
    keep_pred); on return `cov` holds the smoothed covariances S_s S_s'. Returns the status word."""
    var fb = per(f, f_per, b, n * n)
    var qb = per(q, q_per, b, n * n)
    var at = wmat(ws, nb, W_SQA)  # A' (3 n x n): slots 2 .. 4
    var jt = wmat(ws, nb, W_A)
    var refl = wmat(ws, nb, W_LP)  # 3 n <= nb^2 words
    var fs = wmat(ws, nb, W_D)
    var ija = wmat(ws, nb, W_E)
    var sq = wmat(ws, nb, W_G)
    var tmp = wmat(ws, nb, W_T)
    var dx = wvec(ws, nb, V_DX)
    var xb = mean.unsafe_offset(b * nt * n)
    var cb = cov.unsafe_offset(b * nt * n * n)
    var pxb = pmean.unsafe_offset(b * nt * n)
    var pcb = pcov.unsafe_offset(b * nt * n * n)
    copy_words(sq, qb, n * n)
    if chol_psd[W](sq, n) != 0:
        return ss_status(SS_ST_COV_NEGATIVE, 0)
    var t = nt - 2
    while t >= 0:  # the backward recursion over time (serial by nature)
        var xf = xb.unsafe_offset(t * n)
        var sf = cb.unsafe_offset(t * n * n)  # S_f,t; replaced by S_s,t below
        var xs1 = xb.unsafe_offset((t + 1) * n)
        var ss1 = cb.unsafe_offset((t + 1) * n * n)  # S_s,t+1
        var xp1 = pxb.unsafe_offset((t + 1) * n)
        var sp1 = pcb.unsafe_offset((t + 1) * n * n)  # S_p,t+1
        for k in range(n):
            if not (sp1[unsafe_offset=k * n + k] > Float32(0.0)):
                return ss_status(SS_ST_PRED_NOT_PD, t + 1)
        # J' = P_p^{-1} F P_f: F P_f = (F S_f) S_f', then the two triangular solves with S_p,t+1. J[i, k] = jt[k n + i]
        mat_mul[W](fb, sf, fs, n, n, n)
        for k in range(n):
            for i in range(n):
                jt[unsafe_offset=k * n + i] = tdot[W](fs.unsafe_offset(k * n), 1, sf.unsafe_offset(i * n), 1, n)
        chol_solve_cols[W](sp1, n, jt, n)
        for i in range(n):
            dx[unsafe_offset=i] = ssub(xs1[unsafe_offset=i], xp1[unsafe_offset=i])
        # I - J F
        for i in range(n):
            for l in range(n):
                var jf = tdot[W](jt.unsafe_offset(i), n, fb.unsafe_offset(l), n, n)
                ija[unsafe_offset=i * n + l] = ssub(Float32(1.0), jf) if i == l else ssub(Float32(0.0), jf)
        # A' (3 n x n): row r is column r of (I - J F) S_f, row n + r of J S_Q, row 2 n + r of J S_s,t+1
        for r in range(n):
            for i in range(n):
                at[unsafe_offset=r * n + i] = tdot[W](ija.unsafe_offset(i * n), 1, sf.unsafe_offset(r), n, n)
                at[unsafe_offset=(n + r) * n + i] = tdot[W](jt.unsafe_offset(i), n, sq.unsafe_offset(r), n, n)
                at[unsafe_offset=(2 * n + r) * n + i] = tdot[W](jt.unsafe_offset(i), n, ss1.unsafe_offset(r), n, n)
        tria[4 * W](at, 3 * n, n, refl)
        for i in range(n):
            xf[unsafe_offset=i] = sadd(xf[unsafe_offset=i], tdot[W](jt.unsafe_offset(i), n, dx, 1, n))
        # S_s,t+1 is read for the last time: its covariance replaces it; S_s,t replaces S_f,t
        lower_times_upper[W](ss1, n, tmp)
        copy_words(ss1, tmp, n * n)
        copy_words(sf, at, n * n)
        t -= 1
    if nt > 0:
        lower_times_upper[W](cb, n, tmp)
        copy_words(cb, tmp, n * n)
    return Int32(0)


@always_inline
def kf_info_one[W: Int](
    b: Int, nt: Int, n: Int, m: Int, nb: Int,
    x: SP, f: SP, f_per: Int, h: SP, h_per: Int, q: SP, q_per: Int, r: SP, r_per: Int,
    bo: SP, bo_per: Int, dof: SP, dof_per: Int, x0: SP, x0_per: Int, p0: SP, p0_per: Int,
    info0: Int, iv0: SP, iv0_per: Int, im0: SP, im0_per: Int, ivec: SP, imat: SP, ws: SP,
) -> Int32:
    """The information filter of filter b (module docstring): the filtered information vectors to `ivec` (B, T, n)
    and matrices to `imat` (B, T, n, n). Returns the status word."""
    var fb = per(f, f_per, b, n * n)
    var hb = per(h, h_per, b, m * n)
    var qb = per(q, q_per, b, n * n)
    var rb = per(r, r_per, b, m * m)
    var bob = per(bo, bo_per, b, n)
    var dofb = per(dof, dof_per, b, m)
    var finv = wmat(ws, nb, W_FP)
    var rinv = wmat(ws, nb, W_HP)
    var htr = wmat(ws, nb, W_S)
    var htrh = wmat(ws, nb, W_LP)
    var t1 = wmat(ws, nb, W_A)
    var mm = wmat(ws, nb, W_D)
    var a2 = wmat(ws, nb, W_E)
    var g = wmat(ws, nb, W_G)
    var aug = wmat(ws, nb, W_AUG)
    var yp = wmat(ws, nb, W_PP)
    var vp = wvec(ws, nb, V_XP)
    var u = wvec(ws, nb, V_U)
    var c = wvec(ws, nb, V_C)
    if gj_inverse[W](fb, n, aug, finv) != 0:
        return ss_status(SS_ST_F_SINGULAR, 0)
    if gj_inverse[W](rb, m, aug, rinv) != 0:
        return ss_status(SS_ST_R_SINGULAR, 0)
    mirror_lower(rinv, m)
    for i in range(n):
        for k in range(m):
            htr[unsafe_offset=i * m + k] = tdot[W](hb.unsafe_offset(i), n, rinv.unsafe_offset(k), m, m)
    for i in range(n):
        for j in range(i + 1):
            htrh[unsafe_offset=i * n + j] = tdot[W](htr.unsafe_offset(i * m), 1, hb.unsafe_offset(j), n, m)
    mirror_lower(htrh, n)
    var vb = ivec.unsafe_offset(b * nt * n)
    var mb = imat.unsafe_offset(b * nt * n * n)
    for t in range(nt):  # the recursion over time (serial by nature)
        var yf = vb.unsafe_offset(t * n)
        var yy = mb.unsafe_offset(t * n * n)
        if t == 0:
            if info0 != 0:
                copy_words(yp, per(im0, im0_per, b, n * n), n * n)
                copy_words(vp, per(iv0, iv0_per, b, n), n)
            else:
                if gj_inverse[W](per(p0, p0_per, b, n * n), n, aug, yp) != 0:
                    return ss_status(SS_ST_P0_SINGULAR, 0)
                mirror_lower(yp, n)
                var x0b = per(x0, x0_per, b, n)
                for i in range(n):
                    vp[unsafe_offset=i] = tdot[W](yp.unsafe_offset(i * n), 1, x0b, 1, n)
        else:
            var yfp = vb.unsafe_offset((t - 1) * n)
            var yyp = mb.unsafe_offset((t - 1) * n * n)
            mat_mul[W](yyp, finv, t1, n, n, n)
            for i in range(n):
                for j in range(i + 1):
                    mm[unsafe_offset=i * n + j] = tdot[W](finv.unsafe_offset(i), n, t1.unsafe_offset(j), n, n)
            mirror_lower(mm, n)
            for i in range(n):
                for j in range(n):
                    var one = Float32(1.0) if i == j else Float32(0.0)
                    a2[unsafe_offset=i * n + j] = sadd(one, tdot[W](mm.unsafe_offset(i * n), 1, qb.unsafe_offset(j), n, n))
            if gj_inverse[W](a2, n, aug, g) != 0:
                return ss_status(SS_ST_G_SINGULAR, t)
            for i in range(n):
                for j in range(i + 1):
                    yp[unsafe_offset=i * n + j] = tdot[W](g.unsafe_offset(i * n), 1, mm.unsafe_offset(j), n, n)
            mirror_lower(yp, n)
            for i in range(n):
                u[unsafe_offset=i] = tdot[W](finv.unsafe_offset(i), n, yfp, 1, n)
            for i in range(n):
                vp[unsafe_offset=i] = sadd(tdot[W](g.unsafe_offset(i * n), 1, u, 1, n), tdot[W](yp.unsafe_offset(i * n), 1, bob, 1, n))
        var z = x.unsafe_offset((b * nt + t) * m)
        if obs_missing(z, m):
            copy_words(yf, vp, n)
            copy_words(yy, yp, n * n)
            continue
        for k in range(m):
            c[unsafe_offset=k] = ssub(sload(z, k), sload(dofb, k))
        for i in range(n * n):
            yy[unsafe_offset=i] = sadd(yp[unsafe_offset=i], htrh[unsafe_offset=i])
        for i in range(n):
            yf[unsafe_offset=i] = sadd(vp[unsafe_offset=i], tdot[W](htr.unsafe_offset(i * m), 1, c, 1, m))
    return Int32(0)


@always_inline
def kf_ll_one(b: Int, nt: Int, llt: SP, out_ll: SP):
    """out_ll[b] = the tree sum of filter b's nt terms (statespace/arith.mojo `tree_sum`, in place over them)."""
    out_ll[unsafe_offset=b] = tree_sum(llt.unsafe_offset(b * nt), nt)
