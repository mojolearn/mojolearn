# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STRUCTURAL MODEL'S FILTER AND SMOOTHER, one body for every component (statespace/uc_spec.mojo says what a model's
words hold), called by statespace/structural.mojo on the device (one thread a series) and on the host. No launch, no
allocation; the words are a workspace the caller sized (statespace/request.mojo `ss_ws_words`).

THE FILTER (`uc_filter`) is the exact diffuse one (Koopman 1997; Durbin and Koopman 2012, chapter 5) for one observation a
step. The state's covariance is k P_inf + P_star for k without bound: P_inf starts at 1 on the diffuse states, P_star at
the autoregression's stationary covariance. With F_inf = h' P_inf h and F_star = h' P_star h + s2_irregular:
  F_inf > 0:  g = P_inf h / F_inf, else g = P_star h / F_star;  a <- a + g v;
  P <- (I - g h') P (I - g h')' + s2 g g', for P_inf without its last term. The products are kept (no difference of two
  large covariances), so a variance far below the others keeps its digits, and an irregular variance of 0 is an ordinary one.
PINNED DECISIONS: F_inf is read as 0 when it is at most 1e-5 of h' h or of the sum of h_i^2 P_inf_ii (float32's rounding of
a covariance that is 0); the diffuse phase ends when as many steps as UCS_RANK had F_inf > 0, and P_inf is 0 from there.

THE LOG-LIKELIHOOD, as statsmodels': by default the steps before UCS_ND add nothing (its loglikelihood_burn), a later step
with F_inf > 0 nothing either (its approximate prior's variance without bound), every other observed step
-1/2 (log 2 pi + log F_star + v^2 / F_star). With use_exact_diffuse every observed step counts, one with F_inf > 0 as
-1/2 (log 2 pi + log F_inf).

THE REGRESSORS' COEFFICIENTS as parameters (mle_regression) are solved, not searched: at given variances the maximum of the
likelihood is the generalized least squares of the innovations of y on the innovations of the regressors, which one pass
of the same filter gives (`uc_run`), so a fit's search holds the variances alone and the coefficients are the maximum's.

THE SMOOTHER (`uc_smooth`) is the exact one's backward pass (Durbin and Koopman 2012, section 5.3): r and N in powers of
1 / k, r0, r1, N0, N1, N2, the last three terms only over the diffuse steps. Past them the covariances and the means come from
the next step's instead, in sums of positive terms, which keep the digits P - P N P loses in a long series.

ROUNDING IN A LONG SERIES (float32): an error E in P passes a step as (I - g h') E (I - g h')', whatever form computes it, so
the filter damps it as it damps its start; the two rank-one updates add a part in 2^24 of P's own entries a step, what the
products of the matrix I - g h' added before. A deterministic state's variance s2 / t keeps its relative digits.
"""
from statespace.arith import SP, SS_LOG_2PI, sadd, ssub, smul, sdiv, ssqrt, slog, sexp, ssin, scos, sload, is_missing, tdot
from statespace.mat import mirror_lower, copy_words, gj_inverse
from statespace.kalman import wmat, x_put
from statespace.request import (
    UCS_N, UCS_KV, UCS_K, UCS_KX, UCS_IRR, UCS_CYC, UCS_DAMP, UCS_AR, UCS_P, UCS_XS, UCS_LO, UCS_HI, UCS_EXACT, UCS_ND,
    UCS_RANK, UCS_LOGS, UCS_HEAD, SS_X_INNOV, SS_X_SCOV, SS_X_GAIN, SS_X_PRED,
)

# the workspace: matrix slots of W x W words
comptime U_T = 0  # the transition
comptime U_PS = 1  # P_star
comptime U_PI = 2  # P_inf (the slot after U_PS: the two are updated by one loop)
comptime U_F1 = 3  # scratch
comptime U_F2 = 4
comptime U_N0 = 5  # N0, N1, N2 (three slots in a row)
comptime U_P0 = 8  # P_star at the start
comptime U_XA = 9  # the states' mean, then one row a regressor: two slots
comptime U_S = 11  # the regressors' normal equations
comptime U_VEC = 12  # the vectors below: four slots, 16 vectors of W words
comptime U_OPT = 16  # the optimizer's words: the rest of the workspace

comptime UV_H = 0  # the observation row of the step
comptime UV_Q = 1  # the states' variances
comptime UV_M = 2  # P_star h
comptime UV_MI = 3  # P_inf h
comptime UV_G = 4  # the gain
comptime UV_K1 = 5
comptime UV_T1 = 6
comptime UV_T2 = 7
comptime UV_T3 = 8
comptime UV_R0 = 9
comptime UV_R1 = 10
comptime UV_VX = 11  # the regressors' innovations
comptime UV_SV = 12  # the normal equations' right side
comptime UV_DX = 13  # the regressors' own sums, the solve's scale
comptime UV_B = 14  # the regressors' coefficients in force, in the columns' units
comptime UV_U = 15

comptime UC_THETA_MAX = Float32(30.0)
#: below this share an F_inf is the rounding of 0 (module note)
comptime UC_DIFFUSE_TOL = Float32(1.0e-5)
#: below this share of its own sum a regressor's pivot is the rounding of 0: the states already explain it
comptime UC_REGRESSOR_TOL = Float32(1.0e-11)
#: below this share of its own diagonal word a pivot of a predicted covariance is the rounding of 0 (`_psd_solve`)
comptime UC_PIVOT_TOL = Float32(4.0e-6)


@always_inline
def uw(spec: SP, word: Int) -> Int:
    """Word `word` (UCS_*) of the model, a whole number."""
    return Int(spec[unsafe_offset=word])


@always_inline
def uvec(ws: SP, w: Int, which: Int) -> SP:
    """Vector `which` (UV_*) of the workspace."""
    return wmat(ws, w, U_VEC).unsafe_offset(which * w)


@always_inline
def uc_clamp(x: Float32) -> Float32:
    if x > UC_THETA_MAX:
        return UC_THETA_MAX
    if x < -UC_THETA_MAX:
        return -UC_THETA_MAX
    return x


@always_inline
def _logistic(x: Float32) -> Float32:
    return sdiv(Float32(1.0), sadd(Float32(1.0), sexp(-x)))


@always_inline
def uc_constrain(spec: SP, theta: SP, scale: Float32, par: SP, tmp: SP):
    """The k searched parameters `par` of the optimizer's `theta`: a variance scale x exp(theta), the cycle's frequency
    between its bounds and its damping between 0 and 1 by the logistic function, the autoregression from its partial
    autocorrelations theta / sqrt(1 + theta^2) (Monahan 1984: every theta is a stationary one). tmp holds `ar` words."""
    var at = uw(spec, UCS_KV)
    for j in range(at):  # small-loop(the variances)
        par[unsafe_offset=j] = smul(scale, sexp(theta[unsafe_offset=j]))
    if uw(spec, UCS_CYC) >= 0:
        var lo = spec[unsafe_offset=UCS_LO]
        par[unsafe_offset=at] = sadd(lo, smul(ssub(spec[unsafe_offset=UCS_HI], lo), _logistic(theta[unsafe_offset=at])))
        at += 1
        if uw(spec, UCS_DAMP) != 0:
            par[unsafe_offset=at] = _logistic(theta[unsafe_offset=at])
            at += 1
    for k in range(uw(spec, UCS_P)):  # small-loop(the orders of the autoregression)
        var x = theta[unsafe_offset=at + k]
        var rho = sdiv(x, ssqrt(sadd(Float32(1.0), smul(x, x))))
        for j in range(k):
            tmp[unsafe_offset=j] = ssub(par[unsafe_offset=at + j], smul(rho, par[unsafe_offset=at + k - 1 - j]))
        for j in range(k):
            par[unsafe_offset=at + j] = tmp[unsafe_offset=j]
        par[unsafe_offset=at + k] = rho


@always_inline
def _partials(p: Int, coef: SP, lv: SP) -> Bool:
    """The predictors of every order 1 .. p of the autoregression `coef` (Levinson's recursion backwards), order k's k
    coefficients in row k - 1 of lv (p words a row), its last one the partial autocorrelation. False: not stationary."""
    for j in range(p):
        lv[unsafe_offset=(p - 1) * p + j] = sload(coef, j)
    for back in range(p):
        var k = p - 1 - back
        var rho = lv[unsafe_offset=k * p + k]
        var left = ssub(Float32(1.0), smul(rho, rho))
        if not (left > Float32(0.0)):
            return False
        for j in range(k):
            lv[unsafe_offset=(k - 1) * p + j] = sdiv(
                sadd(lv[unsafe_offset=k * p + j], smul(rho, lv[unsafe_offset=k * p + k - 1 - j])), left)
    return True


@always_inline
def uc_unconstrain(spec: SP, start: SP, scale: Float32, theta: SP, lv: SP):
    """`uc_constrain` backwards: the optimizer's point of the caller's start parameters (checked by the host: variances
    positive, the others inside their bounds). lv holds ar x ar words."""
    var at = uw(spec, UCS_KV)
    for j in range(at):  # small-loop(the variances)
        theta[unsafe_offset=j] = uc_clamp(slog(sdiv(sload(start, j), scale)))
    if uw(spec, UCS_CYC) >= 0:
        var lo = spec[unsafe_offset=UCS_LO]
        var u = sdiv(ssub(sload(start, at), lo), ssub(spec[unsafe_offset=UCS_HI], lo))
        theta[unsafe_offset=at] = uc_clamp(slog(sdiv(u, ssub(Float32(1.0), u))))
        at += 1
        if uw(spec, UCS_DAMP) != 0:
            var d = sload(start, at)
            theta[unsafe_offset=at] = uc_clamp(slog(sdiv(d, ssub(Float32(1.0), d))))
            at += 1
    var p = uw(spec, UCS_P)
    if p > 0:
        _ = _partials(p, start.unsafe_offset(at), lv)
        for k in range(p):
            var rho = lv[unsafe_offset=k * p + k]
            theta[unsafe_offset=at + k] = uc_clamp(sdiv(rho, ssqrt(ssub(Float32(1.0), smul(rho, rho)))))


@always_inline
def uc_start(spec: SP, theta: SP):
    """The optimizer's start without the caller's (PINNED): every variance the scale over their count, the frequency the
    middle of its bounds (statsmodels' own start), a damping of 0.88, a first partial autocorrelation of 0.45."""
    var kv = uw(spec, UCS_KV)
    var even = slog(sdiv(Float32(1.0), Float32(max(kv, 1))))
    for j in range(uw(spec, UCS_K)):  # small-loop(the searched parameters)
        theta[unsafe_offset=j] = even if j < kv else Float32(0.0)
    var at = kv
    if uw(spec, UCS_CYC) >= 0:
        at += 1
        if uw(spec, UCS_DAMP) != 0:
            theta[unsafe_offset=at] = Float32(2.0)
            at += 1
    if uw(spec, UCS_P) > 0:
        theta[unsafe_offset=at] = Float32(0.5)


@always_inline
def uc_model(spec: SP, par: SP, ws: SP, w: Int) -> Float32:
    """The model at the parameters `par` into the workspace: the transition, the states' variances, P_star at the start.
    Returns s2_irregular, or -1 for an autoregression that is not stationary."""
    var n = uw(spec, UCS_N)
    var f = wmat(ws, w, U_T)
    var p0 = wmat(ws, w, U_P0)
    var q = uvec(ws, w, UV_Q)
    var noise = spec.unsafe_offset(UCS_HEAD + 2 * n)
    copy_words(f, spec.unsafe_offset(UCS_HEAD + 3 * n), n * n)
    for i in range(n * n):
        p0[unsafe_offset=i] = Float32(0.0)
    for i in range(n):
        var code = Int(noise[unsafe_offset=i])
        q[unsafe_offset=i] = par[unsafe_offset=code] if code >= 0 else Float32(0.0)
    var at = uw(spec, UCS_KV)
    var c = uw(spec, UCS_CYC)
    if c >= 0:
        var co = scos(par[unsafe_offset=at])
        var si = ssin(par[unsafe_offset=at])
        at += 1
        if uw(spec, UCS_DAMP) != 0:
            co = smul(par[unsafe_offset=at], co)
            si = smul(par[unsafe_offset=at], si)
            at += 1
        f[unsafe_offset=c * n + c] = co
        f[unsafe_offset=c * n + c + 1] = si
        f[unsafe_offset=(c + 1) * n + c] = -si
        f[unsafe_offset=(c + 1) * n + c + 1] = co
    var p = uw(spec, UCS_P)
    if p > 0:
        var a = uw(spec, UCS_AR)
        var lv = wmat(ws, w, U_F1)
        for j in range(p):
            f[unsafe_offset=a * n + a + j] = par[unsafe_offset=at + j]
        if not _partials(p, par.unsafe_offset(at), lv):
            return Float32(-1.0)
        # the autocovariances: g_0 = s2 / prod (1 - rho_k^2), then g_k the order-k predictor of the ones before
        var gam = uvec(ws, w, UV_T1)
        var v = q[unsafe_offset=a]
        for k in range(p):
            var rho = lv[unsafe_offset=k * p + k]
            v = sdiv(v, ssub(Float32(1.0), smul(rho, rho)))
        gam[unsafe_offset=0] = v
        for k in range(1, p):
            var s = Float32(0.0)
            for j in range(k):
                s = sadd(s, smul(lv[unsafe_offset=(k - 1) * p + j], gam[unsafe_offset=k - 1 - j]))
            gam[unsafe_offset=k] = s
        for i in range(p):
            for j in range(p):
                p0[unsafe_offset=(a + i) * n + a + j] = gam[unsafe_offset=i - j if i >= j else j - i]
    return par[unsafe_offset=0] if uw(spec, UCS_IRR) != 0 else Float32(0.0)


@always_inline
def uc_row(xs: Int, kx: Int, xr: SP, t: Int, h: SP):
    """The regressor states' part of step t's observation row (the rest is the model's, `uc_filter`); xs, kx: the model's
    UCS_XS and UCS_KX, which a caller's loop over the steps reads once."""
    if xs >= 0:
        for j in range(kx):
            h[unsafe_offset=xs + j] = sload(xr, t * kx + j)


@always_inline
def uc_explained(kb: Int, xr: SP, t: Int, beta: SP) -> Float32:
    """The regressors' part of the observation at step t, sum_j x_tj beta_j in order (0 without coefficients)."""
    var s = Float32(0.0)
    for j in range(kb):
        s = sadd(s, smul(sload(xr, t * kb + j), beta[unsafe_offset=j]))
    return s


@always_inline
def uc_shift(spec: SP, beta: SP) -> Float32:
    """What the columns' centres move from the level's words to the coefficients': sum_j centre_j beta_j / scale_j, beta in
    the columns' units (0 when the coefficients are states, or the model has no level)."""
    var kx = uw(spec, UCS_KX)
    var s = Float32(0.0)
    if uw(spec, UCS_XS) < 0:
        var n = uw(spec, UCS_N)
        var centre = spec.unsafe_offset(UCS_HEAD + 3 * n + n * n)
        for j in range(kx):
            s = sadd(s, smul(centre[unsafe_offset=j], sdiv(beta[unsafe_offset=j], centre[unsafe_offset=kx + j])))
    return s


@always_inline
def uc_units(spec: SP, shift: Float32, a: SP):
    """A state vector in the caller's units, in place: the level less the shift, the regressors' states over their scales
    and their centres' part out of the level."""
    if shift != Float32(0.0):
        a[unsafe_offset=0] = ssub(a[unsafe_offset=0], shift)
    var xs = uw(spec, UCS_XS)
    if xs >= 0:
        var n = uw(spec, UCS_N)
        var kx = uw(spec, UCS_KX)
        var centre = spec.unsafe_offset(UCS_HEAD + 3 * n + n * n)
        for j in range(kx):
            a[unsafe_offset=xs + j] = sdiv(a[unsafe_offset=xs + j], centre[unsafe_offset=kx + j])
            if centre[unsafe_offset=j] != Float32(0.0):
                a[unsafe_offset=0] = ssub(a[unsafe_offset=0], smul(centre[unsafe_offset=j], a[unsafe_offset=xs + j]))


@always_inline
def uc_units_cov(spec: SP, v: SP):
    """A state covariance in the caller's units, in place: `uc_units`' linear part on its rows, then on its columns."""
    if uw(spec, UCS_XS) < 0:
        return
    var n = uw(spec, UCS_N)
    for i in range(n):
        uc_units(spec, Float32(0.0), v.unsafe_offset(i * n))
    for i in range(n):  # the transpose: the rows' pass above is the columns' of the symmetric matrix
        for j in range(i):
            var keep = v[unsafe_offset=i * n + j]
            v[unsafe_offset=i * n + j] = v[unsafe_offset=j * n + i]
            v[unsafe_offset=j * n + i] = keep
    for i in range(n):
        uc_units(spec, Float32(0.0), v.unsafe_offset(i * n))
    mirror_lower(v, n)


@always_inline
def _sees(n: Int, h: SP, pinf: SP, fi: Float32) -> Bool:
    """Whether a step's F_inf is one (module note, PINNED)."""
    var hh = Float32(0.0)
    var reach = Float32(0.0)
    for i in range(n):
        var h2 = smul(h[unsafe_offset=i], h[unsafe_offset=i])
        hh = sadd(hh, h2)
        reach = sadd(reach, smul(h2, pinf[unsafe_offset=i * n + i]))
    return fi > smul(UC_DIFFUSE_TOL, hh) and fi > smul(UC_DIFFUSE_TOL, reach)


@always_inline
def _advance[W: Int](f: SP, n: Int, a: SP, tmp: SP):
    """a <- T a."""
    for i in range(n):
        tmp[unsafe_offset=i] = tdot[W](f.unsafe_offset(i * n), 1, a, 1, n)
    for i in range(n):
        a[unsafe_offset=i] = tmp[unsafe_offset=i]


@always_inline
def _observed[W: Int](n: Int, p: SP, h: SP, g: SP, r: Float32, t1: SP, t2: SP):
    """P <- (I - g h') P (I - g h')' + r g g', in place, by two rank-one updates: a row less g_i h'P, then less (P h)_i g'.
    It is the Joseph form (a gain off by its rounding moves P by the square of that) at n^2 in place of n^3 products; the
    second update takes the first one's rounding along h away with P's own size along it."""
    for i in range(n):
        t1[unsafe_offset=i] = tdot[W](p.unsafe_offset(i * n), 1, h, 1, n)
    for i in range(n):
        for j in range(n):
            p[unsafe_offset=i * n + j] = ssub(p[unsafe_offset=i * n + j], smul(g[unsafe_offset=i], t1[unsafe_offset=j]))
    for i in range(n):
        t2[unsafe_offset=i] = tdot[W](p.unsafe_offset(i * n), 1, h, 1, n)
    for i in range(n):
        for j in range(i + 1):
            p[unsafe_offset=i * n + j] = sadd(ssub(p[unsafe_offset=i * n + j], smul(t2[unsafe_offset=i], g[unsafe_offset=j])),
                                              smul(r, smul(g[unsafe_offset=i], g[unsafe_offset=j])))
    mirror_lower(p, n)


@always_inline
def _psd_solve[W: Int](n: Int, g: SP, b: SP):
    """b (n x n) <- G^+ b for the symmetric positive semidefinite n x n matrix at g, which its Cholesky factor replaces.
    PINNED: a pivot at most UC_PIVOT_TOL of its own diagonal word is the rounding of 0 (a state the others give): its row of
    the answer is 0."""
    for k in range(n):
        var row = g.unsafe_offset(k * n)
        var d = ssub(row[unsafe_offset=k], tdot[W](row, 1, row, 1, k))
        var root = ssqrt(d) if d > smul(UC_PIVOT_TOL, row[unsafe_offset=k]) else Float32(0.0)
        row[unsafe_offset=k] = root
        for i in range(k + 1, n):
            var e = ssub(g[unsafe_offset=i * n + k], tdot[W](g.unsafe_offset(i * n), 1, row, 1, k))
            g[unsafe_offset=i * n + k] = sdiv(e, root) if root > Float32(0.0) else Float32(0.0)
    for c in range(n):  # one column at a time: the forward solve, then the backward one
        for way in range(2):
            for step in range(n):
                var k = step if way == 0 else n - 1 - step
                var root = g[unsafe_offset=k * n + k]
                var s = Float32(0.0)
                if way == 0:
                    s = tdot[W](g.unsafe_offset(k * n), 1, b.unsafe_offset(c), n, k)
                elif step > 0:
                    s = tdot[W](g.unsafe_offset((k + 1) * n + k), n, b.unsafe_offset((k + 1) * n + c), n, step)
                var e = ssub(b[unsafe_offset=k * n + c], s)
                b[unsafe_offset=k * n + c] = sdiv(e, root) if root > Float32(0.0) else Float32(0.0)


@always_inline
def uc_filter[W: Int, KEEP: Bool](
    spec: SP, nt: Int, y: SP, xr: SP, r: Float32, collect: Bool, lt: SP, ws: SP, pm: SP, pc: SP, pi: SP, fm: SP,
) -> Int:
    """The filter (module note) of the series y at the model in ws, each step's log-likelihood term to lt. With `collect` the
    regressors' coefficients are read as 0 and each regressor runs beside the series, its innovations summed into the normal
    equations (U_S, UV_SV, UV_DX); without it their part is taken off the observations. KEEP also writes each step's
    predicted mean (pm, n), P_star (pc, n x n), P_inf (pi, n x n) and filtered mean (fm, n). The last filtered mean, P_star
    and P_inf stay in ws. Returns 0, or 1 when a step has no positive variance or no step adds to the likelihood."""
    var n = uw(spec, UCS_N)
    var nd = uw(spec, UCS_ND)
    var rank = uw(spec, UCS_RANK)
    var exact = uw(spec, UCS_EXACT) != 0
    var kx = uw(spec, UCS_KX)
    var xs = uw(spec, UCS_XS)
    var kb = kx if xs < 0 else 0
    var f = wmat(ws, W, U_T)
    var tmp = wmat(ws, W, U_F1)
    var a = wmat(ws, W, U_XA)
    var s = wmat(ws, W, U_S)
    var h = uvec(ws, W, UV_H)
    var q = uvec(ws, W, UV_Q)
    var m = uvec(ws, W, UV_M)
    var mi = uvec(ws, W, UV_MI)
    var g = uvec(ws, W, UV_G)
    var t1 = uvec(ws, W, UV_T1)
    var t2 = uvec(ws, W, UV_T2)
    var vx = uvec(ws, W, UV_VX)
    var sv = uvec(ws, W, UV_SV)
    var dx = uvec(ws, W, UV_DX)
    var beta = uvec(ws, W, UV_B)
    var runs = kb + 1 if collect else 1  # the means carried: the series', then one a regressor
    copy_words(h, spec.unsafe_offset(UCS_HEAD), n)
    copy_words(wmat(ws, W, U_PS), wmat(ws, W, U_P0), n * n)
    for i in range(runs * n):
        a[unsafe_offset=i] = Float32(0.0)
    if not collect:
        a[unsafe_offset=0] = uc_shift(spec, beta)  # the level's prior mean is 0 in the caller's units
    else:
        for i in range(kb * kb):
            s[unsafe_offset=i] = Float32(0.0)
        for j in range(kb):
            sv[unsafe_offset=j] = Float32(0.0)
            dx[unsafe_offset=j] = Float32(0.0)
    var pinf = wmat(ws, W, U_PI)
    for i in range(n):
        for j in range(n):
            pinf[unsafe_offset=i * n + j] = spec[unsafe_offset=UCS_HEAD + n + i] if i == j else Float32(0.0)
    var diffuse = rank > 0
    var found = 0
    var counted = 0
    for t in range(nt):  # the recursion over time (serial by nature)
        if t > 0:
            for which in range(2 if diffuse else 1):  # P_star, then P_inf: T P T' (+ Q)
                var p = wmat(ws, W, U_PS + which)
                for i in range(n):
                    for j in range(n):
                        tmp[unsafe_offset=i * n + j] = tdot[W](p.unsafe_offset(i * n), 1, f.unsafe_offset(j * n), 1, n)
                for i in range(n):
                    for j in range(i + 1):
                        p[unsafe_offset=i * n + j] = tdot[W](f.unsafe_offset(i * n), 1, tmp.unsafe_offset(j), n, n)
                    if which == 0:
                        p[unsafe_offset=i * n + i] = sadd(p[unsafe_offset=i * n + i], q[unsafe_offset=i])
                mirror_lower(p, n)
            for c in range(runs):
                _advance[W](f, n, a.unsafe_offset(c * n), t1)
        uc_row(xs, kx, xr, t, h)
        comptime if KEEP:
            copy_words(pm.unsafe_offset(t * n), a, n)
            copy_words(pc.unsafe_offset(t * n * n), wmat(ws, W, U_PS), n * n)
            for i in range(n * n):
                pi[unsafe_offset=t * n * n + i] = pinf[unsafe_offset=i] if diffuse else Float32(0.0)
        lt[unsafe_offset=t] = Float32(0.0)
        if not is_missing(y[unsafe_offset=t]):
            var ps = wmat(ws, W, U_PS)
            for i in range(n):
                m[unsafe_offset=i] = tdot[W](ps.unsafe_offset(i * n), 1, h, 1, n)
            var fs = sadd(tdot[W](h, 1, m, 1, n), r)
            var fi = Float32(0.0)
            var taken = False
            if diffuse:
                for i in range(n):
                    mi[unsafe_offset=i] = tdot[W](pinf.unsafe_offset(i * n), 1, h, 1, n)
                fi = tdot[W](h, 1, mi, 1, n)
                taken = _sees(n, h, pinf, fi)
            if not taken and not (fs > Float32(0.0)):
                return 1
            for i in range(n):
                g[unsafe_offset=i] = sdiv(mi[unsafe_offset=i], fi) if taken else sdiv(m[unsafe_offset=i], fs)
            var v = ssub(sload(y, t), tdot[W](h, 1, a, 1, n))
            if not collect:
                v = ssub(v, uc_explained(kb, xr, t, beta))
            for which in range(2 if taken else 1):  # P_star with the noise's term, P_inf without
                _observed[W](n, wmat(ws, W, U_PS + which), h, g, r if which == 0 else Float32(0.0), t1, t2)
            var counts = not taken and (exact or t >= nd)
            if taken:
                found += 1
                if found >= rank:
                    diffuse = False
                if exact:
                    lt[unsafe_offset=t] = smul(Float32(-0.5), sadd(SS_LOG_2PI, slog(fi)))
                    if found == 1:
                        lt[unsafe_offset=t] = ssub(lt[unsafe_offset=t], spec[unsafe_offset=UCS_LOGS])
            elif counts:
                lt[unsafe_offset=t] = smul(Float32(-0.5), sadd(sadd(SS_LOG_2PI, slog(fs)), sdiv(smul(v, v), fs)))
                counted += 1
            for c in range(1, runs):  # the regressors beside the series: their innovations and sums
                var j = c - 1
                var x = sload(xr, t * kb + j)
                vx[unsafe_offset=j] = ssub(x, tdot[W](h, 1, a.unsafe_offset(c * n), 1, n))
                if counts:
                    for l in range(j + 1):
                        s[unsafe_offset=j * kb + l] = sadd(s[unsafe_offset=j * kb + l], sdiv(smul(vx[unsafe_offset=j], vx[unsafe_offset=l]), fs))
                    sv[unsafe_offset=j] = sadd(sv[unsafe_offset=j], sdiv(smul(vx[unsafe_offset=j], v), fs))
                    dx[unsafe_offset=j] = sadd(dx[unsafe_offset=j], sdiv(smul(x, x), fs))
            for c in range(runs):
                var by = v if c == 0 else vx[unsafe_offset=c - 1]
                for i in range(n):
                    a[unsafe_offset=c * n + i] = sadd(a[unsafe_offset=c * n + i], smul(g[unsafe_offset=i], by))
        comptime if KEEP:
            copy_words(fm.unsafe_offset(t * n), a, n)
    return 0 if counted > 0 else 1


@always_inline
def _uc_regress(kb: Int, s: SP, sv: SP, dx: SP, beta: SP):
    """beta of the normal equations s beta = sv by Cholesky, in place. PINNED: a pivot at most UC_REGRESSOR_TOL of the
    regressor's own sum is one the states or the regressors before it explain: its coefficient is 0."""
    for k in range(kb):
        var d = s[unsafe_offset=k * kb + k]
        for j in range(k):
            d = ssub(d, smul(s[unsafe_offset=k * kb + j], s[unsafe_offset=k * kb + j]))
        var root = ssqrt(d) if d > smul(UC_REGRESSOR_TOL, dx[unsafe_offset=k]) else Float32(0.0)
        s[unsafe_offset=k * kb + k] = root
        for i in range(k + 1, kb):
            var e = s[unsafe_offset=i * kb + k]
            for j in range(k):
                e = ssub(e, smul(s[unsafe_offset=i * kb + j], s[unsafe_offset=k * kb + j]))
            s[unsafe_offset=i * kb + k] = sdiv(e, root) if root > Float32(0.0) else Float32(0.0)
    for k in range(kb):
        var e = sv[unsafe_offset=k]
        for j in range(k):
            e = ssub(e, smul(s[unsafe_offset=k * kb + j], beta[unsafe_offset=j]))
        var root = s[unsafe_offset=k * kb + k]
        beta[unsafe_offset=k] = sdiv(e, root) if root > Float32(0.0) else Float32(0.0)
    for back in range(kb):
        var k = kb - 1 - back
        var e = beta[unsafe_offset=k]
        for i in range(k + 1, kb):
            e = ssub(e, smul(s[unsafe_offset=i * kb + k], beta[unsafe_offset=i]))
        var root = s[unsafe_offset=k * kb + k]
        beta[unsafe_offset=k] = sdiv(e, root) if root > Float32(0.0) else Float32(0.0)


@always_inline
def uc_run[W: Int, KEEP: Bool](
    spec: SP, nt: Int, y: SP, xr: SP, par: SP, given: Bool, lt: SP, ws: SP, pm: SP, pc: SP, pi: SP, fm: SP,
) -> Int:
    """The filter at the parameters `par`: the model, the regressors' coefficients (solved, or with `given` the caller's
    after the searched parameters), the pass whose terms lt holds. Returns 0, or 1 without a likelihood."""
    var r = uc_model(spec, par, ws, W)
    if r < Float32(0.0):
        return 1
    var kb = uw(spec, UCS_KX) if uw(spec, UCS_XS) < 0 else 0
    var beta = uvec(ws, W, UV_B)
    if given:
        var n = uw(spec, UCS_N)
        var scale = spec.unsafe_offset(UCS_HEAD + 3 * n + n * n + kb)
        for j in range(kb):
            beta[unsafe_offset=j] = smul(par[unsafe_offset=uw(spec, UCS_K) + j], scale[unsafe_offset=j])
    var solve = kb > 0 and not given
    for stage in range(2 if solve else 1):
        var collect = solve and stage == 0
        if uc_filter[W, KEEP](spec, nt, y, xr, r, collect, lt, ws, pm, pc, pi, fm) != 0:
            return 1
        if collect:
            _uc_regress(kb, wmat(ws, W, U_S), uvec(ws, W, UV_SV), uvec(ws, W, UV_DX), beta)
    return 0


@always_inline
def uc_extras[W: Int](
    spec: SP, b: Int, nt: Int, y: SP, xr: SP, r: Float32, prior: Float32, ws: SP, pm: SP, pc: SP, pi: SP, xmask: Int,
    x_innov: SP, x_scov: SP, x_gain: SP, x_pmean: SP, x_pcov: SP,
):
    """The asked intermediate results (SS_X_*) of series b from the kept steps, right after `uc_run` (its last filtered state
    is in ws) and before the smoother, in statsmodels' layout and the caller's units. `prior` is the variance of its
    approximate diffuse prior: a covariance is prior x P_inf + P_star, statsmodels' at that prior up to one part in it; 0 with
    use_exact_diffuse, whose results hold P_star alone and, at a step with F_inf > 0, the gain T P_inf h / F_inf. A missing
    step: the innovation is NaN, the gain 0."""
    var n = uw(spec, UCS_N)
    var kx = uw(spec, UCS_KX)
    var xs = uw(spec, UCS_XS)
    var kb = kx if xs < 0 else 0
    var f = wmat(ws, W, U_T)
    var tmp = wmat(ws, W, U_F1)
    var p = wmat(ws, W, U_F2)
    var h = uvec(ws, W, UV_H)
    var q = uvec(ws, W, UV_Q)
    var m = uvec(ws, W, UV_M)
    var mi = uvec(ws, W, UV_MI)
    var g = uvec(ws, W, UV_G)
    var t1 = uvec(ws, W, UV_T1)
    var beta = uvec(ws, W, UV_B)
    var shift = uc_shift(spec, beta)
    if (xmask & SS_X_PRED) != 0:
        # the predicted state past the data, from the last filtered one
        var a = wmat(ws, W, U_XA)
        var ps = wmat(ws, W, U_PS)
        _advance[W](f, n, a, t1)
        for i in range(n):
            for j in range(n):
                tmp[unsafe_offset=i * n + j] = tdot[W](ps.unsafe_offset(i * n), 1, f.unsafe_offset(j * n), 1, n)
        for i in range(n):
            for j in range(i + 1):
                p[unsafe_offset=i * n + j] = tdot[W](f.unsafe_offset(i * n), 1, tmp.unsafe_offset(j), n, n)
            p[unsafe_offset=i * n + i] = sadd(p[unsafe_offset=i * n + i], q[unsafe_offset=i])
        mirror_lower(p, n)
        uc_units(spec, shift, a)
        uc_units_cov(spec, p)
        x_put(x_pmean, b, nt, a, n, nt + 1, 0)
        x_put(x_pcov, b, nt, p, n * n, nt + 1, 0)
    for t in range(nt):  # the steps (each from its own kept words)
        var a = pm.unsafe_offset(t * n)
        var ps = pc.unsafe_offset(t * n * n)
        var pinf = pi.unsafe_offset(t * n * n)
        uc_row(xs, kx, xr, t, h)
        for i in range(n):
            m[unsafe_offset=i] = tdot[W](ps.unsafe_offset(i * n), 1, h, 1, n)
            mi[unsafe_offset=i] = tdot[W](pinf.unsafe_offset(i * n), 1, h, 1, n)
        var fs = sadd(tdot[W](h, 1, m, 1, n), r)
        var fi = tdot[W](h, 1, mi, 1, n)
        var whole = sadd(smul(prior, fi), fs)
        if (xmask & SS_X_INNOV) != 0:
            x_innov[unsafe_offset=b * nt + t] = ssub(ssub(sload(y, t), tdot[W](h, 1, a, 1, n)), uc_explained(kb, xr, t, beta))
        if (xmask & SS_X_SCOV) != 0:
            x_scov[unsafe_offset=b * nt + t] = whole
        if (xmask & SS_X_GAIN) != 0:
            var seen = prior == Float32(0.0) and _sees(n, h, pinf, fi)
            for i in range(n):
                g[unsafe_offset=i] = Float32(0.0)
                if not is_missing(y[unsafe_offset=t]):
                    g[unsafe_offset=i] = sdiv(mi[unsafe_offset=i], fi) if seen else sdiv(
                        sadd(smul(prior, mi[unsafe_offset=i]), m[unsafe_offset=i]), whole)
            _advance[W](f, n, g, t1)
            uc_units(spec, Float32(0.0), g)
            x_put(x_gain, b, t, g, n, nt, 0)
        if (xmask & SS_X_PRED) != 0:
            for i in range(n):
                t1[unsafe_offset=i] = a[unsafe_offset=i]
            for i in range(n * n):
                p[unsafe_offset=i] = sadd(smul(prior, pinf[unsafe_offset=i]), ps[unsafe_offset=i])
            uc_units(spec, shift, t1)
            uc_units_cov(spec, p)
            x_put(x_pmean, b, t, t1, n, nt + 1, 0)
            x_put(x_pcov, b, t, p, n * n, nt + 1, 0)


@always_inline
def _rank_two(n: Int, big: SP, u: SP, h: SP, c: Float32):
    """N <- N + u h' + h u' + c h h' (symmetric)."""
    for i in range(n):
        for j in range(i + 1):
            var e = sadd(smul(u[unsafe_offset=i], h[unsafe_offset=j]), smul(h[unsafe_offset=i], u[unsafe_offset=j]))
            e = sadd(e, smul(c, smul(h[unsafe_offset=i], h[unsafe_offset=j])))
            big[unsafe_offset=i * n + j] = sadd(big[unsafe_offset=i * n + j], e)
    mirror_lower(big, n)


@always_inline
def _both_sides[W: Int](n: Int, a: SP, v: SP, tmp: SP, dst: SP):
    """dst <- A V A' for a symmetric V (its lower triangle computed, then mirrored); tmp holds n x n words."""
    for i in range(n):
        for j in range(n):
            tmp[unsafe_offset=i * n + j] = tdot[W](a.unsafe_offset(i * n), 1, v.unsafe_offset(j * n), 1, n)
    for i in range(n):
        for j in range(i + 1):
            dst[unsafe_offset=i * n + j] = tdot[W](tmp.unsafe_offset(i * n), 1, a.unsafe_offset(j * n), 1, n)
    mirror_lower(dst, n)


@always_inline
def _covariance_put(n: Int, dst: SP, v: SP):
    """The smoothed covariance v to dst (v itself for its own place): a variance of 0 rounded below it is 0."""
    for i in range(n):
        for j in range(i):
            dst[unsafe_offset=i * n + j] = v[unsafe_offset=i * n + j]
        var d = v[unsafe_offset=i * n + i]
        dst[unsafe_offset=i * n + i] = d if d > Float32(0.0) else Float32(0.0)
    mirror_lower(dst, n)


@always_inline
def uc_smooth[W: Int](
    spec: SP, nt: Int, y: SP, xr: SP, r: Float32, ws: SP, pm: SP, pc: SP, sm: SP, sc: SP, sdist: SP, keep_sdist: Int,
):
    """The smoothed means (sm, n a step) and covariances (sc, n x n a step) from the kept steps of `uc_run`: pm, pc and, in
    sc, each step's P_inf, which its smoothed covariance replaces. keep_sdist writes statsmodels' smoothed state disturbances
    (one row of nt a state with noise, in the states' order): Q r_t, 0 at the last step.

    With L = T (A - k1 h' / k), A = I - g h', g = P_inf h / F_inf, k1 = (P_star h - g F_star) / F_inf at a step with
    F_inf > 0, the terms of r <- h v / F + L' r and N <- h h' / F + L' N L in 1, 1 / k, 1 / k^2 are the updates below
    (Ni~ = T' Ni T); elsewhere g = P_star h / F_star and k1 = 0. Then a + P r and P - P N P without their terms in k.

    P - P N P LOSES DIGITS IN A LONG SERIES: the variance of a state without noise is s2 / nt at every step where P is s2 / t, so
    the first steps' would keep a part in nt of theirs. So the covariances (and with them the means) come from the next
    step's, as in the smoother of Rauch, Tung and Striebel, in sums of positive terms: with the step's filtered covariance
    P_f, the next predicted one P' = T P_f T' + Q and J = P_f T' P'^-1 (`_psd_solve`),
      V_t = (I - J T) P_f (I - J T)' + J (Q + V_t+1) J',   x_t = a_f + J (x_t+1 - a_t+1),
    exact for a state without noise (J T = I). Before the last step of the diffuse phase P_f is without bound and J is not
    formed: there V_t = T^-1 Var(x_t+1 - noise_t) T'^-1, whose terms are V_t+1 and the noise's own. P - P N P is left for those
    steps where T has no inverse of ordinary size, and for a series that ends diffuse.
    sm holds the filtered means on entry (`uc_run`'s fm)."""
    var n = uw(spec, UCS_N)
    var kx = uw(spec, UCS_KX)
    var xs = uw(spec, UCS_XS)
    var kb = kx if xs < 0 else 0
    var f = wmat(ws, W, U_T)
    var pinf = wmat(ws, W, U_PI)
    var tmp = wmat(ws, W, U_F1)
    var tm2 = wmat(ws, W, U_F2)
    var h = uvec(ws, W, UV_H)
    var q = uvec(ws, W, UV_Q)
    var m = uvec(ws, W, UV_M)
    var mi = uvec(ws, W, UV_MI)
    var g = uvec(ws, W, UV_G)
    var k1 = uvec(ws, W, UV_K1)
    var t1 = uvec(ws, W, UV_T1)
    var t2 = uvec(ws, W, UV_T2)
    var t3 = uvec(ws, W, UV_T3)
    var u = uvec(ws, W, UV_U)
    var beta = uvec(ws, W, UV_B)
    var r0 = uvec(ws, W, UV_R0)
    var r1 = uvec(ws, W, UV_R1)
    var ps = wmat(ws, W, U_PS)
    # after the filter its start covariance, its means and the normal equations are done with: their slots
    var back_f = wmat(ws, W, U_P0)  # T^-1
    var made = wmat(ws, W, U_XA)
    var jt = wmat(ws, W, U_XA + 1)  # J', then J (V + Q) J'
    var pf = wmat(ws, W, U_S)  # the filtered covariance, then J
    var far = False  # the next step is one of the diffuse phase
    var near = False  # it is not (both False at the last step)
    # whether the diffuse phase takes T^-1 (its scratch is the two slots at tmp). PINNED: not one with an entry above 4 (an
    # autoregression whose last coefficient, or a cycle whose damping, is near 0), which would magnify rounding
    var turned = uw(spec, UCS_RANK) > 0 and gj_inverse[W](f, n, tmp, back_f) == 0
    if turned:
        for i in range(n * n):
            if abs(back_f[unsafe_offset=i]) > Float32(4.0):
                turned = False
    for i in range(n):
        r0[unsafe_offset=i] = Float32(0.0)
        r1[unsafe_offset=i] = Float32(0.0)
    for which in range(3):
        var big = wmat(ws, W, U_N0 + which)
        for i in range(n * n):
            big[unsafe_offset=i] = Float32(0.0)
    for back in range(nt):  # the backward recursion over time (serial by nature)
        var t = nt - 1 - back
        var a = pm.unsafe_offset(t * n)
        var vt = sc.unsafe_offset(t * n * n)
        var vn = sc.unsafe_offset((t + 1) * n * n)  # the next step's smoothed covariance (read where back > 0)
        if far and turned:
            # V_t = T^-1 (V_t+1 - C - C' + Q - Q N0 Q) T'^-1, C = (I - P_inf N1 - P_star N0) Q the smoothed covariance of
            # the next state and its noise; the workspace still holds step t + 1's P_star, P_inf, N0 and N1
            for i in range(n):
                for j in range(n):
                    var c = Float32(1.0) if i == j else Float32(0.0)
                    if q[unsafe_offset=j] > Float32(0.0):
                        for part in range(2):  # P_star N0, P_inf N1
                            var left = wmat(ws, W, U_PS + part)
                            var big = wmat(ws, W, U_N0 + part)
                            c = ssub(c, tdot[W](left.unsafe_offset(i * n), 1, big.unsafe_offset(j), n, n))
                    tmp[unsafe_offset=i * n + j] = smul(c, q[unsafe_offset=j])
            for i in range(n):
                for j in range(n):
                    var e = ssub(ssub(sload(vn, i * n + j), tmp[unsafe_offset=i * n + j]), tmp[unsafe_offset=j * n + i])
                    var own = Float32(1.0) if i == j else Float32(0.0)
                    own = ssub(own, smul(q[unsafe_offset=i], wmat(ws, W, U_N0)[unsafe_offset=i * n + j]))
                    tm2[unsafe_offset=i * n + j] = sadd(e, smul(own, q[unsafe_offset=j]))
            _both_sides[W](n, back_f, tm2, tmp, made)
        # both covariances into the workspace: the products below choose between them by slot, never between a buffer's
        # pointer and the workspace's (on Apple the two are different kinds of memory)
        copy_words(ps, pc.unsafe_offset(t * n * n), n * n)
        copy_words(pinf, vt, n * n)
        var orders = 1  # 3 at a step of the diffuse phase: r1, N1 and N2 are 0 after it
        for i in range(n):
            if pinf[unsafe_offset=i * n + i] > Float32(0.0):
                orders = 3
        if keep_sdist != 0:
            var row = 0
            var noise = spec.unsafe_offset(UCS_HEAD + 2 * n)
            for i in range(n):
                if noise[unsafe_offset=i] >= Float32(0.0):
                    sdist[unsafe_offset=row * nt + t] = smul(q[unsafe_offset=i], r0[unsafe_offset=i])
                    row += 1
        if back > 0:
            for which in range(2 if orders == 3 else 1):  # r <- T' r
                var rr = uvec(ws, W, UV_R0 + which)
                for i in range(n):
                    t1[unsafe_offset=i] = tdot[W](f.unsafe_offset(i), n, rr, 1, n)
                for i in range(n):
                    rr[unsafe_offset=i] = t1[unsafe_offset=i]
            for which in range(orders):  # N <- T' N T
                var big = wmat(ws, W, U_N0 + which)
                for i in range(n):
                    for j in range(n):
                        tmp[unsafe_offset=i * n + j] = tdot[W](big.unsafe_offset(i * n), 1, f.unsafe_offset(j), n, n)
                for i in range(n):
                    for j in range(i + 1):
                        big[unsafe_offset=i * n + j] = tdot[W](f.unsafe_offset(i), n, tmp.unsafe_offset(j), n, n)
                mirror_lower(big, n)
        if not is_missing(y[unsafe_offset=t]):
            uc_row(xs, kx, xr, t, h)
            for i in range(n):
                m[unsafe_offset=i] = tdot[W](ps.unsafe_offset(i * n), 1, h, 1, n)
            var fs = sadd(tdot[W](h, 1, m, 1, n), r)
            var fi = Float32(0.0)
            var taken = False
            if orders == 3:
                for i in range(n):
                    mi[unsafe_offset=i] = tdot[W](pinf.unsafe_offset(i * n), 1, h, 1, n)
                fi = tdot[W](h, 1, mi, 1, n)
                taken = _sees(n, h, pinf, fi)
            var v = ssub(ssub(sload(y, t), tdot[W](h, 1, a, 1, n)), uc_explained(kb, xr, t, beta))
            for i in range(n):
                g[unsafe_offset=i] = sdiv(mi[unsafe_offset=i], fi) if taken else sdiv(m[unsafe_offset=i], fs)
                k1[unsafe_offset=i] = sdiv(ssub(m[unsafe_offset=i], smul(g[unsafe_offset=i], fs)), fi) if taken else Float32(0.0)
            var gr0 = tdot[W](g, 1, r0, 1, n)
            if orders == 3:
                var gr1 = sadd(tdot[W](g, 1, r1, 1, n), tdot[W](k1, 1, r0, 1, n))
                var by = ssub(sdiv(v, fi), gr1) if taken else -gr1
                for i in range(n):
                    r1[unsafe_offset=i] = sadd(r1[unsafe_offset=i], smul(h[unsafe_offset=i], by))
            var own = -gr0 if taken else ssub(sdiv(v, fs), gr0)
            for i in range(n):
                r0[unsafe_offset=i] = sadd(r0[unsafe_offset=i], smul(h[unsafe_offset=i], own))
            for down in range(orders):  # N2, N1, N0: each reads the ones below it as they were
                var which = orders - 1 - down
                var big = wmat(ws, W, U_N0 + which)
                for i in range(n):
                    t2[unsafe_offset=i] = tdot[W](big.unsafe_offset(i * n), 1, g, 1, n)
                    u[unsafe_offset=i] = -t2[unsafe_offset=i]
                var c = tdot[W](g, 1, t2, 1, n)
                if which == 0 and not taken:
                    c = sadd(c, sdiv(Float32(1.0), fs))
                if taken and which > 0:
                    var below = wmat(ws, W, U_N0 + which - 1)
                    for i in range(n):
                        t3[unsafe_offset=i] = tdot[W](below.unsafe_offset(i * n), 1, k1, 1, n)
                        u[unsafe_offset=i] = ssub(u[unsafe_offset=i], t3[unsafe_offset=i])
                    c = sadd(c, smul(Float32(2.0), tdot[W](g, 1, t3, 1, n)))
                    if which == 1:
                        c = sadd(c, sdiv(Float32(1.0), fi))
                    else:
                        var least = wmat(ws, W, U_N0)
                        for i in range(n):
                            t3[unsafe_offset=i] = tdot[W](least.unsafe_offset(i * n), 1, k1, 1, n)
                        c = sadd(c, ssub(tdot[W](k1, 1, t3, 1, n), sdiv(sdiv(fs, fi), fi)))
                _rank_two(n, big, u, h, c)
        if near or (back == 0 and orders == 1):
            # the filtered covariance of step t, and from it and the next step's the smoothed one (function note)
            copy_words(pf, ps, n * n)
            if not is_missing(y[unsafe_offset=t]):
                _observed[W](n, pf, h, g, r, t1, t2)
            copy_words(made, pf, n * n)
            for i in range(n):
                t3[unsafe_offset=i] = sload(sm, t * n + i)  # the filtered mean
            if near:
                for k in range(n):
                    for i in range(n):
                        jt[unsafe_offset=k * n + i] = tdot[W](f.unsafe_offset(k * n), 1, pf.unsafe_offset(i * n), 1, n)
                copy_words(made, pc.unsafe_offset((t + 1) * n * n), n * n)
                _psd_solve[W](n, made, jt)
                for i in range(n):
                    for j in range(n):
                        var one = Float32(1.0) if i == j else Float32(0.0)
                        tm2[unsafe_offset=i * n + j] = ssub(one, tdot[W](jt.unsafe_offset(i), n, f.unsafe_offset(j), n, n))
                _both_sides[W](n, tm2, pf, tmp, made)
                # J (V_t+1 + Q) J'
                for i in range(n):
                    for j in range(n):
                        pf[unsafe_offset=i * n + j] = jt[unsafe_offset=j * n + i]
                        tm2[unsafe_offset=i * n + j] = sload(vn, i * n + j)
                    tm2[unsafe_offset=i * n + i] = sadd(tm2[unsafe_offset=i * n + i], q[unsafe_offset=i])
                _both_sides[W](n, pf, tm2, tmp, jt)
                for i in range(n * n):
                    made[unsafe_offset=i] = sadd(made[unsafe_offset=i], jt[unsafe_offset=i])
                for i in range(n):
                    t1[unsafe_offset=i] = ssub(sload(sm, (t + 1) * n + i), sload(pm, (t + 1) * n + i))
                for i in range(n):
                    t3[unsafe_offset=i] = sadd(t3[unsafe_offset=i], tdot[W](pf.unsafe_offset(i * n), 1, t1, 1, n))
            for i in range(n):
                sm[unsafe_offset=t * n + i] = t3[unsafe_offset=i]
            _covariance_put(n, vt, made)
            far = orders == 3
            near = not far
            continue
        # the smoothed mean and covariance in the diffuse phase
        for i in range(n):
            var e = sadd(a[unsafe_offset=i], tdot[W](ps.unsafe_offset(i * n), 1, r0, 1, n))
            if orders == 3:
                e = sadd(e, tdot[W](pinf.unsafe_offset(i * n), 1, r1, 1, n))
            t1[unsafe_offset=i] = e
        for i in range(n):
            sm[unsafe_offset=t * n + i] = t1[unsafe_offset=i]
        var from_next = far and turned
        far = orders == 3
        near = not far
        if from_next:
            _covariance_put(n, vt, made)
            continue
        copy_words(vt, ps, n * n)
        for part in range(orders):  # P_star N0 P_star, then P_inf N1 P_star and its transpose, then P_inf N2 P_inf
            var right = wmat(ws, W, U_PS if part < 2 else U_PI)
            var left = wmat(ws, W, U_PS if part == 0 else U_PI)
            var big = wmat(ws, W, U_N0 + part)
            for i in range(n):
                for j in range(n):
                    tmp[unsafe_offset=i * n + j] = tdot[W](big.unsafe_offset(i * n), 1, right.unsafe_offset(j * n), 1, n)
            for i in range(n):
                for j in range(n):
                    tm2[unsafe_offset=i * n + j] = tdot[W](left.unsafe_offset(i * n), 1, tmp.unsafe_offset(j), n, n)
            for i in range(n):
                for j in range(i + 1):
                    var e = tm2[unsafe_offset=i * n + j]
                    if part == 1:
                        e = sadd(e, tm2[unsafe_offset=j * n + i])
                    vt[unsafe_offset=i * n + j] = ssub(vt[unsafe_offset=i * n + j], e)
        _covariance_put(n, vt, vt)
