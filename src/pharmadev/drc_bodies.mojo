# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Dose-response and exposure-response curves fitted by Levenberg-Marquardt, one curve per unit (lane nf-pharmadev,
2026-12-01). ONE body (`pd_drc_curve`): the device kernel (pharmadev/kernels.mojo, one thread per curve: a screen of
thousands of compounds at once) and the host column (pharmadev/pharmadev_host_run.mojo) both call it. Float32; every
product, quotient and transcendental through the IDENTICAL seams; no Float64 (Metal).

MODELS (internal parameters; a positive parameter is fitted on its logarithm and reported back-transformed, its
standard error by the delta method se(p) = p se(log p), which is the Wald error of the direct parameterization):
    LL.4     (drc)        f = c + (d - c) / (1 + exp(b (log x - log e)))               reported b, c, d, e
    LL.5     (drc)        f = c + (d - c) / (1 + exp(b (log x - log e)))^f             reported b, c, d, e, f
    emax     (DoseFinding) f = e0 + eMax x / (ed50 + x)                                 reported e0, eMax, ed50
    sigEmax  (DoseFinding) f = e0 + eMax x^h / (ed50^h + x^h)                           reported e0, eMax, ed50, h
At x = 0 the log-logistic models take their limit (d for b > 0, c for b < 0, the midpoint for b = 0); sigEmax takes
e0 for h > 0. The logistic is evaluated on the side where its exponential cannot overflow (`_pair`).

THE PINNED SCHEDULE (the same decisions on every column; MINPACK's scaled Levenberg-Marquardt):
- Start: the caller's, or the self-start below. LL.4 / LL.5: c = min y, d = max y, then b and e from the least
  squares line of log((d' - y) / (y - c')) on log x over the rows with x > 0, c' and d' the range widened by 1 % on
  each side (fewer than two such rows or a flat line: b = 1, log e = mean log x); f = 1. emax / sigEmax: e0 = the mean
  response at the smallest dose, eMax = the mean at the largest dose minus e0, log ed50 = the midpoint of the logs of
  the smallest positive and the largest dose; h = 1.
- Step: delta minimises ||[J; sqrt(lambda) D] delta - [r; 0]|| by Householder QR (column j's reflector sign
  -sign(a_jj), 0 counted positive), with J and r weighted by sqrt(w). D_j = the largest column norm of J_j seen so
  far (1 while it is 0). lambda starts at 1e-3.
- Decision: the trial is ACCEPTED iff its residual sum of squares is finite and STRICTLY below the current one;
  then lambda = max(0.1 lambda, 1e-12); else lambda = 10 lambda and the step is solved again at the same point.
- Stop: converged when an accepted step lowers the RSS by at most rel_tol of it (or to 0); stationary when lambda
  passes 1e10 (no step decreases the RSS at float32 resolution); max_iter Jacobians otherwise.
- Every sum over rows (RSS, column norms, Householder dot products) is folded in ascending row order, fused.
- Standard errors: sigma^2 = RSS / (n - p); cov = sigma^2 (J^T J)^-1 = sigma^2 R^-1 R^-T from the undamped QR at the
  solution.

The workspace of curve c (rows [r0, r1), n = r1 - r0, P parameters, m = n + P) starts at
(r0 + c P)(P + 1) + c (6 P + P^2): A (m x P column-major), the right-hand side (m), then theta, the trial, D, delta,
the R diagonal, a spare span (P each) and R^-1 (P x P). Curves never share a word.
"""
from checks.numerics import ftz, identical_log1p
from pkpd.bodies import FPtr, IPtr, pk_a, pk_s, pk_m, pk_q, pk_fma, pk_exp, pk_log, pk_sqrt, pk_finite, pk_abs
from pharmadev.codes import (
    PD_DRC_LL4, PD_DRC_LL5, PD_DRC_EMAX, PD_DRC_SIGEMAX, PD_DRC_STATS, PD_DRC_INTS, PD_FIT_CONVERGED,
    PD_FIT_STATIONARY, PD_FIT_MAX_ITER, PD_FIT_TOO_FEW, PD_FIT_FAILED, PD_OK, PD_ERR_DOSE, PD_LM_LAMBDA0, PD_LM_DOWN,
    PD_LM_UP, PD_LM_LAMBDA_MIN, PD_LM_LAMBDA_MAX,
)
from pharmadev.nca_bodies import pd_nan, pd_is_nan


@always_inline
def pd_drc_params(model: Int) -> Int:
    """The parameter count of a model."""
    if model == PD_DRC_LL4 or model == PD_DRC_SIGEMAX:
        return 4
    if model == PD_DRC_LL5:
        return 5
    return 3


@always_inline
def pd_drc_is_log(model: Int, j: Int) -> Bool:
    """Whether internal parameter j is the logarithm of the reported one (e and f of LL.4 / LL.5, ed50)."""
    if model == PD_DRC_LL4:
        return j == 3
    if model == PD_DRC_LL5:
        return j == 3 or j == 4
    return j == 2


@always_inline
def pd_drc_ws_words(rows: Int, curves: Int, p: Int) -> Int:
    """Float32 workspace words of a whole call."""
    return (rows + curves * p) * (p + 1) + curves * (6 * p + p * p)


@always_inline
def _log1p(x: Float32) -> Float32:
    return ftz(identical_log1p(ftz(x)))


@fieldwise_init
struct _Logit(Copyable, Movable):
    """g = 1 / (1 + exp(z)), omg = 1 - g, logg = log g, each formed on the side where exp cannot overflow."""
    var g: Float32
    var omg: Float32
    var logg: Float32


@always_inline
def _pair(z: Float32) -> _Logit:
    if z >= Float32(0):
        var v = pk_exp(-z)
        var den = pk_a(Float32(1.0), v)
        return _Logit(pk_q(v, den), pk_q(Float32(1.0), den), -pk_a(z, _log1p(v)))
    var v = pk_exp(z)
    var den = pk_a(Float32(1.0), v)
    return _Logit(pk_q(Float32(1.0), den), pk_q(v, den), -_log1p(v))


@always_inline
def _pair_at_zero(slope: Float32) -> _Logit:
    """The x = 0 limit (log x = -inf): z = -inf for slope > 0, +inf for slope < 0, 0 for slope 0."""
    if slope > Float32(0):
        return _Logit(Float32(1.0), Float32(0), Float32(0))
    if slope < Float32(0):
        return _Logit(Float32(0), Float32(1.0), Float32(0))  # logg unused: G = 0 and every partial 0
    return _Logit(Float32(0.5), Float32(0.5), -pk_log(Float32(2.0)))


def pd_drc_eval(model: Int, th: FPtr, tb: Int, x: Float32, grad: Bool, g: FPtr, gb: Int, stride: Int) -> Float32:
    """f(x; theta) for theta = th[tb .. tb + P); with `grad`, the P partials into g[gb + j * stride]."""
    if model == PD_DRC_LL4 or model == PD_DRC_LL5:
        var b = th[unsafe_offset=tb]
        var c = th[unsafe_offset=tb + 1]
        var d = th[unsafe_offset=tb + 2]
        var le = th[unsafe_offset=tb + 3]
        var span = pk_s(d, c)
        var dl = Float32(0)
        var lg: _Logit
        if x > Float32(0):
            dl = pk_s(pk_log(x), le)
            lg = _pair(pk_m(b, dl))
        else:
            lg = _pair_at_zero(b)
        if model == PD_DRC_LL4:
            if grad:
                var h = pk_m(lg.g, lg.omg)
                g[unsafe_offset=gb] = -pk_m(pk_m(span, h), dl)
                g[unsafe_offset=gb + stride] = lg.omg
                g[unsafe_offset=gb + 2 * stride] = lg.g
                g[unsafe_offset=gb + 3 * stride] = pk_m(pk_m(span, h), b)
            return pk_fma(span, lg.g, c)
        var ff = pk_exp(th[unsafe_offset=tb + 4])
        var gg = Float32(0)
        if lg.g > Float32(0):
            gg = pk_exp(pk_m(ff, lg.logg))
        if grad:
            var dz = pk_m(pk_m(ff, gg), lg.omg)   # -dG/dz
            g[unsafe_offset=gb] = -pk_m(pk_m(span, dz), dl)
            g[unsafe_offset=gb + stride] = pk_s(Float32(1.0), gg)
            g[unsafe_offset=gb + 2 * stride] = gg
            g[unsafe_offset=gb + 3 * stride] = pk_m(pk_m(span, dz), b)
            var glog = Float32(0)
            if gg > Float32(0):
                glog = pk_m(pk_m(gg, lg.logg), ff)
            g[unsafe_offset=gb + 4 * stride] = pk_m(span, glog)
        return pk_fma(span, gg, c)
    var e0 = th[unsafe_offset=tb]
    var em = th[unsafe_offset=tb + 1]
    var led = th[unsafe_offset=tb + 2]
    if model == PD_DRC_EMAX:
        var ed = pk_exp(led)
        var qe = Float32(0)
        if x > Float32(0):
            qe = pk_q(x, pk_a(ed, x))
        if grad:
            g[unsafe_offset=gb] = Float32(1.0)
            g[unsafe_offset=gb + stride] = qe
            g[unsafe_offset=gb + 2 * stride] = -pk_m(pk_m(em, qe), pk_s(Float32(1.0), qe))
        return pk_fma(em, qe, e0)
    # sigEmax: q = 1 / (1 + exp(-h (log x - log ed50))) = omg of z = h (log x - log ed50)
    var hh = th[unsafe_offset=tb + 3]
    var dls = Float32(0)
    var lgs: _Logit
    if x > Float32(0):
        dls = pk_s(pk_log(x), led)
        lgs = _pair(pk_m(hh, dls))
    else:
        lgs = _pair_at_zero(hh)   # h > 0: z = -inf, g = 1, q = omg = 0 (the response e0)
    var q = lgs.omg
    if grad:
        var qq = pk_m(q, lgs.g)   # dq/dz = q (1 - q)
        g[unsafe_offset=gb] = Float32(1.0)
        g[unsafe_offset=gb + stride] = q
        g[unsafe_offset=gb + 2 * stride] = -pk_m(pk_m(em, qq), hh)
        g[unsafe_offset=gb + 3 * stride] = pk_m(pk_m(em, qq), dls)
    return pk_fma(em, q, e0)


def _rss(model: Int, th: FPtr, tb: Int, dose: FPtr, resp: FPtr, wts: FPtr, has_w: Bool, r0: Int, r1: Int) -> Float32:
    """sum over the rows, ascending, of w (y - f)^2 (fused)."""
    var acc = Float32(0)
    for r in range(r0, r1):
        var res = pk_s(resp[unsafe_offset=r], pd_drc_eval(model, th, tb, dose[unsafe_offset=r], False, th, tb, 0))
        var w = wts[unsafe_offset=r] if has_w else Float32(1.0)
        acc = pk_fma(pk_m(w, res), res, acc)
    return acc


def _fill(model: Int, th: FPtr, tb: Int, dose: FPtr, resp: FPtr, wts: FPtr, has_w: Bool, r0: Int, n: Int,
          ws: FPtr, ab: Int, ld: Int, p: Int):
    """Rows 0 .. n - 1 of A (sqrt(w) J) and of the right-hand side (sqrt(w) r) at theta."""
    var rb = ab + ld * p
    for i in range(n):
        var r = r0 + i
        var f = pd_drc_eval(model, th, tb, dose[unsafe_offset=r], True, ws, ab + i, ld)
        var sw = pk_sqrt(wts[unsafe_offset=r]) if has_w else Float32(1.0)
        ws[unsafe_offset=rb + i] = pk_m(sw, pk_s(resp[unsafe_offset=r], f))
        if has_w:
            for j in range(p):
                ws[unsafe_offset=ab + i + j * ld] = pk_m(sw, ws[unsafe_offset=ab + i + j * ld])


def _qr_solve(ws: FPtr, ab: Int, ld: Int, rows: Int, p: Int, rdiag: Int, delta: Int) -> Bool:
    """Householder QR of A (rows x p, leading dimension ld, at ab) applied to the right-hand side (at ab + ld p);
    the least squares solution into ws[delta ..]. False when a column is zero or a word is not finite."""
    var rb = ab + ld * p
    for j in range(p):
        var cj = ab + j * ld
        var nrm2 = Float32(0)
        for i in range(j, rows):
            nrm2 = pk_fma(ws[unsafe_offset=cj + i], ws[unsafe_offset=cj + i], nrm2)
        var nrm = pk_sqrt(nrm2)
        if not (nrm > Float32(0)) or not pk_finite(nrm):
            return False
        var ajj = ws[unsafe_offset=cj + j]
        var alpha = -nrm if ajj >= Float32(0) else nrm   # the pinned reflector sign
        ws[unsafe_offset=cj + j] = pk_s(ajj, alpha)
        var vn = Float32(0)
        for i in range(j, rows):
            vn = pk_fma(ws[unsafe_offset=cj + i], ws[unsafe_offset=cj + i], vn)
        ws[unsafe_offset=rdiag + j] = alpha
        if not (vn > Float32(0)):
            continue  # the column is already e_j times alpha: the reflector is the identity
        for k in range(j + 1, p):
            var ck = ab + k * ld
            var sdot = Float32(0)
            for i in range(j, rows):
                sdot = pk_fma(ws[unsafe_offset=cj + i], ws[unsafe_offset=ck + i], sdot)
            var fct = pk_q(pk_m(Float32(2.0), sdot), vn)
            for i in range(j, rows):
                ws[unsafe_offset=ck + i] = pk_fma(-fct, ws[unsafe_offset=cj + i], ws[unsafe_offset=ck + i])
        var sr = Float32(0)
        for i in range(j, rows):
            sr = pk_fma(ws[unsafe_offset=cj + i], ws[unsafe_offset=rb + i], sr)
        var fr = pk_q(pk_m(Float32(2.0), sr), vn)
        for i in range(j, rows):
            ws[unsafe_offset=rb + i] = pk_fma(-fr, ws[unsafe_offset=cj + i], ws[unsafe_offset=rb + i])
    for jj in range(p):  # back substitution, the last unknown first
        var j = p - 1 - jj
        var acc = ws[unsafe_offset=rb + j]
        for k in range(j + 1, p):
            acc = pk_fma(-ws[unsafe_offset=ab + j + k * ld], ws[unsafe_offset=delta + k], acc)
        var v = pk_q(acc, ws[unsafe_offset=rdiag + j])
        if not pk_finite(v):
            return False
        ws[unsafe_offset=delta + j] = v
    return True


def _self_start(model: Int, dose: FPtr, resp: FPtr, r0: Int, r1: Int, ws: FPtr, th: Int):
    """The pinned start (module docstring) into ws[th ..]."""
    var ymin = resp[unsafe_offset=r0]
    var ymax = resp[unsafe_offset=r0]
    var dmin = dose[unsafe_offset=r0]
    var dmax = dose[unsafe_offset=r0]
    var pmin = Float32(0)   # the smallest positive dose (0: none yet)
    for r in range(r0, r1):
        var y = resp[unsafe_offset=r]
        var x = dose[unsafe_offset=r]
        if y < ymin:
            ymin = y
        if y > ymax:
            ymax = y
        if x < dmin:
            dmin = x
        if x > dmax:
            dmax = x
        if x > Float32(0) and (pmin == Float32(0) or x < pmin):
            pmin = x
    if model == PD_DRC_LL4 or model == PD_DRC_LL5:
        var rng = pk_s(ymax, ymin)
        if not (rng > Float32(0)):
            rng = Float32(1.0)
        var lo = pk_s(ymin, pk_m(Float32(0.01), rng))
        var hi = pk_a(ymax, pk_m(Float32(0.01), rng))
        var sx = Float32(0)
        var sy = Float32(0)
        var k = 0
        for r in range(r0, r1):  # pass 1: the means over the positive doses
            if dose[unsafe_offset=r] > Float32(0):
                sx = pk_a(sx, pk_log(dose[unsafe_offset=r]))
                sy = pk_a(sy, pk_log(pk_q(pk_s(hi, resp[unsafe_offset=r]), pk_s(resp[unsafe_offset=r], lo))))
                k += 1
        var b = Float32(1.0)
        var le = Float32(0)
        if k > 0:
            var xbar = pk_q(sx, Float32(k))
            var ybar = pk_q(sy, Float32(k))
            le = xbar
            if k >= 2:
                var sxx = Float32(0)
                var sxy = Float32(0)
                for r in range(r0, r1):  # pass 2: the centred sums
                    if dose[unsafe_offset=r] > Float32(0):
                        var dx = pk_s(pk_log(dose[unsafe_offset=r]), xbar)
                        var dy = pk_s(pk_log(pk_q(pk_s(hi, resp[unsafe_offset=r]), pk_s(resp[unsafe_offset=r], lo))), ybar)
                        sxx = pk_fma(dx, dx, sxx)
                        sxy = pk_fma(dx, dy, sxy)
                if sxx > Float32(0):
                    var slope = pk_q(sxy, sxx)
                    if slope != Float32(0) and pk_finite(slope):
                        b = slope
                        le = pk_s(xbar, pk_q(ybar, slope))
        ws[unsafe_offset=th] = b
        ws[unsafe_offset=th + 1] = ymin
        ws[unsafe_offset=th + 2] = ymax
        ws[unsafe_offset=th + 3] = le
        if model == PD_DRC_LL5:
            ws[unsafe_offset=th + 4] = Float32(0)   # log f = 0: f = 1, LL.4
        return
    var s0 = Float32(0)
    var n0 = 0
    var s1 = Float32(0)
    var n1 = 0
    for r in range(r0, r1):
        if dose[unsafe_offset=r] == dmin:
            s0 = pk_a(s0, resp[unsafe_offset=r])
            n0 += 1
        if dose[unsafe_offset=r] == dmax:
            s1 = pk_a(s1, resp[unsafe_offset=r])
            n1 += 1
    var e0 = pk_q(s0, Float32(n0))
    ws[unsafe_offset=th] = e0
    ws[unsafe_offset=th + 1] = pk_s(pk_q(s1, Float32(n1)), e0)
    var led = Float32(0)
    if pmin > Float32(0):
        led = pk_m(Float32(0.5), pk_a(pk_log(pmin), pk_log(dmax)))
    ws[unsafe_offset=th + 2] = led
    if model == PD_DRC_SIGEMAX:
        ws[unsafe_offset=th + 3] = Float32(1.0)


def pd_drc_curve(model: Int, p: Int, dose: FPtr, resp: FPtr, wts: FPtr, has_w: Bool, start: FPtr, has_start: Bool,
                 off: IPtr, max_iter: Int, rel_tol: Float32, ws: FPtr, params: FPtr, se: FPtr, stats: FPtr,
                 ist: IPtr, cv: Int):
    """Curve cv: its fitted parameters (reported form) into params[cv * p ..], their standard errors into
    se[cv * p ..], RSS and sigma into stats[cv * PD_DRC_STATS ..], status, iterations, residual degrees of freedom
    and the row status into ist[cv * PD_DRC_INTS ..]."""
    var r0 = Int(off[unsafe_offset=cv])
    var r1 = Int(off[unsafe_offset=cv + 1])
    var n = r1 - r0
    var nan = pd_nan()
    for j in range(p):
        params[unsafe_offset=cv * p + j] = nan
        se[unsafe_offset=cv * p + j] = nan
    stats[unsafe_offset=cv * PD_DRC_STATS] = nan
    stats[unsafe_offset=cv * PD_DRC_STATS + 1] = nan
    var ib = cv * PD_DRC_INTS
    ist[unsafe_offset=ib] = Int32(PD_FIT_FAILED)
    ist[unsafe_offset=ib + 1] = Int32(0)
    ist[unsafe_offset=ib + 2] = Int32(n - p)
    ist[unsafe_offset=ib + 3] = Int32(PD_OK)
    # ---- the rows: finite non-negative doses, finite responses, positive finite weights (refused by name)
    for r in range(r0, r1):
        var bad = not pk_finite(dose[unsafe_offset=r]) or dose[unsafe_offset=r] < Float32(0) or not pk_finite(resp[unsafe_offset=r])
        if has_w:
            bad = bad or not pk_finite(wts[unsafe_offset=r]) or not (wts[unsafe_offset=r] > Float32(0))
        if bad:
            ist[unsafe_offset=ib + 1] = Int32(r)
            ist[unsafe_offset=ib + 3] = Int32(PD_ERR_DOSE)
            return
    if n <= p:
        ist[unsafe_offset=ib] = Int32(PD_FIT_TOO_FEW)
        return
    var ld = n + p
    var ab = (r0 + cv * p) * (p + 1) + cv * (6 * p + p * p)
    var eb = ab + ld * (p + 1)
    var th = eb
    var tr = eb + p
    var dsc = eb + 2 * p
    var dl = eb + 3 * p
    var rdg = eb + 4 * p
    var rinv = eb + 6 * p
    # ---- the start
    if has_start:
        for j in range(p):
            var v = start[unsafe_offset=cv * p + j]
            if pd_drc_is_log(model, j):
                if not (v > Float32(0)):
                    return   # a non-positive e, f or ed50: failed
                v = pk_log(v)
            ws[unsafe_offset=th + j] = v
    else:
        _self_start(model, dose, resp, r0, r1, ws, th)
    for j in range(p):
        if not pk_finite(ws[unsafe_offset=th + j]):
            return
        ws[unsafe_offset=dsc + j] = Float32(0)
    var rss = _rss(model, ws, th, dose, resp, wts, has_w, r0, r1)
    if not pk_finite(rss):
        return
    var status = PD_FIT_MAX_ITER
    var lam = PD_LM_LAMBDA0
    var it = 0
    var done = rss == Float32(0)
    if done:
        status = PD_FIT_CONVERGED
    while not done and it < max_iter:  # driver-loop: over the Jacobians of one curve
        it += 1
        _fill(model, ws, th, dose, resp, wts, has_w, r0, n, ws, ab, ld, p)
        for j in range(p):  # D_j = the largest column norm seen
            var acc = Float32(0)
            for i in range(n):
                acc = pk_fma(ws[unsafe_offset=ab + i + j * ld], ws[unsafe_offset=ab + i + j * ld], acc)
            var nrm = pk_sqrt(acc)
            if nrm > ws[unsafe_offset=dsc + j]:
                ws[unsafe_offset=dsc + j] = nrm
        var accepted = False
        var fresh = True
        while not accepted and not done:  # the damping of one Jacobian: at most ~23 solves (1e-12 .. 1e10)
            if not fresh:
                _fill(model, ws, th, dose, resp, wts, has_w, r0, n, ws, ab, ld, p)
            fresh = False
            var sl = pk_sqrt(lam)
            for j in range(p):  # the damping rows
                for k in range(p):
                    ws[unsafe_offset=ab + n + j + k * ld] = Float32(0)
                var dj = ws[unsafe_offset=dsc + j] if ws[unsafe_offset=dsc + j] > Float32(0) else Float32(1.0)
                ws[unsafe_offset=ab + n + j + j * ld] = pk_m(sl, dj)
                ws[unsafe_offset=ab + ld * p + n + j] = Float32(0)
            var ok = _qr_solve(ws, ab, ld, ld, p, rdg, dl)
            var rss_t = rss
            if ok:
                for j in range(p):
                    ws[unsafe_offset=tr + j] = pk_a(ws[unsafe_offset=th + j], ws[unsafe_offset=dl + j])
                rss_t = _rss(model, ws, tr, dose, resp, wts, has_w, r0, r1)
            if ok and pk_finite(rss_t) and rss_t < rss:   # THE DECISION: strictly lower
                var rel = pk_q(pk_s(rss, rss_t), rss)
                for j in range(p):
                    ws[unsafe_offset=th + j] = ws[unsafe_offset=tr + j]
                rss = rss_t
                lam = pk_m(lam, PD_LM_DOWN)
                if lam < PD_LM_LAMBDA_MIN:
                    lam = PD_LM_LAMBDA_MIN
                accepted = True
                if rel <= rel_tol or rss == Float32(0):
                    status = PD_FIT_CONVERGED
                    done = True
            else:
                lam = pk_m(lam, PD_LM_UP)
                if lam > PD_LM_LAMBDA_MAX:
                    status = PD_FIT_STATIONARY
                    done = True
    ist[unsafe_offset=ib] = Int32(status)
    ist[unsafe_offset=ib + 1] = Int32(it)
    var sigma2 = pk_q(rss, Float32(n - p))
    stats[unsafe_offset=cv * PD_DRC_STATS] = rss
    stats[unsafe_offset=cv * PD_DRC_STATS + 1] = pk_sqrt(sigma2)
    for j in range(p):  # the reported parameters
        var v = ws[unsafe_offset=th + j]
        params[unsafe_offset=cv * p + j] = pk_exp(v) if pd_drc_is_log(model, j) else v
    # ---- standard errors from the undamped QR at the solution
    _fill(model, ws, th, dose, resp, wts, has_w, r0, n, ws, ab, ld, p)
    if not _qr_solve(ws, ab, ld, n, p, rdg, dl):
        return
    for kk in range(p):  # R^-1, column kk: R x = e_kk by back substitution
        for jj in range(p):
            var j = p - 1 - jj
            var acc = Float32(1.0) if j == kk else Float32(0)
            for k in range(j + 1, p):
                acc = pk_fma(-ws[unsafe_offset=ab + j + k * ld], ws[unsafe_offset=rinv + k + kk * p], acc)
            ws[unsafe_offset=rinv + j + kk * p] = pk_q(acc, ws[unsafe_offset=rdg + j])
    for j in range(p):
        var acc = Float32(0)
        for k in range(p):
            acc = pk_fma(ws[unsafe_offset=rinv + j + k * p], ws[unsafe_offset=rinv + j + k * p], acc)
        var s = pk_sqrt(pk_m(sigma2, acc))
        se[unsafe_offset=cv * p + j] = pk_m(params[unsafe_offset=cv * p + j], s) if pd_drc_is_log(model, j) else s
