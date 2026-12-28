# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The mixed-models family's native checks (lane nf-mixed, 2026-12-01), as a suite module: `run_checks()` runs them
all; mixedmodels/checks/mixedmodels_check.mojo is the TestSuite wrapper (a module with `main()` cannot be
imported). Every reference is derived here, in float64 on the host, from the definitions (no external oracle):

GEE
  * the working-correlation bodies: B = X~' R^-1 X~ and u = X~' R^-1 r~ of one group against R built densely and
    inverted by Gauss-Jordan here (exchangeable and AR(1), m = 4 and m = 1);
  * an exact line: every working correlation returns the line's coefficients;
  * Gaussian independence is least squares: the coefficients against the normal equations, the robust covariance
    against the sandwich summed group by group here, the naive one against s^2 (X'X)^-1;
  * binomial and Poisson independence are their likelihoods' stationary points: sum x (y - mu) = 0 at the fit;
  * exchangeable: the dependence parameter equals the moment formula evaluated here at the fitted coefficients;
  * the layout: rows ordered by (group, time, input row).
MixedLM
  * the profiled ML and REML objectives and the BLUPs at a fixed theta (random intercept and slope, three unequal
    groups) against V_i = I + Z_i L L' Z_i' built densely, inverted and its determinant taken by elimination here;
  * the balanced one-way random-intercept design: REML gives the ANOVA estimates sigma^2 = MSW and
    sigma_b^2 = (MSB - MSW) / m (when positive), to the optimizer's tolerance.
MixedGLM
  * one group's Laplace term 2 h(u^) + log H (binomial and Poisson, q = 1) against a scalar Newton search and the
    formula evaluated here with the host libm;
  * the Laplace term is near -2 log of the marginal likelihood by quadrature over u (a Poisson group of 12 rows);
  * a binomial fit descends from the GLM start and returns finite standard errors.
"""
from std.math import exp, log, sqrt
from checks.native_tests.testsuite_cases import require
from mixedmodels.common import (
    F64P, I32P, MmLayout, mm_layout, mm_ptr, MM_FAMILY_GAUSSIAN, MM_FAMILY_BINOMIAL, MM_FAMILY_POISSON,
)
from mixedmodels.gee import (
    gee_fit, GeeFit, MM_COV_INDEPENDENCE, MM_COV_EXCHANGEABLE, MM_COV_AR1,
)
from mixedmodels.wptr import mm_wptr
from mixedmodels.gee_words import gee_group_body_w, gee_work_width
from core.d64_words import dw
from mixedmodels.lmm import LmmData, LmmEval, lmm_eval, lmm_fit, LmmFit
from mixedmodels.glmm import glmm_fit, GlmmFit, GlmmData, glmm_eval
from mixedmodels.glmm_words import glmm_group_body_w
from core.d64_words import dv


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


def _i32(values: List[Int32]) -> I32P:
    return I32P(unsafe_from_address=Int(values.unsafe_ptr()))


def _dense_inverse(a: List[Float64], n: Int) raises -> List[Float64]:
    """Gauss-Jordan with partial pivoting (the check's own oracle)."""
    var m = a.copy()
    var inv = List[Float64](length=n * n, fill=0.0)
    for i in range(n):
        inv[i * n + i] = 1.0
    for c in range(n):
        var piv = c
        for r in range(c + 1, n):
            if abs(m[r * n + c]) > abs(m[piv * n + c]):
                piv = r
        require(abs(m[piv * n + c]) > 1e-300, "singular test matrix")
        if piv != c:
            for k in range(n):
                var t = m[c * n + k]
                m[c * n + k] = m[piv * n + k]
                m[piv * n + k] = t
                var u = inv[c * n + k]
                inv[c * n + k] = inv[piv * n + k]
                inv[piv * n + k] = u
        var d = m[c * n + c]
        for k in range(n):
            m[c * n + k] /= d
            inv[c * n + k] /= d
        for r in range(n):
            if r != c:
                var f = m[r * n + c]
                for k in range(n):
                    m[r * n + k] -= f * m[c * n + k]
                    inv[r * n + k] -= f * inv[c * n + k]
    return inv^


def _working_corr(cov: Int, alpha: Float64, m: Int) -> List[Float64]:
    var r = List[Float64](length=m * m, fill=0.0)
    for i in range(m):
        for j in range(m):
            if i == j:
                r[i * m + j] = 1.0
            elif cov == MM_COV_EXCHANGEABLE:
                r[i * m + j] = alpha
            elif cov == MM_COV_AR1:
                var v = 1.0
                for _ in range(abs(i - j)):
                    v *= alpha
                r[i * m + j] = v
    return r^


def check_gee_bodies() raises:
    """One group's B and u from the closed-form R^-1 against the dense inverse (Gaussian, so s = 1)."""
    var p = 2
    var covs: List[Int] = [MM_COV_EXCHANGEABLE, MM_COV_AR1, MM_COV_INDEPENDENCE]
    var sizes: List[Int] = [4, 1]
    for ci in range(3):
        for si in range(2):
            var cov = covs[ci]
            var m = sizes[si]
            var alpha = 0.4 if cov != MM_COV_AR1 else -0.35
            var x = List[Float64](length=m * p, fill=0.0)
            var y = List[Float64](length=m, fill=0.0)
            var off = List[Float64](length=m, fill=0.0)
            for j in range(m):
                x[j * p] = 1.0
                x[j * p + 1] = 0.5 * Float64(j) - 0.3
                y[j] = 0.7 + 0.25 * Float64(j * j) - 0.1 * Float64(j)
            var beta: List[Float64] = [0.2, 0.1]
            var ws = List[Float64](length=gee_work_width(p), fill=0.0)
            var acc = List[Float64](length=2 * p * p + p, fill=0.0)
            gee_group_body_w(MM_FAMILY_GAUSSIAN, cov, dw(alpha), mm_wptr(y), mm_wptr(x), mm_wptr(off), p, 0, m,
                             mm_wptr(beta), True, mm_wptr(ws), 0, mm_wptr(acc), 0)
            _ = off^
            _ = ws^
            var rinv = _dense_inverse(_working_corr(cov, alpha, m), m)
            var r = List[Float64](length=m, fill=0.0)
            for j in range(m):
                r[j] = y[j] - (beta[0] * x[j * p] + beta[1] * x[j * p + 1])
            for k in range(p):
                var uk = 0.0
                for i in range(m):
                    for j in range(m):
                        uk += x[i * p + k] * rinv[i * m + j] * r[j]
                require(_near(acc[p * p + k], uk, 1e-12), "u[" + String(k) + "] cov " + String(cov) + " m "
                        + String(m) + ": " + String(acc[p * p + k]) + " vs " + String(uk))
                for l in range(p):
                    var bkl = 0.0
                    for i in range(m):
                        for j in range(m):
                            bkl += x[i * p + k] * rinv[i * m + j] * x[j * p + l]
                    require(_near(acc[k * p + l], bkl, 1e-12), "B cov " + String(cov) + " m " + String(m))
                    var outer = acc[p * p + k] * acc[p * p + l]
                    require(_near(acc[p * p + p + k * p + l], outer, 1e-14), "u u'")


struct _Panel(Movable):
    var y: List[Float64]
    var x: List[Float64]
    var g: List[Int32]
    var t: List[Float64]
    var off: List[Float64]
    var n: Int
    var p: Int
    var groups: Int

    def __init__(out self, groups: Int, per: Int, family: Int, exact: Bool):
        """groups x per rows: an intercept and one covariate; Gaussian responses with a group effect (or the exact
        line), binary responses from fixed thresholds, or small counts (no random draws)."""
        var n = groups * per
        var y = List[Float64](length=n, fill=0.0)
        var x = List[Float64](length=n * 2, fill=0.0)
        var g = List[Int32](length=n, fill=Int32(0))
        var t = List[Float64](length=n, fill=0.0)
        for i in range(n):
            var gi = i % groups  # interleaved rows: the layout must gather them
            var ti = i // groups
            g[i] = Int32(gi)
            t[i] = Float64(per - 1 - ti)
            var xi = Float64((i * 37) % 11) / 5.0 - 1.0
            x[2 * i] = 1.0
            x[2 * i + 1] = xi
            var effect = Float64((gi * 7) % 5) / 4.0 - 0.5
            var wobble = Float64((i * 13) % 7) / 7.0 - 0.43
            if family == MM_FAMILY_GAUSSIAN:
                y[i] = 1.0 + 2.0 * xi + (0.0 if exact else effect + wobble)
            elif family == MM_FAMILY_BINOMIAL:
                y[i] = 1.0 if (wobble + 0.4 * xi + 0.3 * effect) > 0.0 else 0.0
            else:
                y[i] = Float64((i * 7) % 5 + (2 if xi > 0.0 else 0) + (gi % 3))
        self.y = y^
        self.x = x^
        self.g = g^
        self.t = t^
        self.off = List[Float64](length=n, fill=0.0)
        self.n = n
        self.p = 2
        self.groups = groups


def _fit(d: _Panel, family: Int, cov: Int, use_time: Bool) raises -> GeeFit:
    var layout = mm_layout(_i32(d.g), d.n, d.groups, mm_ptr(d.t), use_time)
    var beta0 = List[Float64](length=d.p, fill=0.0)
    return gee_fit(mm_ptr(d.y), mm_ptr(d.x), mm_ptr(d.off), True, mm_ptr(d.off), False, d.n, d.p, layout, family, cov, True, 60, 1e-10, beta0,
                   d.p, 1.0, family != MM_FAMILY_GAUSSIAN, 1, 0)


def check_gee_exact_line() raises:
    var d = _Panel(6, 4, MM_FAMILY_GAUSSIAN, True)
    var covs: List[Int] = [MM_COV_INDEPENDENCE, MM_COV_EXCHANGEABLE, MM_COV_AR1]
    for c in range(3):
        var fit = _fit(d, MM_FAMILY_GAUSSIAN, covs[c], True)
        require(_near(fit.params[0], 1.0, 1e-12) and _near(fit.params[1], 2.0, 1e-12),
                "exact line, cov " + String(covs[c]) + ": " + String(fit.params[0]) + ", " + String(fit.params[1]))


def check_gee_least_squares() raises:
    var d = _Panel(9, 5, MM_FAMILY_GAUSSIAN, False)
    var fit = _fit(d, MM_FAMILY_GAUSSIAN, MM_COV_INDEPENDENCE, False)
    var n = d.n
    # the normal equations (2 x 2, by hand)
    var sx = 0.0
    var sxx = 0.0
    var sy = 0.0
    var sxy = 0.0
    for i in range(n):
        var xi = d.x[2 * i + 1]
        sx += xi
        sxx += xi * xi
        sy += d.y[i]
        sxy += xi * d.y[i]
    var det = Float64(n) * sxx - sx * sx
    var b0 = (sxx * sy - sx * sxy) / det
    var b1 = (Float64(n) * sxy - sx * sy) / det
    require(_near(fit.params[0], b0, 1e-10) and _near(fit.params[1], b1, 1e-10), "least squares coefficients")
    # (X'X)^-1, the residual variance and the sandwich, group by group
    var i00 = sxx / det
    var i01 = -sx / det
    var i11 = Float64(n) / det
    var ss = 0.0
    var meat = List[Float64](length=4, fill=0.0)
    for g in range(d.groups):
        var u0 = 0.0
        var u1 = 0.0
        for i in range(n):
            if Int(d.g[i]) == g:
                var r = d.y[i] - b0 - b1 * d.x[2 * i + 1]
                u0 += r
                u1 += r * d.x[2 * i + 1]
                ss += r * r
        meat[0] += u0 * u0
        meat[1] += u0 * u1
        meat[3] += u1 * u1
    meat[2] = meat[1]
    var s2 = ss / Float64(n - 2)
    require(_near(fit.scale, s2, 1e-10), "scale")
    require(_near(fit.cov_naive[0], s2 * i00, 1e-9) and _near(fit.cov_naive[3], s2 * i11, 1e-9), "naive covariance")
    var a00 = i00 * meat[0] + i01 * meat[2]
    var a01 = i00 * meat[1] + i01 * meat[3]
    var a10 = i01 * meat[0] + i11 * meat[2]
    var a11 = i01 * meat[1] + i11 * meat[3]
    require(_near(fit.cov_robust[0], a00 * i00 + a01 * i01, 1e-9), "robust (0, 0)")
    require(_near(fit.cov_robust[1], a00 * i01 + a01 * i11, 1e-9), "robust (0, 1)")
    require(_near(fit.cov_robust[3], a10 * i01 + a11 * i11, 1e-9), "robust (1, 1)")
    require(fit.cov_robust[1] == fit.cov_robust[2], "the robust covariance is one word on both triangles")
    require(fit.converged, "converged")


def check_gee_logistic_score() raises:
    var d = _Panel(10, 6, MM_FAMILY_BINOMIAL, False)
    var fit = _fit(d, MM_FAMILY_BINOMIAL, MM_COV_INDEPENDENCE, False)
    var s0 = 0.0
    var s1 = 0.0
    for i in range(d.n):
        var eta = fit.params[0] + fit.params[1] * d.x[2 * i + 1]
        var mu = 1.0 / (1.0 + exp(-eta))
        s0 += d.y[i] - mu
        s1 += (d.y[i] - mu) * d.x[2 * i + 1]
        require(_near(fit.mu[i], mu, 1e-12), "the fitted mean of row " + String(i))
    require(abs(s0) < 1e-8 and abs(s1) < 1e-8, "logistic score at the fit: " + String(s0) + ", " + String(s1))
    require(fit.scale == 1.0, "binomial scale is 1")


def check_gee_poisson_score() raises:
    var d = _Panel(7, 6, MM_FAMILY_POISSON, False)
    var fit = _fit(d, MM_FAMILY_POISSON, MM_COV_INDEPENDENCE, False)
    var s0 = 0.0
    var s1 = 0.0
    for i in range(d.n):
        var mu = exp(fit.params[0] + fit.params[1] * d.x[2 * i + 1])
        s0 += d.y[i] - mu
        s1 += (d.y[i] - mu) * d.x[2 * i + 1]
    require(abs(s0) < 1e-7 and abs(s1) < 1e-7, "Poisson score at the fit: " + String(s0) + ", " + String(s1))


def check_gee_exchangeable_moment() raises:
    var d = _Panel(8, 5, MM_FAMILY_GAUSSIAN, False)
    var fit = _fit(d, MM_FAMILY_GAUSSIAN, MM_COV_EXCHANGEABLE, False)
    require(fit.converged, "exchangeable converged")
    var n = d.n
    var ss = 0.0
    var pairsum = 0.0
    var npairs = 0
    for g in range(d.groups):
        var sr = 0.0
        var sq = 0.0
        var m = 0
        for i in range(n):
            if Int(d.g[i]) == g:
                var r = d.y[i] - fit.params[0] - fit.params[1] * d.x[2 * i + 1]
                sr += r
                sq += r * r
                m += 1
        ss += sq
        pairsum += (sr * sr - sq) / 2.0
        npairs += m * (m - 1) // 2
    var phi = ss / Float64(n - 2)
    var want = (pairsum / phi) / Float64(npairs - 2)
    require(_near(fit.alpha, want, 1e-8), "exchangeable alpha " + String(fit.alpha) + " vs " + String(want))


def check_layout() raises:
    var codes: List[Int32] = [2, 0, 1, 0, 2, 0]
    var time: List[Float64] = [1.0, 3.0, 0.0, 1.0, 0.0, 1.0]
    var lay = mm_layout(_i32(codes), 6, 3, mm_ptr(time), True)
    var want: List[Int] = [3, 5, 1, 2, 4, 0]  # group 0: t 1 (rows 3, 5, input order), t 3 (row 1); group 1; group 2
    for k in range(6):
        require(lay.order[k] == want[k], "layout position " + String(k) + ": " + String(lay.order[k]))
    require(lay.starts[0] == 0 and lay.starts[1] == 3 and lay.starts[2] == 4 and lay.starts[3] == 6, "group starts")
    require(lay.max_size == 3, "largest group")
    var plain = mm_layout(_i32(codes), 6, 3, mm_ptr(time), False)
    _ = codes^
    _ = time^
    var want2: List[Int] = [1, 3, 5, 2, 0, 4]
    for k in range(6):
        require(plain.order[k] == want2[k], "input-order layout position " + String(k))


def run_gee_checks() raises:
    check_layout()
    check_gee_bodies()
    check_gee_exact_line()
    check_gee_least_squares()
    check_gee_logistic_score()
    check_gee_poisson_score()
    check_gee_exchangeable_moment()


def _det(a: List[Float64], n: Int) -> Float64:
    """The determinant by elimination with partial pivoting (the check's own oracle)."""
    var m = a.copy()
    var det = 1.0
    for c in range(n):
        var piv = c
        for r in range(c + 1, n):
            if abs(m[r * n + c]) > abs(m[piv * n + c]):
                piv = r
        if m[piv * n + c] == 0.0:
            return 0.0
        if piv != c:
            det = -det
            for k in range(n):
                var t = m[c * n + k]
                m[c * n + k] = m[piv * n + k]
                m[piv * n + k] = t
        det *= m[c * n + c]
        for r in range(c + 1, n):
            var f = m[r * n + c] / m[c * n + c]
            for k in range(c, n):
                m[r * n + k] -= f * m[c * n + k]
    return det


struct _Mixed(Movable):
    var y: List[Float64]
    var x: List[Float64]
    var z: List[Float64]
    var g: List[Int32]
    var n: Int

    def __init__(out self):
        """Three groups of 3, 4 and 2 rows (interleaved in the input), an intercept and a slope in both designs."""
        var codes: List[Int32] = [1, 0, 2, 1, 0, 1, 2, 0, 1]
        var n = 9
        var y = List[Float64](length=n, fill=0.0)
        var x = List[Float64](length=2 * n, fill=0.0)
        var z = List[Float64](length=2 * n, fill=0.0)
        for i in range(n):
            var xi = Float64((i * 5) % 7) / 3.0 - 1.0
            x[2 * i] = 1.0
            x[2 * i + 1] = xi
            z[2 * i] = 1.0
            z[2 * i + 1] = xi
            y[i] = 0.5 + 1.5 * xi + Float64(Int(codes[i])) * 0.4 - 0.3 * xi * Float64(Int(codes[i])) + Float64(
                (i * 3) % 5) / 10.0
        self.y = y^
        self.x = x^
        self.z = z^
        self.g = codes^
        self.n = n


def check_lmm_objective() raises:
    var d = _Mixed()
    var n = d.n
    var layout = mm_layout(_i32(d.g), n, 3, mm_ptr(d.y), False)
    var data = LmmData(mm_ptr(d.y), mm_ptr(d.x), mm_ptr(d.z), n, 2, 2, layout)
    var theta: List[Float64] = [0.8, -0.3, 0.5]  # L = [[0.8, 0], [-0.3, 0.5]]
    var l00 = 0.8
    var l10 = -0.3
    var l11 = 0.5
    var psi00 = l00 * l00
    var psi01 = l00 * l10
    var psi11 = l10 * l10 + l11 * l11
    var xvx = List[Float64](length=4, fill=0.0)
    var xvy = List[Float64](length=2, fill=0.0)
    var yvy = 0.0
    var logdet = 0.0
    for g in range(3):
        var rows = List[Int]()
        for i in range(n):
            if Int(d.g[i]) == g:
                rows.append(i)
        var m = len(rows)
        var v = List[Float64](length=m * m, fill=0.0)
        for a in range(m):
            for c in range(m):
                var za0 = d.z[2 * rows[a]]
                var za1 = d.z[2 * rows[a] + 1]
                var zc0 = d.z[2 * rows[c]]
                var zc1 = d.z[2 * rows[c] + 1]
                v[a * m + c] = za0 * (psi00 * zc0 + psi01 * zc1) + za1 * (psi01 * zc0 + psi11 * zc1)
                if a == c:
                    v[a * m + c] += 1.0
        logdet += log(_det(v, m))
        var vi = _dense_inverse(v, m)
        for a in range(m):
            for c in range(m):
                var w = vi[a * m + c]
                for k in range(2):
                    for l in range(2):
                        xvx[k * 2 + l] += d.x[2 * rows[a] + k] * w * d.x[2 * rows[c] + l]
                    xvy[k] += d.x[2 * rows[a] + k] * w * d.y[rows[c]]
                yvy += d.y[rows[a]] * w * d.y[rows[c]]
    var det2 = xvx[0] * xvx[3] - xvx[1] * xvx[2]
    var b0 = (xvx[3] * xvy[0] - xvx[1] * xvy[1]) / det2
    var b1 = (xvx[0] * xvy[1] - xvx[2] * xvy[0]) / det2
    var rss = yvy - b0 * xvy[0] - b1 * xvy[1]
    var nf = Float64(n)
    var two_pi = 6.283185307179586
    var f_ml = logdet + nf * (1.0 + log(two_pi * rss / nf))
    var f_reml = logdet + log(det2) + (nf - 2.0) * (1.0 + log(two_pi * rss / (nf - 2.0)))
    var ml = lmm_eval(data, theta, False)
    var reml = lmm_eval(data, theta, True)
    require(_near(ml.f, f_ml, 1e-10), "ML objective " + String(ml.f) + " vs " + String(f_ml))
    require(_near(reml.f, f_reml, 1e-10), "REML objective " + String(reml.f) + " vs " + String(f_reml))
    require(_near(ml.beta[0], b0, 1e-10) and _near(ml.beta[1], b1, 1e-10), "GLS coefficients")


def check_lmm_anova() raises:
    """Balanced one-way design, 6 groups of 4: REML = the ANOVA estimators when MSB > MSW."""
    var groups = 6
    var per = 4
    var n = groups * per
    var y = List[Float64](length=n, fill=0.0)
    var x = List[Float64](length=n, fill=1.0)
    var z = List[Float64](length=n, fill=1.0)
    var g = List[Int32](length=n, fill=Int32(0))
    var effects: List[Float64] = [1.2, -0.7, 0.4, -1.1, 0.9, -0.2]
    for i in range(n):
        var gi = i // per
        g[i] = Int32(gi)
        y[i] = 3.0 + effects[gi] + Float64((i * 7) % 5) / 5.0 - 0.4
    var grand = 0.0
    for i in range(n):
        grand += y[i]
    grand /= Float64(n)
    var ssb = 0.0
    var ssw = 0.0
    for gi in range(groups):
        var mean = 0.0
        for j in range(per):
            mean += y[gi * per + j]
        mean /= Float64(per)
        ssb += Float64(per) * (mean - grand) * (mean - grand)
        for j in range(per):
            var r = y[gi * per + j] - mean
            ssw += r * r
    var msb = ssb / Float64(groups - 1)
    var msw = ssw / Float64(n - groups)
    require(msb > msw, "the fixture has a group effect")
    var layout = mm_layout(_i32(g), n, groups, mm_ptr(y), False)
    var fit = lmm_fit(mm_ptr(y), mm_ptr(x), mm_ptr(z), _i32(g), n, 1, 1, layout, True, 2000, 1e-10, 1e-12)
    _ = g^
    _ = x^
    _ = z^
    require(_near(fit.scale, msw, 1e-5), "REML residual variance " + String(fit.scale) + " vs MSW " + String(msw))
    var want = (msb - msw) / Float64(per)
    require(_near(fit.cov_re[0], want, 1e-4), "REML group variance " + String(fit.cov_re[0]) + " vs " + String(want))
    require(_near(fit.fe_params[0], grand, 1e-8), "the intercept is the grand mean (balanced)")
    # BLUP of a balanced random intercept: shrinkage factor s_b^2 / (s_b^2 + s^2 / m) times the group mean's deviation
    var k = fit.cov_re[0] / (fit.cov_re[0] + fit.scale / Float64(per))
    for gi in range(groups):
        var mean = 0.0
        for j in range(per):
            mean += y[gi * per + j]
        mean /= Float64(per)
        require(_near(fit.random_effects[gi], k * (mean - fit.fe_params[0]), 1e-9), "BLUP of group " + String(gi))


def _laplace_scalar(family: Int, y: List[Float64], xb: List[Float64], z: List[Float64], l: Float64) -> Float64:
    """2 h(u^) + log H for one group with q = 1: a scalar Newton search with the host libm (the oracle)."""
    var u = 0.0
    for _ in range(100):
        var g = u
        var h = 1.0
        for j in range(len(y)):
            var eta = xb[j] + z[j] * l * u
            var mu = (1.0 / (1.0 + exp(-eta))) if family == MM_FAMILY_BINOMIAL else exp(eta)
            var v = mu * (1.0 - mu) if family == MM_FAMILY_BINOMIAL else mu
            g += (mu - y[j]) * z[j] * l
            h += v * z[j] * l * z[j] * l
        var step = g / h
        u -= step
        if abs(step) < 1e-14:
            break
    var hval = 0.5 * u * u
    var hess = 1.0
    for j in range(len(y)):
        var eta = xb[j] + z[j] * l * u
        if family == MM_FAMILY_BINOMIAL:
            hval += log(1.0 + exp(eta)) - y[j] * eta
            var mu = 1.0 / (1.0 + exp(-eta))
            hess += mu * (1.0 - mu) * z[j] * l * z[j] * l
        else:
            hval += exp(eta) - y[j] * eta
            hess += exp(eta) * z[j] * l * z[j] * l
    return 2.0 * hval + log(hess)


def _glmm_one_group(family: Int, y: List[Float64], x: List[Float64], z: List[Float64], beta: List[Float64],
                    l: Float64) -> Float64:
    var m = len(y)
    var lw: List[Float64] = [l]
    var xb = List[Float64](length=m, fill=0.0)
    var zl = List[Float64](length=m, fill=0.0)
    var ws = List[Float64](length=5, fill=0.0)
    var modes = List[Float64](length=1, fill=0.0)
    # the point's first word is beta (p = 1); the word body reads beta from it
    var got = dv(glmm_group_body_w(family, mm_wptr(y), mm_wptr(x), mm_wptr(z), 1, 1, 0, m, mm_wptr(beta),
                                   mm_wptr(lw), mm_wptr(xb), mm_wptr(zl), mm_wptr(ws), 0, mm_wptr(modes), 0))
    # the body reads every scratch through its address: keep them alive past the call
    _ = lw^
    _ = xb^
    _ = zl^
    _ = ws^
    _ = modes^
    return got


def check_glmm_laplace_term() raises:
    var yb: List[Float64] = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    var yp: List[Float64] = [3.0, 1.0, 4.0, 2.0, 5.0, 2.0, 3.0]
    var x = List[Float64](length=7, fill=0.0)
    var z = List[Float64](length=7, fill=1.0)
    var xb = List[Float64](length=7, fill=0.0)
    for j in range(7):
        x[j] = Float64(j) / 6.0 - 0.5
    var beta: List[Float64] = [0.7]
    for j in range(7):
        xb[j] = 0.7 * x[j]
    var fb = _glmm_one_group(MM_FAMILY_BINOMIAL, yb, x, z, beta, 0.9)
    var wb = _laplace_scalar(MM_FAMILY_BINOMIAL, yb, xb, z, 0.9)
    require(_near(fb, wb, 1e-9), "binomial Laplace term " + String(fb) + " vs " + String(wb))
    var fp = _glmm_one_group(MM_FAMILY_POISSON, yp, x, z, beta, 0.6)
    var wp = _laplace_scalar(MM_FAMILY_POISSON, yp, xb, z, 0.6)
    require(_near(fp, wp, 1e-9), "Poisson Laplace term " + String(fp) + " vs " + String(wp))


def check_glmm_laplace_vs_quadrature() raises:
    """A Poisson group of 12 rows: -2 log of the marginal (without log y!) by the trapezoid rule over u in [-10, 10]
    with 20001 points, against the Laplace term; the Laplace error is small for a well-informed group."""
    var y = List[Float64](length=12, fill=0.0)
    var x = List[Float64](length=12, fill=0.0)
    var z = List[Float64](length=12, fill=1.0)
    for j in range(12):
        y[j] = Float64((j * 5) % 4 + 1)
        x[j] = Float64(j % 3) - 1.0
    var beta: List[Float64] = [0.3]
    var l = 0.5
    var laplace = _glmm_one_group(MM_FAMILY_POISSON, y, x, z, beta, l)
    var total = 0.0
    var count = 20001
    var du = 20.0 / Float64(count - 1)
    for k in range(count):
        var u = -10.0 + Float64(k) * du
        var s = -0.5 * u * u
        for j in range(12):
            var eta = 0.3 * x[j] + l * u
            s += y[j] * eta - exp(eta)
        var w = 0.5 if (k == 0 or k == count - 1) else 1.0
        total += w * exp(s) * du / sqrt(6.283185307179586)
    var exact = -2.0 * log(total)
    require(abs(laplace - exact) < 0.02, "Laplace " + String(laplace) + " vs quadrature " + String(exact))


def check_glmm_fit_descends() raises:
    var d = _Panel(12, 6, MM_FAMILY_BINOMIAL, False)
    var layout = mm_layout(_i32(d.g), d.n, d.groups, mm_ptr(d.t), False)
    var z = List[Float64](length=d.n, fill=1.0)
    var fit = glmm_fit(mm_ptr(d.y), mm_ptr(d.x), mm_ptr(z), _i32(d.g), d.n, 2, 1, layout, MM_FAMILY_BINOMIAL, 2000,
                       1e-6, 1e-8)
    var glm = _fit(d, MM_FAMILY_BINOMIAL, MM_COV_INDEPENDENCE, False)
    var data = GlmmData(mm_ptr(d.y), mm_ptr(d.x), mm_ptr(z), d.n, 2, 1, layout)
    _ = z^
    var start: List[Float64] = [glm.params[0], glm.params[1], 1.0]
    var f0 = glmm_eval(data, MM_FAMILY_BINOMIAL, start)
    require(fit.objective <= f0, "the fit descends from the GLM start: " + String(fit.objective) + " vs " + String(f0))
    require(fit.cov_fe[0] > 0.0 and fit.cov_fe[3] > 0.0, "finite positive variances of the fixed effects")
    require(fit.converged, "the binomial fit converged")


def check_long_groups() raises:
    """A group of 600 rows (three blocks of mixedmodels/blocks_words.mojo) beside one of 5: MixedLM's objective against
    V^-1 = I - c 11', c = l^2 / (1 + m l^2), log det V = log(1 + m l^2), summed here row by row; MixedGLM's against the
    scalar Newton search of each group, at modes that are not 0."""
    var n = 605
    var l = 0.7
    var codes = List[Int32](length=n, fill=0)
    var y = List[Float64](length=n, fill=0.0)
    var yb = List[Float64](length=n, fill=0.0)
    var yc = List[Float64](length=n, fill=0.0)
    var x = List[Float64](length=n, fill=0.0)
    var z = List[Float64](length=n, fill=1.0)
    for i in range(n):
        codes[i] = Int32(0) if i < 600 else Int32(1)
        x[i] = Float64((i * 7) % 11) / 11.0 - 0.4
        y[i] = 0.3 * x[i] + Float64((i * 5) % 13) / 13.0
        yb[i] = 1.0 if (i * 3) % 7 < 5 else 0.0
        yc[i] = Float64((i * 3) % 5)
    var layout = mm_layout(_i32(codes), n, 2, mm_ptr(y), False)
    var logdet = 0.0
    var xx = 0.0
    var xy = 0.0
    var yy = 0.0
    var terms = List[Float64](length=2, fill=0.0)
    for g in range(2):
        var first = 600 * g
        var last = 600 if g == 0 else n
        var m = Float64(last - first)
        var c = l * l / (1.0 + m * l * l)
        var sx = 0.0
        var sy = 0.0
        var own_b = List[Float64]()
        var own_c = List[Float64]()
        var xb = List[Float64]()
        for i in range(first, last):
            sx += x[i]
            sy += y[i]
            xx += x[i] * x[i]
            xy += x[i] * y[i]
            yy += y[i] * y[i]
            own_b.append(yb[i])
            own_c.append(yc[i])
            xb.append(0.5 * x[i])
        xx -= c * sx * sx
        xy -= c * sx * sy
        yy -= c * sy * sy
        logdet += log(1.0 + m * l * l)
        terms[0] += _laplace_scalar(MM_FAMILY_BINOMIAL, own_b, xb, z, l)
        terms[1] += _laplace_scalar(MM_FAMILY_POISSON, own_c, xb, z, l)
    var nf = Float64(n)
    var want = logdet + nf * (1.0 + log(6.283185307179586 * (yy - xy * xy / xx) / nf))
    var theta: List[Float64] = [l]
    var data = LmmData(mm_ptr(y), mm_ptr(x), mm_ptr(z), n, 1, 1, layout)
    var ml = lmm_eval(data, theta, False)
    require(_near(ml.f, want, 1e-10), "MixedLM, 600 rows in a group: " + String(ml.f) + " vs " + String(want))
    require(_near(ml.beta[0], xy / xx, 1e-10), "MixedLM's coefficient, 600 rows in a group")
    var point: List[Float64] = [0.5, l]
    var binomial = GlmmData(mm_ptr(yb), mm_ptr(x), mm_ptr(z), n, 1, 1, layout)
    var poisson = GlmmData(mm_ptr(yc), mm_ptr(x), mm_ptr(z), n, 1, 1, layout)
    var fb = glmm_eval(binomial, MM_FAMILY_BINOMIAL, point)
    var fp = glmm_eval(poisson, MM_FAMILY_POISSON, point)
    require(_near(fb, terms[0], 1e-9), "binomial, 600 rows in a group: " + String(fb) + " vs " + String(terms[0]))
    require(_near(fp, terms[1], 1e-9), "Poisson, 600 rows in a group: " + String(fp) + " vs " + String(terms[1]))
    _ = len(codes) + len(y) + len(yb) + len(yc) + len(x) + len(z)  # read through their addresses above


def run_lmm_checks() raises:
    check_lmm_objective()
    check_lmm_anova()
    check_long_groups()


def run_glmm_checks() raises:
    check_glmm_laplace_term()
    check_glmm_laplace_vs_quadrature()
    check_glmm_fit_descends()


def run_checks() raises:
    run_gee_checks()
    run_lmm_checks()
    run_glmm_checks()
