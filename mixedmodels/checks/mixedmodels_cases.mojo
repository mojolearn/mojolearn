# SPDX-License-Identifier: Apache-2.0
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
"""
from std.math import exp, log, sqrt
from checks.native_tests.testsuite_cases import require
from mixedmodels.common import (
    F64P, I32P, MmLayout, mm_layout, mm_ptr, mm_mean_body, MM_FAMILY_GAUSSIAN, MM_FAMILY_BINOMIAL, MM_FAMILY_POISSON,
)
from mixedmodels.gee import (
    gee_group_body, gee_fit, GeeFit, MM_COV_INDEPENDENCE, MM_COV_EXCHANGEABLE, MM_COV_AR1,
)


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
            var ws = List[Float64](length=p * p + 4 * p, fill=0.0)
            var acc = List[Float64](length=2 * p * p + p, fill=0.0)
            gee_group_body(MM_FAMILY_GAUSSIAN, cov, alpha, mm_ptr(y), mm_ptr(x), mm_ptr(off), p, 0, m, mm_ptr(beta),
                           True, mm_ptr(ws), 0, mm_ptr(acc), 0)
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
    return gee_fit(mm_ptr(d.y), mm_ptr(d.x), mm_ptr(d.off), d.n, d.p, layout, family, cov, True, 60, 1e-10, beta0,
                   d.p, 1.0)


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


def run_checks() raises:
    run_gee_checks()
