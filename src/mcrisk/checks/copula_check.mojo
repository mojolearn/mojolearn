# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Copulas (mcrisk/copula.mojo; lane nf-montecarlo, 2026-12-01) against closed forms derived here in float64. No
external oracle.

    pixi run check-native-cpu mcrisk_copula      (pixi run check-native-gpu mcrisk_copula on a GPU box)

  1. Sample and fit back: 4000 draws of each family; the fit from Kendall's tau recovers the parameter (Gaussian and
     t rho 0.6 within 0.04; Clayton theta 2 within 0.25; Gumbel theta 2 within 0.2; Frank theta 5 within 0.6), and
     every margin's mean is within 0.02 of 1/2.
  2. Densities and distribution functions at fixed points against the closed forms written here in float64:
     Gaussian and t log densities at (1/2, 1/2) (-log(1 - rho^2) / 2, and the t constant), Clayton (2-D and 3-D),
     Gumbel and Frank log densities and Clayton, Gumbel and Frank distribution functions, within 2e-4 absolute;
     Frank also at theta = +-120 (past float32's unscaled e^{-theta u}) against its two-term float64 form.
  3. A correlation matrix that is not positive definite answers 1.
  4. THE COLUMNS: in an `identical` build every call above gives the same words on the host table and (on a GPU
     build) the device table. In a `fast` build (lane w490, 2026-12-18) the device words are judged by what `fast`
     promises, a correct answer, with the measure the host column is judged by in 1-3: see `_device_value` and
     `_device_draws`.

WHY `fast` DEVICE WORDS ARE NOT THE HOST'S (the 0.9.1 gate, 2026-12-18: gaussian rvs word 0 0.16032585 on the host,
0.16032588 on the L40S, 0.16032583 on the MI300X). Every operation of mcrisk/arith.mojo goes through a seam of
checks/numerics.mojo whose `fast` arm is the vendor's own: `identical_mul` (numerics.mojo:283) is a plain product
free to contract into the next add (row CONTRACT_FREE), and `identical_exp` / `identical_log` / `identical_sqrt` /
`identical_div` / `identical_pow` (numerics.mojo:468, 477, 980, 1123, 998) are the stdlib's forms, which are
libdevice on NVIDIA, OCML on AMD and the host libm on the CPU (row VENDOR_MATH). Each moves a word by an ulp or two
per call, in a direction of its own per vendor: the signature in the log. In the samplers a moved word can also cross
a decision (the Gamma draw's squeeze and rejection test, randstreams/stream.mojo `rs_gamma_parts`; the logarithmic series'
`u1 < q q`, mcrisk/copula.mojo:215), which replaces that one draw by another correct draw of the same law. So no
ulp bound holds word by word for the draws: under `fast` the device draws pass the sample's own quality tests (margins
and the fit back), and the closed-form values pass the same float64 reference at the same tolerance as the host's.
The Kendall counts of the fit are integers and its finish runs on the host for both columns, so the Frank fit stays
equal word for word in both modes.
"""
from std.math import exp, log, pow, lgamma, sqrt
from mcrisk.host_run import mcrisk_copula_host
from mcrisk.device_run import mcrisk_copula_device
from mcrisk.copula import COP_GAUSS, COP_T, COP_CLAYTON, COP_GUMBEL, COP_FRANK, COP_RVS, COP_LOGPDF, COP_CDF, COP_FIT
from mcrisk.arith import mc_log1p
from mcrisk.api import MC_COPULA
from mcrisk.checks.harness import mc_fail, mc_require, mc_close, mc_same_words, mc_digest, mc_addr_f, mc_request
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

comptime _S = "MCRISK_COPULA"


def _call(family: Int, task: Int, n: Int, d: Int, raw: List[Float32], data: List[Float32], out_words: Int,
          device: Bool) raises -> Tuple[Int, List[Float32]]:
    var dst = List[Float32](length=out_words, fill=Float32(0))
    var status = List[Int32](length=1, fill=Int32(0))
    var a: Array[Int, 4] = [mc_addr_f(raw), mc_addr_f(data) if len(data) > 0 else 0, mc_addr_f(dst),
                            Int(status.unsafe_ptr())]
    var p: Array[Int, 7] = [family, task, n, d, 91, 0, len(raw)]
    mc_request(MC_COPULA, a, p, 0, 0)
    var ans = -1
    comptime if not CPU_COLUMN_BUILD:
        if device:
            ans = mcrisk_copula_device(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()))
    if ans < 0:
        ans = mcrisk_copula_host(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()))
        _ = a^
        _ = p^
    _ = len(status)
    return (ans, dst^)


def _fit(family: Int, d: Int, sample: List[Float32], n: Int, device: Bool) raises -> List[Float64]:
    """The fitted words (float64: d x d for elliptical, 1 for Archimedean), read through a float32 list twice as long."""
    var words = d * d if family <= COP_T else 1
    var r = _call(family, COP_FIT, n, d, [Float32(0)], sample, 2 * words, device)
    var p = r[1].unsafe_ptr().unsafe_bitcast[Float64]()
    var y_out = List[Float64]()
    for i in range(words):  # small-loop(fitted words)
        y_out.append(p[i])
    _ = r^  # `p` points into r's list: named past the last read (AGENTS.md part 6)
    return y_out^


def _margin_means(name: String, u: List[Float32], n: Int, d: Int, tol: Float64) raises:
    for j in range(d):  # small-loop(margins)
        var s = 0.0
        for i in range(n):  # small-loop(check data)
            s += Float64(u[i * d + j])
        mc_close(_S, name + " margin " + String(j), s / Float64(n), 0.5, tol, 0.0)


def _device_value(name: String, host: List[Float32], dev: List[Float32], want: Float64, tol: Float64) raises:
    """One closed-form word of the device column. `identical`: the host's word, bit for bit. `fast`: the float64
    reference `want` within the tolerance the host word is held to (module docstring: vendor math moves the word by
    ulps, far inside every tolerance used here, the smallest of which is 1e-6 on words of at most a few units)."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        mc_same_words(_S, name, host, dev)
    else:
        mc_require(_S, len(dev) == len(host), name + ": word counts differ")
        mc_close(_S, name + " (device, fast)", Float64(dev[0]), want, tol, 0.0)


def _device_draws(name: String, family: Int, host: List[Float32], dev: List[Float32], n: Int, d: Int,
                  margin_tol: Float64, fit_word: Int, want: Float64, fit_tol: Float64) raises:
    """The device column's draws. `identical`: the host's words, bit for bit. `fast`: the same count, every draw in
    (0, 1), and the quality tests the host draws pass (margin means within `margin_tol` of 1/2 and, for d = 2, the
    fit back from Kendall's tau within `fit_tol` of the parameter); module docstring for why no word bound holds.
    `fit_word` < 0 fits each pair of margins instead (the 3-d Clayton sample)."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        mc_same_words(_S, name, host, dev)
    else:
        mc_require(_S, len(dev) == len(host), name + ": word counts differ")
        for i in range(len(dev)):  # small-loop(check draws)
            mc_require(_S, dev[i] > Float32(0) and dev[i] < Float32(1),
                       name + " (device, fast): draw " + String(i) + " not in (0, 1): " + String(dev[i]))
        _margin_means(name + " (device, fast)", dev, n, d, margin_tol)
        if fit_word >= 0:
            mc_close(_S, name + " (device, fast) fit", _fit(family, d, dev, n, False)[fit_word], want, fit_tol, 0.0)
        else:
            # The 3-d sample (lane w490a): margins alone would pass independent uniforms, so each pair of its margins
            # is fitted back from Kendall's tau (every bivariate margin of a Clayton copula is Clayton with the same
            # theta) within `fit_tol`.
            for a in range(d):  # small-loop(margin pairs)
                for b in range(a + 1, d):  # small-loop(margin pairs)
                    var pair = List[Float32](capacity=2 * n)
                    for i in range(n):  # small-loop(check draws)
                        pair.append(dev[i * d + a])
                        pair.append(dev[i * d + b])
                    mc_close(_S, name + " (device, fast) fit of margins " + String(a) + ", " + String(b),
                             _fit(family, 2, pair, n, False)[0], want, fit_tol, 0.0)


def check_fit_back(mut words: List[Float32]) raises:
    var n = 4000
    var corr: List[Float32] = [1.0, 0.6, 0.6, 1.0]
    var g = _call(COP_GAUSS, COP_RVS, n, 2, corr, List[Float32](), n * 2, False)
    # 0.02 on a margin mean of 4000 uniforms is 4.4 standard errors (1 / sqrt(12 n) = 0.0046)
    var mtol = 0.02
    _margin_means("gaussian", g[1], n, 2, mtol)
    mc_close(_S, "gaussian fit", _fit(COP_GAUSS, 2, g[1], n, False)[1], 0.6, 0.04, 0.0)
    var traw: List[Float32] = [1.0, 0.6, 0.6, 1.0, 4.0]
    var t = _call(COP_T, COP_RVS, n, 2, traw, List[Float32](), n * 2, False)
    _margin_means("t", t[1], n, 2, mtol)
    mc_close(_S, "t fit", _fit(COP_T, 2, t[1], n, False)[1], 0.6, 0.04, 0.0)
    var c = _call(COP_CLAYTON, COP_RVS, n, 2, [Float32(2)], List[Float32](), n * 2, False)
    _margin_means("clayton", c[1], n, 2, mtol)
    mc_close(_S, "clayton fit", _fit(COP_CLAYTON, 2, c[1], n, False)[0], 2.0, 0.25, 0.0)
    var gu = _call(COP_GUMBEL, COP_RVS, n, 2, [Float32(2)], List[Float32](), n * 2, False)
    _margin_means("gumbel", gu[1], n, 2, mtol)
    mc_close(_S, "gumbel fit", _fit(COP_GUMBEL, 2, gu[1], n, False)[0], 2.0, 0.2, 0.0)
    var fr = _call(COP_FRANK, COP_RVS, n, 2, [Float32(5)], List[Float32](), n * 2, False)
    _margin_means("frank", fr[1], n, 2, mtol)
    mc_close(_S, "frank fit", _fit(COP_FRANK, 2, fr[1], n, False)[0], 5.0, 0.6, 0.0)
    var c3 = _call(COP_CLAYTON, COP_RVS, 512, 3, [Float32(1.5)], List[Float32](), 512 * 3, False)
    comptime if not CPU_COLUMN_BUILD:
        _device_draws("gaussian rvs", COP_GAUSS, g[1],
                      _call(COP_GAUSS, COP_RVS, n, 2, corr, List[Float32](), n * 2, True)[1], n, 2, mtol, 1, 0.6, 0.04)
        _device_draws("t rvs", COP_T, t[1],
                      _call(COP_T, COP_RVS, n, 2, traw, List[Float32](), n * 2, True)[1], n, 2, mtol, 1, 0.6, 0.04)
        _device_draws("clayton rvs", COP_CLAYTON, c[1],
                      _call(COP_CLAYTON, COP_RVS, n, 2, [Float32(2)], List[Float32](), n * 2, True)[1], n, 2, mtol,
                      0, 2.0, 0.25)
        _device_draws("gumbel rvs", COP_GUMBEL, gu[1],
                      _call(COP_GUMBEL, COP_RVS, n, 2, [Float32(2)], List[Float32](), n * 2, True)[1], n, 2, mtol,
                      0, 2.0, 0.2)
        _device_draws("frank rvs", COP_FRANK, fr[1],
                      _call(COP_FRANK, COP_RVS, n, 2, [Float32(5)], List[Float32](), n * 2, True)[1], n, 2, mtol,
                      0, 5.0, 0.6)
        # The 3-d sample has 512 draws: its margins at the same 4.4 standard errors, 4.4 / sqrt(12 512), and each
        # pair of margins fitted back to theta = 1.5 within the 2-d Clayton tolerance scaled to 512 draws,
        # 0.25 sqrt(4000 / 512) = 0.7 (independent margins fit 0 and fail).
        _device_draws("clayton 3-d rvs", COP_CLAYTON, c3[1],
                      _call(COP_CLAYTON, COP_RVS, 512, 3, [Float32(1.5)], List[Float32](), 512 * 3, True)[1], 512, 3,
                      4.4 / sqrt(12.0 * 512.0), -1, 1.5, 0.7)
        var hf = _fit(COP_FRANK, 2, fr[1], n, False)
        var df = _fit(COP_FRANK, 2, fr[1], n, True)
        mc_require(_S, hf[0] == df[0], "the Frank fit differs between the columns")
    for i in range(64):  # small-loop(digest words)
        words.append(g[1][i])
        words.append(t[1][i])
        words.append(c[1][i])
        words.append(gu[1][i])
        words.append(fr[1][i])
        words.append(c3[1][i])


def _clayton_log(u: List[Float64], theta: Float64) -> Float64:
    var d = len(u)
    var lead = 0.0
    var logs = 0.0
    var pw = 0.0
    for j in range(d):  # small-loop(check)
        lead += log(1.0 + Float64(j) * theta)
        logs += log(u[j])
        pw += pow(u[j], -theta)
    return lead - (1.0 + theta) * logs - (Float64(d) + 1.0 / theta) * log(pw - Float64(d) + 1.0)


def _gumbel_log(u: Float64, v: Float64, theta: Float64) -> Float64:
    var x = -log(u)
    var y = -log(v)
    var s = pow(x, theta) + pow(y, theta)
    var a = pow(s, 1.0 / theta)
    return -a - log(u) - log(v) + (theta - 1.0) * (log(x) + log(y)) + (2.0 / theta - 2.0) * log(s) + log(
        1.0 + (theta - 1.0) / a)


def _frank_log(u: Float64, v: Float64, theta: Float64) -> Float64:
    var em = 1.0 - exp(-theta)
    var den = em - (1.0 - exp(-theta * u)) * (1.0 - exp(-theta * v))
    return log(theta) + log(em) - theta * (u + v) - 2.0 * log(abs(den))


def _one_minus_exp_wide(x: Float64) -> Float64:
    """1 - e^x in float64 without the cancellation of 1.0 - exp(x) at a small |x| (Kahan: -(w - 1) x / log w,
    w = e^x, exact where w == 1). The plain 1.0 - exp(-theta v) at theta = 1e-6 kept only eps64 / (theta v), about
    2e-10 relative, which C's -log(ratio) / theta turned into 3e-5 absolute (the reference, not the product, was off:
    the product answered u v + O(theta) to 3e-9; native run of 77389f4a07)."""
    var w = exp(x)
    if w == 1.0:
        return -x
    var wm = w - 1.0
    if wm == -1.0:
        return 1.0
    return -(wm * x / log(w))


def _frank_den_two_terms(u: Float64, v: Float64, theta: Float64) -> Float64:
    """(1 - e^-th) - (1 - e^-th u)(1 - e^-th v) as two terms of one sign (exact algebra; float64 holds e^{+-120}),
    each 1 - e^-x taken without cancellation, so the sum keeps float64's relative precision at any |theta|."""
    return (exp(-theta * u) * _one_minus_exp_wide(-theta * v)
            + exp(-theta * v) * _one_minus_exp_wide(-theta * (1.0 - v)))


def _frank_log_wide(u: Float64, v: Float64, theta: Float64) -> Float64:
    var den = _frank_den_two_terms(u, v, theta)
    return log(abs(theta)) + log(abs(_one_minus_exp_wide(-theta))) - theta * (u + v) - 2.0 * log(abs(den))


def _frank_cdf_wide(u: Float64, v: Float64, theta: Float64) -> Float64:
    """C = -log(1 + (e^-th u - 1)(e^-th v - 1) / (e^-th - 1)) / theta, and 1 + that ratio = den / (1 - e^-th).
    With den and 1 - e^-th each to float64's relative precision, the ratio (1 - theta u v + ...) carries eps64 absolute
    and C eps64 / |theta| (1e-10 at 1e-6), inside the small-theta check's 1e-6."""
    return -log(_frank_den_two_terms(u, v, theta) / _one_minus_exp_wide(-theta)) / theta


def check_frank_wide() raises:
    """Frank at |theta| = 120 (audit-o3, 2026-12-05): e^{-theta u} unscaled underflows or overflows float32 past
    |theta| ~ 90, where statsmodels' float64 answers; the log density and C within 2e-4 of the float64 forms above
    at a point off and a point near the (anti-)diagonal, host and device words equal."""
    # (theta, u, v): off the diagonal and near it for theta > 0, off and near the anti-diagonal for theta < 0
    var cases: List[Float32] = [120.0, 0.3, 0.6, 120.0, 0.4, 0.62, -120.0, 0.3, 0.6, -120.0, 0.62, 0.4]
    for k in range(4):  # small-loop(the four cases)
        var raw: List[Float32] = [cases[3 * k]]
        var p: List[Float32] = [cases[3 * k + 1], cases[3 * k + 2]]
        var th = Float64(cases[3 * k])
        var u = Float64(p[0])
        var v = Float64(p[1])
        var name = "frank theta " + String(th) + " at (" + String(u) + ", " + String(v) + ")"
        var fl = _call(COP_FRANK, COP_LOGPDF, 1, 2, raw, p, 1, False)
        var want_l = _frank_log_wide(u, v, th)
        mc_close(_S, name + " logpdf", Float64(fl[1][0]), want_l, 2e-4, 0.0)
        var fc = _call(COP_FRANK, COP_CDF, 1, 2, raw, p, 1, False)
        var want_c = _frank_cdf_wide(u, v, th)
        mc_close(_S, name + " cdf", Float64(fc[1][0]), want_c, 2e-4, 0.0)
        comptime if not CPU_COLUMN_BUILD:
            _device_value(name + " logpdf", fl[1], _call(COP_FRANK, COP_LOGPDF, 1, 2, raw, p, 1, True)[1], want_l, 2e-4)
            _device_value(name + " cdf", fc[1], _call(COP_FRANK, COP_CDF, 1, 2, raw, p, 1, True)[1], want_c, 2e-4)


def check_frank_small() raises:
    """Frank at a small |theta| of both signs (lane audit-num, 2026-12-05). The density and the distribution function
    against the float64 forms above (every 1 - e^-x without cancellation, so C keeps eps64 / |theta|): the old scaled
    body's C cancelled to eps32 |log theta| / theta (5e-3 at 1e-4, everything at 1e-6) and its log density to about
    eps32 2 |log theta|. Sampling (theta > 0 only, Marshall and Olkin): at 1e-6 and 2e-6 on one seed every draw is
    the same e^{-E} to O(theta) (the limit, independence, reached continuously), where -log(1 + e^{-t} em1) / theta
    lost about eps32 / theta of each draw (6 percent at 1e-6); host and device words equal."""
    var thetas: List[Float32] = [1.0e-4, -1.0e-4, 1.0e-6, -1.0e-6]
    var pts: List[Float32] = [0.3, 0.6, 0.8, 0.15]
    for k in range(4):  # small-loop(the four thetas)
        for j in range(2):  # small-loop(the two points)
            var raw: List[Float32] = [thetas[k]]
            var pt: List[Float32] = [pts[2 * j], pts[2 * j + 1]]
            var th = Float64(thetas[k])
            var u = Float64(pt[0])
            var v = Float64(pt[1])
            var name = "frank small theta " + String(th) + " at (" + String(u) + ", " + String(v) + ")"
            var fl = _call(COP_FRANK, COP_LOGPDF, 1, 2, raw, pt, 1, False)
            var want_l = _frank_log_wide(u, v, th)
            mc_close(_S, name + " logpdf", Float64(fl[1][0]), want_l, 2e-6, 0.0)
            var fc = _call(COP_FRANK, COP_CDF, 1, 2, raw, pt, 1, False)
            var want_c = _frank_cdf_wide(u, v, th)
            mc_close(_S, name + " cdf", Float64(fc[1][0]), want_c, 1e-6, 0.0)
            comptime if not CPU_COLUMN_BUILD:
                # THE `fast` DEVICE BOUND, derived (lane w493, 2026-12-18). In `fast`, expm1 and log1p are the
                # series of mcrisk/arith_fast.mojo, a few float32 ulps relative each with no log taken near 1. The
                # 0.9.1 gate's L40S word (C 3.5e-4 off at 1e-4, (0.3, 0.6)) came from Kahan's forms over the vendor
                # log, NVIDIA's lg2.approx, which is only absolute-accurate near 1. Counted in u = 2^-24 (one
                # correct rounding; the vendor quotient, div.full, is <= 2 ulps = 4 u), C = -log1p(a (b / em1)) /
                # theta carries: a and b, the product theta u (1 u) and the series (<= 2 u: x is small, so the inner
                # Horner roundings are damped), 3 u each; em1 2 u; b / em1 4 u; the product with a 1 u; log1p, the
                # quotient t = 2 z / (2 + z) (2 z exact, 2 + z 1 u, the quotient 4 u: 5 u), the polynomial (it rounds
                # to 1 here, |t^2 / 12| < 1e-9) and the last product t p (1 u); the last quotient 4 u.
                # That is <= 23 u relative. The bound is twice that count, covering what it leaves out (coefficient
                # rounding, a contracted product): 48 u |C|, 5.1e-7 at C = 0.18, 3.4e-7 at C = 0.12 (the point
                # (0.8, 0.15)). Every vendor's `fast` build takes this route (MC_FAST_SERIES = FAST_BUILD and
                # ROW_VENDOR_MATH: the vendor-math row is set in the shipped `fast` set on NVIDIA, AMD, Apple and the
                # host alike, checks/mode_policy.mojo MODE_POLICY_MASK), and only the quotient's bound differs: NVIDIA
                # div.full <= 2 ulp (4 u, as counted); AMD and the host divide correctly rounded (1 u: the count falls
                # to 14 u, so AMD, which passed at 1e-6 before, passes the tighter bound by the same derivation);
                # Apple's fast division <= 2.5 ulp (5 u: 26 u). Each is inside 48 u (audit w493a). The fast-rows
                # measurement set leaves the row off and keeps the Kahan forms over the portable log; its
                # GLOBAL_NUMERIC_MODE is NUMERIC_IDENTICAL, so `_device_value` still asks for the host's words there.
                # The float64 reference is
                # eps64 / |theta| <= 1e-10, far below that. The log density
                # log(theta / den) + log(-em1 / den) - theta (u + v) sits at O(theta) and is held absolutely: the
                # ratio, about 1, carries <= 20 u (1.2e-6), the vendor log near 1 adds its absolute error
                # (lg2.approx: 2^-22.6 ln 2 = 1.1e-7) and theta (u + v) is exact to 1e-11: within 2e-6, the
                # host's bound.
                _device_value(name + " logpdf", fl[1], _call(COP_FRANK, COP_LOGPDF, 1, 2, raw, pt, 1, True)[1],
                              want_l, 2e-6)
                var tol_c = 1e-6
                comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
                    tol_c = 48.0 * 5.960464477539063e-08 * abs(want_c)  # 48 u |C|, u = 2^-24 (derived above)
                _device_value(name + " cdf", fc[1], _call(COP_FRANK, COP_CDF, 1, 2, raw, pt, 1, True)[1], want_c,
                              tol_c)
    var n = 64
    var a = _call(COP_FRANK, COP_RVS, n, 2, [Float32(1.0e-6)], List[Float32](), n * 2, False)
    var b = _call(COP_FRANK, COP_RVS, n, 2, [Float32(2.0e-6)], List[Float32](), n * 2, False)
    for i in range(n * 2):  # small-loop(check draws)
        var x = Float64(a[1][i])
        mc_require(_S, x > 0.0 and x < 1.0, "frank small theta rvs in (0, 1) at " + String(i))
        mc_close(_S, "frank rvs theta 1e-6 vs 2e-6 at " + String(i), x, Float64(b[1][i]), 2e-5, 0.0)
    comptime if not CPU_COLUMN_BUILD:
        var da = _call(COP_FRANK, COP_RVS, n, 2, [Float32(1.0e-6)], List[Float32](), n * 2, True)
        comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
            mc_same_words(_S, "frank small theta rvs", a[1], da[1])
        else:
            # `fast`: the device draws pass the host draws' own test above (in (0, 1), and within 2e-5 of the same
            # seed's draws at theta 2e-6: both are e^{-E} to O(theta)); module docstring for why no word bound holds
            mc_require(_S, len(da[1]) == len(a[1]), "frank small theta rvs: word counts differ")
            for i in range(n * 2):  # small-loop(check draws)
                var x = Float64(da[1][i])
                mc_require(_S, x > 0.0 and x < 1.0, "frank small theta rvs (device, fast) in (0, 1) at " + String(i))
                mc_close(_S, "frank rvs (device, fast) theta 1e-6 vs 2e-6 at " + String(i), x, Float64(b[1][i]), 2e-5,
                         0.0)


def check_densities(mut words: List[Float32]) raises:
    var pt: List[Float32] = [0.3, 0.6]
    var mid: List[Float32] = [0.5, 0.5]
    var corr: List[Float32] = [1.0, 0.6, 0.6, 1.0]
    var gl = _call(COP_GAUSS, COP_LOGPDF, 1, 2, corr, mid, 1, False)
    mc_close(_S, "gaussian logpdf", Float64(gl[1][0]), -0.5 * log(1.0 - 0.36), 2e-4, 0.0)
    var traw: List[Float32] = [1.0, 0.6, 0.6, 1.0, 4.0]
    var tl = _call(COP_T, COP_LOGPDF, 1, 2, traw, mid, 1, False)
    var nu = 4.0
    var c0 = lgamma((nu + 2.0) / 2.0) + lgamma(nu / 2.0) - 2.0 * lgamma((nu + 1.0) / 2.0)
    var want_tl = c0 - 0.5 * log(1.0 - 0.36)
    mc_close(_S, "t logpdf", Float64(tl[1][0]), want_tl, 2e-4, 0.0)
    var cl = _call(COP_CLAYTON, COP_LOGPDF, 1, 2, [Float32(2)], pt, 1, False)
    var pt64: List[Float64] = [Float64(Float32(0.3)), Float64(Float32(0.6))]
    mc_close(_S, "clayton logpdf", Float64(cl[1][0]), _clayton_log(pt64, 2.0), 2e-4, 0.0)
    var pt3: List[Float32] = [0.3, 0.6, 0.45]
    var p3: List[Float64] = [Float64(Float32(0.3)), Float64(Float32(0.6)), Float64(Float32(0.45))]
    var cl3 = _call(COP_CLAYTON, COP_LOGPDF, 1, 3, [Float32(1.5)], pt3, 1, False)
    mc_close(_S, "clayton 3-d logpdf", Float64(cl3[1][0]), _clayton_log(p3, 1.5), 2e-4, 0.0)
    var gul = _call(COP_GUMBEL, COP_LOGPDF, 1, 2, [Float32(2)], pt, 1, False)
    var want_gul = _gumbel_log(pt64[0], pt64[1], 2.0)
    mc_close(_S, "gumbel logpdf", Float64(gul[1][0]), want_gul, 2e-4, 0.0)
    var frl = _call(COP_FRANK, COP_LOGPDF, 1, 2, [Float32(5)], pt, 1, False)
    mc_close(_S, "frank logpdf", Float64(frl[1][0]), _frank_log(pt64[0], pt64[1], 5.0), 2e-4, 0.0)
    var cc = _call(COP_CLAYTON, COP_CDF, 1, 2, [Float32(2)], pt, 1, False)
    mc_close(_S, "clayton cdf", Float64(cc[1][0]), pow(pow(pt64[0], -2.0) + pow(pt64[1], -2.0) - 1.0, -0.5), 2e-4,
             0.0)
    var gc = _call(COP_GUMBEL, COP_CDF, 1, 2, [Float32(2)], pt, 1, False)
    mc_close(_S, "gumbel cdf", Float64(gc[1][0]),
             exp(-pow(pow(-log(pt64[0]), 2.0) + pow(-log(pt64[1]), 2.0), 0.5)), 2e-4, 0.0)
    var fc = _call(COP_FRANK, COP_CDF, 1, 2, [Float32(5)], pt, 1, False)
    var fw = -log(1.0 + (exp(-5.0 * pt64[0]) - 1.0) * (exp(-5.0 * pt64[1]) - 1.0) / (exp(-5.0) - 1.0)) / 5.0
    mc_close(_S, "frank cdf", Float64(fc[1][0]), fw, 2e-4, 0.0)
    var bad: List[Float32] = [1.0, 1.5, 1.5, 1.0]
    mc_require(_S, _call(COP_GAUSS, COP_LOGPDF, 1, 2, bad, mid, 1, False)[0] == 1,
               "a correlation matrix that is not positive definite was not refused")
    comptime if not CPU_COLUMN_BUILD:
        _device_value("t logpdf", tl[1], _call(COP_T, COP_LOGPDF, 1, 2, traw, mid, 1, True)[1], want_tl, 2e-4)
        _device_value("gumbel logpdf", gul[1], _call(COP_GUMBEL, COP_LOGPDF, 1, 2, [Float32(2)], pt, 1, True)[1],
                      want_gul, 2e-4)
        _device_value("frank cdf", fc[1], _call(COP_FRANK, COP_CDF, 1, 2, [Float32(5)], pt, 1, True)[1], fw, 2e-4)
    words.append(gl[1][0])
    words.append(tl[1][0])
    words.append(cl[1][0])
    words.append(cl3[1][0])
    words.append(gul[1][0])
    words.append(frl[1][0])
    words.append(cc[1][0])
    words.append(gc[1][0])
    words.append(fc[1][0])


def check_log1p_range() raises:
    """`mc_log1p` over its whole range (2026-12-19), against the float64 log of 1 + x: near 0 (where it must not
    cancel), ordinary values, and very large ones, where the correction x / (u - 1) is 1 and the answer is the log
    itself (log(1e38) is 87.5: nothing in between may overflow). +inf gives +inf, -1 gives -inf, below -1 NaN."""
    var xs: List[Float32] = [1.0e-10, -1.0e-10, 3.0e-5, -1.8e-5, 0.25, -0.5, 1.0, 12.5, 1.0e6, 3.0e19, 1.0e38, 3.0e38]
    for i in range(len(xs)):  # small-loop(twelve values)
        var x = xs[i]
        var got = Float64(mc_log1p(x))
        var want = log(1.0 + Float64(x))
        if abs(Float64(x)) < 1.0e-6:
            want = Float64(x)  # log(1 + x) = x to float32's precision there; 1.0 + x has lost x in float64 too
        mc_close(_S, "mc_log1p(" + String(Float64(x)) + ")", got, want, 0.0, 2.0e-6)
    var inf = Float32(1.0e38) * Float32(10.0)
    mc_require(_S, mc_log1p(inf) == inf, "mc_log1p(+inf) is not +inf")
    mc_require(_S, mc_log1p(Float32(-1.0)) == -inf, "mc_log1p(-1) is not -inf")
    var below = mc_log1p(Float32(-2.0))
    mc_require(_S, not (below == below), "mc_log1p(-2) is not NaN")


def run_checks() raises:
    var words = List[Float32]()
    check_fit_back(words)
    check_densities(words)
    check_frank_wide()
    check_frank_small()
    check_log1p_range()
    print("MCRISK_COPULA digest", mc_digest(words))
    print("PASS mcrisk copula_check")
