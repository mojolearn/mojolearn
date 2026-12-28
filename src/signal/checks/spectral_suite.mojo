# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The spectral estimators' analytic checks (lane new-signal, 2026-12-06): properties that follow from the
mathematics, no reference library. Each `check_*` raises on the first failure; `run_checks()` runs them all; the
TestSuite wrapper is checks/native_tests/signal_spectral_check.mojo.

  dpss       the Slepian sequences are the eigenvectors of a symmetric, persymmetric tridiagonal matrix (d_t =
             d_{M-1-t}, e_t = e_{M-t}), so with distinct eigenvalues they are orthonormal and alternately even and
             odd about the centre (sym=True): |sum_t w_j w_k - delta_jk| < 1e-12, w_k(t) = (-1)^k w_k(M-1-t) to
             1e-12; their concentrations lie in (0, 1) and decrease with k; the even tapers have a positive sum and
             the odd ones a positive first lobe (SciPy's signs); M = 1 is [1]; norm 'approximate' with Kmax None
             peaks at M^2 / (M^2 + NW) for an even M (the max divided out, then the correction)
  get_window 'dpss' is dpss(M, NW) (the design runner and the dpss runner are one body: BIT FOR BIT)
  multitaper P(2x) = 4 P(x) BIT FOR BIT (a power of two scales every float32 word exactly, the mean included);
             P(0) = 0; 'full' = 'length' / sfreq word for word (the same division); the frequencies are i sfreq / T
  F-test     a pure sinusoid on a grid frequency: its F statistic at that frequency is the largest of the line
  lombscargle  y = A cos(w0 t) + c at irregular t: the 'normalize' power with floating_mean at w0 is 1 (the fit is
             exact: chi^2 = 0) to 1e-9, the amplitude's modulus is A to 1e-9; 'angular' at 2 pi f equals 'cycles' at
             f to 1e-12 relative (u = (2 pi f t) / pi versus 2 f t: one rounding apart); the model at w0 reproduces y
             at the observation times to 1e-9
  FAP        'single' at z = 0 is 1 and at z = 1 is 0 and decreases with z; 'baluev' >= 'single' (exp(-tau) <= 1)
"""
from std.math import cos, sin, sqrt, atan2, lgamma
from checks.numerics import portable_exp64, portable_log64
from core.d64_words import dw, dv
from checks.native_tests.testsuite_cases import require
from signal.design_words import DW, LS_FAP_BALUEV, LS_FAP_NAIVE, LS_FAP_SINGLE
from signal.dpss import DPSS_NORM_L2, DPSS_NORM_APPROXIMATE
from signal.host.dpss_host import dpss_host
from signal.host.design_host import design_window_host
from signal.windows import WIN_DPSS
from signal.host.mt_host import MtRequest, mt_run_host, MT_OUTPUT_FTEST
from signal.multitaper import mt_plan
from signal.host.ls_host import LsRequest, ls_run_host, LS_OP_PERIODOGRAM, LS_OP_MODEL, LS_OP_FAP
from signal.lombscargle import (
    LS_UNIT_ANGULAR, LS_UNIT_CYCLES, LS_NORM_NORMALIZE, LS_NORM_AMPLITUDE,
)

comptime _PI = 3.141592653589793


def _dw_of(values: List[Float64]) -> DW:
    return DW(unsafe_from_address=Int(values.unsafe_ptr()))


def _tapers(m: Int, nw: Float64, k: Int, norm: Int, sym: Bool, mut ratios: List[Float64]) -> List[Float64]:
    var w = List[Float64](length=k * m, fill=0.0)
    ratios = List[Float64](length=k, fill=0.0)
    dpss_host(m, dw(nw), k, norm, sym, True, _dw_of(w), _dw_of(ratios))
    return w^


def check_dpss() raises:
    for which in range(2):  # an even and an odd length (AUDIT FIX, audit-new-csp: the loop variable was `case`, a
        # reserved word: AGENTS.md part 6)
        var m = 64 if which == 0 else 51
        var k = 6
        var ratios = List[Float64]()
        var w = _tapers(m, 3.5, k, DPSS_NORM_L2, True, ratios)
        for a in range(k):  # orthonormality, symmetry, signs
            for b in range(k):
                var dot = 0.0
                for t in range(m):
                    dot += w[a * m + t] * w[b * m + t]
                var want = 1.0 if a == b else 0.0
                require(abs(dot - want) < 1e-12, "dpss: <w_" + String(a) + ", w_" + String(b) + "> = " + String(dot))
            var sign = 1.0 if a % 2 == 0 else -1.0
            for t in range(m):
                require(abs(w[a * m + t] - sign * w[a * m + m - 1 - t]) < 1e-12,
                        "dpss: taper " + String(a) + " is not " + ("even" if a % 2 == 0 else "odd"))
            if a % 2 == 0:
                var s = 0.0
                for t in range(m):
                    s += w[a * m + t]
                require(s > 0.0, "dpss: even taper " + String(a) + " has a negative sum")
            else:
                var first = 0.0
                for t in range(m):
                    if w[a * m + t] * w[a * m + t] > max(1e-7, 1.0 / Float64(m)):
                        first = w[a * m + t]
                        break
                require(first > 0.0, "dpss: odd taper " + String(a) + " starts with a negative lobe")
            require(ratios[a] > 0.0 and ratios[a] < 1.0, "dpss: ratio " + String(a) + " = " + String(ratios[a]))
            if a > 0:
                require(ratios[a] < ratios[a - 1], "dpss: the ratios do not decrease at " + String(a))
            # (audit-new-signal) the taper is an eigenvector of SciPy's tridiagonal matrix (d_t = ((M - 1 - 2t) / 2)^2
            # cos(2 pi W), e_t = t (M - t) / 2), written out here independently of signal/dpss.mojo: the residual of
            # T w - (w' T w) w is at round-off of the matrix's scale (M^2 / 4)
            var cw = cos(2.0 * _PI * 3.5 / Float64(m))
            var tw = List[Float64](length=m, fill=0.0)
            var lam = 0.0
            for t in range(m):
                var h = (Float64(m - 1) - 2.0 * Float64(t)) / 2.0
                var v = h * h * cw * w[a * m + t]
                if t > 0:
                    v += Float64(t) * Float64(m - t) / 2.0 * w[a * m + t - 1]
                if t + 1 < m:
                    v += Float64(t + 1) * Float64(m - t - 1) / 2.0 * w[a * m + t + 1]
                tw[t] = v
                lam += v * w[a * m + t]
            var res = 0.0
            for t in range(m):
                res = max(res, abs(tw[t] - lam * w[a * m + t]))
            require(res < 1e-9 * Float64(m * m), "dpss: taper " + String(a) + " is not an eigenvector (residual "
                    + String(res) + ")")
        # the concentration in [-W, W] (the sinc form, independent of the tridiagonal problem): with NW = 3.5 the
        # first 2 NW - 3 = 4 tapers are concentrated above 0.99 (Percival and Walden 1993, table 3.5's pattern:
        # lambda_k -> 1 for k well below 2 NW), the first above 1 - 1e-6
        require(ratios[0] > 1.0 - 1e-6 and ratios[3] > 0.99, "dpss: the leading tapers are not concentrated: "
                + String(ratios[0]) + ", " + String(ratios[3]))
    var one = List[Float64]()
    var w1 = _tapers(1, 0.4, 1, DPSS_NORM_APPROXIMATE, True, one)
    require(w1[0] == 1.0, "dpss: M = 1 is not [1]")
    # 'approximate', Kmax None, even M: max(w / max) = 1, times M^2 / (M^2 + NW)
    var r2 = List[Float64]()
    var wa = _tapers(64, 2.5, 1, DPSS_NORM_APPROXIMATE, True, r2)
    var top = wa[0]
    for t in range(64):
        top = max(top, wa[t])
    var corr = 4096.0 / (4096.0 + 2.5)
    require(abs(top - corr) < 1e-15, "dpss: 'approximate' peaks at " + String(top) + ", expected " + String(corr))


def check_get_window_dpss() raises:
    """get_window(('dpss', NW), M, fftbins=False) is dpss(M, NW) BIT FOR BIT (the same runner)."""
    var m = 40
    var a = List[Float64](length=m, fill=0.0)
    design_window_host(WIN_DPSS, dw(2.0), dw(0.0), 1, False, m, True, _dw_of(a))
    var r = List[Float64]()
    var b = _tapers(m, 2.0, 1, DPSS_NORM_APPROXIMATE, True, r)
    for t in range(m):
        require(a[t] == b[t], "get_window('dpss') differs from dpss at " + String(t))


struct _MtOut(Movable):
    """One multitaper run's outputs (the suite's helper)."""
    var y: List[Float32]
    var amp: List[Float32]
    var weights: List[Float64]
    var kk: Int
    var nf: Int
    var warn: Int

    def __init__(out self, var y: List[Float32], var amp: List[Float32], var weights: List[Float64], kk: Int, nf: Int,
                 warn: Int):
        self.y = y^
        self.amp = amp^
        self.weights = weights^
        self.kk = kk
        self.nf = nf
        self.warn = warn


def _mt_run(x: List[Float32], s: Int, t: Int, sfreq: Float64, nw: Float64, full: Bool, output: Int, adaptive: Bool
            ) raises -> _MtOut:
    """The host column on x (s signals of t samples) at half-bandwidth nw (bandwidth 2 nw sfreq / t), every
    frequency kept."""
    var plan = mt_plan(t, sfreq, True, 2.0 * nw * sfreq / Float64(t), 0.0, 1.0e308)
    var req = MtRequest()
    var xs = x.copy()
    req.x = Int(xs.unsafe_ptr())
    req.signals = s
    req.n_times = t
    req.half_nbw = plan.half_nbw
    req.kmax = plan.kmax
    req.sfreq_div = Float32(sfreq) if full else Float32(0)
    req.f_lo = plan.f_lo
    req.nf = plan.nf
    req.output = output
    req.adaptive = adaptive
    var y = List[Float32](length=max(2 * s * plan.kmax * plan.nf, 1), fill=Float32(0))
    var amp = List[Float32](length=max(2 * s * plan.nf, 1), fill=Float32(0))
    var wts = List[Float64](length=plan.kmax, fill=0.0)
    req.y = Int(y.unsafe_ptr())
    req.amp = Int(amp.unsafe_ptr())
    req.weights = Int(wts.unsafe_ptr())
    mt_run_host(req)
    _ = xs^
    return _MtOut(y^, amp^, wts^, req.kk, plan.nf, req.warn)


def _mt(x: List[Float32], s: Int, t: Int, sfreq: Float64, full: Bool, output: Int) raises -> List[Float32]:
    var r = _mt_run(x, s, t, sfreq, 2.0, full, output, False)
    return r.y.copy()


def check_multitaper() raises:
    var s = 3
    var t = 200
    var x = List[Float32](length=s * t, fill=Float32(0))
    var x2 = List[Float32](length=s * t, fill=Float32(0))
    var zero = List[Float32](length=s * t, fill=Float32(0))
    for i in range(s * t):  # a deterministic, irregular signal
        var v = Float32(sin(0.37 * Float64(i)) + 0.25 * cos(1.91 * Float64(i * i % 97)))
        x[i] = v
        x2[i] = v * Float32(2)
    var p = _mt(x, s, t, 100.0, False, 0)
    var p2 = _mt(x2, s, t, 100.0, False, 0)
    var p0 = _mt(zero, s, t, 100.0, False, 0)
    var pf = _mt(x, s, t, 100.0, True, 0)
    for i in range(len(p)):
        require(p2[i] == p[i] * Float32(4), "multitaper: P(2x) != 4 P(x) at " + String(i))
        require(p0[i] == Float32(0), "multitaper: P(0) != 0 at " + String(i))
    var plan = mt_plan(t, 100.0, True, 2.0, 0.0, 1.0e308)
    for i in range(plan.nf):
        require(plan.freqs[i] == Float64(i) * (1.0 / (Float64(t) * (1.0 / 100.0))), "multitaper: frequency " + String(i))
    _ = pf^


def check_ftest() raises:
    var t = 256
    var x = List[Float32](length=t, fill=Float32(0))
    for i in range(t):  # a sinusoid on grid frequency 32 (fs = 1: 0.125 cycles per sample) plus a small ramp
        x[i] = Float32(cos(2.0 * _PI * 32.0 * Float64(i) / Float64(t)) + 0.001 * Float64(i % 7))
    var f = _mt(x, 1, t, 1.0, False, MT_OUTPUT_FTEST)
    var best = 0
    for i in range(len(f)):
        if f[i] > f[best]:
            best = i
    require(best == 32, "F-test: the largest statistic is at bin " + String(best) + ", expected 32")


def _ls(op: Int, x: List[Float64], y: List[Float64], f: List[Float64], unit: Int, norm: Int, floating: Bool,
        freq: Float64) raises -> List[Float64]:
    var r = LsRequest()
    r.op = op
    r.x = Int(x.unsafe_ptr())
    r.y = Int(y.unsafe_ptr())
    r.n = len(x)
    r.unit = unit
    r.norm = norm
    r.floating = floating
    var out_n: Int
    if op == LS_OP_PERIODOGRAM:
        r.freqs = Int(f.unsafe_ptr())
        r.nfreq = len(f)
        out_n = len(f) * (2 if norm == LS_NORM_AMPLITUDE else 1)
    elif op == LS_OP_MODEL:
        r.freq = dw(freq)
        r.t_fit = Int(x.unsafe_ptr())
        r.n_fit = len(x)
        out_n = len(x)
    else:
        r.power = Int(f.unsafe_ptr())
        r.n_power = len(f)
        r.fmax = dw(freq)
        r.method = norm
        out_n = len(f)
    var dst = List[Float64](length=out_n, fill=0.0)
    r.dst = Int(dst.unsafe_ptr())
    ls_run_host(r)
    return dst^


def check_lombscargle() raises:
    var n = 60
    var x = List[Float64]()
    var y = List[Float64]()
    var w0 = 1.3
    for i in range(n):  # irregular times, an exact sinusoid with an offset
        var t = 0.37 * Float64(i) + 0.05 * Float64((i * 7) % 11)
        x.append(t)
        y.append(2.5 * cos(w0 * t) + 0.8)
    var fw: List[Float64] = [w0]
    var p = _ls(LS_OP_PERIODOGRAM, x, y, fw, LS_UNIT_ANGULAR, LS_NORM_NORMALIZE, True, 0.0)
    require(abs(p[0] - 1.0) < 1e-9, "lombscargle: the exact fit's normalized power is " + String(p[0]))
    var a = _ls(LS_OP_PERIODOGRAM, x, y, fw, LS_UNIT_ANGULAR, LS_NORM_AMPLITUDE, True, 0.0)
    require(abs(sqrt(a[0] * a[0] + a[1] * a[1]) - 2.5) < 1e-9, "lombscargle: |amplitude| is not A")
    var fc: List[Float64] = [w0 / (2.0 * _PI), 0.11, 0.5]
    var fa: List[Float64] = [w0, 0.11 * 2.0 * _PI, 0.5 * 2.0 * _PI]
    var pc = _ls(LS_OP_PERIODOGRAM, x, y, fc, LS_UNIT_CYCLES, LS_NORM_NORMALIZE, True, 0.0)
    var pa = _ls(LS_OP_PERIODOGRAM, x, y, fa, LS_UNIT_ANGULAR, LS_NORM_NORMALIZE, True, 0.0)
    for j in range(3):
        require(abs(pc[j] - pa[j]) <= 1e-12 * (abs(pa[j]) + 1e-300) + 1e-14, "lombscargle: cycles != angular at "
                + String(j))
    var m = _ls(LS_OP_MODEL, x, y, fw, LS_UNIT_ANGULAR, 0, True, w0)
    for i in range(n):
        require(abs(m[i] - y[i]) < 1e-9, "lombscargle_model: the exact fit misses y at " + String(i))


def check_fap() raises:
    var n = 40
    var x = List[Float64]()
    for i in range(n):
        x.append(Float64(i) + 0.3 * Float64((i * 5) % 7))
    var z: List[Float64] = [0.0, 0.1, 0.3, 0.6, 1.0]
    var single = _ls(LS_OP_FAP, x, x, z, LS_UNIT_CYCLES, LS_FAP_SINGLE, True, 0.5)
    var baluev = _ls(LS_OP_FAP, x, x, z, LS_UNIT_CYCLES, LS_FAP_BALUEV, True, 0.5)
    require(single[0] == 1.0 and single[4] == 0.0, "FAP: 'single' at 0 and 1")
    for i in range(len(z)):
        require(baluev[i] >= single[i] - 1e-15, "FAP: 'baluev' below 'single' at " + String(i))
        if i > 0:
            require(single[i] <= single[i - 1], "FAP: 'single' not decreasing at " + String(i))


# ---------------------------------------------------------------- audit-new-signal (2026-12-06): the cases the
# first suite did not reach (the adaptive weights, the complex output, the F-test's scale, Lomb-Scargle's weights and
# its tau at the half-angle edges, the false-alarm probability's small tails)


def _signals(s: Int, t: Int, scale: Float32) -> List[Float32]:
    var x = List[Float32](length=s * t, fill=Float32(0))
    for i in range(s * t):  # a deterministic broadband signal with a line
        x[i] = Float32(sin(0.37 * Float64(i)) + 0.25 * cos(1.91 * Float64(i * i % 97))) * scale
    return x^


def check_multitaper_adaptive() raises:
    """Adaptive weights: d_k = sqrt(l_k) P / (l_k P + (1 - l_k) sigma^2) is invariant under x -> 2x (P and sigma^2
    both scale by 4, exactly in binary), so the iterations take the same path and P_adaptive(2x) = 4 P_adaptive(x)
    BIT FOR BIT; one signal and several give the same words for the same signal (the (signal, frequency) units of an
    iteration are independent: the one-signal call runs on every core, the per-signal join is a max)."""
    var s = 3
    var t = 300
    var x = _signals(s, t, Float32(1))
    var x2 = _signals(s, t, Float32(2))
    var a = _mt_run(x, s, t, 100.0, 4.0, False, 0, True)
    var b = _mt_run(x2, s, t, 100.0, 4.0, False, 0, True)
    require(a.kk >= 3, "multitaper adaptive: fewer than 3 tapers kept at NW = 4 (" + String(a.kk) + ")")
    for i in range(s * a.nf):
        require(b.y[i] == a.y[i] * Float32(4), "multitaper adaptive: P(2x) != 4 P(x) at " + String(i))
        require(a.y[i] == a.y[i] and a.y[i] >= Float32(0), "multitaper adaptive: a negative or NaN estimate at "
                + String(i))
    var one = List[Float32](length=t, fill=Float32(0))
    for i in range(t):
        one[i] = x[t + i]
    var c = _mt_run(one, 1, t, 100.0, 4.0, False, 0, True)
    for i in range(a.nf):
        require(c.y[i] == a.y[a.nf + i], "multitaper adaptive: signal 1 alone differs from signal 1 of three at "
                + String(i))


def check_multitaper_complex() raises:
    """output='complex' and the weights reproduce output='power': P(f) = 2 sum_k w_k^2 |c_k(f)|^2 / sum_k w_k^2 with
    c_k MNE's tapered spectra (the DC / Nyquist words already divided by sqrt(2)) and w_k = sqrt(lambda_k) (float32
    words on both sides: 1e-5 relative)."""
    var s = 2
    var t = 128
    var x = _signals(s, t, Float32(1))
    var p = _mt_run(x, s, t, 64.0, 3.0, False, 0, False)
    var c = _mt_run(x, s, t, 64.0, 3.0, False, 1, False)
    require(c.kk == p.kk and c.kk >= 2, "multitaper complex: the kept tapers differ")
    var den = 0.0
    for k in range(c.kk):
        den += c.weights[k] * c.weights[k]
    for sig in range(s):
        for f in range(c.nf):
            var num = 0.0
            for k in range(c.kk):
                var at = 2 * ((sig * c.kk + k) * c.nf + f)
                var re = Float64(c.y[at])
                var im = Float64(c.y[at + 1])
                num += c.weights[k] * c.weights[k] * (re * re + im * im)
            var want = Float64(p.y[sig * p.nf + f])
            var got = 2.0 * num / den
            require(abs(got - want) <= 1e-5 * abs(want) + 1e-12, "multitaper complex: power differs at ("
                    + String(sig) + ", " + String(f) + "): " + String(got) + " vs " + String(want))


def check_ftest_scale() raises:
    """The F statistic is a ratio of sums of squares: F(2x) = F(x) BIT FOR BIT, and the line's amplitude doubles
    exactly."""
    var t = 256
    var x = List[Float32](length=t, fill=Float32(0))
    var x2 = List[Float32](length=t, fill=Float32(0))
    for i in range(t):
        var v = Float32(cos(2.0 * _PI * 32.0 * Float64(i) / Float64(t)) + 0.3 * sin(0.77 * Float64(i * i % 89)))
        x[i] = v
        x2[i] = v * Float32(2)
    var a = _mt_run(x, 1, t, 1.0, 4.0, False, MT_OUTPUT_FTEST, False)
    var b = _mt_run(x2, 1, t, 1.0, 4.0, False, MT_OUTPUT_FTEST, False)
    for i in range(a.nf):
        require(a.y[i] == b.y[i], "F-test: F(2x) != F(x) at " + String(i))
        require(b.amp[2 * i] == a.amp[2 * i] * Float32(2) and b.amp[2 * i + 1] == a.amp[2 * i + 1] * Float32(2),
                "F-test: the amplitude of 2x is not twice at " + String(i))


def _ls_reference(x: List[Float64], y: List[Float64], w_in: List[Float64], freq: Float64) -> Float64:
    """scipy.signal.lombscargle(x, y, [freq], normalize=True, weights=w_in, floating_mean=True), statement for
    statement in std float64 (atan2 and cos(w t - tau) as SciPy writes them): the suite's independent reference."""
    var n = len(x)
    var sw = 0.0
    for i in range(n):
        sw += w_in[i]
    var cc = 0.0
    var cs = 0.0
    var c1 = 0.0
    var s1 = 0.0
    var big_y = 0.0
    var yy = 0.0
    for i in range(n):
        var wi = w_in[i] / sw
        var c = cos(freq * x[i])
        var s = sin(freq * x[i])
        cc += wi * c * c
        cs += wi * c * s
        c1 += wi * c
        s1 += wi * s
        big_y += wi * y[i]
        yy += wi * y[i] * y[i]
    var ss = 1.0 - cc
    cc -= c1 * c1
    ss -= s1 * s1
    cs -= c1 * s1
    var tau = 0.5 * atan2(2.0 * cs, cc - ss)
    var yc = 0.0
    var ys = 0.0
    var c2 = 0.0
    var cct = 0.0
    var s2 = 0.0
    for i in range(n):
        var wi = w_in[i] / sw
        var c = cos(freq * x[i] - tau)
        var s = sin(freq * x[i] - tau)
        yc += wi * y[i] * c
        ys += wi * y[i] * s
        cct += wi * c * c
        c2 += wi * c
        s2 += wi * s
    var sst = 1.0 - cct
    yc -= big_y * c2
    ys -= big_y * s2
    cct -= c2 * c2
    sst -= s2 * s2
    yy -= big_y * big_y
    return (yc * yc / cct + ys * ys / sst) / yy


def _ls_w(x: List[Float64], y: List[Float64], w: List[Float64], f: List[Float64]) raises -> List[Float64]:
    """lombscargle(..., normalize=True, weights=w, floating_mean=True), angular, on the host column."""
    var r = LsRequest()
    r.op = LS_OP_PERIODOGRAM
    r.x = Int(x.unsafe_ptr())
    r.y = Int(y.unsafe_ptr())
    r.weights = Int(w.unsafe_ptr()) if len(w) > 0 else 0
    r.n = len(x)
    r.unit = LS_UNIT_ANGULAR
    r.norm = LS_NORM_NORMALIZE
    r.floating = True
    r.freqs = Int(f.unsafe_ptr())
    r.nfreq = len(f)
    var dst = List[Float64](length=len(f), fill=0.0)
    r.dst = Int(dst.unsafe_ptr())
    ls_run_host(r)
    return dst^


def check_lombscargle_weights_and_tau() raises:
    """Weights: all 2.0 is no weights BIT FOR BIT (2 x (1 / 2n) = 1 / n exactly); zero-weight observations change
    nothing (to 1e-12); random weights match the std-float64 statement-for-statement reference `_ls_reference` to
    1e-9. Evenly spaced times put 2 tau near +-pi over a sweep up to the Nyquist rate (the half-angle branch that
    once lost half the digits of cos tau): the reference to 1e-9 there too."""
    var n = 48
    var x = List[Float64]()
    var y = List[Float64]()
    var two = List[Float64]()
    var rw = List[Float64]()
    var unweighted = List[Float64]()
    for i in range(n):
        var t = 0.41 * Float64(i) + 0.07 * Float64((i * 5) % 9)
        x.append(t)
        y.append(1.3 * sin(0.9 * t + 0.2) + 0.4 + 0.05 * Float64((i * 11) % 7))
        two.append(2.0)
        rw.append(0.5 + Float64((i * 13) % 10) / 7.0)
    var f = List[Float64]()
    for j in range(40):
        f.append(0.05 + 0.1 * Float64(j))
    var p0 = _ls_w(x, y, unweighted, f)
    var p2 = _ls_w(x, y, two, f)
    for j in range(len(f)):
        require(p0[j] == p2[j], "lombscargle: weights all 2 differ from no weights at " + String(j))
    # zero-weight observations appended
    var xz = x.copy()
    var yz = y.copy()
    var wz = List[Float64]()
    for i in range(n):
        wz.append(1.0)
    for i in range(5):
        xz.append(3.3 + 1.1 * Float64(i))
        yz.append(100.0 * Float64(i + 1))
        wz.append(0.0)
    var pz = _ls_w(xz, yz, wz, f)
    for j in range(len(f)):
        require(abs(pz[j] - p0[j]) <= 1e-12, "lombscargle: zero-weight observations change the power at "
                + String(j))
    var pr = _ls_w(x, y, rw, f)
    for j in range(len(f)):
        var want = _ls_reference(x, y, rw, f[j])
        require(abs(pr[j] - want) <= 1e-9 * abs(want) + 1e-13, "lombscargle: weighted power differs from the "
                + "reference at " + String(j) + ": " + String(pr[j]) + " vs " + String(want))
    # even sampling: tau's half-angle edges
    var xe = List[Float64]()
    var ye = List[Float64]()
    var ones = List[Float64]()
    for i in range(64):
        xe.append(0.5 * Float64(i))
        ye.append(cos(1.7 * 0.5 * Float64(i)) + 0.1 * Float64((i * 7) % 5))
        ones.append(1.0)
    var fe = List[Float64]()
    for j in range(200):
        fe.append(0.05 + (2.0 * _PI - 0.1) * Float64(j) / 199.0)
    var pe = _ls_w(xe, ye, ones, fe)
    for j in range(len(fe)):
        var want = _ls_reference(xe, ye, ones, fe[j])
        require(abs(pe[j] - want) <= 1e-9 * abs(want) + 1e-13, "lombscargle: even sampling differs from the "
                + "reference at w = " + String(fe[j]) + ": " + String(pe[j]) + " vs " + String(want))


def _ref_log1p(x: Float64) -> Float64:
    """log(1 + x) to a few ulps (Goldberg: log(u) x / (u - 1), u = 1 + x rounded; Cephes log)."""
    var u = 1.0 + x
    if u == 1.0:
        return x
    return portable_log64(u) * (x / (u - 1.0))


def _ref_expm1(x: Float64) -> Float64:
    """exp(x) - 1 to a few ulps (Kahan: (u - 1) x / log(u), u = exp(x); Cephes exp and log)."""
    var u = portable_exp64(x)
    if u == 1.0:
        return x
    if u - 1.0 == -1.0:
        return -1.0
    return (u - 1.0) * (x / portable_log64(u))


def _ref_pow(x: Float64, p: Float64) -> Float64:
    """x^p for x > 0 as exp(p log x): |p log x| ulps (~1e-15 relative here; Cephes exp and log)."""
    return portable_exp64(p * portable_log64(x))


def check_fap_tails() raises:
    """'naive' and 'baluev' in their small tails against astropy's formulas evaluated in std float64 (-expm1(N_eff
    log1p(-fap_s)); -expm1(-tau) + fap_s exp(-tau)): 1e-12 relative, down to fap ~ 1e-14. native-fix2 (2026-12-08):
    the reference's exp / log1p / expm1 / pow are built here on checks/numerics.mojo's Cephes `portable_exp64` /
    `portable_log64` (`_ref_log1p`, `_ref_expm1`, `_ref_pow`), not the std functions: the std chain gave 'naive' at
    z = 0.3 as 0.007721113315665794, 4.2e-12 off the value worked by hand to ~1e-14 relative (the Taylor series of
    e^-0.1652359... and of 1 - e^-b, b = -201.4 log1p(-0.7^28.5)): 0.0077211133156984, which the kernel returned
    (0.00772111331569837) and which anchors the check below independently of every exp and log here. (The same
    std-exp error showed in survx's check, 4.4e-14 at e^-0.7.)"""
    var n = 60
    var x = List[Float64]()
    for i in range(n):
        x.append(Float64(i) * 1.7 + 0.2 * Float64((i * 3) % 5))
    var z: List[Float64] = [0.3, 0.5, 0.7, 0.8]
    var naive = _ls(LS_OP_FAP, x, x, z, LS_UNIT_CYCLES, LS_FAP_NAIVE, True, 2.0)
    var baluev = _ls(LS_OP_FAP, x, x, z, LS_UNIT_CYCLES, LS_FAP_BALUEV, True, 2.0)
    var mean = 0.0
    for i in range(n):
        mean += x[i]
    mean /= Float64(n)
    var var_t = 0.0
    for i in range(n):
        var_t += (x[i] - mean) * (x[i] - mean)
    var_t /= Float64(n)
    var nh = Float64(n - 1)
    var nk = Float64(n - 3)
    var w_eff = 2.0 * sqrt(4.0 * _PI * var_t)
    var n_eff = 2.0 * (x[n - 1] - x[0])
    var gam = sqrt(2.0 / nh) * portable_exp64(lgamma(nh / 2.0) - lgamma((nh - 1.0) / 2.0))
    require(abs(naive[0] - 0.0077211133156984) <= 1e-12 * 0.0077211133156984, "FAP: 'naive' at z = 0.3 against the "
            + "value worked by hand: " + String(naive[0]))
    for i in range(len(z)):
        var fap_s = _ref_pow(1.0 - z[i], 0.5 * nk)
        var want_naive = -_ref_expm1(n_eff * _ref_log1p(-fap_s))
        var tau = gam * w_eff * _ref_pow(1.0 - z[i], 0.5 * (nk - 1.0)) * sqrt(0.5 * nh * z[i])
        var want_baluev = -_ref_expm1(-tau) + fap_s * portable_exp64(-tau)
        require(abs(naive[i] - want_naive) <= 1e-12 * want_naive, "FAP: 'naive' at z = " + String(z[i]) + ": "
                + String(naive[i]) + " vs " + String(want_naive))
        require(abs(baluev[i] - want_baluev) <= 1e-12 * want_baluev, "FAP: 'baluev' at z = " + String(z[i]) + ": "
                + String(baluev[i]) + " vs " + String(want_baluev))


def run_checks() raises:
    check_dpss()
    check_get_window_dpss()
    check_multitaper()
    check_ftest()
    check_lombscargle()
    check_fap()
    check_multitaper_adaptive()
    check_multitaper_complex()
    check_ftest_scale()
    check_lombscargle_weights_and_tau()
    check_fap_tails()
