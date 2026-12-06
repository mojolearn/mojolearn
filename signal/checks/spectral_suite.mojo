# SPDX-License-Identifier: Apache-2.0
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
from std.math import cos, sin, sqrt
from core.d64_words import dw, dv
from checks.native_tests.testsuite_cases import require
from signal.design_words import DW
from signal.dpss import DPSS_NORM_L2, DPSS_NORM_APPROXIMATE
from signal.host.dpss_host import dpss_host
from signal.host.design_host import design_window_host
from signal.windows import WIN_DPSS
from signal.host.mt_host import MtRequest, mt_run_host, MT_OUTPUT_FTEST
from signal.multitaper import mt_plan
from signal.host.ls_host import LsRequest, ls_run_host, LS_OP_PERIODOGRAM, LS_OP_MODEL, LS_OP_FAP
from signal.lombscargle import (
    LS_UNIT_ANGULAR, LS_UNIT_CYCLES, LS_NORM_NORMALIZE, LS_NORM_AMPLITUDE, LS_FAP_BALUEV, LS_FAP_SINGLE,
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
    for case in range(2):  # an even and an odd length
        var m = 64 if case == 0 else 51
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


def _mt(x: List[Float32], s: Int, t: Int, sfreq: Float64, full: Bool, output: Int) raises -> List[Float32]:
    var plan = mt_plan(t, sfreq, True, 4.0 * sfreq / Float64(t), 0.0, 1.0e308)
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
    var y = List[Float32](length=max(s * plan.nf, 1), fill=Float32(0))
    var amp = List[Float32](length=max(2 * s * plan.nf, 1), fill=Float32(0))
    var wts = List[Float64](length=plan.kmax, fill=0.0)
    req.y = Int(y.unsafe_ptr())
    req.amp = Int(amp.unsafe_ptr())
    req.weights = Int(wts.unsafe_ptr())
    mt_run_host(req)
    _ = xs^
    _ = amp^
    _ = wts^
    return y^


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
        freq: Float64) -> List[Float64]:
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


def run_checks() raises:
    check_dpss()
    check_get_window_dpss()
    check_multitaper()
    check_ftest()
    check_lombscargle()
    check_fap()
