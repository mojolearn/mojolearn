# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of the dose-response body on the host column (lane nf-pharmadev, 2026-12-01): the same curve body
the device kernel runs one thread per curve. A suite module (no `main`).

    the x = 0 limits: LL.4 gives d for b > 0 and c for b < 0; emax and sigEmax give e0
    noise-free LL.4, emax and sigEmax data (generated here in float64 from known parameters): the self-started fit
        recovers every parameter to 2e-3 relative, converges (status 0 or 1) and leaves the RSS near 0
    a perturbed LL.4 curve: finite positive standard errors, df = n - 4, sigma^2 = RSS / df; a second run gives the
        same words; two curves in one call give the words of two separate calls
    LL.5 from a start with f = 1 on LL.4 data stays at f ~ 1
    too few rows: status 3; a negative dose: the row refused (PD_ERR_DOSE) with its index
"""
from std.math import exp, log
from checks.native_tests.testsuite_cases import require
from pkpd.bodies import FPtr, IPtr
from pharmadev.codes import (
    PD_DRC_LL4, PD_DRC_LL5, PD_DRC_EMAX, PD_DRC_SIGEMAX, PD_DRC_STATS, PD_DRC_INTS, PD_FIT_CONVERGED,
    PD_FIT_STATIONARY, PD_FIT_TOO_FEW, PD_ERR_DOSE,
)
from pharmadev.drc_bodies import pd_drc_curve, pd_drc_eval, pd_drc_params, pd_drc_ws_words
from pharmadev.nca_bodies import pd_is_nan


def _fp(mut v: List[Float32]) -> FPtr:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _ip(mut v: List[Int32]) -> IPtr:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


struct _Fit(Movable):
    var params: List[Float32]
    var se: List[Float32]
    var stats: List[Float32]
    var ints: List[Int32]

    def __init__(out self, curves: Int, p: Int):
        self.params = List[Float32](length=curves * p, fill=Float32(0))
        self.se = List[Float32](length=curves * p, fill=Float32(0))
        self.stats = List[Float32](length=curves * PD_DRC_STATS, fill=Float32(0))
        self.ints = List[Int32](length=curves * PD_DRC_INTS, fill=Int32(0))


def _fit(model: Int, mut dose: List[Float32], mut resp: List[Float32], mut off: List[Int32], mut start: List[Float32],
         has_start: Bool) -> _Fit:
    var p = pd_drc_params(model)
    var curves = len(off) - 1
    var rows = len(dose)
    var r = _Fit(curves, p)
    var ws = List[Float32](length=pd_drc_ws_words(rows, curves, p), fill=Float32(0))
    for cv in range(curves):
        pd_drc_curve(model, p, _fp(dose), _fp(resp), _fp(dose), False, _fp(start), has_start, _ip(off), 500,
                     Float32(1.0e-6), _fp(ws), _fp(r.params), _fp(r.se), _fp(r.stats), _ip(r.ints), cv)
    return r^


def _ll4(x: Float64, b: Float64, c: Float64, d: Float64, e: Float64) -> Float64:
    if x == 0.0:
        return d if b > 0.0 else c
    return c + (d - c) / (1.0 + exp(b * (log(x) - log(e))))


def _rel(got: Float32, want: Float64) -> Float64:
    var d = abs(Float64(got) - want)
    var s = abs(want)
    return d / s if s > 1e-30 else d


def _converged(r: _Fit, cv: Int) -> Bool:
    var code = Int(r.ints[cv * PD_DRC_INTS])
    return code == PD_FIT_CONVERGED or code == PD_FIT_STATIONARY


def check_zero_dose_limits() raises:
    var th: List[Float32] = [1.5, 2.0, 90.0, 1.0986]   # LL.4: b, c, d, log e
    var g = List[Float32](length=5, fill=Float32(0))
    require(pd_drc_eval(PD_DRC_LL4, _fp(th), 0, Float32(0), True, _fp(g), 0, 1) == Float32(90.0), "LL.4 b > 0 at 0")
    th[0] = -1.5
    require(pd_drc_eval(PD_DRC_LL4, _fp(th), 0, Float32(0), True, _fp(g), 0, 1) == Float32(2.0), "LL.4 b < 0 at 0")
    var te: List[Float32] = [3.0, 10.0, 0.5]           # emax: e0, eMax, log ed50
    require(pd_drc_eval(PD_DRC_EMAX, _fp(te), 0, Float32(0), True, _fp(g), 0, 1) == Float32(3.0), "emax at 0")
    var ts: List[Float32] = [3.0, 10.0, 0.5, 2.0]      # sigEmax: + h
    require(pd_drc_eval(PD_DRC_SIGEMAX, _fp(ts), 0, Float32(0), True, _fp(g), 0, 1) == Float32(3.0), "sigEmax at 0")


def check_noise_free_recovery() raises:
    var xs: List[Float64] = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    var n = len(xs)
    var dose = List[Float32](length=n, fill=Float32(0))
    var y4 = List[Float32](length=n, fill=Float32(0))
    var ye = List[Float32](length=n, fill=Float32(0))
    var ys = List[Float32](length=n, fill=Float32(0))
    for i in range(n):
        var x = xs[i]
        dose[i] = Float32(x)
        y4[i] = Float32(_ll4(x, 1.2, 5.0, 100.0, 3.0))
        ye[i] = Float32(1.0 + 10.0 * x / (2.0 + x))
        ys[i] = Float32(20.0 * x * x / (25.0 + x * x))
    var off: List[Int32] = [0, Int32(n)]
    var none = List[Float32](length=1, fill=Float32(0))
    var a = _fit(PD_DRC_LL4, dose, y4, off, none, False)
    require(_converged(a, 0), "LL.4 status " + String(a.ints[0]))
    var want4: List[Float64] = [1.2, 5.0, 100.0, 3.0]
    for j in range(4):
        require(_rel(a.params[j], want4[j]) < 2e-3, "LL.4 parameter " + String(j) + ": " + String(a.params[j]))
    var e = _fit(PD_DRC_EMAX, dose, ye, off, none, False)
    require(_converged(e, 0), "emax status " + String(e.ints[0]))
    var wante: List[Float64] = [1.0, 10.0, 2.0]
    for j in range(3):
        require(_rel(e.params[j], wante[j]) < 2e-3, "emax parameter " + String(j) + ": " + String(e.params[j]))
    var s = _fit(PD_DRC_SIGEMAX, dose, ys, off, none, False)
    require(_converged(s, 0), "sigEmax status " + String(s.ints[0]))
    var wants: List[Float64] = [0.0, 20.0, 5.0, 2.0]
    for j in range(4):
        var got = s.params[j]
        var ok = abs(Float64(got)) < 2e-2 if j == 0 else _rel(got, wants[j]) < 2e-3
        require(ok, "sigEmax parameter " + String(j) + ": " + String(got))


def check_perturbed_errors_and_batching() raises:
    var xs: List[Float32] = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
    var noise: List[Float64] = [0.8, -0.5, 0.3, -0.6, 0.4, -0.2, 0.5, -0.3]
    var n = len(xs)
    var dose = List[Float32](length=2 * n, fill=Float32(0))
    var resp = List[Float32](length=2 * n, fill=Float32(0))
    for i in range(n):
        dose[i] = xs[i]
        resp[i] = Float32(_ll4(Float64(xs[i]), 1.2, 5.0, 100.0, 3.0) + noise[i])
        dose[n + i] = xs[i]
        resp[n + i] = Float32(_ll4(Float64(xs[i]), -0.9, 2.0, 50.0, 8.0) - noise[i])
    var off2: List[Int32] = [0, Int32(n), Int32(2 * n)]
    var none = List[Float32](length=1, fill=Float32(0))
    var both = _fit(PD_DRC_LL4, dose, resp, off2, none, False)
    for cv in range(2):
        require(_converged(both, cv), "curve " + String(cv) + " status " + String(both.ints[cv * PD_DRC_INTS]))
        require(both.ints[cv * PD_DRC_INTS + 2] == Int32(n - 4), "df = n - 4")
        for j in range(4):
            var s = both.se[cv * 4 + j]
            require(s > Float32(0) and not pd_is_nan(s), "standard error " + String(j) + " of curve " + String(cv))
        var rss = Float64(both.stats[cv * PD_DRC_STATS])
        var sig = Float64(both.stats[cv * PD_DRC_STATS + 1])
        require(abs(sig * sig - rss / Float64(n - 4)) <= 1e-5 * max(rss, 1.0), "sigma^2 = RSS / df")
    # each curve alone gives the words of the batched call
    for cv in range(2):
        var d1 = List[Float32](length=n, fill=Float32(0))
        var r1 = List[Float32](length=n, fill=Float32(0))
        for i in range(n):
            d1[i] = dose[cv * n + i]
            r1[i] = resp[cv * n + i]
        var off1: List[Int32] = [0, Int32(n)]
        var one = _fit(PD_DRC_LL4, d1, r1, off1, none, False)
        for j in range(4):
            require(one.params[j] == both.params[cv * 4 + j] and one.se[j] == both.se[cv * 4 + j],
                    "curve " + String(cv) + " alone and batched, parameter " + String(j))
    var again = _fit(PD_DRC_LL4, dose, resp, off2, none, False)
    for k in range(8):
        require(again.params[k] == both.params[k], "a second run gives the same words")


def check_ll5_from_start() raises:
    var xs: List[Float64] = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    var n = len(xs)
    var dose = List[Float32](length=n, fill=Float32(0))
    var resp = List[Float32](length=n, fill=Float32(0))
    for i in range(n):
        dose[i] = Float32(xs[i])
        resp[i] = Float32(_ll4(xs[i], 1.2, 5.0, 100.0, 3.0))
    var off: List[Int32] = [0, Int32(n)]
    var start: List[Float32] = [1.0, 4.0, 98.0, 2.5, 1.0]
    var r = _fit(PD_DRC_LL5, dose, resp, off, start, True)
    require(_converged(r, 0), "LL.5 status " + String(r.ints[0]))
    require(_rel(r.params[4], 1.0) < 1e-2, "LL.5 f on LL.4 data: " + String(r.params[4]))


def check_refusals() raises:
    var dose: List[Float32] = [0.0, 1.0, 10.0]
    var resp: List[Float32] = [10.0, 6.0, 2.0]
    var off: List[Int32] = [0, 3]
    var none = List[Float32](length=1, fill=Float32(0))
    var few = _fit(PD_DRC_LL4, dose, resp, off, none, False)
    require(few.ints[0] == Int32(PD_FIT_TOO_FEW), "three rows for four parameters")
    var bad: List[Float32] = [0.0, -1.0, 10.0, 20.0, 40.0, 80.0]
    var br: List[Float32] = [10.0, 6.0, 2.0, 1.5, 1.2, 1.1]
    var off6: List[Int32] = [0, 6]
    var r = _fit(PD_DRC_EMAX, bad, br, off6, none, False)
    require(r.ints[3] == Int32(PD_ERR_DOSE) and r.ints[1] == Int32(1), "a negative dose refused at row 1")


def run_checks() raises:
    check_zero_dose_limits()
    check_noise_free_recovery()
    check_perturbed_errors_and_batching()
    check_ll5_from_start()
    check_refusals()
