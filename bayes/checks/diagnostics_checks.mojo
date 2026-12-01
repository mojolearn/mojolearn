# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of the convergence diagnostics (lane nf-mcmc, 2026-12-01; the word body and its device column lane
cov-nf-c-gpu-bayesbe, 2026-12-01; bayes/diagnostics.mojo, bayes/diag_device.mojo). Suite body only (`run_checks`);
the TestSuite entry is checks/native_tests/bayes_check.mojo. Hand-worked values, no external oracle:

    R-hat           two identical chains [0, 1, 2, 3]: identity sqrt(3/4); split sqrt((8/3 / (1/2) + 1) / 2)
    quantile        NumPy's linear rule on [1, 2, 3, 4]: q 0.05 -> 1.15, q 0.5 -> 2.5
    z-scale ties    tied values share one average rank, so one z
    sort            the heap sort of keys orders negative, zero (-0 as +0) and positive words
    ESS             independent draws (the check's own LCG): bulk ESS within (0.6, 1.4) of the draws; an AR(1)
                    chain with coefficient 0.9: mean ESS below a fifth of the draws (the theory: (1 - 0.9)/(1 + 0.9))
    MCSE            mean = sd / sqrt(ESS mean), as defined
    device column   (GPU builds) every diagnostic and the summary of a (4, 64, 5) array: the device words equal
                    the host words, bit for bit
"""
from std.math import sqrt
from std.memory import bitcast
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from core.d64_words import dw, dv
from bayes.common import U64P
from bayes.diagnostics import (
    diag_stride, diag_run, rhat_method, ess_method, mcse_method, quantile_sorted, sort_keys, z_scale, split_chains,
    RHAT_IDENTITY, RHAT_SPLIT, RHAT_RANK, ESS_BULK, ESS_MEAN, ESS_TAIL, MCSE_MEAN, DIAG_RHAT, DIAG_ESS, DIAG_MCSE,
    DIAG_SUMMARY, SUM_COUNT,
)
from bayes.diag_device import diag_run_device


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


struct _Lcg(Movable):
    """The check's own seeded stream (a 64-bit LCG): the same words on every box."""
    var s: UInt64

    def __init__(out self, seed: UInt64):
        self.s = seed

    def unit(mut self) -> Float64:
        self.s = self.s * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        return (Float64(Int(self.s >> 11)) + 0.5) / 9007199254740992.0


struct _Ws(Movable):
    """One series' workspace with the draws (m, n) in its X."""
    var w: List[UInt64]
    var m: Int
    var n: Int

    def __init__(out self, v: List[Float64], m: Int, n: Int):
        self.w = List[UInt64](length=diag_stride(m, n), fill=UInt64(0))
        self.m = m
        self.n = n
        for i in range(m * n):
            self.w[i] = dw(v[i])

    def p(mut self) -> U64P:
        return self.w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _words(v: List[Float64]) -> List[UInt64]:
    var r = List[UInt64](length=len(v), fill=UInt64(0))
    for i in range(len(v)):
        r[i] = dw(v[i])
    return r^


def check_rhat() raises:
    var v: List[Float64] = [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0]
    var x = _Ws(v, 2, 4)
    require(_near(dv(rhat_method(x.p(), 2, 4, RHAT_IDENTITY)), sqrt(0.75), 1e-14), "rhat identity")
    require(_near(dv(rhat_method(x.p(), 2, 4, RHAT_SPLIT)), sqrt((8.0 / 3.0 / 0.5 + 1.0) / 2.0), 1e-14), "rhat split")
    var sp = List[UInt64](length=8, fill=UInt64(0))
    var src = _words(v)
    split_chains(src.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 2, 4,
                 sp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
    require(dv(sp[0]) == 0.0 and dv(sp[4]) == 2.0 and dv(sp[7]) == 3.0, "split order")


def check_quantile_sort_and_ranks() raises:
    var sv: List[Float64] = [4.0, 1.0, 3.0, 2.0]
    var s = _words(sv)
    var keys = List[UInt64](length=4, fill=UInt64(0))
    var kp = keys.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    sort_keys(s.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 4, kp)
    require(_near(dv(quantile_sorted(kp, 4, dw(0.05))), 1.15, 1e-14), "quantile 0.05")
    require(dv(quantile_sorted(kp, 4, dw(0.5))) == 2.5, "quantile 0.5")
    var mv: List[Float64] = [0.5, -2.0, -0.0, 3.0, 0.0, -0.25]
    var mixed = _words(mv)
    var mk = List[UInt64](length=6, fill=UInt64(0))
    var mkp = mk.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    sort_keys(mixed.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 6, mkp)
    require(dv(quantile_sorted(mkp, 6, dw(0.0))) == -2.0 and dv(quantile_sorted(mkp, 6, dw(1.0))) == 3.0,
            "sort: ends")
    require(dv(quantile_sorted(mkp, 6, dw(0.4))) == 0.0, "sort: -0 and +0 one value")
    var tv: List[Float64] = [1.0, 1.0, 2.0, 5.0]
    var t = _words(tv)
    var z = List[UInt64](length=4, fill=UInt64(0))
    var ks = List[UInt64](length=4, fill=UInt64(0))
    z_scale(t.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 4, ks.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            z.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
    require(z[0] == z[1] and dv(z[1]) < dv(z[2]) and dv(z[2]) < dv(z[3]), "z-scale: ties share a rank")


def check_ess() raises:
    var rng = _Lcg(UInt64(20261201))
    var m = 4
    var n = 1000
    var iid = List[Float64](length=m * n, fill=0.0)
    for i in range(m * n):
        iid[i] = rng.unit()
    var xi = _Ws(iid, m, n)
    var bulk = dv(ess_method(xi.p(), m, n, ESS_BULK, False))
    require(bulk > 0.6 * Float64(m * n) and bulk < 1.4 * Float64(m * n), "ess bulk of independent draws: "
            + String(bulk))
    var tail = dv(ess_method(xi.p(), m, n, ESS_TAIL, False))
    require(tail > 0.5 * Float64(m * n), "ess tail of independent draws: " + String(tail))
    require(dv(rhat_method(xi.p(), m, n, RHAT_RANK)) < 1.01, "rhat of independent draws")
    var ar = List[Float64](length=m * n, fill=0.0)
    for c in range(m):
        var prev = 0.0
        for i in range(n):
            prev = 0.9 * prev + (rng.unit() - 0.5)
            ar[c * n + i] = prev
    var xa = _Ws(ar, m, n)
    var mean_ess = dv(ess_method(xa.p(), m, n, ESS_MEAN, False))
    require(mean_ess < Float64(m * n) / 5.0, "ess of an AR(1) chain: " + String(mean_ess))
    var sd = 0.0
    var mu = 0.0
    for i in range(m * n):
        mu += ar[i]
    mu /= Float64(m * n)
    for i in range(m * n):
        sd += (ar[i] - mu) * (ar[i] - mu)
    sd = sqrt(sd / Float64(m * n - 1))
    require(_near(dv(mcse_method(xa.p(), m, n, MCSE_MEAN)), sd / sqrt(mean_ess), 1e-12),
            "mcse mean = sd / sqrt(ess mean)")


def _same(which: Int, method: Int, relative: Bool, addr: Int, m: Int, n: Int, k: Int, what: String) raises:
    """The device column's words equal the host column's, every parameter."""
    var width = SUM_COUNT if which < 0 else 1
    var host = List[UInt64](length=k * width, fill=UInt64(0))
    var dev = List[UInt64](length=k * width, fill=UInt64(1))
    diag_run(which, method, relative, addr, m, n, k, Int(host.unsafe_ptr()))
    diag_run_device(which, method, relative, addr, m, n, k, Int(dev.unsafe_ptr()))
    for i in range(k * width):
        require(dev[i] == host[i], what + ": device vs host word " + String(i))


def check_device_column() raises:
    comptime if not CPU_COLUMN_BUILD:
        var rng = _Lcg(UInt64(7))
        var m = 4
        var n = 64
        var k = 5
        var v = List[Float64](length=m * n * k, fill=0.0)
        for i in range(m * n * k):
            v[i] = rng.unit() + 0.01 * Float64(i // k)
        v[3] = v[8]  # a tie: parameter 3's first draw equals its second
        var addr = Int(v.unsafe_ptr())
        for method in range(5):  # small-loop(the R-hat methods)
            _same(DIAG_RHAT, method, False, addr, m, n, k, "rhat " + String(method))
        for method in range(6):  # small-loop(the ESS methods)
            _same(DIAG_ESS, method, method == 2, addr, m, n, k, "ess " + String(method))
        for method in range(2):  # small-loop(the MCSE methods)
            _same(DIAG_MCSE, method, False, addr, m, n, k, "mcse " + String(method))
        _same(DIAG_SUMMARY, 0, False, addr, m, n, k, "summary")
        _ = len(v)


def run_checks() raises:
    check_rhat()
    check_quantile_sort_and_ranks()
    check_ess()
    check_device_column()
    print("bayes diagnostics: all checks passed")
