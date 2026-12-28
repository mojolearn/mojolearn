# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
    ESS prob        (ArviZ 1.3's `prob`) tail with none is the (1 - 0.89, 0.89) pair; one p is sorted (p, 1 - p), so
                    p and 1 - p give the same words; quantile with none is 0.89; z_scale is bulk; out-of-range,
                    misplaced and missing probs refuse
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
    RHAT_IDENTITY, RHAT_SPLIT, RHAT_RANK, ESS_BULK, ESS_MEAN, ESS_TAIL, ESS_QUANTILE, ESS_LOCAL, ESS_Z_SCALE,
    ESS_PROB_NONE, ESS_PROB_ONE, ESS_PROB_PAIR, ESS_CI_LOW, ESS_CI_HIGH, MCSE_MEAN, MCSE_QUANTILE, DIAG_RHAT, DIAG_ESS, DIAG_MCSE,
    DIAG_SUMMARY, SUM_COUNT, ess_prob_words,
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
    _ = len(src)  # read through its recast pointer by the split (lane w697: was last named inside the call)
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
    # lane w697: the sorts and the quantiles read these through recast pointers; each was last named where its pointer
    # was taken, so it could be freed before the read
    _ = len(s)
    _ = len(keys)
    _ = len(mixed)
    _ = len(mk)
    _ = len(t)
    _ = len(ks)


def check_ess() raises:
    var rng = _Lcg(UInt64(20261201))
    var m = 4
    var n = 1000
    var iid = List[Float64](length=m * n, fill=0.0)
    for i in range(m * n):
        iid[i] = rng.unit()
    var xi = _Ws(iid, m, n)
    var bulk = dv(ess_method(xi.p(), m, n, ESS_BULK, False, UInt64(0), UInt64(0)))
    require(bulk > 0.6 * Float64(m * n) and bulk < 1.4 * Float64(m * n), "ess bulk of independent draws: "
            + String(bulk))
    require(ess_method(xi.p(), m, n, ESS_Z_SCALE, False, UInt64(0), UInt64(0)) == dw(bulk), "ess z_scale is bulk")
    var tail = dv(ess_method(xi.p(), m, n, ESS_TAIL, False, ESS_CI_LOW, ESS_CI_HIGH))
    require(tail > 0.5 * Float64(m * n), "ess tail of independent draws: " + String(tail))
    require(dv(rhat_method(xi.p(), m, n, RHAT_RANK)) < 1.01, "rhat of independent draws")
    var ar = List[Float64](length=m * n, fill=0.0)
    for c in range(m):
        var prev = 0.0
        for i in range(n):
            prev = 0.9 * prev + (rng.unit() - 0.5)
            ar[c * n + i] = prev
    var xa = _Ws(ar, m, n)
    var mean_ess = dv(ess_method(xa.p(), m, n, ESS_MEAN, False, UInt64(0), UInt64(0)))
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


def _refuses(method: Int, given: Int, a: Float64, b: Float64, what: String) raises:
    var refused = False
    try:
        _ = ess_prob_words(method, given, a, b)
    except:
        refused = True
    require(refused, "ess prob refuses " + what)


def check_ess_prob() raises:
    """`ess_prob_words`, ArviZ 1.3's reading of `prob` (bayes/diagnostics.mojo docstring)."""
    var d = ess_prob_words(ESS_TAIL, ESS_PROB_NONE, 0.0, 0.0)
    require(d[0] == ESS_CI_LOW and d[1] == ESS_CI_HIGH, "tail default: (1 - 0.89, 0.89)")
    # The wants in float64 arithmetic, as ArviZ's Python computes 1 - p: a Mojo `1.0 - 0.89` of two literals is a
    # FloatLiteral folded exactly to 0.11, one word above float64's 1 - 0.89 = 0.10999999999999999 (nfix, 2026-12-06:
    # the Linux native run of 77389f4a07 failed here on the check's want, the product's word being Python's).
    var one = Float64(1.0)
    var p89 = Float64(0.89)
    var p05 = Float64(0.05)
    var p95 = Float64(0.95)
    require(dv(d[1]) == p89 and dv(d[0]) == one - p89, "tail default words are 0.89 and 1 - 0.89")
    var a = ess_prob_words(ESS_TAIL, ESS_PROB_ONE, p89, 0.0)
    require(a[0] == d[0] and a[1] == d[1], "tail prob 0.89 is the default")
    var p = ess_prob_words(ESS_TAIL, ESS_PROB_ONE, p05, 0.0)
    require(dv(p[0]) == p05 and dv(p[1]) == one - p05, "tail prob 0.05 sorted (0.05, 1 - 0.05)")
    var p2 = ess_prob_words(ESS_TAIL, ESS_PROB_ONE, p95, 0.0)
    require(dv(p2[0]) == one - p95 and dv(p2[1]) == p95, "tail prob 0.95 sorted (1 - 0.95, 0.95)")
    var pair = ess_prob_words(ESS_TAIL, ESS_PROB_PAIR, 0.3, 0.2)
    require(dv(pair[0]) == 0.3 and dv(pair[1]) == 0.2, "a tail pair is used as given")
    var q = ess_prob_words(ESS_QUANTILE, ESS_PROB_NONE, 0.0, 0.0)
    require(q[0] == ESS_CI_HIGH, "quantile default 0.89")
    var loc = ess_prob_words(ESS_LOCAL, ESS_PROB_PAIR, 0.0, 0.5)
    require(dv(loc[0]) == 0.0 and dv(loc[1]) == 0.5, "local pair, its lower bound may be 0")
    var none = ess_prob_words(ESS_BULK, ESS_PROB_NONE, 0.0, 0.0)
    require(none[0] == UInt64(0) and none[1] == UInt64(0), "bulk reads no prob")
    _refuses(ESS_TAIL, ESS_PROB_ONE, 0.0, 0.0, "tail p = 0")
    _refuses(ESS_TAIL, ESS_PROB_ONE, 1.5, 0.0, "tail p > 1")
    _refuses(ESS_TAIL, ESS_PROB_ONE, bitcast[DType.float64](UInt64(0x7FF8000000000000)), 0.0, "tail p NaN")
    _refuses(ESS_TAIL, ESS_PROB_PAIR, -0.1, 0.5, "tail pair low < 0")
    _refuses(ESS_TAIL, ESS_PROB_PAIR, 0.1, 0.0, "tail pair high = 0")
    _refuses(ESS_QUANTILE, ESS_PROB_PAIR, 0.1, 0.5, "quantile pair")
    _refuses(ESS_LOCAL, ESS_PROB_NONE, 0.0, 0.0, "local without prob")
    _refuses(ESS_LOCAL, ESS_PROB_ONE, 0.5, 0.0, "local with one number")
    _refuses(ESS_BULK, ESS_PROB_ONE, 0.5, 0.0, "bulk with a prob")


def _same(which: Int, method: Int, relative: Bool, addr: Int, m: Int, n: Int, k: Int, what: String) raises:
    """The device column's words equal the host column's, every parameter (an ESS method reads its default
    prob words, or the local pair (0.25, 0.75))."""
    var width = SUM_COUNT if which < 0 else 1
    var host = List[UInt64](length=k * width, fill=UInt64(0))
    var dev = List[UInt64](length=k * width, fill=UInt64(1))
    var q_low = UInt64(0)
    var q_high = UInt64(0)
    if which == DIAG_ESS:
        var probs = ess_prob_words(method, ESS_PROB_PAIR if method == ESS_LOCAL else ESS_PROB_NONE, 0.25, 0.75)
        q_low = probs[0]
        q_high = probs[1]
    if which == DIAG_MCSE and method == MCSE_QUANTILE:
        q_low = dw(0.3)
    diag_run(which, method, relative, q_low, q_high, addr, m, n, k, Int(host.unsafe_ptr()))
    diag_run_device(which, method, relative, q_low, q_high, addr, m, n, k, Int(dev.unsafe_ptr()))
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
        for method in range(11):  # small-loop(the ESS methods, ESS_BULK .. ESS_MAD)
            _same(DIAG_ESS, method, method == 2, addr, m, n, k, "ess " + String(method))
        for method in range(2):  # small-loop(the MCSE methods)
            _same(DIAG_MCSE, method, False, addr, m, n, k, "mcse " + String(method))
        _same(DIAG_MCSE, MCSE_QUANTILE, False, addr, m, n, k, "mcse of the quantile 0.3")
        _same(DIAG_SUMMARY, 0, False, addr, m, n, k, "summary")
        _ = len(v)


def run_checks() raises:
    check_rhat()
    check_quantile_sort_and_ranks()
    check_ess()
    check_ess_prob()
    check_device_column()
    print("bayes diagnostics: all checks passed")
