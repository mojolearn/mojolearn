# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SDE paths and Monte Carlo prices (mcrisk/paths.mojo, mcrisk/pricing.mojo; lane nf-montecarlo, 2026-12-01), against
closed forms derived here in float64. No external oracle.

    pixi run check-native-cpu mcrisk_paths      (pixi run check-native-gpu mcrisk_paths on a GPU box)

  1. GBM, exact scheme, 4096 paths of 8 steps: the mean of S_T within 4 standard errors of S0 e^{mu T}; the same
     random_state gives the same words, another gives other words. Euler and Milstein on the same draws: Milstein's
     mean absolute distance to the exact path at T is below Euler's (strong order 1 against 1/2).
  2. OU, exact scheme: the mean and variance of X_T within 4 standard errors of theta + (x0 - theta) e^{-kappa T} and
     sigma^2 (1 - e^{-2 kappa T}) / (2 kappa).
  3. Heston, Euler and Milstein: S_T's mean within 4 standard errors of S0 e^{mu T}.
  4. European call and put (plain and antithetic) within 4 standard errors of Black-Scholes (mcrisk/bs.mojo, also
     checked in float64 here); the discrete geometric Asian call within 4 standard errors of its closed form; an
     up-and-out plus an up-and-in call on the same paths equal the vanilla on those paths (a barrier never reached)
     within 1e-4; the American put S = 36, K = 40, r = 0.06, sigma = 0.2, T = 1 (Longstaff-Schwartz table 1: 4.478)
     within 0.08, and not below the European put minus 4 standard errors.
  5. THE COLUMNS: in an `identical` build every operation above gives the same words on the host table and (on a GPU
     build) the device table. In a `fast` build (lane w490a, 2026-12-18) the arithmetic seams of mcrisk/arith.mojo are
     the vendor's (checks/numerics.mojo `identical_mul` :283 contract-free, `identical_exp` / `identical_log` /
     `identical_sqrt` / `identical_div` :468, :477, :980, :1123 libdevice, OCML or the host libm), so a word moves by
     ulps and `fast` does not promise the host's bits. There the GBM and OU paths are held word by word within the
     bound the arithmetic gives (stated at each call), the Heston paths by the mean move of S_T (`_pair_heston`: sqrt
     at the truncation v = 0 is not Lipschitz), and each price within one of the host's standard errors
     (`_pair_price`: a barrier touch or an exercise decision an ulp flips moves the price by one payoff / units).
"""
from std.math import exp, log, sqrt, erf
from mcrisk.bs import bs_value, BS_PRICE
from mcrisk.host_run import mcrisk_sde_host, mcrisk_price_host, mcrisk_american_host
from mcrisk.device_run import mcrisk_sde_device, mcrisk_price_device, mcrisk_american_device
from mcrisk.api import MC_SDE, MC_PRICE, MC_AMERICAN
from mcrisk.checks.harness import mc_fail, mc_require, mc_close, mc_same_words, mc_digest, mc_addr_f, mc_request
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

comptime _S = "MCRISK_PATHS"


def _ncdf64(x: Float64) -> Float64:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _sde(model: Int, method: Int, n_paths: Int, n_steps: Int, seed: Int, x0: Float64, v0: Float64, mu: Float64,
         sigma: Float64, kappa: Float64, theta: Float64, xi: Float64, rho: Float64, t: Float64,
         device: Bool) raises -> List[Float32]:
    var dims = 2 if model == 2 else 1
    var dst = List[Float32](length=n_paths * (n_steps + 1) * dims, fill=Float32(0))
    var a: Array[Int, 1] = [mc_addr_f(dst)]
    var p: Array[Int, 6] = [model, method, n_paths, n_steps, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF]
    var f: Array[Float64, 9] = [x0, v0, mu, sigma, kappa, theta, xi, rho, t / Float64(n_steps)]
    mc_request(MC_SDE, a, p, Int(f.unsafe_ptr()), 9)
    comptime if not CPU_COLUMN_BUILD:
        if device:
            mcrisk_sde_device(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()), Int(f.unsafe_ptr()))
            _ = a^
            _ = f^
            _ = p^
            return dst^
    mcrisk_sde_host(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()), Int(f.unsafe_ptr()))
    _ = a^
    _ = f^
    _ = p^
    return dst^


def _price(kind: Int, cp: Float64, s: Float64, k: Float64, t: Float64, r: Float64, sigma: Float64, n_steps: Int,
           n_paths: Int, antithetic: Bool, barrier_kind: Int, barrier: Float64, seed: Int,
           device: Bool) raises -> List[Float32]:
    var res = List[Float32](length=4, fill=Float32(0))
    var a: Array[Int, 1] = [mc_addr_f(res)]
    var p: Array[Int, 7] = [kind, n_paths, n_steps, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF,
                            1 if antithetic else 0, barrier_kind]
    var f: Array[Float64, 9] = [cp, s, k, t, r, sigma, 0.0, barrier, 0.0]
    mc_request(MC_PRICE, a, p, Int(f.unsafe_ptr()), 9)
    comptime if not CPU_COLUMN_BUILD:
        if device:
            mcrisk_price_device(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()), Int(f.unsafe_ptr()))
            _ = a^
            _ = f^
            _ = p^
            return res^
    mcrisk_price_host(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()), Int(f.unsafe_ptr()))
    _ = a^
    _ = f^
    _ = p^
    return res^


def _american(cp: Float64, s: Float64, k: Float64, t: Float64, r: Float64, sigma: Float64, n_steps: Int,
              n_paths: Int, antithetic: Bool, seed: Int, device: Bool) raises -> List[Float32]:
    var res = List[Float32](length=4, fill=Float32(0))
    var a: Array[Int, 1] = [mc_addr_f(res)]
    var p: Array[Int, 5] = [n_paths, n_steps, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF, 1 if antithetic else 0]
    var f: Array[Float64, 7] = [cp, s, k, t, r, sigma, 0.0]
    mc_request(MC_AMERICAN, a, p, Int(f.unsafe_ptr()), 7)
    comptime if not CPU_COLUMN_BUILD:
        if device:
            mcrisk_american_device(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()), Int(f.unsafe_ptr()))
            _ = a^
            _ = f^
            _ = p^
            return res^
    mcrisk_american_host(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()), Int(f.unsafe_ptr()))
    _ = a^
    _ = f^
    _ = p^
    return res^


def _col_moments(w: List[Float32], n_paths: Int, width: Int, at: Int) -> Tuple[Float64, Float64]:
    """Mean and variance of column `at` of a (n_paths, width) block, in float64 (check arithmetic)."""
    var s = 0.0
    for p in range(n_paths):  # small-loop(check moments)
        s += Float64(w[p * width + at])
    var m = s / Float64(n_paths)
    var v = 0.0
    for p in range(n_paths):  # small-loop(check moments)
        var d = Float64(w[p * width + at]) - m
        v += d * d
    return (m, v / Float64(n_paths - 1))


def _within(name: String, got: Float64, want: Float64, var_: Float64, n: Int) raises:
    var se = sqrt(var_ / Float64(n))
    if not (abs(got - want) <= 4.0 * se + 1e-9):
        mc_fail(_S, name + ": got " + String(got) + ", want " + String(want) + " (4 se = " + String(4.0 * se) + ")")


def _pair(name: String, host: List[Float32], other: List[Float32], abs_tol: Float64, rel_tol: Float64) raises:
    """A path block of the device column. `identical`: the host's words. `fast` (module docstring 5): every word
    within abs_tol + rel_tol |host word| (the caller states the bound)."""
    comptime if not CPU_COLUMN_BUILD:
        comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
            mc_same_words(_S, name, host, other)
        else:
            mc_require(_S, len(other) == len(host), name + ": word counts differ")
            for i in range(len(host)):  # small-loop(check words)
                var h = Float64(host[i])
                var d = Float64(other[i])
                if not (abs(d - h) <= abs_tol + rel_tol * abs(h)):
                    mc_fail(_S, name + " (device, fast): word " + String(i) + " " + String(d) + " against the host's "
                            + String(h) + ", beyond " + String(abs_tol) + " + " + String(rel_tol) + " relative")


def _pair_heston(name: String, host: List[Float32], other: List[Float32], n: Int, steps: Int) raises:
    """A Heston block (S and v interleaved) of the device column. `identical`: the host's words. `fast`: every word is
    finite where the host's is, and the mean over paths of |S_T device - S_T host| is within 1e-3 S0 = 0.1. The paths
    are continuous in the draws, so away from v = 0 a word moves by ulps per step as in GBM (1e-4 relative); where a
    step starts at the truncation v = 0, sqrt is only Holder-1/2 there and an ulp-level move delta of v (8 eps32 x 0.1
    = 1e-7) can move S by S sqrt(dt) |z| sqrt(delta) <= 100 x 0.25 x 5.8 x 3.2e-4 = 0.046, so the mean holds even if
    every path started two steps at the boundary. Dropping the correlation rho moves S_T by a share of S sigma sqrt(T)
    on every path, a mean of several units, and fails."""
    comptime if not CPU_COLUMN_BUILD:
        comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
            mc_same_words(_S, name, host, other)
        else:
            mc_require(_S, len(other) == len(host), name + ": word counts differ")
            for i in range(len(host)):  # small-loop(check words)
                if host[i] == host[i]:
                    mc_require(_S, other[i] == other[i] and abs(Float64(other[i])) < 1.0e30,
                               name + " (device, fast): word " + String(i) + " is not finite")
            var width = 2 * (steps + 1)
            var moved = 0.0
            for p in range(n):  # small-loop(check paths)
                moved += abs(Float64(other[p * width + 2 * steps]) - Float64(host[p * width + 2 * steps]))
            mc_close(_S, name + " (device, fast) mean |S_T device - S_T host|", moved / Float64(n), 0.0, 0.1, 0.0)


def _pair_price(name: String, host: List[Float32], other: List[Float32]) raises:
    """A price's four words [price, standard error, payoff sum, payoff square sum] of the device column. `identical`:
    the host's words. `fast`: the price within one standard error of the host's (both columns use the same draws;
    each path's payoff moves by ulps, 1e-4 relative at most as in GBM, and a path whose payoff decision (a barrier
    touch, an exercise) an ulp flips moves the price by at most its payoff / units, 2.5e-3 for a payoff of 50 against
    a standard error near 0.1, so one standard error allows some 40 flips; the float32 folds differ by at most
    (units - 1) u, 1.2e-3 relative), the standard error within 1 % (each flip moves the variance by payoff^2 / units,
    5e-4 of it), and the two sums by the price's relative bound (the square sum twice it). Dropping the discount
    e^{-rT} moves a price by 4 % (about 0.4 here, four standard errors) and fails."""
    comptime if not CPU_COLUMN_BUILD:
        comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
            mc_same_words(_S, name, host, other)
        else:
            mc_require(_S, len(other) == 4 and len(host) == 4, name + ": word counts differ")
            var price = Float64(host[0])
            var se = Float64(host[1])
            var tol = max(se, 4.0 * 1.1920928955078125e-07 * abs(price))
            mc_close(_S, name + " (device, fast) price", Float64(other[0]), price, tol, 0.0)
            mc_close(_S, name + " (device, fast) standard error", Float64(other[1]), se, 0.0, 0.01)
            var rel = tol / abs(price) if price != 0.0 else 0.0
            mc_close(_S, name + " (device, fast) payoff sum", Float64(other[2]), Float64(host[2]), 0.0, rel)
            mc_close(_S, name + " (device, fast) payoff square sum", Float64(other[3]), Float64(host[3]), 0.0,
                     2.0 * rel)


def check_gbm(mut words: List[Float32]) raises:
    var n = 4096
    var steps = 8
    var ex = _sde(0, 2, n, steps, 11, 100.0, 0.0, 0.05, 0.25, 0.0, 0.0, 0.0, 0.0, 1.0, False)
    var mv = _col_moments(ex, n, steps + 1, steps)
    _within("gbm exact mean", mv[0], 100.0 * exp(0.05), mv[1], n)
    var again = _sde(0, 2, n, steps, 11, 100.0, 0.0, 0.05, 0.25, 0.0, 0.0, 0.0, 0.0, 1.0, False)
    mc_same_words(_S, "gbm re-run", ex, again)
    var other = _sde(0, 2, n, steps, 12, 100.0, 0.0, 0.05, 0.25, 0.0, 0.0, 0.0, 0.0, 1.0, False)
    mc_require(_S, ex[steps] != other[steps] or ex[2 * steps + 1] != other[2 * steps + 1], "another seed drew the same")
    var eu = _sde(0, 0, n, steps, 11, 100.0, 0.0, 0.05, 0.25, 0.0, 0.0, 0.0, 0.0, 1.0, False)
    var mi = _sde(0, 1, n, steps, 11, 100.0, 0.0, 0.05, 0.25, 0.0, 0.0, 0.0, 0.0, 1.0, False)
    var de = 0.0
    var dm = 0.0
    for p in range(n):  # small-loop(check paths)
        var at = p * (steps + 1) + steps
        de += abs(Float64(eu[at]) - Float64(ex[at]))
        dm += abs(Float64(mi[at]) - Float64(ex[at]))
    mc_require(_S, dm < de, "Milstein is not closer to the exact path than Euler: " + String(dm) + " vs " + String(de))
    # `fast` bound: each step multiplies by exp(a + b z) (exact) or 1 + a + b z (+ the Milstein term), |b z| <= 0.53
    # for the 24-bit uniform's |z| <= 5.8, so the factor, at least 0.49, moves by at most about 8 ulps a step through
    # the vendor exp / log / sqrt / cos of the draw and the contracted products: 8 steps, 64 ulps, 7.6e-6 relative.
    # 1e-4 holds that with room, and a wrong drift (mu for mu - sigma^2 / 2) moves every path by 3 % and fails.
    var gbm_rel = 1.0e-4
    var dex = _sde(0, 2, n, steps, 11, 100.0, 0.0, 0.05, 0.25, 0.0, 0.0, 0.0, 0.0, 1.0, True)
    _pair("gbm exact", ex, dex, 0.0, gbm_rel)
    var deu = _sde(0, 0, n, steps, 11, 100.0, 0.0, 0.05, 0.25, 0.0, 0.0, 0.0, 0.0, 1.0, True)
    _pair("gbm euler", eu, deu, 0.0, gbm_rel)
    var dmi = _sde(0, 1, n, steps, 11, 100.0, 0.0, 0.05, 0.25, 0.0, 0.0, 0.0, 0.0, 1.0, True)
    _pair("gbm milstein", mi, dmi, 0.0, gbm_rel)
    for i in range(64):  # small-loop(digest words)
        words.append(ex[i])
        words.append(eu[i])
        words.append(mi[i])


def check_ou(mut words: List[Float32]) raises:
    var n = 4096
    var steps = 5
    var kappa = 1.5
    var theta = 0.04
    var sigma = 0.02
    var x0 = 0.1
    var w = _sde(1, 2, n, steps, 21, x0, 0.0, 0.0, sigma, kappa, theta, 0.0, 0.0, 2.0, False)
    var mv = _col_moments(w, n, steps + 1, steps)
    var mean = theta + (x0 - theta) * exp(-kappa * 2.0)
    var var_ = sigma * sigma * (1.0 - exp(-2.0 * kappa * 2.0)) / (2.0 * kappa)
    _within("ou exact mean", mv[0], mean, var_, n)
    # the sample variance's standard error is var sqrt(2 / (n - 1)) for a normal sample
    if not (abs(mv[1] - var_) <= 4.0 * var_ * sqrt(2.0 / Float64(n - 1))):
        mc_fail(_S, "ou exact variance: got " + String(mv[1]) + ", want " + String(var_))
    var eu = _sde(1, 0, n, steps, 21, x0, 0.0, 0.0, sigma, kappa, theta, 0.0, 0.0, 2.0, False)
    # `fast` bound: each step is theta + (X - theta) e^{-kappa dt} + c z (or the Euler form), three terms of at most
    # x0 + theta + 6 sigma in size, moving by at most 16 eps32 of that a step (vendor exp / sqrt / log of the draw and
    # the contracted products), and the steps damp (e^{-kappa dt} < 1), so 16 steps eps32 (x0 + theta + 6 sigma) =
    # 2.5e-6 bounds a word. Dropping the mean reversion moves X by (X - theta)(1 - e^{-kappa dt}), about 0.03, and
    # fails.
    var ou_abs = Float64(16 * steps) * 1.1920928955078125e-07 * (x0 + theta + 6.0 * sigma)
    var dw = _sde(1, 2, n, steps, 21, x0, 0.0, 0.0, sigma, kappa, theta, 0.0, 0.0, 2.0, True)
    _pair("ou exact", w, dw, ou_abs, 0.0)
    var deu = _sde(1, 0, n, steps, 21, x0, 0.0, 0.0, sigma, kappa, theta, 0.0, 0.0, 2.0, True)
    _pair("ou euler", eu, deu, ou_abs, 0.0)
    for i in range(32):  # small-loop(digest words)
        words.append(w[i])
        words.append(eu[i])


def check_heston(mut words: List[Float32]) raises:
    var n = 4096
    var steps = 16
    for method in range(2):  # small-loop(euler, milstein)
        var w = _sde(2, method, n, steps, 31, 100.0, 0.04, 0.03, 0.0, 2.0, 0.04, 0.3, -0.7, 1.0, False)
        var mv = _col_moments(w, n, 2 * (steps + 1), 2 * steps)
        _within("heston mean, method " + String(method), mv[0], 100.0 * exp(0.03), mv[1], n)
        var dw = _sde(2, method, n, steps, 31, 100.0, 0.04, 0.03, 0.0, 2.0, 0.04, 0.3, -0.7, 1.0, True)
        _pair_heston("heston " + String(method), w, dw, n, steps)
        for i in range(32):  # small-loop(digest words)
            words.append(w[i])


def _geo_asian_call(s: Float64, k: Float64, t: Float64, r: Float64, sigma: Float64, n: Int) -> Float64:
    """The discrete geometric-average call over dates i T / n, i = 1 .. n (closed form)."""
    var dt = t / Float64(n)
    var nf = Float64(n)
    var m = log(s) + (r - 0.5 * sigma * sigma) * dt * (nf + 1.0) / 2.0
    var v = sigma * sigma * dt * (nf + 1.0) * (2.0 * nf + 1.0) / (6.0 * nf)
    var d2 = (m - log(k)) / sqrt(v)
    var d1 = d2 + sqrt(v)
    return exp(-r * t) * (exp(m + 0.5 * v) * _ncdf64(d1) - k * _ncdf64(d2))


def check_prices(mut words: List[Float32]) raises:
    var n = 20000
    var bs_c = Float64(bs_value(BS_PRICE, 1.0, 100.0, 105.0, 1.0, 0.04, 0.3, 0.0))
    var bs_p = Float64(bs_value(BS_PRICE, -1.0, 100.0, 105.0, 1.0, 0.04, 0.3, 0.0))
    var ec = _price(0, 1.0, 100.0, 105.0, 1.0, 0.04, 0.3, 1, n, False, 0, 0.0, 41, False)
    var ep = _price(0, -1.0, 100.0, 105.0, 1.0, 0.04, 0.3, 1, n, True, 0, 0.0, 42, False)
    _within("european call", Float64(ec[0]), bs_c, Float64(ec[1]) * Float64(ec[1]) * Float64(n), n)
    _within("european put, antithetic", Float64(ep[0]), bs_p, Float64(ep[1]) * Float64(ep[1]) * Float64(n // 2),
            n // 2)
    var ga = _price(2, 1.0, 100.0, 100.0, 1.0, 0.05, 0.2, 12, n, False, 0, 0.0, 43, False)
    _within("geometric asian call", Float64(ga[0]), _geo_asian_call(100.0, 100.0, 1.0, 0.05, 0.2, 12),
            Float64(ga[1]) * Float64(ga[1]) * Float64(n), n)
    var aa = _price(1, 1.0, 100.0, 100.0, 1.0, 0.05, 0.2, 12, n, False, 0, 0.0, 43, False)
    mc_require(_S, aa[0] >= ga[0], "the arithmetic average call is below the geometric one on the same paths")
    var uo = _price(3, 1.0, 100.0, 100.0, 1.0, 0.05, 0.2, 12, n, False, 0, 125.0, 44, False)
    var ui = _price(3, 1.0, 100.0, 100.0, 1.0, 0.05, 0.2, 12, n, False, 1, 125.0, 44, False)
    var va = _price(3, 1.0, 100.0, 100.0, 1.0, 0.05, 0.2, 12, n, False, 0, 1.0e30, 44, False)
    mc_close(_S, "in-out parity", Float64(uo[0]) + Float64(ui[0]), Float64(va[0]), 1e-4, 1e-5)
    var am = _american(-1.0, 36.0, 40.0, 1.0, 0.06, 0.2, 50, n, True, 45, False)
    mc_close(_S, "american put (Longstaff-Schwartz 4.478)", Float64(am[0]), 4.478, 0.08, 0.0)
    var eu_p = Float64(bs_value(BS_PRICE, -1.0, 36.0, 40.0, 1.0, 0.06, 0.2, 0.0))
    mc_require(_S, Float64(am[0]) >= eu_p - 4.0 * Float64(am[1]), "the American put is below the European put")
    _pair_price("european call", ec, _price(0, 1.0, 100.0, 105.0, 1.0, 0.04, 0.3, 1, n, False, 0, 0.0, 41, True))
    _pair_price("european put", ep, _price(0, -1.0, 100.0, 105.0, 1.0, 0.04, 0.3, 1, n, True, 0, 0.0, 42, True))
    _pair_price("geometric asian", ga, _price(2, 1.0, 100.0, 100.0, 1.0, 0.05, 0.2, 12, n, False, 0, 0.0, 43, True))
    _pair_price("arithmetic asian", aa, _price(1, 1.0, 100.0, 100.0, 1.0, 0.05, 0.2, 12, n, False, 0, 0.0, 43, True))
    _pair_price("up-and-out", uo, _price(3, 1.0, 100.0, 100.0, 1.0, 0.05, 0.2, 12, n, False, 0, 125.0, 44, True))
    _pair_price("up-and-in", ui, _price(3, 1.0, 100.0, 100.0, 1.0, 0.05, 0.2, 12, n, False, 1, 125.0, 44, True))
    _pair_price("american", am, _american(-1.0, 36.0, 40.0, 1.0, 0.06, 0.2, 50, n, True, 45, True))
    for i in range(4):  # small-loop(digest words)
        words.append(ec[i])
        words.append(ep[i])
        words.append(ga[i])
        words.append(aa[i])
        words.append(uo[i])
        words.append(ui[i])
        words.append(am[i])


def run_checks() raises:
    var words = List[Float32]()
    check_gbm(words)
    check_ou(words)
    check_heston(words)
    check_prices(words)
    print("MCRISK_PATHS digest", mc_digest(words))
    print("PASS mcrisk paths_check")
