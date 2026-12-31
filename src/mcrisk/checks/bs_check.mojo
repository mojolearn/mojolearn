# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The closed-form Black-Scholes(-Merton) prices, Greeks and implied volatility (mcrisk/bs.mojo; lane nf-montecarlo,
2026-12-01). No external oracle: the values are the closed form's, derived in float64 here.

    pixi run check-native-cpu mcrisk_bs      (pixi run check-native-gpu mcrisk_bs on a GPU box)

  1. The textbook case S = K = 100, t = 1, r = 0.05, sigma = 0.2: call 10.450583572185565, put 5.573526022256971,
     call delta 0.6368306511756191, gamma 0.018762017345846895, vega per point 0.3752403469169379, call theta per day
     -6.414027546438197 / 365, call rho per point 0.5323248154537634 (float64 closed form; float32 tolerance).
  2. Put-call parity C - P = S e^{-qt} - K e^{-rt} on a grid of 60 (S, K, t, r, sigma, q), within 2e-4 relative to S.
  3. The implied volatility recovers sigma from its own float32 price on the grid within 2e-4 (vega above 1e-3);
     a price below intrinsic and a price above the upper bound answer NaN with their status words.
  4. THE COLUMNS: in an `identical` build the host table and (on a GPU build) the device table give the same words for
     every output code and for the implied volatilities of the grid. In a `fast` build (lane w490a, 2026-12-18) the
     device words are held to the host's within the closed form's float32 error bound (`_fast_bs_words`,
     `_fast_iv_words`): every operation of mcrisk/arith.mojo goes through a seam of checks/numerics.mojo whose `fast`
     arm is the vendor's (`identical_mul` contract-free, numerics.mojo:283; `identical_exp` / `identical_log` /
     `identical_sqrt` / `identical_div` :468, :477, :980, :1123 are libdevice, OCML or the host libm), so a word moves
     by ulps in a direction of its own per vendor and `fast` does not promise the host's bits (the 0.9.1 gate saw this
     in the copula draws of the same arithmetic).
"""
from std.math import exp, log, sqrt, erf
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from mcrisk.bs import (
    bs_value, bs_implied_vol, BS_PRICE, BS_DELTA, BS_GAMMA, BS_VEGA, BS_THETA, BS_RHO, IV_BELOW_INTRINSIC,
    IV_ABOVE_MAX,
)
from mcrisk.host_run import mcrisk_bs_host, mcrisk_iv_host
from mcrisk.device_run import mcrisk_bs_device, mcrisk_iv_device
from mcrisk.api import MC_BS, MC_IV
from mcrisk.checks.harness import (
    mc_fail, mc_require, mc_close, mc_same_words, mc_digest, mc_addr_f, mc_addr_i, mc_request,
)
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD

comptime _S = "MCRISK_BS"
comptime _N = 60


def _grid() -> List[List[Float32]]:
    """60 options: S, K, t, r, sigma, q, cp (a deterministic lattice, no generator)."""
    var rows = List[List[Float32]]()
    for i in range(_N):  # small-loop(fixture rows)
        var s = Float32(100)
        var k = Float32(70) + Float32(i % 7) * Float32(10)
        var t = Float32(0.1) + Float32(i % 5) * Float32(0.45)
        var r = Float32(0.01) * Float32(i % 4)
        var sig = Float32(0.1) + Float32(i % 6) * Float32(0.08)
        var q = Float32(0.02) if i % 3 == 0 else Float32(0)
        var cp = Float32(1) if i % 2 == 0 else Float32(-1)
        var row: List[Float32] = [s, k, t, r, sig, q, cp]
        rows.append(row^)
    return rows^


def _ncdf64(x: Float64) -> Float64:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def check_textbook() raises:
    var c = Float64(bs_value(BS_PRICE, 1.0, 100.0, 100.0, 1.0, 0.05, 0.2, 0.0))
    var p = Float64(bs_value(BS_PRICE, -1.0, 100.0, 100.0, 1.0, 0.05, 0.2, 0.0))
    mc_close(_S, "call", c, 10.450583572185565, 2e-4, 2e-5)
    mc_close(_S, "put", p, 5.573526022256971, 2e-4, 2e-5)
    mc_close(_S, "delta", Float64(bs_value(BS_DELTA, 1.0, 100.0, 100.0, 1.0, 0.05, 0.2, 0.0)), 0.6368306511756191,
             2e-6, 2e-5)
    mc_close(_S, "gamma", Float64(bs_value(BS_GAMMA, 1.0, 100.0, 100.0, 1.0, 0.05, 0.2, 0.0)), 0.018762017345846895,
             1e-7, 2e-5)
    mc_close(_S, "vega", Float64(bs_value(BS_VEGA, 1.0, 100.0, 100.0, 1.0, 0.05, 0.2, 0.0)), 0.3752403469169379,
             1e-6, 2e-5)
    mc_close(_S, "theta", Float64(bs_value(BS_THETA, 1.0, 100.0, 100.0, 1.0, 0.05, 0.2, 0.0)),
             -6.414027546438197 / 365.0, 1e-6, 2e-5)
    mc_close(_S, "rho", Float64(bs_value(BS_RHO, 1.0, 100.0, 100.0, 1.0, 0.05, 0.2, 0.0)), 0.5323248154537634,
             1e-6, 2e-5)


def check_parity() raises:
    var g = _grid()
    for i in range(_N):  # small-loop(fixture rows)
        var s = g[i][0]
        var k = g[i][1]
        var t = g[i][2]
        var r = g[i][3]
        var sig = g[i][4]
        var q = g[i][5]
        var c = Float64(bs_value(BS_PRICE, 1.0, s, k, t, r, sig, q))
        var p = Float64(bs_value(BS_PRICE, -1.0, s, k, t, r, sig, q))
        var want = Float64(s) * exp(-Float64(q) * Float64(t)) - Float64(k) * exp(-Float64(r) * Float64(t))
        mc_close(_S, "parity row " + String(i), c - p, want, 2e-4 * Float64(s), 0.0)


def check_implied() raises:
    var g = _grid()
    for i in range(_N):  # small-loop(fixture rows)
        var s = g[i][0]
        var k = g[i][1]
        var t = g[i][2]
        var r = g[i][3]
        var sig = g[i][4]
        var q = g[i][5]
        var cp = g[i][6]
        var price = bs_value(BS_PRICE, cp, s, k, t, r, sig, q)
        var vega = Float64(bs_value(BS_VEGA, cp, s, k, t, r, sig, q)) * 100.0
        var res = bs_implied_vol(cp, price, s, k, t, r, q, Float32(1e-6), 100)
        if vega > 1e-3 and res[1] == Int32(0):
            mc_close(_S, "implied row " + String(i), Float64(res[0]), Float64(sig), 2e-4, 0.0)
    var below = bs_implied_vol(1.0, Float32(1.0), 100.0, 80.0, 1.0, 0.05, 0.0, Float32(1e-6), 100)
    mc_require(_S, below[1] == Int32(IV_BELOW_INTRINSIC) and below[0] != below[0], "below intrinsic: NaN, status 1")
    var above = bs_implied_vol(1.0, Float32(100.0), 100.0, 80.0, 1.0, 0.05, 0.0, Float32(1e-6), 100)
    mc_require(_S, above[1] == Int32(IV_ABOVE_MAX) and above[0] != above[0], "above the bound: NaN, status 2")


def _columns_bs(what: Int, device: Bool) raises -> List[Float32]:
    var g = _grid()
    var cols = List[List[Float32]]()
    for j in range(7):  # small-loop(the seven input columns)
        var c = List[Float32]()
        for i in range(_N):  # small-loop(fixture rows)
            c.append(g[i][j])
        cols.append(c^)
    var dst = List[Float32](length=_N, fill=Float32(0))
    var a: Array[Int, 8] = [mc_addr_f(cols[0]), mc_addr_f(cols[1]), mc_addr_f(cols[2]), mc_addr_f(cols[3]),
                            mc_addr_f(cols[4]), mc_addr_f(cols[5]), mc_addr_f(cols[6]), mc_addr_f(dst)]
    var p: Array[Int, 10] = [_N, what, 1, 1, 1, 1, 1, 1, 1, 0]  # the last: no address is device memory
    mc_request(MC_BS, a, p, 0, 0)
    comptime if not CPU_COLUMN_BUILD:
        if device:
            mcrisk_bs_device(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()))
            _ = a^
            _ = p^
            _ = len(cols)
            return dst^
    mcrisk_bs_host(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()))
    _ = a^
    _ = p^
    _ = len(cols)
    return dst^


def _columns_iv(device: Bool) raises -> List[Float32]:
    var g = _grid()
    var cols = List[List[Float32]]()
    var prices = List[Float32]()
    for i in range(_N):  # small-loop(fixture rows)
        prices.append(bs_value(BS_PRICE, g[i][6], g[i][0], g[i][1], g[i][2], g[i][3], g[i][4], g[i][5]))
    for j in range(7):  # small-loop(the seven input columns)
        var c = List[Float32]()
        for i in range(_N):  # small-loop(fixture rows)
            c.append(g[i][j])
        cols.append(c^)
    var dst = List[Float32](length=_N, fill=Float32(0))
    var status = List[Int32](length=_N, fill=Int32(0))
    var a: Array[Int, 9] = [mc_addr_f(prices), mc_addr_f(cols[0]), mc_addr_f(cols[1]), mc_addr_f(cols[2]),
                            mc_addr_f(cols[3]), mc_addr_f(cols[5]), mc_addr_f(cols[6]), mc_addr_f(dst),
                            mc_addr_i(status)]
    var p: Array[Int, 10] = [_N, 100, 1, 1, 1, 1, 1, 1, 1, 0]  # the last: no address is device memory
    var f: Array[Float64, 1] = [1e-6]
    mc_request(MC_IV, a, p, Int(f.unsafe_ptr()), 1)
    comptime if not CPU_COLUMN_BUILD:
        if device:
            mcrisk_iv_device(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()), Int(f.unsafe_ptr()))
            _ = a^
            _ = f^
            _ = p^
            _ = len(cols)
            _ = len(prices)
            _ = len(status)
            return dst^
    mcrisk_iv_host(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()), Int(f.unsafe_ptr()))
    _ = a^
    _ = f^
    _ = p^
    _ = len(cols)
    _ = len(prices)
    _ = len(status)
    return dst^


def _amplify(sig: Float32, t: Float32) -> Float64:
    """How much more a grid row's float32 error can be than the textbook case's: the error is carried by d1 and d2,
    whose absolute error is a fixed number of ulps of their numerator divided by sigma sqrt(t), so it scales as
    0.2 / (sigma sqrt(t)) against the textbook's sigma sqrt(t) = 0.2 (at most 6.3 on this grid)."""
    return max(1.0, 0.2 / (Float64(sig) * sqrt(Float64(t))))


def _fast_bs_words(what: Int, host: List[Float32], dev: List[Float32]) raises:
    """`fast` (lane w490a, 2026-12-18; module docstring 4): output `what` of the device column within twice the
    textbook case's tolerance of the host word, times `_amplify`. The textbook case (1) holds a float32 evaluation to
    (floor + 2e-5 |value|) of the float64 closed form at sigma sqrt(t) = 0.2; each column is within that, times the
    row's amplification, so the two are within twice it. A wrong formula still fails: dropping the dividend yield
    moves a q = 0.02 row's call price by S (1 - e^{-q t}) N(d1), from 0.2 N(d1) at t = 0.1 to 3.7 N(d1) at t = 1.9,
    against a price tolerance of at most about 0.02 (a price near 60 at the largest amplification, 6.3)."""
    var floors: List[Float64] = [2e-4, 2e-6, 1e-7, 1e-6, 1e-6, 1e-6]  # textbook absolute tolerances, BS_* order
    var g = _grid()
    mc_require(_S, len(dev) == len(host), "output " + String(what) + ": word counts differ")
    for i in range(len(host)):  # small-loop(fixture rows)
        var h = Float64(host[i])
        var d = Float64(dev[i])
        if h != h:
            mc_require(_S, d != d, "output " + String(what) + " row " + String(i) + " (fast): host NaN, device not")
            continue
        var tol = 2.0 * (floors[what] + 2e-5 * abs(h)) * _amplify(g[i][4], g[i][2])
        mc_close(_S, "output " + String(what) + " row " + String(i) + " (device, fast)", d, h, tol, 0.0)


def _fast_iv_words(host: List[Float32], dev: List[Float32]) raises:
    """`fast` (lane w490a, 2026-12-18): the implied volatilities of the device column. A NaN answer (a refused price)
    stays a NaN in both columns. Where the host's answer prices back to the target within the price tolerance of
    `_fast_bs_words` (a converged answer), the device's must too, and where the host recovers sigma within 2e-4 with
    vega above 1e-3 (check 3's test), the device must too. No word bound: near a small vega the inverse amplifies an
    ulp of the price without limit, which is why the answer is judged by what it prices, as check 3 judges the host."""
    var g = _grid()
    mc_require(_S, len(dev) == len(host), "implied volatility: word counts differ")
    for i in range(_N):  # small-loop(fixture rows)
        var name = "implied volatility row " + String(i) + " (device, fast)"
        var h = host[i]
        var d = dev[i]
        mc_require(_S, (h != h) == (d != d), name + ": NaN in one column only (" + String(h) + " vs " + String(d)
                   + ")")
        if h != h:
            continue
        var s = g[i][0]
        var k = g[i][1]
        var t = g[i][2]
        var r = g[i][3]
        var sig = g[i][4]
        var q = g[i][5]
        var cp = g[i][6]
        var target = Float64(bs_value(BS_PRICE, cp, s, k, t, r, sig, q))
        var tol = 2.0 * (2e-4 + 2e-5 * abs(target)) * _amplify(sig, t)
        if abs(Float64(bs_value(BS_PRICE, cp, s, k, t, r, h, q)) - target) <= tol:
            mc_close(_S, name + " prices back", Float64(bs_value(BS_PRICE, cp, s, k, t, r, d, q)), target, tol, 0.0)
        var vega = Float64(bs_value(BS_VEGA, cp, s, k, t, r, sig, q)) * 100.0
        if vega > 1e-3 and abs(Float64(h) - Float64(sig)) <= 2e-4:
            mc_close(_S, name + " recovers sigma", Float64(d), Float64(sig), 2e-4, 0.0)


def check_columns() raises:
    var words = List[Float32]()
    for what in range(6):  # small-loop(the six output codes)
        var host = _columns_bs(what, False)
        comptime if not CPU_COLUMN_BUILD:
            comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
                mc_same_words(_S, "output " + String(what), host, _columns_bs(what, True))
            else:
                _fast_bs_words(what, host, _columns_bs(what, True))
        for i in range(len(host)):  # small-loop(digest words)
            words.append(host[i])
    var ivh = _columns_iv(False)
    comptime if not CPU_COLUMN_BUILD:
        comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
            mc_same_words(_S, "implied volatility", ivh, _columns_iv(True))
        else:
            _fast_iv_words(ivh, _columns_iv(True))
    for i in range(len(ivh)):  # small-loop(digest words)
        words.append(ivh[i])
    print("MCRISK_BS digest", mc_digest(words))


def run_checks() raises:
    check_textbook()
    check_parity()
    check_implied()
    check_columns()
    print("PASS mcrisk bs_check")
