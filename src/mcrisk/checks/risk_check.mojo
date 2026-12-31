# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Value at risk, expected shortfall, Monte Carlo VaR and stress scenarios (mcrisk/risk.mojo, mcrisk/reduce.mojo; lane
nf-montecarlo, 2026-12-01), against hand values and a sort done here. No external oracle.

    pixi run check-native-cpu mcrisk_risk      (pixi run check-native-gpu mcrisk_risk on a GPU box)

  1. Hand values: P&L (-3, 1, -1, 2, 0.5) at k = 1 (VaR 3, ES 3) and k = 2 (VaR 1, ES 2); the tie rule on
     (-1, -1, -1, 0, 5) at k = 2 (VaR 1, ES 1: the tied word counts twice); a column of equal words.
  2. The selection against a sort: three columns of 9000 hashed words (more than two selection chunks, negative and
     positive words, a -0 and a +0): the k-th word equals the k-th of the sorted column bit for bit; the ES within
     1e-5 relative of the float64 mean of the k smallest.
  3. Monte Carlo VaR, normal: 200000 scenarios of a two-factor portfolio; VaR and ES within 2 % of the closed forms
     -(w.mu) + z_c s and -(w.mu) + s phi(z_c) / (1 - c), s^2 = w' Sigma w; a covariance that is not positive definite
     answers 1. Student t (df 5): the VaR is above the normal one at the same seed.
  4. Stress: the hand P&L of two scenarios.
  5. THE COLUMNS: in an `identical` build every operation above gives the same words on the host table and (on a GPU
     build) the device table. In a `fast` build (lane w490a, 2026-12-18) the arithmetic seams of mcrisk/arith.mojo are
     the vendor's (checks/numerics.mojo `identical_mul` :283 contract-free, `identical_div` / `identical_log` /
     `identical_sqrt` :1123, :477, :980 libdevice, OCML or the host libm) and the folds may take the hardware's order,
     so a word moves by ulps and `fast` does not promise the host's bits. There the VaR words, which are SELECTED
     words, stay equal; the ES words are held within the fold bound (`_fast_var_words`); the Monte Carlo VaR and ES
     pass the closed forms and the Student t ordering of 3 on the device's own words (the t mixing draw is the gamma
     sampler's accept / reject step, randstreams/stream.mojo `rs_gamma_parts`, which an ulp can flip, so no word
     bound holds for it); the stress P&L passes 4's hand values.
"""
from std.math import exp, sqrt
from std.memory import bitcast
from std.builtin.sort import sort
from mcrisk.host_run import mcrisk_var_host, mcrisk_mcvar_host, mcrisk_stress_host
from mcrisk.device_run import mcrisk_var_device, mcrisk_mcvar_device, mcrisk_stress_device
from mcrisk.api import MC_VAR, MC_MCVAR, MC_STRESS
from mcrisk.checks.harness import mc_fail, mc_require, mc_close, mc_same_words, mc_digest, mc_addr_f, mc_request
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

comptime _S = "MCRISK_RISK"
comptime _EPS32 = 1.1920928955078125e-07  # 2^-23


def _columns_var(name: String, host: List[Float32], dev: List[Float32], m: Int, k: Int) raises:
    """[VaR(m), ES(m)] of the device column against the host's. `identical`: bit for bit. `fast` (module docstring 5):
    the VaR words are selected words, equal in any arithmetic, so they stay equal; each ES word is minus the mean of
    the k tail words, a float32 sum of k words of one sign (every tail here is negative), so any fold order is within
    (k - 1) u |sum| (u = 2^-24) of the exact sum, two folds within (k - 1) eps32 |sum| of each other, and the division
    adds 2 ulps a column: (k + 4) eps32 |ES|. A dropped or doubled tail word moves the ES by about 1/k of itself, far
    above that."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        mc_same_words(_S, name, host, dev)
    else:
        mc_require(_S, len(dev) == len(host) and len(host) == 2 * m, name + ": word counts differ")
        for c in range(m):  # small-loop(check columns)
            mc_require(_S, bitcast[DType.uint32](host[c]) == bitcast[DType.uint32](dev[c]),
                       name + " (fast): column " + String(c) + " VaR " + String(dev[c]) + " vs the host's "
                       + String(host[c]) + " (a selected word)")
            var h = Float64(host[m + c])
            mc_close(_S, name + " (device, fast) column " + String(c) + " ES", Float64(dev[m + c]), h,
                     Float64(k + 4) * _EPS32 * abs(h), 0.0)


def _var(x: List[Float32], n: Int, m: Int, k: Int, device: Bool) raises -> List[Float32]:
    """[VaR(m words), ES(m words)]."""
    var v = List[Float32](length=m, fill=Float32(0))
    var e = List[Float32](length=m, fill=Float32(0))
    var a: Array[Int, 3] = [mc_addr_f(x), mc_addr_f(v), mc_addr_f(e)]
    var p: Array[Int, 4] = [n, m, k, 0]  # the last: no address is device memory
    mc_request(MC_VAR, a, p, 0, 0)
    var done = False
    comptime if not CPU_COLUMN_BUILD:
        if device:
            mcrisk_var_device(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()))
            done = True
    if not done:
        mcrisk_var_host(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()))
    _ = a^
    _ = p^
    for i in range(m):  # small-loop(append ES)
        v.append(e[i])
    return v^


def _hash_word(i: Int, salt: Int) -> Float32:
    """A deterministic check word in about (-50, 50): a 32-bit integer hash scaled (check data, not a generator of the
    product)."""
    var h = UInt64(i * 2654435761 + salt * 40503) & UInt64(0xFFFFFFFF)
    h = (h ^ (h >> 16)) * UInt64(0x45D9F3B) & UInt64(0xFFFFFFFF)
    h = (h ^ (h >> 16)) & UInt64(0xFFFFFF)
    return Float32(Int(h)) * Float32(1.0 / 167772.16) - Float32(50)


def check_hand(mut words: List[Float32]) raises:
    var x: List[Float32] = [-3.0, 1.0, -1.0, 2.0, 0.5]
    var k1 = _var(x, 5, 1, 1, False)
    mc_require(_S, k1[0] == Float32(3) and k1[1] == Float32(3), "k = 1: VaR 3, ES 3")
    var k2 = _var(x, 5, 1, 2, False)
    mc_require(_S, k2[0] == Float32(1) and k2[1] == Float32(2), "k = 2: VaR 1, ES 2")
    var ties: List[Float32] = [-1.0, -1.0, -1.0, 0.0, 5.0]
    var t2 = _var(ties, 5, 1, 2, False)
    mc_require(_S, t2[0] == Float32(1) and t2[1] == Float32(1), "ties at k = 2: VaR 1, ES 1")
    var flat = List[Float32](length=7, fill=Float32(2.5))
    var f3 = _var(flat, 7, 1, 3, False)
    mc_require(_S, f3[0] == Float32(-2.5) and f3[1] == Float32(-2.5), "a flat column: VaR = ES = -2.5")
    comptime if not CPU_COLUMN_BUILD:
        _columns_var("hand k = 2", k2, _var(x, 5, 1, 2, True), 1, 2)
        _columns_var("ties", t2, _var(ties, 5, 1, 2, True), 1, 2)
    for i in range(2):  # small-loop(digest words)
        words.append(k1[i])
        words.append(k2[i])
        words.append(t2[i])


def check_sorted(mut words: List[Float32]) raises:
    var n = 9000
    var m = 3
    var k = 90
    var x = List[Float32](length=n * m, fill=Float32(0))
    for i in range(n):  # small-loop(check data)
        for c in range(m):  # small-loop(check columns)
            x[i * m + c] = _hash_word(i, c + 1)
    x[5 * m] = Float32(-0.0)
    x[6 * m] = Float32(0.0)
    var got = _var(x, n, m, k, False)
    for c in range(m):  # small-loop(check columns)
        var col = List[Float32](length=n, fill=Float32(0))
        for i in range(n):  # small-loop(check data)
            col[i] = x[i * m + c]
        sort(col)
        var want_v = -col[k - 1]
        mc_require(_S, bitcast[DType.uint32](got[c]) == bitcast[DType.uint32](want_v),
                   "column " + String(c) + ": VaR " + String(got[c]) + " vs the sort's " + String(want_v))
        var tail = 0.0
        for i in range(k):  # small-loop(check tail)
            tail += Float64(col[i])
        mc_close(_S, "column " + String(c) + " ES", Float64(got[m + c]), -tail / Float64(k), 1e-5, 1e-5)
    comptime if not CPU_COLUMN_BUILD:
        _columns_var("sorted columns", got, _var(x, n, m, k, True), m, k)
    for i in range(len(got)):  # small-loop(digest words)
        words.append(got[i])


def _mcvar(n: Int, k: Int, dist: Int, df: Float64, cov01: Float32, device: Bool) raises -> Tuple[Int, List[Float32]]:
    var w: List[Float32] = [1.0, 0.5]
    var mu: List[Float32] = [0.01, -0.02]
    var cov: List[Float32] = [0.04, cov01, cov01, 0.09]
    var res = List[Float32](length=2, fill=Float32(0))
    var a: Array[Int, 6] = [mc_addr_f(w), mc_addr_f(mu), mc_addr_f(cov), mc_addr_f(res), mc_addr_f(res) + 4, 0]
    var p: Array[Int, 6] = [n, 2, k, 77, 0, dist]
    var f: Array[Float64, 1] = [df]
    mc_request(MC_MCVAR, a, p, Int(f.unsafe_ptr()), 1)
    var ans = -1
    comptime if not CPU_COLUMN_BUILD:
        if device:
            ans = mcrisk_mcvar_device(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()), Int(f.unsafe_ptr()))
    if ans < 0:
        ans = mcrisk_mcvar_host(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()), Int(f.unsafe_ptr()))
    _ = a^
    _ = f^
    _ = p^
    _ = len(w)
    _ = len(mu)
    _ = len(cov)
    return (ans, res^)


def check_mcvar(mut words: List[Float32]) raises:
    var n = 200000
    var k = 5000  # c = 0.975
    var r = _mcvar(n, k, 0, 0.0, Float32(0.01), False)
    mc_require(_S, r[0] == 0, "a positive-definite covariance was refused")
    var s = sqrt(0.04 + 2.0 * 0.5 * 0.01 + 0.25 * 0.09)
    var mean = 0.01 - 0.01
    var zc = 1.959963984540054
    var phi = exp(-0.5 * zc * zc) / sqrt(2.0 * 3.141592653589793)
    mc_close(_S, "mc VaR", Float64(r[1][0]), -mean + zc * s, 0.0, 0.02)
    mc_close(_S, "mc ES", Float64(r[1][1]), -mean + s * phi / 0.025, 0.0, 0.02)
    var bad = _mcvar(16, 1, 0, 0.0, Float32(0.5), False)
    mc_require(_S, bad[0] == 1, "a covariance that is not positive definite was not refused")
    var t = _mcvar(n, k, 1, 5.0, Float32(0.01), False)
    mc_require(_S, t[1][1] > r[1][1], "the Student t ES is not above the normal ES")
    comptime if not CPU_COLUMN_BUILD:
        comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
            mc_same_words(_S, "mc normal", r[1], _mcvar(n, k, 0, 0.0, Float32(0.01), True)[1])
            mc_same_words(_S, "mc t", t[1], _mcvar(n, k, 1, 5.0, Float32(0.01), True)[1])
        else:
            # `fast` (module docstring 5): the device's own VaR and ES pass the closed forms the host passes (2 % is
            # about 3.3 standard errors of the 0.975 quantile of 200000 scenarios), and its t ES is above its normal
            # ES. Dropping the covariance term from s (0.25 against 0.269) moves both by 7 %, and fails.
            var dr = _mcvar(n, k, 0, 0.0, Float32(0.01), True)
            mc_require(_S, dr[0] == 0, "a positive-definite covariance was refused (device, fast)")
            mc_close(_S, "mc VaR (device, fast)", Float64(dr[1][0]), -mean + zc * s, 0.0, 0.02)
            mc_close(_S, "mc ES (device, fast)", Float64(dr[1][1]), -mean + s * phi / 0.025, 0.0, 0.02)
            var dt = _mcvar(n, k, 1, 5.0, Float32(0.01), True)
            mc_require(_S, dt[0] == 0, "a positive-definite covariance was refused (device t, fast)")
            mc_require(_S, dt[1][1] > dr[1][1], "the Student t ES is not above the normal ES (device, fast)")
    for i in range(2):  # small-loop(digest words)
        words.append(r[1][i])
        words.append(t[1][i])


def _stress(device: Bool) raises -> List[Float32]:
    var pos: List[Float32] = [1.0, -2.0, 0.5]
    var sh: List[Float32] = [-0.1, 0.05, 0.2, 0.2, 0.0, -0.4]
    var dst = List[Float32](length=2, fill=Float32(0))
    var a: Array[Int, 3] = [mc_addr_f(pos), mc_addr_f(sh), mc_addr_f(dst)]
    var p: Array[Int, 3] = [2, 3, 0]  # the last: no address is device memory
    mc_request(MC_STRESS, a, p, 0, 0)
    var done = False
    comptime if not CPU_COLUMN_BUILD:
        if device:
            mcrisk_stress_device(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()))
            done = True
    if not done:
        mcrisk_stress_host(Int(a.unsafe_ptr()), Int(p.unsafe_ptr()))
    _ = a^
    _ = p^
    _ = len(pos)
    _ = len(sh)
    return dst^


def check_stress(mut words: List[Float32]) raises:
    var got = _stress(False)
    mc_close(_S, "stress 0", Float64(got[0]), -0.1, 1e-6, 0.0)
    mc_close(_S, "stress 1", Float64(got[1]), 0.0, 1e-6, 0.0)
    comptime if not CPU_COLUMN_BUILD:
        comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
            mc_same_words(_S, "stress", got, _stress(True))
        else:
            # `fast` (module docstring 5): the device P&L passes the hand values the host passes. Three products and
            # two sums of words below 1 move by at most 3 eps32 x 0.4, far inside 1e-6; reading the shocks
            # transposed (asset-major) gives -0.5 for scenario 0 and fails.
            var dg = _stress(True)
            mc_close(_S, "stress 0 (device, fast)", Float64(dg[0]), -0.1, 1e-6, 0.0)
            mc_close(_S, "stress 1 (device, fast)", Float64(dg[1]), 0.0, 1e-6, 0.0)
    words.append(got[0])
    words.append(got[1])


def run_checks() raises:
    var words = List[Float32]()
    check_hand(words)
    check_sorted(words)
    check_mcvar(words)
    check_stress(words)
    print("MCRISK_RISK digest", mc_digest(words))
    print("PASS mcrisk risk_check")
