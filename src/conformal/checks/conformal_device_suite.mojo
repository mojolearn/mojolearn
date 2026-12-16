# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The conformal family's device-versus-host checks (lane cov-nf-c-gpu-conformal, 2026-12-01, the GPU-gap round):
every request op of conformal/request.mojo runs on the host column (conformal/run.mojo) and on the device column
(conformal/device.mojo) over the same small inputs, and every output word must be the same word. On a CPU-column
build (no device) only the host side runs, as a smoke of the request form. The standalone wrapper is
conformal/checks/conformal_device_check.mojo (moved to checks/native_tests/ by the integrator, as the suite's).

Inputs are exact dyadic words built from integers (no rounding anywhere in the fixtures): calibration targets and
predictions with many tied residuals, positive scales, four-class probabilities summing to one exactly, two levels.
"""
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from core.d64_words import dw
from conformal.request import (
    ConfReq, CR_SPLIT, CR_SORTED_IV, CR_CLASS, CR_CLASS_SETS, CR_REG_COVERAGE, CR_REG_WIDTH, CR_CLASS_COVERAGE,
    CR_CLASS_WIDTH, CR_FOLDS, CR_CROSS, CR_CROSS_IV, CR_AGGREGATE, CR_CQR, CR_CQR_IV, CR_ACI,
)
from conformal.run import run_host
from conformal.device import run_device

comptime _M = 37
comptime _N = 11
comptime _K = 4
comptime _NL = 2
comptime _FOLDS = 3


def _vals(n: Int, mul: Int, add: Int, mod: Int, scale: Float64, shift: Float64) -> List[Float64]:
    """n exact words ((i * mul + add) mod `mod`) * scale + shift (scale a power of two)."""
    var out = List[Float64](length=max(n, 1), fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        out[i] = Float64((i * mul + add) % mod) * scale + shift
    return out^


def _proba(n: Int, salt: Int) -> List[Float64]:
    """n rows of four probabilities in sixteenths, summing to one exactly (ties on purpose)."""
    var out = List[Float64](length=n * _K, fill=0.0)
    for i in range(n):  # small-loop(fixture rows)
        var a = (i * 3 + salt) % 6
        var b = (i * 5 + salt) % 5
        var c = (i * 7 + salt) % 4
        out[i * _K] = Float64(a) / 16.0
        out[i * _K + 1] = Float64(b) / 16.0
        out[i * _K + 2] = Float64(c) / 16.0
        out[i * _K + 3] = Float64(16 - a - b - c) / 16.0
    return out^


def _a(v: List[Float64]) -> Int:
    return Int(v.unsafe_ptr())


struct _Outs(Movable):
    """The output buffers of one side (five float64 slots and one byte slot, sized generously)."""
    var f: List[List[Float64]]
    var b: List[UInt8]
    var i: List[Int32]

    def __init__(out self, words: Int):
        self.f = List[List[Float64]]()
        for _ in range(5):  # small-loop(output slots)
            self.f.append(List[Float64](length=words, fill=-7.0))
        self.b = List[UInt8](length=words, fill=UInt8(9))
        self.i = List[Int32](length=words, fill=Int32(-9))


def _bind(mut q: ConfReq, outs: _Outs, bytes_out: Bool, ints_out: Bool):
    q.out0 = Int(outs.f[0].unsafe_ptr())
    if bytes_out:
        q.out0 = Int(outs.b.unsafe_ptr())
    if ints_out:
        q.out0 = Int(outs.i.unsafe_ptr())
    q.out1 = Int(outs.f[1].unsafe_ptr())
    q.out2 = Int(outs.f[2].unsafe_ptr())
    q.out3 = Int(outs.f[3].unsafe_ptr())
    q.out4 = Int(outs.f[4].unsafe_ptr())


def _same(host: _Outs, dev: _Outs, what: String) raises:
    for s in range(5):  # small-loop(output slots)
        for j in range(len(host.f[s])):  # every word of the slot
            require(dw(host.f[s][j]) == dw(dev.f[s][j]), what + ": float slot " + String(s) + " word " + String(j)
                    + " differs between the device and the host")
    for j in range(len(host.b)):  # every byte
        require(host.b[j] == dev.b[j], what + ": set byte " + String(j) + " differs")
    for j in range(len(host.i)):  # every int
        require(host.i[j] == dev.i[j], what + ": fold " + String(j) + " differs")


def _both(mut q: ConfReq, what: String, bytes_out: Bool = False, ints_out: Bool = False) raises:
    """Run `q` on the host and (on a device build) on the device; every output word must agree."""
    comptime WORDS = 4 * _M * _K * _NL
    var host = _Outs(WORDS)
    _bind(q, host, bytes_out, ints_out)
    var hw = q.words()
    run_host(Int(hw.unsafe_ptr()), len(hw))
    comptime if not CPU_COLUMN_BUILD:
        var dev = _Outs(WORDS)
        _bind(q, dev, bytes_out, ints_out)
        var dwds = q.words()
        run_device(Int(dwds.unsafe_ptr()), len(dwds))
        _same(host, dev, what)
        _ = len(dwds)
    _ = len(hw)


def run_checks() raises:
    var y = _vals(_M, 7, 3, 29, 0.25, 0.0)
    var yh = _vals(_M, 5, 1, 23, 0.25, 0.5)
    var sig = _vals(_M, 3, 2, 7, 0.125, 0.5)
    var yt = _vals(_N, 11, 4, 19, 0.25, 0.25)
    var st = _vals(_N, 3, 1, 7, 0.125, 0.5)
    var lv: List[Float64] = [0.8, 0.9]
    # split regression: absolute and normalized, clipped and infinite
    for normalized in range(2):  # small-loop(the two scores)
        for clip in range(2):  # small-loop(clip or infinite ends)
            var q = ConfReq(CR_SPLIT)
            q.in0 = _a(y)
            q.in1 = _a(yh)
            q.in2 = _a(sig) if normalized == 1 else 0
            q.in3 = _a(yt)
            q.in4 = _a(st) if normalized == 1 else 0
            q.levels = _a(lv)
            q.m = _M
            q.n = _N
            q.nl = _NL
            q.flag = normalized
            q.clip = clip
            _both(q, "split")
    var sorted = _vals(_M, 1, 0, 1000, 0.25, 0.0)
    var q2 = ConfReq(CR_SORTED_IV)
    q2.in0 = _a(sorted)
    q2.in3 = _a(yt)
    q2.levels = _a(lv)
    q2.m = _M
    q2.n = _N
    q2.nl = _NL
    q2.clip = 1
    _both(q2, "sorted intervals")
    # classification: LAC, APS (each last-label rule), RAPS (given and estimated k_reg)
    var pc = _proba(_M, 1)
    var pt = _proba(_N, 2)
    var codes = _vals(_M, 3, 1, _K, 1.0, 0.0)
    for which in range(6):  # small-loop(score kinds and rules)
        var q = ConfReq(CR_CLASS)
        q.in0 = _a(pc)
        q.in1 = _a(codes)
        q.in3 = _a(pt)
        q.levels = _a(lv)
        q.m = _M
        q.n = _N
        q.nl = _NL
        q.k = _K
        q.kind = 0 if which == 0 else (1 if which < 4 else 2)
        q.last = (which - 1) if (which >= 1 and which <= 3) else 1
        q.kreg = 1 if which == 4 else -1
        q.w0 = dw(0.0625)
        q.seed = UInt64(17 + which)
        _both(q, "class which " + String(which), bytes_out=True)
    var qw: List[Float64] = [0.75, 0.875]
    var kw: List[Float64] = [1.0, 2.0]
    var q4 = ConfReq(CR_CLASS_SETS)
    q4.in0 = _a(qw)
    q4.in1 = _a(kw)
    q4.in3 = _a(pt)
    q4.n = _N
    q4.k = _K
    q4.nl = _NL
    q4.kind = 2
    q4.last = 2
    q4.w0 = dw(0.0625)
    q4.seed = UInt64(5)
    _both(q4, "class sets", bytes_out=True)
    # metrics over a fixed interval block and set block
    var iv = List[Float64](length=_N * 2 * _NL, fill=0.0)
    for i in range(_N):  # small-loop(rows)
        for l in range(_NL):  # small-loop(levels)
            iv[(2 * i) * _NL + l] = yt[i] - Float64(l + 1) * 0.5
            iv[(2 * i + 1) * _NL + l] = yt[i] + Float64((i % 3) * (l + 1)) * 0.25
    var sets = List[UInt8](length=_N * _K * _NL, fill=0)
    for j in range(len(sets)):  # small-loop(bytes)
        sets[j] = UInt8(1) if (j * 5 + 1) % 3 == 0 else UInt8(0)
    var tcodes = _vals(_N, 1, 0, _K, 1.0, 0.0)
    var q5 = ConfReq(CR_REG_COVERAGE)
    q5.in0 = _a(yt)
    q5.in1 = _a(iv)
    q5.n = _N
    q5.nl = _NL
    _both(q5, "regression coverage")
    var q6 = ConfReq(CR_REG_WIDTH)
    q6.in1 = _a(iv)
    q6.n = _N
    q6.nl = _NL
    _both(q6, "regression width")
    var q7 = ConfReq(CR_CLASS_COVERAGE)
    q7.in0 = _a(tcodes)
    q7.in2 = Int(sets.unsafe_ptr())
    q7.n = _N
    q7.k = _K
    q7.nl = _NL
    _both(q7, "class coverage")
    var q8 = ConfReq(CR_CLASS_WIDTH)
    q8.in2 = Int(sets.unsafe_ptr())
    q8.n = _N
    q8.k = _K
    q8.nl = _NL
    _both(q8, "class width")
    # folds: shuffled and leave-one-out
    for loo in range(2):  # small-loop(the two fold rules)
        var q = ConfReq(CR_FOLDS)
        q.n = _M
        q.k = _M if loo == 1 else _FOLDS
        q.seed = UInt64(23)
        _both(q, "folds", ints_out=True)
    # cross-conformal: each method, from the array request and from stored residuals
    var fw = _vals(_M, 1, 0, _FOLDS, 1.0, 0.0)
    var mu = _vals(_FOLDS * _N, 13, 2, 31, 0.25, 0.0)
    for method in range(3):  # small-loop(plus, minmax, base)
        var q = ConfReq(CR_CROSS)
        q.in0 = _a(y)
        q.in1 = _a(yh)
        q.in2 = _a(fw)
        q.in3 = _a(mu)
        q.in4 = _a(yt) if method == 2 else 0
        q.levels = _a(lv)
        q.n = _M
        q.k = _FOLDS
        q.m = _N
        q.nl = _NL
        q.kind = method
        q.clip = 1
        _both(q, "cross method " + String(method))
        var r = ConfReq(CR_CROSS_IV)
        r.in0 = _a(y)
        r.in5 = _a(sorted)
        r.in2 = _a(fw)
        r.in3 = _a(mu)
        r.in4 = _a(yt) if method == 2 else 0
        r.levels = _a(lv)
        r.n = _M
        r.k = _FOLDS
        r.m = _N
        r.nl = _NL
        r.kind = method
        _both(r, "cross intervals method " + String(method))
    for how in range(2):  # small-loop(mean, median)
        var q = ConfReq(CR_AGGREGATE)
        q.in3 = _a(mu)
        q.k = _FOLDS
        q.m = _N
        q.kind = how
        _both(q, "aggregate " + String(how))
    # conformalized quantile regression: symmetric and per-tail
    var lo = _vals(_M, 5, 0, 17, 0.25, -1.0)
    var hi = _vals(_M, 3, 4, 13, 0.25, 1.0)
    for symmetric in range(2):  # small-loop(the two corrections)
        var q = ConfReq(CR_CQR)
        q.in0 = _a(y)
        q.in1 = _a(lo)
        q.in2 = _a(hi)
        q.in3 = _a(yt)
        q.in4 = _a(st)
        q.m = _M
        q.n = _N
        q.w0 = dw(0.8)
        q.flag = symmetric
        q.clip = 1
        _both(q, "cqr " + String(symmetric))
        var r = ConfReq(CR_CQR_IV)
        r.in0 = _a(lo)
        r.in1 = _a(hi)
        r.in2 = _a(sorted)
        r.in3 = _a(yt)
        r.in4 = _a(st)
        r.m = _M
        r.n = _N
        r.w0 = dw(0.8)
        r.flag = symmetric
        _both(r, "cqr intervals " + String(symmetric))
    # adaptive conformal inference: every earlier step, and a window
    for window in range(2):  # small-loop(no window, window 5)
        var q = ConfReq(CR_ACI)
        q.in0 = _a(y)
        q.in1 = _a(yh)
        q.n = _M
        q.w0 = dw(0.9)
        q.w1 = dw(0.25)
        q.kreg = 5 * window
        _both(q, "aci " + String(window))
    _ = len(y)
    _ = len(yh)
    _ = len(sig)
    _ = len(yt)
    _ = len(st)
    _ = len(lv)
    _ = len(sorted)
    _ = len(pc)
    _ = len(pt)
    _ = len(codes)
    _ = len(qw)
    _ = len(kw)
    _ = len(iv)
    _ = len(sets)
    _ = len(tcodes)
    _ = len(fw)
    _ = len(mu)
    _ = len(lo)
    _ = len(hi)
