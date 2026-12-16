# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The spectral estimators' device column equals the host column BIT FOR BIT (lane new-signal, 2026-12-06): dpss
(with ratios, every norm), psd_array_multitaper (fixed and adaptive weights, complex output, the F-test) and the
Lomb-Scargle family run through signal/device/*'s runners and signal/host/*'s on the same inputs; every output word
must be the same word (the one-body rule: the same bodies over float64 words and pinned float32 forms)."""
from std.math import sin, cos
from std.testing import TestSuite
from core.d64_words import dw
from core.neural_context import process_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from checks.native_tests.testsuite_cases import require
from signal.design_words import DW
from signal.dpss import DPSS_NORM_L2, DPSS_NORM_APPROXIMATE, DPSS_NORM_SUBSAMPLE
from signal.host.dpss_host import dpss_host
from signal.device.dpss_device import dpss_run_device
from signal.multitaper import MT_OUTPUT_POWER, MT_OUTPUT_COMPLEX, mt_plan
from signal.host.mt_host import MtRequest, mt_run_host, MT_OUTPUT_FTEST
from signal.device.mt_device import mt_run_device
from signal.host.ls_host import LsRequest, ls_run_host, LS_OP_PERIODOGRAM, LS_OP_MODEL, LS_OP_FAP
from signal.device.ls_device import ls_run_device
from signal.lombscargle import LS_NORM_POWER, LS_NORM_AMPLITUDE

comptime _SLOT = (
    "MojolearnXSignalContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXSignalContextFastV1"
)


def test_dpss_device_equals_host() raises:
    var ctx = process_ctx[_SLOT]()
    for norm in range(3):  # approximate, subsample, l2
        var m = 96
        var k = 5
        var h = List[UInt64](length=k * m, fill=0)
        var hr = List[UInt64](length=k, fill=0)
        var d = List[UInt64](length=k * m, fill=0)
        var dr = List[UInt64](length=k, fill=0)
        dpss_host(m, dw(2.5), k, norm, False, True, DW(unsafe_from_address=Int(h.unsafe_ptr())),
                  DW(unsafe_from_address=Int(hr.unsafe_ptr())))
        dpss_run_device(ctx, m, dw(2.5), k, norm, False, True, Int(d.unsafe_ptr()), Int(dr.unsafe_ptr()))
        for i in range(k * m):
            require(h[i] == d[i], "dpss device != host, norm " + String(norm) + " word " + String(i))
        for i in range(k):
            require(hr[i] == dr[i], "dpss ratios device != host at " + String(i))


def _mt_both(output: Int, adaptive: Bool, s: Int = 4, t: Int = 250) raises:
    var ctx = process_ctx[_SLOT]()
    var x = List[Float32](length=s * t, fill=Float32(0))
    for i in range(s * t):
        x[i] = Float32(sin(0.21 * Float64(i)) + 0.3 * cos(2.7 * Float64(i % 31)))
    var plan = mt_plan(t, 250.0, True, 4.0, 1.0, 100.0)
    var words = 2 * s * plan.kmax * max(plan.nf, 1)
    var yh = List[Float32](length=words, fill=Float32(0))
    var yd = List[Float32](length=words, fill=Float32(0))
    var ah = List[Float32](length=words, fill=Float32(0))
    var ad = List[Float32](length=words, fill=Float32(0))
    var wh = List[Float64](length=plan.kmax, fill=0.0)
    var wd = List[Float64](length=plan.kmax, fill=0.0)
    var rh = MtRequest()
    rh.x = Int(x.unsafe_ptr())
    rh.signals = s
    rh.n_times = t
    rh.half_nbw = plan.half_nbw
    rh.kmax = plan.kmax
    rh.f_lo = plan.f_lo
    rh.nf = plan.nf
    rh.output = output
    rh.adaptive = adaptive
    var rd = rh.copy()
    rh.y = Int(yh.unsafe_ptr())
    rh.amp = Int(ah.unsafe_ptr())
    rh.weights = Int(wh.unsafe_ptr())
    rd.y = Int(yd.unsafe_ptr())
    rd.amp = Int(ad.unsafe_ptr())
    rd.weights = Int(wd.unsafe_ptr())
    mt_run_host(rh)
    mt_run_device(ctx, rd)
    # (audit lane cxb-checks, 2026-12-11) the runs write the adaptive weights through rh.weights / rd.weights: named
    # after them, or the lists are freed at their last named use above and the runs write freed storage (AGENTS.md
    # part 6)
    _ = wh^
    _ = wd^
    require(rh.kk == rd.kk and rh.warn == rd.warn, "multitaper: device and host keep different tapers or warnings")
    for i in range(words):
        require(yh[i] == yd[i], "multitaper device != host (output " + String(output) + ") at " + String(i))
        require(ah[i] == ad[i], "multitaper amplitudes device != host at " + String(i))
    _ = x^


def test_multitaper_device_equals_host() raises:
    _mt_both(MT_OUTPUT_POWER, False)
    _mt_both(MT_OUTPUT_POWER, True)
    # (audit-new-signal) one long signal: the adaptive block's threads stride over 640 kept frequencies (> its 256)
    _mt_both(MT_OUTPUT_POWER, True, 1, 1600)
    _mt_both(MT_OUTPUT_COMPLEX, False)
    _mt_both(MT_OUTPUT_FTEST, False)


def test_lombscargle_device_equals_host() raises:
    var ctx = process_ctx[_SLOT]()
    var n = 70
    var x = List[Float64]()
    var y = List[Float64]()
    var f = List[Float64]()
    for i in range(n):
        x.append(51000.0 + 0.7 * Float64(i) + 0.01 * Float64((i * 13) % 17))
        y.append(sin(0.9 * x[i]) + 0.1 * Float64(i % 5))
    for j in range(150):
        f.append(0.05 + 0.02 * Float64(j))
    for op in range(3):
        for norm in range(3):
            var count = 2 * len(f) if norm == LS_NORM_AMPLITUDE else len(f)
            if op == LS_OP_MODEL:
                count = n
            var h = List[Float64](length=count, fill=0.0)
            var d = List[Float64](length=count, fill=0.0)
            var r = LsRequest()
            r.op = op
            r.x = Int(x.unsafe_ptr())
            r.y = Int(y.unsafe_ptr())
            r.n = n
            r.freqs = Int(f.unsafe_ptr())
            r.nfreq = len(f)
            r.norm = norm
            r.floating = norm != LS_NORM_POWER
            r.freq = dw(0.9)
            r.t_fit = Int(x.unsafe_ptr())
            r.n_fit = n
            r.power = Int(f.unsafe_ptr())
            r.n_power = len(f)
            r.fmax = dw(3.0)
            r.method = norm
            var rd = r.copy()
            r.dst = Int(h.unsafe_ptr())
            rd.dst = Int(d.unsafe_ptr())
            ls_run_host(r)
            ls_run_device(ctx, rd)
            for i in range(count):
                require(h[i] == d[i] or (h[i] != h[i] and d[i] != d[i]), "lombscargle op " + String(op) + " norm "
                        + String(norm) + ": device != host at " + String(i))
    # (audit lane cxb-checks, 2026-12-11) the last runs read x, y and f through the request's addresses
    _ = x^
    _ = y^
    _ = f^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
