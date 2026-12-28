# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The cross-spectral, time-frequency, jackknife and covariance functions' device column equals the host column BIT
FOR BIT (lane new-csp, 2026-12-06): the requests of signal/checks/cross_suite.mojo through
signal/device/cross_entry_device.mojo's runners and signal/host/cross_entry_host.mojo's; every output word must be
the same word (the same bodies; the spectra from NEW-SIGNAL's runners, whose device == host check is its own)."""
from std.testing import TestSuite
from core.neural_context import process_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from checks.native_tests.testsuite_cases import require
from signal.cross_entry import cross_csd_decode, cross_tfr_decode, cross_jackknife_decode, CROSS_OP_CSD, CROSS_OP_COHERENCE
from signal.host.cross_entry_host import cross_csd_host, cross_tfr_host, cross_jackknife_host
from signal.device.cross_entry_device import cross_csd_device, cross_tfr_device, cross_jackknife_device
from signal.host.csp_host import csp_covariances_host
from signal.device.csp_device import csp_covariances_device
from signal.checks.cross_suite import CrossReq, cross_req_csd, cross_req_tfr, cross_req_jackknife
from signal.mt_cross import TFR_POWER, TFR_AVG_POWER, TFR_ITC

comptime _SLOT = (
    "MojolearnXSignalContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXSignalContextFastV1"
)


def _same(a: List[Float32], b: List[Float32], what: String) raises:
    require(len(a) == len(b), what + ": lengths differ")
    for i in range(len(a)):
        require(a[i] == b[i] or (a[i] != a[i] and b[i] != b[i]), what + ": device != host at word " + String(i))


def test_csd_and_coherence_device_equals_host() raises:
    var ctx = process_ctx[_SLOT]()
    for op in range(2):  # CSD, coherence
        var h = cross_req_csd(op, False)
        var d = cross_req_csd(op, False)
        cross_csd_host(cross_csd_decode(op, h.words()), Int(h.result.unsafe_ptr()))
        cross_csd_device(ctx, cross_csd_decode(op, d.words()), Int(d.result.unsafe_ptr()))
        _same(h.out, d.out, "op " + String(op) + " real / coherence")
        if op == CROSS_OP_CSD:
            _same(h.out_im, d.out_im, "CSD imaginary")


def test_tfr_device_equals_host() raises:
    var ctx = process_ctx[_SLOT]()
    var outputs: List[Int] = [TFR_POWER, TFR_AVG_POWER, TFR_ITC]
    for k in range(len(outputs)):
        var h = cross_req_tfr(outputs[k], 2)
        var d = cross_req_tfr(outputs[k], 2)
        cross_tfr_host(cross_tfr_decode(h.words()))
        cross_tfr_device(ctx, cross_tfr_decode(d.words()))
        _same(h.out, d.out, "tfr output " + String(outputs[k]))


def test_jackknife_device_equals_host() raises:
    var ctx = process_ctx[_SLOT]()
    var h = cross_req_jackknife()
    var d = cross_req_jackknife()
    cross_jackknife_host(cross_jackknife_decode(h.words()), Int(h.result.unsafe_ptr()))
    cross_jackknife_device(ctx, cross_jackknife_decode(d.words()), Int(d.result.unsafe_ptr()))
    _same(h.out, d.out, "jackknife psd")
    _same(h.out2, d.out2, "jackknife variance")
    _same(h.out3, d.out3, "jackknife lower")
    _same(h.out4, d.out4, "jackknife upper")


def test_covariances_device_equals_host() raises:
    var ctx = process_ctx[_SLOT]()
    var x = List[Float32]()
    for i in range(3 * 4 * 50):
        x.append(Float32(((i * 37) % 101) - 50) / Float32(17))
    for est in range(9):  # (COVS_* and XD_SCH .. XD_TYL; 'mcd' fits a member, which the verify tests reach)
        var h = List[Float32](length=3 * 16, fill=Float32(0))
        var d = List[Float32](length=3 * 16, fill=Float32(0))
        var on_host = csp_covariances_host(Int(x.unsafe_ptr()), 3, 4, 50, est, Int(h.unsafe_ptr()))
        var on_device = csp_covariances_device(ctx, Int(x.unsafe_ptr()), 3, 4, 50, est, Int(d.unsafe_ptr()))
        if on_host.cut != on_device.cut:
            raise Error("covariances estimator " + String(est) + ": the columns differ on which epochs arrived")
        _same(h, d, "covariances estimator " + String(est))
    _ = x^  # (audit lane cxb-checks, 2026-12-11) the last device call reads x through its address


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
