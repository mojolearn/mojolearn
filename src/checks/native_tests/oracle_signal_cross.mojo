# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The cross-spectral, time-frequency, jackknife and covariance functions against their pinned reference fixtures
(lane new-csp, 2026-12-06): checks/oracle_fixtures/signal_cross/*.oracle, written once, offline, by
tools/oracle/gen_signal_cross.py (RUN OWED: the orchestrator runs it once with --write and commits the files; its
docstring gives the words). Each case is decoded by the entry's own functions (signal/cross_entry.mojo) from request
spans built here, run by the host column's runners, and every output compared with the case's tolerance and reason.
The files are independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_signal_cross.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from signal.cross_entry import (
    cross_csd_decode, cross_tfr_decode, cross_jackknife_decode, CROSS_OP_CSD, CROSS_OP_COHERENCE,
)
from signal.host.cross_entry_host import cross_csd_host, cross_tfr_host, cross_jackknife_host
from signal.host.csp_host import csp_covariances_host
from signal.checks.cross_suite import CrossReq
from signal.mt_cross import TFR_POWER

#: one file per function: csd_array_multitaper, coherence_multitaper, tfr_array_multitaper, multitaper_jackknife,
#: covariances
comptime CROSS_ORACLE_FILES = 5


def _first(values: List[Float32], n: Int) -> List[Float64]:
    var out = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # driver-loop: over one output's cells (a copy for the comparison)
        out[i] = values[i]
    return widen(out)


def _first64(values: List[Float64], n: Int) -> List[Float64]:
    var out = List[Float64](length=n, fill=0.0)
    for i in range(n):  # driver-loop: over one output's cells (a copy for the comparison)
        out[i] = values[i]
    return out^


def _csd(c: OracleCase, op: Int) raises -> List[List[Float64]]:
    var r = CrossReq()
    var e = c.word("E", 1)
    var ch = c.word("C", 1)
    var t = c.word("T", 1)
    r.x = c.ins[0].words.copy()
    var keep = t // 2 + 1
    r.out = List[Float32](length=keep * ch * ch, fill=Float32(0))
    r.out_im = List[Float32](length=keep * ch * ch, fill=Float32(0))
    r.freqs = List[Float64](length=keep, fill=0.0)
    r.a[0] = Int(r.x.unsafe_ptr())
    r.a[1] = Int(r.out.unsafe_ptr())
    r.a[2] = Int(r.freqs.unsafe_ptr())
    r.a[3] = Int(r.sizes.unsafe_ptr())
    r.a[4] = Int(r.out_im.unsafe_ptr()) if op == CROSS_OP_CSD else 0
    r.q[0] = e
    r.q[1] = ch
    r.q[2] = t
    r.q[3] = c.word("LOW_BIAS", 1)
    r.q[5] = -1
    r.q[6] = len(r.out)
    r.q[7] = keep
    r.q[8] = 250
    r.f[0] = c.real("SFREQ", 1.0)
    r.f[1] = c.real("FMIN", 0.0)
    r.f[2] = c.real("FMAX", 1.0e308)
    r.f[3] = c.real("BW", -1.0)
    r.f[5] = -1.0e308
    r.f[6] = 1.0e308
    cross_csd_host(cross_csd_decode(op, r.words()), Int(r.result.unsafe_ptr()))
    var nf = Int(r.sizes[0])
    var out = List[List[Float64]]()
    out.append(_first(r.out, nf * ch * ch))
    if op == CROSS_OP_CSD:
        out.append(_first(r.out_im, nf * ch * ch))
    out.append(_first64(r.freqs, nf))
    return out^


def _tfr(c: OracleCase) raises -> List[List[Float64]]:
    var r = CrossReq()
    var e = c.word("E", 1)
    var ch = c.word("C", 1)
    var t = c.word("T", 1)
    var nf = c.word("F", 1)
    var output = c.word("OUTPUT", TFR_POWER)
    r.x = c.ins[0].words.copy()
    r.freqs = c.ins[1].wide.copy()
    r.cycles = [c.real("NCYC", 7.0)]
    var words = ch * nf * t * (e if output == TFR_POWER else 1)
    r.out = List[Float32](length=words, fill=Float32(0))
    r.a[0] = Int(r.x.unsafe_ptr())
    r.a[1] = Int(r.freqs.unsafe_ptr())
    r.a[2] = Int(r.cycles.unsafe_ptr())
    r.a[3] = Int(r.out.unsafe_ptr())
    r.q[0] = e
    r.q[1] = ch
    r.q[2] = t
    r.q[3] = nf
    r.q[4] = 1
    r.q[5] = c.word("ZERO_MEAN", 1)
    r.q[6] = 1
    r.q[7] = 1
    r.q[8] = output
    r.q[9] = words
    r.f[0] = c.real("SFREQ", 1.0)
    r.f[1] = c.real("TB", 4.0)
    cross_tfr_host(cross_tfr_decode(r.words()))
    var out = List[List[Float64]]()
    out.append(widen(r.out))
    return out^


def _jk(c: OracleCase) raises -> List[List[Float64]]:
    var r = CrossReq()
    var s = c.word("S", 1)
    var t = c.word("T", 1)
    r.x = c.ins[0].words.copy()
    var keep = t // 2 + 1
    r.out = List[Float32](length=s * keep, fill=Float32(0))
    r.out2 = List[Float32](length=s * keep, fill=Float32(0))
    r.out3 = List[Float32](length=s * keep, fill=Float32(0))
    r.out4 = List[Float32](length=s * keep, fill=Float32(0))
    r.freqs = List[Float64](length=keep, fill=0.0)
    r.a[0] = Int(r.x.unsafe_ptr())
    r.a[1] = Int(r.out.unsafe_ptr())
    r.a[2] = Int(r.out2.unsafe_ptr())
    r.a[3] = Int(r.out3.unsafe_ptr())
    r.a[4] = Int(r.out4.unsafe_ptr())
    r.a[5] = Int(r.freqs.unsafe_ptr())
    r.a[6] = Int(r.sizes.unsafe_ptr())
    r.q[0] = s
    r.q[1] = t
    r.q[2] = c.word("LOW_BIAS", 1)
    r.q[5] = s * keep
    r.q[6] = keep
    r.f[0] = c.real("SFREQ", 1.0)
    r.f[2] = 1.0e308
    r.f[3] = c.real("BW", -1.0)
    r.f[4] = 0.05
    cross_jackknife_host(cross_jackknife_decode(r.words()), Int(r.result.unsafe_ptr()))
    var out = List[List[Float64]]()
    out.append(_first(r.out2, s * Int(r.sizes[0])))
    return out^


def _covs(c: OracleCase) raises -> List[List[Float64]]:
    var e = c.word("E", 1)
    var ch = c.word("C", 1)
    var t = c.word("T", 1)
    var x = c.ins[0].words.copy()
    var dst = List[Float32](length=e * ch * ch, fill=Float32(0))
    _ = csp_covariances_host(Int(x.unsafe_ptr()), e, ch, t, c.word("EST", 1), Int(dst.unsafe_ptr()))
    var out = List[List[Float64]]()
    out.append(widen(dst))
    _ = x^
    return out^


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        if c.op == "CSD":
            results = _csd(c, CROSS_OP_CSD)
        elif c.op == "COH":
            results = _csd(c, CROSS_OP_COHERENCE)
        elif c.op == "TFR":
            results = _tfr(c)
        elif c.op == "JK":
            results = _jk(c)
        elif c.op == "COVS":
            results = _covs(c)
        else:
            raise Error(c.label() + ": unknown op " + c.op)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    for o in range(min(len(c.outs), len(results))):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _cross_file(unit: Int) raises:
    var paths = oracle_index("signal_cross")
    var fx = oracle_read(paths[unit], "signal_cross")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one function's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_signal_cross_oracle() raises:
    var n = len(oracle_index("signal_cross"))
    require(n == CROSS_ORACLE_FILES, "src/checks/oracle_fixtures/signal_cross/INDEX lists " + String(n)
            + " files, expected " + String(CROSS_ORACLE_FILES))
    check_cases("signal cross oracle", n, _cross_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
