# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""STL, kpss_test and select_d against their pinned statsmodels fixtures (lane oracle-G6, 2026-12-04).

Each has one file under checks/oracle_fixtures/tsa/ (tools/oracle/gen_tsa.py; the file names the reference and its
version). STL runs sequence/ops_impl.mojo `stl_impl` on a HostExec with the case's twelve words (the order of its
docstring); kpss_test and select_d run the host column's entries the operations table calls
(tsa/kpss_host_test_impl.mojo `_kpss_flags_host`, `kpss_select_d_host`; tsa/tsa_ops_host_inference.mojo) on the
series-major words. Every output is compared with the case's tolerance and reason. The files are independent units
across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_tsa.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from sequence.exec import HostExec
from sequence.ops_impl import stl_impl
from tsa.kpss_host_test_impl import _kpss_flags_host, kpss_select_d_host

comptime TSA_ORACLE_FILES = 3


def _stl(c: OracleCase) raises -> List[List[Float64]]:
    var ip = List[Int]()
    for k in range(len(c.word_names)):  # small-loop(the twelve STL words, in stl_impl's order)
        if c.word_names[k].startswith("IP_"):
            ip.append(c.word_values[k])
    var y = c.ins[0].words.copy()
    var count = len(y)
    var season = List[Float32](length=count, fill=Float32(0))
    var trend = List[Float32](length=count, fill=Float32(0))
    var weights = List[Float32](length=count, fill=Float32(0))
    var resid = List[Float32](length=count, fill=Float32(0))
    var addrs: List[Int] = [Int(y.unsafe_ptr()), Int(season.unsafe_ptr()), Int(trend.unsafe_ptr()),
                            Int(weights.unsafe_ptr()), Int(resid.unsafe_ptr())]
    var ex = HostExec()
    _ = stl_impl(ex, addrs, ip)
    var out = List[List[Float64]]()
    out.append(widen(season))
    out.append(widen(trend))
    out.append(widen(weights))
    out.append(widen(resid))
    _ = len(y)
    return out^


def _kpss(c: OracleCase) raises -> List[List[Float64]]:
    var b = c.word("B", 1)
    var y = c.ins[0].words.copy()
    var flags = List[UInt8](length=b, fill=UInt8(0))
    var stat = List[Float32](length=b, fill=Float32(0))
    _kpss_flags_host(Int(y.unsafe_ptr()), b, c.word("N", 1), c.word("D", 0), c.word("DD", 0), c.word("S", 0),
                     Float32(c.real("PVAL", 0.05)), MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(
                         flags.unsafe_ptr())), MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(
                         stat.unsafe_ptr())))
    var fl = List[Float64](length=b, fill=0.0)
    for i in range(b):  # small-loop(the series' flags)
        fl[i] = Float64(Int(flags[i]))
    var out = List[List[Float64]]()
    out.append(fl^)
    out.append(widen(stat))
    _ = len(y)
    return out^


def _select_d(c: OracleCase) raises -> List[List[Float64]]:
    var b = c.word("B", 1)
    var y = c.ins[0].words.copy()
    var chosen = List[Int32](length=b, fill=Int32(-1))
    kpss_select_d_host(Int(y.unsafe_ptr()), b, c.word("N", 1), c.word("DD", 0), c.word("S", 0), c.word("DMAX", 2),
                       Float32(c.real("PVAL", 0.05)),
                       MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(chosen.unsafe_ptr())))
    var got = List[Float64](length=b, fill=0.0)
    for i in range(b):  # small-loop(the series' orders)
        got[i] = Float64(Int(chosen[i]))
    var out = List[List[Float64]]()
    out.append(got^)
    _ = len(y)
    return out^


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        if c.op == "STL":
            results = _stl(c)
        elif c.op == "KPSS":
            results = _kpss(c)
        elif c.op == "SELECT_D":
            results = _select_d(c)
        else:
            raise Error("unknown time-series operation " + c.op)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) != len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _tsa_file(unit: Int) raises:
    var paths = oracle_index("tsa")
    var fx = oracle_read(paths[unit], "tsa")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one function's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_tsa_oracle() raises:
    var n = len(oracle_index("tsa"))
    require(n == TSA_ORACLE_FILES, "src/checks/oracle_fixtures/tsa/INDEX lists " + String(n) + " files, expected "
            + String(TSA_ORACLE_FILES))
    check_cases("tsa oracle", n, _tsa_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
