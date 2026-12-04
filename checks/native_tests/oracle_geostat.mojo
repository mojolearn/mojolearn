# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The geostatistics family against its pinned reference fixtures (lane oracle-G2, 2026-12-04).

`VariogramModel` (variogram / covariance) and `vario_estimate`, one file each under checks/oracle_fixtures/geostat/
(written once, offline, by tools/oracle/gen_geostat.py; each file names its reference). A case writes the request the
door writes (geostat/run.mojo `EvalRequest`, `VarioRequest`) and runs it on the host column (`run_host`). The files
are independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_geostat.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from geostat.run import EvalRequest, ModelWords, VarioRequest, run_host

#: One file per public name of the family covered here.
comptime GEOSTAT_ORACLE_FILES = 2


def _run(c: OracleCase) raises -> List[List[Float64]]:
    var res = List[List[Float64]]()
    if c.op == "GEO_EVAL":
        var h = c.ins[0].words.copy()
        var dst = List[Float32](length=max(len(h), 1), fill=Float32(0))
        var q = EvalRequest(ModelWords(c.word("KIND", 1), c.word("NU", 1), Float32(c.real("PSILL", 1.0)),
                                       Float32(c.real("RANGE", 1.0)), Float32(c.real("NUGGET", 0.0))),
                            c.word("WHICH", 0), len(h), Int(h.unsafe_ptr()), Int(dst.unsafe_ptr()))
        var w = q.write()
        run_host(w.address(), w.count())
        _ = w^
        _ = len(h)
        res.append(widen(dst))
        return res^
    if c.op == "GEO_VARIO":
        var n = c.word("N", 1)
        var d = c.word("D", 1)
        var nb = c.word("NB", 1)
        var pos = c.ins[0].words.copy()
        var z = c.ins[1].words.copy()
        var edges = c.ins[2].words.copy()
        var dirs = List[Float32](length=max(d, 1), fill=Float32(0))
        var gamma = List[Float32](length=nb, fill=Float32(0))
        var mean_h = List[Float32](length=nb, fill=Float32(0))
        var pairs = List[Int64](length=nb, fill=Int64(0))
        var q = VarioRequest(n, d, Int(pos.unsafe_ptr()), Int(z.unsafe_ptr()), nb, Int(edges.unsafe_ptr()), 1, 1,
                             Int(dirs.unsafe_ptr()), Float32(0.0), Float32(0.0), 0, c.word("CRESSIE", 0),
                             Int(gamma.unsafe_ptr()), Int(mean_h.unsafe_ptr()), Int(pairs.unsafe_ptr()))
        var w = q.write()
        run_host(w.address(), w.count())
        _ = w^
        _ = len(pos)
        _ = len(z)
        _ = len(edges)
        _ = len(dirs)
        var counts = List[Float64](length=nb, fill=0.0)
        for k in range(nb):  # driver-loop: over bins (a widening copy)
            counts[k] = Float64(Int(pairs[k]))
        res.append(widen(gamma))
        res.append(widen(mean_h))
        res.append(counts^)
        return res^
    raise Error("unknown geostat operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) > len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _geostat_file(unit: Int) raises:
    var paths = oracle_index("geostat")
    var fx = oracle_read(paths[unit], "geostat")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_geostat_oracle() raises:
    var n = len(oracle_index("geostat"))
    require(n == GEOSTAT_ORACLE_FILES, "checks/oracle_fixtures/geostat/INDEX lists " + String(n) + " files, expected "
            + String(GEOSTAT_ORACLE_FILES))
    check_cases("geostat oracle", n, _geostat_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
