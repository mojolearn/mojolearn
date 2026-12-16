# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The pharmacometrics matrix exponentials against their pinned reference fixtures (lane oracle-G1, 2026-12-04).

`pharmacometrics.expm` and `pharmacometrics.expm_multiply` each have one file under
checks/oracle_fixtures/pharmacometrics/ (written once, offline, by tools/oracle/gen_pharmacometrics.py from SciPy). A
case gives the float32 matrices (row-major, as the door hands them), the initial states, inputs and times; this check
runs pkpd/pkpd_host_run.mojo `pkpd_expm_host` / `pkpd_expm_affine_host` (the host column of the door's call) and
compares every value with the case's tolerance and reason. Every unit's status word must be PK_EXPM_OK. The files are
independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_pharmacometrics.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from pkpd.codes import PK_EXPM_OK
from pkpd.pkpd_host_run import pkpd_expm_host, pkpd_expm_affine_host

comptime PHARMACOMETRICS_ORACLE_FILES = 2


def _run_case(c: OracleCase) raises:
    var b = c.word("B", 1)
    var n = c.word("N", 1)
    var m = c.word("M", 1)
    var affine = c.op == "PK_EXPM_AFFINE"
    if not affine and c.op != "PK_EXPM":
        raise Error("unknown pharmacometrics operation " + c.op)
    var ins = List[List[Float32]]()
    for s in range(len(c.ins)):  # small-loop(the call's input slots)
        ins.append(c.ins[s].words.copy())
    var units = b * m if affine else b
    var dst = List[Float32](length=max(units * (n if affine else n * n), 1), fill=Float32(0))
    var status = List[Int32](length=max(units, 1), fill=Int32(-1))
    var addrs = List[Int]()
    var words = List[Int]()
    words.append(b)
    words.append(n)
    if affine:
        words.append(m)
        for s in range(4):  # small-loop(A, x0, u, times)
            addrs.append(Int(ins[s].unsafe_ptr()))
    else:
        addrs.append(Int(ins[0].unsafe_ptr()))
    addrs.append(Int(dst.unsafe_ptr()))
    addrs.append(Int(status.unsafe_ptr()))
    try:
        if affine:
            pkpd_expm_affine_host(Int(addrs.unsafe_ptr()), Int(words.unsafe_ptr()))
        else:
            pkpd_expm_host(Int(addrs.unsafe_ptr()), Int(words.unsafe_ptr()))
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    for u in range(units):  # small-loop(the call's units)
        require(Int(status[u]) == PK_EXPM_OK, c.label() + ": unit " + String(u) + " status " + String(status[u]))
    var got = List[Float64](length=len(dst), fill=0.0)
    for i in range(len(dst)):  # driver-loop: over the result words (a widening copy for the comparison)
        got[i] = Float64(dst[i])
    oracle_check_out(c, 0, got)
    _ = len(ins)
    _ = len(addrs)
    _ = len(words)


def _pmx_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("pharmacometrics")
    var fx = oracle_read(paths[unit], "pharmacometrics")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each one call)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_pharmacometrics_oracle() raises:
    var n = len(oracle_index("pharmacometrics"))
    require(n == PHARMACOMETRICS_ORACLE_FILES, "src/checks/oracle_fixtures/pharmacometrics/INDEX lists " + String(n)
            + " files, expected " + String(PHARMACOMETRICS_ORACLE_FILES))
    check_cases("pharmacometrics oracle", n, _pmx_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
