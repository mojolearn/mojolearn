# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The decomposition family's closed forms against their pinned fixtures (lane oracle-G3, 2026-12-04).

`johnson_lindenstrauss_min_dim` has one file under checks/oracle_fixtures/decomposition/ (written once, offline, by
tools/oracle/gen_decomposition.py from scikit-learn; the file names the reference and its version). This check
calls the bound the public function and the random projections' n_components='auto' both use
(x_decomp/jl_run.mojo `jl_bound`) and truncates it toward zero as the door publishes it
(bindings/jl_native_pack.mojo `_jl_publish`), then compares the integer exactly.

    pixi run mojo run -I . checks/native_tests/oracle_decomposition.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from x_decomp.jl_run import jl_bound

comptime DECOMPOSITION_ORACLE_FILES = 1


def _run(c: OracleCase) raises -> List[List[Float64]]:
    var out = List[List[Float64]]()
    if c.op == "JL_MIN_DIM":
        var bound = jl_bound(c.real("EPS", 0.0), c.real("N", 0.0))
        var whole: List[Float64] = [Float64(Int(Int64(bound)))]
        out.append(whole^)
        return out^
    raise Error("unknown decomposition operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _decomposition_file(unit: Int) raises:
    var paths = oracle_index("decomposition")
    var fx = oracle_read(paths[unit], "decomposition")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_decomposition_oracle() raises:
    var n = len(oracle_index("decomposition"))
    require(n == DECOMPOSITION_ORACLE_FILES, "src/checks/oracle_fixtures/decomposition/INDEX lists " + String(n)
            + " files, expected " + String(DECOMPOSITION_ORACLE_FILES))
    check_cases("decomposition oracle", n, _decomposition_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
