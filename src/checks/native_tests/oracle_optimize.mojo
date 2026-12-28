# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`mojolearn.optimize.linprog` (the default revised simplex method) against its pinned scipy.optimize.linprog
fixture (lane oracle-G7, 2026-12-04).

checks/oracle_fixtures/optimize/linprog.oracle (written once, offline, by tools/oracle/gen_optimize.py from SciPy's
HiGHS) pins the status, the optimal objective and the unique optimal vertex of scipy's documentation LP, random
inequality, equality and boxed problems, free and negative-bounded variables, and an infeasible and an unbounded
problem. This check hands the case's float64 operands and the door's words (bindings/optimize_door.mojo
`_opt_linprog`: n, m_ub, m_eq, one problem, maxiter, five zero batch strides, two zero words; tol) to the host table
(optimize/host/native.mojo `optimize_native_operation`, OPT_OP_SIMPLEX) and compares x, the status and fun.
`solve_qp`, `minimize` and the result classes' closed forms are optimize/checks/optimize_suite.mojo's
(run by checks/native_tests/optimize_check.mojo).

    pixi run mojo run -I . checks/native_tests/oracle_optimize.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from optimize.words import OPT_OP_SIMPLEX, LI_STATUS, LI_FUN, LI_LEN
from optimize.host.native import optimize_native_operation as host_operation

comptime OPTIMIZE_ORACLE_FILES = 1


def _run(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", -1)
    var mub = c.word("MUB", 0)
    var meq = c.word("MEQ", 0)
    require(len(c.ins) == 7, c.label() + ": OPT_LP takes 7 float64 slots")
    var slots = List[List[Float64]]()
    for s in range(7):  # small-loop(the seven operands)
        slots.append(c.ins[s].wide.copy())
    var x = List[Float64](length=max(n, 1), fill=-7.0)
    # lane w641 (T1): the row block (2 m), then the bounds' block (4 n: lower / upper residual and marginals)
    var dual = List[Float64](length=max(2 * (mub + meq) + 4 * max(n, 0), 1), fill=-7.0)
    var info = List[Float64](length=LI_LEN, fill=-7.0)
    var ints: List[Int] = [n, mub, meq, 1, c.word("MAXITER", 5000), 0, 0, 0, 0, 0, 0, 0]
    var floats: List[Float64] = [c.real("TOL", 1e-9), c.real("TOL", 1e-9), 0.0]
    var a: List[Int] = [Int(slots[0].unsafe_ptr()), Int(slots[1].unsafe_ptr()), Int(slots[2].unsafe_ptr()),
                        Int(slots[3].unsafe_ptr()), Int(slots[4].unsafe_ptr()), Int(slots[5].unsafe_ptr()),
                        Int(slots[6].unsafe_ptr()), Int(x.unsafe_ptr()), Int(dual.unsafe_ptr()),
                        Int(info.unsafe_ptr())]
    _ = host_operation(OPT_OP_SIMPLEX, a, ints, floats)
    _ = len(a)
    _ = len(slots)  # read through `a`: named past the call (AGENTS.md part 6)
    _ = len(dual)
    var res = List[List[Float64]]()
    res.append(x^)
    var status: List[Float64] = [info[LI_STATUS]]
    var fun: List[Float64] = [info[LI_FUN]]
    res.append(status^)
    res.append(fun^)
    return res^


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


def _optimize_file(unit: Int) raises:
    var paths = oracle_index("optimize")
    var fx = oracle_read(paths[unit], "optimize")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each one native solve)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_optimize_oracle() raises:
    var n = len(oracle_index("optimize"))
    require(n == OPTIMIZE_ORACLE_FILES, "src/checks/oracle_fixtures/optimize/INDEX lists " + String(n) + " files")
    check_cases("optimize oracle", n, _optimize_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
