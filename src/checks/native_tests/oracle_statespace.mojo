# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The statespace family against its pinned reference fixtures (lane oracle-G5c, 2026-12-04).

`statespace.KalmanFilter` (filter, smooth, loglikelihood) has one file under checks/oracle_fixtures/statespace/
(written once, offline, by tools/oracle/gen_statespace.py: pykalman's equations in float64 NumPy; the file names the
reference and the family's words). Each case fills the request the door writes for a linear model with every model
array shared (bindings/statespace_door.mojo; statespace/checks/fixtures.mojo `Case.request`) and runs the host
column's RUN (statespace/host.mojo `ss_run_host`), then reads its means, covariances or log-likelihoods. The files
are independent units across the host cores.

    pixi run mojo run -I . checks/native_tests/oracle_statespace.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from statespace.request import SS_OP_FILTER, SS_OP_SMOOTH, SS_OP_LOGLIK
from statespace.host import ss_run_host
from statespace.checks.fixtures import Case

#: One file per public name of the family that has a reference fixture.
comptime STATESPACE_ORACLE_FILES = 1


def _wide(values: List[Float32]) -> List[Float64]:
    var out = List[Float64](length=len(values), fill=0.0)
    for i in range(len(values)):  # driver-loop: over one output block (float32 words widened for the comparer)
        out[i] = Float64(values[i])
    return out^


def _kf(c: OracleCase) raises -> List[List[Float64]]:
    """KalmanFilter.filter / smooth / loglikelihood: the door's linear request on the fixture's float32 words."""
    var op = SS_OP_FILTER
    if c.op == "SS_KF_SMOOTH":
        op = SS_OP_SMOOTH
    elif c.op == "SS_KF_LOGLIK":
        op = SS_OP_LOGLIK
    elif c.op != "SS_KF_FILTER":
        raise Error("unknown statespace operation " + c.op)
    var k = Case(c.word("NF", 1), c.word("NT", 1), c.word("N", 1), c.word("M", 1))
    k.x = c.ins[0].words.copy()
    k.f = c.ins[1].words.copy()
    k.h = c.ins[2].words.copy()
    k.q = c.ins[3].words.copy()
    k.r = c.ins[4].words.copy()
    k.bo = c.ins[5].words.copy()
    k.dof = c.ins[6].words.copy()
    k.x0 = c.ins[7].words.copy()
    k.p0 = c.ins[8].words.copy()
    var req = k.request(op)
    ss_run_host(req)
    var res = List[List[Float64]]()
    if op == SS_OP_LOGLIK:
        res.append(_wide(k.ll))
    else:
        res.append(_wide(k.mean))
        res.append(_wide(k.cov))
    _ = k^  # the case's lists hold the request's buffers through the run above
    return res^


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _kf(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) > len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _statespace_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("statespace")
    var fx = oracle_read(paths[unit], "statespace")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each one native request)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_statespace_oracle() raises:
    var n = len(oracle_index("statespace"))
    require(n == STATESPACE_ORACLE_FILES, "src/checks/oracle_fixtures/statespace/INDEX lists " + String(n)
            + " files, expected " + String(STATESPACE_ORACLE_FILES))
    check_cases("statespace oracle", n, _statespace_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
