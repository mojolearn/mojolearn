# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Bayesian convergence diagnostics against their pinned reference fixtures (lane oracle-G1, 2026-12-04).

`bayes.rhat`, `bayes.ess`, `bayes.mcse` and `bayes.summary` each have one file under checks/oracle_fixtures/bayes/
(written once, offline, by tools/oracle/gen_bayes.py from ArviZ 1.3 / arviz_stats 1.3.3). A case gives the C-order
(chains, draws, parameters) float64 draws, the method words and, for ESS, the prob words (PROB_KIND, PROB_A, PROB_B;
absent: prob=None, the default); this check runs
bayes/diagnostics.mojo `diag_run` (the host column the door hands an admitted CPU call to) and compares every answer
with the case's tolerance and reason. The files are independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_bayes.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from bayes.diagnostics import (
    diag_run, ess_prob_words, DIAG_RHAT, DIAG_ESS, DIAG_MCSE, DIAG_SUMMARY, SUM_COUNT, ESS_PROB_NONE,
)

#: One file per public diagnostic.
comptime BAYES_ORACLE_FILES = 4


def _which(name: String) raises -> Int:
    if name == "DIAG_RHAT":
        return DIAG_RHAT
    if name == "DIAG_ESS":
        return DIAG_ESS
    if name == "DIAG_MCSE":
        return DIAG_MCSE
    if name == "DIAG_SUMMARY":
        return DIAG_SUMMARY
    raise Error("unknown diagnostic " + name)


def _run_case(c: OracleCase) raises:
    var which = _which(c.op)
    var m = c.word("M", 0)
    var n = c.word("N", 0)
    var k = c.word("K", 0)
    var x = c.ins[0].wide.copy()
    var per = SUM_COUNT if which == DIAG_SUMMARY else 1
    var got = List[Float64](length=max(k * per, 1), fill=0.0)
    var method = c.word("METHOD", 0)
    try:
        # an ESS case's prob as the door hands it (PROB_KIND, PROB_A, PROB_B; none: the default), resolved by core
        var q_low = UInt64(0)
        var q_high = UInt64(0)
        if which == DIAG_ESS:
            var probs = ess_prob_words(method, c.word("PROB_KIND", ESS_PROB_NONE), c.real("PROB_A", 0.0),
                                       c.real("PROB_B", 0.0))
            q_low = probs[0]
            q_high = probs[1]
        diag_run(which, method, c.word("RELATIVE", 0) != 0, q_low, q_high, Int(x.unsafe_ptr()), m, n, k,
                 Int(got.unsafe_ptr()))
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    oracle_check_out(c, 0, got)
    _ = len(x)


def _bayes_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("bayes")
    var fx = oracle_read(paths[unit], "bayes")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each one diagnostic run)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_bayes_oracle() raises:
    var n = len(oracle_index("bayes"))
    require(n == BAYES_ORACLE_FILES, "src/checks/oracle_fixtures/bayes/INDEX lists " + String(n) + " files, expected "
            + String(BAYES_ORACLE_FILES) + " (one per public diagnostic)")
    check_cases("bayes oracle", n, _bayes_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
