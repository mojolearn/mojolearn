# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NearestNeighborMatch against its pinned causalml fixture (lane oracle-G4b, 2026-12-04).

checks/oracle_fixtures/causal/ is written once, offline, by tools/oracle/gen_causal.py (causalml's
NearestNeighborMatch with replacement, shuffle=False, on one score column). Each case runs the host column's matching
(causal/matching.mojo `nn_match`, the RUN the door hands the admitted score and treatment to) and compares the
matched (treated, control) pairs, encoded treated * N + control and sorted, after their count. Matching without
replacement is not pinned: Mojolearn's proposal rounds are a documented difference from causalml's greedy visit.

    pixi run mojo run -I . checks/native_tests/oracle_causal.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from causal.common import ptr64
from causal.matching import nn_match

#: NearestNeighborMatch
comptime CAUSAL_ORACLE_FILES = 1


def _sorted(var v: List[Float64]) -> List[Float64]:
    for i in range(1, len(v)):  # driver-loop: over the pairs (an insertion sort of one case's few hundred words)
        var x = v[i]
        var j = i - 1
        while j >= 0 and v[j] > x:
            v[j + 1] = v[j]
            j -= 1
        v[j + 1] = x
    return v^


def _match(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 1)
    var score = c.ins[0].wide.copy()
    var t = c.ins[1].wide.copy()
    var none = List[Float64](length=1, fill=0.0)
    var res = nn_match(ptr64(score), ptr64(t), n, c.real("CALIPER", 0.2), True, True, c.word("RATIO", 1), False,
                       UInt64(0), ptr64(none), False, 0.05)
    _ = len(score) + len(t) + len(none)
    require(len(res.treated) == len(res.control), c.label() + ": unpaired match lists")
    var pairs = List[Float64]()
    for k in range(len(res.treated)):  # driver-loop: over the matched pairs
        pairs.append(Float64(res.treated[k] * n + res.control[k]))
    var ordered = _sorted(pairs^)
    var out = List[Float64]()
    out.append(Float64(len(ordered)))
    for k in range(len(ordered)):  # driver-loop: over the matched pairs
        out.append(ordered[k])
    var slots = List[List[Float64]]()
    slots.append(out^)
    return slots^


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        if c.op != "NN_MATCH":
            raise Error("unknown causal operation " + c.op)
        results = _match(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) != len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _causal_file(unit: Int) raises:
    var paths = oracle_index("causal")
    var fx = oracle_read(paths[unit], "causal")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one estimator's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_causal_oracle() raises:
    var n = len(oracle_index("causal"))
    require(n == CAUSAL_ORACLE_FILES, "src/checks/oracle_fixtures/causal/INDEX lists " + String(n) + " files, expected "
            + String(CAUSAL_ORACLE_FILES))
    check_cases("causal oracle", n, _causal_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
