# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The survx family against its pinned reference fixtures (lane oracle-G5c, 2026-12-04).

`AalenJohansenFitter` has one file under checks/oracle_fixtures/survx/ (written once, offline, by
tools/oracle/gen_survx.py from lifelines 0.30; the file names the reference, its documented differences and the
family's words). Each case runs the host column's fit (survx/aj.mojo `aj_fit`, which the door's host RUN
calls with the admitted words) and reads the published columns the door packs: the timeline, the
cumulative incidence, the variance, the band rows (`aj_band_rows`) and the event table (`aj_table_rows`). The files
are independent units across the host cores.

    pixi run mojo run -I . checks/native_tests/oracle_survx.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from survival.common import F64P
from survx.aj import aj_fit, aj_band_rows, aj_table_rows

#: One file per public name of the family that has a reference fixture.
comptime SURVX_ORACLE_FILES = 1


def _aj(c: OracleCase) raises -> List[List[Float64]]:
    """AalenJohansenFitter.fit: `aj_fit` on the door's words, then the published columns."""
    var n = c.word("N", 0)
    var has_entry = c.word("HAS_ENTRY", 0) != 0
    var n_timeline = c.word("N_TIMELINE", 0)
    var dur = c.ins[0].wide.copy()
    var codes = c.ins[1].wide.copy()
    var wt = c.ins[2].wide.copy()
    var entry = c.ins[3].wide.copy()
    var given = c.ins[4].wide.copy()
    var fit = aj_fit(F64P(unsafe_from_address=Int(dur.unsafe_ptr())), F64P(unsafe_from_address=Int(codes.unsafe_ptr())),
                     F64P(unsafe_from_address=Int(wt.unsafe_ptr())), F64P(unsafe_from_address=Int(entry.unsafe_ptr())),
                     n, has_entry, c.real("CAUSE", 1.0), F64P(unsafe_from_address=Int(given.unsafe_ptr())),
                     n_timeline, c.real("ALPHA", 0.05))
    _ = len(dur)  # the inputs stay alive through the fit above (their addresses are its arguments)
    _ = len(codes)
    _ = len(wt)
    _ = len(entry)
    _ = len(given)
    var res = List[List[Float64]]()
    res.append(fit.timeline.copy())
    res.append(fit.cif.copy())
    res.append(fit.variance.copy())
    res.append(aj_band_rows(fit))
    if c.word("TABLE", 0) != 0:
        res.append(aj_table_rows(fit))
    return res^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "SURVX_OP_AJ":
        return _aj(c)
    raise Error("unknown survx operation " + c.op)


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


def _survx_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("survx")
    var fx = oracle_read(paths[unit], "survx")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each one native fit)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_survx_oracle() raises:
    var n = len(oracle_index("survx"))
    require(n == SURVX_ORACLE_FILES, "src/checks/oracle_fixtures/survx/INDEX lists " + String(n)
            + " files, expected " + String(SURVX_ORACLE_FILES))
    check_cases("survx oracle", n, _survx_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
