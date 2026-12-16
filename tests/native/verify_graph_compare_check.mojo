# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Native check of the verify-graph reports' comparison (core/verify_graph_compare.mojo `graph_compare`, what
`verify-graph --expect REPORT` runs): a case one column cannot run is no failure and is left out; a real difference
and an incomplete report are still errors; two reports with no case run on both sides compare nothing and say so.

Light: four tiny JSON texts, no lane, no library. One comparison per assertion; nothing to split.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from core.verify_graph_compare import GRAPH_FORMAT, graph_compare


def _report(a_status: String, a_digest: String, b_status: String, b_digest: String) -> String:
    return (String('{"format": "') + GRAPH_FORMAT + '", "backend": {"numeric_mode": 1}, "expected_cases": ["a", "b"], '
        + '"cases": {"a": {"status": "' + a_status + '", "digest": "' + a_digest + '"}, '
        + '"b": {"status": "' + b_status + '", "digest": "' + b_digest + '"}}}')


def test_a_case_one_column_cannot_run_is_left_out() raises:
    var gpu = _report("passed", "d1", "passed", "d2")
    var cpu = _report("passed", "d1", "cannot_run", "")
    require(len(graph_compare(cpu, gpu)) == 0, "a cannot_run case on the actual side is no error")
    require(len(graph_compare(gpu, cpu)) == 0, "a cannot_run case on the expected side is no error")
    require(len(graph_compare(gpu, gpu)) == 0, "equal reports match")


def test_a_real_difference_is_still_an_error() raises:
    var one = _report("passed", "d1", "cannot_run", "")
    var other = _report("passed", "dX", "passed", "d2")
    var errors = graph_compare(one, other)
    require(len(errors) == 1 and errors[0] == "output words differ: a", "a differing digest is reported for its case")


def test_a_failed_case_is_incomplete() raises:
    var bad = _report("passed", "d1", "failed", "")
    var good = _report("passed", "d1", "passed", "d2")
    var errors = graph_compare(bad, good)
    require(len(errors) == 1 and errors[0] == "actual: incomplete b", "a failed case makes its report incomplete")


def test_nothing_run_on_both_sides_is_an_error() raises:
    var left = _report("passed", "d1", "cannot_run", "")
    var right = _report("cannot_run", "", "passed", "d2")
    var errors = graph_compare(left, right)
    require(len(errors) == 1 and errors[0] == "no case ran on both sides: nothing was compared",
            "two reports with no case in common compare nothing and say so")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
