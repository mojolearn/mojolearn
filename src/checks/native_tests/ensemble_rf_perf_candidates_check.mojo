# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One TestSuite check over `ensemble.checks.rf_perf_candidates_check.run_checks()`: the forest's binned histogram
kernels (column tiles, one column, shared copies, coarse blocks) and its bootstrap row sort, against host tallies."""
from std.testing import TestSuite
from ensemble.checks.rf_perf_candidates_check import run_checks


def test_rf_perf_candidates_check() raises:
    """`ensemble/checks/rf_perf_candidates_check.mojo`, whole."""
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
