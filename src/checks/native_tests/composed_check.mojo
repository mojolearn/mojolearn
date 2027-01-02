# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the cells' own on the host, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The runner of a stored program (lane w1474, 2027-01-02): the TestSuite entry of composed/checks/composed_suite.mojo. On a GPU build the runner's kernel
answers and the host's cells judge it, so the two columns are compared bit for bit."""
from std.testing import TestSuite
from composed.checks.composed_suite import run_composed_checks


def test_composed_programs() raises:
    run_composed_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
