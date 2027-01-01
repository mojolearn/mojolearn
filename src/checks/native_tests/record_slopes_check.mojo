# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`optimize/checks/slopes_suite.mojo` as one TestSuite test: a saved program's derived programs, and the derived programs of those."""
from std.testing import TestSuite
from optimize.checks.slopes_suite import run_checks


def test_reverse_pass_over_a_reverse_pass() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
