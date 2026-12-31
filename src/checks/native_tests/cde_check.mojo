# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`cde/checks/cde_suite.mojo` as one TestSuite test: the control paths' coefficients and their transposes, a path at given times, and the
Lyndon words of the log-signatures."""
from std.testing import TestSuite
from cde.checks.cde_suite import run_checks


def test_cde_bodies() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
