# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`fem/checks/fem_suite.mojo` as one TestSuite test: the Lagrange elements and Gauss rules of every cell, and the order of
convergence of P1 on a manufactured solution."""
from std.testing import TestSuite
from fem.checks.fem_suite import run_checks


def test_fem_bodies() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
