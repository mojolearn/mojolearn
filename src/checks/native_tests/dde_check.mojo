# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`dde/checks/dde_suite.mojo` as one TestSuite test: the delay equations' interpolant by its weights beside the ordinary solver's
own, its derivative and its transpose."""
from std.testing import TestSuite
from dde.checks.dde_suite import run_checks


def test_dde_bodies() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
