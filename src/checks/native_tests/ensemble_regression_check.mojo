# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
from std.testing import TestSuite
from ensemble.checks.regression_check import run_checks


def test_regression_check() raises:
    """`ensemble/checks/regression_check.mojo`, whole."""
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
