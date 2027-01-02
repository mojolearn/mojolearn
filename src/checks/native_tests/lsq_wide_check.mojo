# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`optimize/checks/wide_suite.mojo`, one test a check: least squares' types over binary64 words."""
from std.testing import TestSuite
from optimize.checks.wide_suite import check_wide_chain, check_wide_model, check_wide_passes, check_wide_solves, check_wide_triangle


def test_wide_solves() raises:
    check_wide_solves()


def test_wide_passes() raises:
    check_wide_passes()


def test_wide_triangle() raises:
    check_wide_triangle()


def test_wide_model() raises:
    check_wide_model()


def test_wide_chain() raises:
    check_wide_chain()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
