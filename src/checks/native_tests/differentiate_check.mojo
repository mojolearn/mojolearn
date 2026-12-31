# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`differentiate/checks/differentiate_suite.mojo` as one TestSuite test: the numerical derivatives' weights, pairs, repeated axes and long sums."""
from std.testing import TestSuite
from differentiate.checks.differentiate_suite import run_checks


def test_differentiate_parts() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
