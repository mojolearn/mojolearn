# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`optimize/checks/elementwise_suite.mojo` as one TestSuite test: a thousand independent roots and minima at once, in float32 and
float64, against the equation itself, each other, themselves alone, and their gradients in closed form."""
from std.testing import TestSuite
from optimize.checks.elementwise_suite import run_checks


def test_elementwise_bodies() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
