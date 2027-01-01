# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`mechanics/checks/mechanics_suite.mojo` as one TestSuite test: the gradients of the networks, of their fits and of the solves against differences,
and the area a symplectic method keeps."""
from std.testing import TestSuite
from mechanics.checks.mechanics_suite import run_checks


def test_mechanics_bodies() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
