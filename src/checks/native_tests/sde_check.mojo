# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`sde/checks/sde_suite.mojo` as one TestSuite test: the general stochastic steps beside mcrisk's tuned paths on the same normals,
and the Brownian path as a function of its times."""
from std.testing import TestSuite
from sde.checks.sde_suite import run_checks


def test_sde_bodies() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
