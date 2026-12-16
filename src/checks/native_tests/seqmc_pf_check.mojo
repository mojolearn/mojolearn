# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`seqmc/checks/pf_suite.mojo` as one TestSuite test: the particle filters' host column against the Kalman filter,
the pinned search, the blocked scan, the ESS rule, atan2 and the wrap, and the Cholesky factor."""
from std.testing import TestSuite
from seqmc.checks.pf_suite import run_checks


def test_seqmc_pf() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
