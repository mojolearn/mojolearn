# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Lane nf-kalman (2026-12-01): the state-space family's host checks (statespace/checks/kalman_suite.mojo): closed
forms of the linear filter, smoother, log-likelihood and information filter, the nonlinear filters on a linear
model, the pinned reduction order. REGISTRATION: moved to checks/native_tests/ by the integrator
(statespace/REGISTRATION.md)."""
from std.testing import TestSuite
from statespace.checks.kalman_suite import run_checks


def test_statespace_kalman() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
