# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Lane nf-kalman (2026-12-01): every state-space operation and form on the device writes the host column's words
(statespace/checks/device_suite.mojo). REGISTRATION: moved to checks/native_tests/ by the integrator
(statespace/REGISTRATION.md)."""
from std.testing import TestSuite
from statespace.checks.device_suite import run_checks


def test_statespace_device_equals_host() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
