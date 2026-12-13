# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
"""The causal family's device column against its host column (lane cov-nf-c-gpu-causal, 2026-12-01): the TestSuite
entry of causal/checks/device_check.mojo. causal/REGISTRATION.md "GPU-gap round" names where the integrator
registers it (checks/native_tests/causal_device_check.mojo, unchanged).
"""
from std.testing import TestSuite
from causal.checks.device_check import run_checks as device_checks


def test_causal_device_column() raises:
    device_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
