# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The transformer block's state, decode session and refusals at the core's boundary (lane checks-c): the standalone
wrapper of checks/native_tests/parity_c_transformer_suite.mojo (its module note names each check, its reference and
the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_c_transformer_suite import (
    check_surface_refusals, check_state_and_session, check_state_refusals,
)


def test_surface_refusals() raises:
    check_surface_refusals()


def test_state_and_session() raises:
    check_state_and_session()


def test_state_refusals() raises:
    check_state_refusals()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
