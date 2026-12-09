# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Constructor defaults as get_params answers them (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_defaults_suite.mojo (its module note lists each class's values and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_defaults_suite import (
    check_survival_defaults, check_survx_defaults, check_radius_defaults, check_scrublet_params,
)


def test_survival_defaults() raises:
    check_survival_defaults()


def test_survx_defaults() raises:
    check_survx_defaults()


def test_radius_defaults() raises:
    check_radius_defaults()


def test_scrublet_params() raises:
    check_scrublet_params()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
