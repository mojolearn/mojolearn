# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Kaplan-Meier at the core's boundary (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_survival_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_survival_suite import (
    check_km_attributes, check_km_reads, check_km_weights_timeline, check_km_refusals,
)


def test_km_attributes() raises:
    check_km_attributes()


def test_km_reads() raises:
    check_km_reads()


def test_km_weights_timeline() raises:
    check_km_weights_timeline()


def test_km_refusals() raises:
    check_km_refusals()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
