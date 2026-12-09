# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Leiden at the core's boundary (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_leiden_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_leiden_suite import (
    check_defaults, check_two_triangles, check_kl_partition_types, check_refusals, check_names_and_resolution,
)


def test_defaults() raises:
    check_defaults()


def test_two_triangles() raises:
    check_two_triangles()


def test_kl_partition_types() raises:
    check_kl_partition_types()


def test_refusals() raises:
    check_refusals()


def test_names_and_resolution() raises:
    check_names_and_resolution()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
