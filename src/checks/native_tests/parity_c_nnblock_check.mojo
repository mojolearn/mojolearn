# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The neural block members and Sequential's device rows at the core's boundary (lane checks-c): the standalone wrapper
of checks/native_tests/parity_c_nnblock_suite.mojo (its module note names each check, its reference and the old
tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_c_nnblock_suite import (
    check_transformer_options, check_transformer_backward, check_transformer_cpu, check_mamba1,
    check_dtypes_and_repeats, check_sequential_device,
)


def test_transformer_options() raises:
    check_transformer_options()


def test_transformer_backward() raises:
    check_transformer_backward()


def test_transformer_cpu() raises:
    check_transformer_cpu()


def test_mamba1() raises:
    check_mamba1()


def test_dtypes_and_repeats() raises:
    check_dtypes_and_repeats()


def test_sequential_device() raises:
    check_sequential_device()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
