# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device parameter of every estimator (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_device_suite.mojo (its module note says what is checked and from which old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_device_suite import (
    check_device_words, check_scaler_device_bytes, check_host_scaler_file,
)


def test_device_words() raises:
    check_device_words()


def test_scaler_device_bytes() raises:
    check_scaler_device_bytes()


def test_host_scaler_file() raises:
    check_host_scaler_file()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
