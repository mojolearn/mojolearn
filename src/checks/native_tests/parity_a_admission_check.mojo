# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`checks/native_tests/parity_a_admission_check_suite.mojo` as TestSuite tests (the suite's docstring states each row
and its reference)."""
from std.testing import TestSuite
from checks.native_tests.parity_a_admission_check_suite import check_x_shape_status, check_x_shape_words


def test_x_shape_status() raises:
    check_x_shape_status()


def test_x_shape_words() raises:
    check_x_shape_words()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
