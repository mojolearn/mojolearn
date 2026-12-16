# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`checks/native_tests/parity_a_medimg_check_suite.mojo` as TestSuite tests (the suite's docstring states each case
and its reference)."""
from std.testing import TestSuite
from checks.native_tests.parity_a_medimg_check_suite import check_confusion_rates, check_metric_names


def test_confusion_rates() raises:
    check_confusion_rates()


def test_metric_names() raises:
    check_metric_names()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
