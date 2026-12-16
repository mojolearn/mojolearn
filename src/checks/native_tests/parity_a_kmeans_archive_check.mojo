# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`checks/native_tests/parity_a_kmeans_archive_check_suite.mojo` as a TestSuite test (the suite's docstring states
each case and its reference)."""
from std.testing import TestSuite
from checks.native_tests.parity_a_kmeans_archive_check_suite import check_kmeans_archive_refusals


def test_kmeans_archive_refusals() raises:
    check_kmeans_archive_refusals()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
