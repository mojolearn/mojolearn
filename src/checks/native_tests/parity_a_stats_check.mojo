# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`checks/native_tests/parity_a_stats_check_suite.mojo` as TestSuite tests, one per check (the suite's docstring
states each reference)."""
from std.testing import TestSuite
from checks.native_tests.parity_a_stats_check_suite import (
    check_mwu_sizes, check_wilcoxon_sizes, check_multitest_words, check_trim_sizes, check_t_interval,
)


def test_mwu_sizes() raises:
    check_mwu_sizes()


def test_wilcoxon_sizes() raises:
    check_wilcoxon_sizes()


def test_multitest_words() raises:
    check_multitest_words()


def test_trim_sizes() raises:
    check_trim_sizes()


def test_t_interval() raises:
    check_t_interval()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
