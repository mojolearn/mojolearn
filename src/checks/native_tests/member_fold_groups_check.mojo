# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`checks/native_tests/member_fold_groups_suite.mojo` as one TestSuite test: two members that read two parts of one array are
not of one fold group."""
from std.testing import TestSuite
from checks.native_tests.member_fold_groups_suite import run_checks


def test_two_parts_of_one_array_are_two_groups() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
