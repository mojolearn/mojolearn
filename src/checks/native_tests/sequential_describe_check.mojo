# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`checks/native_tests/sequential_describe_check_suite.mojo` as one TestSuite test: Sequential's description built
in core against the words the Python door writes for the same calls (lane NN2a)."""
from std.testing import TestSuite
from checks.native_tests.sequential_describe_check_suite import run_checks


def test_sequential_describe() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
