# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`checks/native_tests/parallel_drive_suite.mojo` as one TestSuite test: the multi-GPU drivers' merges and device
admission on the host column (the derivations are in the suite's docstring)."""
from std.testing import TestSuite
from checks.native_tests.parallel_drive_suite import run_checks


def test_parallel_drive_check() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
