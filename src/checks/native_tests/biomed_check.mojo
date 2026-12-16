# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`checks/native_tests/biomed_check_suite.mojo` as one TestSuite test: the biomedical additions' host column
against values that follow from the mathematics (the derivations are in the suite's docstring)."""
from std.testing import TestSuite
from checks.native_tests.biomed_check_suite import run_checks


def test_biomed_check() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
