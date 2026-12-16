# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`checks/native_tests/scvi_member_check_suite.mojo` as one TestSuite test: SCVI's settings words in core against the
words the Python door writes for the same settings (lane nn-scvi)."""
from std.testing import TestSuite
from checks.native_tests.scvi_member_check_suite import run_checks


def test_scvi_member_settings() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
