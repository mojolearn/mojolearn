# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`checks/native_tests/oracle_biomed_suite.mojo` as one TestSuite test: the biomedical additions (time-varying
Cox, the long table, ComBat, the ECG functions, the Cox path) against their pinned reference fixtures
(checks/oracle_fixtures/biomed, written by tools/oracle/gen_biomed.py: RUN OWED)."""
from std.testing import TestSuite
from checks.native_tests.oracle_biomed_suite import run_checks


def test_oracle_biomed() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
