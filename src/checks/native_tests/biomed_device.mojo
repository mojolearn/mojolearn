# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`checks/native_tests/biomed_device_suite.mojo` as one TestSuite test: the biomedical additions' device column
gives the host column's words (ECG beats, ComBat, the start-stop concordance, the path survival, the Cox path)."""
from std.testing import TestSuite
from checks.native_tests.biomed_device_suite import run_checks


def test_biomed_device() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
