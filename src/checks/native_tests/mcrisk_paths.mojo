# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`mcrisk/checks/paths_check.mojo` as one TestSuite test: its `run_checks()` runs every case of that check."""
from std.testing import TestSuite
from mcrisk.checks.paths_check import run_checks


def test_mcrisk_paths() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
