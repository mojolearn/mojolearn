# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The byte LM's host-only registry, profile, bounds and copy-isolation checks
(training/checks/byte_lm_config_check.mojo), its fixtures on the host parallel pool.

Registered by lane w48-finish (2026-12-12): the family file was a main() that only the pixi task check-byte-lm-config
ran and no plan did. Its main() is now `run_checks()` there; this file is its one TestSuite entry. Host column: host
code only.
"""
from std.testing import TestSuite
from training.checks.byte_lm_config_check import run_checks


def test_byte_lm_config() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
