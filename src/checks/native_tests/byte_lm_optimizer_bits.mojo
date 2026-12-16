# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The byte LM resident session's optimizer admission by bits (training/checks/byte_lm_optimizer_bits_check.mojo).

Registered by lane w47-orphans (2026-12-12): the family file's main() ran it standalone and no plan did. Its main()
went (the module already had `run_checks()`); this file is its TestSuite entry. Host column: host words only.
"""
from std.testing import TestSuite
from training.checks.byte_lm_optimizer_bits_check import run_checks


def test_optimizer_bits() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
