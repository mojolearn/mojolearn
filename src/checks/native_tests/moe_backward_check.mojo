# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The MoE block's tape backward checked three ways (sequence/checks/moe_backward_check.mojo): host tape against the
host walk word for word, a float64 reference, and (device column) the device tape against the host tape.

Registered by lane w48-finish (2026-12-12): the family file was a main() that only the pixi task check-moe-backward
ran and no plan did. Its main() is now `run_checks()` there; this file is its one TestSuite entry. Both columns: the
host part runs everywhere, the device part under has_accelerator().
"""
from std.testing import TestSuite
from sequence.checks.moe_backward_check import run_checks


def test_moe_backward() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
