# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The mixture lane's gates (mixture/checks/gmm_check.mojo): ten checks and its run-time sabotage arms.

Registered by lane w48-finish (2026-12-12): the family file was a main() that only the pixi task check-mixture ran and
no plan did. Its main() is now `run_checks()` there; this file is its one TestSuite entry. Device column: the checks
open a DeviceContext.
"""
from std.testing import TestSuite
from mixture.checks.gmm_check import run_checks


def test_gmm() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
