# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The GEMM step arms gate (gemm/checks/gemm_step_arms_check.mojo).

Registered by lane w47-orphans (2026-12-12): the family file was a standalone main() that no plan, pixi task, workflow
or tools script ran. Its main() is now `run_checks()` there; this file is its TestSuite entry. Device column only: the
arms launch on the device.
"""
from std.testing import TestSuite
from gemm.checks.gemm_step_arms_check import run_checks


def test_gemm_step_arms() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
