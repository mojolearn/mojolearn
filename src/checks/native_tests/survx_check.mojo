# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The survx family's host code (lane nf-survx, 2026-12-01) against closed forms and invariants: the suite is
survx/checks/survx_checks.mojo (its docstring lists every case). Copy to checks/native_tests/survx_check.mojo."""
from std.testing import TestSuite
from survx.checks.survx_checks import run_checks


def test_survx() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
