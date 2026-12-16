# SPDX-License-Identifier: Apache-2.0
# native-check: apple
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Apple exact-chunk probe's gate (gemm/checks/gemm_int8_apple_chunk_check.mojo): int8 codes held as float32 on
Metal's float matrix unit, against the flat int8 kernel and the host oracle.

Registered by lane w48-finish (2026-12-12): the family file was a main() that no plan ran. Its main() is now
`run_checks()` there; this file is its one TestSuite entry. Apple column only (the gate raises on any other column by
design), so the cpu and gpu plans list it as not run on their column (tools/ops/native_checks_report.py other_columns)
instead of leaving it invisible.
"""
from std.testing import TestSuite
from gemm.checks.gemm_int8_apple_chunk_check import run_checks


def test_int8_apple_chunk() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
