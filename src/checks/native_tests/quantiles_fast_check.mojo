# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`compute_quantiles_fast` against `compute_quantiles` on the same device (ensemble/checks/quantiles_fast_check.mojo).

Registered by lane w47-orphans (2026-12-12): the family file was a standalone main() that no plan ran (its own
`# native-check: gpu` line sits outside the scanned directories). Its main() is now `run_checks()` there; this file is
its one TestSuite entry. Device column only: the suite needs a GPU.
"""
from std.testing import TestSuite
from ensemble.checks.quantiles_fast_check import run_checks


def test_quantiles_fast() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
