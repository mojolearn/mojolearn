# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The regression error metrics (metrics/checks/regression_errors_check.mojo): an independent Float64 reference plus
bitwise fixed-tree and launch checks.

Registered by lane w48-finish (2026-12-12): the family file was a main() that nothing ran (no plan, no pixi task). Its
main() is now `run_checks()` there; this file is its one TestSuite entry. Device column: it opens a DeviceContext.
"""
from std.testing import TestSuite
from metrics.checks.regression_errors_check import run_checks


def test_regression_errors() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
