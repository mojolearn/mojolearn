# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The regression metrics' group B gates (metrics/checks/regression_metrics_check.mojo): r2_score and kl_divergence,
the float reductions over n.

Registered by lane w48-finish (2026-12-12): the family file was a main() that only the pixi task
check-metrics-regression ran. Its main() is now `run_checks()` there; this file is its one TestSuite entry. Device
column: the gates open a DeviceContext.
"""
from std.testing import TestSuite
from metrics.checks.regression_metrics_check import run_checks


def test_regression_metrics() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
