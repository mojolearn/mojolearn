# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The label metrics' group A gates (metrics/checks/label_metrics_check.mojo): contingency matrix, accuracy, rand
index, adjusted rand index, entropy, mutual information, homogeneity / completeness / v-measure, epilogue order.

Registered by lane w48-finish (2026-12-12): the family file was a main() that only the pixi task check-metrics-labels
ran and no plan did. Its main() is now `run_checks()` there; this file is its one TestSuite entry. Device column: the
suite opens a DeviceContext.
"""
from std.testing import TestSuite
from metrics.checks.label_metrics_check import run_checks


def test_label_metrics() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
