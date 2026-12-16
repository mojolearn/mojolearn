# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The silhouette gates (metrics/checks/silhouette_check.mojo): silhouette_score / silhouette_samples on the batched
path against the host oracle, singletons and empty clusters, planted ties, infinite distances, refusals, launch
invariance.

Registered by lane w48-finish (2026-12-12): the family file was a main() that only the pixi task
check-metrics-silhouette ran. Its main() is now `run_checks()` there; this file is its one TestSuite entry. Device
column: the gates open a DeviceContext.
"""
from std.testing import TestSuite
from metrics.checks.silhouette_check import run_checks


def test_silhouette() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
