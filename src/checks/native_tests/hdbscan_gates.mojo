# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The HDBSCAN gates (hdbscan/checks/hdbscan_check.mojo): refusals, core distances, mutual reachability ties, the
condensed tree, stabilities and labels against the oracle.

Registered by lane w48-finish (2026-12-12): the family file was a main() that only the pixi task check-hdbscan ran.
Its main() is now `run_checks()` there; this file is its one TestSuite entry. Device column: the gates open a
DeviceContext.
"""
from std.testing import TestSuite
from hdbscan.checks.hdbscan_check import run_checks


def test_hdbscan() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
