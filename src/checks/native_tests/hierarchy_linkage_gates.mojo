# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The single-linkage gates (hierarchy/checks/linkage_check.mojo): distances, spanning tree, dendrogram and labels
against the host oracle, the tie order, the signed zeros and the NaN refusal.

Registered by lane w1084ea (2026-12-28): the family file was a main() that only the pixi task check-linkage ran. Its
main() is now `run_checks()` there; this file is its one TestSuite entry. Device column: the gates open a
DeviceContext.
"""
from std.testing import TestSuite
from hierarchy.checks.linkage_check import run_checks


def test_linkage() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
