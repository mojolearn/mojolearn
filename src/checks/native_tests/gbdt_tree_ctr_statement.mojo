# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The tree-CTR host statement's checks (gbdt/checks/tree_ctr_check.mojo): the tensor and its candidates, the groups
against a pairwise comparison of the member tuples, the ordered Borders and FeatureFreq columns against an O(n^2)
tally, the level driver against the single-column entries, and the grid.

Registered by lane w48-finish (2026-12-12): the suite's runner gbdt/checks/tree_ctr_check_main.mojo is gone, and the
two device checks that import the suite (tree_ctr_device_check, tree_ctr_median_device_check) import only its
fixtures, so its three cases ran in no plan. One test per case. Host column: host code only.
"""
from std.testing import TestSuite
from gbdt.checks.tree_ctr_check import tensors, groups_and_columns, median_grid


def test_tensor_and_candidates() raises:
    tensors()


def test_groups_and_columns() raises:
    groups_and_columns()


def test_median_grid() raises:
    median_grid()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
