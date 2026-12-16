# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The combination map's host checks (gbdt/checks/combination_map_check.mojo): derived codes reproduce the fit's
groups (column- and row-major), unseen tuples and categories and the refusals, the tree-CTR model columns against the
simple table's own values, and the text round trip.

Registered by lane w48-finish (2026-12-12): the suite's runner gbdt/checks/combination_map_check_main.mojo is gone, and
the one device check that imports the suite (combination_code_device_check) imports only its fixtures, so its four
cases ran in no plan. One test per case. Host column: host code only.
"""
from std.testing import TestSuite
from gbdt.checks.combination_map_check import (
    codes_reproduce_groups, unseen_and_refusals, columns_equal_table_values, text_round_trip,
)


def test_codes_reproduce_groups() raises:
    codes_reproduce_groups()


def test_unseen_and_refusals() raises:
    unseen_and_refusals()


def test_columns_equal_table_values() raises:
    columns_equal_table_values()


def test_text_round_trip() raises:
    text_round_trip()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
