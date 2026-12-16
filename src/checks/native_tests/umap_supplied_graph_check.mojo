# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`umap/checks/supplied_graph_check.mojo`: the supplied-graph fits on the device equal the CPU column word for
word (lane sc-umap-graph-1)."""
from std.testing import TestSuite
from umap.checks.supplied_graph_check import run_checks


def test_supplied_graph_device() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
