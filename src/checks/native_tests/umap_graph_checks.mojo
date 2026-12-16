# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""UMAP's fuzzy graph: the sparse graph against the dense one (umap/checks/sparse_graph_check.mojo) and the
self-neighbor normalization (umap/checks/self_neighbor_check.mojo).

Registered by lane w47-orphans (2026-12-12): both family files were standalone main()s that no plan, pixi task,
workflow or tools script ran. Their main()s are now `run_checks()` there; this file is their TestSuite entry. Host
column: both are host work and do not branch on the target.
"""
from std.testing import TestSuite
from umap.checks.sparse_graph_check import run_checks as run_sparse_graph_checks
from umap.checks.self_neighbor_check import run_checks as run_self_neighbor_checks


def test_sparse_graph() raises:
    run_sparse_graph_checks()


def test_self_neighbors() raises:
    run_self_neighbor_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
