# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The graph layers' RUN half (`x_cnn/graph_run.mojo`), reached without
Python (lane doorsplit-cnn-xseq, 2026-11-11). One case per group of RUN
functions: literal words, host word moves and the layers' own refusal
texts. The native entries the RUN calls are covered by
`xcnn_entry_table_suite.mojo`.

The cases are independent units and run across the native host worker pool.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from std.math import sqrt
from core.cast_in import CAST_KIND_SIGNED
from core.same_ints import same_ints
from x_cnn.graph_run import (
    graph_run_csr_words, graph_run_check_edge_layout, graph_run_check_graph_x, graph_run_check_edge_weight,
    graph_run_check_gradient, graph_run_check_channels, graph_run_check_features,
    graph_run_gcn_bound, graph_run_fan_in_bound, graph_run_ones,
    graph_run_slice, graph_run_edges, graph_run_bias_rows,
)

comptime XCNN_GRAPH_RUN_CASES = 8


def _refuses(problem: Error, text: String) raises:
    require(String(problem) == text, "refusal text: got '" + String(problem) + "', expected '" + text + "'")


def run_case(unit: Int) raises:
    if unit == 0:
        require(same_ints([2, 3], [2, 3]) and not same_ints([2, 3], [3, 2])
                and not same_ints([2], [2, 1]), "same shape")
        require(graph_run_csr_words(4, 5) == 15, "CSR words")
    elif unit == 1:
        graph_run_check_edge_layout([2, 7])
        try:
            graph_run_check_edge_layout([3, 7])
            require(False, "(3, E) edge index accepted")
        except problem:
            _refuses(problem, "mojolearn: edge_index must be (2, E)")
    elif unit == 2:
        try:
            graph_run_check_graph_x([5, 3], 4)
            require(False, "graph x channel mismatch accepted")
        except problem:
            _refuses(problem, "mojolearn: graph x must be (n, in_channels)")
        try:
            graph_run_check_edge_weight(3, 4)
            require(False, "edge weight count mismatch accepted")
        except problem:
            _refuses(problem, "ValueError: mojolearn: edge_weight must have one entry per edge")
    elif unit == 3:
        graph_run_check_gradient([5, 3], [5, 4], 4)
        try:
            graph_run_check_gradient([5, 3], [5, 3], 4)
            require(False, "graph gradient mismatch accepted")
        except problem:
            _refuses(problem, "mojolearn: graph grad_out shape differs from forward output")
        try:
            graph_run_check_channels(0, 4)
            require(False, "zero channels accepted")
        except problem:
            _refuses(problem, "graph layer channels must be positive")
        try:
            graph_run_check_features(3, -1)
            require(False, "negative features accepted")
        except problem:
            _refuses(problem, "linear feature dimensions must be positive")
    elif unit == 4:
        require(graph_run_gcn_bound(2, 4) == sqrt(1.0), "GCN bound")
        require(graph_run_fan_in_bound(4) == 0.5, "fan-in bound")
    elif unit == 5:
        var ones = List[Float32](length=4, fill=0.0)
        graph_run_ones(Int(ones.unsafe_ptr()), 3)
        require(ones[0] == 1.0 and ones[2] == 1.0 and ones[3] == 0.0, "ones words")
        var src: List[Int32] = [7, 8, 9, 10]
        var dst = List[Int32](length=2, fill=0)
        graph_run_slice(Int(dst.unsafe_ptr()), Int(src.unsafe_ptr()), 1, 2)
        require(dst[0] == 8 and dst[1] == 9, "slice words")
        _ = ones
        _ = src
        _ = dst
    elif unit == 6:
        var edges: List[Int64] = [0, 1, 1, 2]     # (2, 2) C-ordered int64: sources 0 1, targets 1 2
        var s = List[Int32](length=2, fill=-1)
        var t = List[Int32](length=2, fill=-1)
        graph_run_edges(Int(edges.unsafe_ptr()), 16, 8, 2, 8, CAST_KIND_SIGNED, True, 3,
                        Int(s.unsafe_ptr()), Int(t.unsafe_ptr()))
        require(s[0] == 0 and s[1] == 1 and t[0] == 1 and t[1] == 2, "edge rows")
        try:
            graph_run_edges(Int(edges.unsafe_ptr()), 16, 8, 2, 8, CAST_KIND_SIGNED, True, 2,
                            Int(s.unsafe_ptr()), Int(t.unsafe_ptr()))
            require(False, "out-of-range node accepted")
        except problem:
            _refuses(problem, "mojolearn: edge_index refers to a node that does not exist")
        _ = edges
        _ = s
        _ = t
    else:
        var bias: List[Float32] = [1.0, 2.0]
        var rows = List[Float32](length=6, fill=0.0)
        graph_run_bias_rows(Int(bias.unsafe_ptr()), Int(rows.unsafe_ptr()), 3, 2)
        require(rows[0] == 1.0 and rows[1] == 2.0 and rows[4] == 1.0 and rows[5] == 2.0, "bias rows")
        _ = bias
        _ = rows


def test_case() raises:
    check_cases("case", XCNN_GRAPH_RUN_CASES, run_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
