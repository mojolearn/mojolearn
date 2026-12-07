# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""`checks/native_tests/nn_graph_layer_check_suite.mojo` as one TestSuite test: GCNConv, SAGEConv, MoEBlock and
Embedding constructed in core against the doors' draws and copies (lane nn-graph)."""
from std.testing import TestSuite
from checks.native_tests.nn_graph_layer_check_suite import run_checks


def test_nn_graph_layers() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
