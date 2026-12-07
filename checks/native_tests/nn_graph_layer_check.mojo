# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""`checks/native_tests/nn_graph_layer_check_suite.mojo` as one TestSuite test: GCNConv, SAGEConv, MoEBlock and
Embedding constructed in core against the doors' draws and copies (lane nn-graph); Embedding's device-tensor forward on
a host session equals its host forward (lane nn-graph2: run on the CPU column, which the define below selects; without
it the device-tensor check is skipped, the member's GPU form needing a device session):

    pixi run mojo run -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1 -I . \
        checks/native_tests/nn_graph_layer_check.mojo"""
from std.testing import TestSuite
from checks.native_tests.nn_graph_layer_check_suite import run_checks


def test_nn_graph_layers() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
