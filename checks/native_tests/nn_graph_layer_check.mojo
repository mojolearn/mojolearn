# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""`checks/native_tests/nn_graph_layer_check_suite.mojo` as one TestSuite test: GCNConv, SAGEConv, MoEBlock and
Embedding constructed in core against the doors' draws and copies (lane nn-graph). Embedding's device-tensor forward is
checked on the GPU column by checks/native_tests/nn_graph_layer_device_check.mojo (lane core-asks; the CPU library
refuses a device forward before any gather):

    pixi run mojo run -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1 -I . \
        checks/native_tests/nn_graph_layer_check.mojo"""
from std.testing import TestSuite
from checks.native_tests.nn_graph_layer_check_suite import run_checks


def test_nn_graph_layers() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
