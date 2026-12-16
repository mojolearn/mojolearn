# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`checks/native_tests/nn_graph_layer_check_suite.mojo` `embedding_device_tensor_check` as one TestSuite test (lane
core-asks, 2026-12-08): Embedding.forward(ids, device=True, session=S), the nn-graph layers' GPU embedding gather into a
new device tensor of a device session, against hand-derived rows. The driver of the fault arm
faults-nngraph-embedding-tensor-gather-gpu (tools/identity_lanes/native_faults.checks). This driver is the GPU
columns' (the CPU library's host-session form of the same check runs in checks/native_tests/nn_graph_layer_check.mojo):

    pixi run mojo run -D MOJOLEARN_NUMERIC_IDENTICAL=1 -I . checks/native_tests/nn_graph_layer_device_check.mojo"""
from std.testing import TestSuite
from checks.native_tests.nn_graph_layer_check_suite import embedding_device_tensor_check


def test_nn_graph_embedding_device_gather() raises:
    embedding_device_tensor_check()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
