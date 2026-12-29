# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The order in which the device groves kernels add their 32 lane sums (ensemble/forest_inference.mojo), on five trees
of one leaf each: checks/native_tests/forest_grove_fold_case.mojo works the answer by hand. One output takes the item
kernels, two the vector-leaf kernels; one feature is within FOREST_ROW_THREADS_MAX_FEATURES, so NVIDIA and Apple run
the row schedule (one thread a row) and AMD the 32-thread schedule, and all three must give the one answer.

Fault arm ensemble/sabotage/w1084ea_forest_row_threads_left_fold.patch (the row schedule adds the lanes in lane
order, and is taken on every column): v for v + 1 unit.
"""
from std.testing import TestSuite
from checks.native_tests.forest_grove_fold_case import GroveFoldCase, grove_fold_judge
from ensemble.forest_inference_model import ResidentForest


def _run(outputs: Int) raises:
    var c = GroveFoldCase(outputs)
    var forest = ResidentForest(c.offsets, c.columns, c.thresholds, c.left, c.leaves, 1, outputs, False)
    var x: List[Float32] = [0.0]
    var y = List[Float32](length=outputs, fill=Float32(-1.0))
    forest.predict_into[True](
        MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(x.unsafe_ptr())),
        MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(y.unsafe_ptr())), 1, 1, outputs)
    _ = len(x)
    _ = forest^
    _ = c^
    grove_fold_judge(y, "the device groves kernels")


def test_device_groves_one_output() raises:
    _run(1)


def test_device_groves_two_outputs() raises:
    _run(2)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
