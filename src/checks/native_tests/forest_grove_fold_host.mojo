# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The order in which the host groves engine adds its 32 lane sums (ensemble/forest_host_groves.mojo), on five trees
of one leaf each: checks/native_tests/forest_grove_fold_case.mojo works the answer by hand.

Fault arm ensemble/sabotage/w1084ea_host_groves_left_fold.patch (the lanes added in lane order): v for v + 1 unit.
"""
from std.testing import TestSuite
from checks.native_tests.forest_grove_fold_case import GroveFoldCase, grove_fold_judge
from ensemble.forest_host_groves import HostGroveForest


def _run(outputs: Int) raises:
    var c = GroveFoldCase(outputs)
    var forest = HostGroveForest(
        c.offsets.copy(), c.columns.copy(), c.thresholds.copy(), c.left.copy(), c.leaves.copy(), 1, outputs)
    var x: List[Float32] = [0.0]
    var y = List[Float32](length=outputs, fill=Float32(-1.0))
    forest.predict_into[True](
        MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(x.unsafe_ptr())),
        MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(y.unsafe_ptr())), 1, 1, outputs)
    _ = len(x)
    grove_fold_judge(y, "the host groves engine")


def test_host_groves_one_output() raises:
    _run(1)


def test_host_groves_two_outputs() raises:
    _run(2)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
