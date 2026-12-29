# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LAUNCH WITNESS (x_linear/witness.mojo) through the linear models' finite check, the smallest guarded launch
(audit w1084fa, 2026-12-28): finite words are accepted, so every block's word was the launch's, and a NaN in y is
named. Off the Apple GPU no word is written or read, and only the second half says anything.

Fault arm (must fail, Apple GPU only): x_linear/sabotage/w1084_witness_first_block.patch, whose first block never
stores the launch's word: the check gives up after its reruns and raises.
"""
from std.testing import TestSuite
from max.gpu.host import DeviceContext
from checks.native_tests.kit import upload
from checks.native_tests.testsuite_cases import require
from x_decomp.ops import FP
from x_linear.finite_device import xlin_finite_device


def test_launch_witness_accepts_a_whole_launch() raises:
    var ctx = DeviceContext()
    var x: List[Float32] = [1.0, 2.0]
    var y: List[Float32] = [3.0, 4.0]
    var dx = upload(ctx, x)
    xlin_finite_device(ctx, dx, 2, FP(unsafe_from_address=Int(y.unsafe_ptr())), 2)
    _ = y^  # read through its address above
    _ = dx^
    _ = ctx^


def test_launch_witness_then_the_flag() raises:
    var ctx = DeviceContext()
    var x: List[Float32] = [1.0, 2.0]
    var nan = Float32(0.0) / Float32(0.0)
    var y: List[Float32] = [3.0, nan]
    var dx = upload(ctx, x)
    var said = String("")
    try:
        xlin_finite_device(ctx, dx, 2, FP(unsafe_from_address=Int(y.unsafe_ptr())), 2)
    except e:
        said = String(e)
    require("y contains NaN" in said, "a NaN in y: expected the finite check's words, got '" + said + "'")
    _ = y^  # read through its address above
    _ = dx^
    _ = ctx^


def main() raises:
    var suite = TestSuite()
    suite.test[test_launch_witness_accepts_a_whole_launch]()
    suite.test[test_launch_witness_then_the_flag]()
    suite^.run()
