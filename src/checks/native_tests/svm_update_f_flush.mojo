# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The SMO f update flushes a subnormal result (svm/impl/smosolver.mojo `update_f_kernel`, the last step of its fold).

By hand, one row, one nonzero step and a kernel cell of 1: f = 3 x 2^-127 (1.5 times the smallest normal, 2^-126) and
the step -2^-126, so f + 1 x (-2^-126) = 2^-127, half the smallest normal: +0 is stored, as the host column's `ftz`
stores it. A second row starts at 2^-125 and ends at 2^-126, the smallest normal itself, which is kept.

Fault arm svm/checks/sabotage/w1084ea_update_f_no_flush.patch: 2^-127 (0x00400000) for 0 on NVIDIA and AMD, whose
arithmetic keeps subnormal numbers. The Apple GPU flushes in hardware, so the arm changes nothing there.
"""
from std.memory import bitcast
from std.testing import TestSuite
from max.gpu.host import DeviceContext
from checks.native_tests.testsuite_cases import require as _require
from spectral.checks.device_io import download_f32, upload_f32, upload_i32
from svm.impl.smosolver import update_f_kernel


def test_update_f_flushes_a_subnormal() raises:
    var ctx = DeviceContext()
    var start: List[Float32] = [bitcast[DType.float32](UInt32(0x00C00000)), bitcast[DType.float32](UInt32(0x01000000))]
    var step: List[Float32] = [bitcast[DType.float32](UInt32(0x80800000))]
    var cells: List[Float32] = [1.0, 1.0]
    var order: List[Int32] = [0]
    var f = upload_f32(ctx, start)
    var da = upload_f32(ctx, step)
    var tile = upload_f32(ctx, cells)
    var fold = upload_i32(ctx, order)
    ctx.enqueue_function[update_f_kernel](
        f.unsafe_ptr(), Int32(0), Int32(2), da.unsafe_ptr(), Int32(1), tile.unsafe_ptr(), fold.unsafe_ptr(),
        grid_dim=1, block_dim=2,
    )
    ctx.synchronize()
    var got = download_f32(ctx, f, 2)
    _ = f^
    _ = da^
    _ = tile^
    _ = fold^
    var first = bitcast[DType.uint32](got[0])
    var second = bitcast[DType.uint32](got[1])
    _require(first == UInt32(0), "3 x 2^-127 - 2^-126 is stored as +0, got bits " + String(first))
    _require(second == UInt32(0x00800000), "2^-125 - 2^-126 is 2^-126, got bits " + String(second))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
