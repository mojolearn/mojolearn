# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The gradients' step onto the histogram's grid reads each row's own dither, on the device: the three kernels of
gbdt/methods/greedy_subsets_searcher/kernel/histogram_utils.mojo (the greedy searcher's planes, one plane under a host scale,
one plane under a device scale).

Two rows of value 1/2 at scale 1. Worked by hand: a row's word is floor(1/2) = 0, and 1 where 1/2 + u(row) reaches 1
(gbdt/methods/greedy_subsets_searcher/hist2_quantize_body.mojo). u(0): the hash of 0 is 0, so u = 0 and the word is 0.
u(1): 2654435761 xor its upper half is 2654463878; times 2246822519 modulo 2^32 is 3467533130, whose top bit the last xor
leaves, so u is above 1/2 and the word is 1. So 0, 1. A kernel that reads the next row's dither answers 1 for row 0.
A public fit cannot decide this on a few rows: the scale is about 2^30 over the rows' sum of magnitudes, so every scaled
gradient of a small fit is above 2^24, a whole number in float32, which no dither moves."""
from std.testing import TestSuite
from max.gpu.host import DeviceContext
from checks.native_tests.testsuite_cases import require
from core.transfer import transfer_download_list, transfer_upload_list
from gbdt.methods.greedy_subsets_searcher.kernel.histogram_utils import (
    snap_gradients_to_scale_kernel, snap_plane_to_scale_dev_kernel, snap_plane_to_scale_kernel,
)

comptime _ROWS = 2


def _judge(which: String, row0: Float32, row1: Float32) raises:
    require(row0 == Float32(0.0) and row1 == Float32(1.0),
            which + ": the rows are " + String(row0) + ", " + String(row1) + ", not 0, 1")


def test_snap_reads_its_own_row() raises:
    var ctx = DeviceContext()
    var one: List[Float32] = [1.0]
    var halves: List[Float32] = [0.5, 0.5]
    # the greedy searcher's planes: the weights, which stay, then the gradients
    var planes: List[Float32] = [1.0, 1.0, 0.5, 0.5]
    var d_scale = transfer_upload_list[DType.float32](ctx, one, 1, 1)
    var d_planes = transfer_upload_list[DType.float32](ctx, planes, 2 * _ROWS, 2 * _ROWS)
    var d_host_scale = transfer_upload_list[DType.float32](ctx, halves, _ROWS, _ROWS)
    var d_device_scale = transfer_upload_list[DType.float32](ctx, halves, _ROWS, _ROWS)
    ctx.enqueue_function[snap_gradients_to_scale_kernel](
        d_planes.unsafe_ptr(), Int32(_ROWS), Int32(2), d_scale.unsafe_ptr(), grid_dim=(1, 1, 1), block_dim=(64, 1, 1),
    )
    ctx.enqueue_function[snap_plane_to_scale_kernel](
        d_host_scale.unsafe_ptr(), Int32(_ROWS), Float32(1.0), grid_dim=(1, 1, 1), block_dim=(64, 1, 1),
    )
    ctx.enqueue_function[snap_plane_to_scale_dev_kernel](
        d_device_scale.unsafe_ptr(), Int32(_ROWS), d_scale.unsafe_ptr(), grid_dim=(1, 1, 1), block_dim=(64, 1, 1),
    )
    var got_planes = transfer_download_list[DType.float32](ctx, d_planes, 2 * _ROWS)  # waits inside
    var got_host_scale = transfer_download_list[DType.float32](ctx, d_host_scale, _ROWS)
    var got_device_scale = transfer_download_list[DType.float32](ctx, d_device_scale, _ROWS)
    _ = d_scale
    require(got_planes[0] == Float32(1.0) and got_planes[1] == Float32(1.0), "the greedy planes: a weight moved")
    _judge("the greedy planes", got_planes[2], got_planes[3])
    _judge("one plane, host scale", got_host_scale[0], got_host_scale[1])
    _judge("one plane, device scale", got_device_scale[0], got_device_scale[1])
    _ = ctx


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
