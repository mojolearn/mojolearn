# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The first infinity of a device block (lane w1101b): core/device_scan.mojo's `device_first_nonfinite` with the
predicate `(bits & 0x7FFFFFFF) == 0x7F800000` (an infinity of either sign, BY BITS; a NaN is not one).

Why it exists: IsolationForest takes a NaN in X as a missing value and refuses an infinity
(impl/missing_word.mojo), so once its upload scan has raised its one flag (a cell is not finite) the question left
is whether any cell is an infinity, and where the first is, for the refusal's words. Reached on that path only: an
X whose every cell is finite never launches this. Same partial shape, same geometry and the same host fold as the
scan it restates (an integer minimum: the smallest index on every vendor), kept in the family's own file so the
shared scan module, and every unit built from it, is unchanged."""
from max.gpu import block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import bitcast, stack_allocation

from core.device_scan import NONFINITE_NONE, SCAN_TPB, _fold_partials, _scan_blocks


def infinite_partial_kernel(
    part: MutPointer[Int32, MutAnyOrigin],
    buf: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """One partial per block: the SMALLEST flat index of an infinity in the block's grid-stride slice, or
    `NONFINITE_NONE` (`nonfinite_partial_kernel`'s body with the predicate changed)."""
    var n = Int(n_in)
    var red = stack_allocation[
        SCAN_TPB,
        Scalar[DType.int32],
        address_space = AddressSpace.SHARED,
    ]()
    var tid = Int(thread_idx.x)
    var stride = Int(grid_dim.x) * SCAN_TPB
    var i = Int(block_idx.x) * SCAN_TPB + tid
    var best = NONFINITE_NONE
    while i < n:
        var au = bitcast[DType.uint32](buf.unsafe_load(i)) & UInt32(0x7FFFFFFF)
        if au == UInt32(0x7F800000):
            best = Int32(i)
            break
        i += stride
    red.unsafe_store(tid, best)
    barrier()
    var active = SCAN_TPB // 2
    while active > 0:
        if tid < active:
            var o = red.unsafe_load(tid + active)
            if o < red.unsafe_load(tid):
                red.unsafe_store(tid, o)
        barrier()
        active = active // 2
    if tid == 0:
        part.unsafe_store(Int(block_idx.x), red.unsafe_load(0))


def device_first_infinite(
    ctx: DeviceContext, mut buf: DeviceBuffer[DType.float32], n: Int
) raises -> Int:
    """The first flat index of an infinity in `buf[0:n]`, or -1 (a block that holds NaNs and no infinity answers
    -1). One launch and one wait, on the path of an X already found not finite."""
    if n <= 0:
        return -1
    var blocks = _scan_blocks(n)
    var part = ctx.enqueue_create_buffer[DType.int32](blocks)
    ctx.enqueue_function[infinite_partial_kernel](
        part.unsafe_ptr(),
        buf.unsafe_ptr(),
        Int32(n),
        grid_dim=(blocks, 1, 1),
        block_dim=(SCAN_TPB, 1, 1),
    )
    var host = ctx.enqueue_create_host_buffer[DType.int32](blocks)
    ctx.enqueue_copy(dst_ptr=host.unsafe_ptr(), src_buf=part)
    ctx.synchronize()  # `_fold_partials` reads `host` on the next line
    var best = _fold_partials(host, blocks)
    _ = host^
    _ = part^
    return best
