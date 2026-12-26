# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""adapters.medimage.one_hot OF LABELS LENT ON THE DEVICE (lane w923, 2026-12-25): the channels written where they are
answered, on the session's queue, by one launch with one thread a label. The words are the host pass's (exact 0.0 and
1.0, formats/formats_entry.mojo `_one_hot_into`), so every column answers the same bits. A label outside [0, classes) sets
one flag; the caller words the refusal from the labels brought home, on that refused call only. State: none."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.device_lent import device_view
from core.session_context import sequence_ctx

comptime _TPB = 256


def one_hot_kernel[D: DType](labels: MutPointer[Scalar[D], MutAnyOrigin], dst: MutPointer[Float32, MutAnyOrigin],
                             bad: MutPointer[Int32, MutAnyOrigin], count: Int64, spatial: Int64, classes: Int64):
    """Label e = i * spatial + s: dst[(i * classes + c) * spatial + s] = 1.0 where c is the label, else 0.0. Only 1 is
    ever stored in the flag, so the threads' order does not matter."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(count):
        return
    var v = labels.unsafe_load(e).cast[DType.int64]()
    if v < 0 or v >= classes:
        bad.unsafe_store(0, Int32(1))
        return
    var width = Int(spatial)
    var i = e // width
    var s = e - i * width
    for c in range(Int(classes)):  # this label's channels
        dst.unsafe_store((i * Int(classes) + c) * width + s, Float32(1.0) if Int64(c) == v else Float32(0.0))


def one_hot_device[D: DType](labels: Int, count: Int, spatial: Int, classes: Int, dst: Int) raises -> Bool:
    """`count` >= 1 labels of dtype D at device address `labels` into the `count` x `classes` float32 words at device
    address `dst` (0: no class, nothing written). True when every label is inside [0, classes). One launch, one read of
    the flag; waits."""
    var ctx = sequence_ctx()
    var bad = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(bad, Int32(0))
    var source = device_view[D](ctx, labels, count)
    var unused = ctx.enqueue_create_buffer[DType.float32](1)  # the kernel's dst where there is no class
    var into = device_view[DType.float32](ctx, dst, count * classes) if dst != 0 else unused
    ctx.enqueue_function[one_hot_kernel[D]](
        source.unsafe_ptr(), into.unsafe_ptr(), bad.unsafe_ptr(), Int64(count), Int64(spatial), Int64(classes),
        grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB,
    )
    var home = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=bad)
    ctx.synchronize()
    _ = bad^  # the launch's buffers and views: named after the wait
    _ = source^
    _ = into^
    _ = unused^
    return home[0] == Int32(0)


def labels_home[D: DType](labels: Int, count: Int) raises -> List[Scalar[D]]:
    """The labels brought to the host, for the words of a refusal. Waits."""
    var home = List[Scalar[D]](unsafe_uninit_length=max(count, 1))
    var ctx = sequence_ctx()
    var source = device_view[D](ctx, labels, count)
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=source)
    ctx.synchronize()
    _ = source^
    return home^
