# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Byte-preserving transport for independently owned matrix slices.

These operations perform no floating-point arithmetic. Device contexts own
their allocations; callers retain both contexts through every copy and join.
"""
from core.device_plan import DevicePlan, device_plan_device
from max.gpu.host import DeviceContext, DeviceBuffer
from max.gpu import block_dim, block_idx, thread_idx
from core.accelerator_target import TARGET_HAS_AMD_GPU


def gbdt_shard_device_id(rank: Int) raises -> Int:
    """The device a GBDT feature shard of `rank` runs on (its one-device diagnostic option, read by nothing else,
    was deleted on 2026-12-16 with tools/logical_shard_identity.py)."""
    # The calling thread's device plan maps the rank to its physical device
    # (core/device_plan.mojo); without a plan the rank is the device.
    return device_plan_device(rank)


def gbdt_shard_device_id(plan: DevicePlan, rank: Int) raises -> Int:
    """`gbdt_shard_device_id(rank)` against a `DevicePlan` value read at the
    family entry instead of the thread plan: `plan.device(rank)`. Same
    answers as the thread-plan form."""
    return plan.device(rank)


def transfer_bytes[dt: DType](source_ctx: DeviceContext, target_ctx: DeviceContext,
                             mut source: DeviceBuffer[dt], mut target: DeviceBuffer[dt],
                             cells: Int, cross_device: Bool) raises:
    """Copy `cells` elements of `source` into `target`.

    AMD (HIP) CROSS-DEVICE COPIES ARE STAGED THROUGH HOST MEMORY. On two
    RunPod MI300X (SR-IOV virtual functions) a kernel on the target device,
    launched after `enqueue_copy_to` and `synchronize()` on BOTH contexts,
    read cells the copy had not yet written: their bytes were the previous
    contents of that memory (training/checks/peer_copy_check.mojo PEERSOLVE;
    bench/results/multi_gpu/2026-09-15/peer-copy-mi300x/). The same source
    on two H100s never did. Staging reads the source into pinned host memory
    through the source context and writes it through the target context, so
    the target context's own drain covers the write. A same-device copy, and
    every copy on other vendors, stays a device copy.

    A device copy waits on `source_ctx` only and may run on the target's
    queue: the caller keeps the allocation behind `source` alive past its own
    next wait on `target_ctx` (every caller has one).
    """
    if len(source) < cells or len(target) < cells:
        raise Error("transfer_bytes: a buffer is shorter than the copy")
    comptime if TARGET_HAS_AMD_GPU:
        if cross_device:
            _transfer_staged(source_ctx, target_ctx, source, target, cells)
            return
    # Unchanged from the call sites this replaces: the device copy and a
    # drain of the source context.
    source.enqueue_copy_to(target)
    source_ctx.synchronize()


def _transfer_staged[dt: DType](source_ctx: DeviceContext, target_ctx: DeviceContext,
                                source: DeviceBuffer[dt], target: DeviceBuffer[dt], cells: Int) raises:
    """`transfer_bytes` between two AMD devices: `cells` elements through pinned host memory, complete on return."""
    var host = source_ctx.enqueue_create_host_buffer[dt](cells)
    # A whole buffer is copied as itself, so a caller's sub-buffer is
    # never viewed again.
    if cells == len(source):
        source_ctx.enqueue_copy(dst_ptr=host.unsafe_ptr(), src_buf=source)
    else:
        var sv = source.create_sub_buffer[dt](0, cells)
        source_ctx.enqueue_copy(dst_ptr=host.unsafe_ptr(), src_buf=sv)
        source_ctx.synchronize()
        _ = sv^
    source_ctx.synchronize()
    if cells == len(target):
        target_ctx.enqueue_copy(dst_buf=target, src_ptr=host.unsafe_ptr())
    else:
        var tv = target.create_sub_buffer[dt](0, cells)
        target_ctx.enqueue_copy(dst_buf=tv, src_ptr=host.unsafe_ptr())
        target_ctx.synchronize()
        _ = tv^
    target_ctx.synchronize()
    _ = host^


def transfer_queued[dt: DType](source_ctx: DeviceContext, target_ctx: DeviceContext,
                               source: DeviceBuffer[dt], target: DeviceBuffer[dt]) raises:
    """The whole of `source` into `target`, of the same length, by `transfer_bytes`' rule and with no wait of its own
    (lane w1142): the caller makes the wait it always made on `source_ctx` before the target's kernels read the words, so
    several copies share one. Between two AMD devices the copy is staged and complete on return; everywhere else it is
    `enqueue_copy_to`, the statement this replaces at a multi-device driver, and `transfer_bytes`' last paragraph holds."""
    comptime if TARGET_HAS_AMD_GPU:
        if source_ctx.id() != target_ctx.id():
            _transfer_staged(source_ctx, target_ctx, source, target, len(source))
            return
    source.enqueue_copy_to(target)


def peer_clone[dt: DType](source_ctx: DeviceContext, target_ctx: DeviceContext,
                        mut source: DeviceBuffer[dt]) raises -> DeviceBuffer[dt]:
    """A copy of `source` on `target_ctx`. The source's context is waited on
    here; the copy itself may run on the target's queue
    (`enqueue_copy_to`), so THE CALLER KEEPS THE ALLOCATION BEHIND `source`
    ALIVE PAST ITS OWN NEXT WAIT ON `target_ctx` (every caller has one). A
    view the caller drops earlier releases nothing. Between two AMD devices
    the copy is staged as `transfer_bytes`' is (lane w1142: a clone was the
    one copy the rule did not reach, and kernels read it next)."""
    var target = target_ctx.enqueue_create_buffer[dt](len(source))
    target_ctx.synchronize()
    transfer_queued(source_ctx, target_ctx, source, target)
    source_ctx.synchronize()
    return target^


def copy_columns_kernel[scatter: Bool](
    full: MutPointer[Float32, MutAnyOrigin],
    packed: MutPointer[Float32, MutAnyOrigin],
    stride: Int32, first: Int32, width: Int32, cells: Int32,
):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(cells):
        var j = (i // Int(width)) * Int(stride) + Int(first) + i % Int(width)
        comptime if scatter:
            full[unsafe_offset=j] = packed[unsafe_offset=i]
        else:
            packed[unsafe_offset=i] = full[unsafe_offset=j]


def copy_scalar_kernel(source: MutPointer[Float32, MutAnyOrigin],
                      target: MutPointer[Float32, MutAnyOrigin]):
    target[unsafe_offset=0] = source[unsafe_offset=0]
