# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Distribute whole FP32-v1 dot leaves, then use the original balanced fold.

Only automatic plan selection is intercepted. Explicit plan probes continue
through their requested implementation. Root solver state remains resident.

THE NEGATIVE CONTROL. The patch solver/sabotage/w1084c_dot_owner_value_early.patch
makes every owner above rank 0 read its leaf range one VALUE early. The shards'
own `rows` do not move, so their buffers keep their lengths
and the fold still sees `leaves` partials at their true positions; only the
values inside each leaf move. Inert at one device (`rank > 0`); the verify's
multi-driver check (two ranks on one GPU) refuses it.
"""
from core.device_plan import device_plan_device, device_plan_setting
from std.os import getenv
from max.gpu.host import DeviceContext, DeviceBuffer
from core.driver_device_ctx import driver_device_ctx_on
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.multi_gpu import transfer_queued
from gemm.contract import CONTRACT_K_LEAF_MIN, contract_leaf_size
from gemm.checks.gemm_identical import (
    identical_gemm_leaf_kernel, identical_gemm_fold_kernel,
    SPLITK_LEAF_TPB, SPLITK_FOLD_TPB,
)


@fieldwise_init
struct DotShard(Movable):
    var ctx: DeviceContext
    var a: DeviceBuffer[DType.float32]
    var b: DeviceBuffer[DType.float32]
    var partials: DeviceBuffer[DType.float32]
    var first: Int
    var count: Int
    var rows: Int
    var length: Int  # the whole dot's values, over every shard

    def __deinit__(deinit self):
        _ = self.a^
        _ = self.b^
        _ = self.partials^
        try:
            self.ctx.synchronize()
        except:
            pass
        _ = self.ctx^


def profile_dot_parallel(
    ctx: DeviceContext, mut c: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32], mut b: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32], k: Int,
    mut held: List[DotShard],
) raises -> Bool:
    """`held`: the caller's slot for the shards, whose partials the root's
    queue still copies from on return: the caller names it past its own
    wait. The next dot of the same length sends its vectors into the same
    shards (a coordinate descent takes one dot a coordinate), after the
    first wait below has drained this one. Untouched on one device."""
    var value = device_plan_setting("MOJOLEARN_SOLVER_DEVICE_COUNT")
    if value == "" or value == "1":
        return False
    var count = Int(value)
    # fast-kernels2 (2026-12-07): the shards run the identical split-K GEMM
    # profile's leaf and fold kernels. A `fast` library reaches this only from
    # the per-fit reductions of the weighted fit (solver/impl/cd_weighted.mojo:
    # sum of weights, weighted means, the intercept dot), never from a sweep:
    # its multi-device sweeps are the covariance form of cd_fit_traced
    # (solver/impl/cd_fast.mojo cd_fast_covariance_fit). Those per-fit dots run on the root device.
    # IDENTICAL is unchanged.
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        return False
    if count < 1 or count > 64:
        raise Error("parallel solver requires IDENTICAL and 1..64 devices")
    # one leaf has nothing to shard (v1: k <= 128; the profile's own bound)
    if k <= CONTRACT_K_LEAF_MIN:
        return False
    var leaf = contract_leaf_size(k)
    var leaves = (k + leaf - 1) // leaf
    var active = min(count, leaves)
    ctx.synchronize()  # the vectors are written, and the copies of the dot before are read
    if len(held) != active or held[0].length != k:
        held = _dot_shards(k, leaf, leaves, active)
    for rank in range(active):  # driver-loop: over the plan's device shards
        ref shard = held[rank]
        var source = shard.first * leaf
        var source_a = a.create_sub_buffer[DType.float32](source, shard.rows)
        var source_b = b.create_sub_buffer[DType.float32](source, shard.rows)
        transfer_queued(ctx, shard.ctx, source_a, shard.a)
        transfer_queued(ctx, shard.ctx, source_b, shard.b)
    ctx.synchronize()  # one wait for every device's copies
    for rank in range(active):  # driver-loop: over the plan's device shards
        ref shard = held[rank]
        shard.ctx.enqueue_function[identical_gemm_leaf_kernel](
            shard.partials.unsafe_ptr(), shard.a.unsafe_ptr(), shard.b.unsafe_ptr(),
            Int32(1), Int32(1), Int32(shard.rows), Int32(leaf), Int32(shard.count),
            Int32(shard.rows), Int32(1), Int32(1), Int32(shard.rows), Int32(shard.count),
            grid_dim=((shard.count + SPLITK_LEAF_TPB - 1) // SPLITK_LEAF_TPB, 1, 1),
            block_dim=(SPLITK_LEAF_TPB, 1, 1))
    for rank in range(active):  # driver-loop: over the plan's device shards
        ref shard = held[rank]
        shard.ctx.synchronize()
        var destination = ws.create_sub_buffer[DType.float32](shard.first, shard.count)
        transfer_queued(shard.ctx, ctx, shard.partials, destination)
    for rank in range(active):  # driver-loop: over the plan's device shards (every copy is under way)
        held[rank].ctx.synchronize()
    ctx.enqueue_function[identical_gemm_fold_kernel[False]](
        c.unsafe_ptr(), ws.unsafe_ptr(), Int32(1), Int32(leaves), Int32(leaves),
        grid_dim=(1, 1, 1), block_dim=(SPLITK_FOLD_TPB, 1, 1))
    return True


def _dot_shards(k: Int, leaf: Int, leaves: Int, active: Int) raises -> List[DotShard]:
    """The owners of a `k`-long dot, one a device: whole leaves, room for its run of both vectors and its partials."""
    var shards = List[DotShard](capacity=active)
    var seen = List[Int]()  # the device of each rank so far (driver_device_ctx_on)
    for rank in range(active):  # driver-loop: over the plan's device shards
        var first = leaves * rank // active
        var width = leaves * (rank + 1) // active - first
        var rows = min(k - first * leaf, width * leaf)
        var device = driver_device_ctx_on(device_plan_device(rank), seen)
        var local_a = device.enqueue_create_buffer[DType.float32](rows)
        var local_b = device.enqueue_create_buffer[DType.float32](rows)
        var partials = device.enqueue_create_buffer[DType.float32](width)
        device.synchronize()
        shards.append(DotShard(device^, local_a^, local_b^, partials^, first, width, rows, k))
    return shards^
