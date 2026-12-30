# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Cooperative KMeans assignment. Split whole row tiles, never feature sums.

The original policy and centroid order run on every shard. Full-data centroid
updates, inertia, initialization and convergence remain in the existing driver.
This correctness path stages buffers per call; it makes no throughput claim.
"""
from core.device_plan import DevicePlan, device_plan_current
from max.gpu.host import DeviceContext, DeviceBuffer
from core.driver_device_ctx import driver_device_ctx
from std.os import getenv
from cluster.impl.distance.fused_distance_nn.simt_kernel import fused_distance_nn_kernel
from neighbors.impl.distance.detail.pairwise_distance_base import launch_config_generator
from core.multi_gpu import transfer_queued


@fieldwise_init
struct AssignmentShard(Movable):
    var ctx: DeviceContext
    var x: DeviceBuffer[DType.float32]
    var xn: DeviceBuffer[DType.float32]
    var c: DeviceBuffer[DType.float32]
    var cn: DeviceBuffer[DType.float32]
    var key: DeviceBuffer[DType.uint32]
    var value: DeviceBuffer[DType.float32]
    var begin: Int
    var rows: Int

    def __deinit__(deinit self):
        _ = self.x^
        _ = self.xn^
        _ = self.c^
        _ = self.cn^
        _ = self.key^
        _ = self.value^
        try:
            self.ctx.synchronize()
        except:
            pass
        _ = self.ctx^


def kmeans_device_plan() raises -> DevicePlan:
    """The KMeans family's device plan, read once at a family entry
    (plan MULTI_GPU_ENCAPSULATION_20261103 (git history)). Its `setting` is what
    `device_plan_setting("MOJOLEARN_KMEANS_DEVICE_COUNT")` returned, so
    `assignment_device_count` parses the same text as before."""
    return device_plan_current("MOJOLEARN_KMEANS_DEVICE_COUNT", "")


def assignment_device_count(dplan: DevicePlan) raises -> Int:
    var value = dplan.setting
    if value == "":
        return 1
    var count = Int(value)
    if count < 1 or count > 64:
        raise Error("KMeans device count must be in [1, 64]")
    # fast-refusals (2026-12-07): the `count > 1` refusal outside IDENTICAL is
    # gone. The shards run `fused_distance_nn_kernel`, the kernel the one-device
    # assignment below runs in both modes, over whole row tiles; no value from
    # one shard is combined with another's, so `fast` takes the same split.
    return count


def assignment_parallel[veclen: Int, kblk: Int, tr: Int, tc: Int](
    ctx: DeviceContext, mut out_key: DeviceBuffer[DType.uint32],
    mut out_value: DeviceBuffer[DType.float32], mut x: DeviceBuffer[DType.float32],
    mut centroids: DeviceBuffer[DType.float32], mut x_norm: DeviceBuffer[DType.float32],
    mut centroid_norm: DeviceBuffer[DType.float32], n_samples: Int,
    n_clusters: Int, n_features: Int, is_sqrt: Int32, count: Int,
    dplan: DevicePlan,
) raises:
    comptime mblk = 4 * tr
    comptime nblk = 4 * tc
    comptime threads = tr * tc
    comptime smem = (mblk + nblk) * (kblk + veclen) * 4 + (mblk + nblk) * 4
    var tiles = (n_samples + mblk - 1) // mblk
    var active = min(count, tiles)
    var shards = List[AssignmentShard]()
    ctx.synchronize()
    for rank in range(active):
        var begin = (tiles * rank // active) * mblk
        var end = min(n_samples, (tiles * (rank + 1) // active) * mblk)
        var rows = end - begin
        var source = begin
        var device = driver_device_ctx(dplan, rank)
        var sx = device.enqueue_create_buffer[DType.float32](rows * n_features)
        var sxn = device.enqueue_create_buffer[DType.float32](rows)
        var sc = device.enqueue_create_buffer[DType.float32](n_clusters * n_features)
        var scn = device.enqueue_create_buffer[DType.float32](n_clusters)
        var key = device.enqueue_create_buffer[DType.uint32](rows)
        var value = device.enqueue_create_buffer[DType.float32](rows)
        device.synchronize()
        var xv = x.create_sub_buffer[DType.float32](source * n_features, rows * n_features)
        var nv = x_norm.create_sub_buffer[DType.float32](source, rows)
        # THE CENTROIDS BY THEIR COUNT, NOT BY THEIR BUFFER (2026-12-20). A caller's centroid buffer may hold more
        # than `n_clusters` rows: the seeding passes its candidate buffers (their capacity, the count in use as
        # `n_clusters`). A whole-buffer copy of such a buffer into this rank's `n_clusters`-row copy was refused
        # ("Destination buffer size must be >= source buffer size") at the first split assignment of a seeding,
        # which is every split fit that seeds on the device (KMeans, and the mixture's KMeans start). The copy is
        # of the first `n_clusters` rows, the rows the kernel reads; on one device nothing is copied at all.
        var cv = centroids.create_sub_buffer[DType.float32](0, n_clusters * n_features)
        var cnv = centroid_norm.create_sub_buffer[DType.float32](0, n_clusters)
        transfer_queued(ctx, device, xv, sx)
        transfer_queued(ctx, device, nv, sxn)
        transfer_queued(ctx, device, cv, sc)
        transfer_queued(ctx, device, cnv, scn)
        ctx.synchronize()
        _ = cv^
        _ = cnv^
        shards.append(AssignmentShard(device^, sx^, sxn^, sc^, scn^, key^, value^, begin, rows))
    for rank in range(active):
        ref shard = shards[rank]
        var cfg = launch_config_generator(shard.rows, n_clusters, mblk, nblk, threads, smem)
        shard.ctx.enqueue_function[fused_distance_nn_kernel[veclen, kblk, tr, tc]](
            shard.key.unsafe_ptr(), shard.value.unsafe_ptr(), shard.x.unsafe_ptr(),
            shard.c.unsafe_ptr(), shard.xn.unsafe_ptr(), shard.cn.unsafe_ptr(),
            Int32(shard.rows), Int32(n_clusters), Int32(n_features), is_sqrt,
            grid_dim=(1, cfg[1], 1), block_dim=(threads, 1, 1))
    # Kernels are in flight together. Gather exact result bytes into original
    # row positions; no per-device centroid sums ever enter the arithmetic.
    for rank in range(active):
        ref shard = shards[rank]
        var keys = out_key.create_sub_buffer[DType.uint32](shard.begin, shard.rows)
        var values = out_value.create_sub_buffer[DType.float32](shard.begin, shard.rows)
        transfer_queued(shard.ctx, ctx, shard.key, keys)
        transfer_queued(shard.ctx, ctx, shard.value, values)
        shard.ctx.synchronize()
    ctx.synchronize()
    _ = shards^  # the copies above run on the root's queue: past its wait
