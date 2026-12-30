# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Row-sharded SVM kernel matrices over a `DevicePlan`
(plan MULTI_GPU_ENCAPSULATION_20261103 (git history)).

`kernel_matrix_dispatch(plan, ...)` is the one SVM kernel-matrix entry above
the single-device `kernel_op` (svm/impl/distance/kernel_matrices.mojo). With
`plan.single()` it calls `kernel_op` unchanged; otherwise it partitions the
output rows over the plan's devices (`_kernel_rows`). The single-device file
keeps no device-count branch and reads no thread plan: the plan value is read
once at the family's native entry (svm/estimator.mojo, the kernel-method
entries) and passed down.

The order of the old in-`kernel_op` branch is kept: empty shapes return, the
C22 symmetric triangle answers ahead of any sharding, then the device count
is parsed from the plan's raw setting and refused outside IDENTICAL or
1..64, exactly as before. No single-device bit can move: that path is the
same `kernel_op` call with the same arguments.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.driver_device_ctx import driver_device_ctx

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_plan import DevicePlan
from core.host_parallel import host_parallelize
from core.multi_gpu import peer_clone, transfer_queued
from core.step_phase import STEP_PHASE_TIMERS
from svm.impl.distance.kernel_matrices import (
    kernel_op,
    kernel_workspace_floats,
)
from svm.impl.svm_parameter import KERNEL_RBF, KernelParams


def kernel_matrix_dispatch(
    plan: DevicePlan,
    ctx: DeviceContext,
    kp: KernelParams,
    mut output: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32],
    m: Int,
    n: Int,
    k: Int,
    mut norm_a: DeviceBuffer[DType.float32],
    mut norm_b: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
) raises:
    """`kernel_op` on one device, or its output rows over `plan`'s devices.

    Same buffers and postcondition as `kernel_op`: `output[m x n] = K(a_i,
    b_j)`, row-major. ASYNCHRONOUS on one device; the sharded form
    synchronizes before it returns."""
    # The old branch sat after kernel_op's empty-shape return, so it still
    # answers first whatever the plan says.
    # (Sweep 2026-11-15: the always-False kernel_op_takes_triangle test (C22 triangle, MOJOLEARN_CLASSICAL_C22_TRIANGLE) removed.)
    if plan.single() or m <= 0 or n <= 0:
        kernel_op(ctx, kp, output, a, b, m, n, k, norm_a, norm_b, ws)
        return
    var count = _device_count(plan)
    # Named under IDENTICAL only: under FAST the kernel_op -> _kernel_rows ->
    # kernel_op cycle reached MAX matmul and hung NVPTX/AMDGPU (0.8.19).
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        var none = List[SVMPeerRows]()
        _kernel_rows(plan, ctx, kp, output, a, b, m, n, k, norm_a, norm_b, count, none, 0)


def kernel_matrix_dispatch(
    plan: DevicePlan,
    ctx: DeviceContext,
    kp: KernelParams,
    mut output: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    first: Int,
    m: Int,
    n: Int,
    k: Int,
    mut norm_a: DeviceBuffer[DType.float32],
    mut norms: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    mut held: List[SVMPeerRows],
) raises:
    """`kernel_matrix_dispatch` against the rows [first, first + n) of an X that no step of the fit writes (`norms`: its
    row norms, read by the RBF kernel): `held`, the fit's, keeps X on each device from the first call that shards onto it,
    so a call sends the rows of `a` alone. Empty and unread on one device."""
    var rbf = kp.kernel == KERNEL_RBF
    var b = x.create_sub_buffer[DType.float32](first * k, n * k)
    var norm_b = norms.create_sub_buffer[DType.float32](first if rbf else 0, n if rbf else 1)
    if plan.single() or m <= 0 or n <= 0:
        kernel_op(ctx, kp, output, a, b, m, n, k, norm_a, norm_b, ws)
        return
    var count = _device_count(plan)
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        for rank in range(len(held), min(count, m)):  # driver-loop: over the ranks that hold no X yet, once a fit each
            var device = driver_device_ctx(plan, rank)
            var x_there = peer_clone(ctx, device, x)
            var norms_there = peer_clone(ctx, device, norms)
            device.synchronize()
            held.append(SVMPeerRows(device^, x_there^, norms_there^))
        _kernel_rows(plan, ctx, kp, output, a, b, m, n, k, norm_a, norm_b, count, held, first)


def _device_count(plan: DevicePlan) raises -> Int:
    """The devices of a plan of several, or its refusal."""
    var count = Int(plan.setting)
    # fast-refusals (2026-12-07): `fast` has no multi-device kernel here (the
    # FAST kernel_op -> _kernel_rows cycle hung the GPU compilers, below), so it
    # refuses in words that say so; one device runs. IDENTICAL is unchanged.
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        raise Error("parallel SVM kernels: this fast library has no multi-device kernel; one device runs in fast, "
                    + "and the identical library shards the kernel rows over 1..64 devices")
    if count < 1 or count > 64:
        raise Error("parallel SVM kernels require IDENTICAL and 1..64 devices")
    return count


@fieldwise_init
struct SVMPeerRows(Movable):
    """One device's copy of a fit's X and of its row norms (`kernel_matrix_dispatch` with `held`)."""
    var ctx: DeviceContext
    var x: DeviceBuffer[DType.float32]
    var norms: DeviceBuffer[DType.float32]

    def __deinit__(deinit self):
        _ = self.x^
        _ = self.norms^
        try:
            self.ctx.synchronize()
        except:
            pass
        _ = self.ctx^


@fieldwise_init
struct SVMKernelShard(Movable):
    var ctx: DeviceContext
    var a: DeviceBuffer[DType.float32]
    var b: DeviceBuffer[DType.float32]
    var norm_a: DeviceBuffer[DType.float32]
    var norm_b: DeviceBuffer[DType.float32]
    var out: DeviceBuffer[DType.float32]
    var ws: DeviceBuffer[DType.float32]
    var first: Int
    var rows: Int

    def __deinit__(deinit self):
        _ = self.a^
        _ = self.b^
        _ = self.norm_a^
        _ = self.norm_b^
        _ = self.out^
        _ = self.ws^
        try:
            self.ctx.synchronize()
        except:
            pass
        _ = self.ctx^


def _kernel_rows(plan: DevicePlan, ctx: DeviceContext, kp: KernelParams,
    mut output: DeviceBuffer[DType.float32], mut a: DeviceBuffer[DType.float32],
    mut b: DeviceBuffer[DType.float32], m: Int, n: Int, k: Int,
    mut norm_a: DeviceBuffer[DType.float32], mut norm_b: DeviceBuffer[DType.float32],
    count: Int, held: List[SVMPeerRows], b_first: Int,
) raises:
    """Partition output rows, retaining each original FP32-v1 contraction.
    `held` (empty: `b` is sent): the devices' copies of the matrix whose rows
    from `b_first` on are `b`.

    The feature axis is never split or padded. Original norm bytes and the
    original RBF epilogue are reused. The SMO working set, updates and stopping
    rules remain on the root. Per-call staging is not a speed/capacity claim.
    """
    ctx.synchronize()
    var active = min(count, m)
    comptime if STEP_PHASE_TIMERS:
        if active > 1:
            raise Error("parallel SVM cannot use process-global GEMM phase counters")
    var shards = List[SVMKernelShard]()
    for rank in range(active):  # driver-loop: over the plan's ranks
        var first = m * rank // active
        var rows = m * (rank + 1) // active - first
        var source = first
        var there = len(held) > 0
        var device = held[rank].ctx.copy() if there else driver_device_ctx(plan, rank)
        var av = a.create_sub_buffer[DType.float32](source * k, rows * k)
        var na = norm_a.create_sub_buffer[DType.float32](source if kp.kernel == KERNEL_RBF else 0,
                                                        rows if kp.kernel == KERNEL_RBF else 1)
        var local_a = peer_clone(ctx, device, av)
        var local_na = peer_clone(ctx, device, na)
        var nb_words = n if kp.kernel == KERNEL_RBF else 1
        var local_b: DeviceBuffer[DType.float32]
        var local_nb: DeviceBuffer[DType.float32]
        if there:
            local_b = held[rank].x.create_sub_buffer[DType.float32](b_first * k, n * k)
            local_nb = held[rank].norms.create_sub_buffer[DType.float32](
                b_first if kp.kernel == KERNEL_RBF else 0, nb_words)
        else:
            var bv = b.create_sub_buffer[DType.float32](0, n * k)
            var nb = norm_b.create_sub_buffer[DType.float32](0, nb_words)
            local_b = peer_clone(ctx, device, bv)
            local_nb = peer_clone(ctx, device, nb)
        var output = device.enqueue_create_buffer[DType.float32](rows * n)
        var workspace = device.enqueue_create_buffer[DType.float32](kernel_workspace_floats(rows, n, k))
        device.synchronize()
        shards.append(SVMKernelShard(device^, local_a^, local_b^, local_na^, local_nb^,
                                     output^, workspace^, first, rows))
    var failures = List[Int](length=active, fill=0)
    var sp = rebind[MutPointer[SVMKernelShard, MutUntrackedOrigin]](shards.unsafe_ptr())
    var fp = rebind[MutPointer[Int, MutUntrackedOrigin]](failures.unsafe_ptr())
    def task(rank: Int) {imm sp, imm fp, imm kp, imm n, imm k}:
        try:
            ref shard = sp[unsafe_offset=rank]
            kernel_op(shard.ctx, kp, shard.out, shard.a, shard.b, shard.rows, n, k,
                      shard.norm_a, shard.norm_b, shard.ws)
            shard.ctx.synchronize()
        except:
            fp[unsafe_offset=rank] = 1
    if active == 1:
        task(0)
    else:
        host_parallelize(task, active)
    for rank in range(active):  # driver-loop: over the plan's ranks
        if failures[rank] != 0:
            raise Error("SVM kernel row shard failed: " + String(rank))
    for rank in range(active):  # driver-loop: over the plan's ranks
        ref shard = shards[rank]
        var destination = output.create_sub_buffer[DType.float32](shard.first * n, shard.rows * n)
        transfer_queued(shard.ctx, ctx, shard.out, destination)
        shard.ctx.synchronize()
    ctx.synchronize()
    _ = shards^  # the copies above run on the root's queue: past its wait
