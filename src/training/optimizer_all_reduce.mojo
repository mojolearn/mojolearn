# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The optimizer's gradient all-reduce (lane dist-optim, 2026-12-07): the mean of R replica gradients in a FIXED
order, on the devices of the optimizer's device plan, in parallel.

THE REFERENCE. PyTorch's data parallelism (torch.nn.parallel.DistributedDataParallel with its default communication
hook, torch.distributed.algorithms.ddp_comm_hooks.default_hooks.allreduce_hook) divides every replica's gradient by
the world size and then all-reduces the quotients with SUM: g = sum_r (g_r / W). NCCL's sum order is not fixed; here
it is: the quotients are added in ascending replica rank, element by element, each step the cross-vendor fold's step
(core/hotpath_impl_rows.mojo `ordered_fold_step`, its device twin core/hotpath_device.mojo `_ordered_fold_kernel`:
ftz(ftz(acc) + ftz(x)), one float32 rounding, a NaN stored as the canonical word), the first quotient taken as it is
(the Coordinator's gather copies shard 0, then folds shards 1..). Each quotient is `identical_div(g_r, W)` (the flush
model around one correctly rounded division; plain `/` in a `fast` library).

THE TWO FORMS.
- ALL_REDUCE_FOLD: dst[n] = the mean above (one process holds every replica's gradient).
- ALL_REDUCE_SCALE: dst[R * n] = every quotient g_r / W, replica-major (a process that joined a Coordinator sends
  its replicas' quotients as its logical shards; the Coordinator folds every process's shards in shard order with
  the same step, core/cross_vendor_native_run.mojo `cross_coordinator_step_with`). So one process with all W
  replicas and P processes holding them as shards 0..W-1 produce the same bits, and so do 1 and D devices: a device
  owns a contiguous column range and never changes an element's arithmetic.

Parallel plan: the columns (the flat registry, every tensor back to back) split over the plan's devices; one host
thread drives each device (uploads its range of every replica, ONE launch, one download); every element is one
thread. The host column (the CPU library) splits the elements over the host's cores. The per-device buffers are
placed once per (registry size, replica count, form) and kept in the optimizer (`AllReduceDevices`), not per step.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.driver_device_ctx import MULTI_GPU_DRIVER_CTX, driver_caller_device, driver_rank_ctx
from core.device_plan import DevicePlan
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.hotpath_impl_rows import ordered_fold_step
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from checks.numerics import ftz, identical_div
from metrics.checks.pinned_sum import canonicalize_nan

comptime ALL_REDUCE_FOLD = 0
comptime ALL_REDUCE_SCALE = 1
comptime ALL_REDUCE_MAX_DEVICES = 64
comptime _ALL_REDUCE_TPB = 256
comptime _INT32_SPAN = 2147483647
comptime _F32 = MutPointer[Float32, MutAnyOrigin]
comptime _UF32 = MutPointer[Float32, MutUntrackedOrigin]


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _blocks(count: Int) -> Int:
    return (count + _ALL_REDUCE_TPB - 1) // _ALL_REDUCE_TPB if count > 0 else 1


def _all_reduce_kernel(dst: _F32, stage: _F32, replicas_: Int32, n_: Int32, world: Float32, form: Int32):
    """One element per thread. FOLD: dst[i] = q_0 then the fold of q_1 .. q_{R-1} (q_r = stage[r * n + i] / W).
    SCALE: dst[r * n + i] = q_r for every r."""
    var i = _tid()
    var n = Int(n_)
    if i >= n:
        return
    var replicas = Int(replicas_)
    if form == Int32(ALL_REDUCE_FOLD):
        var acc = identical_div(stage.unsafe_load(i), world)
        for r in range(1, replicas):  # driver-loop: over this element's replicas in ascending rank
            var q = identical_div(stage.unsafe_load(r * n + i), world)
            acc = canonicalize_nan(ftz(ftz(acc) + ftz(q)))
        dst.unsafe_store(i, acc)
    else:
        for r in range(replicas):  # driver-loop: over this element's replicas in ascending rank
            dst.unsafe_store(r * n + i, identical_div(stage.unsafe_load(r * n + i), world))


def all_reduce_launch(ctx: DeviceContext, mut dst: DeviceBuffer[DType.float32], mut stage: DeviceBuffer[DType.float32],
                      replicas: Int, n: Int, world: Float32, form: Int) raises:
    """The one launch of the kernel over `replicas` rows of `n` elements in `stage`, into `dst` (n elements for FOLD,
    replicas x n for SCALE), enqueued on `ctx`: each rank of `all_reduce_run`, and replica gradients that are already on
    the device (training/optimizer_device_mean.mojo, lane w703c)."""
    ctx.enqueue_function[_all_reduce_kernel](
        dst.unsafe_ptr(), stage.unsafe_ptr(), Int32(replicas), Int32(n), world, Int32(form),
        grid_dim=_blocks(n), block_dim=_ALL_REDUCE_TPB,
    )


struct AllReduceDevices(Movable):
    """The per-device state of one optimizer's all-reduce, placed once per (n, replicas, form, plan) and kept: the
    process-lifetime context of each rank, its staging buffer (replicas x its columns) and its output buffer."""
    var n: Int
    var replicas: Int
    var form: Int
    var devices: Int
    var firsts: List[Int]
    var counts: List[Int]
    var contexts: List[DeviceContext]
    var stages: List[DeviceBuffer[DType.float32]]
    var outs: List[DeviceBuffer[DType.float32]]
    var failures: List[Int]

    def __init__(out self):
        self.n = -1
        self.replicas = 0
        self.form = -1
        self.devices = 0
        self.firsts = List[Int]()
        self.counts = List[Int]()
        self.contexts = List[DeviceContext]()
        self.stages = List[DeviceBuffer[DType.float32]]()
        self.outs = List[DeviceBuffer[DType.float32]]()
        self.failures = List[Int]()


def all_reduce_validate(n: Int, replicas: Int, world: Int, form: Int) raises:
    if n < 0 or replicas < 1:
        raise Error("ValueError: all-reduce: at least one replica gradient is required")
    if world < replicas:
        raise Error("ValueError: all-reduce: world_size " + String(world) + " is smaller than the "
            + String(replicas) + " replica gradients given")
    if form != ALL_REDUCE_FOLD and form != ALL_REDUCE_SCALE:
        raise Error("all-reduce: unknown form " + String(form))
    if n > 0 and replicas > _INT32_SPAN // n:
        raise Error("ValueError: all-reduce: " + String(replicas) + " replicas of " + String(n)
            + " floats exceed the native index bound")


def _place(mut s: AllReduceDevices, plan: DevicePlan, n: Int, replicas: Int, form: Int) raises:
    """Place the per-device buffers once (again only when the registry, the replica count, the form or the plan's
    device count changes)."""
    var devices = max(1, min(plan.count, n))
    if devices > ALL_REDUCE_MAX_DEVICES:
        raise Error("ValueError: all-reduce: the optimizer device plan names " + String(plan.count)
            + " devices; at most 64")
    if s.n == n and s.replicas == replicas and s.form == form and s.devices == devices:
        return
    s.firsts = List[Int]()
    s.counts = List[Int]()
    s.contexts = List[DeviceContext]()
    s.stages = List[DeviceBuffer[DType.float32]]()
    s.outs = List[DeviceBuffer[DType.float32]]()
    s.failures = List[Int](length=devices, fill=0)
    # lane driver-ctx: the driving thread's record, read once; rank k's context is keyed by (it, k)
    var caller = driver_caller_device()
    for rank in range(devices):  # driver-loop: over the plan's ranks (placement, once)
        var first = n * rank // devices
        var count = n * (rank + 1) // devices - first
        # each rank takes the process-lifetime context of (caller, its device); a device an earlier rank has (two
        # ranks on one GPU) gets a context of its own, so two rank threads never share a command stream
        var ctx = driver_rank_ctx[MULTI_GPU_DRIVER_CTX](plan, caller, rank)
        var width = max(count, 1)
        s.stages.append(ctx.enqueue_create_buffer[DType.float32](replicas * width))
        s.outs.append(ctx.enqueue_create_buffer[DType.float32]((1 if form == ALL_REDUCE_FOLD else replicas) * width))
        ctx.synchronize()
        s.contexts.append(ctx^)
        s.firsts.append(first)
        s.counts.append(count)
    s.n = n
    s.replicas = replicas
    s.form = form
    s.devices = devices


def _host_run(dst: Int, parts: List[Int], offsets: List[Int], tensors: Int, replicas: Int, n: Int,
              world: Float32, form: Int) raises:
    """The host column: the elements split over the host's cores; inside an element the replicas in rank order."""
    var tasks = host_predict_task_count_work(n, n * replicas)
    var chunk = host_predict_chunk(n, tasks)
    var dp = _UF32(unsafe_from_address=dst)
    var pp = rebind[MutPointer[Int, MutUntrackedOrigin]](parts.unsafe_ptr())
    var op = rebind[MutPointer[Int, MutUntrackedOrigin]](offsets.unsafe_ptr())

    def _part(t: Int) {imm dp, imm pp, imm op, imm tensors, imm replicas, imm n, imm world, imm form, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for j in range(tensors):  # driver-loop: over the parameter tensors this task's range meets
            var a = max(lo, op[unsafe_offset=j])
            var b = min(hi, op[unsafe_offset=j + 1])
            for k in range(a, b):  # parallel: this task's elements of tensor j
                var at = k - op[unsafe_offset=j]
                if form == ALL_REDUCE_FOLD:
                    var acc = identical_div(_UF32(unsafe_from_address=pp[unsafe_offset=j])[unsafe_offset=at], world)
                    for r in range(1, replicas):  # driver-loop: over this element's replicas in ascending rank
                        var q = identical_div(_UF32(unsafe_from_address=pp[unsafe_offset=r * tensors + j])[unsafe_offset=at], world)
                        acc = ordered_fold_step(acc, q)
                    dp[unsafe_offset=k] = acc
                else:
                    for r in range(replicas):  # driver-loop: over this element's replicas in ascending rank
                        dp[unsafe_offset=r * n + k] = identical_div(_UF32(unsafe_from_address=pp[unsafe_offset=r * tensors + j])[unsafe_offset=at], world)
    host_parallelize(_part, (n + chunk - 1) // chunk)
    _ = len(parts)
    _ = len(offsets)


def all_reduce_run(mut s: AllReduceDevices, plan: DevicePlan, dst: Int, parts: List[Int], offsets: List[Int],
                   replicas: Int, world: Int, form: Int) raises:
    """`dst` (n floats for FOLD, replicas * n for SCALE, host memory) from the replica gradients: `parts` holds
    replicas x J host addresses (replica-major), `offsets` the J + 1 flat offsets of the registry. `dst` is the
    optimizer's own scratch: a refusal leaves it partly written and the caller's parameters and state untouched (the
    step runs only after this returns)."""
    var tensors = len(offsets) - 1
    var n = offsets[tensors]
    all_reduce_validate(n, replicas, world, form)
    if len(parts) != replicas * tensors:
        raise Error("all-reduce: " + String(len(parts)) + " gradient addresses for " + String(replicas)
            + " replicas of " + String(tensors) + " tensors")
    if n == 0:
        return
    var w = Float32(world)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _host_run(dst, parts, offsets, tensors, replicas, n, w, form)
        return
    else:
        _place(s, plan, n, replicas, form)
        var devices = s.devices
        for rank in range(devices):  # driver-loop: over the plan's ranks
            s.failures[rank] = 0
        var cp = rebind[MutPointer[DeviceContext, MutUntrackedOrigin]](s.contexts.unsafe_ptr())
        var sp = rebind[MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin]](s.stages.unsafe_ptr())
        var op_ = rebind[MutPointer[DeviceBuffer[DType.float32], MutUntrackedOrigin]](s.outs.unsafe_ptr())
        var fp = rebind[MutPointer[Int, MutUntrackedOrigin]](s.failures.unsafe_ptr())
        var firsts = rebind[MutPointer[Int, MutUntrackedOrigin]](s.firsts.unsafe_ptr())
        var counts = rebind[MutPointer[Int, MutUntrackedOrigin]](s.counts.unsafe_ptr())
        var pp = rebind[MutPointer[Int, MutUntrackedOrigin]](parts.unsafe_ptr())
        var offp = rebind[MutPointer[Int, MutUntrackedOrigin]](offsets.unsafe_ptr())

        def _rank(rank: Int) {imm cp, imm sp, imm op_, imm fp, imm firsts, imm counts, imm pp, imm offp,
                               imm tensors, imm replicas, imm n, imm w, imm form, imm dst}:
            try:
                var first = firsts[unsafe_offset=rank]
                var count = counts[unsafe_offset=rank]
                if count == 0:
                    return
                var end = first + count
                # this rank's columns of every replica go straight from the caller's tensors into its stage
                for r in range(replicas):  # driver-loop: over the replicas in ascending rank
                    for j in range(tensors):  # driver-loop: over the parameter tensors this rank's columns meet
                        var lo = max(first, offp[unsafe_offset=j])
                        var hi = min(end, offp[unsafe_offset=j + 1])
                        if lo < hi:
                            var view = sp[unsafe_offset=rank].create_sub_buffer[DType.float32](r * count + (lo - first), hi - lo)
                            cp[unsafe_offset=rank].enqueue_copy(dst_buf=view, src_ptr=_UF32(unsafe_from_address=pp[unsafe_offset=r * tensors + j]).unsafe_offset(lo - offp[unsafe_offset=j]))
                            _ = view^
                all_reduce_launch(cp[unsafe_offset=rank], op_[unsafe_offset=rank], sp[unsafe_offset=rank], replicas, count, w, form)
                if form == ALL_REDUCE_FOLD:
                    var out = op_[unsafe_offset=rank].create_sub_buffer[DType.float32](0, count)
                    cp[unsafe_offset=rank].enqueue_copy(dst_ptr=_UF32(unsafe_from_address=dst).unsafe_offset(first), src_buf=out)
                    cp[unsafe_offset=rank].synchronize()
                    _ = out^
                else:
                    for r in range(replicas):  # driver-loop: over the replicas' quotient rows
                        var out = op_[unsafe_offset=rank].create_sub_buffer[DType.float32](r * count, count)
                        cp[unsafe_offset=rank].enqueue_copy(dst_ptr=_UF32(unsafe_from_address=dst).unsafe_offset(r * n).unsafe_offset(first), src_buf=out)
                        _ = out^
                    cp[unsafe_offset=rank].synchronize()
            except:
                fp[unsafe_offset=rank] = 1
        host_parallelize(_rank, devices)
        for rank in range(devices):  # driver-loop: over the plan's ranks (failure propagation)
            if s.failures[rank] != 0:
                raise Error("RuntimeError: all-reduce: device rank " + String(rank)
                    + " refused; the optimizer state is unchanged")
        _ = len(parts)
        _ = len(offsets)
