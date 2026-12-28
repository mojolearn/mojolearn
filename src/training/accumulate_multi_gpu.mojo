# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Partition gradient columns; retain the original microbatch tree per cell.

One host thread drives each device: it uploads its column range of every
microbatch from the caller's buffer and runs the same tree, over all
microbatches in their original order, on its own GPU.
The caller receives output only after every owner succeeds.
"""
from std.sys import is_defined
from std.sys.defines import get_defined_int
from max.gpu.host import DeviceBuffer, DeviceContext
from core.driver_device_ctx import MULTI_GPU_DRIVER_CTX, driver_caller_device, driver_rank_ctx
from core.device_plan import DevicePlan
from training.optimizer_device_plan import optimizer_device_plan
from core.host_parallel import host_parallelize
from core.hostptr import copy_f32
from core.step_phase import STEP_PHASE_TIMERS
from training.samba_ops import samba_accumulate_buffer, samba_accumulate_host, samba_validate_accumulation, _refuse_nonfinite


comptime ACCUMULATE_POOL_FAULT = is_defined["MOJOLEARN_ACCUMULATE_POOL_FAULT"]()
#: the rank the sabotage build fails (`-D MOJOLEARN_ACCUMULATE_FAIL_RANK=<r>`,
#: default -1: none). Was an environment read per shard reduce inside the
#: fault build until 2026-11-15 (lane envgate-train-seq-mamba).
comptime ACCUMULATE_FAIL_RANK = get_defined_int["MOJOLEARN_ACCUMULATE_FAIL_RANK", -1]()


def accumulate_pool_fault_available() -> Int:
    return 1 if ACCUMULATE_POOL_FAULT else 0


def parallel_accumulate_host(
    ctx: DeviceContext,
    plan: DevicePlan,
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    parts_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n: Int, a: Int, t_tokens: Int,
) raises -> Int:
    # The optimizer device count comes from the plan the binding entry
    # built once from MOJOLEARN_OPTIMIZER_DEVICE_COUNT (parsed as before).
    var devices = plan.count
    if devices == 1:
        return samba_accumulate_host(ctx,out_ptr,parts_ptr,n,a,t_tokens)
    if devices < 1 or devices > 64:
        raise Error("parallel accumulation requires 1..64 devices")
    comptime if STEP_PHASE_TIMERS:
        raise Error("parallel accumulation cannot use process-global phase counters")
    samba_validate_accumulation(n,a,t_tokens)
    if n > 2147483647 or a > 9223372036854775807 // n:
        raise Error("parallel accumulation: shape exceeds native index bounds")
    _refuse_nonfinite("accumulate parts",parts_ptr,n*a)
    if a == 1:
        return samba_accumulate_host(ctx,out_ptr,parts_ptr,n,a,t_tokens)
    devices = min(devices,n)
    var result = List[Float32](length=n,fill=Float32(0))
    var contexts = List[DeviceContext]()
    var caller = driver_caller_device()  # lane driver-ctx: the driving thread's record, read once
    for rank in range(devices):
        contexts.append(driver_rank_ctx[MULTI_GPU_DRIVER_CTX](plan, caller, rank))  # the plan's device of the rank (the rank itself without a bound plan); a repeated device gets its own context
    var failures = List[Int](length=devices,fill=0)
    var cp = rebind[MutPointer[DeviceContext, MutUntrackedOrigin]](contexts.unsafe_ptr())
    var rp = rebind[MutPointer[Float32, MutUntrackedOrigin]](result.unsafe_ptr())
    var fp = rebind[MutPointer[Int, MutUntrackedOrigin]](failures.unsafe_ptr())
    def _reduce(rank: Int) {imm cp, imm rp, imm fp, imm parts_ptr, imm n, imm a, imm devices}:
        try:
            var first = n*rank//devices
            var count = n*(rank+1)//devices-first
            # This rank's column range of every microbatch goes straight
            # from the caller's buffer into this rank's device (no host
            # gather), then the tree runs there.
            var src = cp[unsafe_offset=rank].enqueue_create_buffer[DType.float32](a*count)
            var views = List[DeviceBuffer[DType.float32]]()
            for microbatch in range(a):
                var view = src.create_sub_buffer[DType.float32](microbatch*count,count)
                cp[unsafe_offset=rank].enqueue_copy(dst_buf=view,src_ptr=parts_ptr.unsafe_offset(microbatch*n).unsafe_offset(first))
                views.append(view^)
            cp[unsafe_offset=rank].synchronize()
            _ = views^
            _ = samba_accumulate_buffer(cp[unsafe_offset=rank],src^,rp.unsafe_offset(first),count,a)
            comptime if ACCUMULATE_POOL_FAULT:
                if ACCUMULATE_FAIL_RANK == rank:
                    raise Error("injected post-compute accumulation refusal")
        except:
            fp[unsafe_offset=rank] = 1
    host_parallelize(_reduce,devices)
    for rank in range(devices):
        if failures[rank] != 0:
            raise Error("parallel accumulation: shard "+String(rank)+" refused; output unchanged")
    _ = contexts^
    copy_f32(result.unsafe_ptr(),out_ptr,n)
    return n


def parallel_accumulate_host(
    ctx: DeviceContext,
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    parts_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n: Int, a: Int, t_tokens: Int,
) raises -> Int:
    # Plan-less entry for the native dispatch table and the training binding:
    # the plan is read once here.
    var plan = optimizer_device_plan()
    return parallel_accumulate_host(ctx, plan, out_ptr, parts_ptr, n, a, t_tokens)
