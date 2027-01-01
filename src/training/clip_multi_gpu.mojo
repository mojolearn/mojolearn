# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Whole-tensor gradient ownership with the original global clipping tree.

Each tensor norm keeps the original contraction length and kernel. Only the
small canonical sumsq vector returns to the first device for the original
cross-tensor norm. Scaling uses the resulting original coefficient on every
owner, with full host staging before publication. One tensor must fit an owner.
"""
from max.gpu.host import DeviceContext, DeviceBuffer
from core.driver_device_ctx import MULTI_GPU_DRIVER_CTX, driver_caller_device, driver_rank_ctx
from core.device_plan import DevicePlan
from core.hostptr import copy_f32
from core.step_phase import STEP_PHASE_TIMERS
from training.estimator import identical_clip_grad_norm_host, _offsets_from_ptr
from training.checks.train_loop import _zeros, download_f32
from training.checks.optimizer import (
    identical_clip_coefficient, identical_optimizer_workspace_floats,
    clip_scale_kernel, OPT_TPB, _grid_for,
)
from training.checks.optimizer_contract import refuse_nonfinite_scalar
from training.neural_ab_profiles import NN57_NORM_PROFILE, nn_reduce_pointer_into
from gemm.neural_dispatch import identical_gemm_into
from gemm.contract import OP_NT


# TOMBSTONE: clip_grad_norm, clip_pool_fault_available, optimizer_resident_copy_dev exports (dead native entries: no live caller; clip_grad_norm_ runs optimizer_door_clip) deleted 2026-10-26 by c76141c5c; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_training.patch


def _upload_f32(
    ctx: DeviceContext, ptr: MutPointer[Float32, MutUntrackedOrigin], n: Int
) raises -> DeviceBuffer[DType.float32]:
    """`n` host floats into a new buffer of an owner's context, enqueued (the callers wait). Its body as
    training/samba_ops.mojo held it until lane w923 took that module's uploads to core/device_lent.mojo
    `handed_words`, which answers for the session's context alone: an owner's rank context is never lent an array."""
    var buf = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=buf, src_ptr=ptr)
    return buf^


struct OwnedClipTensor(Movable):
    var owner: Int
    var first: Int
    var gradient: DeviceBuffer[DType.float32]
    var cell: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, owner: Int, first: Int,
                 count: Int, ptr: MutPointer[Float32, MutUntrackedOrigin], mut ws: DeviceBuffer[DType.float32]) raises:
        """The tensor's upload and its squared norm into `cell`, QUEUED on its owner's context, so every owner works at
        once; `ws` is the owner's one workspace, which its tensors use in turn."""
        self.owner = owner
        self.first = first
        self.gradient = _upload_f32(ctx,ptr.unsafe_offset(first),count)
        self.cell = ctx.enqueue_create_buffer[DType.float32](1)
        var ga = self.gradient.create_sub_buffer[DType.float32](0,count)
        var gb = self.gradient.create_sub_buffer[DType.float32](0,count)
        comptime if NN57_NORM_PROFILE:
            nn_reduce_pointer_into[128, True](ctx, self.cell.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), ga.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), count)
        else:
            identical_gemm_into(ctx,self.cell,ga,gb,ws,1,1,count,OP_NT)
        _ = ga
        _ = gb


def _drain(contexts: List[DeviceContext]):
    """Every owner's queue ended, whatever it ends with: the queued copies read and write host words the caller is about
    to drop."""
    for rank in range(len(contexts)):  # small-loop(contexts: the plan's devices, at most 64)
        try:
            contexts[rank].synchronize()
        except:
            pass


def parallel_clip_grad_norm_host(
    ctx: DeviceContext,
    plan: DevicePlan,
    grad_ptr: MutPointer[Float32, MutUntrackedOrigin],
    offsets_ptr: MutPointer[Int32, MutUntrackedOrigin],
    info_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_tensors: Int, max_norm: Float32, refuse_nonfinite: Bool = True,
) raises -> Int:
    # The optimizer device count from the binding entry's plan. (lane w642: refuse_nonfinite False is
    # clip_grad_norm_'s error_if_nonfinite=False, read once by the coefficient)
    var devices = plan.count
    if devices == 1:
        return identical_clip_grad_norm_host(ctx,grad_ptr,offsets_ptr,info_ptr,n_tensors,max_norm,refuse_nonfinite)
    if devices < 1 or devices > 64:
        raise Error("parallel clip requires 1..64 devices")
    comptime if STEP_PHASE_TIMERS:
        raise Error("parallel clip cannot use process-global phase counters")
    if max_norm <= Float32(0):
        raise Error("parallel clip: max_norm must be > 0")
    refuse_nonfinite_scalar("max_norm",max_norm)
    var offsets = _offsets_from_ptr(offsets_ptr,n_tensors)
    devices = min(devices,n_tensors)
    var contexts = List[DeviceContext]()
    var caller = driver_caller_device()  # lane driver-ctx: the driving thread's record, read once
    for rank in range(devices):
        contexts.append(driver_rank_ctx[MULTI_GPU_DRIVER_CTX](plan, caller, rank))  # the plan's device of the rank (the rank itself without a bound plan); a repeated device gets its own context
    var tensors = List[OwnedClipTensor]()
    var sums = List[Float32](length=n_tensors,fill=Float32(0))
    var counts = List[Int](length=devices,fill=0)
    # (the workspace need is not monotone in the length: the largest over the tensors)
    var ws_floats = 1
    for j in range(n_tensors):  # driver-loop: over gradient tensors (sizes)
        ws_floats = max(ws_floats,identical_optimizer_workspace_floats([0,offsets[j+1]-offsets[j]]))
    var spaces = List[DeviceBuffer[DType.float32]]()
    try:
        for rank in range(devices):  # small-loop(devices: at most 64): one workspace per owner
            spaces.append(contexts[rank].enqueue_create_buffer[DType.float32](ws_floats))
        for j in range(n_tensors):  # driver-loop: over gradient tensors (one upload and one product each, queued)
            # Greedy whole-tensor placement is integer bookkeeping; ties choose
            # the lower device index. The canonical norm order remains j.
            var owner = 0
            for rank in range(1,devices):
                if counts[rank] < counts[owner]:
                    owner = rank
            var n = offsets[j+1]-offsets[j]
            tensors.append(OwnedClipTensor(contexts[owner],owner,offsets[j],n,grad_ptr,spaces[owner]))
            contexts[owner].enqueue_copy(dst_ptr=sums.unsafe_ptr().unsafe_offset(j),src_buf=tensors[j].cell)
            counts[owner] += n
        for rank in range(devices):  # small-loop(devices: at most 64): one wait per owner
            contexts[rank].synchronize()
    except error:
        _drain(contexts)
        _ = len(sums)  # (read and written by the queues until the drain, as the owners' buffers)
        _ = len(tensors)
        _ = len(spaces)
        raise error
    _ = spaces^
    var sumsq = _upload_f32(ctx,rebind[MutPointer[Float32, MutUntrackedOrigin]](sums.unsafe_ptr()),n_tensors)
    # The untracked pointer does not retain its List through the async copy.
    ctx.synchronize()
    _ = sums^
    var norms = _zeros(ctx,n_tensors)
    var total_cell = _zeros(ctx,1)
    var out2 = _zeros(ctx,2)
    var ws = _zeros(ctx,identical_optimizer_workspace_floats([0,n_tensors]))
    var coef = identical_clip_coefficient(ctx,sumsq,norms,total_cell,out2,ws,n_tensors,max_norm,refuse_nonfinite)
    var info = download_f32(ctx,out2,2)
    var result = List[Float32](length=offsets[n_tensors],fill=Float32(0))
    try:
        for j in range(n_tensors):  # driver-loop: over gradient tensors (one launch and one copy each, queued)
            ref tensor = tensors[j]
            ref owner_ctx = contexts[tensor.owner]
            var n = len(tensor.gradient)
            owner_ctx.enqueue_function[clip_scale_kernel](tensor.gradient.unsafe_ptr(),Int32(n),coef,
                grid_dim=(_grid_for(n),1,1),block_dim=(OPT_TPB,1,1))
            owner_ctx.enqueue_copy(dst_ptr=result.unsafe_ptr().unsafe_offset(tensor.first),src_buf=tensor.gradient)
        for rank in range(devices):  # small-loop(devices: at most 64): one wait per owner
            contexts[rank].synchronize()
    except error:
        _drain(contexts)
        _ = len(result)
        _ = len(tensors)
        raise error
    _ = tensors^
    _ = contexts^
    _ = sumsq^
    _ = norms^
    _ = total_cell^
    _ = out2^
    _ = ws^
    copy_f32(result.unsafe_ptr(),grad_ptr,len(result))
    _ = result^
    copy_f32(info.unsafe_ptr(),info_ptr,2)
    _ = info^
    return offsets[n_tensors]
