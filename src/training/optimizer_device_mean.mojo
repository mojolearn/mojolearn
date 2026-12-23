# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SEVERAL GRADIENTS THAT ARE THE CALLER'S DEVICE TENSORS, COMBINED ON THE DEVICE (lane w703c): step_accumulated's
microbatches (MEAN_TREE) and step_all_reduce's replicas (MEAN_FOLD; MEAN_SCALE for a worker joined to a Coordinator),
for every optimizer, over arrays and over a model (training/optim_member.mojo). The combined gradient is one vector in
the registry's order; the optimizer's ordinary step then reads its slices as device gradients, so nothing else of a step
knows how the gradient was made.

ONE BODY PER OPERATION. The tree is `samba_accumulate_resident` (clause 9.2's tree, the host microbatches' kernels), the
mean over replicas `all_reduce_launch` (the kernel every rank of the host form launches): the same words in the same
order, so the same bits as the host forms, whatever the optimizer device count. The tensors are on this library's device
0 and are combined there; the plan's other devices take host gradients only.

WHAT IT KEEPS. Two buffers per optimizer that is given such gradients: `stage` (rows x n floats) and `mean` (n floats;
rows x n for SCALE), made at the first call, made again only when a call needs more, freed with the optimizer. An
optimizer never given them holds two empty lists. PER CALL: one device copy a tensor a row, the combining launches, one
wait (the step that reads the mean runs on another table's queue). Nothing crosses the host, but the SCALE form's
quotients, which the Coordinator's connection sends, and MEAN_HOST (join's one digest of the parameters)."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from sequence.exec_device import sequence_ctx
from training.optimizer_all_reduce import ALL_REDUCE_FOLD, ALL_REDUCE_SCALE, all_reduce_launch, all_reduce_validate
from training.samba_ops import samba_accumulate_resident, samba_validate_accumulation

#: the forms: the mean over replicas (`world` replicas in all), each replica's quotient into host memory, the
#: clause 9.2 tree (`world` is its `tokens` word), the rows as they are into host memory
comptime MEAN_FOLD = ALL_REDUCE_FOLD
comptime MEAN_SCALE = ALL_REDUCE_SCALE
comptime MEAN_TREE = 2
comptime MEAN_HOST = 3
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


struct DeviceMean(Defaultable, Movable):
    """One optimizer's two buffers (module note)."""
    var stage: List[DeviceBuffer[DType.float32]]
    var mean: List[DeviceBuffer[DType.float32]]

    def __init__(out self):
        self.stage = List[DeviceBuffer[DType.float32]]()
        self.mean = List[DeviceBuffer[DType.float32]]()


def _hold(ctx: DeviceContext, mut kept: List[DeviceBuffer[DType.float32]], n: Int) raises:
    """`kept` holds one buffer of at least `n` floats (made here when it does not: no launch reads the old one, every
    call ends with a wait)."""
    if len(kept) == 0:
        kept.append(ctx.enqueue_create_buffer[DType.float32](n))
    elif len(kept[0]) < n:
        kept[0] = ctx.enqueue_create_buffer[DType.float32](n)


def _combine(mut s: DeviceMean, form: Int, parts: List[Int], offsets: List[Int], rows: Int, world: Int,
             host: Int) raises -> Int:
    var tensors = len(offsets) - 1
    var n = offsets[tensors]
    var ctx = sequence_ctx()
    if n < 1:
        return 0
    _hold(ctx, s.stage, rows * n)
    for r in range(rows):  # driver-loop: over the microbatches or replicas in ascending order
        for j in range(tensors):  # driver-loop: over the parameter tensors (one device copy each)
            var count = offsets[j + 1] - offsets[j]
            if count < 1:
                continue
            var theirs = DeviceBuffer[DType.float32](
                ctx, MutPointer[Float32, MutAnyOrigin](unsafe_from_address=parts[r * tensors + j]), count, owning=False)
            ctx.enqueue_copy(dst_buf=s.stage[0].create_sub_buffer[DType.float32](r * n + offsets[j], count),
                             src_buf=theirs)
            _ = theirs^  # a view: the memory is the caller's, alive until the optimizer's call returns
    if form == MEAN_HOST:
        ctx.enqueue_copy(dst_ptr=_F32P(unsafe_from_address=host),
                         src_buf=s.stage[0].create_sub_buffer[DType.float32](0, rows * n))
        ctx.synchronize()
        return 0
    _hold(ctx, s.mean, rows * n if form == MEAN_SCALE else n)
    if form == MEAN_TREE:
        _ = samba_accumulate_resident(ctx, s.mean[0], s.stage[0].create_sub_buffer[DType.float32](0, rows * n), n, rows,
                                      world)  # (it ends with its own wait)
        return Int(s.mean[0].unsafe_ptr())
    all_reduce_launch(ctx, s.mean[0], s.stage[0], rows, n, Float32(world), form)
    if form == MEAN_SCALE:
        ctx.enqueue_copy(dst_ptr=_F32P(unsafe_from_address=host),
                         src_buf=s.mean[0].create_sub_buffer[DType.float32](0, rows * n))
        ctx.synchronize()
        return 0
    ctx.synchronize()
    return Int(s.mean[0].unsafe_ptr())


def device_mean(mut s: DeviceMean, form: Int, parts: List[Int], offsets: List[Int], rows: Int, world: Int,
                host: Int = 0) raises -> Int:
    """`rows` gradients of the registry whose flat offsets are `offsets`, combined by `form` (MEAN_*, whose word `world`
    is). `parts`: rows x J device addresses, row-major. Answers the device address of the combined gradient (n floats in
    registry order, kept in `s` until the next call), or 0 when the form's rows went to host memory at `host` (rows x n
    floats). The refusals are the host forms'."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn optimizer: the CPU library combines host gradients only")
    else:
        if form == MEAN_TREE:
            samba_validate_accumulation(offsets[len(offsets) - 1], rows, world)
        elif form != MEAN_HOST:
            all_reduce_validate(offsets[len(offsets) - 1], rows, world, form)
        if len(parts) != rows * (len(offsets) - 1):
            raise Error("mojolearn optimizer: " + String(len(parts)) + " gradient addresses for " + String(rows)
                        + " rows of " + String(len(offsets) - 1) + " tensors")
        # the device lock around the launches, as every table entry holds it (core/device_work_lock.mojo)
        var hold = DeviceWorkHold(device_work_entry_root0())
        var answer = _combine(s, form, parts, offsets, rows, world, host)
        hold.give()
        return answer
