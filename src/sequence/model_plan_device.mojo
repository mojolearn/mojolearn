# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A Sequential fit on several GPUs (lane dist-train, 2026-12-07; autograd/model_fit_plan.mojo THE FIT PLAN): the
device dispatch's arm for a fit request naming devices. One `DeviceExec` per named device, each on that device's
process-lifetime context (sequence/x_sequence_impl.mojo `device_executors`, the executors DistributedProgram uses:
placed once a call, every rank its own queue); rank 0 runs the fit loop and its label sort, ranks 1.. are the plan's
replicas. A fit request naming no device never comes here (the dispatch's one test a request).

Lane driver-gaps (2026-12-08): the same arm serves a fit from a batch source (`fit(source=, devices=)`: rank 0 reads
the source, the replicas take their shard rows from it) and a training step (`train_step(devices=)`,
`train_steps(devices=)`). A step naming its model's training session keeps its plan IN the session
(sequence/model_train_session_device.mojo THE SESSION'S PLAN): the executors and the per-device state are made by the
session's first step and reused by every later one; the session's buffers live on rank 0's device. A step the store
keeps no session for (a full store) places its replicas for the call and frees them after it, as a fit does.

Rows and targets that lie on the session's device (lane w1183; core/cast_in.mojo `CastIn.there`) are copied to rank 0's
memory once each, device to device (`_on_rank0`); the replicas take theirs from rank 0 as they take a host fit's
(autograd/model.mojo `_fit_replicas_place`), so no row visits the host but in the staged copy between two AMD devices."""
from max.gpu.host import DeviceBuffer
from autograd.model_descriptor import MODEL_FIT_LABELS, NativeModelRequest, model_request_execute
from autograd.model_fit_plan import FitPlan
from core.cast_in import CastIn
from core.multi_gpu import transfer_bytes
from core.session_context import sequence_ctx
from sequence.exec_device import DeviceExec
from sequence.x_sequence_impl import device_executors
from sequence.label_cast_device import device_unique_inverse_cast
from sequence.model_train_session_device import (
    StepPlanPtr, step_plan_make, step_plan_free, model_train_session_plan_take, model_train_session_plan_release,
    model_train_session_attach,
    model_train_session_resolve, model_train_session_unpin, TRAIN_SESSION_HANDLED,
)


def _on_rank0(mut ex: DeviceExec, mut src: CastIn) raises:
    """The bytes of an array that lies in a store of this image, on the session's context (`src.there`), copied into a
    buffer of rank 0's executor, which `src` then names: `upload_cast` and the label sort read it there on their own queue.
    On the store's own device one copy that this queue makes once the store's is drained (Metal copies into the enqueuing
    context's buffer alone); to another device core/multi_gpu.mojo `transfer_bytes`, whose rule for two AMD devices it is.
    The store's slot outlives the fit. The buffer goes with the executor. One copy an array, once a fit."""
    var n = src.words()
    var raw = ex.alloc_unfilled(n)
    ex.sync()  # (the buffer stands before another queue writes it)
    var home = sequence_ctx()
    var held = DeviceBuffer[DType.float32](
        home, MutPointer[Float32, MutAnyOrigin](unsafe_from_address=src.addr), n, owning=False)
    var into = DeviceBuffer[DType.float32](ex.ctx, raw.unsafe_origin_cast[MutAnyOrigin](), n, owning=False)
    if Int(home.id()) == Int(ex.ctx.id()):
        home.synchronize()
        ex.ctx.enqueue_copy(dst_buf=into, src_buf=held)
    else:
        transfer_bytes[DType.float32](home, ex.ctx, held, into, n, True)
    _ = held^
    _ = into^
    src.addr = Int(raw)


def model_plan_device_execute(op: Int, mut request: NativeModelRequest) raises -> Int:
    """The planned fit on the request's devices (rank 0 the first named); its result word."""
    if request.step_part >= 0 and request.session_owner != 0:
        return _plan_step_session(op, request)
    var execs = device_executors(request.plan_devices)
    var ex0 = execs.pop(0)
    for k in range(min(4, len(request.sources))):  # small-loop(the fit's rows and targets, then its validation ones)
        if request.sources[k].there:
            _on_rank0(ex0, request.sources[k])
    var plan = FitPlan(request.plan_shards, request.plan_every, request.plan_hook)
    for k in range(len(execs)):  # driver-loop: over the replica devices (their executors' addresses, once a call)
        plan.replicas.append(Int(execs.unsafe_ptr().unsafe_offset(k)))
    request.plan = Int(Pointer(to=plan))
    var value = 0
    if op == MODEL_FIT_LABELS:
        var kind = request.label_kind()
        var codes = ex0.alloc(request.sources[1].rows)
        var count = device_unique_inverse_cast(ex0.ctx, request.sources[1], kind, request.classes, Int(codes), True)
        value = model_request_execute(ex0, op, request, Int(codes), count)
    else:
        value = model_request_execute(ex0, op, request)
    # the executors and the plan are read through their addresses until here (AGENTS.md part 6)
    _ = len(plan.replicas)
    _ = len(execs)
    return value


def _plan_step_session(op: Int, mut request: NativeModelRequest) raises -> Int:
    """Lane driver-gaps: train_step / train_steps on devices with the model's training session. The session's kept
    plan serves when it names the same devices and shards (nothing placed, no executor opened); otherwise a new plan
    (one executor a device) is made, attached to the session after it resolves, and the old one freed. The result
    word is the session dispatch's: 1 when the session holds the training state after the call."""
    # audit-driver (2026-12-08): the session's plan is TAKEN under the store's lock (busy until this step is done), so
    # no other call steps with it, settles, drops or replaces it meanwhile (before: its address was read, the lock
    # let go, and a second thread, a plan of other devices or a stale-session free could free or share it in use)
    var address = model_train_session_plan_take(request)
    var made = False
    if address == 0:
        address = step_plan_make(device_executors(request.plan_devices), request.plan_devices, request.plan_shards)
        made = True
    var hp = StepPlanPtr(unsafe_from_address=address)
    var ex0 = hp[].execs.unsafe_ptr()
    var held = 0
    try:
        held = model_train_session_resolve(ex0[], request)
    except error:
        _plan_done(address, made, not made)
        raise error^
    if held == TRAIN_SESSION_HANDLED:
        _plan_done(address, made, not made)
        return 0
    var attached = not made  # a taken plan is the session's already
    var plan = FitPlan(request.plan_shards, 0, 0)
    # audit-driver: the plan's replica addresses (made once with it) are lent to this step's FitPlan by a swap and
    # given back on every path (was a List built every step)
    swap(plan.replicas, hp[].replicas)
    try:
        if made and held > 0:
            attached = model_train_session_attach(request.session_owner, address)
        if attached:
            plan.held = Int(Pointer(to=hp[].set))
        request.plan = Int(Pointer(to=plan))
        _ = model_request_execute(ex0[], op, request)
    except error:
        swap(plan.replicas, hp[].replicas)
        model_train_session_unpin(held)
        _plan_done(address, made, attached)
        raise error^
    swap(plan.replicas, hp[].replicas)
    model_train_session_unpin(held)
    _plan_done(address, made, attached)
    return 1 if held > 0 else 0


def _plan_done(address: Int, made: Bool, attached: Bool) raises:
    """audit-driver: the step is done with its plan. The session's (attached or taken) is released, kept placed for
    the next step; a plan no session kept (a full store, another call's plan in the session) was the call's own and is
    freed (its state freed by the step's end)."""
    if attached:
        model_train_session_plan_release(address)
    elif made:
        step_plan_free(address)
