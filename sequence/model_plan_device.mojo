# SPDX-License-Identifier: Apache-2.0
"""A Sequential fit on several GPUs (lane dist-train, 2026-12-07; autograd/model_fit_plan.mojo THE FIT PLAN): the
device dispatch's arm for a fit request naming devices. One `DeviceExec` per named device, each on that device's
process-lifetime context (sequence/x_sequence_impl.mojo `device_executors`, the executors DistributedProgram uses:
placed once a call, every rank its own queue); rank 0 runs the fit loop and its label sort, ranks 1.. are the plan's
replicas. A fit request naming no device never comes here (the dispatch's one test a request)."""
from autograd.model_descriptor import MODEL_FIT_LABELS, NativeModelRequest, model_request_execute
from autograd.model_fit_plan import FitPlan
from sequence.exec_device import DeviceExec
from sequence.x_sequence_impl import device_executors
from sequence.label_cast_device import device_unique_inverse_cast


def model_plan_device_execute(op: Int, mut request: NativeModelRequest) raises -> Int:
    """The planned fit on the request's devices (rank 0 the first named); its result word."""
    var execs = device_executors(request.plan_devices)
    var ex0 = execs.pop(0)
    var plan = FitPlan(request.plan_shards, request.plan_every, request.plan_hook)
    for k in range(len(execs)):  # driver-loop: over the replica devices (their executors' addresses, once a call)
        plan.replicas.append(Int(execs.unsafe_ptr() + k))
    request.plan = Int(UnsafePointer(to=plan))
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
