# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CONTEXT A MULTI-GPU DRIVER RANK RUNS ON (lane loop-calls, 2026-12-02).

Every multi-GPU owner loop (resample, cholesky, neighbors, cluster, svm,
dbscan, gbdt pointwise, gram, qr, tsqr, solver, glm, mixture, isolation
forest, hierarchy, forest inference pool, training accumulate / clip /
optimizer) used to open `DeviceContext(device_id=d)` for every rank at every
call, and some of those calls sit inside per-panel, per-iteration or
per-tree loops. On Metal each open is a new command queue, ctx-keyed caches
(core/ctx_key.mojo) keep it alive, and a long process runs out of queues
(lane metal-long-process, 2026-12-02: byte-LM trainer opens); on CUDA and HIP
it is a stream plus a context handle per rank per call.

The rule (the one `sequence/x_sequence_impl.mojo` `device_executors` uses):
the FIRST rank on a physical device takes that device's process-lifetime
context (`process_device_ctx`, one per device per process, shared by every
multi-GPU driver through one slot); a rank whose device an earlier rank of
the same call already holds (the logical-shard test option,
core/device_plan.mojo `DEVICE_PLAN_LOGICAL_VARIABLE`) still opens its own
context, so every rank keeps its own stream. Kernels, fold order and
devices are unchanged: no bit moves.
"""
from max.gpu.host import DeviceContext

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_plan import DevicePlan
from core.process_device_ctx import process_device_ctx

#: The one slot every multi-GPU driver's per-device contexts live in (a
#: `_NeuralContext` slot, core/neural_context.mojo).
comptime MULTI_GPU_DRIVER_CTX = (
    "MojolearnMultiGpuDriverContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnMultiGpuDriverContextFastV1")


def driver_device_ctx[name: StaticString = MULTI_GPU_DRIVER_CTX](devices: List[Int], rank: Int) raises -> DeviceContext:
    """The context rank `rank` runs on, given the physical device of every
    rank up to and including it (`devices[0..rank]`). Called once per rank
    per driver call, never per step."""
    var device = devices[rank]
    for j in range(rank):  # small-loop(rank: earlier ranks, at most the device list): repeated-device test
        if devices[j] == device:
            return DeviceContext(device_id=device)
    return process_device_ctx[name](device)


def driver_device_ctx[name: StaticString = MULTI_GPU_DRIVER_CTX](plan: DevicePlan, rank: Int) raises -> DeviceContext:
    """`driver_device_ctx` for rank `rank` of a plan value; `plan.device(rank)`
    is read once (it records the rank as used); earlier ranks are read from
    the plan's list without marking them again."""
    var device = plan.device(rank)
    if plan.bound:
        for j in range(rank):  # small-loop(rank: earlier ranks, at most the device list): repeated-device test
            if plan.devices[j] == device:
                return DeviceContext(device_id=device)
    return process_device_ctx[name](device)


def driver_device_ctx_on[name: StaticString = MULTI_GPU_DRIVER_CTX](device: Int, mut seen: List[Int]) raises -> DeviceContext:
    """For owner loops that read each rank's device one at a time
    (`device_plan_device(rank)`, a shard-device function): append `device`
    to the call's `seen` list (one entry per rank, in rank order) and return
    the context the newest rank runs on."""
    seen.append(device)
    return driver_device_ctx[name](seen, len(seen) - 1)
