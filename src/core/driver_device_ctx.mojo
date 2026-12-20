# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CONTEXT A MULTI-GPU DRIVER RANK RUNS ON (lane loop-calls, 2026-12-02; keyed by the caller's device, lane
driver-ctx, 2026-12-10).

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
the FIRST rank on a physical device takes a process-lifetime context of that
device; a rank whose device an earlier rank of the same call already holds
(a repeated device in the rank list) still opens its own context, so every rank
keeps its own stream. Kernels, fold order and devices are unchanged: no bit
moves.

KEYED BY THE CALLER'S DEVICE (lane driver-ctx, 2026-12-10; lane pin-rest found it, item 2 "still wrong"). One
thread drives every rank of a driver call while it holds ONE device-work record (core/device_work_lock.mojo): the
record its device work takes, normally its plan root's. Before, rank k of EVERY driver got the one process context
of device k (`process_ctx` of core/neural_context.mojo (was `process_device_ctx`), one per device per slot name), so two drivers on two threads with overlapping
device sets (plans [0, 1] and [1, 0]: records 0 and 1, both using device 1) enqueued on, waited on and pooled
buffers on device 1's one context under two different records at once. Taking the other devices' records in the
driver is not a fix: a root-r holder waiting for device k while a root-k holder waits for r is a cycle. Now the
context a driver gets for device k is keyed by (caller device c, target device k), where c is the index of the
record a take on the calling thread selects (`driver_caller_device`, the same selection `_take` makes):
  * k == c: the slot's process context of device k, as before (core/neural_context.mojo `device_slot_ctx`). Every
    user of it is a driver whose record is k, or an ordinary entry on device k (other slot names: other contexts),
    so the record guards it.
  * k != c: a context kept for the pair (c, k) and slot name only (core/neural_context.mojo `keyed_device_ctx`,
    created once per key, kept for the process). Only threads holding record c ever get it, and they run one at a
    time.
Buffers a driver pools on such a context are pooled per that context: core/device_pool.mojo keys every idle buffer
by `ctx_cache_key` already (lane final-core), and every ctx-keyed cache (core/ctx_key.mojo) the same.

MEMORY. Contexts held per slot name: at most D (the device contexts, as before) plus D * (D - 1) keyed ones on a
host with D GPUs, i.e. at most D squared, and only pairs a driver actually used. Each is one stream and context
handle (CUDA, HIP); idle pooled buffers are kept per context, so a pool's idle memory on device k can grow by up to
the number of distinct callers that drove k. A single-GPU process opens none: every caller and every target is
device 0, the old context (the DevicePlan form: one compare when its bound plan roots at device 0, no other read).
Apple has one device: unchanged there.

COST (once per rank per driver call, never per step): `driver_caller_device` is one named-slot read (the
device-work table), one load of the guests' key word (one getspecific once the process ran a host split), one load
of the bound-plan count and, while a plan is bound in the process, one owner load and a scan of at most 64 words:
the selection a nested lock take already makes. Then one compare and one named-slot read (the name's slot); on a
keyed pair after its first use one acquire load of the slot's published pair word (devices below 16; above, the
store's lock and a scan). The keyed store lives in core/neural_context.mojo (lane driver-ctx2), shared with
`process_ctx`'s held-record compare, so a driver and a `process_ctx` caller on one record get one context.

KEPT CONTEXTS (lane driver-ctx2, item 3). A context kept past its open (a resident forest pool's owners, an
IsolationForest's tree shards) is keyed by the record its OPENER held. A later call through a thread holding
another record (a cooperative ParallelX fit bound to [1, 0] opens under record 1; a plain predict from an adapter
thread then holds record 0) would use the (1, k) contexts under record 0 beside record-1 drivers. Such a keeper
keeps a `DriverKey` (the table's address, the opener's device, whether the rank's context is its own) and asks
`driver_kept_ctx` once per rank per call: the kept context while the calling thread holds the opener's record (one
held read, no named-slot read), else the calling record's context of the same device (`driver_keyed_ctx`).
"""
from max.gpu.host import DeviceContext

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_plan import DevicePlan
from core.neural_context import device_slot_ctx, keyed_device_ctx
from core.device_work_lock import device_work_words, device_work_held_device, device_work_held_device_at

#: The one slot every multi-GPU driver's per-device contexts live in (a
#: `_NeuralContext` slot, core/neural_context.mojo).
comptime MULTI_GPU_DRIVER_CTX = (
    "MojolearnMultiGpuDriverContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnMultiGpuDriverContextFastV1")


@always_inline
def driver_caller_device() -> Int:
    """The device of the record the calling thread's device work takes now (core/device_work_lock.mojo
    `device_work_held_device`: device 0's when this thread owns it, else its bound plan's root, else the lending
    record's device in a lent split's task, else 0). 0 when the table cannot be made (then nothing is locked)."""
    return device_work_held_device()


def driver_keyed_ctx[name: StaticString](caller: Int, device: Int) raises -> DeviceContext:
    """The context of slot `name` a driver whose record is device `caller` uses on device `device`: the slot's
    process context of `device` when the two are equal (as before), else the one kept for (name, caller, device),
    created on first use (module note; core/neural_context.mojo `keyed_device_ctx`)."""
    if caller == device:
        return device_slot_ctx[name](device)
    return keyed_device_ctx[name](caller, device)


@fieldwise_init
struct DriverKey(Copyable, Movable):
    """What a keeper of driver contexts records at its open (module note, KEPT CONTEXTS): the device-work table's
    address (resolved once), the device of the record the opener held, and whether the rank's context is its own
    (a repeated device's, `driver_device_ctx`: no other user, kept whatever the record)."""

    var work: Int
    var caller: Int
    var own: Bool


def driver_key(own: Bool) -> DriverKey:
    """The `DriverKey` of a context opened now on the calling thread (once per keeper open: one named-slot read and
    the held read)."""
    var work = device_work_words()
    return DriverKey(work, device_work_held_device_at(work), own)


def driver_rank_own(devices: List[Int], rank: Int) -> Bool:
    """Whether rank `rank`'s driver context is its own (its device repeated by an earlier rank: `driver_device_ctx`
    opened a context for it alone)."""
    for j in range(rank):  # small-loop(rank: earlier ranks, at most the device list): repeated-device test
        if devices[j] == devices[rank]:
            return True
    return False


def driver_kept_ctx[name: StaticString = MULTI_GPU_DRIVER_CTX](
    key: DriverKey, kept: DeviceContext
) raises -> DeviceContext:
    """The context a keeper's rank runs on in this call: `kept` when it is the rank's own or the calling thread holds
    the record it was opened under (one held read: a few loads), else the calling record's context of `kept`'s
    device (`driver_keyed_ctx`; the kept buffers stay where they are: every keeper call ended with its contexts
    synchronized, and a device's buffers are read from any context of that device). Once per rank per call."""
    if key.own:
        return kept.copy()
    var now = device_work_held_device_at(key.work)
    if now == key.caller:
        return kept.copy()
    return driver_keyed_ctx[name](now, Int(kept.id()))


def driver_process_ctx[name: StaticString](device: Int) raises -> DeviceContext:
    """The process context of `device` for a multi-GPU driver or a per-device owner (a pool's, a session's): the
    context of slot `name` on `device` for the calling thread's record (`driver_caller_device`, then
    `driver_keyed_ctx`). Read it on the thread that drives the work, under the record the work holds."""
    return driver_keyed_ctx[name](driver_caller_device(), device)


def driver_device_ctx[name: StaticString = MULTI_GPU_DRIVER_CTX](devices: List[Int], rank: Int) raises -> DeviceContext:
    """The context rank `rank` runs on, given the physical device of every
    rank up to and including it (`devices[0..rank]`). Called once per rank
    per driver call, never per step."""
    var device = devices[rank]
    for j in range(rank):  # small-loop(rank: earlier ranks, at most the device list): repeated-device test
        if devices[j] == device:
            return DeviceContext(device_id=device)
    return driver_process_ctx[name](device)


def driver_rank_ctx[name: StaticString = MULTI_GPU_DRIVER_CTX](
    plan: DevicePlan, caller: Int, rank: Int
) raises -> DeviceContext:
    """The context rank `rank` of the OPTIMIZER's plan runs on, for a driver that already read its record's device
    (`caller`, once): the plan's device of that rank (`plan.device(rank)`: the rank itself without a bound plan, as
    these drivers always opened it), on the kept context of (caller, device); a device an earlier rank already has
    gets a context of its own (two ranks on one GPU: the verify's multi-driver check). Once per rank per call.
    (2026-12-20) The step, the clip and the accumulate passed the RANK as the device id, so the check's two ranks on
    device 0 opened device 1, which a one-GPU machine does not have."""
    var device = plan.device(rank)
    if plan.bound:
        for j in range(rank):  # small-loop(rank: earlier ranks, at most the device list): repeated-device test
            if plan.devices[j] == device:
                return DeviceContext(device_id=device)
    return driver_keyed_ctx[name](caller, device)


def driver_device_ctx[name: StaticString = MULTI_GPU_DRIVER_CTX](plan: DevicePlan, rank: Int) raises -> DeviceContext:
    """`driver_device_ctx` for rank `rank` of a plan value; `plan.device(rank)`
    is read once (it records the rank as used); earlier ranks are read from
    the plan's list without marking them again."""
    var device = plan.device(rank)
    if plan.bound:
        for j in range(rank):  # small-loop(rank: earlier ranks, at most the device list): repeated-device test
            if plan.devices[j] == device:
                return DeviceContext(device_id=device)
        # a plan bound to this thread and rooted at device 0 selects device 0's record (`_record`: device 0's when
        # this thread owns it, else this thread's bound root): the single-GPU path, one compare, nothing read
        if device == 0 and plan.root == 0:
            return device_slot_ctx[name](0)
    return driver_process_ctx[name](device)


def driver_device_ctx_on[name: StaticString = MULTI_GPU_DRIVER_CTX](device: Int, mut seen: List[Int]) raises -> DeviceContext:
    """For owner loops that read each rank's device one at a time
    (`device_plan_device(rank)`, a shard-device function): append `device`
    to the call's `seen` list (one entry per rank, in rank order) and return
    the context the newest rank runs on."""
    seen.append(device)
    return driver_device_ctx[name](seen, len(seen) - 1)
