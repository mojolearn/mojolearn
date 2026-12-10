# SPDX-License-Identifier: Apache-2.0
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
(the logical-shard test option, core/device_plan.mojo
`DEVICE_PLAN_LOGICAL_VARIABLE`) still opens its own context, so every rank
keeps its own stream. Kernels, fold order and devices are unchanged: no bit
moves.

KEYED BY THE CALLER'S DEVICE (lane driver-ctx, 2026-12-10; lane pin-rest found it, item 2 "still wrong"). One
thread drives every rank of a driver call while it holds ONE device-work record (core/device_work_lock.mojo): the
record its device work takes, normally its plan root's. Before, rank k of EVERY driver got the one process context
of device k (`process_device_ctx`, one per device per slot name), so two drivers on two threads with overlapping
device sets (plans [0, 1] and [1, 0]: records 0 and 1, both using device 1) enqueued on, waited on and pooled
buffers on device 1's one context under two different records at once. Taking the other devices' records in the
driver is not a fix: a root-r holder waiting for device k while a root-k holder waits for r is a cycle. Now the
context a driver gets for device k is keyed by (caller device c, target device k), where c is the index of the
record a take on the calling thread selects (`driver_caller_device`, the same selection `_take` makes):
  * k == c: the slot's process context of device k, as before (`process_device_ctx`). Every user of it is a driver
    whose record is k, or an ordinary entry on device k (other slot names: other contexts), so the record guards it.
  * k != c: a context kept for the pair (c, k) and slot name only (`_DriverContexts`, created once per key under one
    lock word, kept for the process). Only threads holding record c ever get it, and they run one at a time.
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
the selection a nested lock take already makes. Then one compare; on a keyed pair one named-slot read for the
name's identity, one lock word and a scan of the keyed entries (at most D squared per name).
"""
from max.gpu.host import DeviceContext

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_plan import DevicePlan
from core.process_device_ctx import process_device_ctx
from core.neural_context import _NeuralContext, _NEURAL_CONTEXT_LAYOUT
from core.shared_slot import SharedSlot, shared_slot_unlock, shared_slot_wait_lock
# the record selection of a plain take (lane driver-ctx: FOR core owner, a public `device_work_held_device()` in
# core/device_work_lock.mojo would replace these four names; the selection must stay the one `_take` makes)
from core.device_work_lock import device_work_words, _record, _guest_mark, _me, _INDEX, _Words

#: The one slot every multi-GPU driver's per-device contexts live in (a
#: `_NeuralContext` slot, core/neural_context.mojo).
comptime MULTI_GPU_DRIVER_CTX = (
    "MojolearnMultiGpuDriverContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnMultiGpuDriverContextFastV1")

#: words per keyed entry in `_DriverContexts.keys`: the name's identity, the caller device, the target device
comptime _KEY_WORDS = 3


struct _DriverContexts(Defaultable, Movable):
    """The keyed driver contexts of the process (module note, KEYED BY THE CALLER'S DEVICE): entry i is
    `contexts[i]`, keyed by `keys[3 i .. 3 i + 2]` = (identity of the slot name: the address of that name's
    `_NeuralContext` slot, process-unique; caller device; target device). Read and grown under `lock[0]` only (no
    lock-free reader, so a growing list may move its contexts); never shrunk: a context lives for the process."""

    var keys: List[Int]
    var contexts: List[DeviceContext]
    var lock: List[Int64]

    def __init__(out self):
        # side-effect free (core/shared_slot.mojo, first creation): no context here
        self.keys = List[Int]()
        self.contexts = List[DeviceContext]()
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime _DRIVER_KEYED = SharedSlot[_DriverContexts, "MojolearnMultiGpuDriverKeyedContextsV1", 1]


def driver_caller_device() -> Int:
    """The device of the record the calling thread's device work takes now (core/device_work_lock.mojo `_record`
    with no ROOT-0 address: device 0's when this thread owns it, else its bound plan's root, else the lending
    record's device in a lent split's task, else 0). 0 when the table cannot be made (then nothing is locked)."""
    var at = device_work_words()
    if at == 0:
        return 0
    var words = _Words(unsafe_from_address=at)
    return Int(_record(words, _me(), _guest_mark(words), False)[_INDEX])


def driver_keyed_ctx[name: StaticString](caller: Int, device: Int) raises -> DeviceContext:
    """The context of slot `name` a driver whose record is device `caller` uses on device `device`: the slot's
    process context of `device` when the two are equal (as before), else the one kept for (name, caller, device),
    created on first use (module note)."""
    if caller == device:
        return process_device_ctx[name](device)
    var ident = Int(SharedSlot[_NeuralContext, name, _NEURAL_CONTEXT_LAYOUT].get_or_create_ptr())
    var slot = _DRIVER_KEYED.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
    # held across a context's creation (a driver's start-up), so a waiter yields
    shared_slot_wait_lock(lock)
    try:
        for i in range(len(slot[].contexts)):  # small-loop(keyed contexts: at most devices squared per slot name)
            var k = i * _KEY_WORDS
            if slot[].keys[k] == ident and slot[].keys[k + 1] == caller and slot[].keys[k + 2] == device:
                var found = slot[].contexts[i].copy()
                shared_slot_unlock(lock)
                return found^
        var ctx = DeviceContext(device_id=device)
        slot[].contexts.append(ctx.copy())
        slot[].keys.append(ident)
        slot[].keys.append(caller)
        slot[].keys.append(device)
        shared_slot_unlock(lock)
        return ctx^
    except error:
        shared_slot_unlock(lock)
        raise error^


def driver_process_ctx[name: StaticString](device: Int) raises -> DeviceContext:
    """`process_device_ctx` for a multi-GPU driver or a per-device owner (a pool's, a session's): the context of
    slot `name` on `device` for the calling thread's record (`driver_caller_device`, then `driver_keyed_ctx`). Read
    it on the thread that drives the work, under the record the work holds."""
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
            return process_device_ctx[name](0)
    return driver_process_ctx[name](device)


def driver_device_ctx_on[name: StaticString = MULTI_GPU_DRIVER_CTX](device: Int, mut seen: List[Int]) raises -> DeviceContext:
    """For owner loops that read each rank's device one at a time
    (`device_plan_device(rank)`, a shard-device function): append `device`
    to the call's `seen` list (one entry per rank, in rank order) and return
    the context the newest rank runs on."""
    seen.append(device)
    return driver_device_ctx[name](seen, len(seen) - 1)
