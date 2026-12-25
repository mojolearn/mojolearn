# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE PROCESS-LIFETIME DeviceContext PER NEURAL BINDING (lane/neural,
2026-09-28; CURRENT DIRECTIVES "one process-lifetime DeviceContext").

The training, transformer, mamba, embedding and byte LM bindings built a new
`DeviceContext()` in every entry (and in every decode or training session).
Two failures traced to that:

  * do-amd (MI325X), request 1790542263165-neural: `samba/negative ragged`
    (the ragged stage opens and closes transformer and Mamba sessions over
    and over) never returned. The main thread sat in `sched_yield` inside
    libamdhip64 under `DeviceBuffer::~DeviceBuffer` in
    `fused_attention.device_absmax`, after every stream in it had already
    synchronized, with no wave resident on the GPU. DEVIATION 2513 saw the
    same class on an RTX 4090: a context created after another was destroyed
    in the same process never returned from its first use.
  * M2 Pro and M3 Ultra: every `training-primitives batchgrad` cell (one
    `linear_backward` call PER ROW, each on a new context, so a new Metal
    queue and a fresh pipeline compile per call) REFUSED with
    `XPC_ERROR_CONNECTION_INTERRUPTED` from the Metal compiler service.
    Metal's command queues are also a per-process budget (memory: METAL
    QUEUE LIMIT IS PER-PROCESS).

Every entry and session now takes the binding's one context, created on first
use and kept for the process. Same kernels, same launches, same order on one
stream, every entry still synchronizes before it returns, so no bit moves.

Storage: `std.ffi._Global` (x_cnn/device.mojo's pattern). The caller passes
the slot NAME, one per binding and numeric tier. A `_Global` is one slot per
process per NAME (core/shared_slot.mojo): every module of any .so that spells
the same name shares the one context, and two names are two contexts (and two
streams) on the same GPU, so a buffer made under one name is read under the
same name (core/msel_device_x.mojo `msel_device_x_context` is the model).

THE ONE ACCESSOR FOR EVERY BINDING (lane/devctx-lifetime, 2026-09-28).
`process_ctx[name]()` is the process-lifetime context of every binding entry,
not only the neural ones; `neural_ctx` is the same slot under its first name.
The merged-m2-fix lane found the same Metal queue exhaustion in the GP, SVM,
KernelRidge, GMM and Cholesky bindings, and this lane moved every remaining
per-call `DeviceContext()` in a binding entry onto this accessor (the proof is
tools/devctx_lifetime_proof.sh). Rules for a caller:

  * One slot name per binding .so and numeric tier, spelled
    `"Mojolearn<Binding>ContextIdenticalV3" if <mode> == IDENTICAL else
    "Mojolearn<Binding>ContextFastV3"` (V3: `_NeuralContext` layout 3; every
    name moves together when the layout version moves). A library module reached by one GPU binding
    takes THAT binding's name, so the binding holds one context in all.
  * Call it only on a device path. A CPU-only install never reaches it: the
    host bindings do not call it, and nothing here runs at import, so no
    context is created where the path is host-only.
  * Every entry still synchronizes before it returns. The context is no
    longer destroyed at the end of the call, so nothing may lean on that.
  * Multi-GPU drivers (`DeviceContext(device_id=rank)`) are not on this slot.

THE DEVICE PLAN'S ROOT (lane/native-parallel-driver-20261024,
plan NATIVE_PARALLEL_DRIVER_20261024 (git history)). A native multi-GPU driver
binds the selected devices to the calling thread (core/device_plan.mojo);
its first device is the root, which the old cooperative worker reached as
its device 0 through the visibility mask. While a plan whose root is not
device 0 is bound, `process_ctx` returns the binding's process-lifetime
context on that device instead (kept in the same slot, one per device,
created on first use), so the root follows the selection and no context is
created and destroyed per call. Without a plan nothing changes. The root
device enters no value: the same kernels run in the same order on it.

KEYED BY THE HELD RECORD (lane driver-ctx2, 2026-12-10; lane driver-ctx's "FOR core owner"). The device-work lock
(core/device_work_lock.mojo) guards a device's contexts by ONE record per device, and the record a thread's work
holds is not always its plan root's: a thread that owns device 0's record keeps it under any plan it binds (ROOT-0
NESTING), so the retired layer-placed causal LM class's Mamba layers, retargeted to their owner k by a held plan
(transformer/causal_lm_core.mojo, causal_host_decode_run.mojo `device_plan_retarget`), ran on device k's root
context under record 0 while a thread whose record is k (a ParallelX unit on device k) used the same context under
record k. Now a plan root above 0 is compared with the held record's device (`device_work_held_device_at`, the
table's address cached in the slot): equal, the slot's context of that device as before; different, the context
kept for (slot name, held device, root) (`keyed_device_ctx`), which only holders of that one record ever get. A
root of 0 (every single-GPU process, Apple included) reads nothing new. The keyed store is the one
core/driver_device_ctx.mojo's drivers use (moved here from there, so both get the same context for one key).
Bits: none move (which stream runs the same kernels in the same order).

A FAMILY RUN ON THE SESSION'S QUEUE (lane w890, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2). A function
given a Session's tensor where it lies runs on the session's context (core/session_context.mojo `sequence_ctx`), every
launch, buffer and copy of it. A family whose work asks for its context in many places (`process_ctx[<its slot>]()`) is
not handed a context at each of them: the entry lends the slot for the call (`ctx_lend`, `ctx_lend_back`), and
`process_ctx` on the lending thread answers the session's context meanwhile. No other call pays for it: the lend is a
third value of the published word every read already compares with 1, so only a read of a lent slot goes on. The entry
holds device 0's work lock for the call, so one thread lends at a time; a second thread reading the slot meanwhile (it
holds no lock, or another device's) gets the slot's own context as always. The family's queue is drained when the
slot is lent, so a buffer a pool kept from an earlier call is idle.
"""
from core.host_column import HOST_COLUMN
from std.atomic import Atomic, Ordering
from std.memory import alloc
from max.gpu.host import DeviceContext

from core.device_plan import DevicePlan, _thread_id, device_plan_current
from core.device_work_lock import device_work_words, device_work_held_device_at
from core.session_context import sequence_ctx  # lane w891: the root context of a family on the session's queue
from core.session_queue import on_session_queue
from core.shared_slot import shared_slot_lock, shared_slot_unlock, shared_slot_wait_lock, SharedSlot

#: Layout version of `_NeuralContext` (core/shared_slot.mojo rule): bump on
#: any field change. V2 added the layout word and the root branch's use of
#: the lock word. V3 (lane s2, 2026-11-09): `device_lock` holds two words,
#: the lock and the root context's published flag (lock-free reads after the
#: first creation); every slot name moved to V3 with it. Still 3
#: (leftovers3, 2026-12-07): the per-device published words (_DEVICE_AT) are an
#: EXTENSION a layout-3 reader never sees: no field changed, words 0 and 1 mean
#: what they meant, and a reader takes the lock-free arm only on a slot whose
#: creator made the words and reserved the list (`_fast_words`), so a process
#: mixing a module built before this note with one built after shares the slot
#: safely (the older creator: every reader takes the locked scan, as before).
#: Still 3 (driver-ctx2, 2026-12-10): the keyed-pair words and the table word
#: (_PAIR_AT, _WORK_AT) extend the same list the same way (`_pair_words`); a
#: creator without them makes every keyed read take the store's locked scan.
comptime _NEURAL_CONTEXT_LAYOUT = 3

#: `device_lock` word 1: 0 until the root context is stored, then 1 for the
#: process (the context is never replaced, so a reader that sees 1 with an
#: acquire load reads it without the lock).
comptime _ROOT_PUBLISHED = 1

#: `device_lock` words _DEVICE_AT + r (r < _FAST_DEVICES): 0 until device r's
#: context is stored in `device_contexts`, then 1 + its index. The list is
#: reserved for _CONTEXT_CAPACITY contexts at construction and never grows
#: past it, so a stored context never moves and an acquire load of a nonzero
#: word makes the read safe without the lock (leftovers2: a plan root's
#: context was looked up under the lock on every call, i.e. per placed
#: the retired layer-placed causal LM class Mamba layer per token; Python's class ran that layer in
#: its owner's worker, where it was the root context, read with no lock).
comptime _DEVICE_AT = 2
comptime _FAST_DEVICES = 64
comptime _CONTEXT_CAPACITY = 64

#: `device_lock` words _PAIR_AT + c * _PAIR_DEVICES + k (c, k < _PAIR_DEVICES), an EXTENSION as the _DEVICE_AT words
#: are (lane driver-ctx2: a layout-3 reader never reads them; a creator built before them made none, `_pair_words`):
#: 0 until the keyed context of (held device c, device k) of this slot name is stored, then that context's address
#: (allocated once in the keyed store, never moved or freed), so a keyed read after the first is one acquire load
#: and no lock (it sits per placed Mamba layer per token, as the _DEVICE_AT words do)
comptime _PAIR_AT = _DEVICE_AT + _FAST_DEVICES
comptime _PAIR_DEVICES = 16
#: `device_lock` word _WORK_AT (same extension): 0, then the device-work table's address (core/device_work_lock.mojo
#: `device_work_words`, process-lifetime), cached at the first held read so a root above 0 does no named-slot read
comptime _WORK_AT = _PAIR_AT + _PAIR_DEVICES * _PAIR_DEVICES
#: `device_lock` word _LENT_AT (same extension; lane w890): the thread that lent the slot (`ctx_lend`), read only while
#: word _ROOT_PUBLISHED holds _ROOT_LENT
comptime _LENT_AT = _WORK_AT + 1
comptime _LOCK_WORDS = _LENT_AT + 1
#: the published word of a lent slot (module note, A FAMILY RUN ON THE SESSION'S QUEUE)
comptime _ROOT_LENT = 2
#: words per keyed entry in `_KeyedContexts.keys`: the slot name's identity, the held device, the device, the address
comptime _KEY_WORDS = 4


@always_inline
def _fast_words(slot_lock_len: Int, contexts_capacity: Int) -> Bool:
    """The slot's creator made the per-device published words and reserved the
    context list (a creator built before them made two words and no
    reservation: then no word is read past word 1 and nothing is published)."""
    return slot_lock_len >= _DEVICE_AT + _FAST_DEVICES and contexts_capacity >= _CONTEXT_CAPACITY


@always_inline
def _pair_words(slot_lock_len: Int) -> Bool:
    """The slot's creator made the keyed-pair words and the table word (lane driver-ctx2)."""
    return slot_lock_len > _WORK_AT


struct _NeuralContext(Defaultable, Movable):
    var ctx: Optional[DeviceContext]
    var device_ids: List[Int]
    var device_contexts: List[DeviceContext]
    # word 0 guards the root context's creation and the per-device lists: two
    # threads entering GPU-released entries of any module naming the slot, or
    # running drivers with different roots, may open a context at the same
    # time; word 1 is the root context's published flag (_ROOT_PUBLISHED);
    # words _DEVICE_AT.. are the per-device published words when the creator
    # made them (_fast_words)
    var device_lock: List[Int64]

    def __init__(out self):
        # side-effect free: the runtime may run it twice and destroy the
        # loser (core/shared_slot.mojo, first creation); no context here
        self.ctx = Optional[DeviceContext]()
        self.device_ids = List[Int]()
        # reserved once: a stored context never moves (_DEVICE_AT note)
        self.device_contexts = List[DeviceContext](capacity=_CONTEXT_CAPACITY)
        self.device_lock = List[Int64](length=_LOCK_WORDS, fill=Int64(0))


struct _KeyedContexts(Defaultable, Movable):
    """The keyed contexts of the process (module note, KEYED BY THE HELD RECORD; core/driver_device_ctx.mojo): entry i
    is `keys[4 i .. 4 i + 3]` = (identity of the slot name: the address of its `_NeuralContext` slot, process-unique;
    held device; device; the address of the entry's DeviceContext, allocated once and never moved or freed). Read and
    grown under `lock[0]`; a slot's published pair word is the lock-free read."""

    var keys: List[Int]
    var lock: List[Int64]

    def __init__(out self):
        # side-effect free (core/shared_slot.mojo, first creation): no context here
        self.keys = List[Int]()
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime _KEYED = SharedSlot[_KeyedContexts, "MojolearnKeyedDeviceContextsV1", 1]


def neural_device_plan() raises -> DevicePlan:
    """The calling thread's device plan, read once at an entry, for its root
    only (`DevicePlan.root`, the plan's first device or -1); no family's count
    setting is consulted, so the name is empty."""
    return device_plan_current("", "")


def process_ctx[name: StaticString]() raises -> DeviceContext:
    """The binding's shared context (slot `name`), created on first use and
    kept for the process; on the calling thread's device-plan root when a
    plan whose root is not device 0 is bound. Reads the plan once."""
    return process_ctx[name](neural_device_plan())


comptime _SlotPtr = UnsafePointer[_NeuralContext, MutUntrackedOrigin]


def process_ctx[name: StaticString](dplan: DevicePlan) raises -> DeviceContext:
    """`process_ctx` on the root of a plan the entry already read. A root above 0 that is not the device of the
    record the calling thread holds takes the keyed context of (held device, root) (module note, KEYED BY THE HELD
    RECORD); a root of 0 reads nothing more than before."""
    comptime SLOT = SharedSlot[_NeuralContext, name, _NEURAL_CONTEXT_LAYOUT]
    var slot = SLOT.get_or_create_ptr()
    var root = dplan.root
    if root > 0:
        var held = _held_device(slot)
        if held != root:
            return _keyed_ctx(slot, held, root)
    return _slot_ctx[on_session_queue(name)](slot, root)


def device_slot_ctx[name: StaticString](device: Int) raises -> DeviceContext:
    """The context slot `name` keeps for `device` (its root context for device 0), with no record compare: for a
    caller that already knows the held record's device is `device` (core/driver_device_ctx.mojo `driver_keyed_ctx`).
    Called once per rank per driver call, never per step."""
    comptime SLOT = SharedSlot[_NeuralContext, name, _NEURAL_CONTEXT_LAYOUT]
    return _slot_ctx[on_session_queue(name)](SLOT.get_or_create_ptr(), device)


def keyed_device_ctx[name: StaticString](held: Int, device: Int) raises -> DeviceContext:
    """The context of slot `name` on `device` kept for holders of device `held`'s record only (module note), created
    on first use and kept for the process. `held` != `device` (equal: `device_slot_ctx`)."""
    comptime SLOT = SharedSlot[_NeuralContext, name, _NEURAL_CONTEXT_LAYOUT]
    return _keyed_ctx(SLOT.get_or_create_ptr(), held, device)


@always_inline
def _held_device(slot: _SlotPtr) -> Int:
    """`device_work_held_device` with the table's address from the slot's cached word (one acquire load after the
    first call; a slot made by an older module has no word: one named-slot read per call there)."""
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].device_lock.unsafe_ptr())
    var cached = _pair_words(len(slot[].device_lock))
    var at = 0
    if cached:
        at = Int(Atomic.load[ordering=Ordering.ACQUIRE](lock + _WORK_AT))
    if at == 0:
        at = device_work_words()
        if cached and at != 0:
            # the table is process-lifetime: every writer stores the same word
            Atomic.store[ordering=Ordering.RELEASE](lock + _WORK_AT, Int64(at))
    return device_work_held_device_at(at)


def _keyed_ctx(slot: _SlotPtr, held: Int, device: Int) raises -> DeviceContext:
    """The (slot, held, device) context of the keyed store: the slot's published pair word when both devices are
    below _PAIR_DEVICES (one acquire load, no lock), else (and at the first use) the store's scan under its lock."""
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].device_lock.unsafe_ptr())
    var paired = (held >= 0 and held < _PAIR_DEVICES and device >= 0 and device < _PAIR_DEVICES
                  and _pair_words(len(slot[].device_lock)))
    var index = _PAIR_AT + held * _PAIR_DEVICES + device
    if paired:
        var published = Int(Atomic.load[ordering=Ordering.ACQUIRE](lock + index))
        if published != 0:
            return MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=published)[].copy()
    var ident = Int(slot)
    var keyed = _KEYED.get_or_create_ptr()
    var klock = rebind[MutPointer[Int64, MutUntrackedOrigin]](keyed[].lock.unsafe_ptr())
    # held across a context's creation (a driver's start-up), so a waiter yields
    shared_slot_wait_lock(klock)
    try:
        var at = 0
        for k in range(0, len(keyed[].keys), _KEY_WORDS):  # small-loop(keyed contexts: devices squared per name)
            if keyed[].keys[k] == ident and keyed[].keys[k + 1] == held and keyed[].keys[k + 2] == device:
                at = keyed[].keys[k + 3]
                break
        if at == 0:
            var made = DeviceContext(device_id=device)
            var kept = alloc[DeviceContext](1)
            kept.unsafe_write(made^)
            at = Int(kept)
            keyed[].keys.append(ident)
            keyed[].keys.append(held)
            keyed[].keys.append(device)
            keyed[].keys.append(at)
        if paired:
            # the context is written before this release; it is never moved, replaced or freed
            Atomic.store[ordering=Ordering.RELEASE](lock + index, Int64(at))
        var found = MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=at)[].copy()
        shared_slot_unlock(klock)
        return found^
    except error:
        shared_slot_unlock(klock)
        raise error^


def _slot_ctx[SESSION_QUEUE: Bool](slot: _SlotPtr, root: Int) raises -> DeviceContext:
    """The slot's own context of device `root` (its root context for a root of 0 or none): the old `process_ctx`
    body, unchanged but for the first creation of a root context whose slot is on the session's queue (SESSION_QUEUE,
    core/session_queue.mojo), which is the session's context (lane w891)."""
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].device_lock.unsafe_ptr())
    if root > 0:
        # a published device context: one acquire load, no lock (_DEVICE_AT note); two length compares say
        # the creator made the words (_fast_words: a slot made by an older module has none)
        var fast = root < _FAST_DEVICES and _fast_words(len(slot[].device_lock), slot[].device_contexts.capacity())
        if fast:
            var at = Atomic.load[ordering=Ordering.ACQUIRE](lock + _DEVICE_AT + root)
            if at > 0:
                return (slot[].device_contexts.unsafe_ptr() + Int(at - 1))[].copy()
        # lane concurrency: held across a context's creation (the driver's start-up), so a waiter yields
        shared_slot_wait_lock(lock)
        try:
            for i in range(len(slot[].device_ids)):  # driver-loop: over the devices this binding has opened
                if slot[].device_ids[i] == root:
                    var found = slot[].device_contexts[i].copy()
                    shared_slot_unlock(lock)
                    return found^
            var ctx = DeviceContext(device_id=root)
            if len(slot[].device_contexts) < _CONTEXT_CAPACITY:
                # kept within the reserved storage only, so no published context ever moves; past 64 opened
                # devices a context is opened per call (never reached on a real host)
                slot[].device_contexts.append(ctx.copy())
                slot[].device_ids.append(root)
                if fast:
                    Atomic.store[ordering=Ordering.RELEASE](lock + _DEVICE_AT + root,
                                                            Int64(len(slot[].device_contexts)))
            shared_slot_unlock(lock)
            return ctx^
        except error:
            shared_slot_unlock(lock)
            raise error^
    # the root context. After its first creation every call reads it with no
    # lock: the published flag is stored (release) only after the Optional is
    # written, and the context is never replaced, so an acquire load of 1
    # makes the read safe (lane s2: the lock was taken on every call before).
    var published = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].device_lock.unsafe_ptr() + _ROOT_PUBLISHED)
    var word = Atomic.load[ordering=Ordering.ACQUIRE](published)
    if word == 1:
        return slot[].ctx.value().copy()
    comptime if not HOST_COLUMN:
        # lane w890: a lent slot answers the session's context to the thread that lent it (`ctx_lend`)
        if word == _ROOT_LENT and Atomic.load[ordering=Ordering.ACQUIRE](lock + _LENT_AT) == _thread_id():
            return sequence_ctx()
    # first use: one creation under concurrent first use (two threads in
    # GPU-released entries of any module naming this slot would otherwise
    # both create one and drop one while its kernels may still run). The
    # test is under the lock too: an Optional is not read while it is written.
    # lane concurrency: held across the context's creation, so a waiter yields instead of spinning
    shared_slot_wait_lock(lock)
    try:
        if not slot[].ctx:
            # lane mamba-one-body (2026-12-03): the host column's passes are the
            # device source on a CPU context (core/host_column.mojo). Its
            # callers name their own slots (a ...Host... name), so a process
            # that loads a GPU binding and a host binding never shares one.
            comptime if HOST_COLUMN:
                slot[].ctx = DeviceContext(api="cpu")
            elif SESSION_QUEUE:
                slot[].ctx = sequence_ctx()
            else:
                slot[].ctx = DeviceContext()
            Atomic.store[ordering=Ordering.RELEASE](published, Int64(1))
        var root_ctx = slot[].ctx.value().copy()
        shared_slot_unlock(lock)
        return root_ctx^
    except error:
        shared_slot_unlock(lock)
        raise error^


def ctx_lend[name: StaticString]() raises -> Bool:
    """The slot `name` lent to the session for this thread's call (module note, A FAMILY RUN ON THE SESSION'S QUEUE): until
    `ctx_lend_back[name]()`, `process_ctx[name]()` on this thread is `sequence_ctx()`. True when this call lent it (the
    caller gives it back on every path); False when the thread had lent it already. Once per call that is given an array
    on the device, under device 0's work lock. A GPU column's."""
    comptime SLOT = SharedSlot[_NeuralContext, name, _NEURAL_CONTEXT_LAYOUT]
    var slot = SLOT.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].device_lock.unsafe_ptr())
    var me = _thread_id()
    if (Atomic.load[ordering=Ordering.ACQUIRE](lock + _ROOT_PUBLISHED) == _ROOT_LENT
            and Atomic.load[ordering=Ordering.ACQUIRE](lock + _LENT_AT) == me):
        return False
    if len(slot[].device_lock) <= _LENT_AT:
        raise Error("RuntimeError: mojolearn: a library of an older version opened this process's device context: a "
                    + "device array cannot be read where it lies")
    # the slot's own queue drained: what its pools kept is idle when the session's queue takes it
    var own = _slot_ctx(slot, 0)
    own.synchronize()
    Atomic.store[ordering=Ordering.RELEASE](lock + _LENT_AT, me)
    Atomic.store[ordering=Ordering.RELEASE](lock + _ROOT_PUBLISHED, Int64(_ROOT_LENT))
    return True


def ctx_lend_back[name: StaticString]() raises:
    """The slot `name`'s own context again. The session's queue is drained first, so a buffer the call returned to a pool
    is idle when the slot's own queue takes it."""
    comptime SLOT = SharedSlot[_NeuralContext, name, _NEURAL_CONTEXT_LAYOUT]
    var slot = SLOT.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].device_lock.unsafe_ptr())
    Atomic.store[ordering=Ordering.RELEASE](lock + _ROOT_PUBLISHED, Int64(1))
    sequence_ctx().synchronize()


def neural_ctx[name: StaticString]() raises -> DeviceContext:
    """`process_ctx` under the name the neural bindings first used."""
    return process_ctx[name]()


def neural_ctx[name: StaticString](dplan: DevicePlan) raises -> DeviceContext:
    """`process_ctx` on the root of a plan the entry already read."""
    return process_ctx[name](dplan)
