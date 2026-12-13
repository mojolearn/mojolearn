# SPDX-License-Identifier: Apache-2.0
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
"""
from core.host_column import HOST_COLUMN
from std.atomic import Atomic, Ordering
from max.gpu.host import DeviceContext

from core.device_plan import DevicePlan, device_plan_current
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
#: ParallelCausalLM Mamba layer per token; Python's class ran that layer in
#: its owner's worker, where it was the root context, read with no lock).
comptime _DEVICE_AT = 2
comptime _FAST_DEVICES = 64
comptime _CONTEXT_CAPACITY = 64


@always_inline
def _fast_words(slot_lock_len: Int, contexts_capacity: Int) -> Bool:
    """The slot's creator made the per-device published words and reserved the
    context list (a creator built before them made two words and no
    reservation: then no word is read past word 1 and nothing is published)."""
    return slot_lock_len >= _DEVICE_AT + _FAST_DEVICES and contexts_capacity >= _CONTEXT_CAPACITY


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
        self.device_lock = List[Int64](length=_DEVICE_AT + _FAST_DEVICES, fill=Int64(0))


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


def process_ctx[name: StaticString](dplan: DevicePlan) raises -> DeviceContext:
    """`process_ctx` on the root of a plan the entry already read."""
    comptime SLOT = SharedSlot[_NeuralContext, name, _NEURAL_CONTEXT_LAYOUT]
    var slot = SLOT.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].device_lock.unsafe_ptr())
    var root = dplan.root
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
    if Atomic.load[ordering=Ordering.ACQUIRE](published) == 1:
        return slot[].ctx.value().copy()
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
            else:
                slot[].ctx = DeviceContext()
            Atomic.store[ordering=Ordering.RELEASE](published, Int64(1))
        var root_ctx = slot[].ctx.value().copy()
        shared_slot_unlock(lock)
        return root_ctx^
    except error:
        shared_slot_unlock(lock)
        raise error^


def neural_ctx[name: StaticString]() raises -> DeviceContext:
    """`process_ctx` under the name the neural bindings first used."""
    return process_ctx[name]()


def neural_ctx[name: StaticString](dplan: DevicePlan) raises -> DeviceContext:
    """`process_ctx` on the root of a plan the entry already read."""
    return process_ctx[name](dplan)
