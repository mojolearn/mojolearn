# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The image's ONE shared sequence context (`sequence_ctx`): the context every `DeviceExec` (an ops.Session's
executor) runs on. Moved out of sequence/exec_device.mojo unchanged (same slot name, version and layout; leftovers,
2026-12-07) so that a layer family whose device calls read and write session tensors (x_cnn: `cnn_ctx`) can run on
the session's own in-order queue without importing the whole executor: no queue is drained between them."""

from std.atomic import Atomic, Ordering
from max.gpu.host import DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

#: `ctx_lock` word 1 (lane concurrency, 2026-12-08): 0 until the context is stored, then 1 (release), so every later
#: call reads it with one acquire load and no lock (core/neural_context.mojo `process_ctx`'s root form). The word is
#: an EXTENSION of the unchanged layout (one List field, its length 1 -> 2; size_of unchanged): a reader takes the
#: lock-free arm only on a slot whose creator made the word (`len(ctx_lock) > 1`), so a module built before this
#: note sharing the slot by name takes the locked path, as before.
comptime _CTX_PUBLISHED = 1


struct _SeqContext(Defaultable, Movable):
    """ONE process-lifetime DeviceContext for every `DeviceExec`. A context
    per binding call exhausts Metal's per-process command queues within one
    fit (memory: METAL QUEUE LIMIT IS PER-PROCESS; the cnn lane's M2 Pro
    finding). Storage is `std.ffi._Global`, one slot per numeric tier so a
    FAST and an IDENTICAL .so in one process never share it."""
    var ctx: Optional[DeviceContext]
    #: Lane fx-gil (2026-11-21): the first creation was serialized by the
    #: GIL, which a door releases around its kernels and a member's worker
    #: never holds. Held for the test, the creation and the handle copy.
    var ctx_lock: List[Int64]

    def __init__(out self):
        self.ctx = Optional[DeviceContext]()
        self.ctx_lock = List[Int64](length=_CTX_PUBLISHED + 1, fill=Int64(0))


comptime _CTX_NAME = "MojolearnXSequenceContextIdenticalV4" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXSequenceContextFastV4"
# Name V<n> and version made equal (lane fix-slots, 2026-12-06): the layout is unchanged; the lower of the two moved up.
comptime X_SEQUENCE_CONTEXT = SharedSlot[_SeqContext, _CTX_NAME, 4]


def sequence_ctx() raises -> DeviceContext:
    """The shared context, created on first use."""
    var slot = X_SEQUENCE_CONTEXT.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].ctx_lock.unsafe_ptr())
    # lane concurrency: every call after the first reads the published context with no lock (was: the slot's spin
    # lock per call: per Conv layer call through `cnn_ctx`, per session tensor op, per member store put / free); the
    # Optional is written before the release store and never replaced, so an acquire load of 1 makes the read safe
    var flagged = len(slot[].ctx_lock) > _CTX_PUBLISHED
    if flagged and Atomic.load[ordering=Ordering.ACQUIRE](word + _CTX_PUBLISHED) == 1:
        return slot[].ctx.value().copy()
    shared_slot_lock(word)
    try:
        if not slot[].ctx:
            slot[].ctx = DeviceContext()
        if flagged:
            # also when a module built before this note stored the context (it writes no flag)
            Atomic.store[ordering=Ordering.RELEASE](word + _CTX_PUBLISHED, Int64(1))
        return slot[].ctx.value().copy()
    finally:
        shared_slot_unlock(word)
