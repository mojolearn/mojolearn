# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A HAND-OFF STORE BY NAME (lane seams, 2026-12-10; moved unchanged in behaviour out of causal/causal_plans.mojo,
the orchestrator's decision on layer-rest-audit.md's open edge `ensemble/meta_admit_causal.mojo ->
causal/causal_plans.mojo`): one admission keeps a value of its family until the member's NEW takes it, by a handle the
admission writes into the NEW words. The store is shared code: a named process slot (core/shared_slot.mojo) with its
own lock, entries reused through a free list, a handle that is generation * SPAN + index + 1. It names no family type:
the family gives the value type `T`, the slot's name and version, and the refusal words, so the admission (in one
group) and the member (in another) both read the store here and neither imports the other.

LIFETIME. `mint` (the admission, once per construction), then `take` (the member's NEW, once: the entry leaves the store
at once) or `release` (an admission or a NEW that failed before taking). SECOND BINARY: two C libraries in one process
share the slot by name, same source and layout; an entry is taken by the library whose admission minted it.

Cost (AGENTS.md "Care"): one locked append or pop per construction; nothing per call, fit or row. Serial by nature.
"""
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

#: the entry field of a handle (generation * HANDOFF_SPAN + index + 1): a handle stays below 2^53, exact in a float64
#: word
comptime HANDOFF_SPAN = 1048576


# every bound names Deinitable: an owned generic field needs it (AGENTS.md part 6)
struct HandoffEntry[T: Copyable & Movable & Defaultable & Deinitable](Copyable, Movable, Defaultable):
    var generation: Int
    var live: Bool
    var value: Self.T

    def __init__(out self):
        self.generation = 0
        self.live = False
        self.value = Self.T()


struct HandoffTable[T: Copyable & Movable & Defaultable & Deinitable](Defaultable, Movable):
    var synchronization: List[Int64]
    var entries: List[HandoffEntry[Self.T]]
    var free: List[Int]

    def __init__(out self):
        # side-effect-free even when the process slot's initializers race (core/shared_slot.mojo FIRST CREATION)
        self.synchronization = List[Int64](length=2, fill=0)
        self.entries = List[HandoffEntry[Self.T]]()
        self.free = List[Int]()


struct HandoffStore[
    T: Copyable & Movable & Defaultable & Deinitable, name: StaticString, version: Int, full: StaticString,
    gone: StaticString
]:
    """The store of one family's hand-off (module note): `name` / `version` the process slot (bump them together on
    any layout change of `T`), `full` the words when every entry is in use, `gone` the words of a handle that was
    taken, released or never minted."""

    comptime SLOT = SharedSlot[HandoffTable[Self.T], Self.name, Self.version]

    @staticmethod
    def mint(var value: Self.T) raises -> Int:
        """Keep `value` until a NEW takes it; its handle (never 0). Once per construction (locked)."""
        var store = Self.SLOT.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
        shared_slot_lock(lock)
        try:
            var index = -1
            if len(store[].free) > 0:
                index = store[].free.pop()
            else:
                if len(store[].entries) >= HANDOFF_SPAN - 1:
                    raise Error(String(Self.full))
                store[].entries.append(HandoffEntry[Self.T]())
                index = len(store[].entries) - 1
            ref entry = store[].entries[index]
            entry.generation += 1
            if entry.generation >= 1 << 30:
                entry.generation = 1
            entry.live = True
            swap(entry.value, value)  # moved in by swap (AGENTS.md part 6: never a nested field moved out with ^)
            return entry.generation * HANDOFF_SPAN + index + 1
        finally:
            shared_slot_unlock(lock)

    @staticmethod
    def take(handle: Int) raises -> Self.T:
        """The value minted under `handle`, moved out; the entry is free again. Once per NEW (locked)."""
        var store = Self.SLOT.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
        shared_slot_lock(lock)
        try:
            var index = handle % HANDOFF_SPAN - 1
            if handle <= 0 or index < 0 or index >= len(store[].entries):
                raise Error(String(Self.gone))
            if not store[].entries[index].live or store[].entries[index].generation != handle // HANDOFF_SPAN:
                raise Error(String(Self.gone))
            var taken = Self.T()
            swap(taken, store[].entries[index].value)
            store[].entries[index].live = False
            store[].free.append(index)
            return taken^
        finally:
            shared_slot_unlock(lock)

    @staticmethod
    def release(handle: Int):
        """Drop the value minted under `handle` when no NEW will take it (a construction that failed after the
        admission). Never raises; an unknown or taken handle is left alone."""
        try:
            _ = Self.take(handle)
        except:
            pass
