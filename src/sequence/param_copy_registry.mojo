# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""COPIES OF A SEQUENTIAL'S PARAMETERS, RECOGNISED IN THE CORE (lane w600a, 2026-12-22; PYTORCH_ALIGNMENT_2026-12-21
task S1, defect 1: an optimizer over the copies `parameters()` hands out trained nothing, silently).

Outside Python a language's `parameters()` / `named_parameters()` answer copies of the model's tensors (arrays the
language owns). Handed to an optimizer as its `params` arrays they would be stepped while the model never changes:
the defect. Every language reaches the same refusal here, in the core: each `parameters()` / `named_parameters()`
call of a float32 Sequential notes one key of its tensors (their bytes and sizes, in order) in a small process ring
(sequence/sequential_member.mojo `_state_dict`), and an optimizer bound to ARRAYS computes the same key over its
arrays once at its bind (training/optim_member.mojo `_bind`) and refuses, in words naming `module=model`, a list
that is exactly such a copy. `state_dict()` notes nothing: it is the API for copies a caller means to keep.

A LEAF both units import (the model's nnlayer unit and the optimizer's nnsession unit), with one process slot shared by
name. Cost: one pass over the tensors' bytes per `parameters()` call and per array-bound optimizer's bind (8 bytes a
step of the fold, no allocation, never per step).
"""
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

#: the parameters() calls remembered (a few models inspected at once in a process); an older call's copies are no
#: longer recognised (memory reasoning, not a shape rule)
comptime _RING = 64


struct ParamCopyRing(Defaultable, Movable):
    var lock: List[Int64]
    var keys: List[UInt64]
    var counts: List[Int]
    var owners: List[Int]  # the noting model's identity word (its slot address); 0 a free cell
    var at: Int

    def __init__(out self):
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.keys = List[UInt64](length=_RING, fill=UInt64(0))
        self.counts = List[Int](length=_RING, fill=0)
        self.owners = List[Int](length=_RING, fill=0)
        self.at = 0


comptime _SLOT = SharedSlot[ParamCopyRing, "MojolearnParamCopyRingV1", 1]


@always_inline
def param_copy_key_start() -> UInt64:
    return UInt64(1469598103934665603)


def param_copy_key_add(key: UInt64, addr: Int, nbytes: Int) -> UInt64:
    """`key` folded with the `nbytes` bytes at `addr` and their count (4 bytes at a time: float32 tensors, 4-byte
    aligned; then the tail)."""
    var h = (key ^ UInt64(nbytes)) * UInt64(1099511628211)
    var words = nbytes // 4
    var w = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=addr)
    for k in range(words):  # driver-loop: over one host tensor's words (once per parameters() call or bind)
        h = (h ^ UInt64(w[unsafe_offset=k])) * UInt64(1099511628211)
    var b = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=addr)
    for k in range(4 * words, nbytes):  # small-loop(at most 3 tail bytes)
        h = (h ^ UInt64(b[unsafe_offset=k])) * UInt64(1099511628211)
    return h


def param_copy_note(key: UInt64, count: Int, owner: Int):
    """Remember one parameters() call's key (its `count` tensors) for the live model `owner`. Never raises."""
    try:
        var ring = _SLOT.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](ring[].lock.unsafe_ptr())
        shared_slot_lock(lock)
        ring[].keys[ring[].at] = key
        ring[].counts[ring[].at] = count
        ring[].owners[ring[].at] = owner
        ring[].at = (ring[].at + 1) % _RING
        shared_slot_unlock(lock)
    except:
        pass


def param_copy_forget(owner: Int):
    """The model `owner` is freed: its copies are no longer recognised (arrays of the same bytes bound later belong to
    nobody's model). One scan of the ring per Sequential free. Never raises."""
    try:
        var ring = _SLOT.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](ring[].lock.unsafe_ptr())
        shared_slot_lock(lock)
        for k in range(_RING):  # small-loop(the remembered calls)
            if ring[].owners[k] == owner:
                ring[].owners[k] = 0
                ring[].counts[k] = 0
        shared_slot_unlock(lock)
    except:
        pass


def param_copy_seen(key: UInt64, count: Int) -> Bool:
    """True when `key` over `count` arrays is a remembered parameters() call's. Never raises."""
    if count < 1:
        return False
    try:
        var ring = _SLOT.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](ring[].lock.unsafe_ptr())
        var seen = False
        shared_slot_lock(lock)
        for k in range(_RING):  # small-loop(the remembered calls)
            if ring[].counts[k] == count and ring[].keys[k] == key:
                seen = True
        shared_slot_unlock(lock)
        return seen
    except:
        return False
