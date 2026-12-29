# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A HELD STATE'S RESIDENT HANDLE, the one a first query makes (lane w1103; cluster/kmeans_member.mojo,
hierarchy/hierarchy_member.mojo, spectral/spectral_member.mojo and x_cluster/xcluster_member.mojo each held a copy of these
statements). `at` is the address of the slot's `handle` field: one 8-byte integer, -1 while there is none.

A leaf: it imports the lock word's two steps and nothing else.
"""
from std.atomic import Atomic, Ordering
from core.shared_slot import shared_slot_lock, shared_slot_unlock


@always_inline
def resident_handle_seen(at: Int) -> Int:
    """The resident handle read with ACQUIRE order (-1: none yet); read ONCE per query into a local."""
    return Int(Atomic.load[ordering=Ordering.ACQUIRE](
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)))


@always_inline
def resident_handle_keep(lock: MutPointer[Int64, MutUntrackedOrigin], at: Int, handle: Int) -> Int:
    """THE FIRST-QUERY RACE (wave 7 round 3, lane R3-CLU; obligation 3 of bindings/member_held_view_door.mojo THE SAFETY
    RULES): two first queries on one held state (two threads, the GIL released) both see no resident copy and both
    prepare one. The store's lock (`lock`) decides which handle the slot keeps. The answer is the handle the caller
    releases at once, or -1: a copy is never leaked and a handle never overwritten under a reader. Only the build path
    takes the lock (once per fitted state; a query that finds the handle takes none).

    The kept handle is stored with RELEASE order: a query that finds it reads it with ACQUIRE (`resident_handle_seen`),
    so it is never seen before what was written ahead of it."""
    var word = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)
    var spare = handle
    shared_slot_lock(lock)
    if word[] < 0:
        Atomic.store[ordering=Ordering.RELEASE](word, Int64(handle))
        spare = -1
    shared_slot_unlock(lock)
    return spare
