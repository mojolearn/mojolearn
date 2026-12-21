# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PARALLEL DEVICE TWINS' CACHE, MODEL-FREE (lane split-seams-a, round 3, 2026-12-08): the cache's entry, its
process slot and its lock, moved unchanged from core/parallel_drive.mojo (which imports them back and keeps every body
that reads or frees a twin), and `par_twin_held`: whether any twin of a state is cached. A split build's front asks
`par_twin_held` at a state's free (capi/split/front/core/seam_meta.mojo `seam_par_twin_release_handle`) and calls the
meta unit only when a twin is there, so a process that never ran a parallel call never opens the unit at a free.
Imports no member and no kernel. The slot is one per process by name (core/shared_slot.mojo): the front and the meta
unit read the same cache."""
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock


struct _CachedTwin(Copyable, Movable):
    var handle: Int
    var epoch: Int
    var device: Int
    var tag: Int
    var lo: Int
    var hi: Int
    var twin: Int      # a heap MemberNamed (`par_twin_heap`)
    var busy: Bool
    var stamp: Int
    # lane w540-p4: the whole device list an entry spans (PAR_TWIN_POOLED, PAR_TWIN_IVF: the state was built for that
    # list, its order included), compared element by element, so two different lists never share an entry; empty for
    # an entry of one device (`device` is its key)
    var devices: List[Int]

    def __init__(out self, handle: Int, epoch: Int, device: Int, tag: Int, lo: Int, hi: Int, twin: Int, stamp: Int,
                 var devices: List[Int]):
        self.handle = handle
        self.epoch = epoch
        self.device = device
        self.tag = tag
        self.lo = lo
        self.hi = hi
        self.twin = twin
        self.busy = True
        self.stamp = stamp
        self.devices = devices^

    def spans(self, devices: List[Int]) -> Bool:
        """Whether this entry was built for exactly `devices` (one compare and k words)."""
        if len(self.devices) != len(devices):
            return False
        for i in range(len(devices)):  # small-loop(the device indices: a few)
            if self.devices[i] != devices[i]:
                return False
        return True


struct ParTwinCache(Defaultable, Movable):
    var synchronization: List[Int64]
    var entries: List[_CachedTwin]
    var clock: Int

    def __init__(out self):
        # side-effect free (core/shared_slot.mojo, FIRST CREATION)
        self.synchronization = List[Int64](length=1, fill=Int64(0))
        self.entries = List[_CachedTwin]()
        self.clock = 0


# V2 (lane w540-p4): each entry carries its exact device list (`_CachedTwin.devices`)
comptime _TWIN_CACHE = SharedSlot[ParTwinCache, "MojolearnParallelTwinCacheV2", 2]


def _cache_lock(cache: MutPointer[ParTwinCache, MutUntrackedOrigin]) -> MutPointer[Int64, MutUntrackedOrigin]:
    return rebind[MutPointer[Int64, MutUntrackedOrigin]](cache[].synchronization.unsafe_ptr())


def par_twin_held(handle: Int) -> Bool:
    """Whether any twin of table state `handle` is cached (busy or not). One lock and a scan of at most
    PAR_TWIN_CACHE_LIMIT entries, once per free (the scan core/parallel_drive.mojo `par_twin_release_handle` makes)."""
    try:
        var cache = _TWIN_CACHE.get_or_create_ptr()
        var lock = _cache_lock(cache)
        shared_slot_lock(lock)
        var found = False
        for i in range(len(cache[].entries)):  # small-loop(the cached twins: at most the limit)
            if cache[].entries[i].handle == handle:
                found = True
                break
        shared_slot_unlock(lock)
        return found
    except:
        return False  # no cache slot: nothing was cached
