# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE x_decomp DEVICE POOL'S SLOT (moved UNCHANGED out of x_decomp/resident.mojo by sub-lane split-stack-linalg,
2026-12-08; resident.mojo imports every name back, so `from x_decomp.resident import X_DECOMP_POOL, pool_buffer` still
reads the same slot). A LEAF of the linalg stack: the pool's layout, its process-wide SharedSlot (one value per NAME in
the process, core/shared_slot.mojo: the linalg unit's code and a family unit's code read the same pool) and the one
reader a family's own projection needs (`pool_buffer`: an id's buffer, under the pool's lock), with no kernel and no
import of the resident kernels. The pool's writers (alloc, free, trim) and every launch stay in x_decomp/resident.mojo.

POOL: a freed buffer is kept and handed to the next request that fits (capacity >= n and <= 2n), so a fit allocates
each shape once. Free capacity past POOL_KEEP_BYTES is released after a sync (x_decomp/resident.mojo's note).

THE IDLE BUFFERS OF THE SESSION'S CONTEXT (lane w890): a call given a lent matrix runs on the session's context
(core/neural_context.mojo A FAMILY RUN ON THE SESSION'S QUEUE), whose kernels read buffers of that context, so its idle
buffers are kept apart: x_decomp/resident.mojo `pool_exchange` swaps the two sets of free lists when such a call begins
and when it ends. Every other call allocates and frees as before. An id names one buffer whichever set it waits in."""
from max.gpu.host import DeviceBuffer
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

comptime POOL_KEEP_BYTES = 1 << 30
comptime POOL_CLASSES = 40
#: at most this many free buffers wait in the pool: every live Metal buffer
#: costs each later dispatch (measured: after MinCovDet's tens of thousands
#: of small matrices, an unrelated lu(512) went 0.05 -> 0.2 s), so the pool
#: holds a fit's working set, not its history
comptime POOL_KEEP_COUNT = 128


def _class_of(n: Int) -> Int:
    """The power-of-two size class holding n floats (capacity 2^c >= n)."""
    var c = 0
    while (1 << c) < n:
        c += 1
    return c


struct _Pool(Defaultable, Movable):
    """Device buffers by id. A freed buffer waits in its power-of-two class
    for the next request of that class (O(1) either way); a released id is
    reused. Free capacity past POOL_KEEP_BYTES is released after a sync, so
    the number of live buffers stays near what a fit holds at once."""
    var bufs: List[DeviceBuffer[DType.float32]]
    var cls: List[Int]          # the size class, -1 for a released id
    var live: List[Bool]
    var free_by_class: List[List[Int]]
    var released: List[Int]
    var free_floats: Int
    var free_count: Int
    var metadata_lock: List[Int64]
    var trimming: Bool
    #: the set of idle buffers that waits: the session context's, or, while a lent call runs, the family's own
    var other_free: List[List[Int]]
    var other_floats: Int
    var other_count: Int

    def __init__(out self):
        self.bufs = List[DeviceBuffer[DType.float32]]()
        self.cls = List[Int]()
        self.live = List[Bool]()
        self.free_by_class = List[List[Int]]()
        for _ in range(POOL_CLASSES):
            self.free_by_class.append(List[Int]())
        self.released = List[Int]()
        self.free_floats = 0
        self.free_count = 0
        self.metadata_lock = List[Int64](length=1, fill=0)
        self.trimming = False
        self.other_free = List[List[Int]]()
        for _ in range(POOL_CLASSES):
            self.other_free.append(List[Int]())
        self.other_floats = 0
        self.other_count = 0


comptime X_DECOMP_POOL = SharedSlot[_Pool, "MojolearnXDecompPoolV4", 4]


def pool_buffer(id: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    """An owned buffer reference, independent of pool List reallocations.

    The caller owns its live ID until its last enqueue. Copies pin storage;
    they do not grant use of an ID after pool_free or prevent its reuse.
    """
    var p = X_DECOMP_POOL.get_or_create_ptr()
    var lock = p[].metadata_lock.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    shared_slot_lock(lock)
    try:
        if id < 0 or id >= len(p[].cls) or not p[].live[id] or p[].cls[id] < 0:
            raise Error("x_decomp: a device matrix id that is not live")
        if (1 << p[].cls[id]) < n:
            raise Error("x_decomp: a device matrix smaller than the call reads")
        return p[].bufs[id]
    finally:
        shared_slot_unlock(lock)
