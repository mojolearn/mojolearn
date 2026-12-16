# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TREE RESIDENT BOUND (wave 7b TREE-D D5): the process-wide least-recently-used bound over the predict
snapshots the tree members keep (core/forest_member_run.mojo: RandomForest, DecisionTree, ExtraTrees, the strict or
resident snapshot; gbdt/dart_member.mojo: DART's kept device forest), restoring the bound the old tree resident table
kept (f2ed0dbf1e bindings/trees_resident_table_run.mojo: at most TREES_RESIDENT_SLOTS snapshots and
TREES_RESIDENT_KEEP_BYTES bytes per minting image; past either the least recently used unpinned one is released and
re-uploaded at its model's next predict; one larger than the byte cap is used for its call and released).

WHAT IS HELD. One entry per kept snapshot: the image group (`image`: the member family's group and the image's
vendor and tier words, so RandomForest and DecisionTree, which the old table counted under the one `_mojolearn_rf`
binding, share one bound, ExtraTrees (`_mojolearn_trees`) and DART (`_mojolearn_x_trees`) have their own), the
snapshot's release words (its image entry, the release operation, the handle) for the member that releases it, its
bytes, its last-use tick, and the ADDRESSES of four words of the owning member slot (slots live in fixed store chunks
and never move): its snapshot handle word, its bytes word, its prepared flag (Int64) and its pin count (Int64), plus
its transient flag (Int64). The snapshot word's address is the entry's identity.

THE RULES (every mutation under the registry's lock word; no Python anywhere):
  * register (the member's build, under its slot's own build lock): evict this image's least recently used UNPINNED
    entries until the new one fits (count < SLOTS and bytes within KEEP_BYTES), then insert it. A snapshot larger
    than the byte cap, or one that cannot be made to fit because the rest are pinned, is inserted TRANSIENT (the old
    table did not keep it: it served its call and was released): it is evicted at its last unpin. The builder may ask
    the new entry pinned for itself.
  * use (every predict on a snapshot route: THE ONE LOCK PER PREDICT, as the old door's find-and-pin): the entry is
    still listed -> its pin count +1 and its tick refreshed, True; evicted -> False (the member builds again).
  * unpin (after the kernel): an atomic decrement of the slot's pin count, no lock; a transient entry's last unpin
    takes the lock and evicts it when no pin remains.
  * evict (inside register, or a transient's last unpin): the entry leaves the list; under the lock the slot's
    snapshot word and bytes word go to 0 and its prepared flag to 0 (release store), so the next predict of that
    state builds again; the released handles are RETURNED to the calling member, which releases them after the lock
    (an image's group holds one member family, so every victim is of the caller's own kind).
  * drop (the owner's fit, import or free, with the state its caller's alone): the entry leaves the list and its
    handle is returned to the owner to release (0: it was evicted already: nothing to release twice).
A pin is taken only under the lock and an entry is evicted only under the lock with its pin count 0, so no kernel
reads a released snapshot. Routes without a snapshot (the sequential walk, the saved-model host route) never touch
the registry. Process-wide by NAME (core/shared_slot.mojo): every image that compiles a tree member finds the one
registry; two copies of this code are safe because they share that one value and its lock.
"""
from std.atomic import Atomic, Ordering
from core.entry_table import EntryRef
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.device_work_lock import device_work_plan_slot, DEVICE_WORK_DEVICES

comptime TREES_RESIDENT_SLOTS = 64
comptime TREES_RESIDENT_KEEP_BYTES = 1 << 30
#: the member family groups of the image word (`trees_lru_image`)
comptime TREES_LRU_RF = 1
comptime TREES_LRU_ET = 2
comptime TREES_LRU_DART = 3

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


struct TreesLruEntry(Copyable, Movable):
    var image: Int
    var key: EntryRef
    var release_op: Int
    var handle: Int
    var bytes: Int
    var used: Int
    var snapshot_word: Int
    var bytes_word: Int
    var prepared_word: Int
    var pins_word: Int
    var transient_word: Int

    def __init__(out self, image: Int, key: EntryRef, release_op: Int, handle: Int, bytes: Int, used: Int,
                  snapshot_word: Int, bytes_word: Int, prepared_word: Int, pins_word: Int, transient_word: Int):
        self.image = image
        self.key = key
        self.release_op = release_op
        self.handle = handle
        self.bytes = bytes
        self.used = used
        self.snapshot_word = snapshot_word
        self.bytes_word = bytes_word
        self.prepared_word = prepared_word
        self.pins_word = pins_word
        self.transient_word = transient_word


struct TreesLruVictim(Copyable, Movable):
    """A snapshot that left the registry: the member that receives it releases it (its image entry, operation and
    handle) and counts its bytes released."""
    var key: EntryRef
    var release_op: Int
    var handle: Int
    var bytes: Int

    def __init__(out self, key: EntryRef, release_op: Int, handle: Int, bytes: Int):
        self.key = key
        self.release_op = release_op
        self.handle = handle
        self.bytes = bytes


struct TreesLru(Defaultable, Movable):
    var lock: List[Int64]
    var entries: List[TreesLruEntry]
    var tick: Int

    def __init__(out self):
        # Side-effect-free even when the process slot's initializers race.
        self.lock = List[Int64](length=1, fill=0)
        self.entries = List[TreesLruEntry]()
        self.tick = 0


comptime _LRU = SharedSlot[TreesLru, "MojolearnTreesResidentLruV1", 1]


def trees_lru_image(group: Int, key: EntryRef) -> Int:
    """The image word of a snapshot: its member family group and the vendor and tier bytes of its image entry, and
    (lane concurrency) the DEVICE it was built on: the calling thread's bound plan root (core/device_work_lock.mojo
    `device_work_plan_slot`; 0 with no plan bound). A build evicts only its own device's snapshots, so a victim is
    released by a thread that holds that device's work lock (before, a multi-GPU shard on device 0 could evict and
    release a device-1 snapshot under device 0's lock). Once per build (a scan of the bound-plan slots), never per
    predict."""
    var device = 0
    var root_word = device_work_plan_slot()
    if root_word != 0:
        device = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=root_word)[]) % DEVICE_WORK_DEVICES
    return (device * 256 + group) * 65536 + (key.word & 0xFFFF)


@always_inline
def _lock_of(lru: UnsafePointer[TreesLru, MutUntrackedOrigin]) -> _I64P:
    return rebind[_I64P](lru[].lock.unsafe_ptr())


def _evict_at(lru: UnsafePointer[TreesLru, MutUntrackedOrigin], index: Int, mut victims: List[TreesLruVictim]):
    """Under the lock: entry `index` leaves; its slot's words say "not built"; its release goes to `victims`."""
    var entry = lru[].entries.pop(index)
    _IntP(unsafe_from_address=entry.snapshot_word)[] = 0
    if entry.bytes_word != 0:
        _IntP(unsafe_from_address=entry.bytes_word)[] = 0
    Atomic.store[ordering=Ordering.RELEASE](_I64P(unsafe_from_address=entry.transient_word), Int64(0))
    Atomic.store[ordering=Ordering.RELEASE](_I64P(unsafe_from_address=entry.prepared_word), Int64(0))
    victims.append(TreesLruVictim(entry.key, entry.release_op, entry.handle, entry.bytes))


def trees_lru_register(image: Int, key: EntryRef, release_op: Int, handle: Int, bytes: Int, snapshot_word: Int,
                       bytes_word: Int, prepared_word: Int, pins_word: Int, transient_word: Int,
                       pin: Bool) raises -> List[TreesLruVictim]:
    """THE BUILD (module rules): make room in `image` by evicting its least recently used unpinned entries, then
    list the new snapshot (transient when it cannot be kept within the bound), pinned once when `pin`. Returns the
    evicted snapshots for the caller to release after this returns. At most SLOTS + 1 entries of the image are
    walked per eviction (as the old table's put)."""
    var victims = List[TreesLruVictim]()
    var lru = _LRU.get_or_create_ptr()
    var lock = _lock_of(lru)
    shared_slot_lock(lock)
    try:
        var transient = bytes > TREES_RESIDENT_KEEP_BYTES
        while not transient:  # driver-loop: over least-recently-used evictions (at most TREES_RESIDENT_SLOTS)
            var count = 0
            var held = 0
            var oldest = -1
            for i in range(len(lru[].entries)):  # driver-loop: over the kept snapshots (bounded by the cap)
                if lru[].entries[i].image != image:
                    continue
                count += 1
                held += lru[].entries[i].bytes
                var pins = Atomic.load[ordering=Ordering.ACQUIRE](_I64P(unsafe_from_address=lru[].entries[i].pins_word))
                if pins == 0 and (oldest < 0 or lru[].entries[i].used < lru[].entries[oldest].used):
                    oldest = i
            if count < TREES_RESIDENT_SLOTS and held + bytes <= TREES_RESIDENT_KEEP_BYTES:
                break
            if oldest < 0:
                transient = True
                break
            _evict_at(lru, oldest, victims)
        lru[].tick += 1
        lru[].entries.append(TreesLruEntry(image, key, release_op, handle, bytes, lru[].tick, snapshot_word,
                                           bytes_word, prepared_word, pins_word, transient_word))
        Atomic.store[ordering=Ordering.RELEASE](_I64P(unsafe_from_address=transient_word),
                                                Int64(1) if transient else Int64(0))
        if pin:
            _ = Atomic.fetch_add(_I64P(unsafe_from_address=pins_word), Int64(1))
    finally:
        shared_slot_unlock(lock)
    return victims^


def trees_lru_use(snapshot_word: Int) raises -> Bool:
    """A predict on a snapshot route (THE ONE LOCK PER PREDICT): pinned and refreshed when the snapshot is still
    listed; False when it was evicted (the slot's prepared flag is 0: the member builds again). The handle is read
    from the slot word after this returns True."""
    var lru = _LRU.get_or_create_ptr()
    var lock = _lock_of(lru)
    var found = False
    shared_slot_lock(lock)
    try:
        for i in range(len(lru[].entries)):  # driver-loop: over the kept snapshots (bounded by the cap)
            if lru[].entries[i].snapshot_word == snapshot_word:
                _ = Atomic.fetch_add(_I64P(unsafe_from_address=lru[].entries[i].pins_word), Int64(1))
                lru[].tick += 1
                lru[].entries[i].used = lru[].tick
                found = True
                break
    finally:
        shared_slot_unlock(lock)
    return found


def trees_lru_unpin(snapshot_word: Int, pins_word: Int, transient_word: Int) raises -> List[TreesLruVictim]:
    """After the kernel: the pin dropped (atomic, no lock). A transient snapshot's last unpin evicts it (under the
    lock, when no pin remains then); its release is returned to the caller."""
    var victims = List[TreesLruVictim]()
    var before = Atomic.fetch_add(_I64P(unsafe_from_address=pins_word), Int64(-1))
    if before != 1 or Atomic.load[ordering=Ordering.ACQUIRE](_I64P(unsafe_from_address=transient_word)) == 0:
        return victims^
    var lru = _LRU.get_or_create_ptr()
    var lock = _lock_of(lru)
    shared_slot_lock(lock)
    try:
        for i in range(len(lru[].entries)):  # driver-loop: over the kept snapshots (bounded by the cap)
            if lru[].entries[i].snapshot_word == snapshot_word:
                if Atomic.load[ordering=Ordering.ACQUIRE](_I64P(unsafe_from_address=pins_word)) == 0:
                    _evict_at(lru, i, victims)
                break
    finally:
        shared_slot_unlock(lock)
    return victims^


def trees_lru_drop(snapshot_word: Int) raises -> Int:
    """THE OWNER'S RELEASE (its fit, import or free; the state is its caller's alone): the entry leaves and its
    handle is returned for the owner to release (0: evicted already, or never listed). The slot's words are the
    owner's to reset."""
    var lru = _LRU.get_or_create_ptr()
    var lock = _lock_of(lru)
    var handle = 0
    shared_slot_lock(lock)
    try:
        for i in range(len(lru[].entries)):  # driver-loop: over the kept snapshots (bounded by the cap)
            if lru[].entries[i].snapshot_word == snapshot_word:
                handle = lru[].entries.pop(i).handle
                break
    finally:
        shared_slot_unlock(lock)
    return handle
