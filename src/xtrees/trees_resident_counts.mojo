# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TREE RESIDENT COUNTS (wave 5 lane L3c): the readout of the operation
`trees_resident_stats` (bindings/trees_public_native_door.mojo), answered from
the member stores that now keep every tree model's predict snapshot.

Until the forests and DART moved onto their members (lane typed-core-L3, wave 4)
the public predict doors kept those snapshots in the tree resident table
(bindings/trees_resident_table_run.mojo, deleted with this file's first
commit), and the operation read the table: `(snapshots kept, bytes kept,
uploads so far)`. The same three words, where they are made now:
  kept     the live predict snapshots of the forest member stores (RandomForest,
           ExtraTrees, DecisionTree: core/forest_member_run.mojo `_prepare`, the
           strict or resident snapshot, never the saved-model host groves) and
           of the DART member store (gbdt/dart_member.mojo `_ensure_snapshot`,
           the kept device forest), the stores the table's kinds 1, 3 (forest
           resident, strict) and 2 (DART) covered;
  bytes    their sizes as the table recorded them: a forest snapshot
           4 * ((trees + 1) + 3 * nodes + nodes * outputs), a DART forest the
           byte count its image's XD_FOREST_PREPARE reports;
  uploads  snapshots built since the process started.
A member counts a snapshot when it builds it (once per fitted or imported
state, under the slot's own build lock) and when it releases it (the state's
next fit, import or free). Nothing is counted per predict: the table counted
nothing per predict either (its per-find tick was an LRU stamp, never read
out).

Process-wide by NAME (core/shared_slot.mojo): every image that compiles a tree
member or the stats operation finds the one value; each update and the read
run under the slot's lock word. Diagnostic only (tools/check_trees_resident.py,
python/mojolearn/tests/test_runtime_classical_partition.py).
"""
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock


struct TreesResidentCounts(Defaultable, Movable):
    #: [lock, kept, bytes, uploads]
    var words: List[Int64]

    def __init__(out self):
        # Side-effect-free even when the process slot's initializers race.
        self.words = List[Int64](length=4, fill=0)


comptime _COUNTS = SharedSlot[TreesResidentCounts, "MojolearnTreesResidentCountsV1", 1]


def _count(kept: Int, bytes: Int, uploads: Int):
    """Add to the three words under the lock. Non-raising: a member's build or
    release never fails for its readout."""
    try:
        var counts = _COUNTS.get_or_create_ptr()
        var words = rebind[MutPointer[Int64, MutUntrackedOrigin]](counts[].words.unsafe_ptr())
        shared_slot_lock(words)
        words[unsafe_offset=1] = words[unsafe_offset=1] + Int64(kept)
        words[unsafe_offset=2] = words[unsafe_offset=2] + Int64(bytes)
        words[unsafe_offset=3] = words[unsafe_offset=3] + Int64(uploads)
        shared_slot_unlock(words)
    except:
        pass


def trees_resident_built(bytes: Int):
    """A member built and keeps one predict snapshot of `bytes` bytes."""
    _count(1, bytes, 1)


def trees_resident_released(bytes: Int):
    """A member released one kept predict snapshot of `bytes` bytes."""
    _count(-1, -bytes, 0)


def trees_resident_counts() raises -> List[Int]:
    """[snapshots kept, bytes kept, uploads so far] (tools/ checks only)."""
    var counts = _COUNTS.get_or_create_ptr()
    var words = rebind[MutPointer[Int64, MutUntrackedOrigin]](counts[].words.unsafe_ptr())
    shared_slot_lock(words)
    var read: List[Int] = [Int(words[1]), Int(words[2]), Int(words[3])]
    shared_slot_unlock(words)
    return read^
