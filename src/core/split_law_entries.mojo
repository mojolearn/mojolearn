# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISTRIBUTIONS' UNITS' ENTRY ADDRESSES, KEPT FOR THE PROCESS (lane w822, 2026-12-24): a split build only, read by the split
forms capi/split/front/core/seam_tails.mojo and seam_dists.mojo. An address is asked of its unit once per entry per section
(core/split_unit.mojo SPLIT_SECTION); afterwards it is the process slot's lookup and one acquire load, so a caller with several
steps keeps the entry for its run (core/dist_law_host.mojo `SummaryLoops`). A unit is never closed, so it stays valid."""
from std.atomic import Atomic, Ordering
from core.seam_ids_tails import LAW_ENTRY_KEPT
from core.shared_slot import SharedSlot
from core.split_unit import SPLIT_SECTION, SPLIT_SECTIONS

#: core/law_ranges.mojo's LAW_RANGES, restated: that module reads the laws, and the asker of an address needs none of them
comptime SPLIT_LAW_RANGES = 3


struct SplitLawEntries(Defaultable, Movable):
    """`entries[(section * SPLIT_LAW_RANGES + range) * LAW_ENTRY_KEPT + which]`, 0 until the first answer (release store,
    acquire load; two first askers store the same address)."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS * SPLIT_LAW_RANGES * LAW_ENTRY_KEPT, fill=Int64(0))


comptime _ENTRIES = SharedSlot[SplitLawEntries, "MojolearnSplitLawEntriesV1", 1]


def _word(range_: Int, which: Int) raises -> MutPointer[Int64, MutUntrackedOrigin]:
    var slot = _ENTRIES.get_or_create_ptr()
    return rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()).unsafe_offset(
        (SPLIT_SECTION * SPLIT_LAW_RANGES + range_) * LAW_ENTRY_KEPT + which)


def law_entry_kept(range_: Int, which: Int) raises -> Int:
    """The kept address of entry `which` (LAW_ENTRY_*) of the unit of range `range_`, 0 when it was not asked yet."""
    return Int(Atomic.load[ordering=Ordering.ACQUIRE](_word(range_, which)))


def law_entry_keep(range_: Int, which: Int, address: Int) raises:
    if address == 0:
        raise Error("RuntimeError: mojolearn core: a unit of the distributions answered no entry " + String(which))
    Atomic.store[ordering=Ordering.RELEASE](_word(range_, which), Int64(address))
