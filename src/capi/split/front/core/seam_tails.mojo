# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_tails.mojo IN A SPLIT BUILD (lane w822, 2026-12-24; staged over it by tools/ops/capi_split.py): the same names,
each entry's code address asked of the `tails` unit (core/seam_ids_tails.mojo SEAM_TAILS_ENTRY; capi/split/unit_tails.mojo)
at its first use on this section and kept for the process (capi/split/front/x_prep/seam_prep.mojo's form): afterwards one
acquire load. A unit is never closed, so the address stays valid. Imports none of the loops."""
from std.atomic import Atomic, Ordering
from core.native_descriptor_abi import NativeDescriptorCall
from core.seam_ids_prep import prep_entry_of
from core.seam_ids_tails import (
    SEAM_TAILS_ENTRY, TAILS_ENTRY_COUNT, TAILS_ENTRY_LAUNCH_DEVICE, TAILS_ENTRY_METHOD_DEVICE, TAILS_ENTRY_METHOD_HOST,
)
from core.shared_slot import SharedSlot
from core.split_unit import split_unit_seam, SPLIT_SECTION, SPLIT_SECTIONS
from core.split_unit_names import SPLIT_UNIT_TAILS


struct SplitTailsEntries(Defaultable, Movable):
    """The tails unit's entry addresses: `entries[section * TAILS_ENTRY_COUNT + which]`, 0 until the first answer (release
    store, acquire load; two first askers store the same address)."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS * TAILS_ENTRY_COUNT, fill=Int64(0))


comptime _ENTRIES = SharedSlot[SplitTailsEntries, "MojolearnSplitTailsEntriesV1", 1]


def _tails_entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (TAILS_ENTRY_*) of the tails unit of this library's column."""
    var slot = _ENTRIES.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()) + (
        SPLIT_SECTION * TAILS_ENTRY_COUNT + which)
    var address = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    if address == 0:
        var addresses = List[Int]()
        var ints: List[Int] = [which]
        address = split_unit_seam(SPLIT_UNIT_TAILS, SEAM_TAILS_ENTRY, addresses, ints^)
        if address == 0:
            raise Error("RuntimeError: mojolearn core: the tails unit answered no entry " + String(which))
        Atomic.store[ordering=Ordering.RELEASE](word, Int64(address))
    return prep_entry_of(address)


def seam_dist_method_host() raises -> NativeDescriptorCall:
    return _tails_entry(TAILS_ENTRY_METHOD_HOST)


def seam_dist_method_device() raises -> NativeDescriptorCall:
    return _tails_entry(TAILS_ENTRY_METHOD_DEVICE)


def seam_dist_launch_device() raises -> NativeDescriptorCall:
    return _tails_entry(TAILS_ENTRY_LAUNCH_DEVICE)
