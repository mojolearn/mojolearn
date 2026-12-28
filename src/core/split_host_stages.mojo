# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREP PROGRAMS' HOST STAGES' ADDRESSES, KEPT FOR THE PROCESS (lane w860, 2026-12-25): a split build only, read by
capi/split/front/x_prep/host/seam_stages.mojo (the form of core/split_law_entries.mojo). An op word's address is 0 until the unit
that compiles it was asked (once per range per section, core/split_unit.mojo SPLIT_SECTION); a program looks the table up once
and reads one word a stage. A unit is never closed, so an address stays valid."""
from core.host_stage_ranges import HOST_STAGE_WORDS
from core.shared_slot import SharedSlot
from core.split_unit import SPLIT_SECTION, SPLIT_SECTIONS


struct SplitHostStages(Defaultable, Movable):
    """`entries[section * HOST_STAGE_WORDS + op]`, 0 until the first answer (release store by the unit, acquire load; two first
    askers store the same address)."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS * HOST_STAGE_WORDS, fill=Int64(0))


comptime _ENTRIES = SharedSlot[SplitHostStages, "MojolearnSplitHostStagesV1", 1]


def host_stage_table() raises -> MutPointer[Int64, MutUntrackedOrigin]:
    """This library's HOST_STAGE_WORDS words (made whole at the slot's creation and never resized)."""
    var slot = _ENTRIES.get_or_create_ptr()
    return rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()).unsafe_offset(SPLIT_SECTION * HOST_STAGE_WORDS)
