# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREP PROGRAMS' STAGE LAUNCHES' ADDRESSES ON A GPU COLUMN, KEPT FOR THE PROCESS (lane w956, 2026-12-27): a split build
only, read by capi/split/front/x_prep/seam_launch.mojo (the form of core/split_host_stages.mojo, the host stages' table). An op
word's address is 0 until the unit that compiles its kernel was asked (once per range per section, core/split_unit.mojo
SPLIT_SECTION); a program looks the table up once and reads one word a stage. A unit is never closed, so an address stays valid."""
from core.device_launch_ranges import DEVICE_LAUNCH_WORDS
from core.shared_slot import SharedSlot
from core.split_unit import SPLIT_SECTION, SPLIT_SECTIONS


struct SplitDeviceLaunches(Defaultable, Movable):
    """`entries[section * DEVICE_LAUNCH_WORDS + op]`, 0 until the first answer (release store by the unit, acquire load; two
    first askers store the same address)."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS * DEVICE_LAUNCH_WORDS, fill=Int64(0))


comptime _ENTRIES = SharedSlot[SplitDeviceLaunches, "MojolearnSplitDeviceLaunchesV1", 1]


def device_launch_table() raises -> MutPointer[Int64, MutUntrackedOrigin]:
    """This library's DEVICE_LAUNCH_WORDS words (made whole at the slot's creation and never resized)."""
    var slot = _ENTRIES.get_or_create_ptr()
    return rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()).unsafe_offset(SPLIT_SECTION * DEVICE_LAUNCH_WORDS)
