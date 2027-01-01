# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BOUND A CHECK PUTS ON THE BATCHES OF core/device_room.mojo (lane w1383), so that a few rows take several batches: every
answer must be the same words under it as without it (tests/native/device_room_batches_check.mojo).

A LEAF: it names no device, so a check that is linked over the built library reads the one process slot the library reads.
State: two words a process, both 0 in every other use; a call that asks for its room reads the first once, and the second is
written under a bound alone. Two libraries of one process share the slot by its name (core/shared_slot.mojo)."""
from core.shared_slot import SharedSlot


struct RoomBound(Defaultable, Movable):
    #: the bytes a batch may hold at most; 0: no bound but the device's
    var bytes: Int
    #: how many batches the bound has made smaller since it was set
    var cut: Int

    def __init__(out self):
        self.bytes = 0
        self.cut = 0


comptime ROOM_BOUND = SharedSlot[RoomBound, "MojolearnDeviceRoomBoundV1"]


def room_bound_set(bytes: Int) raises:
    """Bound the batches of the calls that follow; 0: the devices' memory alone again. For a check, with no call beside it."""
    var bound = ROOM_BOUND.get_or_create_ptr()
    bound[].bytes = bytes
    bound[].cut = 0


def room_bound_cut() raises -> Int:
    """How many batches the bound has made smaller: 0 says that the calls made under it never asked."""
    return ROOM_BOUND.get_or_create_ptr()[].cut
