# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""HOW MUCH ONE BATCH OF A CALL MAY HOLD ON THE DEVICE (lane w1377): the one rule for an operation that works through its
items in batches because their scratch words are many. Its constant is the MOST a batch takes; where the device has less
free, the batch is smaller and there are more of them, in place of a driver's out-of-memory error.

WHO MAY ASK. Only an operation whose answer does not depend on the batch: items that read no other's words, or a fold that
goes on over the batches in the items' own order. Devices differ in free memory, and the bits must not. Each caller says
beside its call why that holds of it.

THE RULE (`room_within`), in bytes:
  the whole batch where the device's free memory holds it with a third of it to spare (the operation's smaller buffers);
  else half of what is free;
  never less than ROOM_LEAST, nor more than asked. The free figure does not count buffers the runtime keeps for the next
  request, so a small figure is not proof of a full device: below ROOM_LEAST a batch costs launches and saves nothing.
  A device that does not say (0) is asked for the whole batch, as before.

COST: one memory query a call, and none for a batch of ROOM_LEAST bytes or less. State: none."""
from max.gpu.host import DeviceContext

from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx

#: 64 MiB: the smallest batch the rule asks for, whatever the device says is free
comptime ROOM_LEAST = 1 << 26


def room_within(free: Int, most: Int) -> Int:
    """The bytes of one batch that would take `most`, on a device with `free` bytes free (module note)."""
    if most <= ROOM_LEAST or free <= 0 or most + most // 3 <= free:
        return most
    return min(most, max(free // 2, ROOM_LEAST))


def device_room(ctx: DeviceContext, most: Int, item_bytes: Int) raises -> Int:
    """How many items of `item_bytes` bytes, at most `most`, one batch holds on `ctx`'s device now. Once a call."""
    var bytes = most * item_bytes
    if bytes <= ROOM_LEAST:
        return most
    return room_within(Int(ctx.get_memory_info()[0]), bytes) // item_bytes


def session_room(most: Int, item_bytes: Int) raises -> Int:
    """`device_room` for a builder that holds no context: the session's device, or `most` in the CPU library."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return most
    else:
        return device_room(sequence_ctx(), most, item_bytes)
