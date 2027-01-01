# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""HOW MUCH ONE BATCH OF A CALL MAY HOLD ON THE DEVICE (lane w1377): the one rule for an operation that works through its
items in batches because their scratch words are many. Its constant is the MOST a batch takes; where the device has less
free, the batch is smaller and there are more of them, in place of a driver's out-of-memory error.

WHO MAY ASK. Only an operation whose answer does not depend on the batch: items that read no other's words, or a fold that
goes on over the batches in the items' own order. Devices differ in free memory, and the bits must not. Each caller says
beside its call why that holds of it, and has its case in checks/native_tests/device_room_batches_suite.mojo, which runs it with
every item in one batch and with one item a batch (core/device_room_bound.mojo) and compares every word.

THE RULE (`room_within`), in bytes:
  the whole batch where the device's free memory holds it with a third of it to spare (the operation's smaller buffers);
  else half of what is free;
  never less than ROOM_LEAST, nor more than asked. THE FREE FIGURE MAY COUNT MEMORY THAT THE NEXT BUFFER COULD TAKE AS USED:
  the runtime keeps a pool of its own, which the driver sees as taken (docs/MODULAR_ASKS.md: nine tenths of what is free at a
  process's first buffer where nothing bounds it). So a small figure is not proof of a full device: it makes batches smaller
  than they must be, which costs launches and changes no answer, and below ROOM_LEAST a batch saves nothing.
  A device that does not say (0) is asked for the whole batch, as before.

COST: one memory query a call, and none for a batch of ROOM_LEAST bytes or less; one read of the check's bound a call. A caller
passes what its items would hold in all, not its constant alone, so that a call that fits asks nothing. `session_room` on a
thread bound to a device of its own asks that device too (its note). State: none here."""
from max.gpu.host import DeviceContext

from core.device_plan import device_plan_root  # lane w1390: `session_room` on a thread bound to a device of its own
from core.device_room_bound import ROOM_BOUND
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.session_context import sequence_ctx
from core.session_queue import PREPROCESSING_CTX_SLOT

#: 64 MiB: the smallest batch the rule asks for, whatever the device says is free
comptime ROOM_LEAST = 1 << 26


def room_within(free: Int, most: Int) -> Int:
    """The bytes of one batch that would take `most`, on a device with `free` bytes free (module note)."""
    if most <= ROOM_LEAST or free <= 0 or most + most // 3 <= free:
        return most
    return min(most, max(free // 2, ROOM_LEAST))


def _bounded(most: Int, item_bytes: Int, mut found: Bool) raises -> Int:
    """What a check's bound leaves of `most` items; `found` False: no bound is set."""
    var bound = ROOM_BOUND.get_or_create_ptr()
    var bytes = bound[].bytes
    found = bytes > 0
    if not found or most * item_bytes <= bytes:
        return most
    bound[].cut += 1
    return bytes // max(item_bytes, 1)


def device_room(ctx: DeviceContext, most: Int, item_bytes: Int) raises -> Int:
    """How many items of `item_bytes` bytes, at most `most`, one batch holds on `ctx`'s device now. Once a call. It may answer
    0, where one item is more than the room: the caller takes one at least."""
    var bounded = False
    var left = _bounded(most, item_bytes, bounded)
    if bounded:
        return left
    var bytes = most * item_bytes
    if bytes <= ROOM_LEAST:
        return most
    return room_within(Int(ctx.get_memory_info()[0]), bytes) // item_bytes


def session_room(most: Int, item_bytes: Int) raises -> Int:
    """`device_room` for a builder that holds no context: the session's device, or `most` in the CPU library.

    A PROGRAM PLANNED ON ANOTHER DEVICE (lane w1390, lane w1383's doubt). A builder's program runs on the session's device
    or, on a thread bound to a device of its own (core/device_plan.mojo), on that one, where every slot it names lies
    there (x_prep/program_place.mojo `program_ctx`); which of the two is decided by ranges this builder does not hold. So
    on such a thread the room is the LESSER of the two devices' (one more query, on such a thread alone and above
    ROOM_LEAST): the batch fits whichever device runs it. Before, the session's figure alone was read, and a batch could
    be larger than the thread's own device had free. A thread bound to no other device runs the statements it ran."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var bounded = False
        return _bounded(most, item_bytes, bounded)
    else:
        var bounded = False
        var left = _bounded(most, item_bytes, bounded)
        if bounded:
            return left
        var bytes = most * item_bytes
        if bytes <= ROOM_LEAST:
            return most
        var free = Int(sequence_ctx().get_memory_info()[0])
        if device_plan_root() > 0:
            var own = Int(process_ctx[PREPROCESSING_CTX_SLOT]().get_memory_info()[0])
            if own > 0 and (free <= 0 or own < free):
                free = own
        return room_within(free, bytes) // item_bytes
