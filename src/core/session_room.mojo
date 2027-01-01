# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOW MUCH ONE BATCH MAY HOLD, FOR A BUILDER THAT HOLDS NO CONTEXT (lanes w1383 and w1390): core/device_room.mojo's rule on the
device the builder's program will run on.

A FILE OF ITS OWN (audit w1399), apart from the rule: it reads the thread's device plan (core/device_plan.mojo) and the
process's contexts (core/neural_context.mojo, core/session_queue.mojo), and the families that hand `device_room` a context
of their own read none of them for it. Who imports this file: the builders of x_prep's programs and xtrees' explanations,
and what fits a set's members together: glm/linear_member.mojo (`_fit_members`, whose folds' rows lie in slots on the session's
device) and core/member_set_run.mojo (`_together_rooms`, the blocks of the rows its members draw).

COST: as `device_room`; on a thread bound to a device of its own one read of the plan's root and one more memory query, above
ROOM_LEAST alone. State: none here."""
from core.device_plan import device_plan_root
from core.device_room import ROOM_LEAST, room_bounded, room_within
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.session_context import sequence_ctx
from core.session_queue import PREPROCESSING_CTX_SLOT


def lesser_free(session: Int, own: Int) -> Int:
    """The lesser of two devices' free bytes; a device that does not say (0) is left out."""
    if own > 0 and (session <= 0 or own < session):
        return own
    return session


def session_room(most: Int, item_bytes: Int) raises -> Int:
    """`device_room` for a builder that holds no context: the session's device, or `most` in the CPU library.

    A PROGRAM PLANNED ON ANOTHER DEVICE (lane w1390, lane w1383's doubt). A builder's program runs on the session's device
    or, on a thread bound to a device of its own (core/device_plan.mojo), on that one, where every slot it names lies
    there (x_prep/program_place.mojo `program_ctx`); which of the two is decided by ranges this builder does not hold. So
    on such a thread the room is the LESSER of the two devices' (`lesser_free`): the batch fits whichever device runs it."""
    var bounded = False
    var left = room_bounded(most, item_bytes, bounded)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return left
    else:
        if bounded:
            return left
        var bytes = most * item_bytes
        if bytes <= ROOM_LEAST:
            return most
        var free = Int(sequence_ctx().get_memory_info()[0])
        if device_plan_root() > 0:
            free = lesser_free(free, Int(process_ctx[PREPROCESSING_CTX_SLOT]().get_memory_info()[0]))
        return room_within(free, bytes) // item_bytes
