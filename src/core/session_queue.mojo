# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FAMILIES THAT RUN ON THE SESSION'S QUEUE (lane w891, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2),
a leaf: the slot names of the process contexts (core/neural_context.mojo `process_ctx`) that ARE the session's one context
(core/session_context.mojo `sequence_ctx`), not a context of their own.

WHY. A function reads a session's tensor where it lies (its schema's "device_read") only on the queue that wrote the
tensor, and a Metal kernel reads only a buffer of its own context (autograd/function_lend.mojo ONE QUEUE). A family whose
slot is listed here meets both for every call, lent or not, with no choice of a context anywhere in its runs: the slot's
root context is made ONCE per process, and for these names it is made as a copy of the session's.

WHAT AN ORDINARY CALL PAYS: nothing. The published read of `process_ctx` is unchanged; the choice is a compile-time word of
the cold first creation. The kernels, their order and the waits are the same, on one queue in place of two: device 0's
contexts are all held under device 0's one device-work record (core/device_work_lock.mojo), so no two threads ever ran
on them at once. A context of a device plan's root above 0 stays the slot's own (a session runs on device 0).

TO ADD A FAMILY: its slot's name here, taken from here by the family, and one line of `on_session_queue`. No state."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.structured_context import STRUCTURED_CTX_SLOT

#: the pairwise distances and the points of scipy.spatial (spatial/)
comptime DISTANCE_CTX_SLOT: StaticString = ("MojolearnDistanceContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnDistanceContextFastV1")
#: scipy.ndimage and the image functions (image/)
comptime IMAGE_CTX_SLOT: StaticString = ("MojolearnImageContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnImageContextFastV1")
#: the cumulative functions of an array (autograd/array_cum_entry.mojo)
comptime ARRAY_CUM_CTX_SLOT: StaticString = ("MojolearnArrayCumContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnArrayCumContextFastV1")
#: the astronomy functions (astro/device.mojo)
comptime ASTRO_CTX_SLOT: StaticString = ("MojolearnAstroContextIdenticalV1"
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnAstroContextFastV1")


def on_session_queue(name: StaticString) -> Bool:
    """Whether the process context `name` is the session's own (module note). Evaluated at compile time."""
    return (name == STRUCTURED_CTX_SLOT or name == DISTANCE_CTX_SLOT or name == IMAGE_CTX_SLOT
            or name == ARRAY_CUM_CTX_SLOT or name == ASTRO_CTX_SLOT)
