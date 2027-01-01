# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE OPTIMAL TRANSPORT CALL ON THIS LIBRARY'S COLUMN: `OtRun`, the arena and the steps of formats/list_arena.mojo over this family's
body (ot/body.mojo), as the finite elements' and the matrix types' calls are the sparse constructors' arena over theirs. No state."""
from core.d64_words import dadd, dmul, dv, dw
from formats.list_arena import ListArena, ot_sized  # (ot_sized: this family's files take it from here with OtRun)
from ot.body import OtBody


def host_plus(a: Float64, b: Float64, c: Float64) -> Float64:
    """a + b c on the host, the product rounded by itself: no host's compiler fuses the two, so a number the host goes on by is the
    same everywhere."""
    return dv(dadd(dw(a), dmul(dw(b), dw(c))))


#: a call of this family (formats/list_arena.mojo, module note)
comptime OtRun = ListArena[OtBody, "ot"]
