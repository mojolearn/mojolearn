# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SHAPES OF THE OPERATIONS THE x_prep STORE SHIPS beyond the transport's own (core/transport_abi.mojo `xp_schema`):
(addresses, integers) of every operation whose number is a leaf, core/xp_dev_<topic>.mojo, and the validation of a call
of the store's entries (x_prep/store_transport_device.mojo, x_prep/transport_device.mojo).

Moved out of core/transport_abi.mojo (lane w1371, 2026-12-31), where every library compiled these rows: the rows and the
special counts are the ones that stood there, in their order. The store's library alone compiles this file, so A NEW
OPERATION is its leaf, a row here, a row of the dispatch and its callers' imports: the libraries that ask it and this
one rebuild, no other.

What a call pays (once per store call, never per row). An operation of the transport's own: its row of `xp_schema` and
three compares, as before. An operation of a leaf: the fifteen rows of `xp_schema` it passes (it passed them before,
and XP_DEV_ADOPT's too for a number above 20), two compares, then its row here.
"""
from core.transport_abi import xp_schema, xp_takes
from core.xp_dev_answer import XP_DEV_ANSWER, XP_DEV_ANSWERED
from core.xp_dev_block import XP_DEV_BLOCK
from core.xp_dev_codes import (
    XP_DEV_CATEGORY_CODES, XP_DEV_CLASS_ROWS, XP_DEV_CODES_MAPPED, XP_DEV_INTS_F32, XP_DEV_LABEL_CODES, XP_DEV_LABELS,
)
from core.xp_dev_door import XP_DEV_DOOR
from core.xp_dev_fit_words import XP_DEV_CLASS_COUNTS, XP_DEV_CLASS_WEIGHT_ROWS, XP_DEV_WEIGHT_MARKS
from core.xp_dev_inspection import (
    XP_DEV_AVERAGES, XP_DEV_READ_PART, XP_DEV_REPLACED, XP_DEV_SHUFFLES, XP_DEV_SORTED, XP_DEV_TREE_WALK,
)
from core.xp_dev_lent import XP_DEV_LENT
from core.xp_dev_placed import XP_DEV_NARROWED, XP_DEV_PLACED, XP_DEV_WIDENED
from core.xp_dev_sparse import CSR_JOIN_PART_WORDS, XP_DEV_CSR_JOIN, XP_DEV_CSR_ROWS, XP_DEV_EDGES, XP_DEV_ENTRIES
from core.xp_dev_steps import XP_DEV_STEPS_FILLED
from core.xp_dev_tests import XP_DEV_BELOW, XP_DEV_FINITE_WIDE, XP_DEV_INFINITE, XP_DEV_MARKS
from core.xp_dev_votes import SLOT_VOTE_HEAD, SLOT_VOTE_MEMBER, XP_DEV_VOTED


def xp_dev_schema(op: Int) raises -> Tuple[Int, Int]:
    """(addresses, integers) each operation of a leaf takes, exactly."""
    if op == XP_DEV_SHUFFLES:
        return (0, 5)
    if op == XP_DEV_REPLACED:
        return (2, 7)
    if op == XP_DEV_AVERAGES:
        return (3, 6)
    if op == XP_DEV_TREE_WALK:
        return (10, 7)
    if op == XP_DEV_SORTED:
        return (1, 4)
    if op == XP_DEV_READ_PART:
        return (1, 4)
    if op == XP_DEV_CATEGORY_CODES:
        return (1, 4)
    if op == XP_DEV_MARKS:
        return (0, 2)
    if op == XP_DEV_LENT:
        return (0, 2)
    if op == XP_DEV_ENTRIES:
        return (3, 3)
    if op == XP_DEV_PLACED:
        return (0, 5)  # and two integers a column (`xp_dev_validate_call`)
    if op == XP_DEV_NARROWED:
        return (0, 3)
    if op == XP_DEV_CLASS_ROWS:
        return (1, 5)
    if op == XP_DEV_CSR_ROWS:
        return (2, 5)
    if op == XP_DEV_LABEL_CODES:
        return (1, 3)
    if op == XP_DEV_INTS_F32:
        return (0, 2)
    if op == XP_DEV_EDGES:
        return (0, 6)
    if op == XP_DEV_WEIGHT_MARKS:
        return (0, 2)
    if op == XP_DEV_CLASS_COUNTS:
        return (1, 4)
    if op == XP_DEV_CODES_MAPPED:
        return (1, 3)
    if op == XP_DEV_CLASS_WEIGHT_ROWS:
        return (1, 4)
    if op == XP_DEV_INFINITE:
        return (0, 2)
    if op == XP_DEV_ANSWER:
        return (1, 1)
    if op == XP_DEV_ANSWERED:
        return (0, 5)
    if op == XP_DEV_LABELS:
        return (1, 7)
    if op == XP_DEV_WIDENED:
        return (0, 3)
    if op == XP_DEV_VOTED:
        return (2, SLOT_VOTE_HEAD)  # and three integers a member (`xp_dev_validate_call`)
    if op == XP_DEV_FINITE_WIDE:
        return (0, 2)
    if op == XP_DEV_BELOW:
        return (1, 4)
    if op == XP_DEV_STEPS_FILLED:
        return (1, 3)
    if op == XP_DEV_BLOCK:
        return (0, 2)  # and three integers a part (`xp_dev_validate_call`)
    if op == XP_DEV_CSR_JOIN:
        return (1, 2)  # and seven integers a part (`xp_dev_validate_call`)
    if op == XP_DEV_DOOR:
        return (0, 1)  # and what its work takes (x_prep/device_door.mojo)
    raise Error("x_prep transport ABI: unknown operation " + String(op))


def xp_dev_validate_call(op: Int, na: Int, ni: Int, nf: Int, result: Int) raises:
    """The counts of a call of the x_prep store's entries, and its result address: the transport's own operations by
    `xp_schema`, the leaves' by `xp_dev_schema`; a number that is neither is refused as unknown."""
    var want = xp_schema(op)
    if na != want[0] or ni != want[1] or nf != 0:
        if want[0] >= 0:
            raise Error(xp_takes(op, want[0], want[1]))
        var more = xp_dev_schema(op)
        if ((na != more[0] or ni != more[1] or nf != 0) and not (op == XP_DEV_PLACED and na == 0 and ni > 5 and nf == 0)
                and not (op == XP_DEV_BLOCK and na == 0 and ni >= 5 and (ni - 2) % 3 == 0 and nf == 0)
                and not (op == XP_DEV_VOTED and na == 2 and ni > SLOT_VOTE_HEAD and (ni - SLOT_VOTE_HEAD) % SLOT_VOTE_MEMBER == 0
                         and nf == 0)
                and not (op == XP_DEV_CSR_JOIN and na == 1 and ni > 2 and (ni - 2) % CSR_JOIN_PART_WORDS == 0 and nf == 0)
                and not (op == XP_DEV_INTS_F32 and na == 0 and ni == 3 and nf == 0)
                and not (op == XP_DEV_CLASS_COUNTS and na == 2 and ni == 5 and nf == 0)
                and not (op == XP_DEV_DOOR and ni >= 1 and nf == 0)):
            raise Error(xp_takes(op, more[0], more[1]))
    if result == 0:
        raise Error("x_prep transport ABI: null result address")
