# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One slot laid out of several parts, and a slot's copy that a fit keeps."""
from core.device_route import DeviceRoute
from core.fold_x_word import fold_x_slot
from core.io.io_core import MemberHandoff, member_slot_of
from core.abi.abi_core import MemberMatrix
from core.prep_entry_table import xp_transport_call
from core.resident_upload_count import handoff_slot_note
from core.store_entry_table import xp_store_ref
from core.xp_dev_block import BLOCK_PART_HOST, BLOCK_PART_INTS, BLOCK_PART_SLOT, BLOCK_PART_ZEROS, XP_DEV_BLOCK


struct MemberBlockParts(Movable):
    """The parts of one block an entry reads as a single array ([targets | weights | ...]), in their order
    (`member_handoff_block`): each the words of a slot, host words, a slot's int32 words as numbers, or zeros."""
    var words: List[Int]
    var total: Int

    def __init__(out self):
        self.words = List[Int]()
        self.total = 0

    def _add(mut self, kind: Int, source: Int, count: Int):
        self.words.append(kind)
        self.words.append(source)
        self.words.append(count)
        self.total += count

    def slot(mut self, id: Int, count: Int):
        self._add(BLOCK_PART_SLOT, id, count)

    def host(mut self, address: Int, count: Int):
        self._add(BLOCK_PART_HOST, address, count)

    def ints(mut self, id: Int, count: Int):
        self._add(BLOCK_PART_INTS, id, count)

    def zeros(mut self, count: Int):
        self._add(BLOCK_PART_ZEROS, 0, count)

    def words_at(mut self, word: Int, count: Int):
        """A part given as an entry reads it: a host address, or THE FOLD X WORD of a slot (negative)."""
        if word < 0:
            self.slot(fold_x_slot(word), count)
        else:
            self.host(word, count)


def member_handoff_block(route: DeviceRoute, parts: MemberBlockParts) raises -> MemberHandoff:
    """One fresh slot holding `parts` one behind another, laid out on the device (XP_DEV_BLOCK): the block a fit's entry
    reads at one address when some of its parts lie in slots. The host parts are the uploads the entry would have made of
    them (not counted as crossings); a slot's words never come home. The caller frees it, after the fit."""
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = parts.total
    h.cols = 1
    var ints = List[Int](capacity=2 + len(parts.words))
    ints.append(parts.total)
    ints.append(len(parts.words) // 3)
    for j in range(len(parts.words)):  # small-loop(three integers a part: a handful, once a fit)
        ints.append(parts.words[j])
    h.slot = xp_transport_call(h.store, XP_DEV_BLOCK, List[Int](), ints)
    handoff_slot_note()
    return h^


def member_handoff_copy(route: DeviceRoute, view: MemberMatrix) raises -> MemberHandoff:
    """A fresh slot holding the rows of the slot `view` names (its hand-off view, or its word: `member_handoff_enter`),
    copied device to device (XP_DEV_BLOCK of one part): the rows a FIT keeps, for the carrier's slot goes when the fit
    returns (THE LIFETIME RULE, core/member_abi.mojo). One copy and one wait, once per such fit. The caller frees it."""
    var parts = MemberBlockParts()
    parts.slot(member_slot_of(view), view.rows * view.cols)
    var h = member_handoff_block(route, parts)
    h.rows = view.rows
    h.cols = view.cols
    return h^
