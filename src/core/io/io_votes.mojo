# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The weighted sum of several members' answers over their slots."""
from core.io.io_core import MemberHandoff, member_handoffs_free
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.abi.abi_core import MemberMatrix
from core.prep_entry_table import xp_transport_call
from core.xp_dev_votes import SLOT_VOTE_LARGEST, SLOT_VOTE_ROUNDED, SLOT_VOTE_WIDE, XP_DEV_VOTED


struct MemberSlotVotes(Movable):
    """THE WEIGHTED SUM OF SEVERAL MEMBERS' ANSWERS over slots (lane w1132c; XP_DEV_VOTED, x_prep/slot_votes_device.mojo): a
    vote's or a bag's members, added in their order, then `into` the answer. It owns the members' slots until its end."""
    var k: Int
    var weights: List[Float64]
    var places: List[Int32]      # members x k: the member's column, or its own code, of each class; -1: none
    var words: List[Int]         # three integers a member: its slot, its columns (0: codes), how many classes it knows
    var held: List[MemberHandoff]

    def __init__(out self, k: Int):
        self.k = k
        self.weights = List[Float64]()
        self.places = List[Int32]()
        self.words = List[Int]()
        self.held = List[MemberHandoff]()

    def add(mut self, var answer: MemberHandoff, codes: Bool, classes: Int, known: List[Int32], weight: Float64):
        """The member whose answer lies in the slot `answer`: float32 rows of `classes` columns, or (`codes`) an int32 code of
        `classes` a row. `known`: the class of each of its columns or codes (empty: the class of the same number)."""
        self.weights.append(weight)
        self.words.append(answer.slot)
        self.words.append(0 if codes else classes)
        self.words.append(classes)
        for c in range(self.k):  # small-loop(the classes, once a member)
            self.places.append(Int32(c) if len(known) == 0 and c < classes else Int32(-1))
        var at = len(self.places) - self.k
        for j in range(min(len(known), classes)):  # small-loop(the member's classes)
            if known[j] >= 0 and Int(known[j]) < self.k:
                self.places[at + Int(known[j])] = Int32(j)
        self.held.append(answer^)

    def into(mut self, dst: MemberMatrix, divides: Bool, divisor: Float64) raises:
        """The answer in the hand-off view `dst`, by its dtype: float64 cells (rows x k), the same rounded once to float32, or
        an int32 code a row, its first largest cell. One launch a member and one wait."""
        var form = SLOT_VOTE_WIDE if dst.dtype == MEMBER_F64 else (
            SLOT_VOTE_ROUNDED if dst.dtype == MEMBER_F32 else SLOT_VOTE_LARGEST)
        self.weights.append(divisor)
        var ints: List[Int] = [dst.rows, self.k, dst.data, form, 1 if divides else 0, len(self.held)]
        for j in range(len(self.words)):  # small-loop(three integers a member)
            ints.append(self.words[j])
        var at: List[Int] = [Int(self.weights.unsafe_ptr()), Int(self.places.unsafe_ptr())]
        var said = xp_transport_call(self.held[0].store, XP_DEV_VOTED, at, ints)
        _ = len(self.weights)  # read through their addresses above
        _ = len(self.places)
        if said != 0:
            raise Error("mojolearn: internal error (please report it): a member of a vote answered a code of no class")

    def __deinit__(deinit self):
        _ = member_handoffs_free(self.held)  # (the call's own refusal stands)
