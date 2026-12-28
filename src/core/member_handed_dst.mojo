# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVICE HAND-OFF's dst for a member family whose entries download through one call each (lane w1042;
core/member_abi.mojo MEMBER_DEVICE_DST_TRANSFORM, core/member_device_io.mojo).

`MemberHandedDst` is to `call.dst` what `MemberHanded` is to `call.x`: the family's ABI entry opens it before its
operation and closes it after, returned or raised. While it is open a hand-off dst is a view whose address is THE FOLD X
WORD of its slot (negative), so the family's shape tests, its request words and its kernel's one download
(core/fold_x_device.mojo `fold_x_emit`, or the family's own slot-aware download) take the slot where they took a host
address, and no code between them changes. A call with a host dst pays one compare; a dst whose slot the fit makes
(MEMBER_SLOT_UNMADE) is left to the family, whose fit answers it.

`MemberMadeSlot`: the slot such a fit makes, fills and answers (MEMBER_FIT_OUTPUT_SLOT)."""
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_HOME_HANDOFF, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_X_CSR,
)
from core.member_device_io import (
    MemberHandoff, member_handoff_adopt, member_handoff_free, member_handoff_new, member_slot_asked, member_x_word,
)


struct MemberHandedDst(Movable):
    """The caller's dst while a hand-off one stands in `call.dst` as its address word (module note)."""
    var given: Bool
    var saved: MemberMatrix

    def __init__(out self, call: MutPointer[MemberCall, MutUntrackedOrigin], operation: Int, estimator: StaticString) raises:
        self.saved = call[].dst
        self.given = call[].dst.home == MEMBER_HOME_HANDOFF and call[].dst.data >= 0
        if self.given:
            _dst_enter(call, operation, estimator)

    def close(self, call: MutPointer[MemberCall, MutUntrackedOrigin], done: Bool = True):
        """The caller's view back in `call.dst`. `done` False: the operation raised; a slot its fit had already answered
        (`MemberMadeSlot.answer`) is freed, for the caller of a fit that raises is given none."""
        if self.given:
            call[].dst = self.saved
        elif not done and member_slot_asked(self.saved) and call[].dst.home == MEMBER_HOME_HANDOFF and call[].dst.data >= 0:
            try:
                var left = member_handoff_adopt(call[].route, call[].dst)
                member_handoff_free(left)
            except:
                pass  # (the fit's own refusal stands)
            call[].dst = self.saved


def _dst_enter(call: MutPointer[MemberCall, MutUntrackedOrigin], operation: Int, estimator: StaticString) raises:
    var dst = call[].dst
    if operation != MEMBER_OP_TRANSFORM and (operation != MEMBER_OP_FIT or call[].fit_output != MEMBER_OP_TRANSFORM):
        raise Error("TypeError: a " + String(estimator) + " member writes a hand-off dst in transform and fit_transform alone")
    if call[].row_index.rows > 0 or call[].column_index.rows > 0 or (call[].flags & MEMBER_X_CSR) != 0:
        raise Error("TypeError: a " + String(estimator) + " member writes a hand-off dst for a dense X read whole")
    if dst.dtype != MEMBER_F32 or dst.stride != dst.cols or dst.offset != 0 or dst.rows <= 0:
        raise Error("TypeError: a " + String(estimator) + " member writes a hand-off dst as float32 rows")
    call[].dst = MemberMatrix(member_x_word(dst), dst.rows, dst.cols)


struct MemberMadeSlot(Movable):
    """The slot a fit makes for its own training output (core/member_abi.mojo MEMBER_FIT_OUTPUT_SLOT), the fit's until
    `answer` gives it to the caller: a fit that raises before that frees it when this value ends. A fit that was not
    asked for one (`asked` False) holds none: three compares, once per fit."""
    var asked: Bool
    var slot: MemberHandoff
    var cols: Int

    def __init__(out self, call: MutPointer[MemberCall, MutUntrackedOrigin], rows: Int, cols: Int) raises:
        """The slot of rows x cols float32 words, made now that the fit knows the width; none for an output of no word."""
        self.asked = call[].fit_output == MEMBER_OP_TRANSFORM and member_slot_asked(call[].dst)
        self.cols = cols
        if self.asked and rows * cols > 0:
            self.slot = member_handoff_new(call[].route, rows, cols)
        else:
            self.slot = MemberHandoff()

    def word(self) -> Int:
        """The slot's address word, where the fit's entry takes its output's host address; 0 with no slot."""
        return member_x_word(self.slot.view()) if self.slot.given() else 0

    def answer(mut self, call: MutPointer[MemberCall, MutUntrackedOrigin]):
        """The slot (or, with none, the unmade one) and the width in `call.dst`: the caller owns it from here."""
        if self.slot.given():
            call[].dst = self.slot.view()
            self.slot.slot = -1
        else:
            call[].dst.cols = self.cols
            call[].dst.stride = self.cols
        call[].out_cols = self.cols

    def __deinit__(deinit self):
        if self.slot.given():
            try:
                member_handoff_free(self.slot)
            except:
                pass  # (the fit's own refusal stands)
