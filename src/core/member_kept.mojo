# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A FITTED STATE KEEPS ON THE DEVICE (lane w1178): a slot of the hand-off store that belongs to the state, for the
member families whose later calls read the data of the fit again (a signal, a decomposition's tree, a kriging's points and
its factor). The carrier's own slot goes when the fit returns (THE LIFETIME RULE, core/member_abi.mojo), so a fit keeps a
copy, or a block it made; the slot is freed with its last holder.

A kept block is a list of one owner, empty for a state whose data lie on the host: a state is copied by its holders' count,
never by its words."""
from std.memory import ArcPointer
from core.device_route import DeviceRoute
from core.fold_x_device import fold_x_view
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F32, MEMBER_HOME_HANDOFF
from core.member_device_io import MemberHandoff, member_handoff_new, member_handoff_part, member_x_word
from core.member_predict_dst import MemberLeft, member_handoff_placed
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST

comptime MemberKept = List[ArcPointer[MemberLeft]]


def member_kept(var slot: MemberHandoff) -> MemberKept:
    """`slot` as one of the state's own, freed with the last holder."""
    var kept = MemberKept(capacity=1)
    kept.append(ArcPointer(MemberLeft(slot^)))
    return kept^


def member_kept_word(kept: MemberKept) -> Int:
    """The address word an entry reads a kept block by (core/fold_x_word.mojo). Good while the block is held."""
    return member_x_word(kept[0][].slot.view())


def member_kept_address(kept: MemberKept) raises -> Int:
    """The device address of a kept block's words, for an entry that reads and writes arrays where they lie and whose context
    is the session's, which the slots live on. Good while the block is held."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: the CPU library holds no device slot")
    else:
        ref h = kept[0][].slot
        var words = fold_x_view(member_x_word(h.view()), h.rows * h.cols)
        var at = Int(words.unsafe_ptr())
        _ = words^  # (one more reference to the store's buffer, which the slot keeps)
        return at


def member_kept_part(route: DeviceRoute, kept: MemberKept, first: Int, rows: Int, cols: Int) raises -> MemberHandoff:
    """A fresh slot of the rows x cols words of `kept` from word `first` on, copied on the device."""
    var h = member_handoff_new(route, rows, cols)
    member_handoff_placed(route, kept[0][].slot, member_x_word(h.view()), rows * cols, [first], [1])
    return h^


def member_kept_shown(call: MutPointer[MemberCall, MutUntrackedOrigin], kept: MemberKept, rows: Int, cols: Int,
                      mut home: List[Float32]) raises:
    """A kept block as an export asks it: its view for a caller that keeps answers on the device
    (core/member_host_door.mojo `_result_exports`), else host words, read out once into `home`, which holds them until the
    block changes."""
    if call[].dst.home == MEMBER_HOME_HANDOFF:
        call[].dst = MemberMatrix(kept[0][].slot.slot, rows, cols, MEMBER_F32)
        call[].dst.home = MEMBER_HOME_HANDOFF
        return
    if len(home) != rows * cols:
        home = member_handoff_part(kept[0][].slot, 0, rows * cols)
    call[].dst = MemberMatrix(Int(home.unsafe_ptr()), rows, cols, MEMBER_F32)
