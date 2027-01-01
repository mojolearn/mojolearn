# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The slot a fit makes for its own output: how it is asked for, and how its caller takes it over."""
from core.device_route import DeviceRoute
from core.io.io_core import MemberHandoff
from core.member_dtypes import MEMBER_F32
from core.abi.abi_core import MEMBER_HOME_HANDOFF, MemberMatrix
from core.abi.abi_fit_output import MEMBER_SLOT_UNMADE
from core.store_entry_table import xp_store_ref


@always_inline
def member_slot_unmade(rows: Int) -> MemberMatrix:
    """The dst of a FIT asked for its own training output in a slot the fit makes (core/member_abi.mojo
    MEMBER_FIT_OUTPUT_SLOT, lane w1027): a hand-off view of `rows` rows, no slot and no width yet."""
    var m = MemberMatrix(MEMBER_SLOT_UNMADE, rows, 0, MEMBER_F32)
    m.home = MEMBER_HOME_HANDOFF
    return m


@always_inline
def member_slot_asked(view: MemberMatrix) -> Bool:
    """Whether `view` is `member_slot_unmade`'s: the fit is to make the slot. Two compares."""
    return view.home == MEMBER_HOME_HANDOFF and view.data == MEMBER_SLOT_UNMADE


def member_handoff_adopt(route: DeviceRoute, view: MemberMatrix) raises -> MemberHandoff:
    """The caller's ownership of the slot a fit made and answered in its dst `view` (MEMBER_FIT_OUTPUT_SLOT): the same
    value `member_handoff_new` answers, freed with `member_handoff_free`. No store call (the slot was counted when the
    member made it)."""
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = view.rows
    h.cols = view.cols
    h.slot = view.data
    return h^
