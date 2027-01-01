# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A session's rows lent to an estimator, as a slot that lives as long as the call."""
from core.device_route import DeviceRoute
from core.io.io_core import MemberHandoff, member_handoff_free
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.member_dtypes import MEMBER_C64
from core.prep_entry_table import xp_transport_call
from core.resident_upload_count import handoff_slot_note
from core.store_entry_table import xp_store_ref
from core.xp_dev_lent import XP_DEV_LENT


struct MemberLent(Movable):
    """A slot holding the rows a Session lent an estimator node (lane w887), freed when this value ends: returned or
    raised, after the member call that read it."""
    var slot: MemberHandoff

    def __init__(out self, route: DeviceRoute, address: Int, rows: Int, cols: Int, dtype: Int = MEMBER_F32) raises:
        """The rows x cols float32 words at the DEVICE address `address`, copied device to device (XP_DEV_LENT); or, `dtype`
        MEMBER_F64 (lane w1132c), its float64 words as they are; or MEMBER_C64 (lane w1178), its (re, im) pairs."""
        var h = MemberHandoff()
        h.store = xp_store_ref(route.mode, route.vendor)
        h.rows = rows
        h.cols = cols
        h.dtype = dtype
        h.slot = xp_transport_call(h.store, XP_DEV_LENT, List[Int](),
                                   [address, rows * cols * (2 if dtype == MEMBER_F64 or dtype == MEMBER_C64 else 1)])
        handoff_slot_note()
        self.slot = h^

    def __deinit__(deinit self):
        try:
            member_handoff_free(self.slot)
        except:
            pass  # (the call's own answer or refusal stands; the store keeps the slot)
