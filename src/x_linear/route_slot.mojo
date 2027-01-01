# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Whether a route of the x_linear entry reads a fold slot (lane w1103: x_linear/sgd_member.mojo and
x_linear/xlinear_member.mojo each held this body). Asked with the capabilities, once per member class."""
from core.device_route import DEVICE_GPU
from core.abi.abi_core import MemberCall
from core.member_fold_x import member_fold_store_ready
from x_linear.door_run import xl_slot_x_held


def xl_route_slot_x(call: MutPointer[MemberCall, MutUntrackedOrigin]) -> Bool:
    """THE FOLD X WORD on this route: a GPU image whose x_linear entry reads it (XL_HAS_SLOT_X) and ships the x_prep
    family store."""
    if call[].route.device != DEVICE_GPU:
        return False
    if not xl_slot_x_held(call[].route.entry.call):
        return False
    return member_fold_store_ready(call)
