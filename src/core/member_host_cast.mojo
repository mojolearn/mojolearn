# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE INPUT CAST AND THE PUBLISHING PASS OF A MEMBER CALL, WITHOUT THE DOOR (audit w1185a, 2026-12-30): a caller's view
as the members take it (dense row-major float32, or its own dtype with the layout resolved), the layout words an
adapter writes into a dtype word, and the one NaN word of an output a member wrote itself. They were part of
core/member_host_door.mojo, so a library that only casts an array (a multi-device driver's shards, a keyword array's
block, a conformal class's column-major answer) compiled the whole door. They read the cast kernels
(core/admitted_input.mojo, core/member_convert.mojo, core/nan_canon.mojo) and nothing of the door."""
# THE FACADE (tools/ops/abi_split_apply.py PARTS). Until the switch this file hands on the names of
# core/member_host_door.mojo; the switch cuts their definitions out of that file as it then stands and puts them here,
# and the door imports them from here.
from core.member_host_door import (
    MEMBER_LAYOUT_COLUMN_MAJOR, MEMBER_LAYOUT_DEVICE, _LAYOUT_STRIDED,
    member_host_cast, member_host_as_given, member_host_x_admit, _reorder_bytes, _reorder_once,
    member_publish_view, member_publish_dst_block,
)
