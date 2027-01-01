# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RESIDENT STORE OPERATION, a leaf (core/transport_abi.mojo "A NEW OPERATION IS A LEAF"): the weighted sum of
several members' answers in slots (lane w1132c; x_prep/slot_votes_device.mojo). No import, no state: the number and the
words of its request, moved unchanged out of core/transport_abi.mojo (lane w1371), imported by the wrapper that asks
(core/member_device_io.mojo `MemberSlotVotes`) and by the store that answers (x_prep/store_transport_device.mojo,
x_prep/store_transport_schema.mojo, x_prep/slot_votes_device.mojo) only."""

#: (lane w1132c) THE WEIGHTED SUM OF SEVERAL MEMBERS' ANSWERS in slots (x_prep/slot_votes_device.mojo): float64 cells n x k,
#: member after member, divided once where asked, left in slot dst in the form SLOT_VOTE_*. Three integers a member: its slot,
#: its columns (0: the slot holds its int32 class codes) and how many classes it knows. -1: a code of no class. Same shippers
#: as XP_DEV_CREATE.
comptime XP_DEV_VOTED = 43        # a: [weights f64 x (m + 1), places int32 x m k]  i: [n, k, dst_id, form, divides, m, ..] -> 0, or -1
comptime SLOT_VOTE_HEAD = 6
comptime SLOT_VOTE_MEMBER = 3
comptime SLOT_VOTE_WIDE = 0       # float64 cells, two words each
comptime SLOT_VOTE_ROUNDED = 1    # float32 cells
comptime SLOT_VOTE_LARGEST = 2    # one int32 word a row: its first largest cell
