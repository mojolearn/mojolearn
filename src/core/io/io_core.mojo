# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVICE HAND-OFF's interface: a slot, its view and its word, the questions whether a kind reads or writes one, and
the store calls every carrier makes (make, put, read, write, test, free).

THE BODIES ARE BEHIND THE STORE'S TABLE. What runs on the device is compiled by the one library that owns the store
(x_prep/store_transport_device.mojo; x_prep/device_door.mojo for work of several steps), and reached by one indirect call
through the entry core/store_entry_table.mojo `xp_store_ref` resolves: an edit of such a body rebuilds that library alone.
A function of this directory packs its request and unpacks its answer. NEW WORK is a body there and a wrapper in the topic
file beside this one whose users need it (io_enter, io_words, io_block, io_tests, io_lent, io_fit_output, io_answer,
io_votes, io_columns, io_inspection), or in a new file; this one, which most families import, stays as it is.
"""
# THE FACADE (tools/ops/abi_split_apply.py). Until the switch this file hands on the names of core/member_device_io.mojo;
# the switch replaces the import below by their definitions, cut from that file as it then stands.
from core.member_device_io import (
    member_device_x_bit, member_device_dst_bit, member_device_x, member_device_dst, member_x_word, member_word_view,
    member_is_handoff, member_slot_of, member_handoff_finite, member_handoff_home, member_handoff_route, MemberHandoff,
    member_handoff_new, member_handoff_put, member_handoff_read, member_handoff_input, member_handoff_write_view,
    member_words_view, member_handoff_write_list, member_handoff_read_view, member_handoff_routes_match,
    member_handoff_free, member_handoffs_free,
)
