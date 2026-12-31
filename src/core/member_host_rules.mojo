# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SMALL RULES OF THE HOST DOOR THAT ITS CALLERS READ WITHOUT ITS BODIES (audit w1185a, 2026-12-30): the record of a state
not made by name (its mask, its words of what it reads from slots, its class name, the front's entry for its later
calls), whether a RESULT fit runs on an unfitted twin, and the aux copy of a construction that is not minted by the
door. One capability call, a few compares and one copy; they read the construction half (core/member_host_make.mojo,
core/member_host_surface.mojo) and nothing of the door.

`member_host_record` is here and not behind the front's entry (core/host_door_words.mojo): it MAKES the record that
carries that entry, in whichever library constructs the state, and a C caller that made no handshake may construct
before the entry is published."""
# THE FACADE (tools/ops/abi_split_apply.py PARTS; core/member_host_cast.mojo says the rule)
from core.member_host_door import (
    member_host_record, member_host_fit_on_twin, member_host_aux_admit,
)
