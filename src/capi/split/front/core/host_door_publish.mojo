# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/host_door_publish.mojo IN A SPLIT BUILD (audit w1185a; staged over it by tools/ops/capi_split.py): the front's
host door entry (core/host_door_entry.mojo `host_door_entry_v1`) published into the late-bound slot of this library's
column (core/member_late_entry.mojo, core/host_door_words.mojo HOSTDOOR_LATE_KEY), where a record made afterwards
reads it once (core/host_door_ref.mojo).

IMPORTED BY THE C ROOT ALONE (capi/mojolearn_core_capi.mojo): this is the one module that brings the entry, and the
door behind it, into a library, and that library is the front. The root calls it where it publishes its own entries
(`verify_publish_c_entries`: the handshake, a function's lookup, a verify run; once per process), before each load (a
loaded class may call a door body while it is loaded), before each construction from raw words, before the first call of
each function (it may fit an estimator it makes; its plan keeps that it was done), and after each construction by name,
clone, load and set_params at the front (`_devices_publish_for`), so that a caller that made no handshake has it from its
first state on.

NO CALL CYCLE: the address is taken here, in a function only the C root's own functions call, and nothing the entry
reaches calls into the C root (the core imports nothing of capi/), so the entry never reaches the function that takes
its address (tools/mojo_name_lint.py address-cycle; AGENTS.md part 6).

Cost: one lock and a scan of the few late entries per call; a repeat publishes nothing."""
from core.host_door_entry import host_door_entry_v1
from core.host_door_words import HOSTDOOR_LATE_KEY
from core.member_late_entry import member_late_publish


def host_door_publish():
    """Publish the front's entry (a no-op once it is published). Never raises: without it a nested call refuses in
    words (core/host_door_ref.mojo `host_door_resolved`)."""
    try:
        member_late_publish(HOSTDOOR_LATE_KEY, host_door_entry_v1)
    except:
        pass
