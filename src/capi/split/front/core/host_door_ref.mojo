# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/host_door_ref.mojo IN A SPLIT BUILD (audit w1185a; staged over it by tools/ops/capi_split.py): the front's
host door entry (core/host_door_entry.mojo `host_door_entry_v1`, published by the C root under
core/host_door_words.mojo HOSTDOOR_LATE_KEY), read from the late-bound slot of this library's column
(core/member_late_entry.mojo: one lock and a scan of a few entries).

WHO READS IT, AND HOW OFTEN. `host_door_ref`: once per record made (a construction by name, a clone, a load, a record
of a state not made by name), in whichever library makes it; the record then carries the entry and no call of the
state looks anything up. `host_door_resolved`: a call through a record that kept none (made before the front
published the entry: a C caller that made no handshake and whose first act was a construction), which reads the slot
at that call; a record made after the publication never comes here. Imports no door, no member and no family."""
from core.entry_table import EntryRef, entry_ref_unresolved, entry_ref_word
from core.host_door_words import HOSTDOOR_LATE_KEY, HOST_DOOR_OPERATIONS
from core.member_late_entry import member_late_entry
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR


def host_door_ref() -> EntryRef:
    """The front's entry for a new record to keep, or no entry (word 0) while the front has published none: the
    record's calls then ask `host_door_resolved`. Never raises: a construction is not refused for it."""
    try:
        return EntryRef(member_late_entry(HOSTDOOR_LATE_KEY, String("nested call")),
                        entry_ref_word(MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR, HOST_DOOR_OPERATIONS))
    except:
        return entry_ref_unresolved()


def host_door_resolved() raises -> EntryRef:
    """The front's entry for a call through a record that kept none, refused in words when the front never published
    it. One lock and a scan of a few entries, only at such a call."""
    try:
        return EntryRef(member_late_entry(HOSTDOOR_LATE_KEY, String("nested call")),
                        entry_ref_word(MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR, HOST_DOOR_OPERATIONS))
    except:
        raise Error("RuntimeError: mojolearn core: an estimator held by another was fitted or called before the "
            + "library's handshake: call mojolearn_core_abi_version() once, before the first estimator is made")
