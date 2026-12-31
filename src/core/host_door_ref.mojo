# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOST DOOR'S ENTRY AS A STATE'S RECORD KEEPS IT (audit w1185a; core/host_door_words.mojo), IN THE SINGLE LIBRARY:
there the door's bodies are the library's own and every caller calls them directly (core/host_door_api.mojo hands the
names on), so a record keeps no entry and nothing is looked up. A split build stages
capi/split/front/core/host_door_ref.mojo over this file: the front's published entry, read once per record made.
A leaf beside core/entry_table.mojo: it imports no door, so the construction half (core/member_host_make.mojo) reads
it without reaching the door."""
from core.entry_table import EntryRef, entry_ref_unresolved


@always_inline
def host_door_ref() -> EntryRef:
    """The entry a new record keeps: none here (word 0). No lookup; once per record made."""
    return entry_ref_unresolved()


def host_door_resolved() raises -> EntryRef:
    """The entry for a record that kept none. Never reached in the single library, whose callers call the bodies."""
    raise Error("RuntimeError: mojolearn core: this library runs a nested estimator's fit and calls itself; no entry "
        + "of another library was asked for (an internal error: please report it)")
