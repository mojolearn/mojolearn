# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PUBLICATION OF THE HOST DOOR'S ENTRY (audit w1185a; core/host_door_words.mojo), IN THE SINGLE LIBRARY: nothing.
Every caller of the door's bodies calls them directly there (core/host_door_api.mojo), so no entry is published and
core/host_door_entry.mojo is not compiled. A split build stages capi/split/front/core/host_door_publish.mojo over
this file. Imported by the C root alone."""


@always_inline
def host_door_publish():
    """Nothing in the single library (the split form publishes the front's entry)."""
    pass
