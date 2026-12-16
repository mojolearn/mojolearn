# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RESIDENT STORE TABLE'S PUBLICATION, ASKED BY ITS READER (lane w73-providers, 2026-12-14; the form of
core/seam_trees.mojo). core/store_entry_table.mojo `xp_store_ref` calls `seam_store_publish` on a GPU column's first
miss for its own key. In the single library it is this direct call, inlined (@always_inline: no call added): this
column's store entry (x_prep/store_transport_device.mojo `publish_store_transport_device`, the publication the Python
base binding made at its init; idempotent: a second publication of the same entry is a no-op). A split build stages
capi/split/front/core/seam_store.mojo over this file: the same name, the call made through the prep unit
(capi/split/unit_prep.mojo, SEAM_PREP_STORE_PUBLISH), so the store bodies are compiled once, in the prep unit.

WHEN: on a miss only (the table unpublished), so at most a few times in a process's life. Serial by nature: metadata.
"""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from x_prep.store_transport_device import publish_store_transport_device


@always_inline
def seam_store_publish() raises:
    """Publish this GPU column's resident store entry (module note). The host column publishes nothing."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        publish_store_transport_device()
