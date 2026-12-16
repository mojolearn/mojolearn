# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_store.mojo IN A SPLIT BUILD (lane w73-providers, 2026-12-14; staged over it by tools/ops/capi_split.py):
the same name, the call made through the prep unit's entry (core/split_unit.mojo SPLIT_OP_SEAM;
capi/split/unit_prep.mojo answers SEAM_PREP_STORE_PUBLISH with x_prep/store_transport_device.mojo
`publish_store_transport_device`, into the process-wide table). Imports no family or stack module. Called on a miss
only (core/store_entry_table.mojo `xp_store_ref`)."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_PREP
from core.seam_ids_prep import SEAM_PREP_STORE_PUBLISH


def seam_store_publish() raises:
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var addresses = List[Int]()
        var ints = List[Int]()
        _ = split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_STORE_PUBLISH, addresses, ints^)
