# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THIS COLUMN'S SCRUBLET OPERATIONS TABLE (sub-lane split-stack-prep, round 3, 2026-12-08): the Scrublet statements of
core/member_route_rows_fam2f.mojo `fam2f_scrublet_tables`, moved unchanged so that one body serves the single
library (x_prep/seam_prep.mojo `seam_scrublet_ops_publish`, inlined) and the prep unit (capi/split/unit_prep.mojo,
which answers the split form's seam with it). Scrublet's RUN (x_prep/scrublet_run.mojo) reads the table of its
(mode, vendor) key; a construction publishes it unless one is published already (a table read, an acquire). Once per
Scrublet construction; at most one publication in the process's life. Serial by nature: metadata."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from neighbors.neighbors_entry_table import NeighborsEntryKey
from x_prep.scrublet_table import db_ops_publish, db_ops_entry
from x_prep.host.scrublet_host import SCRUBLET_OPS_HOST_API, scrublet_ops_host_v1
from x_prep.scrublet_device import SCRUBLET_OPS_DEVICE_API, scrublet_ops_device_v1


def scrublet_ops_publish_column() raises:
    """Publish this column's Scrublet operations table unless one is published (module note)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var key = NeighborsEntryKey(m, 0)
        try:
            _ = db_ops_entry(key)
        except error:
            _ = error
            var api = SCRUBLET_OPS_HOST_API.get_or_create_ptr()
            db_ops_publish(key, Int(api[].entries.unsafe_ptr()), scrublet_ops_host_v1)
    else:
        var key = NeighborsEntryKey(m, MEMBER_ROUTE_VENDOR)
        try:
            _ = db_ops_entry(key)
        except error:
            _ = error
            var api = SCRUBLET_OPS_DEVICE_API.get_or_create_ptr()
            db_ops_publish(key, Int(api[].entries.unsafe_ptr()), scrublet_ops_device_v1)
