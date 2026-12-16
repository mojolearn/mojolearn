# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THIS GPU COLUMN'S FOREST STORE TRANSPORTS, PUBLISHED BY ITS ROUTE ROWS (lane w73-providers, 2026-12-14).

A forest member on a GPU column with a resident scope and a pin puts X, its labels and its weights into the image's
device store through the store transport entry of its family (ensemble/forest_member_run.mojo `_scope_store_id`,
`_scope_y_word`, `_scope_w_word`), which it resolves from the table (ensemble/forest_store_transport.mojo
`forest_store_transport_ref`). The Python GPU images published those two tables at module init
(bindings/_mojolearn_rf.mojo and bindings/_mojolearn_trees.mojo, deleted by e8b04101e1: `forest_store_publish` of
`rf_gpu_store_transport_v1` over RF_STORE and of `et_gpu_store_transport_v1` over ET_STORE). The C library loads no
image, so nothing published them and every such fit on a GPU column refused "native entry table: provider is not
published: MojolearnForestStoreTransportRfIdenticalV1" (GPU job nvc1-0003: parity_a members row 21, meta2 row 13,
search row 3), while the CPU column never asks (its images answer no XF_CAP_DEV_ROWS).

`forest_store_publish_column` publishes both tables of this column's key unless they are published: the route rows
that name the GPU forest entries call it (ensemble/member_route_rows_forest.mojo `forest_route_row`,
xtrees/member_route_rows_fam2c.mojo `fam2c_route`), so a table is published before any member of such a route runs, in
the single library and in the split one (both rows files are the trees unit's: the pointers are that unit's, the one
copy of the bodies). Same entries, same stores, same publisher words as the images': no bit moves. The host column
compiles none of it.

WHEN: once per route row (a state's construction); after the first, two table reads (an acquire load and the key and
schema checks each). Never on a fit's or a predict's path. Serial by nature: metadata.
"""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from ensemble.forest_entry_table import FOREST_TABLE_RF, FOREST_TABLE_ET
from ensemble.forest_store_transport import forest_store_publish, forest_store_transport_ref
from ensemble.mojolearn_rf_run import RF_STORE
from ensemble.mojolearn_rf_gpu_run import rf_gpu_store_transport_v1
from extratrees.mojolearn_trees_run import ET_STORE
from extratrees.mojolearn_et_gpu_run import et_gpu_store_transport_v1


def forest_store_publish_column() raises:
    """Publish this GPU column's RandomForest and ExtraTrees store transport tables unless published (module note).
    The host column, and a GPU build with no vendor word, publish nothing."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST and MEMBER_ROUTE_VENDOR > 0:
        comptime m = MEMBER_ROUTE_MODE
        comptime v = MEMBER_ROUTE_VENDOR
        try:
            _ = forest_store_transport_ref(FOREST_TABLE_RF, m, v)
        except error:
            _ = error
            forest_store_publish(FOREST_TABLE_RF, m, v, Int(RF_STORE.get_or_create_ptr()), rf_gpu_store_transport_v1)
        try:
            _ = forest_store_transport_ref(FOREST_TABLE_ET, m, v)
        except error:
            _ = error
            forest_store_publish(FOREST_TABLE_ET, m, v, Int(ET_STORE.get_or_create_ptr()), et_gpu_store_transport_v1)
