# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MEMBER FAMILY SINGLE_CELL_DATA (lane w630, task L7; written as a LEAF by its audit lane w630a, 2026-12-23, in
lane w622-untangle-hubs's form: core/member_families.mojo's module note, A NEW FAMILY IS A LEAF): the native
AnnData-compatible container, formats/single_cell_data.mojo, routed by formats/member_route_rows_scd.mojo and held by
the formats unit of the split library (tools/ops/capi_units.json). Imported by that family's own files only, so the
family rebuilds no other unit. A leaf: constants only, no import. core/member_family_count.mojo's MEMBER_FAMILY_COUNT
is 81 with it."""

comptime MEMBER_FAMILY_SINGLE_CELL_DATA = 80
comptime MEMBER_FAMILY_SINGLE_CELL_DATA_NAME = "SingleCellData"
