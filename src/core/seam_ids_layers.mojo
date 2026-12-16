# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEAM IDS OF LANE w55-layers (wave 55, 2026-12-13), in its range 720-739 (700-709 is lane w55-schema-tables',
core/member_schema_seam.mojo SEAM_SCHEMA_ROWS): the ids a unit answers under
core/split_unit.mojo SPLIT_OP_SEAM for the shared-service cuts of that lane. A leaf: no imports, so a single form,
its split form and the answering unit root name the same word. Words only."""

# ---- core/seam_unicode.mojo (the formats unit)
#: `seam_unicode_table_fill`: no addresses; ints [seam]. The unit writes its archive Unicode table into the process's
#: slot (core/native_archive_unicode_names.mojo `archive_unicode_table_fill`). Once per process.
comptime SEAM_UNICODE_TABLE_FILL = 720
