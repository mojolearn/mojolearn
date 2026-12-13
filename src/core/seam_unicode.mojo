# SPDX-License-Identifier: Apache-2.0
"""THE ARCHIVE READER'S CALL FOR ITS UNICODE TABLE (lane w55-layers, 2026-12-13; the form of core/seam_dart.mojo):
core/archive_unicode_lookup.mojo asks, once per process, for the generated table to be written into the process's slot
(core/archive_unicode_slot.mojo). In the single library a direct call of the module that holds the table, inlined
(@always_inline: no call added). A split build stages capi/split/front/core/seam_unicode.mojo over this file: the same
name through the formats unit's entry (core/split_unit.mojo SPLIT_OP_SEAM; id core/seam_ids_layers.mojo), so the table
is compiled into ONE library and not into the front and every unit that reads a model file. Once per process."""
from core.native_archive_unicode_names import archive_unicode_table_fill


@always_inline
def seam_unicode_table_fill() raises:
    """core/native_archive_unicode_names.mojo `archive_unicode_table_fill` (once per process)."""
    archive_unicode_table_fill()
