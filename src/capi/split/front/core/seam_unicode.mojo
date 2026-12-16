# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_unicode.mojo IN A SPLIT BUILD (lane w55-layers, 2026-12-13; staged over it by tools/ops/capi_split.py):
the same name through the formats unit's entry (core/split_unit.mojo SPLIT_OP_SEAM; capi/split/unit_formats.mojo
answers with the direct call). The unit writes its table into the process's named slot, which this image then reads
(one value per name in the process: core/shared_slot.mojo). Once per process. Imports no table."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_FORMATS
from core.seam_ids_layers import SEAM_UNICODE_TABLE_FILL


def seam_unicode_table_fill() raises:
    var addresses = List[Int]()
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_FORMATS, SEAM_UNICODE_TABLE_FILL, addresses, ints^)
