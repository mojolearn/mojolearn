# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_meta_walk.mojo IN A SPLIT BUILD (2026-12-27; staged over it by tools/ops/capi_split.py): the meta unit
publishes the walk's entry (META_WALK_COPY_LATE_KEY) at its HELLO (capi/split/unit_meta.mojo), so opening that unit is
the publication: one acquire load once it is open. Imports no META member and no model file code."""
from core.split_unit import split_unit_entry
from core.split_unit_names import SPLIT_UNIT_META


def seam_meta_walk_publish() raises:
    _ = split_unit_entry(SPLIT_UNIT_META)
