# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_meta_walk.mojo IN A SPLIT BUILD (2026-12-27; staged over it by tools/ops/capi_split.py): the meta unit
publishes the walk's entry (META_WALK_COPY_LATE_KEY) at its HELLO (capi/split/unit_meta.mojo), so opening that unit is
the publication: one acquire load once it is open. Imports no META member and no model file code."""
from core.split_unit import split_unit_entry, _UNITS, SPLIT_SECTION, SPLIT_UNIT_SLOTS
from core.split_unit_names import SPLIT_UNIT_META


def seam_meta_walk_publish() raises:
    _ = split_unit_entry(SPLIT_UNIT_META)


def seam_meta_walk_forget() raises:
    """FOR A CHECK ALONE (checks/native_tests/meta_rest_check.mojo takes the walk's entry out of the slot): the meta unit
    as a process that has not opened it has it, its entry word 0, so the next question to it opens it again (the image
    is the loaded one: dlopen counts it) and its HELLO publishes. Without this no mint could publish the entry the
    check took out, a state no process has: the slot keeps every entry once the unit is open."""
    var slot = _UNITS.get_or_create_ptr()
    slot[].entries[SPLIT_SECTION * SPLIT_UNIT_SLOTS + SPLIT_UNIT_META] = Int64(0)
