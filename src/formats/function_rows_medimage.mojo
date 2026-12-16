# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane core-formats (2026-12-07; core/function_route.mojo THE ROUTE ROWS): one table.

  mojolearn.medimage.functions.v1   medimg/formats_entry.mojo: the old `mojolearn.adapters.medimage` (read_image,
                                    read_mask, one_hot, read_pairs, write_nifti, write_dicom, write_mask): NIfTI and
                                    DICOM files read and written in core, the one-hot masks written on the host.
                                    File work only: the same entry on every column and mode, no companion.

The wiring lane adds the dispatch lines to core/function_route.mojo `_rows_route` (WIRING of
~/mojolearn-evidence/briefs-20261207/core-formats-RESULT.md). No state; once per function per process, at its plan."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from formats.formats_entry import medimage_fn_entry_v1, MEDIMAGE_FN_ABI, MEDIMAGE_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_MEDIMAGE_ROUTE_TABLES = "mojolearn.medimage.functions.v1"


def fn_medimage_route_serves(table: String) -> Bool:
    """One compare per table; no state."""
    return table == MEDIMAGE_FN_ABI


def fn_medimage_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == MEDIMAGE_FN_ABI:
        return FunctionRoute(EntryRef(medimage_fn_entry_v1, entry_ref_word(m, v, MEDIMAGE_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no medimage row for table '" + table + "'")
